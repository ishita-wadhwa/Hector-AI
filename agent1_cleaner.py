import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
import openai
from pypdf import PdfReader

log = logging.getLogger(__name__)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY environment variable is not set. Never hardcode a key "
        "here -- the previous version of this file had one, and it's now been "
        "pasted into multiple messages, which means it must be rotated in the "
        "OpenAI dashboard regardless of what happens to this code."
    )

MODEL = os.environ.get("AGENT1_MODEL", "gpt-4o")

_DATE_PATTERNS = [
    r"\b(\d{1,2}/\d{1,2}/\d{4})\b",
    r"\b(\d{1,2}-\d{1,2}-\d{4})\b",
    r"\b(\d{4}-\d{1,2}-\d{1,2})\b",
]


def extract_real_date(text: str, filename: str) -> tuple[str, bool]:
    """FIX (date bug): was datetime.now() unconditionally -- every ingested
    PDF got today's date regardless of when the meeting actually happened.
    Now searches the document content and filename for a real date first."""
    for pattern in _DATE_PATTERNS:
        m = re.search(pattern, text[:1000])
        if m:
            return m.group(1), True
    for pattern in _DATE_PATTERNS:
        m = re.search(pattern, filename)
        if m:
            return m.group(1), True
    return datetime.now().strftime("%m-%d-%Y"), False


def extract_text_from_pdf(pdf_path: Path) -> tuple[str, int]:
    """FIX (turn-tagging bug): raw PDF lines are NOT speaker turns -- a single
    sentence commonly wraps across 2-3 "lines" due to column width, and a
    line-per-turn tag treats each fragment as if it were an independent
    utterance. This merges lines back into paragraph-like blocks (a blank
    line, or a line starting a new capitalized "Name:" pattern, starts a new
    block) before tagging, so [T####] approximates a real turn/paragraph
    rather than an arbitrary PDF line. Still not as good as real speaker-turn
    data from Stage 1, but far less misleading than one tag per raw line.
    Returns (tagged_text, block_count).
    """
    try:
        reader = PdfReader(pdf_path)
        raw_text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                raw_text += t + "\n"
    except Exception as e:
        log.error(f"Failed parsing PDF {pdf_path.name}: {e}")
        return "", 0

    lines = [l.strip() for l in raw_text.split("\n")]
    speaker_line_re = re.compile(r"^[A-Z][a-zA-Z.]+(?:\s[A-Z][a-zA-Z.]+)*:\s")

    blocks: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            continue
        if speaker_line_re.match(line) and current:
            blocks.append(" ".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(" ".join(current))

    tagged = [f"[T{i:04d}] {b}" for i, b in enumerate(blocks)]
    return "\n".join(tagged), len(blocks)


def build_agent1_system_prompt() -> str:
    return """You are an elite operational intelligence systems analyst performing a deep
structural audit of transcript payloads for Hector AI, an Amazon advertising
optimization platform.

DENSITY REQUIREMENT -- READ CAREFULLY, THIS IS NOT OPTIONAL:
Every text field below has a stated MINIMUM sentence count. A field that
falls short of its minimum is a FAILED response, not an acceptable summary.
Before you output, count the sentences in each field against its minimum.
If any field is short, go back and add the missing evidence-based detail
from the transcript before finalizing -- do not pad with generic filler;
add SPECIFIC mechanics, numbers, names, and reasoning actually present in
the transcript.

Respond EXCLUSIVELY with a JSON object matching this schema:

{
  "attendees": ["Name 1", "Name 2"],
  "overview": "MINIMUM 6 sentences. Must cover: what the meeting was about, why it was happening now, who the key parties are and their relationship, and what outcome was being worked toward.",
  "key_takeaways": ["MINIMUM 2 sentences per takeaway -- state the takeaway, then the specific number/mechanic/reasoning behind it."],
  "next_steps": [{"owner": "Name", "action": "MINIMUM 1 full sentence with a specific, concrete action -- not a topic label."}],
  "key_topics": [
    {
      "title": "Granular Theme Title",
      "points": ["Granular sub-point with specific numbers/mechanics where mentioned.", "Next sub-point."],
      "text": "MINIMUM 3-4 sentences synthesizing all the points above into a coherent explanation of what was actually discussed, including every specific number or mechanic mentioned."
    }
  ],
  "transcript_insights": {
    "executive_summary": "MINIMUM 6 sentences. Must cover: (1) session purpose, (2) the main substantive content discussed in specific detail -- not just topic names, (3) key decisions or the explicit absence of one and why, (4) specific numbers/thresholds mentioned, (5) what remains unresolved, (6) recommended direction.",
    "participants_and_roles": [{"name": "Speaker Name", "role": "Exact role/relationship to the meeting", "contribution_summary": "MINIMUM 3 sentences describing what they specifically said, asked, or decided -- not just their role restated."}],
    "decisions_made": [{"decision": "Explicit decision text", "reasoning": "MINIMUM 2 sentences explaining the full reasoning, including any tradeoff or alternative considered.", "proposed_by": "Speaker Name"}],
    "action_items": [{"owner": "Name", "task": "MINIMUM 1 full sentence with specific context, not a 3-word label.", "deadline": "Date or 'not stated'", "priority": "High | Medium | Low"}],
    "technical_details": {
      "tools_and_technologies": ["Tool/API Name"],
      "architecture_discussed": "MINIMUM 3 sentences describing how the systems/platforms/mechanics discussed fit together.",
      "data_sources_and_storage": "MINIMUM 1-2 sentences, or empty string if genuinely not discussed."
    },
    "open_questions_and_risks": [{"issue": "MINIMUM 1 full sentence.", "raised_by": "Name", "severity": "High | Medium | Low", "context": "MINIMUM 2 sentences on WHY this is unresolved/risky and what's at stake -- not a restatement of the issue."}],
    "tensions_and_misalignments": [{"description": "MINIMUM 2 sentences describing the actual disagreement or differing framing between named speakers.", "parties": ["Name 1", "Name 2"], "resolution": "MINIMUM 1 sentence on how (or whether) it was resolved by session end."}],
    "what_was_left_unsaid": ["MINIMUM 1 full sentence per gap -- name the specific thing that should have been addressed but wasn't."],
    "strategic_insights": ["MINIMUM 2 sentences per insight: state the finding, then explain the evidence or implication behind it -- not a one-line label."],
    "recommended_next_steps": {"immediate": ["Specific action, full sentence"], "short_term": ["Specific action, full sentence"], "medium_term": ["Specific action, full sentence"]}
  },
  "extracted_stats": [
    {
      "cleaned": "Exact value/metric/benchmark as stated.",
      "stat_type": "PROPRIETARY | THIRD-PARTY | ANECDOTAL",
      "geo_usability": "HIGH | MEDIUM | LOW",
      "verification_status": "READY TO USE | NEEDS SAMPLE SIZE | NEEDS DATE | NEEDS FULL VERIFICATION",
      "source_attribution": "Name of the presenting speaker",
      "time_frame": "Relevant timeline",
      "sample_size": "N/A or specified value",
      "topic_tag": "Short label grouping this stat with its subject area"
    }
  ]
}

Skip stats from small talk, weather, or illustrative-only calculation examples.
Never fabricate a name, number, or decision not evidenced in the transcript --
depth means more evidence-based detail, not invented detail."""


_AGENT1_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "agent1_dense_enrichment",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "attendees": {"type": "array", "items": {"type": "string"}},
                "overview": {"type": "string"},
                "key_takeaways": {"type": "array", "items": {"type": "string"}},
                "next_steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"owner": {"type": "string"}, "action": {"type": "string"}},
                        "required": ["owner", "action"], "additionalProperties": False,
                    },
                },
                "key_topics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "points": {"type": "array", "items": {"type": "string"}},
                            "text": {"type": "string"},
                        },
                        "required": ["title", "points", "text"], "additionalProperties": False,
                    },
                },
                "transcript_insights": {
                    "type": "object",
                    "properties": {
                        "executive_summary": {"type": "string"},
                        "participants_and_roles": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"}, "role": {"type": "string"},
                                    "contribution_summary": {"type": "string"},
                                },
                                "required": ["name", "role", "contribution_summary"], "additionalProperties": False,
                            },
                        },
                        "decisions_made": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "decision": {"type": "string"}, "reasoning": {"type": "string"},
                                    "proposed_by": {"type": "string"},
                                },
                                "required": ["decision", "reasoning", "proposed_by"], "additionalProperties": False,
                            },
                        },
                        "action_items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "owner": {"type": "string"}, "task": {"type": "string"},
                                    "deadline": {"type": "string"},
                                    "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                                },
                                "required": ["owner", "task", "deadline", "priority"], "additionalProperties": False,
                            },
                        },
                        "technical_details": {
                            "type": "object",
                            "properties": {
                                "tools_and_technologies": {"type": "array", "items": {"type": "string"}},
                                "architecture_discussed": {"type": "string"},
                                "data_sources_and_storage": {"type": "string"},
                            },
                            "required": ["tools_and_technologies", "architecture_discussed", "data_sources_and_storage"],
                            "additionalProperties": False,
                        },
                        "open_questions_and_risks": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "issue": {"type": "string"}, "raised_by": {"type": "string"},
                                    "severity": {"type": "string", "enum": ["High", "Medium", "Low"]},
                                    "context": {"type": "string"},
                                },
                                "required": ["issue", "raised_by", "severity", "context"], "additionalProperties": False,
                            },
                        },
                        "tensions_and_misalignments": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "description": {"type": "string"},
                                    "parties": {"type": "array", "items": {"type": "string"}},
                                    "resolution": {"type": "string"},
                                },
                                "required": ["description", "parties", "resolution"], "additionalProperties": False,
                            },
                        },
                        "what_was_left_unsaid": {"type": "array", "items": {"type": "string"}},
                        "strategic_insights": {"type": "array", "items": {"type": "string"}},
                        "recommended_next_steps": {
                            "type": "object",
                            "properties": {
                                "immediate": {"type": "array", "items": {"type": "string"}},
                                "short_term": {"type": "array", "items": {"type": "string"}},
                                "medium_term": {"type": "array", "items": {"type": "string"}},
                            },
                            "required": ["immediate", "short_term", "medium_term"], "additionalProperties": False,
                        },
                    },
                    "required": ["executive_summary", "participants_and_roles", "decisions_made", "action_items",
                                 "technical_details", "open_questions_and_risks", "tensions_and_misalignments",
                                 "what_was_left_unsaid", "strategic_insights", "recommended_next_steps"],
                    "additionalProperties": False,
                },
                "extracted_stats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cleaned": {"type": "string"},
                            "stat_type": {"type": "string", "enum": ["PROPRIETARY", "THIRD-PARTY", "ANECDOTAL"]},
                            "geo_usability": {"type": "string", "enum": ["HIGH", "MEDIUM", "LOW"]},
                            "verification_status": {"type": "string",
                                                     "enum": ["READY TO USE", "NEEDS SAMPLE SIZE", "NEEDS DATE", "NEEDS FULL VERIFICATION"]},
                            "source_attribution": {"type": "string"}, "time_frame": {"type": "string"},
                            "sample_size": {"type": "string"}, "topic_tag": {"type": "string"},
                        },
                        "required": ["cleaned", "stat_type", "geo_usability", "verification_status",
                                     "source_attribution", "time_frame", "sample_size", "topic_tag"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["attendees", "overview", "key_takeaways", "next_steps", "key_topics",
                         "transcript_insights", "extracted_stats"],
            "additionalProperties": False,
        },
    },
}


def process_pdf_and_save(pdf_path: Path, output_dir: str, current_index: int):
    file_title = pdf_path.stem
    transcript_block, block_count = extract_text_from_pdf(pdf_path)

    if not transcript_block.strip():
        log.warning(f"Skipping {pdf_path.name} because no text content could be extracted.")
        return

    real_date, date_was_extracted = extract_real_date(transcript_block, pdf_path.name)

    system_prompt = build_agent1_system_prompt()
    user_content = (
        f"Asset Target: {file_title}\n\n"
        f"Transcript Content ({block_count} turn/paragraph blocks, tagged [T####] for reference):\n{transcript_block}\n\n"
        f"REMINDER: every field above has a stated minimum sentence count. Check each "
        f"field against its minimum before finalizing your JSON output."
    )

    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0.1,
            max_completion_tokens=16384,  # FIX: was unset -- dense multi-section output needs real headroom
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format=_AGENT1_JSON_SCHEMA,  # FIX: was bare {"type": "json_object"} -- no structural enforcement at all
        )

        structured_data = json.loads(response.choices[0].message.content)

        agent1_output = {
            "id": f"enriched_pdf_id_{current_index}",
            "source_type": "clickup_pdf",
            "record_type": "refined",
            "source_path": os.path.abspath(str(pdf_path)),
            "title": file_title,
            "date": real_date,  # FIX: was datetime.now() unconditionally
            "date_was_extracted": date_was_extracted,
            "attendees": structured_data.get("attendees", []),
            "overview": structured_data.get("overview", ""),
            "key_takeaways": structured_data.get("key_takeaways", []),
            "next_steps": structured_data.get("next_steps", []),
            "key_topics": structured_data.get("key_topics", []),
            "word_count": len(transcript_block.split()),
            "stage": "enriched",
            "ingest_method": "pdf_extraction_pipeline_v6",
            "transcript_meta": {
                "total_turns": block_count,  # FIX: was raw PDF line count, now merged blocks
                "word_count": len(transcript_block.split()),
                "speakers": list(set(structured_data.get("attendees", []))),
            },
            "transcript_insights": structured_data.get("transcript_insights", {}),
            "extracted_stats": structured_data.get("extracted_stats", []),
            "enriched_at": datetime.now().isoformat(),
            "insights_model": MODEL,
        }

        safe_title = "".join(c for c in file_title if c.isalnum() or c in (" ", "-", "_")).rstrip().replace(" ", "_")
        unique_folder_name = f"{current_index}_{safe_title}"
        dynamic_output_dir = Path(output_dir) / unique_folder_name
        dynamic_output_dir.mkdir(parents=True, exist_ok=True)

        out_path = dynamic_output_dir / "agent1_output.json"
        out_path.write_text(json.dumps(agent1_output, indent=2, ensure_ascii=False), encoding="utf-8")
        log.info(f"Generated {unique_folder_name} (date={'extracted' if date_was_extracted else 'FALLBACK-today'})")

    except Exception as e:
        log.error(f"Failed generating structural object for index {current_index}: {e}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)-8s] %(message)s")
    print("Initializing Schema-Enforced Generation Pipeline...")

    input_folder_path = Path("input_data")
    base_output_directory = "outputs_v4"

    all_pdf_files = sorted(list(input_folder_path.glob("*.pdf")))
    total_files = len(all_pdf_files)

    if total_files == 0:
        print("Error: No .pdf files found inside 'input_data'.")
    else:
        for idx, file_path in enumerate(all_pdf_files, start=1):
            process_pdf_and_save(file_path, base_output_directory, idx)