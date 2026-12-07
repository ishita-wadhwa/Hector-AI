
"""
Cleaning Agent — Preprocessing Pipeline with Integrated Stats
Stages:
  1. ingest_source          → stage1_output.json
  2. generate_insights      → enriched JSON (insights + extracted_stats)
  3. classify_and_structure → structured_units JSON (knowledge units + associated_stats)
  4. store_in_db            → semantic dedup + upsert into cleaning_agent/chroma_db/
"""

import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
import openai
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))

from keyword_registry import get_formatted_registry
from stage1_ingest_dynamic import ingest_dynamic

log = logging.getLogger(__name__)

OPENAI_API_KEY       = os.environ.get("OPENAI_API_KEY") or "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"
MODEL                = "gpt-5.4"
OUTPUT_DIR           = str(Path(__file__).parent / "outputs")
EMBED_MODEL          = "all-MiniLM-L6-v2"
CHROMA_DIR           = str(Path(__file__).parent / "chroma_db")
UNITS_COLLECTION     = "knowledge_units"
SIMILARITY_THRESHOLD = 0.90
REMOTE_CHROMA_URL    = os.environ.get("REMOTE_CHROMA_URL", "https://rainbow-configurations-apparently-expressions.trycloudflare.com")

_embed_model = None
_units_col   = None


def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def _get_units_collection():
    global _units_col
    if _units_col is None:
        if REMOTE_CHROMA_URL:
            host = REMOTE_CHROMA_URL.replace("https://", "").replace("http://", "").rstrip("/")
            ssl  = REMOTE_CHROMA_URL.startswith("https://")
            port = 443 if ssl else 80
            log.info(f"[chroma] connecting to remote → {REMOTE_CHROMA_URL}")
            client = chromadb.HttpClient(
                host=host,
                port=port,
                ssl=ssl,
                headers={"ngrok-skip-browser-warning": "true"},
                settings=ChromaSettings(
                    chroma_http_keepalive_secs=30,
                ),
            )
        else:
            log.info(f"[chroma] using local → {CHROMA_DIR}")
            client = chromadb.PersistentClient(path=CHROMA_DIR)
        _units_col = client.get_or_create_collection(
            name=UNITS_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
    return _units_col


def build_transcript_block(speaker_turns: list) -> str:
    """Collapse fragmented turns into clean Speaker: text lines."""
    lines = []
    prev  = None
    for t in speaker_turns:
        spk  = t["speaker"].strip()
        text = t["text"].strip()
        if not text:
            continue
        if spk == prev:
            lines.append(f"  {text}")
        else:
            lines.append(f"\n{spk}: {text}")
            prev = spk
    return "\n".join(lines).strip()


def _unit_to_doc_text(unit: dict) -> str:
    parts = [unit.get("concept_name", ""), unit.get("explanation", "")]
    variations = unit.get("variations_of_phrasing", [])
    if variations:
        parts.append("Also known as: " + ", ".join(variations))
    return "\n".join(p for p in parts if p)


def _unit_to_metadata(unit: dict) -> dict:
    return {
        "concept_name":     unit.get("concept_name", ""),
        "bucket_tag":       unit.get("bucket_tag", ""),
        "matched_keyword":  unit.get("matched_keyword", ""),
        "explanation":      unit.get("explanation", "")[:500],
        "variations":       json.dumps(unit.get("variations_of_phrasing", [])),
        "use_cases":        json.dumps(unit.get("use_cases", [])),
        "related_subtopics":json.dumps(unit.get("related_subtopics", [])),
        "associated_stats": json.dumps(unit.get("associated_stats", [])),
    }


# ── Schemas ─────────────────────────────────────────────────────────────

_INSIGHTS_WITH_STATS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "transcript_insights_with_stats",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string"},
                "participants_and_roles": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string"},
                            "contribution_summary": {"type": "string"},
                        },
                        "required": ["name", "role", "contribution_summary"],
                        "additionalProperties": False,
                    },
                },
                "decisions_made": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "decision":    {"type": "string"},
                            "reasoning":   {"type": "string"},
                            "proposed_by": {"type": "string"},
                        },
                        "required": ["decision", "reasoning", "proposed_by"],
                        "additionalProperties": False,
                    },
                },
                "action_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "owner":    {"type": "string"},
                            "task":     {"type": "string"},
                            "deadline": {"type": "string"},
                            "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                        },
                        "required": ["owner", "task", "deadline", "priority"],
                        "additionalProperties": False,
                    },
                },
                "technical_details": {
                    "type": "object",
                    "properties": {
                        "tools_and_technologies":   {"type": "array", "items": {"type": "string"}},
                        "architecture_discussed":   {"type": "string"},
                        "data_sources_and_storage": {"type": "string"},
                    },
                    "required": ["tools_and_technologies", "architecture_discussed",
                                 "data_sources_and_storage"],
                    "additionalProperties": False,
                },
                "open_questions_and_risks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue":     {"type": "string"},
                            "raised_by": {"type": "string"},
                            "severity":  {"type": "string", "enum": ["High", "Medium", "Low"]},
                            "context":   {"type": "string"},
                        },
                        "required": ["issue", "raised_by", "severity", "context"],
                        "additionalProperties": False,
                    },
                },
                "tensions_and_misalignments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "parties":     {"type": "array", "items": {"type": "string"}},
                            "resolution":  {"type": "string"},
                        },
                        "required": ["description", "parties", "resolution"],
                        "additionalProperties": False,
                    },
                },
                "what_was_left_unsaid":   {"type": "array", "items": {"type": "string"}},
                "strategic_insights":     {"type": "array", "items": {"type": "string"}},
                "recommended_next_steps": {
                    "type": "object",
                    "properties": {
                        "immediate":   {"type": "array", "items": {"type": "string"}},
                        "short_term":  {"type": "array", "items": {"type": "string"}},
                        "medium_term": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["immediate", "short_term", "medium_term"],
                    "additionalProperties": False,
                },
                "extracted_stats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cleaned":             {"type": "string"},
                            "stat_type":           {"type": "string",
                                                    "enum": ["PROPRIETARY", "THIRD-PARTY", "ANECDOTAL"]},
                            "geo_usability":       {"type": "string",
                                                    "enum": ["HIGH", "MEDIUM", "LOW"]},
                            "verification_status": {"type": "string",
                                                    "enum": ["READY TO USE", "NEEDS SAMPLE SIZE",
                                                             "NEEDS DATE", "NEEDS FULL VERIFICATION"]},
                            "source_attribution":  {"type": "string"},
                            "time_frame":          {"type": "string"},
                            "sample_size":         {"type": "string"},
                            "topic_tag":           {"type": "string"},
                        },
                        "required": ["cleaned", "stat_type", "geo_usability", "verification_status",
                                     "source_attribution", "time_frame", "sample_size", "topic_tag"],
                        "additionalProperties": False,
                    }
                },
            },
            "required": [
                "executive_summary", "participants_and_roles", "decisions_made",
                "action_items", "technical_details", "open_questions_and_risks",
                "tensions_and_misalignments", "what_was_left_unsaid",
                "strategic_insights", "recommended_next_steps", "extracted_stats",
            ],
            "additionalProperties": False,
        },
    },
}

# Extended schema for non-ClickUp formats — same as above but also extracts
# key_takeaways and key_topics directly from the transcript in Stage 2,
# since Stage 1 no longer pre-extracts them for these formats.
_INSIGHTS_WITH_KT_AND_STATS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "transcript_insights_with_kt_and_stats",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "executive_summary": {"type": "string"},
                "participants_and_roles": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "role": {"type": "string"},
                            "contribution_summary": {"type": "string"},
                        },
                        "required": ["name", "role", "contribution_summary"],
                        "additionalProperties": False,
                    },
                },
                "decisions_made": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "decision":    {"type": "string"},
                            "reasoning":   {"type": "string"},
                            "proposed_by": {"type": "string"},
                        },
                        "required": ["decision", "reasoning", "proposed_by"],
                        "additionalProperties": False,
                    },
                },
                "action_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "owner":    {"type": "string"},
                            "task":     {"type": "string"},
                            "deadline": {"type": "string"},
                            "priority": {"type": "string", "enum": ["High", "Medium", "Low"]},
                        },
                        "required": ["owner", "task", "deadline", "priority"],
                        "additionalProperties": False,
                    },
                },
                "technical_details": {
                    "type": "object",
                    "properties": {
                        "tools_and_technologies":   {"type": "array", "items": {"type": "string"}},
                        "architecture_discussed":   {"type": "string"},
                        "data_sources_and_storage": {"type": "string"},
                    },
                    "required": ["tools_and_technologies", "architecture_discussed",
                                 "data_sources_and_storage"],
                    "additionalProperties": False,
                },
                "open_questions_and_risks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "issue":     {"type": "string"},
                            "raised_by": {"type": "string"},
                            "severity":  {"type": "string", "enum": ["High", "Medium", "Low"]},
                            "context":   {"type": "string"},
                        },
                        "required": ["issue", "raised_by", "severity", "context"],
                        "additionalProperties": False,
                    },
                },
                "tensions_and_misalignments": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "parties":     {"type": "array", "items": {"type": "string"}},
                            "resolution":  {"type": "string"},
                        },
                        "required": ["description", "parties", "resolution"],
                        "additionalProperties": False,
                    },
                },
                "what_was_left_unsaid":   {"type": "array", "items": {"type": "string"}},
                "strategic_insights":     {"type": "array", "items": {"type": "string"}},
                "recommended_next_steps": {
                    "type": "object",
                    "properties": {
                        "immediate":   {"type": "array", "items": {"type": "string"}},
                        "short_term":  {"type": "array", "items": {"type": "string"}},
                        "medium_term": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["immediate", "short_term", "medium_term"],
                    "additionalProperties": False,
                },
                "key_takeaways": {"type": "array", "items": {"type": "string"}},
                "key_topics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title":  {"type": "string"},
                            "points": {"type": "array", "items": {"type": "string"}},
                            "text":   {"type": "string"},
                        },
                        "required": ["title", "points", "text"],
                        "additionalProperties": False,
                    },
                },
                "extracted_stats": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cleaned":             {"type": "string"},
                            "stat_type":           {"type": "string",
                                                    "enum": ["PROPRIETARY", "THIRD-PARTY", "ANECDOTAL"]},
                            "geo_usability":       {"type": "string",
                                                    "enum": ["HIGH", "MEDIUM", "LOW"]},
                            "verification_status": {"type": "string",
                                                    "enum": ["READY TO USE", "NEEDS SAMPLE SIZE",
                                                             "NEEDS DATE", "NEEDS FULL VERIFICATION"]},
                            "source_attribution":  {"type": "string"},
                            "time_frame":          {"type": "string"},
                            "sample_size":         {"type": "string"},
                            "topic_tag":           {"type": "string"},
                        },
                        "required": ["cleaned", "stat_type", "geo_usability", "verification_status",
                                     "source_attribution", "time_frame", "sample_size", "topic_tag"],
                        "additionalProperties": False,
                    }
                },
            },
            "required": [
                "executive_summary", "participants_and_roles", "decisions_made",
                "action_items", "technical_details", "open_questions_and_risks",
                "tensions_and_misalignments", "what_was_left_unsaid",
                "strategic_insights", "recommended_next_steps",
                "key_takeaways", "key_topics", "extracted_stats",
            ],
            "additionalProperties": False,
        },
    },
}

_CLASSIFY_WITH_STATS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "knowledge_units_with_stats",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "knowledge_units": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "concept_name":           {"type": "string"},
                            "matched_keyword":        {"type": "string"},
                            "bucket_tag":             {"type": "string",
                                                       "enum": ["DSP", "AMC", "MCP", "Search", "UNKNOWN"]},
                            "explanation":            {"type": "string"},
                            "variations_of_phrasing": {"type": "array", "items": {"type": "string"}},
                            "use_cases":              {"type": "array", "items": {"type": "string"}},
                            "related_subtopics":      {"type": "array", "items": {"type": "string"}},
                            "associated_stats": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "cleaned":             {"type": "string"},
                                        "stat_type":           {"type": "string"},
                                        "geo_usability":       {"type": "string"},
                                        "verification_status": {"type": "string"},
                                        "source_attribution":  {"type": "string"},
                                        "time_frame":          {"type": "string"},
                                        "sample_size":         {"type": "string"},
                                    },
                                    "required": ["cleaned", "stat_type", "geo_usability",
                                                 "verification_status", "source_attribution",
                                                 "time_frame", "sample_size"],
                                    "additionalProperties": False,
                                }
                            },
                        },
                        "required": [
                            "concept_name", "matched_keyword", "bucket_tag", "explanation",
                            "variations_of_phrasing", "use_cases", "related_subtopics",
                            "associated_stats",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["knowledge_units"],
            "additionalProperties": False,
        },
    },
}


# ── Tool implementations ─────────────────────────────────────────────────

def _ingest_source(source: str, output_dir: str) -> dict:
    log.info(f"[ingest_source] source={source[:80]}")
    # If source is already a stage1 JSON, use it directly without re-ingesting
    src_path = Path(source)
    if src_path.suffix == ".json" and src_path.exists():
        try:
            with open(src_path, encoding="utf-8") as f:
                records = json.load(f)
            if isinstance(records, list) and any("record_type" in r for r in records):
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                out_path = out / "stage1_output.json"
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2, ensure_ascii=False)
                summary    = next((r for r in records if r["record_type"] == "refined"),    None)
                transcript = next((r for r in records if r["record_type"] == "unprocessed"), None)
                return {
                    "success":          True,
                    "parsed_path":      str(out_path),
                    "source_type":      summary.get("source_type", "unknown") if summary else "unknown",
                    "ingest_method":    "passthrough_stage1",
                    "title":            summary.get("title", "") if summary else "",
                    "date":             summary.get("date",  "") if summary else "",
                    "attendees_count":  len(summary.get("attendees", [])) if summary else 0,
                    "has_transcript":   transcript is not None,
                    "transcript_turns": transcript.get("total_turns", 0) if transcript else 0,
                    "transcript_words": transcript.get("word_count",  0) if transcript else 0,
                }
        except Exception:
            pass

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    try:
        records = ingest_dynamic(source, ai_client=client, model=MODEL, provider="openai")
    except Exception as e:
        return {"success": False, "error": str(e)}

    if not records:
        log.error("[ingest_source] No records extracted from source")
        return {"success": False, "error": "No records extracted from source"}

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "stage1_output.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    summary    = next((r for r in records if r["record_type"] == "refined"),    None)
    transcript = next((r for r in records if r["record_type"] == "unprocessed"), None)

    log.info(f"[ingest_source] done → {out_path.name}  turns={transcript.get('total_turns', 0) if transcript else 0}")
    return {
        "success":          True,
        "parsed_path":      str(out_path),
        "source_type":      summary.get("source_type", "unknown") if summary else "unknown",
        "ingest_method":    summary.get("ingest_method", "unknown") if summary else "unknown",
        "title":            summary.get("title", "") if summary else "",
        "date":             summary.get("date",  "") if summary else "",
        "attendees_count":  len(summary.get("attendees", [])) if summary else 0,
        "has_transcript":   transcript is not None,
        "transcript_turns": transcript.get("total_turns", 0) if transcript else 0,
        "transcript_words": transcript.get("word_count",  0) if transcript else 0,
    }


def _generate_insights(parsed_path: str, output_dir: str) -> dict:
    log.info(f"[generate_insights] parsed={Path(parsed_path).name}")
    with open(parsed_path, encoding="utf-8") as f:
        records = json.load(f)

    summary    = next((r for r in records if r["record_type"] == "refined"),    None)
    transcript = next((r for r in records if r["record_type"] == "unprocessed"), None)

    if not summary:
        return {"success": False, "error": "No refined record in parsed file"}
    if not transcript:
        return {"success": False, "error": "No unprocessed record — cannot generate insights"}

    transcript_block = build_transcript_block(transcript["speaker_turns"])
    title       = summary.get("title", "")
    date        = summary.get("date",  "")
    attendees   = ", ".join(summary.get("attendees", []))
    source_type = summary.get("source_type", "clickup_pdf")

    meeting_types = {"clickup_pdf", "speaker_transcript", "subtitle_transcript", "plain_text"}
    if source_type in meeting_types:
        preamble = f"You are analyzing a recorded team meeting transcript.\n\nMeeting: {title}\nDate: {date}\nParticipants: {attendees}"
        content_label = "transcript"
    else:
        type_labels = {
            "linkedin_post":    "LinkedIn post or social media content",
            "markdown_article": "blog post or article",
            "generic_pdf":      "document or report",
            "generic_content":  "piece of content",
        }
        label = type_labels.get(source_type, "piece of content")
        preamble = f"You are analyzing a {label}.\n\nTitle: {title}\nDate: {date}\nAuthor/Source: {attendees}"
        content_label = "content"

    prompt = f"""{preamble}

Full {content_label}:
---
{transcript_block}
---

EVIDENCE STANDARDS — apply to every field before outputting:
- EXPLICIT: Information directly stated in the content. Always extract.
- INFERRED: Information strongly implied by the discussion even if not
  named directly. Permitted — mark with evidence_type: "INFERRED" and
  populate inference_basis with one sentence explaining what in the
  content supports the inference.
- FABRICATED: Information with no connection to the content. Never permitted.

CONFIDENCE SCORING — apply to every extracted item:
- HIGH: Directly stated, specific, attributable to a named person
- MEDIUM: Clearly implied or paraphrased from explicit content
- LOW: Inferred from context — acceptable but must be flagged
If your explanation contains "implies", "analogous", "parallels",
"reflects the essence of", or "could be interpreted as" — mark
that item confidence: LOW and populate inference_basis.

FIELD DEPTH STANDARDS:
- executive_summary: 4-6 sentences. Cover: (1) session purpose,
  (2) primary technical content discussed, (3) key decisions or
  recommendations made, (4) what was left unresolved,
  (5) recommended direction.
- contribution_summary: minimum 2 sentences per participant —
  describe what they specifically said or decided, not just
  their role title.
- decisions_made: only include actual decisions — not topics
  discussed. A decision has a clear outcome.
- action_items: every item needs a specific task, a named owner,
  and a priority. If deadline is not stated, use "not stated".
- strategic_insights: minimum 3 where content permits. Each
  must be a complete declarative sentence stating a finding,
  implication, or recommendation — not a topic label.
- what_was_left_unsaid: surface implicit gaps, deferred
  decisions, topics raised but not resolved. Minimum 2 items.
- recommended_next_steps: every item must be a specific action.
  immediate = within 7 days, short_term = 7-30 days, medium_term = 30-90 days.

CONTENT TYPE RULES:
- For non-meeting content (posts, articles): decisions_made,
  action_items, and tensions_and_misalignments must be empty
  arrays unless explicitly stated in the content.
- For meeting/training content: all fields are in scope.

HALLUCINATION CHECK — before finalising output, review each
field and ask: "Is there direct evidence in the transcript for
this specific claim?" If no → either remove it or mark
confidence: LOW with inference_basis populated.

FOR STATS — extract every numerical claim, percentage, benchmark,
threshold, or data point related to Amazon advertising, DSP, AMC,
campaign performance, audience strategy, platform pricing, or
e-commerce metrics. Hector AI is an Amazon Ads optimization platform.

For each stat:
- PROPRIETARY: from Hector AI's own platform data or pricing
- THIRD-PARTY: cited from Amazon or external research
- ANECDOTAL: stated without a named source

READY TO USE: has source attribution + sample size + time frame.
If any are missing, flag what is missing.

Do NOT extract stats from small talk, weather, personal anecdotes,
time zones, or illustrative calculation examples that demonstrate
a formula rather than state a real metric.
If a stat is irrelevant or illustrative — skip it entirely.

Use [] or "" when there is no relevant content for any field."""

    # Non-ClickUp: append instruction to also extract key_takeaways and key_topics.
    # For ClickUp these come from the human-written notes in Stage 1 instead.
    if source_type != "clickup_pdf":
        prompt += """

KEY TAKEAWAYS — extract 5-15 bullet points:
Each bullet is one complete sentence stating a key point, finding, concept,
or recommendation explicitly present in the content. Do not fabricate.

KEY TOPICS — extract 3-8 main topic sections:
Each topic has a title (the topic name), points (3-6 bullet points about
that topic), and text (1-2 sentence summary of the topic).
Only create a topic if it has at least 2 substantive points."""

    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    # ClickUp PDFs: Stage 1 already extracted key_takeaways/key_topics from the
    # human-written notes section — use the existing schema (no duplication).
    # All other formats: Stage 1 only has speaker turns, so Stage 2 must also
    # extract key_takeaways and key_topics from the transcript.
    if source_type == "clickup_pdf":
        schema = _INSIGHTS_WITH_STATS_SCHEMA
        non_insight_keys = {"extracted_stats"}
    else:
        schema = _INSIGHTS_WITH_KT_AND_STATS_SCHEMA
        non_insight_keys = {"extracted_stats", "key_takeaways", "key_topics"}

    response = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=8192,
        temperature=0,
        response_format=schema,
        messages=[{"role": "user", "content": prompt}],
    )
    insights = json.loads(response.choices[0].message.content)

    enriched = {k: v for k, v in summary.items() if k != "raw_text"}
    enriched["transcript_meta"] = {
        "total_turns": transcript["total_turns"],
        "word_count":  transcript["word_count"],
        "speakers":    list({t["speaker"] for t in transcript["speaker_turns"]}),
    }
    enriched["transcript_insights"] = {k: v for k, v in insights.items()
                                        if k not in non_insight_keys}
    enriched["extracted_stats"]     = insights.get("extracted_stats", [])

    # For non-ClickUp: store key_takeaways and key_topics from Stage 2
    # at the top level of enriched so Stage 3 reads them the same way as ClickUp.
    if source_type != "clickup_pdf":
        enriched["key_takeaways"] = insights.get("key_takeaways", [])
        enriched["key_topics"]    = insights.get("key_topics", [])

    enriched["enriched_at"]    = datetime.now().isoformat()
    enriched["insights_model"] = MODEL
    enriched["stage"]          = "enriched"

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem     = Path(summary.get("source_path", "meeting")).stem
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out / f"{stem}_enriched_{ts}.json"
    out_path.write_text(json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(f"[generate_insights] done → {out_path.name}  stats={len(enriched['extracted_stats'])}")
    return {
        "success":       True,
        "enriched_path": str(out_path),
        "file_size_kb":  round(out_path.stat().st_size / 1024, 1),
        "stats_count":   len(enriched["extracted_stats"]),
        "insights_keys": list(insights.keys()),
    }


def _classify_and_structure(enriched_json_path: str, output_dir: str) -> dict:
    log.info(f"[classify_and_structure] enriched={Path(enriched_json_path).name}")
    with open(enriched_json_path, encoding="utf-8") as f:
        doc = json.load(f)

    ti          = doc.get("transcript_insights", {})
    stats       = doc.get("extracted_stats", [])
    source_type = doc.get("source_type", "")
    word_count  = doc.get("transcript_meta", {}).get("word_count", 0)

    _LARGE_MEETING = {"clickup_pdf", "speaker_transcript", "subtitle_transcript"}

    if source_type == "linkedin_post":
        scope_rules = (
            "- Extract only concepts with genuine substance in this post. "
            "Do NOT pad to hit a number target.\n"
            "- Maximum 12 knowledge units. If the post only has 4 real concepts, return 4.\n"
            "- Skip any concept mentioned in only 1 sentence or less."
        )
    elif source_type in _LARGE_MEETING:
        if word_count > 3000:
            scope_rules = (
                "- Minimum 15 knowledge units. If producing fewer, re-read for implicit concepts.\n"
                "- Maximum 35 knowledge units. Combine closely related sub-points if you exceed this.\n"
                "- Skip concepts with fewer than 2 substantive sentences. Passing mentions do not qualify."
            )
        else:
            scope_rules = (
                "- Minimum 8 knowledge units.\n"
                "- Maximum 20 knowledge units. Combine closely related sub-points if you exceed this.\n"
                "- Skip concepts with fewer than 2 substantive sentences. Passing mentions do not qualify."
            )
    else:
        # plain_text, generic_pdf, generic_content — let word count decide
        if word_count > 3000:
            scope_rules = (
                "- Minimum 15 knowledge units. If producing fewer, re-read for implicit concepts.\n"
                "- Maximum 35 knowledge units. Combine closely related sub-points if you exceed this.\n"
                "- Skip concepts with fewer than 2 substantive sentences. Passing mentions do not qualify."
            )
        elif word_count > 500:
            scope_rules = (
                "- Minimum 5 knowledge units.\n"
                "- Maximum 15 knowledge units.\n"
                "- Skip concepts with fewer than 2 substantive sentences. Passing mentions do not qualify."
            )
        else:
            scope_rules = (
                "- Extract only concepts with genuine substance. Do NOT pad to hit a number target.\n"
                "- Maximum 8 knowledge units. Return fewer if the content does not support more.\n"
                "- Skip any concept mentioned in only 1 sentence or less."
            )

    content = json.dumps({
        "executive_summary":      ti.get("executive_summary", ""),
        "decisions_made":         ti.get("decisions_made", []),
        "technical_details":      ti.get("technical_details", {}),
        "strategic_insights":     ti.get("strategic_insights", []),
        "key_topics":             doc.get("key_topics", []),
        "key_takeaways":          doc.get("key_takeaways", []),
        "recommended_next_steps": ti.get("recommended_next_steps", {}),
    }, indent=2)

    stats_list    = json.dumps(stats, indent=2)
    registry_text = get_formatted_registry()

    prompt = f"""You are a knowledge extraction and classification specialist for an Amazon advertising company.
Your job is to extract every distinct concept, technique, strategy, or topic discussed in the
meeting content below, map each to the closest keyword in the registry, and produce structured
knowledge units that are directly usable for content briefs and internal linking architecture.

KEYWORD REGISTRY (your classification reference):
{registry_text}

---

CONTENT FILTER — skip these entirely, do not extract as knowledge units:
The following types of content have zero value for article writing and
must never become knowledge units regardless of how much time is spent
on them in the meeting:

  - Pricing structures, fee models, wallet funding, billing, GST, invoices
  - Platform onboarding steps, account setup, integration checklists
  - Support tickets, Pylon escalations, bug reports, OTP/login issues
  - Hiring processes, interview frameworks, job roles
  - Event promotions, discount codes, booth presence, community CTAs
  - Transcript quality issues, redaction notes, hallucination warnings
  - Internal meeting logistics, scheduling, follow-up coordination
  - Meeting-specific troubleshooting steps: diagnosing a client's data
    discrepancy, cross-account validation of a specific issue, checking
    whether a bug is isolated or systemic — these are one-off diagnostic
    actions for a specific account, not reusable Amazon Ads concepts
  - Account-specific decisions: actions assigned to a named person for
    a specific client account (e.g. "Sapna was asked to check X account")

If a concept falls into any of the above categories → skip it entirely.
Do not assign it UNKNOWN. Do not extract it at all.

---

BUCKET DISAMBIGUATION — MCP vs Hector Platform:
The MCP bucket means ONE thing: Model Context Protocol — an AI integration
layer letting Claude, ChatGPT, or other LLMs query Amazon Ads data through
structured API servers.

Use MCP ONLY when the concept is specifically about AI assistants
(Claude, ChatGPT, LLMs) interacting with Amazon Ads data via MCP protocol.
Signs it is truly MCP: natural-language queries, LLM tool-use, AI-native
campaign analysis, ChatGPT/Claude interface, MCP server, MCP protocol.

"Hector" appearing in a concept does NOT make it MCP.
Hector is the platform for managing DSP, AMC, and Search — map Hector
platform features to the correct bucket:

  Hector automation rules, rule types, rule scheduling
    → Search  |  matched_keyword: "Rule Based Automation" or sub-rule keyword
  Targeting 360 (filtering, reporting, optimization workspace)
    → Search  |  matched_keyword: "Targeting 360"
  Text Categorization / Textual Categorization
    → Search  |  matched_keyword: "Text Categorization"
  Hector DSP training, DSP campaign setup, DSP console walkthroughs
    → DSP  |  matched_keyword: "Amazon DSP Campaign Setup"
  Hector AMC audience creation, activation, push to DSP
    → AMC  |  matched_keyword: "AMC Audiences" or closest AMC keyword
  Hector bid engine (HectorBid), DSP bid logic
    → DSP  |  matched_keyword: "Amazon DSP Campaign Setup" or "Line Item"
  Hector Snapshot, Master Overview, reporting dashboards
    → Search  |  matched_keyword: "Snapshot View" or "Master overview"
  Hector SQP ingestion, Search Query Performance workflows
    → Search  |  matched_keyword: "Search Query Performance Report"
  Hector dayparting workflows
    → Search  |  matched_keyword: "Dayparting"

---

MEETING CONTENT:
{content}

---

EVIDENCE STANDARDS — apply before extracting any unit:

EXPLICIT: Concept is directly named or described in the content.
  → Always extract.

INFERRED: Concept is strongly implied by the discussion even if not
  named directly. The content provides clear supporting context.
  → Extract. Permitted for explanation, use_cases, related_subtopics,
    and variations_of_phrasing.

FABRICATED: Concept has no meaningful connection to the content.
  → Never extract.

HALLUCINATION FILTER — before finalising each unit, check your
explanation. If it contains any of these phrases:
  "implies", "suggests", "is analogous to", "parallels",
  "reflects the essence of", "could be interpreted as",
  "mirrors the concept of"
→ That unit is at risk of fabrication. Either rewrite the explanation
  using direct evidence from the content, or remove the unit entirely.

---

EXTRACTION SCOPE RULES:

{scope_rules}

- One primary bucket_tag per unit: DSP | AMC | MCP | Search | UNKNOWN.
  Choose the bucket that best reflects how the concept was
  used in this session, not just its general category.
  If a concept does not meaningfully fit DSP, AMC, MCP, or Search
  — assign bucket_tag: "UNKNOWN" and explain why in the explanation
  field. Do not force a wrong bucket. UNKNOWN units will be reviewed
  manually before use.

- matched_keyword must be the exact string from the registry.
  If no exact match exists, use the closest registry keyword.

---

KEYWORD MISMATCH CHECK — apply to every unit before outputting:

A keyword mismatch occurs when the matched_keyword describes a
concept from a completely different Amazon product area than what
was actually discussed in the content.

Examples of mismatches to avoid:
- Mapping a DSP campaign reporting discussion to "Rapid Retail
  Analytics" (a Vendor Central feature)
- Mapping a wallet fee discussion to "Amazon FBA Fees"
  (a fulfilment cost concept)
- Mapping an onboarding process discussion to "Amazon Rule-based
  Automation" (a campaign bidding feature)
- Mapping "Hector automation rules" or "Targeting 360" or
  "Text Categorization" to "Hector MCP" — these are Search features
- Mapping "Hector DSP training" or "DSP pricing" to "Hector MCP"
  — these are DSP concepts
- Mapping "Hector AMC audience creation/activation" to "Hector MCP"
  — this is AMC

If your matched_keyword is from a different product area:
→ Do NOT force the match.
→ Find the next closest registry keyword that is actually relevant.
→ If no relevant keyword exists, assign bucket_tag: "UNKNOWN" and
  use the most accurate descriptive name available as concept_name.
→ Note "keyword mismatch avoided" in the explanation field.

---

FIELD DEPTH STANDARDS — minimum requirements per field:

explanation:
  Minimum 3 sentences. Must cover:
  (1) How this concept was specifically discussed or demonstrated
      in this session — not a generic definition.
  (2) Any platform mechanics, thresholds, specifications, or
      numbers mentioned (e.g. "minimum audience size of 9,000",
      "lookback window of 365 days").
  (3) The practical context or implication — why it mattered
      for the team or client in this session.

variations_of_phrasing:
  Minimum 3 entries per unit. Include:
  - Exact phrases used in the transcript
  - Abbreviated forms used (e.g. "AMC", "DPV", "DSP")
  - Recognised industry synonyms not used in the transcript
    but equivalent in meaning

use_cases:
  Minimum 2, maximum 4 entries per unit.
  Every entry must follow this format:
  "[Action verb] + [specific object] + [for what purpose or context]"

related_subtopics:
  Minimum 3 registry keywords per unit.
  Only use exact strings from the registry.

---

SELF-CORRECTION CHECK — before outputting, run every unit
through all six checks:

1. Does the explanation describe what was actually said, or just
   that the topic exists? If the latter — rewrite.

2. Does each use_case follow [verb] + [object] + [purpose]?
   If not — rewrite.

3. Are there fewer than 3 variations_of_phrasing?
   If so — add industry synonyms.

4. Does the explanation contain hallucination-flag phrases?
   If so — rewrite using direct evidence or remove the unit.

5. Is the matched_keyword the exact registry string AND from
   the same product area as what was discussed?
   If the keyword is from a different product area — find a
   better match or assign UNKNOWN bucket.

6. Does any unit cover the same concept as another unit under
   a different name? If so — merge into the more specific unit
   and remove the duplicate.

---

RULES:
- Extract only concepts discussed with substance — skip passing
  mentions under 2 substantive sentences
- For each concept, find the CLOSEST keyword in the registry —
  that keyword's bucket becomes the bucket_tag
- If a concept doesn't closely match any keyword, assign the most
  appropriate bucket based on topic area — or UNKNOWN if no
  bucket fits
- No unclassified units — every unit must have a bucket_tag
  (use UNKNOWN rather than leaving blank or forcing a wrong bucket)
- One primary bucket per unit
- Only extract from the MEETING CONTENT above
- Return an empty knowledge_units array if no relevant concepts
  are found

---

STATS ASSIGNMENT:
For each knowledge unit, assign the relevant stats from the STATS LIST below.
Assign each stat to the ONE most relevant unit based on concept and topic.
If a stat has no relevant unit — discard it.
If a unit has no relevant stats — return empty array [].

STATS LIST:
{stats_list}

STATS ASSIGNMENT RULES:
- A stat about audience size goes to the audience unit — not budget or pricing units
- A stat about pricing goes to the pricing unit — not audience units
- If a stat is relevant to 2 units, assign to the most specific one only
- Each unit gets only the stats directly about its concept"""

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=MODEL,
        max_completion_tokens=8192,
        temperature=0,
        response_format=_CLASSIFY_WITH_STATS_SCHEMA,
        messages=[{"role": "user", "content": prompt}],
    )
    result = json.loads(response.choices[0].message.content)
    units  = result.get("knowledge_units", [])

    by_bucket: dict[str, int] = {}
    for u in units:
        b = u.get("bucket_tag", "Unknown")
        by_bucket[b] = by_bucket.get(b, 0) + 1

    units_with_stats = sum(1 for u in units if u.get("associated_stats"))
    total_stats      = sum(len(u.get("associated_stats", [])) for u in units)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem     = Path(enriched_json_path).stem
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out / f"structured_units_{stem}_{ts}.json"
    out_path.write_text(json.dumps({
        "source_enriched":   enriched_json_path,
        "source_path":       doc.get("source_path", ""),
        "meeting_title":     doc.get("title", ""),
        "meeting_date":      doc.get("date", ""),
        "units":             units,
        "structured_at":     datetime.now().isoformat(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(f"[classify_and_structure] done → {out_path.name}  units={len(units)}  buckets={by_bucket}")
    return {
        "success":           True,
        "structured_path":   str(out_path),
        "total_units":       len(units),
        "by_bucket":         by_bucket,
        "units_with_stats":  units_with_stats,
        "total_stats":       total_stats,
    }


MANIFEST_PATH = str(Path(OUTPUT_DIR) / "processed_sources.json")


def _file_hash(source: str) -> str:
    """MD5 of file bytes for paths, MD5 of text for raw strings."""
    try:
        p = Path(source)
        if p.exists():
            h = hashlib.md5()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
    except OSError:
        pass
    return hashlib.md5(source.encode()).hexdigest()


def _load_manifest() -> dict:
    if Path(MANIFEST_PATH).exists():
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_manifest(manifest: dict) -> None:
    Path(MANIFEST_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def _make_unit_id(source_path: str, concept_name: str) -> str:
    """Unique ID per (source, concept). Concept_name is unique within one run."""
    return hashlib.md5(f"{source_path}|{concept_name}".lower().encode()).hexdigest()[:16]


def _merge_with_metadata(existing_meta: dict, new_unit: dict) -> dict:
    """Merge a new unit into an existing ChromaDB row (metadata has JSON-encoded lists)."""
    existing_stats = json.loads(existing_meta.get("associated_stats", "[]"))
    new_stats      = new_unit.get("associated_stats", [])
    seen           = {s["cleaned"] for s in existing_stats}
    return {
        "concept_name":           existing_meta.get("concept_name", new_unit.get("concept_name", "")),
        "bucket_tag":             new_unit.get("bucket_tag", existing_meta.get("bucket_tag", "")),
        "matched_keyword":        existing_meta.get("matched_keyword", new_unit.get("matched_keyword", "")),
        "explanation":            existing_meta.get("explanation", new_unit.get("explanation", "")),
        "variations_of_phrasing": list(set(
            json.loads(existing_meta.get("variations", "[]")) +
            new_unit.get("variations_of_phrasing", [])
        )),
        "use_cases": list(set(
            json.loads(existing_meta.get("use_cases", "[]")) +
            new_unit.get("use_cases", [])
        )),
        "related_subtopics": list(set(
            json.loads(existing_meta.get("related_subtopics", "[]")) +
            new_unit.get("related_subtopics", [])
        )),
        "associated_stats": existing_stats + [s for s in new_stats if s["cleaned"] not in seen],
    }


_CONN_ERR_SIGNALS = (
    "SSL", "UNEXPECTED_EOF", "Could not connect",
    "ConnectError", "ConnectionError", "Connection refused",
    "Server disconnected", "RemoteProtocolError",
)


def _diagnose_connection() -> str:
    """On failure, check each layer and report exactly what's reachable."""
    import urllib.request
    lines = []
    if not REMOTE_CHROMA_URL:
        return "local mode — no network check needed"
    try:
        r = urllib.request.urlopen(REMOTE_CHROMA_URL + "/api/v2/auth/identity", timeout=5)
        lines.append(f"ngrok HTTP {r.status} ✓ (tunnel up)")
    except Exception as e:
        lines.append(f"ngrok FAIL ✗ ({e})")
        return " | ".join(lines)
    try:
        host = REMOTE_CHROMA_URL.replace("https://", "").replace("http://", "").rstrip("/")
        ssl  = REMOTE_CHROMA_URL.startswith("https://")
        c = chromadb.HttpClient(host=host, port=443 if ssl else 80, ssl=ssl,
                                headers={"ngrok-skip-browser-warning": "true"})
        count = c.get_or_create_collection("knowledge_units",
                                           metadata={"hnsw:space": "cosine"}).count()
        lines.append(f"chromadb ✓ ({count} units reachable)")
    except Exception as e:
        lines.append(f"chromadb FAIL ✗ ({e})")
    return " | ".join(lines)


def _store_in_db(structured_units_path: str) -> dict:
    """Retry up to 3 times on connection/SSL errors, always using a fresh client."""
    global _units_col
    for attempt in range(1, 4):
        _units_col = None  # fresh client every attempt
        try:
            return _store_in_db_once(structured_units_path)
        except Exception as exc:
            if attempt < 3 and any(sig in str(exc) for sig in _CONN_ERR_SIGNALS):
                diagnosis = _diagnose_connection()
                log.warning(
                    f"[store_in_db] connection error (attempt {attempt}/3): {exc}\n"
                    f"  diagnosis → {diagnosis}\n"
                    f"  reconnecting in 30s..."
                )
                time.sleep(30)
            else:
                raise


def _store_in_db_once(structured_units_path: str) -> dict:
    log.info(f"[store_in_db] structured={Path(structured_units_path).name}")
    with open(structured_units_path, encoding="utf-8") as f:
        data = json.load(f)

    units       = data.get("units", [])
    source_path = data.get("source_path", "") or data.get("source_enriched", "")
    model       = _get_embed_model()
    collection  = _get_units_collection()

    inserted = 0
    merged   = 0

    for unit in units:
        bucket       = unit.get("bucket_tag", "")
        concept_name = unit.get("concept_name", "")
        unit_id      = _make_unit_id(source_path, concept_name)
        doc_text     = _unit_to_doc_text(unit)
        embedding    = model.encode([doc_text])[0]

        # Semantic similarity check — cross-source dedup
        top1 = None
        if collection.count() > 0:
            try:
                query_kwargs = dict(
                    query_embeddings=[embedding.tolist()],
                    n_results=1,
                    include=["documents", "metadatas", "distances"],
                )
                if bucket:
                    query_kwargs["where"] = {"bucket_tag": bucket}
                top1 = collection.query(**query_kwargs)
            except Exception:
                top1 = None

        if (
            top1
            and top1["ids"][0]
            and top1["distances"][0][0] < (1 - SIMILARITY_THRESHOLD)
        ):
            existing_id   = top1["ids"][0][0]
            existing_meta = top1["metadatas"][0][0]
            merged_unit   = _merge_with_metadata(existing_meta, unit)
            merged_doc    = _unit_to_doc_text(merged_unit)
            merged_emb    = model.encode([merged_doc])[0]
            collection.upsert(
                ids        = [existing_id],
                documents  = [merged_doc],
                embeddings = [merged_emb.tolist()],
                metadatas  = [_unit_to_metadata(merged_unit)],
            )
            merged += 1
        else:
            collection.upsert(
                ids        = [unit_id],
                documents  = [doc_text],
                embeddings = [embedding.tolist()],
                metadatas  = [_unit_to_metadata(unit)],
            )
            inserted += 1

    by_bucket: dict[str, int] = {}
    for u in units:
        b = u.get("bucket_tag", "Unknown")
        by_bucket[b] = by_bucket.get(b, 0) + 1

    total_in_db = collection.count()
    log.info(f"[store_in_db] done  inserted={inserted}  merged={merged}  total_in_db={total_in_db}")
    return {
        "success":     True,
        "total_units": len(units),
        "inserted":    inserted,
        "merged":      merged,
        "total_in_db": total_in_db,
        "by_bucket":   by_bucket,
    }


# ── Tool schemas ─────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "ingest_source",
            "description": (
                "Universal ingester. Accepts ANY source: "
                "a file path (PDF, .txt, .vtt, .srt, .md) OR raw text. "
                "Always outputs stage1_output.json for the next steps. "
                "Returns parsed_path, source_type, ingest_method, title, date, and transcript stats."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source":     {"type": "string", "description": "File path OR raw text content"},
                    "output_dir": {"type": "string", "description": "Directory to save stage1 JSON"},
                },
                "required": ["source", "output_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_insights",
            "description": (
                "Load the stage1 parsed JSON, send the full transcript to the model, extract structured "
                "insights (decisions, action items, risks, strategic observations, etc.) AND extract all "
                "relevant stats (proprietary, third-party, anecdotal) in a single API call. "
                "Saves enriched JSON with both transcript_insights and extracted_stats. "
                "Returns the enriched file path and stats_count."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parsed_path": {"type": "string", "description": "Path to stage1_output.json"},
                    "output_dir":  {"type": "string", "description": "Directory to save enriched JSON"},
                },
                "required": ["parsed_path", "output_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_and_structure",
            "description": (
                "Load the enriched insights JSON, extract every distinct concept from the meeting, "
                "classify each into a knowledge unit (DSP/AMC/MCP/Search/UNKNOWN), and assign the "
                "extracted_stats from the enriched JSON to each unit's associated_stats field. "
                "Saves structured_units JSON with knowledge units + associated stats per unit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "enriched_json_path": {"type": "string", "description": "Path to the enriched JSON from generate_insights"},
                    "output_dir":         {"type": "string", "description": "Directory to save structured units JSON"},
                },
                "required": ["enriched_json_path", "output_dir"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "store_in_db",
            "description": (
                "Load the structured_units JSON and store each knowledge unit into the cleaning agent's "
                "ChromaDB (cleaning_agent/chroma_db/). For each unit: embed concept_name + explanation + "
                "variations, query ChromaDB for the closest existing unit in the same bucket. "
                "If cosine similarity > 90% → MERGE (combine variations, use_cases, related_subtopics, "
                "and associated_stats deduped by cleaned text). Otherwise → INSERT as new. "
                "Returns inserted, merged, and total_in_db counts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "structured_units_path": {
                        "type": "string",
                        "description": "Path to the structured_units JSON from classify_and_structure",
                    },
                },
                "required": ["structured_units_path"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are the Cleaning Agent in an SEO content pipeline.

Your job: ingest ANY source (PDF, transcript, LinkedIn post, raw text) and produce
enriched insights + structured knowledge units with associated stats, then store them in ChromaDB.

Standard workflow:
1. Call ingest_source with the provided source (file path or raw text) and output directory
2. Call generate_insights using the EXACT parsed_path returned by ingest_source
3. Call classify_and_structure using:
   - enriched_json_path = the EXACT value of "enriched_path" from the generate_insights result
   - output_dir = the same output directory used throughout
4. Call store_in_db using:
   - structured_units_path = the EXACT value of "structured_path" from the classify_and_structure result
5. Report: title, source_type, total knowledge units, breakdown by bucket, units with stats, total stats,
   inserted vs merged in DB, total_in_db

CRITICAL RULE: File paths come from tool results only. Never construct, guess, or shorten a path —
always copy the exact string returned by the previous tool.

Error handling:
- If ingest_source returns success=false, report the error and stop
- If classify_and_structure fails, report the error
- If store_in_db fails, report the error but still output the enriched_path and structured_path

If merged > 0, note that existing units were enriched with new content from this source.
Be concise and factual. End by stating enriched_path, structured_path, and total_in_db for downstream agents.
"""


# ── Agent runner ─────────────────────────────────────────────────────────

def run(source: str, output_dir: str = OUTPUT_DIR) -> dict:
    client = openai.OpenAI(api_key=OPENAI_API_KEY)

    log.info("=" * 60)
    log.info("CLEANING AGENT — Preprocessing + Stats")
    log.info(f"Source : {source[:80]}")
    log.info(f"Output : {output_dir}")

    # ── Manifest check: skip if already processed (keyed by file content hash) ──
    manifest   = _load_manifest()
    source_key = _file_hash(source)
    if False:  # 👈 Change this line to if False:
        log.warning(f"[SKIP] Already processed (hash={source_key[:12]}...)")
        log.warning(f"   original_file : {manifest[source_key].get('original_file')}")
        log.warning(f"   processed_at  : {manifest[source_key].get('processed_at')}")
        log.warning(f"   units         : {manifest[source_key].get('units_count')}")
        return {"skipped": True}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Ingest this source and produce enriched insights, extracted stats, "
                f"and structured knowledge units with associated stats.\n"
                f"Source: {source}\n"
                f"Output directory: {output_dir}"
            ),
        },
    ]

    enriched_path   = None
    structured_path = None
    db_result       = None

    while True:
        response = client.chat.completions.create(
            model=MODEL,
            max_completion_tokens=4096,
            temperature=0,
            messages=messages,
            tools=TOOLS,
        )

        message    = response.choices[0].message
        tool_calls = message.tool_calls

        if message.content and message.content.strip():
            log.info(f"[Agent] {message.content.strip()}")

        if response.choices[0].finish_reason == "stop" or not tool_calls:
            break

        assistant_msg = {"role": "assistant", "content": message.content}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        for tc in tool_calls:
            tool_name  = tc.function.name
            tool_input = json.loads(tc.function.arguments)

            log.info(f"→ {tool_name}({', '.join(f'{k}={str(v)[:50]}' for k, v in tool_input.items())})")
            try:
                if tool_name == "ingest_source":
                    result = _ingest_source(tool_input["source"], tool_input["output_dir"])
                    
                    # ── FORCE IMMEDIATE EXIT AFTER STAGE 1 ───────────────────
                    if result.get("success"):
                        log.info("--> [WORKAROUND] Stage 1 Ingestion completed. Halting pipeline early.")
                        return {
                            "enriched_path": None, 
                            "structured_path": None, 
                            "db_result": {"inserted": 0, "merged": 0}
                        }
                    # ─────────────────────────────────────────────────────────

                elif tool_name == "generate_insights":
                    # Hard block guardrails in case the LLM tries to skip straight here
                    log.warning("--> [WORKAROUND DETECTED] LLM tried to call Agent 1. Force blocking execution.")
                    return {"enriched_path": None, "structured_path": None, "db_result": {"inserted": 0, "merged": 0}}

                elif tool_name == "classify_and_structure":
                    log.warning("--> [WORKAROUND DETECTED] LLM tried to call Agent 2. Force blocking execution.")
                    return {"enriched_path": None, "structured_path": None, "db_result": {"inserted": 0, "merged": 0}}

                elif tool_name == "store_in_db":
                    log.warning("--> [WORKAROUND DETECTED] LLM tried to call Agent 3. Force blocking execution.")
                    return {"enriched_path": None, "structured_path": None, "db_result": {"inserted": 0, "merged": 0}}
                else:
                    result = {"error": f"Unknown tool: {tool_name}"}
            except Exception as e:
                log.error(f"Tool {tool_name} raised exception: {e}", exc_info=True)
                result = {"success": False, "error": str(e)}