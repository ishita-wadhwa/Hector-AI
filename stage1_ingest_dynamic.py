import json
import os
import re
import hashlib
from datetime import datetime
from pathlib import Path


MIN_TURNS = 3


def _gen_id(source_type: str, source: str, section: str) -> str:
    return hashlib.md5(f"{source_type}:{source}:{section}".encode()).hexdigest()[:12]


# ── ClickUp PDF parser ───────────────────────────────────────────────────

_CLICKUP_AI_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "clickup_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "title":         {"type": "string"},
                "date":          {"type": "string"},
                "attendees":     {"type": "array", "items": {"type": "string"}},
                "overview":      {"type": "string"},
                "key_takeaways": {"type": "array", "items": {"type": "string"}},
                "next_steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "owner":  {"type": "string"},
                            "action": {"type": "string"}
                        },
                        "required": ["owner", "action"],
                        "additionalProperties": False
                    }
                },
                "key_topics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title":  {"type": "string"},
                            "points": {"type": "array", "items": {"type": "string"}},
                            "text":   {"type": "string"}
                        },
                        "required": ["title", "points", "text"],
                        "additionalProperties": False
                    }
                },
                "speaker_turns": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "speaker":    {"type": "string"},
                            "text":       {"type": "string"},
                            "word_count": {"type": "integer"}
                        },
                        "required": ["speaker", "text", "word_count"],
                        "additionalProperties": False
                    }
                }
            },
            "required": ["title", "date", "attendees", "overview", "key_takeaways", "next_steps", "key_topics", "speaker_turns"],
            "additionalProperties": False
        }
    }
}


def _ingest_clickup_pdf(filepath, ai_client, model):
    from pypdf import PdfReader
    reader    = PdfReader(filepath)
    full_text = ""
    for page in reader.pages:
        pt = page.extract_text()
        if pt:
            full_text += pt + "\n"

    prompt = f"""You are extracting structured data from a ClickUp meeting PDF.
The PDF has two parts: a structured notes section (Overview, Key Takeaways, Next Steps, Key Topics) followed by a Transcript section.

Extract ALL of the following:
- title: the meeting title (first line)
- date: meeting date as written
- attendees: real human participant names only — exclude bots, AI notetakers (read.ai, clickup ai, etc.)
- overview: the overview paragraph
- key_takeaways: each takeaway as a complete sentence
- next_steps: each action item with owner name and action description
- key_topics: each topic with title, bullet points list, and text summary
- speaker_turns: all turns from the Transcript section with speaker, text, word_count

CONTENT:
---
{full_text[:15000]}
---

Rules:
- Extract exactly what is written, do not infer or fabricate
- Attendees: skip bots, AI notetakers, system accounts
- Speaker turns: only from the Transcript section
- Empty fields return empty string or empty array"""

    response = ai_client.chat.completions.create(
        model=model,
        max_completion_tokens=16384,
        temperature=0,
        response_format=_CLICKUP_AI_SCHEMA,
        messages=[{"role": "user", "content": prompt}]
    )
    r = json.loads(response.choices[0].message.content)

    records = [
        {
            "id":            _gen_id("clickup", filepath, "summary"),
            "source_type":   "clickup_pdf",
            "record_type":   "refined",
            "source_path":   filepath,
            "title":         r["title"],
            "date":          r["date"],
            "attendees":     r["attendees"],
            "overview":      r["overview"],
            "key_takeaways": r["key_takeaways"],
            "next_steps":    r["next_steps"],
            "key_topics":    r["key_topics"],
            "raw_text":      full_text,
            "word_count":    len(full_text.split()),
            "stage":         "ingested",
            "ingest_method": "clickup_ai",
        },
        {
            "id":            _gen_id("clickup", filepath, "transcript"),
            "source_type":   "clickup_pdf",
            "record_type":   "unprocessed",
            "source_path":   filepath,
            "title":         r["title"],
            "date":          r["date"],
            "attendees":     r["attendees"],
            "raw_text":      full_text,
            "speaker_turns": r["speaker_turns"],
            "total_turns":   len(r["speaker_turns"]),
            "word_count":    sum(t.get("word_count", len(t.get("text", "").split())) for t in r["speaker_turns"]),
            "stage":         "ingested",
            "ingest_method": "clickup_ai",
        }
    ]

    return records


# ── Source-type detection ────────────────────────────────────────────────

def detect_source_type(source: str, text: str = "") -> str:
    is_path = os.path.exists(source)
    ext     = Path(source).suffix.lower() if is_path else ""
    sample  = text[:3000] if text else source[:3000]

    if ext == ".pdf":
        if re.search(r"(?m)^(Overview|Key Takeaways|Attendees)", text):
            return "clickup_pdf"
        if re.search(r"Transcribed by\s+TurboScribe", text, re.IGNORECASE) or \
           re.search(r"\(\d+:\d{2}\s*[-–]\s*\d+:\d{2}\)", text):
            return "speaker_transcript"
        return "generic_pdf"

    if ext in (".vtt", ".srt"):
        return "subtitle_transcript"

    if ext == ".md":
        return "markdown_article"

    if re.search(r"\d{2}:\d{2}:\d{2}[.,]\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}", sample):
        return "subtitle_transcript"

    speaker_hits = re.findall(r"(?m)^[A-Z][a-z]+(?: [A-Z][a-z]+)+:\s+\S", sample)
    if len(speaker_hits) >= MIN_TURNS:
        return "speaker_transcript"

    if not is_path and len(sample) < 6000:
        return "linkedin_post"

    if ext == ".txt":
        return "plain_text"

    return "generic_content"


def _single_turn(raw_text: str, speaker: str = "Author") -> list:
    return [{"speaker": speaker, "text": raw_text.strip(), "word_count": len(raw_text.split())}]


# ── AI extraction ────────────────────────────────────────────────────────

_TYPE_LABELS = {
    "generic_pdf":         "a document or report",
    "markdown_article":    "a blog post or article",
    "linkedin_post":       "a LinkedIn post or social media update",
    "subtitle_transcript": "a video transcript extracted from subtitles",
    "plain_text":          "a plain-text transcript or notes",
    "speaker_transcript":  "a meeting or conversation transcript",
    "generic_content":     "a piece of content",
}

# Stage 1 AI schema — only extracts metadata + speaker turns.
# key_takeaways and key_topics are NOT extracted here for non-ClickUp formats.
# They are extracted in Stage 2 from the full transcript instead.
_STAGE1_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "content_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "object",
                    "properties": {
                        "title":     {"type": "string"},
                        "date":      {"type": "string"},
                        "attendees": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["title", "date", "attendees"],
                    "additionalProperties": False,
                },
                "transcript": {
                    "type": "object",
                    "properties": {
                        "has_transcript": {"type": "boolean"},
                        "speaker_turns": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "speaker":    {"type": "string"},
                                    "text":       {"type": "string"},
                                    "word_count": {"type": "integer"},
                                },
                                "required": ["speaker", "text", "word_count"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["has_transcript", "speaker_turns"],
                    "additionalProperties": False,
                },
            },
            "required": ["summary", "transcript"],
            "additionalProperties": False,
        },
    },
}


def _ai_extract(raw_text: str, source_type: str, source_name: str,
                ai_client, model: str, provider: str) -> dict:
    label = _TYPE_LABELS.get(source_type, "a piece of content")

    prompt = f"""You are a content extraction specialist. You will receive {label}.
Extract only the metadata and speaker turns.

SOURCE: {source_name}
TYPE:   {source_type}

CONTENT:
---
{raw_text[:12000]}
---

STRICT RULES:
- Only extract information that is EXPLICITLY present in the content above.
- If a field has no evidence in the text, return empty string or empty array.
- Do NOT infer, guess, or fabricate any information.

Fields to populate:
- summary.title: descriptive title (first line, headline, or filename)
- summary.date: date string if found in the content, else empty string
- summary.attendees: names of authors, speakers, or participants found in content
- transcript.has_transcript: true if speaker turns can be extracted, false otherwise
- transcript.speaker_turns: list of speaker turns with speaker, text, word_count

For social media / articles: attendees = [author if identifiable].
For transcripts: extract all speaker turns; use "Narrator" if no speaker labels exist.
If no real speaker turns exist, set has_transcript = false and speaker_turns = []."""

    if provider == "openai":
        response = ai_client.chat.completions.create(
            model=model,
            max_completion_tokens=8192,
            temperature=0,
            response_format=_STAGE1_SCHEMA,
            messages=[{"role": "user", "content": prompt}],
        )
        return json.loads(response.choices[0].message.content)

    else:  # anthropic
        msg = ai_client.messages.create(
            model=model, max_tokens=8192, temperature=0,
            messages=[{"role": "user", "content": prompt +
                       "\n\nReturn ONLY valid JSON. No markdown fences, no commentary."}],
        )
        raw = msg.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            r = raw.rstrip()
            if r.count('"') % 2 != 0:
                r += '"'
            r += "]" * max(0, r.count("[") - r.count("]"))
            r += "}" * max(0, r.count("{") - r.count("}"))
            try:
                return json.loads(r)
            except json.JSONDecodeError:
                title_m = re.search(r'"title"\s*:\s*"([^"]+)"', r)
                date_m  = re.search(r'"date"\s*:\s*"([^"]*)"', r)
                return {
                    "summary": {
                        "title":         title_m.group(1) if title_m else "Unknown",
                        "date":          date_m.group(1)  if date_m  else "",
                        "attendees":     [],
                        "overview":      "Extraction truncated — content too long.",
                        "key_takeaways": [],
                        "next_steps":    [],
                        "key_topics":    [],
                    },
                    "transcript": {"has_transcript": False, "speaker_turns": []},
                }


# ── Record builder ───────────────────────────────────────────────────────

def _build_records(source_type: str, source_name: str, raw_text: str,
                   summary_fields: dict, turns: list, method: str) -> list:
    records = [
        {
            "id":            _gen_id(source_type, source_name, "summary"),
            "source_type":   source_type,
            "record_type":   "refined",
            "source_path":   source_name,
            "title":         summary_fields.get("title", Path(source_name).stem),
            "date":          summary_fields.get("date", ""),
            "attendees":     summary_fields.get("attendees", []),
            "overview":      summary_fields.get("overview", ""),
            "key_takeaways": summary_fields.get("key_takeaways", []),
            "next_steps":    summary_fields.get("next_steps", []),
            "key_topics":    summary_fields.get("key_topics", []),
            "raw_text":      raw_text,
            "word_count":    len(raw_text.split()),
            "stage":         "ingested",
            "ingest_method": method,
        }
    ]

    if turns:
        records.append({
            "id":            _gen_id(source_type, source_name, "transcript"),
            "source_type":   source_type,
            "record_type":   "unprocessed",
            "source_path":   source_name,
            "title":         summary_fields.get("title", ""),
            "date":          summary_fields.get("date", ""),
            "attendees":     summary_fields.get("attendees", []),
            "raw_text":      raw_text,
            "speaker_turns": turns,
            "total_turns":   len(turns),
            "word_count":    sum(t.get("word_count", len(t.get("text", "").split())) for t in turns),
            "stage":         "ingested",
            "ingest_method": method,
        })

    return records


# ── Main entry point ─────────────────────────────────────────────────────

def ingest_dynamic(source: str,
                   ai_client=None,
                   model: str = "gpt-5.4",
                   provider: str = "openai") -> list:
    """
    Universal ingester. Accepts a file path OR a raw text string.
    Returns standard record list: [ unprocessed, refined ]
    """
    is_file = os.path.exists(source)

    if is_file:
        ext         = Path(source).suffix.lower()
        source_name = source
        if ext == ".pdf":
            from pypdf import PdfReader
            reader   = PdfReader(source)
            raw_text = ""
            for page in reader.pages:
                pt = page.extract_text()
                if pt:
                    raw_text += pt + "\n"
        else:
            with open(source, encoding="utf-8") as f:
                raw_text = f.read()
    else:
        raw_text    = source
        source_name = f"raw_input_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ext         = ""

    source_type = detect_source_type(source_name, raw_text)
    label       = Path(source_name).name if is_file else source_name[:60]
    print(f"  [Ingest] type={source_type}  source={label}")

    # ClickUp PDF — AI extraction (format-independent, handles any bullet style)
    if source_type == "clickup_pdf":
        if ai_client is None:
            raise ValueError("ClickUp PDF requires AI extraction. Pass ai_client= to enable.")
        print(f"  [Ingest] method=clickup_ai  provider={provider}  model={model}")
        return _ingest_clickup_pdf(source, ai_client, model)

    # AI extraction
    if ai_client is None:
        raise ValueError(
            f"Source type '{source_type}' requires AI extraction. Pass ai_client= to enable."
        )

    print(f"  [Ingest] method=ai_extraction  provider={provider}  model={model}")
    extracted = _ai_extract(raw_text, source_type, source_name, ai_client, model, provider)

    s     = extracted.get("summary", {})
    t     = extracted.get("transcript", {})
    turns = t.get("speaker_turns", [])

    if not t.get("has_transcript") or not turns:
        author = (s.get("attendees") or ["Author"])[0]
        turns  = _single_turn(raw_text, speaker=author)
        print(f"  [Ingest] no speaker turns → synthetic single turn (speaker={author})")

    print(f"  [Ingest] done  turns={len(turns)}  title='{s.get('title', '')[:60]}'")
    return _build_records(source_type, source_name, raw_text, s, turns, "ai_extracted")
