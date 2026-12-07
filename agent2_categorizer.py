"""
Agent 2 — Classify/Categorize (agent2_categorizer.py)
======================================================
Consumes agent1_output.json and classifies each topic against your native
flat keyword_registry.py.

Input:  outputs_v4/{doc}/agent1_output.json
Output: outputs_v4/{doc}/agent2_output.json
        outputs_v4/{doc}/structured_units_{title}.json
"""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import openai

from keyword_registry import KEYWORD_REGISTRY, get_formatted_registry

log = logging.getLogger(__name__)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
MODEL = os.environ.get("AGENT2_MODEL", "gpt-4o")

CANDIDATE_SHORTLIST_SIZE = 5


# ---------------------------------------------------------------------------
# STEP 1: keyword registry scan -> candidate shortlist (flat matching)
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def scan_candidates(topic: dict, shortlist_size: int = CANDIDATE_SHORTLIST_SIZE) -> list[dict]:
    """Token-overlap scoring against flat registry keywords."""
    topic_text = " ".join([
        topic.get("title", ""),
        topic.get("improved_explanation", ""),
        topic.get("key_insight", ""),
    ])
    topic_tokens = _tokenize(topic_text)
    if not topic_tokens:
        return []

    scored = []
    # Loop over your local flat platform structure
    for bucket, keywords in KEYWORD_REGISTRY.items():
        for keyword in keywords:
            keyword_tokens = _tokenize(keyword)
            overlap = len(topic_tokens & keyword_tokens)
            if overlap > 0:
                scored.append({
                    "keyword": keyword, 
                    "bucket_tag": bucket,
                    "score": overlap,
                })
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:shortlist_size]


# ---------------------------------------------------------------------------
# STEP 2: GPT-4o confirms + fills enrichment fields
# ---------------------------------------------------------------------------

_ENRICH_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "topic_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "matched_keyword": {"type": "string"},
                "bucket_tag": {"type": "string", "enum": ["DSP", "AMC", "MCP", "Search", "UNKNOWN"]},
                "explanation": {"type": "string"},
                "variations_of_phrasing": {"type": "array", "items": {"type": "string"}},
                "use_cases": {"type": "array", "items": {"type": "string"}},
                "related_subtopics": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["matched_keyword", "bucket_tag", "explanation",
                         "variations_of_phrasing", "use_cases", "related_subtopics"],
            "additionalProperties": False,
        },
    },
}


def build_confirm_prompt(topic: dict, candidates: list[dict]) -> str:
    candidates_text = (
        "\n".join(f"  - {c['keyword']} -> bucket: {c['bucket_tag']} (token overlap score: {c['score']})"
                   for c in candidates)
        if candidates else "  (no candidates matched by keyword overlap -- search the full registry below)"
    )

    return f"""You are confirming or correcting a platform/bucket classification for one
meeting topic, for an Amazon advertising optimization company (Hector AI).

TOPIC:
  title: {topic.get('title', '')}
  explanation: {topic.get('improved_explanation', '')}
  key_insight: {topic.get('key_insight', '')}

CANDIDATE MATCHES (from a cheap keyword-overlap scan -- confirm one of these,
or pick a better-fitting entry from the full registry below if none fit well):
{candidates_text}

FULL REGISTRY (bucket -> keywords):
{get_formatted_registry()}

DISAMBIGUATION:
- MCP means Model Context Protocol specifically (AI assistants querying Ads
  data via structured API) -- do not use it just because "Hector" is mentioned.
- If the topic doesn't meaningfully fit DSP, AMC, MCP, or Search, use
  bucket_tag: "UNKNOWN" rather than forcing a match.

TASK:
1. matched_keyword: the exact registry string that best fits (from the
   candidates above or the full registry), or leave "" if bucket is UNKNOWN.
2. bucket_tag: the target bucket registered against matched_keyword -- must
   be internally consistent with the registry, not invented.
3. explanation: MINIMUM 3 sentences, written specifically for THIS concept. Follow this structure:
     (a) What was actually discussed or decided regarding this concept in
         this session -- name the specific action, mechanism, or outcome.
     (b) An explicit note on what specific technical detail was NOT
         recoverable from the source material where relevant (e.g. "No
         protocol specifications, account IDs, or thresholds were mentioned")
     (c) Why this mattered practically -- the operational or business reason
         this was worth discussing.
4. variations_of_phrasing: minimum 3 entries.
5. use_cases: 2-4 entries, format "[action verb] + [object] + [purpose]".
6. related_subtopics: minimum 3 exact registry keyword strings related to this topic.

Only use evidence in the TOPIC above -- do not invent mechanics not mentioned there."""


def classify_topic(topic: dict, client: openai.OpenAI) -> dict:
    candidates = scan_candidates(topic)
    prompt = build_confirm_prompt(topic, candidates)

    response = client.chat.completions.create(
        model=MODEL, max_completion_tokens=2048, temperature=0,
        response_format=_ENRICH_SCHEMA, messages=[{"role": "user", "content": prompt}],
    )
    result = json.loads(response.choices[0].message.content)

    # Local validation pass against flat registry configuration
    kw = result.get("matched_keyword", "")
    found_bucket = None
    for b, kws in KEYWORD_REGISTRY.items():
        if kw in kws:
            found_bucket = b
            break
            
    if found_bucket:
        result["bucket_tag"] = found_bucket
    else:
        if result.get("bucket_tag") not in KEYWORD_REGISTRY:
            result["bucket_tag"] = "UNKNOWN"

    return result


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

def run_agent2(agent1_output_path: str, output_dir: str) -> dict:
    log.info(f"[agent2_categorizer] agent1_output={Path(agent1_output_path).name}")
    with open(agent1_output_path, encoding="utf-8") as f:
        agent1 = json.load(f)

    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    # --- FIXED: Pulls 'key_topics' first, falls back if needed ---
    topics = agent1.get("key_topics", agent1.get("enriched_key_topics", []))
    source_date = agent1.get("date", "")

    units = []
    skipped_junk = 0

    for topic in topics:
        if topic.get("is_junk"):
            skipped_junk += 1
            continue

        classification = classify_topic(topic, client)

        unit = {
            "concept_name": topic.get("title", ""),
            "matched_keyword": classification["matched_keyword"],
            "bucket_tag": classification["bucket_tag"],
            "explanation": classification["explanation"],
            "variations_of_phrasing": classification["variations_of_phrasing"],
            "use_cases": classification["use_cases"],
            "related_subtopics": classification["related_subtopics"],
            "associated_stats": topic.get("associated_stats", [])
        }
        units.append(unit)

    by_platform: dict[str, int] = {}
    for u in units:
        bt = u["bucket_tag"]
        by_platform[bt] = by_platform.get(bt, 0) + 1

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    agent2_output = {
        "title": agent1.get("title", ""), 
        "date": source_date,
        "total_units": len(units), 
        "skipped_junk_topics": skipped_junk,
        "by_platform": by_platform, 
        "units": units,
        "classified_at": datetime.now().isoformat(), 
        "model": MODEL,
    }
    agent2_path = out / "agent2_output.json"
    agent2_path.write_text(json.dumps(agent2_output, indent=2, ensure_ascii=False), encoding="utf-8")

    title_slug = re.sub(r"[^a-z0-9]+", "_", agent1.get("title", "untitled").lower()).strip("_")
    structured_path = out / f"structured_units_{title_slug}.json"
    
    # Resolving absolute metadata file positions for downstream applications
    resolved_enriched_path = str(Path(agent1_output_path).resolve())
    inferred_source_pdf = agent1.get("source_path", f"/home/aditya/Documents/Hector_Ai_Projects/Cleaning_Agent_final/input_data/{agent1.get('title', 'untitled')}.pdf")

    structured_units_output = {
        "source_enriched": resolved_enriched_path,
        "source_path": inferred_source_pdf,
        "meeting_title": agent1.get("title", "untitled"),
        "meeting_date": source_date,
        "units": units,
        "structured_at": datetime.now().isoformat()
    }
    
    structured_path.write_text(json.dumps(structured_units_output, indent=2, ensure_ascii=False), encoding="utf-8")

    log.info(f"[agent2_categorizer] done -> {len(units)} units (skipped {skipped_junk} junk), by_platform={by_platform}")
    return {
        "success": True, 
        "agent2_output_path": str(agent2_path),
        "structured_units_path": str(structured_path),
        "total_units": len(units), 
        "skipped_junk_topics": skipped_junk,
        "by_platform": by_platform,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)-8s] %(message)s")
    print("Starting Schema-Enforced Categorization Loop...")

    base_output_directory = Path("outputs_v4")

    if not base_output_directory.exists():
        print("Error: 'outputs_v4' directory does not exist. Please run agent1_cleaner.py first.")
    else:
        subfolders = sorted([f for f in base_output_directory.iterdir() if f.is_dir()])
        print(f"Processing {len(subfolders)} subfolders found in 'outputs_v4'...")

        for folder in subfolders:
            agent1_json_path = folder / "agent1_output.json"
            
            if agent1_json_path.exists():
                try:
                    run_agent2(str(agent1_json_path), str(folder))
                except Exception as e:
                    log.error(f"Failed processing subfolder {folder.name}: {e}")
            else:
                log.warning(f"Skipping {folder.name} -- 'agent1_output.json' missing.")