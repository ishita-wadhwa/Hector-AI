# Cleaning Agent — CTO Presentation

---

## What It Does

Ingests any content source (meeting PDFs, transcripts, LinkedIn posts, articles) and produces structured **knowledge units** classified by Amazon Ads topic area, stored in a vector database for downstream content generation.

---

## Tech Stack

| Component | Tool |
|---|---|
| LLM | GPT-5.4 (OpenAI) — temperature 0 throughout |
| Vector DB | ChromaDB (remote via Cloudflare tunnel, local as fallback) |
| Embeddings | `all-MiniLM-L6-v2` (SentenceTransformers) |
| PDF parsing | `pypdf` |
| Dedup threshold | 90% cosine similarity |

---

## Files in Use

```
agent.py                  ← core pipeline + agent loop
stage1_ingest_dynamic.py  ← source ingestion (Stage 1)
keyword_registry.py       ← keyword → bucket mapping
run_all.py                ← batch runner (entry point)
```

`__init__.py` — **empty, unused.**
`changes.txt` — dev notes only, not code.

---

## Pipeline — 4 Stages

### Before any stage runs: Manifest Check
Every source file is MD5-hashed and checked against `outputs/processed_sources.json`.
If already processed → **skip entirely**. No LLM calls made.

---

### Stage 1 — Ingest Source

**Input:** File path (PDF, .txt, .vtt, .srt, .md) or raw text (LinkedIn post, CSV row)

**Step 1 (no LLM):** Rule-based source type detection reads file extension + content patterns.

| Source Type | Detection Rule |
|---|---|
| `clickup_pdf` | PDF containing "Overview / Key Takeaways / Attendees" headers |
| `speaker_transcript` | PDF with TurboScribe marker or timed speaker lines |
| `subtitle_transcript` | `.vtt`, `.srt`, or `HH:MM:SS --> HH:MM:SS` timestamps |
| `markdown_article` | `.md` file |
| `linkedin_post` | Raw text under 6000 characters |
| `plain_text` | `.txt` file |
| `generic_pdf` | Any other PDF |
| `generic_content` | Catch-all |

**Step 2 (LLM):** Two different prompts based on type.

#### Prompt 1A — ClickUp PDF
Extracts from the human-written notes section AND the transcript in one call:
- `title`, `date`, `attendees` (excludes bots/AI notetakers)
- `overview`, `key_takeaways`, `next_steps`, `key_topics`
- `speaker_turns[]` from transcript section only

Token limit: **16,384** (raised from 8,192 after two large files failed with truncated JSON)

#### Prompt 1B — All Other Formats
Extracts metadata + speaker turns only:
- `title`, `date`, `attendees`
- `speaker_turns[]` (if no speaker structure found → wraps full text as single turn)

Token limit: **8,192**

**Output:** `stage1_output.json` with two records:
- `record_type: "refined"` → metadata + structured notes
- `record_type: "unprocessed"` → raw speaker_turns array

---

### Stage 2 — Generate Insights

**Input:** `speaker_turns[]` from Stage 1 collapsed into a clean transcript block

**One LLM call.** Two schema variants:

| Source | Schema Used | Reason |
|---|---|---|
| ClickUp PDF | `_INSIGHTS_WITH_STATS_SCHEMA` | key_takeaways + key_topics already extracted in Stage 1 |
| All others | `_INSIGHTS_WITH_KT_AND_STATS_SCHEMA` | Must extract them from transcript here |

**Prompt 2 extracts:**

| Field | Rule |
|---|---|
| `executive_summary` | 4-6 sentences: purpose, content, decisions, unresolved, direction |
| `participants_and_roles` | Min 2 sentences per person — what they said, not just their title |
| `decisions_made` | Actual decisions with clear outcomes only — not topics discussed |
| `action_items` | Owner + task + priority required. Deadline = "not stated" if missing |
| `technical_details` | Tools, architecture, data sources |
| `open_questions_and_risks` | Issue + severity (High/Medium/Low) + context |
| `tensions_and_misalignments` | Disagreements between parties |
| `what_was_left_unsaid` | Min 2 — implicit gaps, deferred items |
| `strategic_insights` | Min 3 complete declarative sentences |
| `recommended_next_steps` | Immediate (≤7d), short-term (7-30d), medium-term (30-90d) |
| `extracted_stats[]` | Every numerical claim, benchmark, or data point |
| `key_takeaways` + `key_topics` | Non-ClickUp only |

**Evidence rules enforced in prompt:**
- `EXPLICIT` → always extract
- `INFERRED` → permitted, must flag
- `FABRICATED` → never permitted
- Hallucination check: "Is there direct evidence in the transcript for this claim?"

**Stat classification per stat:**
- `PROPRIETARY` — Hector AI's own platform data
- `THIRD-PARTY` — cited from Amazon or external research
- `ANECDOTAL` — stated without a named source
- Flags: `READY TO USE` / `NEEDS SAMPLE SIZE` / `NEEDS DATE` / `NEEDS FULL VERIFICATION`

**Output:** `{stem}_enriched_{timestamp}.json`

---

### Stage 3 — Classify and Structure

**Input:** Summarised content from Stage 2 (executive_summary, decisions, technical_details, strategic_insights, key_topics, key_takeaways) + `extracted_stats[]` + full keyword registry

**One LLM call.** Produces knowledge units classified into 4 buckets.

**Keyword Registry (Sandip Sir's):**

| Bucket | Keywords |
|---|---|
| DSP | 14 keywords — Amazon DSP, Line Item, Order, Geo Targeting, etc. |
| AMC | 14 keywords — AMC Audiences, Lookalike, Multi-touch Attribution, etc. |
| MCP | 4 keywords — Amazon MCP, Hector MCP, Model Context Protocol, etc. |
| Search | 60+ keywords — Dayparting, Rule Based Automation, Targeting 360, etc. |

**Key prompt rules:**

**Content filter (skip entirely):**
Pricing / billing / onboarding / support tickets / hiring / event promotions / meeting logistics / account-specific troubleshooting → these have zero article value

**Bucket disambiguation (added after misclassification bug):**
MCP = ONLY Model Context Protocol (Claude/ChatGPT querying Amazon Ads via AI).
"Hector" in a concept name ≠ MCP. Explicit mapping rules cover:
- Hector automation rules → Search
- Targeting 360 → Search
- Hector DSP training → DSP
- Hector AMC audience creation → AMC

**Dynamic unit count limits by source + word count:**

| Source | Limit |
|---|---|
| LinkedIn post | Max 12 units |
| Large meeting (>3,000 words) | 15–35 units |
| Large meeting (≤3,000 words) | 8–20 units |
| Generic content (>3,000 words) | 15–35 units |
| Generic content (500–3,000 words) | 5–15 units |
| Generic content (<500 words) | Max 8 units |

**Per knowledge unit extracted:**
```
concept_name          → what the concept is
matched_keyword       → exact string from keyword registry
bucket_tag            → DSP | AMC | MCP | Search | UNKNOWN
explanation           → min 3 sentences (what was discussed, mechanics/numbers, practical implication)
variations_of_phrasing→ min 3 (transcript phrases + abbreviations + industry synonyms)
use_cases             → min 2, max 4 ([verb] + [object] + [purpose])
related_subtopics     → min 3 exact registry strings
associated_stats[]    → stats from Stage 2 assigned to this unit
```

**Stats assignment:**
Each `extracted_stat` from Stage 2 is assigned to the single most relevant knowledge unit. Stats with no matching unit are discarded.

**6-point self-correction check** runs on every unit before output:
1. Does explanation describe what was actually said?
2. Do use_cases follow verb + object + purpose?
3. Are there ≥3 variations of phrasing?
4. Does explanation contain hallucination-flag phrases?
5. Is matched_keyword the exact registry string AND from the same product area?
6. Does any unit duplicate another? Merge if so.

**Output:** `structured_units_{stem}_{timestamp}.json`

---

### Stage 4 — Store in ChromaDB

**Input:** All knowledge units from Stage 3

**For each unit:**
1. Build document text: `concept_name + explanation + variations`
2. Embed with `all-MiniLM-L6-v2`
3. Query ChromaDB — top-1 result in the **same bucket**
4. Cosine similarity ≥ 90% → **MERGE** into existing unit
   - Union: `variations_of_phrasing`, `use_cases`, `related_subtopics`
   - Append: new stats not already present (dedup by `cleaned` text)
   - Re-embed merged document
5. Similarity < 90% → **INSERT** as new unit

**Retry logic:** Up to 3 attempts on SSL/connection errors, 30s wait between. Diagnoses tunnel vs ChromaDB layer separately.

**Output:** `inserted` count, `merged` count, `total_in_db`

After successful store → manifest updated with source hash, paths, unit count.

---

## Orchestration — Agentic Tool Loop

The pipeline is not called sequentially in code. GPT-5.4 acts as an **agent** with 4 registered tools, driven by a system prompt:

```
System Prompt:
  You are the Cleaning Agent.
  1. Call ingest_source → get parsed_path
  2. Call generate_insights using EXACT parsed_path from step 1
  3. Call classify_and_structure using EXACT enriched_path from step 2
  4. Call store_in_db using EXACT structured_path from step 3
  CRITICAL: Never construct or guess file paths. Copy exact paths from tool results.
```

The agent loops until `finish_reason = "stop"`. Each tool call result is appended to the message history so the agent always has the exact paths from the previous step.

---

## Batch Runner (`run_all.py`)

Entry point for processing everything in `input_data/`:
- PDFs, .txt, .vtt, .srt, .md → one `agent.run()` per file
- CSV files → one `agent.run()` per row (reads `text` column)
- Logs to `outputs/run_all.log`
- Progress printed every 10 posts for CSV batches

---

## Data Flow

```
input_data/ file
       │
       ▼
  MD5 manifest check ──── already seen ──► SKIP
       │ new
       ▼
  Stage 1: source type detection → Prompt 1A or 1B
       │
       ▼
  stage1_output.json
  (refined record + unprocessed speaker_turns)
       │
       ▼
  Stage 2: Prompt 2 → insights + stats
       │
       ▼
  {stem}_enriched_{ts}.json
       │
       ▼
  Stage 3: Prompt 3 → classify + assign stats
       │
       ▼
  structured_units_{stem}_{ts}.json
       │
       ▼
  Stage 4: embed → dedup → merge or insert
       │
       ▼
  ChromaDB  "knowledge_units"  (cosine HNSW)
       │
       ▼
  manifest updated
```

---

## Redundant / Unused Code

| Location | What | Status |
|---|---|---|
| `stage1_ingest_dynamic.py` lines 301–333 | Anthropic provider path in `_ai_extract()` | **Dead code.** Pipeline always calls with `provider="openai"`. Anthropic branch never executes. |
| `agent.py` lines 466–491 | JSON passthrough in `_ingest_source()` — accepts a `.json` file directly as Stage 1 output | **Never triggered in production.** `run_all.py` only queues PDF/txt/vtt/srt/md/csv. Only reachable if the agent is called manually with a JSON path. |
| `__init__.py` | Empty file | **Unused.** Can be deleted. |
| `changes.txt` | Dev notes from May 15 fix | **Not code.** Safe to delete or archive. |

---

## Bug Fixed (May 15, 2026)

**Problem:** DSP/Search/AMC concepts were landing in MCP bucket. Ops content (pricing, billing, support) was being extracted as knowledge units.

**Root cause:** No explicit disambiguation between "Hector MCP" (the AI protocol) and "Hector platform features" (DSP/Search/AMC tools). No content filter to block non-article-value content.

**Fix:** Added CONTENT FILTER block and BUCKET DISAMBIGUATION block to Prompt 3. Raised Stage 1 token limit from 8,192 → 16,384 for large ClickUp PDFs.

**Validation on 20 files:**
- 0 misclassifications (previously frequent)
- 0 ops content leaked
- All 5 MCP units verified as genuinely AI/protocol-related
- Distribution: Search 67%, AMC 18%, DSP 12%, MCP 2.5%, UNKNOWN 0.5%
