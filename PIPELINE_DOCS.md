# Cleaning Agent — Pipeline Documentation

## Overview

The Cleaning Agent is a 4-stage knowledge extraction pipeline for **Hector AI** (an Amazon Ads optimization platform). It ingests content from any source — meeting PDFs, transcripts, LinkedIn posts, articles — and produces structured **knowledge units** stored in ChromaDB for downstream content generation.

**Model:** GPT-5.4  
**Embeddings:** `all-MiniLM-L6-v2` (SentenceTransformers)  
**Vector DB:** ChromaDB (remote via Cloudflare tunnel, or local)  
**Dedup threshold:** 90% cosine similarity  

---

## Flowchart

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        INPUT SOURCES                                    │
│   PDF  │  .txt  │  .vtt/.srt  │  .md  │  CSV (LinkedIn posts)         │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   MANIFEST CHECK (MD5 hash)                             │
│   Already processed? ──YES──► SKIP (return cached paths)               │
│         │                                                               │
│        NO                                                               │
└──────────────────────────┬──────────────────────────────────────────────┘
                           │
                           ▼
╔═════════════════════════════════════════════════════════════════════════╗
║  STAGE 1 — ingest_source                                               ║
║                                                                         ║
║  1a. Detect source type:                                                ║
║      • clickup_pdf         (PDF with Overview/Key Takeaways sections)   ║
║      • speaker_transcript  (PDF with TurboScribe or timed speakers)     ║
║      • subtitle_transcript (.vtt, .srt, or HH:MM:SS.mmm --> timestamps) ║
║      • markdown_article    (.md file)                                   ║
║      • linkedin_post       (short raw text < 6000 chars)                ║
║      • plain_text          (.txt file)                                  ║
║      • generic_pdf         (any other PDF)                              ║
║      • generic_content     (catch-all)                                  ║
║                                                                         ║
║  1b. Extract content:                                                   ║
║      ClickUp PDF ──► AI extracts: title, date, attendees, overview,    ║
║                      key_takeaways, next_steps, key_topics,            ║
║                      speaker_turns  [_CLICKUP_AI_SCHEMA]               ║
║                                                                         ║
║      All other ──► Read raw text, AI extracts: title, date,            ║
║                    attendees, speaker_turns  [_STAGE1_SCHEMA]           ║
║                    (no speaker turns → synthetic single turn)           ║
║                                                                         ║
║  Output: stage1_output.json                                             ║
║    • record_type="refined"      → metadata + structured notes           ║
║    • record_type="unprocessed"  → speaker_turns array                  ║
╚═════════════════════════════════════════════════════════════════════════╝
                           │
                           ▼
╔═════════════════════════════════════════════════════════════════════════╗
║  STAGE 2 — generate_insights                                           ║
║                                                                         ║
║  • Collapse speaker_turns → clean transcript block                      ║
║  • Single GPT-5.4 call (temp=0, max_tokens=8192)                       ║
║                                                                         ║
║  ClickUp PDF  ──► _INSIGHTS_WITH_STATS_SCHEMA                          ║
║  Other types  ──► _INSIGHTS_WITH_KT_AND_STATS_SCHEMA                   ║
║                   (also extracts key_takeaways + key_topics)           ║
║                                                                         ║
║  Extracted fields:                                                      ║
║    executive_summary          participants_and_roles                    ║
║    decisions_made             action_items                              ║
║    technical_details          open_questions_and_risks                  ║
║    tensions_and_misalignments what_was_left_unsaid                     ║
║    strategic_insights         recommended_next_steps                    ║
║    extracted_stats (PROPRIETARY / THIRD-PARTY / ANECDOTAL)             ║
║    [+ key_takeaways + key_topics for non-ClickUp]                      ║
║                                                                         ║
║  Output: {stem}_enriched_{timestamp}.json                               ║
╚═════════════════════════════════════════════════════════════════════════╝
                           │
                           ▼
╔═════════════════════════════════════════════════════════════════════════╗
║  STAGE 3 — classify_and_structure                                      ║
║                                                                         ║
║  • Feed: executive_summary, decisions, technical_details,              ║
║    strategic_insights, key_topics, key_takeaways, next_steps           ║
║  • Reference: full keyword registry (DSP / AMC / MCP / Search)        ║
║  • Extract knowledge units — scope rules by source_type + word_count:  ║
║                                                                         ║
║    linkedin_post       → max 12 units                                  ║
║    large meeting >3000w → 15–35 units                                  ║
║    large meeting ≤3000w → 8–20 units                                   ║
║    generic >3000w      → 15–35 units                                   ║
║    generic 500–3000w   → 5–15 units                                    ║
║    generic <500w       → max 8 units                                   ║
║                                                                         ║
║  • Bucket tags: DSP | AMC | MCP | Search | UNKNOWN                    ║
║  • Assign extracted_stats to most relevant unit                        ║
║  • 6-point self-correction check before output                         ║
║                                                                         ║
║  Output: structured_units_{stem}_{timestamp}.json                      ║
╚═════════════════════════════════════════════════════════════════════════╝
                           │
                           ▼
╔═════════════════════════════════════════════════════════════════════════╗
║  STAGE 4 — store_in_db                                                 ║
║                                                                         ║
║  For each knowledge unit:                                               ║
║    1. Build doc_text = concept_name + explanation + variations          ║
║    2. Embed with all-MiniLM-L6-v2                                      ║
║    3. Query ChromaDB (same bucket, top-1)                              ║
║       cosine_distance < 0.10  (≥ 90% similar)                         ║
║           ──► MERGE: union variations/use_cases/related_subtopics,    ║
║               dedup stats by cleaned text, re-embed merged doc        ║
║       otherwise                                                         ║
║           ──► INSERT as new unit                                        ║
║    4. Upsert into collection "knowledge_units"                         ║
║                                                                         ║
║  Retry up to 3× on SSL/connection errors (30s wait between attempts)  ║
║  Returns: inserted, merged, total_in_db                                ║
╚═════════════════════════════════════════════════════════════════════════╝
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     MANIFEST UPDATE                                     │
│  Write source MD5 → {enriched_path, structured_path, unit_count}      │
│  to outputs/processed_sources.json                                      │
└─────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │     ChromaDB           │
              │  collection:           │
              │  "knowledge_units"     │
              │  cosine space          │
              │  (HNSW index)          │
              └────────────────────────┘
```

---

## Architecture

```
Cleaning_Agent_final/
├── run_all.py              ← Batch runner (PDFs + CSV posts)
├── agent.py                ← Core pipeline + agentic tool loop
├── stage1_ingest_dynamic.py← Stage 1 source ingestion
├── keyword_registry.py     ← Keyword → bucket mapping (single source of truth)
├── input_data/             ← Source files (PDFs, .txt, .vtt, .csv)
├── outputs/                ← Per-source output folders
│   ├── processed_sources.json  ← Manifest (MD5 → paths + unit count)
│   └── <source_stem>/
│       ├── stage1_output.json
│       ├── <stem>_enriched_<ts>.json
│       └── structured_units_<stem>_<ts>.json
└── chroma_db/              ← Local ChromaDB (fallback)
```

### Key Components

| Component | Role |
|---|---|
| `run_all.py` | Batch entry point. Iterates PDFs then CSV rows, calls `agent.run()` per item. Logs to `run_all.log`. |
| `agent.run()` | Manifest check → agentic GPT-5.4 tool-use loop → calls 4 tools in sequence |
| `ingest_dynamic()` | Source type detection + content extraction (ClickUp AI or generic AI path) |
| `_generate_insights()` | Full transcript → structured insights + stats via single LLM call |
| `_classify_and_structure()` | Insights → knowledge units classified against keyword registry |
| `_store_in_db()` | Embed → semantic dedup → upsert to ChromaDB |
| `keyword_registry.py` | 4 buckets: DSP (14 kws), AMC (14 kws), MCP (4 kws), Search (60+ kws) |
| ChromaDB | Remote (Cloudflare tunnel) or local. Collection: `knowledge_units`, cosine HNSW. |
| `all-MiniLM-L6-v2` | Sentence embedding for semantic search and dedup |

### Agent Loop (tool-use pattern)

```
System prompt → User: "Ingest {source}, output to {dir}"
     │
     ▼
GPT-5.4 (tool_choice=auto)
     │
     ├─► tool_call: ingest_source(source, output_dir)
     │         ← {success, parsed_path, source_type, ...}
     │
     ├─► tool_call: generate_insights(parsed_path, output_dir)
     │         ← {success, enriched_path, stats_count, ...}
     │
     ├─► tool_call: classify_and_structure(enriched_path, output_dir)
     │         ← {success, structured_path, total_units, by_bucket, ...}
     │
     ├─► tool_call: store_in_db(structured_path)
     │         ← {success, inserted, merged, total_in_db, ...}
     │
     └─► finish_reason=stop → summary message logged
```

---

## Prompts

### Agent System Prompt (`SYSTEM_PROMPT`)

```
You are the Cleaning Agent in an SEO content pipeline.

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
```

---

### Stage 1A — ClickUp PDF Extraction Prompt

Used when `source_type == "clickup_pdf"` (PDF with Overview/Key Takeaways/Attendees sections).

```
You are extracting structured data from a ClickUp meeting PDF.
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
- Empty fields return empty string or empty array
```

**Output schema:** `_CLICKUP_AI_SCHEMA` — strict JSON with `title`, `date`, `attendees`, `overview`, `key_takeaways`, `next_steps`, `key_topics`, `speaker_turns`.

---

### Stage 1B — Generic Content Extraction Prompt

Used for all non-ClickUp source types.

```
You are a content extraction specialist. You will receive {label}.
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
If no real speaker turns exist, set has_transcript = false and speaker_turns = [].
```

**Output schema:** `_STAGE1_SCHEMA` — strict JSON with `summary` (title, date, attendees) and `transcript` (has_transcript, speaker_turns).

---

### Stage 2 — Generate Insights Prompt

The preamble adapts by source type:

**Meeting/Transcript types** (`clickup_pdf`, `speaker_transcript`, `subtitle_transcript`, `plain_text`):
```
You are analyzing a recorded team meeting transcript.

Meeting: {title}
Date: {date}
Participants: {attendees}
```

**Non-meeting types** (`linkedin_post`, `markdown_article`, `generic_pdf`, `generic_content`):
```
You are analyzing a {label}.  [e.g. "LinkedIn post or social media content"]

Title: {title}
Date: {date}
Author/Source: {attendees}
```

Then the full prompt body:

```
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

Use [] or "" when there is no relevant content for any field.
```

**For non-ClickUp sources only**, this is appended:
```
KEY TAKEAWAYS — extract 5-15 bullet points:
Each bullet is one complete sentence stating a key point, finding, concept,
or recommendation explicitly present in the content. Do not fabricate.

KEY TOPICS — extract 3-8 main topic sections:
Each topic has a title (the topic name), points (3-6 bullet points about
that topic), and text (1-2 sentence summary of the topic).
Only create a topic if it has at least 2 substantive points.
```

**Output schemas:**
- ClickUp → `_INSIGHTS_WITH_STATS_SCHEMA` (11 top-level fields)
- All others → `_INSIGHTS_WITH_KT_AND_STATS_SCHEMA` (13 fields, adds `key_takeaways` + `key_topics`)

---

### Stage 3 — Classify and Structure Prompt

```
You are a knowledge extraction and classification specialist for an Amazon advertising company.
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

{scope_rules}    ← dynamically set by source_type + word_count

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
- Mapping a DSP campaign reporting discussion to "Rapid Retail Analytics"
- Mapping a wallet fee discussion to "Amazon FBA Fees"
- Mapping an onboarding process discussion to "Amazon Rule-based Automation"
- Mapping "Hector automation rules" or "Targeting 360" to "Hector MCP"
- Mapping "Hector DSP training" to "Hector MCP"
- Mapping "Hector AMC audience creation" to "Hector MCP"

If matched_keyword is from a different product area:
→ Do NOT force the match.
→ Find the next closest registry keyword that is actually relevant.
→ If no relevant keyword exists, assign bucket_tag: "UNKNOWN".

---

FIELD DEPTH STANDARDS — minimum requirements per field:

explanation:
  Minimum 3 sentences. Must cover:
  (1) How this concept was specifically discussed or demonstrated in this session
  (2) Any platform mechanics, thresholds, specifications, or numbers mentioned
  (3) The practical context or implication for the team or client in this session

variations_of_phrasing:
  Minimum 3 entries. Include:
  - Exact phrases used in the transcript
  - Abbreviated forms (e.g. "AMC", "DPV", "DSP")
  - Recognised industry synonyms not used in the transcript

use_cases:
  Minimum 2, maximum 4. Format:
  "[Action verb] + [specific object] + [for what purpose or context]"

related_subtopics:
  Minimum 3 registry keywords. Only use exact strings from the registry.

---

SELF-CORRECTION CHECK — before outputting, run every unit through all six checks:

1. Does the explanation describe what was actually said, or just that the topic exists?
2. Does each use_case follow [verb] + [object] + [purpose]?
3. Are there fewer than 3 variations_of_phrasing? If so — add industry synonyms.
4. Does the explanation contain hallucination-flag phrases?
5. Is the matched_keyword the exact registry string AND from the same product area?
6. Does any unit cover the same concept as another unit under a different name? Merge if so.

---

RULES:
- Extract only concepts discussed with substance — skip passing mentions under 2 substantive sentences
- No unclassified units — use UNKNOWN rather than forcing a wrong bucket
- One primary bucket per unit
- Only extract from the MEETING CONTENT above
- Return an empty knowledge_units array if no relevant concepts are found

---

STATS ASSIGNMENT:
For each knowledge unit, assign the relevant stats from the STATS LIST below.
Assign each stat to the ONE most relevant unit based on concept and topic.
If a stat has no relevant unit — discard it.

STATS LIST:
{stats_list}

STATS ASSIGNMENT RULES:
- A stat about audience size goes to the audience unit — not budget or pricing units
- A stat about pricing goes to the pricing unit — not audience units
- If a stat is relevant to 2 units, assign to the most specific one only
- Each unit gets only the stats directly about its concept
```

**Output schema:** `_CLASSIFY_WITH_STATS_SCHEMA` — array of `knowledge_units`, each with: `concept_name`, `matched_keyword`, `bucket_tag`, `explanation`, `variations_of_phrasing`, `use_cases`, `related_subtopics`, `associated_stats`.

---

## Data Flow Summary

```
Source File
    │
    ▼
Stage 1 Output (stage1_output.json)
    ├── record_type: "refined"      → title, date, attendees, overview,
    │                                  key_takeaways, next_steps, key_topics
    └── record_type: "unprocessed" → speaker_turns[], total_turns, word_count
    │
    ▼
Stage 2 Output (*_enriched_*.json)
    ├── transcript_insights
    │     ├── executive_summary
    │     ├── participants_and_roles[]
    │     ├── decisions_made[]
    │     ├── action_items[]
    │     ├── technical_details{}
    │     ├── open_questions_and_risks[]
    │     ├── tensions_and_misalignments[]
    │     ├── what_was_left_unsaid[]
    │     ├── strategic_insights[]
    │     └── recommended_next_steps{}
    ├── extracted_stats[]
    │     ├── cleaned (text)
    │     ├── stat_type (PROPRIETARY/THIRD-PARTY/ANECDOTAL)
    │     ├── geo_usability (HIGH/MEDIUM/LOW)
    │     ├── verification_status
    │     ├── source_attribution
    │     ├── time_frame
    │     ├── sample_size
    │     └── topic_tag
    └── key_takeaways[], key_topics[]  ← non-ClickUp only
    │
    ▼
Stage 3 Output (structured_units_*.json)
    └── units[]
          ├── concept_name
          ├── matched_keyword      ← exact string from keyword registry
          ├── bucket_tag           ← DSP | AMC | MCP | Search | UNKNOWN
          ├── explanation
          ├── variations_of_phrasing[]
          ├── use_cases[]
          ├── related_subtopics[]
          └── associated_stats[]   ← subset of extracted_stats
    │
    ▼
ChromaDB — collection: "knowledge_units"
    └── Each unit stored as:
          document:   concept_name + explanation + variations text
          embedding:  all-MiniLM-L6-v2 vector
          metadata:   concept_name, bucket_tag, matched_keyword,
                      explanation (≤500 chars), variations (JSON),
                      use_cases (JSON), related_subtopics (JSON),
                      associated_stats (JSON)
```

---

## Deduplication Logic

```
New unit embedding
        │
        ▼
ChromaDB query: top-1 in same bucket
        │
   cosine_distance < 0.10?
   (i.e. similarity ≥ 90%)
        │
   YES ─┤─ MERGE into existing unit:
        │    • Keep existing concept_name, explanation, matched_keyword
        │    • Union: variations_of_phrasing (set union)
        │    • Union: use_cases (set union)
        │    • Union: related_subtopics (set union)
        │    • Append: new stats not already present (dedup by cleaned text)
        │    • Re-embed merged document
        │    • Upsert with existing_id
        │
   NO ──┤─ INSERT as new unit
             Upsert with new unit_id = MD5(source_path|concept_name)[:16]
```

---

## Batch Runner (`run_all.py`)

```
input_data/
    ├── *.pdf, *.txt, *.vtt, *.srt, *.md  → one agent.run() call per file
    └── *.csv                              → one agent.run() call per row (text column)

Per source:
  1. Hash source file → check manifest → skip if seen
  2. agent.run(source, output_dir)
  3. Log: inserted, merged, DB delta
  4. Print progress every 10 CSV posts

Final report: processed, skipped, errors, inserted, merged, final_db_count
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| Manifest MD5 dedup at entry | Avoid re-processing identical files; saves LLM cost |
| Separate schemas for ClickUp vs others | ClickUp PDFs have human-written notes (key_topics from notes); others must extract them from transcript |
| Stage 2 extracts stats alongside insights | Single LLM call; stats have context from the full insight pass |
| Stage 3 receives summarised content, not raw transcript | Reduces token cost; avoids raw transcript noise in classification |
| 90% cosine threshold for merge | Tight enough to not over-merge distinct concepts; allows cross-source enrichment |
| UNKNOWN bucket with manual review note | Prevents forced wrong-bucket assignment; surfaced for human QA |
| 6-point self-correction check in Stage 3 prompt | Catches hallucination, missing fields, and bucket mismatches before output |
