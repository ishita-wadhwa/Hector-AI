# Cleaning Agent — All Prompts

Pipeline overview:
```
raw data (pdf, transcripts, walkthroughs, linkedin posts etc)
      │
      ▼
  Stage 1: Ingestion (stage1_ingest_dynamic.py)
      ├── Source Type Detection  [regex, no LLM]
      ├── Prompt 1A  [ClickUp PDF]
      └── Prompt 1B  [everything else]
      │
      ▼
  Stage 2: Generate Insights (agent.py → _generate_insights)
      └── Prompt 2  [insights + stats; +key_takeaways/key_topics for non-ClickUp]
      │
      ▼
  Stage 3: Classify & Structure (agent.py → _classify_and_structure)
      └── Prompt 3  [knowledge units + stats assignment]
      │
      ▼
  Stage 4: Store in ChromaDB  [semantic dedup → merge or insert]
```

---

## Source Type Detection

**Location:** `stage1_ingest_dynamic.py:159-191` — `detect_source_type()`
**Type:** Regex/heuristic — no LLM call

| Pattern | Detected Type |
|---|---|
| `.pdf` + `Overview\|Key Takeaways\|Attendees` header | `clickup_pdf` |
| `.pdf` + TurboScribe or timestamp range | `speaker_transcript` |
| `.pdf` otherwise | `generic_pdf` |
| `.vtt` / `.srt` | `subtitle_transcript` |
| `.md` | `markdown_article` |
| WebVTT timestamp pattern | `subtitle_transcript` |
| 3+ lines matching `FirstName LastName: text` | `speaker_transcript` |
| Short raw string < 6000 chars | `linkedin_post` |
| `.txt` | `plain_text` |
| Fallback | `generic_content` |

---

## Prompt 1A — ClickUp PDF Extraction

**Location:** `stage1_ingest_dynamic.py:86-108`
**Triggered when:** `source_type == "clickup_pdf"`
**Model:** `gpt-5.4`
**Max tokens:** 16384
**Temperature:** 0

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

**Output schema:** `title, date, attendees, overview, key_takeaways, next_steps, key_topics, speaker_turns`

**Stage 1 records produced:**
- `refined` — has `overview`, `key_takeaways`, `next_steps`, `key_topics` populated
- `unprocessed` — has `speaker_turns`

---

## Prompt 1B — Everything Else

**Location:** `stage1_ingest_dynamic.py:264-289`
**Triggered when:** `source_type` is `speaker_transcript`, `linkedin_post`, `generic_pdf`, `markdown_article`, `subtitle_transcript`, `plain_text`, `generic_content`
**Model:** `gpt-5.4`
**Max tokens:** 8192
**Temperature:** 0

The `{label}` is resolved from source type:

| source_type | label |
|---|---|
| `generic_pdf` | a document or report |
| `markdown_article` | a blog post or article |
| `linkedin_post` | a LinkedIn post or social media update |
| `subtitle_transcript` | a video transcript extracted from subtitles |
| `plain_text` | a plain-text transcript or notes |
| `speaker_transcript` | a meeting or conversation transcript |
| `generic_content` | a piece of content |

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

**Output schema:** `summary.{title, date, attendees}`, `transcript.{has_transcript, speaker_turns}`

**Stage 1 records produced:**
- `refined` — `overview`, `key_takeaways`, `next_steps`, `key_topics` all empty (populated in Stage 2)
- `unprocessed` — `speaker_turns` (or synthetic single turn if `has_transcript = false`)

> **Note:** If `has_transcript = false`, the pipeline creates one synthetic speaker turn using the full raw text, with the first attendee (or "Author") as the speaker.

---

## Prompt 2 — Generate Insights

**Location:** `agent.py:562-648` — `_generate_insights()`
**Model:** `gpt-5.4`
**Max tokens:** 8192
**Temperature:** 0

The preamble is dynamic based on source type:

- **Meetings** (`clickup_pdf`, `speaker_transcript`, `subtitle_transcript`, `plain_text`):
  ```
  You are analyzing a recorded team meeting transcript.

  Meeting: {title}
  Date: {date}
  Participants: {attendees}
  ```

- **Posts/articles** (`linkedin_post`, `markdown_article`, `generic_pdf`, `generic_content`):
  ```
  You are analyzing a {label}.

  Title: {title}
  Date: {date}
  Author/Source: {attendees}
  ```

```
{preamble}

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

**For non-ClickUp sources only**, this block is appended:

```
KEY TAKEAWAYS — extract 5-15 bullet points:
Each bullet is one complete sentence stating a key point, finding, concept,
or recommendation explicitly present in the content. Do not fabricate.

KEY TOPICS — extract 3-8 main topic sections:
Each topic has a title (the topic name), points (3-6 bullet points about
that topic), and text (1-2 sentence summary of the topic).
Only create a topic if it has at least 2 substantive points.
```

**Output schema:**

| Field | ClickUp | Non-ClickUp |
|---|---|---|
| `executive_summary` | ✅ | ✅ |
| `participants_and_roles` | ✅ | ✅ |
| `decisions_made` | ✅ | ✅ |
| `action_items` | ✅ | ✅ |
| `technical_details` | ✅ | ✅ |
| `open_questions_and_risks` | ✅ | ✅ |
| `tensions_and_misalignments` | ✅ | ✅ |
| `what_was_left_unsaid` | ✅ | ✅ |
| `strategic_insights` | ✅ | ✅ |
| `recommended_next_steps` | ✅ | ✅ |
| `extracted_stats` | ✅ | ✅ |
| `key_takeaways` | ❌ (from Stage 1) | ✅ |
| `key_topics` | ❌ (from Stage 1) | ✅ |

---

## Prompt 3 — Classify & Structure into Knowledge Units

**Location:** `agent.py:775-1004` — `_classify_and_structure()`
**Model:** `gpt-5.4`
**Max tokens:** 8192
**Temperature:** 0

The `{scope_rules}` block is dynamic:

| Source Type | Word Count | Rules |
|---|---|---|
| `linkedin_post` | any | max 12 units, skip 1-sentence concepts |
| `clickup_pdf` / `speaker_transcript` / `subtitle_transcript` | > 3000 | 15–35 units |
| `clickup_pdf` / `speaker_transcript` / `subtitle_transcript` | ≤ 3000 | 8–20 units |
| `plain_text` / `generic_pdf` / `generic_content` | > 3000 | 15–35 units |
| same | 500–3000 | 5–15 units |
| same | < 500 | max 8 units |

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
- Each unit gets only the stats directly about its concept
```

**Output schema:** `knowledge_units[].{concept_name, matched_keyword, bucket_tag, explanation, variations_of_phrasing, use_cases, related_subtopics, associated_stats[]}`

---

## Agent Orchestration System Prompt

**Location:** `agent.py:1332-1358` — `SYSTEM_PROMPT`
**Drives:** the agentic tool-call loop that sequences all four stages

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
