# nc-mvp-knowledge-graph

A ten-step pipeline that turns a plain list of URLs into a set of subject-matter communities — the foundation of a knowledge graph that can surface relationships between documents. Starting from raw web pages, it downloads content, filters noise, extracts semantic concepts with an LLM, builds a graph, and clusters documents into labelled groupings.

## Prerequisites

- **Python 3.14+** and **[Poetry](https://python-poetry.org/)**
- A **[Cloudflare Browser Rendering](https://developers.cloudflare.com/browser-rendering/)** account (used in step 1 to render JavaScript-heavy pages)
- An **OpenAI API key** (used in steps 2, 3, 5, and 10)

## Getting started

```bash
# 1. Install dependencies
poetry install

# 2. Create your input file — one URL per line, blank lines and # comments ignored
cp urls.example.txt urls.txt   # or create urls.txt from scratch

# 3. Set up your environment variables
cp .env.example .env           # then fill in the values below
```

Your `.env` file needs at minimum:

```
CLOUDFLARE_API_TOKEN=...
CLOUDFLARE_ACCOUNT_ID=...
OPENAI_API_KEY=...
```

## Running the pipeline

Each step reads from the previous step's output. Run the scripts in order using the Poetry-registered commands:

```bash
poetry run download_md
poetry run classify_relevance
poetry run extract_concepts
poetry run summarize_concepts
poetry run consolidate_concepts
poetry run load_docs
poetry run apply_concepts
poetry run build_graph
poetry run cluster_graph
poetry run label_communities
```

All output lands in `out/` (git-ignored). Every script is safe to re-run — it skips work that is already done and overwrites only what it needs to.

## Pipeline overview

1. **download_md** — Fetches each URL as markdown via the Cloudflare Browser Rendering API and records the result in a manifest CSV.
2. **classify_relevance** — Uses an AI model to decide whether each downloaded page contains meaningful content worth keeping.
3. **extract_concepts** — Uses an AI model to pull a small set of _actions_ (user tasks) and _objects_ (service nouns) from each relevant page.
4. **summarize_concepts** — Aggregates the per-file concepts into a corpus-wide frequency table (no model calls).
5. **consolidate_concepts** — Uses an AI model to merge near-duplicate terms into a canonical vocabulary, with aliases tracked.
6. **load_docs** — Assembles structured JSON records for every document, joining download metadata, relevance flags, headings, and resolved internal links (no model calls).
7. **apply_concepts** — Matches the canonical vocabulary against each document using regex, tagging every document with its matched actions and objects (no model calls).
8. **build_graph** — Constructs a NetworkX graph linking documents to their headings, concepts, and internal link targets, and exports it as GraphML (no model calls).
9. **cluster_graph** — Projects documents into a similarity graph, runs Louvain community detection, and writes communities, a Markdown report, and a GraphML projection (no model calls).
10. **label_communities** — Uses an AI model to assign a human-readable label, summary, and confidence level to each community.

## Pipeline detailed overview

### 1_download_md.py

Downloads a list of URLs as markdown using the [Cloudflare Browser Rendering API](https://developers.cloudflare.com/browser-rendering/) and records the results in a manifest CSV.

**Inputs**

- `urls.txt` — one URL per line; blank lines and `#` comments are ignored
- `.env` — must contain `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`; optional variables control concurrency, timeouts, and retry behaviour

**Outputs**

- `out/md/<filename>.md` — one markdown file per URL, named by flattening the URL's host and path into a filesystem-safe string
- `out/1_manifest/manifest.csv` — a running log of every attempted URL with its timestamp, derived filename, status (`success`, `success_with_junk`, `failed_http_*`, `failed`), extracted page title, and any error message

**Behaviour**

- Skips URLs whose output file already exists, so the script is safe to re-run incrementally
- Applies per-host overrides (extended timeouts, custom user-agent strings) for sites known to be slow or bot-aware
- Flags downloaded pages that contain known browser-gate fallback markers as `success_with_junk`
- Stops early if too many consecutive 429 rate-limit responses are received

### 2_classify_relevance.py

Reads the downloaded markdown files and uses an OpenAI model to decide whether each page contains meaningful content worth keeping for later processing.

**Inputs**

- `out/1_manifest/manifest.csv` — the manifest produced by `1_download_md.py`
- `out/md/` — the downloaded markdown files
- `.env` — must contain `OPENAI_API_KEY`; `OPENAI_MODEL` is optional (defaults to `gpt-5.4-nano`)

**Outputs**

- `out/2_manifest_relevant/manifestRelevant.csv` — one row per file with columns `url`, `filename`, and `isRelevant` (`True`/`False`)

**Behaviour**

- Skips files that already have a row in the output CSV, so the script is safe to re-run incrementally
- Marks empty files as `False` immediately without calling the model
- Truncates each page to 18,000 characters before sending to the model to stay within context limits
- The model is instructed to lean toward `True` when uncertain, so only clear junk (browser gates, blocked pages, empty content) is excluded

### 3_extract_concepts.py

Reads each relevant markdown file and uses an OpenAI model to extract a small, conservative set of **actions** and **objects** that describe what the page is mainly for.

**Inputs**

- `out/2_manifest_relevant/manifestRelevant.csv` — the relevance manifest produced by `2_classify_relevance.py`
- `out/md/` — the downloaded markdown files
- `.env` — must contain `OPENAI_API_KEY`; `OPENAI_MODEL` is optional

**Outputs**

- `out/3_extract_concepts/document_concepts.json` — a JSON object keyed by filename, each entry containing the source `url`, a list of `actions` (short user-task phrases, e.g. `"renew license"`), and a list of `objects` (service noun phrases, e.g. `"driver license"`)

**Behaviour**

- Skips files already present in the output JSON, so the script is safe to re-run incrementally
- The JSON file is written after every successful extraction, so a partial run is not lost
- Truncates each page to 18,000 characters before sending to the model
- The model is prompted to be conservative: at most 3 actions and 5 objects per page, deduplicated and lowercased, favouring specific user-task language over generic or procedural terms

### 4_summarize_concepts.py

Aggregates the per-file concepts extracted in the previous step into a single frequency summary, showing how often each action and object appears across all documents.

**Inputs**

- `out/3_extract_concepts/document_concepts.json` — the concepts JSON produced by `3_extract_concepts.py`

**Outputs**

- `out/4_summarize_concepts/document_concepts_summary.json` — a JSON object containing `total_files` (document count) and two frequency maps, `action_counts` and `object_counts`, each sorted by descending frequency then alphabetically

**Behaviour**

- No model calls; this is a pure aggregation step with no external dependencies
- Sorting by frequency descending makes the most cross-cutting concepts immediately visible at the top of each list

### 5_consolidate_concepts.py

Takes the raw frequency summary and uses an OpenAI model to produce a canonical vocabulary: a compact set of actions and objects where near-duplicates are merged, each with a list of the aliases it absorbed.

**Inputs**

- `out/4_summarize_concepts/document_concepts_summary.json` — the frequency summary produced by `4_summarize_concepts.py`
- `.env` — must contain `OPENAI_API_KEY` (model is hardcoded to `gpt-5.4-mini` for this higher-reasoning step)

**Outputs**

- `out/5_consolidate_concepts/document_concepts_consolidated.json` — a JSON object with three keys:
  - `actions` — canonical action names mapped to a list of absorbed aliases (max 14)
  - `objects` — canonical object names mapped to a list of absorbed aliases (max 24)
  - `dropped` — candidates the model rejected as not worth keeping

**Behaviour**

- Before calling the model, candidates are pre-filtered in code: terms appearing fewer than 2 times across all documents are dropped, as are known junk substrings (UI chrome, social media handles, banner/alert language), overly long phrases (> 5 words), and a small stopword list
- The model is called once with the surviving candidates and their counts, instructed to merge near-duplicates without over-compressing semantically distinct concepts
- The model's response is validated against the expected shape and hard count limits before being written to disk

### 6_load_docs.py

Assembles a structured JSON record for every markdown file, joining it with metadata from the download manifest and the relevance manifest, and resolving cross-document links.

**Inputs**

- `out/md/` — the downloaded markdown files
- `out/1_manifest/manifest.csv` — download status, URL, and title metadata
- `out/2_manifest_relevant/manifestRelevant.csv` — relevance classifications (optional; documents default to included if absent)

**Outputs**

- `out/6_load_docs/documents.json` — one record per usable document, containing: filename, URL, title, headings, resolved internal links, external link count, word/char counts, a 1,000-character body excerpt, relevance flag, and a `usable_for_graph` boolean
- `out/6_load_docs/manifest_gaps.json` — anomalies found during loading: documents excluded by the relevance manifest, manifest rows with no corresponding file on disk, and filename/URL conflicts within the manifest

**Behaviour**

- No model calls; this is a pure data-loading and enrichment step
- Links are resolved against the manifest by canonicalizing URLs (fragment and query string stripped, trailing slash normalized) and matching `.md` hrefs directly by filename
- Documents with `isRelevant = false` are excluded from `documents.json` and recorded in `manifest_gaps.json` instead
- The `usable_for_graph` flag is set to `true` when the manifest status is `success` and the document has not been explicitly excluded by relevance

### 7_apply_concepts.py

Applies the consolidated concept vocabulary to each document record by matching alias patterns against its title, headings, and body, producing enriched documents ready for graph construction.

**Inputs**

- `out/6_load_docs/documents.json` — the document records produced by `6_load_docs.py`
- `out/5_consolidate_concepts/document_concepts_consolidated.json` — the canonical vocabulary produced by `5_consolidate_concepts.py`

**Outputs**

- `out/7_apply_concepts/documents_with_features.json` — the full document records with four new fields added: `matched_actions`, `matched_objects`, `matched_concepts` (union of both), and per-concept match counts (`action_counts`, `object_counts`)
- `out/7_apply_concepts/feature_summary.json` — corpus-level counts showing how many documents each action and object matched, plus totals for usable and concept-bearing documents

**Behaviour**

- No model calls; matching is done entirely with pre-compiled word-boundary regexes
- Feature text is built from the document's title, all heading texts, and up to 5,000 characters of body excerpt — headings are weighted alongside the title rather than lost in the full body
- Each canonical concept matches if any of its aliases hits; counts accumulate across all aliases, so a concept with many aliases scores higher on frequency-heavy pages
- All alias patterns are compiled once at startup rather than per document

### 8_build_graph.py

Constructs a NetworkX graph from the enriched documents and writes it as a GraphML file, connecting documents to their headings, matched concepts, and internal link targets.

**Inputs**

- `out/7_apply_concepts/documents_with_features.json` — the enriched document records produced by `7_apply_concepts.py`

**Outputs**

- `out/8_build_graph/service_graph.graphml` — the graph in GraphML format, readable by tools such as Gephi, NetworkX, and graph databases
- `out/8_build_graph/graph_summary.json` — counts of nodes and edges by type, plus the number of documents excluded at each filtering stage

**Behaviour**

- No model calls; this is a pure graph construction step
- Three node types are created: `document` (one per usable page), `concept` (shared across all documents that matched it), and `heading` (also shared — identical headings from different pages collapse onto a single node)
- Three edge types connect them: `HAS_HEADING`, `HAS_CONCEPT`, and `LINKS_TO`
- Documents flagged as structural noise (attachment downloads, 404 pages, security verification screens) are excluded before graph construction, even if they passed the earlier relevance filter
- Generic actions such as `contact` and `request` are suppressed unless the document's title or top headings confirm that action is the page's primary purpose, reducing spurious edges from pages that merely mention the term in passing

### 9_cluster_graph.py

Projects the document set into a document-to-document similarity graph, runs Louvain community detection to find natural groupings, and writes the results as a structured JSON file, a human-readable Markdown report, and a GraphML file of the projection.

**Inputs**

- `out/7_apply_concepts/documents_with_concepts.json` — the enriched document records produced by `7_apply_concepts.py`

**Outputs**

- `out/9_cluster_graph/communities.json` — full community data including member documents, top objects/actions/headings, strongest internal edges, and a suggested label per community; also includes object frequency data, hub pages removed, and high-frequency objects skipped
- `out/9_cluster_graph/community_report.md` — a human-readable Markdown summary of each community (filtered to minimum size 2), listing top documents, concepts, headings, and strongest connections
- `out/9_cluster_graph/document_projection.graphml` — the pruned document-to-document projection graph in GraphML format
- `out/9_cluster_graph/hub_pages.json` — the list of hub page nodes removed before clustering

**Behaviour**

- No model calls; clustering is entirely algorithmic
- A document-to-document projection is built first: two documents share an edge if they link to each other or share matched objects; shared-object edges are weighted by rarity (objects appearing in fewer documents produce stronger connections), and objects appearing in more than 100 documents are skipped entirely to avoid over-connecting everything
- Pages with generic hub titles (e.g. `"home"`, `"services"`, `"living"`) are removed before clustering because their high connectivity would pull unrelated documents into the same community
- Community detection uses the Louvain algorithm with a fixed seed for reproducibility, and communities are sorted largest-first
- Each community receives a suggested label derived from its most common objects, then actions, then headings

### 10_label_communities.py

Uses an OpenAI model to assign a human-readable label, a one-sentence summary, a meaningfulness flag, and a confidence level to each community produced by the previous step.

**Inputs**

- `out/9_cluster_graph/communities.json` — the community data produced by `9_cluster_graph.py`
- `.env` — must contain `OPENAI_API_KEY` (model is hardcoded to `gpt-5.4-mini`)

**Outputs**

- `out/10_label_communities/community_labels.json` — a list of label objects, one per community, each containing: `community_id`, `size`, `rule_based_label` (the algorithmically derived label from the previous step), `label` (model-assigned), `summary`, `is_meaningful`, and `confidence` (`"high"`, `"medium"`, or `"low"`)

**Behaviour**

- Skips communities with fewer than 2 documents and communities that already have a label in the output file, so the script is safe to re-run incrementally
- The output file is written after every successful labelling call, so a partial run is not lost
- The model receives the rule-based label from the previous step alongside the top objects, actions, headings, and documents, and may refine it or replace it entirely
- Communities that appear noisy or are mostly site infrastructure can be flagged as `is_meaningful: false`, allowing downstream steps to filter them out
