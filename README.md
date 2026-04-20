# nc-markdown-downloader

## 1_download_md.py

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

## 2_classify_relevance.py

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

## 3_extract_concepts.py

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

## 4_summarize_concepts.py

Aggregates the per-file concepts extracted in the previous step into a single frequency summary, showing how often each action and object appears across all documents.

**Inputs**

- `out/3_extract_concepts/document_concepts.json` — the concepts JSON produced by `3_extract_concepts.py`

**Outputs**

- `out/4_summarize_concepts/document_concepts_summary.json` — a JSON object containing `total_files` (document count) and two frequency maps, `action_counts` and `object_counts`, each sorted by descending frequency then alphabetically

**Behaviour**

- No model calls; this is a pure aggregation step with no external dependencies
- Sorting by frequency descending makes the most cross-cutting concepts immediately visible at the top of each list

## 5_consolidate_concepts.py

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

## 6_load_docs.py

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

## 7_apply_concepts.py

Applies the consolidated concept vocabulary to each document record by matching alias patterns against its title, headings, and body, producing enriched documents ready for graph construction.

**Inputs**

- `out/6_load_docs/documents.json` — the document records produced by `6_load_docs.py`
- `out/5_consolidate_concepts/document_concepts_consolidated.json` — the canonical vocabulary produced by `5_consolidate_concepts.py`

**Outputs**

- `out/7_apply_concepts/documents_with_features.json` — the full document records with four new fields added: `matched_actions`, `matched_objects`, `matched_concepts` (union of both), and per-concept match counts (`action_counts`, `object_counts`)
- `out/7_apply_concepts/feature_summary.json` — corpus-level counts showing how many documents each action and object matched, plus totals for usable and concept-bearing documents

**Behaviour**

- No model calls; matching is done entirely with pre-compiled word-boundary regexes
- Feature text is built from the document's title, all heading texts, and up to 3,000 characters of body excerpt — headings are weighted alongside the title rather than lost in the full body
- Each canonical concept matches if any of its aliases hits; counts accumulate across all aliases, so a concept with many aliases scores higher on frequency-heavy pages
- All alias patterns are compiled once at startup rather than per document

## 8_build_graph.py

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
