from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

OUT_DIR = Path("out")

LOAD_DOCS_DIR = OUT_DIR / "6_load_docs"
INPUT_DOCUMENTS_PATH = LOAD_DOCS_DIR / "documents.json"

CONSOLIDATED_CONCEPTS_PATH = (
    OUT_DIR / "5_consolidate_concepts" / "document_concepts_consolidated.json"
)

EXTRACT_CONCEPTS_DIR = OUT_DIR / "7_apply_concepts"
OUTPUT_DOCUMENTS_PATH = EXTRACT_CONCEPTS_DIR / "documents_with_concepts.json"
SUMMARY_OUTPUT_PATH = EXTRACT_CONCEPTS_DIR / "concepts_summary.json"

BODY_CHARS = 3000


def compile_concept_patterns(
    concept_map: dict[str, list[str]],
) -> dict[str, list[re.Pattern]]:
    """Pre-compile a word-boundary regex pattern for each alias in a concept map, normalising whitespace so multi-word terms match across varying spacing."""
    compiled: dict[str, list[re.Pattern]] = {}

    for concept, terms in concept_map.items():
        patterns = []
        for term in terms:
            normalized_term = (term or "").strip()
            if not normalized_term:
                continue

            escaped = re.escape(normalized_term.casefold())
            escaped = escaped.replace(r"\ ", r"\s+")
            patterns.append(re.compile(rf"\b{escaped}\b", re.IGNORECASE))

        if patterns:
            compiled[concept] = patterns

    return compiled


def load_documents(path: Path) -> list[dict]:
    """Load and return the list of document records from a JSON file, raising ValueError if the root is not a list."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected input JSON to be a list of document objects.")

    return data


def load_consolidated_concepts(
    path: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Load the consolidated concepts JSON and return validated, normalised actions and objects dicts, each mapping a canonical name to its list of aliases."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Expected consolidated concepts JSON to be an object.")

    actions = data.get("actions", {})
    objects = data.get("objects", {})

    if not isinstance(actions, dict):
        raise ValueError(
            "Expected 'actions' to be an object in consolidated concepts JSON."
        )
    if not isinstance(objects, dict):
        raise ValueError(
            "Expected 'objects' to be an object in consolidated concepts JSON."
        )

    normalized_actions: dict[str, list[str]] = {}
    for concept, terms in actions.items():
        if not isinstance(concept, str):
            continue
        if not isinstance(terms, list):
            continue
        normalized_terms = [
            term for term in terms if isinstance(term, str) and term.strip()
        ]
        if normalized_terms:
            normalized_actions[concept] = normalized_terms

    normalized_objects: dict[str, list[str]] = {}
    for concept, terms in objects.items():
        if not isinstance(concept, str):
            continue
        if not isinstance(terms, list):
            continue
        normalized_terms = [
            term for term in terms if isinstance(term, str) and term.strip()
        ]
        if normalized_terms:
            normalized_objects[concept] = normalized_terms

    return normalized_actions, normalized_objects


def build_feature_text(doc: dict, body_chars: int) -> str:
    """Concatenate a document's title, all heading texts, and a truncated body excerpt into a single lowercased string for pattern matching."""
    title = doc.get("title", "") or ""
    headings = " ".join(
        h.get("text", "") for h in doc.get("headings", []) if h.get("text")
    )
    body_excerpt = (doc.get("body_excerpt", "") or "")[:body_chars]

    parts = [title, headings, body_excerpt]
    return "\n".join(part for part in parts if part).casefold()


def match_concepts(
    text: str, compiled_patterns: dict[str, list[re.Pattern]]
) -> list[str]:
    """Return a sorted list of concept names whose any alias pattern matches anywhere in the text."""
    matches: list[str] = []

    for concept, patterns in compiled_patterns.items():
        if any(pattern.search(text) for pattern in patterns):
            matches.append(concept)

    return sorted(matches)


def count_concepts(
    text: str, compiled_patterns: dict[str, list[re.Pattern]]
) -> dict[str, int]:
    """Count total alias match occurrences per concept in the text, returning only concepts with at least one hit."""
    counts: dict[str, int] = {}

    for concept, patterns in compiled_patterns.items():
        total = 0
        for pattern in patterns:
            total += len(pattern.findall(text))
        if total > 0:
            counts[concept] = total

    return dict(sorted(counts.items()))


def enrich_document(
    doc: dict,
    body_chars: int,
    action_patterns: dict[str, list[re.Pattern]],
    object_patterns: dict[str, list[re.Pattern]],
) -> dict:
    """Add concept match and count fields to a document record, returning a new dict with the original fields plus the enriched concepts."""
    feature_text = build_feature_text(doc, body_chars=body_chars)

    matched_actions = match_concepts(feature_text, action_patterns)
    matched_objects = match_concepts(feature_text, object_patterns)

    action_counts = count_concepts(feature_text, action_patterns)
    object_counts = count_concepts(feature_text, object_patterns)

    enriched = dict(doc)
    enriched["feature_text_char_count"] = len(feature_text)
    enriched["matched_actions"] = matched_actions
    enriched["matched_objects"] = matched_objects
    enriched["matched_concepts"] = sorted(set(matched_actions + matched_objects))
    enriched["action_counts"] = action_counts
    enriched["object_counts"] = object_counts

    return enriched


def summarize_documents(docs: Iterable[dict]) -> dict:
    """Aggregate enriched document records into a summary showing total/usable document counts and how many documents each concept matched."""
    total_docs = 0
    usable_docs = 0
    docs_with_any_concept = 0

    action_totals: dict[str, int] = {}
    object_totals: dict[str, int] = {}

    for doc in docs:
        total_docs += 1
        if doc.get("usable_for_graph"):
            usable_docs += 1

        matched_concepts = doc.get("matched_concepts", [])
        if matched_concepts:
            docs_with_any_concept += 1

        for concept in doc.get("matched_actions", []):
            action_totals[concept] = action_totals.get(concept, 0) + 1

        for concept in doc.get("matched_objects", []):
            object_totals[concept] = object_totals.get(concept, 0) + 1

    return {
        "total_documents": total_docs,
        "usable_documents": usable_docs,
        "documents_with_any_concept": docs_with_any_concept,
        "action_document_counts": dict(sorted(action_totals.items())),
        "object_document_counts": dict(sorted(object_totals.items())),
    }


def validate_inputs() -> None:
    """Raise FileNotFoundError if the documents JSON or consolidated concepts JSON are missing."""
    missing = []

    if not INPUT_DOCUMENTS_PATH.exists():
        missing.append(str(INPUT_DOCUMENTS_PATH))
    if not CONSOLIDATED_CONCEPTS_PATH.exists():
        missing.append(str(CONSOLIDATED_CONCEPTS_PATH))

    if missing:
        joined = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required input paths:\n{joined}")


def main() -> None:
    """Enrich all documents with concept match concepts and write the enriched records and a corpus-level summary to disk."""
    validate_inputs()

    docs = load_documents(INPUT_DOCUMENTS_PATH)
    actions, objects = load_consolidated_concepts(CONSOLIDATED_CONCEPTS_PATH)

    action_patterns = compile_concept_patterns(actions)
    object_patterns = compile_concept_patterns(objects)

    enriched_docs = [
        enrich_document(
            doc,
            body_chars=BODY_CHARS,
            action_patterns=action_patterns,
            object_patterns=object_patterns,
        )
        for doc in docs
    ]
    summary = summarize_documents(enriched_docs)

    EXTRACT_CONCEPTS_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_DOCUMENTS_PATH.write_text(
        json.dumps(enriched_docs, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    SUMMARY_OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote {len(enriched_docs)} enriched documents to {OUTPUT_DOCUMENTS_PATH}")
    print(f"Wrote feature summary to {SUMMARY_OUTPUT_PATH}")
    print(
        f"Loaded {len(actions)} actions and {len(objects)} objects from {CONSOLIDATED_CONCEPTS_PATH}"
    )


if __name__ == "__main__":
    main()
