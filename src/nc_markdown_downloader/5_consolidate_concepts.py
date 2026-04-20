from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
SUMMARY_PATH = OUT_DIR / "4_summarize_concepts" / "document_concepts_summary.json"
OUTPUT_PATH = OUT_DIR / "5_consolidate_concepts" / "document_concepts_consolidated.json"

MIN_ACTION_COUNT = 2
MIN_OBJECT_COUNT = 2  # was 3
MAX_ACTIONS = 14
MAX_OBJECTS = 24
MAX_WORDS_PER_CANDIDATE = 5  # was 4

JUNK_SUBSTRINGS = [
    "privacy policy",
    "home page",
    "website",
    "feedback",
    "cookie",
    "cookies",
    "menu",
    "navigation",
    "search results",
    "learn more",
    "view details",
    "click",
    "tap here",
    "read more",
    "skip to main content",
    "official website",
    "follow us",
    "facebook",
    "instagram",
    "twitter",
    "youtube",
    "linkedin",
]

BANNER_ALERT_SUBSTRINGS = [
    "fraudulent text",
    "text scam",
    "text scams",
    "scam text",
    "scam message",
    "scam messages",
    "fraud alert",
    "spam",
]

GENERIC_ACTION_STOPWORDS = {
    "issue",
    "request assistance",
}

GENERIC_OBJECT_STOPWORDS = {
    "services",
    "assistance",
    "help",
    "information",
    "page",
    "website",
}


def load_summary(path: Path) -> dict[str, Any]:
    """Load and return the concepts summary JSON produced by the previous step."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_client_and_model() -> tuple[OpenAI, str]:
    """Load the OpenAI API key from environment variables and return a client configured to use the consolidation model."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = "gpt-5.4-mini"  # use a better model for this

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), model


def normalize_term(term: str) -> str:
    """Lowercase, strip, and collapse internal whitespace in a term for consistent comparison."""
    return " ".join(term.casefold().strip().split())


def filter_candidates(counts: dict[str, int], min_count: int) -> dict[str, int]:
    """Return only the terms that appear at least `min_count` times across all documents."""
    return {term: count for term, count in counts.items() if count >= min_count}


def is_junk_candidate(term: str, kind: str) -> bool:
    """Return True if a term should be excluded before sending to the model — covers UI chrome, banner language, overly long phrases, and known stopwords."""
    normalized = normalize_term(term)

    if not normalized:
        return True

    if any(junk in normalized for junk in JUNK_SUBSTRINGS):
        return True

    # very targeted cleanup for repeated sitewide banner/alert language
    if any(junk in normalized for junk in BANNER_ALERT_SUBSTRINGS):
        return True

    if len(normalized.split()) > MAX_WORDS_PER_CANDIDATE:
        return True

    if kind == "action" and normalized in GENERIC_ACTION_STOPWORDS:
        return True

    if kind == "object" and normalized in GENERIC_OBJECT_STOPWORDS:
        return True

    return False


def drop_junk_candidates(counts: dict[str, int], kind: str) -> dict[str, int]:
    """Remove all junk terms from a counts dict, returning only the clean candidates."""
    cleaned: dict[str, int] = {}

    for term, count in counts.items():
        if is_junk_candidate(term, kind=kind):
            continue
        cleaned[term] = count

    return cleaned


def sort_counts_desc(counts: dict[str, int]) -> dict[str, int]:
    """Sort a counts dict by descending frequency, breaking ties alphabetically."""
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold())))


def build_prompt(action_counts: dict[str, int], object_counts: dict[str, int]) -> str:
    """Build the consolidation prompt, embedding the candidate action and object counts as JSON for the model to reason over."""
    return f"""
You are consolidating extracted service concepts into a compact, useful vocabulary for a government-services graph.

Return JSON only in this exact shape:
{{
  "actions": {{
    "canonical_action_name": ["alias 1", "alias 2"]
  }},
  "objects": {{
    "canonical_object_name": ["alias 1", "alias 2"]
  }},
  "dropped": ["candidate 1", "candidate 2"]
}}

Hard constraints:
- Be selective, but do not over-compress.
- Output at most {MAX_ACTIONS} actions.
- Output at most {MAX_OBJECTS} objects.
- Every alias in "actions" and "objects" must come directly from the candidate lists below.
- Do not invent new aliases.
- Canonical names may be normalized summaries, but they must stay close to the candidate language.
- Canonical names must be short, lowercase, and reusable.

Selection rules for actions:
- Keep durable, reusable user tasks.
- Prefer concrete service-task actions over generic website behavior.
- It is okay to keep specific actions like:
  "renew vehicle registration", "request public records", "file consumer complaint".
- Avoid page-mechanic actions and obvious UI behavior.
- Do not collapse everything into overly generic verbs if the specific task wording is more meaningful.

Selection rules for objects:
- Keep concrete, user-facing service objects.
- Good examples: driver license, vehicle registration, tax refund, court date, public hearing, permit application.
- Do NOT keep:
  - places
  - websites
  - UI elements
  - page sections
  - generic site chrome
  - repeated banner/alert language
- But do keep distinct durable service concepts when they are meaningfully different.
- Do not over-merge semantically different objects just because they are loosely related.
  For example, do not collapse distinct concepts like "court records" and "documents" unless the match is clearly justified.

Additional guidance:
- Merge near-duplicates when they are truly near-duplicates.
- Do not force broad abstractions if a more specific service concept is more useful.
- Keep concepts genuinely useful across multiple documents.
- Use "dropped" for rejected candidates that looked plausible but should not be kept.
- Prefer a practical service vocabulary over an ultra-minimal one.
- Smaller is better, but losing important distinctions is bad.

Candidate actions with counts:
{json.dumps(action_counts, indent=2, ensure_ascii=False)}

Candidate objects with counts:
{json.dumps(object_counts, indent=2, ensure_ascii=False)}
"""


def validate_output(data: dict[str, Any]) -> dict[str, Any]:
    """Assert that the model's response matches the expected shape and hard constraints, raising ValueError if not."""
    if not isinstance(data, dict):
        raise ValueError("Model output must be a JSON object.")

    actions = data.get("actions", {})
    objects = data.get("objects", {})
    dropped = data.get("dropped", [])

    if not isinstance(actions, dict):
        raise ValueError("'actions' must be an object.")
    if not isinstance(objects, dict):
        raise ValueError("'objects' must be an object.")
    if not isinstance(dropped, list):
        raise ValueError("'dropped' must be a list.")

    if len(actions) > MAX_ACTIONS:
        raise ValueError(
            f"Model returned too many actions: {len(actions)} > {MAX_ACTIONS}"
        )
    if len(objects) > MAX_OBJECTS:
        raise ValueError(
            f"Model returned too many objects: {len(objects)} > {MAX_OBJECTS}"
        )

    for bucket_name, bucket in [("actions", actions), ("objects", objects)]:
        for canonical, aliases in bucket.items():
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(f"Invalid canonical name in '{bucket_name}'.")
            if not isinstance(aliases, list):
                raise ValueError(
                    f"Aliases for '{canonical}' in '{bucket_name}' must be a list."
                )
            for alias in aliases:
                if not isinstance(alias, str) or not alias.strip():
                    raise ValueError(
                        f"Invalid alias under '{canonical}' in '{bucket_name}'."
                    )

    return {
        "actions": actions,
        "objects": objects,
        "dropped": dropped,
    }


def consolidate_concepts(
    client: OpenAI,
    model: str,
    action_counts: dict[str, int],
    object_counts: dict[str, int],
) -> dict[str, Any]:
    """Send the candidate concepts to the model and return a validated consolidation mapping canonical names to their aliases."""
    prompt = build_prompt(action_counts, object_counts)

    response = client.responses.create(
        model=model,
        input=prompt,
    )

    text = response.output_text.strip()
    data = json.loads(text)
    return validate_output(data)


def main() -> None:
    """Filter and clean the frequency summary, call the model once to consolidate candidates into a canonical vocabulary, and write the result to disk."""
    summary = load_summary(SUMMARY_PATH)
    client, model = get_client_and_model()

    raw_action_counts = summary.get("action_counts", {})
    raw_object_counts = summary.get("object_counts", {})

    action_counts = filter_candidates(raw_action_counts, min_count=MIN_ACTION_COUNT)
    object_counts = filter_candidates(raw_object_counts, min_count=MIN_OBJECT_COUNT)

    action_counts = drop_junk_candidates(action_counts, kind="action")
    object_counts = drop_junk_candidates(object_counts, kind="object")

    action_counts = sort_counts_desc(action_counts)
    object_counts = sort_counts_desc(object_counts)

    print(f"Model: {model}")
    print(f"Candidate actions (count >= {MIN_ACTION_COUNT}): {len(action_counts)}")
    print(f"Candidate objects (count >= {MIN_OBJECT_COUNT}): {len(object_counts)}")
    print("")

    consolidated = consolidate_concepts(
        client=client,
        model=model,
        action_counts=action_counts,
        object_counts=object_counts,
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote: {OUTPUT_PATH}")
    print(f"Final actions: {len(consolidated['actions'])}")
    print(f"Final objects: {len(consolidated['objects'])}")
    print(f"Dropped: {len(consolidated.get('dropped', []))}")


if __name__ == "__main__":
    main()
