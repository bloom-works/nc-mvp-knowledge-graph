from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
SUMMARY_PATH = OUT_DIR / "document_concepts_summary.json"
OUTPUT_PATH = OUT_DIR / "document_concepts_consolidated.json"


def load_summary(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_client_and_model() -> tuple[OpenAI, str]:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-nano").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), model


def filter_candidates(counts: dict[str, int], min_count: int) -> dict[str, int]:
    return {term: count for term, count in counts.items() if count >= min_count}


def build_prompt(action_counts: dict[str, int], object_counts: dict[str, int]) -> str:
    return f"""
You are consolidating extracted service concepts into a compact vocabulary for a graph/RAG system.

Return JSON only in this exact shape:
{{
  "actions": {{
    "canonical_action_name": ["alias 1", "alias 2"]
  }},
  "objects": {{
    "canonical_object_name": ["alias 1", "alias 2"]
  }}
}}

Goal:
- Build a compact, reusable concept dictionary.
- Keep it much smaller than the raw extracted lists.
- Prefer something in the range of roughly 2x-3x the size of the original hand-made seed list, not hundreds of entries.
- Merge near-duplicates and over-specific variants into broader canonical concepts.
- Drop obvious UI junk, boilerplate, website chrome, and weird one-offs.
- Prefer concepts useful for public-service and task-oriented retrieval.

Important rules:
- Be conservative.
- Canonical keys should be short, normalized, lowercase.
- Aliases should also be lowercase.
- Keep only concepts that are genuinely useful across multiple documents.
- Merge variants into a broader category where possible.
- Do not preserve every phrase.
- Favor user tasks and service entities over page mechanics.
- Avoid junk like "click", "view details", "home page", "cookies", "website feedback", etc.
- Avoid person names and political branding unless they clearly represent a durable service concept.
- For actions, prefer reusable verbs like:
  renew, apply, pay, report, replace, register, file, request, check, search
- For objects, prefer reusable service nouns like:
  driver license, permit, vehicle registration, tax refund, unemployment benefits, court date

Original seed style:
ACTIONS = {{
    "renew": ["renew", "renewal"],
    "apply": ["apply", "application"],
    "pay": ["pay", "payment"],
    "report": ["report", "complaint", "notify"],
    "replace": ["replace", "replacement", "duplicate"],
    "register": ["register", "registration"],
}}

OBJECTS = {{
    "licence": ["licence", "license", "id card", "real id"],
    "permit": ["permit"],
    "ticket": ["ticket"],
    "fine": ["fine", "penalty"],
    "benefit": ["benefit", "assistance"],
    "tax": ["tax", "refund"],
    "vehicle": ["vehicle", "car", "driving", "driver", "dmv"],
    "fishing": ["fishing", "angler"],
}}

Candidate actions with counts:
{json.dumps(action_counts, indent=2, ensure_ascii=False)}

Candidate objects with counts:
{json.dumps(object_counts, indent=2, ensure_ascii=False)}
"""


def consolidate_concepts(
    client: OpenAI,
    model: str,
    action_counts: dict[str, int],
    object_counts: dict[str, int],
) -> dict:
    prompt = build_prompt(action_counts, object_counts)

    response = client.responses.create(
        model=model,
        input=prompt,
    )

    text = response.output_text.strip()
    data = json.loads(text)

    return data


def main() -> None:
    summary = load_summary(SUMMARY_PATH)
    client, model = get_client_and_model()

    raw_action_counts = summary.get("action_counts", {})
    raw_object_counts = summary.get("object_counts", {})

    action_counts = filter_candidates(raw_action_counts, min_count=2)
    object_counts = filter_candidates(raw_object_counts, min_count=2)

    print(f"Model: {model}")
    print(f"Candidate actions (count >= 2): {len(action_counts)}")
    print(f"Candidate objects (count >= 2): {len(object_counts)}")
    print("")

    consolidated = consolidate_concepts(
        client=client,
        model=model,
        action_counts=action_counts,
        object_counts=object_counts,
    )

    OUTPUT_PATH.write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
