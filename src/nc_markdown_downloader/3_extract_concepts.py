from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
MD_PATH = OUT_DIR / "md"
RELEVANT_MANIFEST_PATH = OUT_DIR / "2_manifest_relevant" / "manifestRelevant.csv"
CONCEPTS_PATH = OUT_DIR / "3_extract_concepts" / "document_concepts.json"


def load_relevant_rows() -> list[dict[str, str]]:
    """Read the relevance manifest and return only the rows marked `isRelevant = true`."""
    if not RELEVANT_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing file: {RELEVANT_MANIFEST_PATH}")

    with RELEVANT_MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    return [
        row for row in rows if (row.get("isRelevant") or "").strip().lower() == "true"
    ]


def load_existing_concepts() -> dict[str, dict]:
    """Load the concepts JSON file from a previous run, returning an empty dict if it does not exist."""
    if not CONCEPTS_PATH.exists():
        return {}

    with CONCEPTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_concepts(data: dict[str, dict]) -> None:
    """Serialise the full concepts dict to the JSON output file, overwriting any previous version."""
    CONCEPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONCEPTS_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def get_client_and_model() -> tuple[OpenAI, str]:
    """Load the OpenAI API key and model name from environment variables and return an initialised client."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-nano").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), model


def extract_concepts(client: OpenAI, model: str, markdown_text: str) -> dict:
    """Ask the OpenAI model to extract a small, conservative set of actions and objects from a markdown page, returning them deduplicated and lowercased."""
    truncated = markdown_text[:18000]

    prompt = f"""
You are extracting a very small, conservative set of service concepts from markdown content.

Return JSON only in this shape:
{{
  "actions": ["..."],
  "objects": ["..."]
}}

Rules:
- Be conservative.
- Extract only concepts that are genuinely central to the page.
- Return at most 3 actions.
- Return at most 5 objects.
- Smaller is better. If unsure, leave it out.

Actions:
- Actions should represent meaningful user tasks.
- Prefer short task-oriented actions like:
  "renew license", "register vehicle", "file complaint", "check court date", "pay ticket"
- Avoid actions that are too generic by themselves, such as:
  "apply", "check", "find", "request", "file"
  unless that generic action is clearly the main user task of the page.
- Do not list every procedural sub-step.
- Avoid weak or procedural verbs like:
  "bring", "prove", "take", "complete", "view details", "close", "manage details", "accept terms"
- Ignore generic website actions and UI behavior.

Objects:
- Objects should be short noun phrases users act on.
- Prefer durable service objects like:
  "driver license", "vehicle registration", "tax refund", "court date", "consumer complaint"
- Avoid generic or low-value objects like:
  "document", "form", "page", "website", "services", "information"
- Avoid requirement/evidence phrases unless they are clearly the central object of the page.
- Avoid menus, navigation, repeated boilerplate, headers, footers, social media, and generic site chrome.

General guidance:
- Prefer user-task/service concepts, not broad political, institutional, or marketing language.
- Ignore names of people unless truly central to a service.
- Deduplicate and lowercase everything.
- Only include the few concepts a human would use to describe what this page is mainly for.

Markdown:
{truncated}
"""

    response = client.responses.create(
        model=model,
        input=prompt,
    )

    text = response.output_text.strip()
    data = json.loads(text)

    actions = sorted(
        {item.strip().lower() for item in data.get("actions", []) if item.strip()}
    )
    objects = sorted(
        {item.strip().lower() for item in data.get("objects", []) if item.strip()}
    )

    return {
        "actions": actions,
        "objects": objects,
    }


def main() -> None:
    """Extract concepts from every relevant markdown file not yet processed and save results incrementally to the concepts JSON."""
    rows = load_relevant_rows()
    concepts_by_file = load_existing_concepts()
    client, model = get_client_and_model()

    print(f"Relevant rows: {len(rows)}")
    print(f"Existing concept entries: {len(concepts_by_file)}")
    print(f"Model: {model}")
    print("")

    added = 0
    skipped = 0

    for row in rows:
        filename = (row.get("filename") or "").strip()
        url = (row.get("url") or "").strip()

        if not filename:
            continue

        if filename in concepts_by_file:
            print(f"[skip] {filename}")
            skipped += 1
            continue

        file_path = MD_PATH / filename
        if not file_path.exists():
            print(f"[missing] {filename}")
            continue

        markdown_text = file_path.read_text(encoding="utf-8", errors="ignore")

        print(f"[extract] {filename}")

        try:
            extracted = extract_concepts(client, model, markdown_text)
            concepts_by_file[filename] = {
                "url": url,
                "actions": extracted["actions"],
                "objects": extracted["objects"],
            }
            save_concepts(concepts_by_file)

            print(
                f"[done] {filename} | "
                f"{len(extracted['actions'])} actions, {len(extracted['objects'])} objects"
            )
            added += 1

        except Exception as exc:
            print(f"[fail] {filename} -> {exc}")

    print("")
    print("Finished.")
    print(f"Added: {added}")
    print(f"Skipped existing: {skipped}")
    print(f"Wrote: {CONCEPTS_PATH}")


if __name__ == "__main__":
    main()
