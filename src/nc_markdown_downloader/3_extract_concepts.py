from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
RELEVANT_PATH = OUT_DIR / "manifestRelevant.csv"
CONCEPTS_PATH = OUT_DIR / "document_concepts.json"


def load_relevant_rows() -> list[dict[str, str]]:
    if not RELEVANT_PATH.exists():
        raise FileNotFoundError(f"Missing file: {RELEVANT_PATH}")

    with RELEVANT_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    return [
        row for row in rows if (row.get("isRelevant") or "").strip().lower() == "true"
    ]


def load_existing_concepts() -> dict[str, dict]:
    if not CONCEPTS_PATH.exists():
        return {}

    with CONCEPTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_concepts(data: dict[str, dict]) -> None:
    CONCEPTS_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def get_client_and_model() -> tuple[OpenAI, str]:
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-nano").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), model


def extract_concepts(client: OpenAI, model: str, markdown_text: str) -> dict:
    truncated = markdown_text[:18000]

    prompt = f"""
You are extracting conservative service concepts from markdown content.

Return JSON only in this shape:
{{
  "actions": ["..."],
  "objects": ["..."]
}}

Rules:
- Be conservative.
- Extract only concepts that are genuinely supported by the page.
- Actions should be short verb phrases or verbs users do, like:
  apply, renew, replace, pay, report, register, find, request, check, file
- Objects should be short noun phrases users act on, like:
  driver license, tax refund, unemployment benefits, ferry reservation
- Ignore navigation, menus, repeated boilerplate, headers, social media, and generic site chrome.
- Ignore names of people unless truly central to a service.
- Prefer user-task/service concepts, not broad political or marketing language.
- If unsure, leave it out.
- Deduplicate and lowercase everything.
- Keep each array short and focused.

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

        file_path = OUT_DIR / filename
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
