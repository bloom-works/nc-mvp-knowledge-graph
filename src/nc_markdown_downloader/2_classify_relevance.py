from __future__ import annotations

import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
MD_PATH = OUT_DIR / "md"
MANIFEST_PATH = OUT_DIR / "1_manifest" / "manifest.csv"
OUTPUT_PATH = OUT_DIR / "2_manifest_relevant" / "manifestRelevant.csv"


def is_empty(markdown_text: str) -> bool:
    """Return True if the markdown text contains no non-whitespace content."""
    return not markdown_text.strip()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file and return its rows as a list of dicts, or an empty list if the file does not exist."""
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ensure_output_exists() -> None:
    """Create the relevance output CSV with its header row if it does not already exist."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_PATH.exists():
        return

    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["url", "filename", "isRelevant"],
        )
        writer.writeheader()


def append_output_row(row: dict[str, str]) -> None:
    """Append a single classification result row to the output CSV."""
    with OUTPUT_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["url", "filename", "isRelevant"],
        )
        writer.writerow(row)


def build_manifest_index(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate manifest rows by filename and filter out any whose markdown file no longer exists on disk."""
    seen_filenames: set[str] = set()
    indexed: list[dict[str, str]] = []

    for row in rows:
        filename = (row.get("filename") or "").strip()
        url = (row.get("url") or "").strip()

        if not filename or not url:
            continue

        if filename in seen_filenames:
            continue

        file_path = MD_PATH / filename
        if not file_path.exists():
            continue

        seen_filenames.add(filename)
        indexed.append(
            {
                "url": url,
                "filename": filename,
            }
        )

    return indexed


def read_existing_relevance_rows() -> list[dict[str, str]]:
    """Read and return all previously written relevance classification rows."""
    return read_csv_rows(OUTPUT_PATH)


def already_classified(existing_rows: list[dict[str, str]], filename: str) -> bool:
    """Return True if the given filename already has a row in the output CSV."""
    return any((row.get("filename") or "").strip() == filename for row in existing_rows)


def get_client_and_model() -> tuple[OpenAI, str]:
    """Load the OpenAI API key and model name from environment variables and return an initialised client."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-nano").strip()

    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), model


def classify_markdown(client: OpenAI, model: str, markdown_text: str) -> bool:
    """Ask the OpenAI model whether the given markdown page contains meaningful user-facing content, returning True if relevant."""
    truncated_text = markdown_text[:18000]

    prompt = (
        """
You are classifying markdown pages for inclusion in a future RAG index.

Return JSON only with this shape:
{"isRelevant": true}

Mark isRelevant = true if the page contains meaningful content that could help answer user questions later, even if it also contains lots of navigation, boilerplate, menus, banners, or other clutter.

Mark isRelevant = true for:
- pages with real informational content
- pages with office/contact/help information
- pages with instructions, forms, FAQs, policies, schedules, service pages
- functional service pages that still provide some useful context or options

Mark isRelevant = false for:
- browser warning / unsupported browser pages
- captcha / access denied / blocked pages
- pages that are mostly trackers, analytics, or technical junk
- empty pages
- pages with no meaningful user-facing content
- pages that clearly failed to load the actual content

Be slightly biased toward true if uncertain.

Markdown:
"""
        + truncated_text
    )

    response = client.responses.create(
        model=model,
        input=prompt,
    )

    text = response.output_text.strip()
    data = json.loads(text)
    return bool(data["isRelevant"])


def main() -> None:
    """Classify every unprocessed markdown file from the manifest and write results to the relevance output CSV."""
    ensure_output_exists()

    manifest_rows = read_csv_rows(MANIFEST_PATH)
    candidate_rows = build_manifest_index(manifest_rows)
    existing_rows = read_existing_relevance_rows()

    client, model = get_client_and_model()

    print(f"Found {len(candidate_rows)} candidate files in manifest.")
    print(f"Using model: {model}")
    print("")

    added = 0
    skipped = 0

    for row in candidate_rows:
        url = row["url"]
        filename = row["filename"]

        if already_classified(existing_rows, filename):
            print(f"[skip] {filename} already classified")
            skipped += 1
            continue

        file_path = MD_PATH / filename
        markdown_text = file_path.read_text(encoding="utf-8", errors="ignore")

        if is_empty(markdown_text):
            output_row = {
                "url": url,
                "filename": filename,
                "isRelevant": "False",
            }
            append_output_row(output_row)
            existing_rows.append(output_row)

            print(f"[empty] {filename} -> False")
            added += 1
            continue

        print(f"[classify] {filename}")

        try:
            is_relevant = classify_markdown(client, model, markdown_text)

            output_row = {
                "url": url,
                "filename": filename,
                "isRelevant": "True" if is_relevant else "False",
            }
            append_output_row(output_row)
            existing_rows.append(output_row)

            print(f"[done] {filename} -> {output_row['isRelevant']}")
            added += 1

        except Exception as exc:
            print(f"[fail] {filename} -> {exc}")

    print("")
    print("Finished.")
    print(f"Added rows: {added}")
    print(f"Skipped existing: {skipped}")
    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
