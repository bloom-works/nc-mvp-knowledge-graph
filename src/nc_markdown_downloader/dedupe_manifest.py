from __future__ import annotations

import csv
from pathlib import Path


MANIFEST_PATH = Path("out/manifest.csv")
OUTPUT_PATH = Path("out/manifest_deduped.csv")


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def dedupe_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    seen_urls: set[str] = set()
    deduped: list[dict[str, str]] = []

    for row in rows:
        url = row["url"].strip()
        if url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(row)

    return deduped


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("No rows to write.")

    fieldnames = list(rows[0].keys())

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = read_manifest(MANIFEST_PATH)
    deduped_rows = dedupe_rows(rows)
    write_manifest(OUTPUT_PATH, deduped_rows)

    removed = len(rows) - len(deduped_rows)

    print(f"Original rows: {len(rows)}")
    print(f"Deduped rows: {len(deduped_rows)}")
    print(f"Removed duplicates: {removed}")
    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
