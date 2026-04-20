from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path("out")
CONCEPTS_PATH = OUT_DIR / "3_extract_concepts" / "document_concepts.json"
SUMMARY_PATH = OUT_DIR / "4_summarize_concepts" / "document_concepts_summary.json"


def main() -> None:
    """Aggregate the per-file actions and objects from the concepts JSON into frequency-sorted counts and write the summary to a new JSON file."""
    if not CONCEPTS_PATH.exists():
        raise FileNotFoundError(f"Missing file: {CONCEPTS_PATH}")

    with CONCEPTS_PATH.open("r", encoding="utf-8") as f:
        concepts_by_file: dict[str, dict] = json.load(f)

    action_counts: dict[str, int] = {}
    object_counts: dict[str, int] = {}

    for _, data in concepts_by_file.items():
        for action in data.get("actions", []):
            action_counts[action] = action_counts.get(action, 0) + 1

        for obj in data.get("objects", []):
            object_counts[obj] = object_counts.get(obj, 0) + 1

    summary = {
        "total_files": len(concepts_by_file),
        "action_counts": dict(
            sorted(action_counts.items(), key=lambda x: (-x[1], x[0]))
        ),
        "object_counts": dict(
            sorted(object_counts.items(), key=lambda x: (-x[1], x[0]))
        ),
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
