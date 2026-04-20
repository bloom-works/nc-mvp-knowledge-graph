from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

OUT_DIR = Path("out")
DOTENV_PATH = Path(".env")

CLUSTER_GRAPH_DIR = OUT_DIR / "9_cluster_graph"
LABEL_COMMUNITIES_DIR = OUT_DIR / "10_label_communities"

COMMUNITIES_PATH = CLUSTER_GRAPH_DIR / "communities.json"
OUTPUT_PATH = LABEL_COMMUNITIES_DIR / "community_labels.json"

MODEL = "gpt-5.4-mini"

MIN_COMMUNITY_SIZE = 2
MAX_TOP_OBJECTS = 8
MAX_TOP_ACTIONS = 8
MAX_TOP_HEADINGS = 8
MAX_TOP_DOCUMENTS = 8


def load_json(path: Path) -> dict:
    """Load and return a JSON object from the given path, raising FileNotFoundError if it does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_client_and_model() -> tuple[OpenAI, str]:
    """Load the OpenAI API key from the environment and return an initialised client with the hardcoded model name."""
    load_dotenv(DOTENV_PATH)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Missing OPENAI_API_KEY in .env")

    return OpenAI(api_key=api_key), MODEL


def load_existing_labels(path: Path) -> dict[int, dict]:
    """Read previously written labels from the output file and return them keyed by community ID, or an empty dict if the file does not exist."""
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    existing: dict[int, dict] = {}
    for item in data.get("labels", []):
        community_id = item.get("community_id")
        if isinstance(community_id, int):
            existing[community_id] = item

    return existing


def build_label_input(community: dict) -> dict:
    """Extract and truncate the fields from a community summary that are needed for the labelling prompt, capping each list at its configured maximum."""
    return {
        "community_id": community["community_id"],
        "suggested_label_from_rules": community.get("suggested_label", ""),
        "size": community.get("size", 0),
        "top_objects": [
            {
                "label": item.get("label", ""),
                "document_count": item.get("document_count", 0),
            }
            for item in community.get("top_objects", [])[:MAX_TOP_OBJECTS]
        ],
        "top_actions": [
            {
                "label": item.get("label", ""),
                "document_count": item.get("document_count", 0),
            }
            for item in community.get("top_actions", [])[:MAX_TOP_ACTIONS]
        ],
        "top_headings": [
            {
                "label": item.get("label", ""),
                "document_count": item.get("document_count", 0),
            }
            for item in community.get("top_headings", [])[:MAX_TOP_HEADINGS]
        ],
        "top_documents": [
            {
                "title": item.get("title", ""),
                "filename": item.get("filename", ""),
                "weighted_degree": item.get("weighted_degree", 0),
            }
            for item in community.get("top_documents", [])[:MAX_TOP_DOCUMENTS]
        ],
    }


def classify_and_label_community(
    client: OpenAI,
    model: str,
    community_input: dict,
) -> dict:
    """Ask the model to produce a short human-readable label, a one-sentence summary, a meaningfulness flag, and a confidence level for the given community."""
    prompt = f"""
You are labeling a graph community built from public-service and government web pages.

Return JSON only in this exact shape:
{{
  "label": "short human-readable label",
  "summary": "one sentence summary",
  "is_meaningful": true,
  "confidence": "high"
}}

Rules:
- Labels should be short, plain, and specific.
- Prefer labels like:
  "Driver licenses and vehicle registration"
  "Jobs and unemployment services"
  "Air quality permits and public notices"
  "Consumer complaints"
- If the community looks noisy, generic, or mostly site infrastructure, set:
  "is_meaningful": false
- Confidence must be one of:
  "high", "medium", "low"
- Do not invent facts not supported by the input.
- Ignore obvious site chrome and repeated boilerplate if present.
- If the rule-based label already looks good, you may refine it slightly.
- If the cluster is mostly junk, use a conservative label like:
  "Noisy navigation or listing pages"

Community input:
{json.dumps(community_input, indent=2, ensure_ascii=False)}
""".strip()

    response = client.responses.create(
        model=model,
        input=prompt,
    )

    text = response.output_text.strip()
    data = json.loads(text)

    return {
        "community_id": community_input["community_id"],
        "size": community_input["size"],
        "rule_based_label": community_input.get("suggested_label_from_rules", ""),
        "label": data["label"],
        "summary": data["summary"],
        "is_meaningful": bool(data["is_meaningful"]),
        "confidence": data["confidence"],
    }


def save_labels(path: Path, labels: list[dict]) -> None:
    """Write the full list of labels to the output JSON file, overwriting any previous version."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"labels": labels}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    """Label each community above the minimum size threshold, skipping any already labelled, and write results incrementally to the output file."""
    data = load_json(COMMUNITIES_PATH)
    communities = data.get("communities", [])

    if not isinstance(communities, list):
        raise ValueError("Expected communities.json to contain a 'communities' list.")

    existing_by_id = load_existing_labels(OUTPUT_PATH)
    client, model = get_client_and_model()

    print(f"Using model: {model}")
    print(f"Loaded communities: {len(communities)}")
    print(f"Existing labels: {len(existing_by_id)}")
    print("")

    labels: list[dict] = list(existing_by_id.values())
    labels_by_id = dict(existing_by_id)

    processed = 0
    skipped_small = 0
    skipped_existing = 0

    for community in communities:
        community_id = community.get("community_id")
        size = int(community.get("size", 0))

        if not isinstance(community_id, int):
            continue

        if size < MIN_COMMUNITY_SIZE:
            skipped_small += 1
            continue

        if community_id in labels_by_id:
            print(f"[skip] community {community_id} already labeled")
            skipped_existing += 1
            continue

        community_input = build_label_input(community)

        print(
            f"[label] community {community_id} "
            f"(size={community_input['size']}, rule='{community_input['suggested_label_from_rules']}')"
        )

        try:
            result = classify_and_label_community(
                client=client,
                model=model,
                community_input=community_input,
            )
            labels.append(result)
            labels_by_id[community_id] = result
            save_labels(OUTPUT_PATH, sorted(labels, key=lambda x: x["community_id"]))

            print(
                f"[done] community {community_id} -> "
                f"{result['label']} "
                f"(meaningful={result['is_meaningful']}, confidence={result['confidence']})"
            )
            processed += 1

        except Exception as exc:
            print(f"[fail] community {community_id} -> {exc}")

    print("")
    print("Finished.")
    print(f"Labeled now: {processed}")
    print(f"Skipped small communities: {skipped_small}")
    print(f"Skipped existing labels: {skipped_existing}")
    print(f"Wrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
