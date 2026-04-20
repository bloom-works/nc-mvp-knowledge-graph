from __future__ import annotations

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
from networkx.algorithms.community import louvain_communities

OUT_DIR = Path("out")
INPUT_PATH = OUT_DIR / "7_apply_concepts" / "documents_with_concepts.json"

STEP_OUT_DIR = OUT_DIR / "9_cluster_graph"
COMMUNITIES_OUTPUT_PATH = STEP_OUT_DIR / "communities.json"
REPORT_OUTPUT_PATH = STEP_OUT_DIR / "community_report.md"
PROJECTED_GRAPH_OUTPUT_PATH = STEP_OUT_DIR / "document_projection.graphml"
HUB_PAGES_OUTPUT_PATH = STEP_OUT_DIR / "hub_pages.json"

IGNORE_HEADINGS = {
    "utility menu",
    "network menu",
    "follow us",
    "facebook feed",
    "work for us",
    "contact deq",
    "other resources",
    "state",
    "federal",
    "tools",
    "contact us",
    "contact information",
    "related information",
    "activity feed",
    "menu",
    "navigation",
    "support",
    "social",
    "nc.gov",
    "follow us on facebook",
    "quick links",
    "mailing address",
    "physical address",
    "footer",
    "main menu",
    "main navigation",
    "primary navigation",
    "breadcrumb",
}

IGNORE_LINK_TARGETS = {
    "www.nc.gov_privacy.md",
}

GENERIC_HUB_TITLES = {
    "home",
    "working",
    "living",
    "learning",
    "services",
    "agencies",
    "your government",
    "state of north carolina directory",
    "north carolina state organizations a to z",
    "n.c. department of transportation",
}

STRUCTURAL_NOISE_FILENAME_SUBSTRINGS = {
    "_download_attachment",
    "_open",
}

STRUCTURAL_NOISE_TEXT_SUBSTRINGS = {
    "404: page not found",
    "performing security verification",
    "verification successful",
}

# Smaller than before: links help, but should not dominate.
LINK_WEIGHT = 1.0

MAX_TOP_DOCS = 8
MAX_TOP_OBJECTS = 8
MAX_TOP_ACTIONS = 8
MAX_TOP_HEADINGS = 8
MAX_TOP_CONNECTIONS = 10

MAX_OBJECT_DOC_FREQUENCY = 100
MIN_REPORT_COMMUNITY_SIZE = 2


def shared_object_weight(doc_frequency: int) -> float:
    """Return an edge weight for a shared object based on how many documents contain it — rarer shared objects produce stronger connections."""
    if doc_frequency <= 3:
        return 3.0
    if doc_frequency <= 8:
        return 2.0
    if doc_frequency <= 15:
        return 1.0
    return 0.5


def normalize_text(text: str) -> str:
    """Strip, collapse whitespace, and lowercase a string for case-insensitive comparisons."""
    return " ".join((text or "").strip().split()).casefold()


def normalize_heading(text: str) -> str:
    """Strip and collapse whitespace in a heading string without changing its case."""
    return " ".join((text or "").strip().split())


def heading_is_useful(heading: dict) -> bool:
    """Return True if a heading is non-empty, not in the ignore list, and at level H1–H3."""
    text = normalize_heading(heading.get("text", ""))
    level = heading.get("level")

    if not text:
        return False
    if normalize_text(text) in IGNORE_HEADINGS:
        return False
    if level not in {1, 2, 3}:
        return False

    return True


def doc_title_contains(doc: dict, term: str) -> bool:
    """Return True if the document's title contains the given term (case-insensitive)."""
    title = normalize_text(doc.get("title", ""))
    return term.casefold() in title


def doc_h1_h2_contains(doc: dict, term: str) -> bool:
    """Return True if any H1 or H2 heading in the document contains the given term (case-insensitive)."""
    term_norm = term.casefold()

    for heading in doc.get("headings", []):
        level = heading.get("level")
        text = normalize_text(heading.get("text", ""))

        if level in {1, 2} and term_norm in text:
            return True

    return False


def should_include_action(doc: dict, action: str) -> bool:
    """Apply per-action inclusion rules, suppressing generic actions unless the document's title or top headings confirm they are the page's primary focus."""
    if action == "contact":
        return doc_title_contains(doc, "contact")

    if action == "request":
        return doc_title_contains(doc, "request") or doc_h1_h2_contains(doc, "request")

    if action == "report":
        return False

    return True


def doc_is_structural_noise(doc: dict) -> bool:
    """Return True if the document should be excluded from the graph because its filename or content matches known structural noise patterns."""
    filename = (doc.get("filename") or "").casefold()
    title = normalize_text(doc.get("title", ""))
    body_excerpt = normalize_text(doc.get("body_excerpt", ""))

    if any(marker in filename for marker in STRUCTURAL_NOISE_FILENAME_SUBSTRINGS):
        return True

    if any(marker in title for marker in STRUCTURAL_NOISE_TEXT_SUBSTRINGS):
        return True

    if any(marker in body_excerpt for marker in STRUCTURAL_NOISE_TEXT_SUBSTRINGS):
        return True

    return False


def make_doc_node_id(filename: str) -> str:
    """Return the canonical projection node ID for a document, prefixed with `doc:`."""
    return f"doc:{filename}"


def make_concept_key(kind: str, label: str) -> str:
    """Return a string key combining concept kind and label for use in dicts and sets."""
    return f"{kind}:{label}"


def parse_concept_key(key: str) -> tuple[str, str]:
    """Split a concept key back into its kind and label components."""
    kind, label = key.split(":", 1)
    return kind, label


def load_documents(path: Path) -> list[dict]:
    """Load and return the list of enriched document records from a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a list of documents.")

    return data


def get_projection_objects(doc: dict) -> list[str]:
    """Return the deduplicated, sorted list of matched objects for a document, used to build shared-object edges in the projection."""
    return sorted(set(doc.get("matched_objects", [])))


def get_reporting_actions(doc: dict) -> list[str]:
    """Return the filtered, deduplicated actions for a document after applying per-action inclusion rules."""
    actions = []
    for action in doc.get("matched_actions", []):
        if should_include_action(doc, action):
            actions.append(action)
    return sorted(set(actions))


def get_useful_headings(doc: dict) -> list[str]:
    """Return the deduplicated, normalised text of all H1–H3 headings that pass the ignore filter."""
    headings = []
    for heading in doc.get("headings", []):
        if heading_is_useful(heading):
            headings.append(normalize_heading(heading.get("text", "")))
    return sorted(set(headings))


def add_or_update_edge(
    graph: nx.Graph,
    source: str,
    target: str,
    weight_delta: float,
    reason_type: str,
    reason_value: str,
) -> None:
    """Add a weighted edge between two nodes if it does not yet exist, or accumulate weight and metadata onto the existing edge."""
    if source == target:
        return

    if not graph.has_edge(source, target):
        graph.add_edge(
            source,
            target,
            weight=0.0,
            link_count=0,
            shared_objects_json="[]",
        )

    edge = graph[source][target]
    edge["weight"] += weight_delta

    if reason_type == "internal_link":
        edge["link_count"] += 1

    if reason_type == "shared_object":
        shared_objects = set(json.loads(edge.get("shared_objects_json", "[]")))
        shared_objects.add(reason_value)
        edge["shared_objects_json"] = json.dumps(
            sorted(shared_objects), ensure_ascii=False
        )


def build_document_projection(
    documents: list[dict],
) -> tuple[nx.Graph, dict[str, dict], dict[str, int], dict, dict[str, int]]:
    """Build a document-to-document projection graph where edges reflect shared objects (weighted by rarity) and internal hyperlinks, and return it alongside per-document metadata, object frequencies, a build summary, and the set of skipped high-frequency objects."""
    candidate_docs = [doc for doc in documents if doc.get("usable_for_graph")]
    excluded_structural_noise_docs = [
        doc for doc in candidate_docs if doc_is_structural_noise(doc)
    ]
    usable_docs = [doc for doc in candidate_docs if not doc_is_structural_noise(doc)]
    docs_by_filename = {doc["filename"]: doc for doc in usable_docs}

    projection = nx.Graph()

    for doc in usable_docs:
        doc_id = make_doc_node_id(doc["filename"])
        projection.add_node(
            doc_id,
            filename=doc["filename"],
            title=doc.get("title", ""),
            url=doc.get("url", ""),
            base_url=doc.get("base_url", ""),
            word_count=doc.get("word_count", 0),
        )

    for doc in usable_docs:
        source_id = make_doc_node_id(doc["filename"])

        for link in doc.get("internal_links", []):
            target_filename = link.get("target_filename")
            if not target_filename:
                continue
            if target_filename in IGNORE_LINK_TARGETS:
                continue
            if target_filename not in docs_by_filename:
                continue
            if target_filename == doc["filename"]:
                continue

            target_id = make_doc_node_id(target_filename)
            add_or_update_edge(
                projection,
                source_id,
                target_id,
                weight_delta=LINK_WEIGHT,
                reason_type="internal_link",
                reason_value=target_filename,
            )

    object_to_filenames: dict[str, set[str]] = defaultdict(set)
    projection_metadata: dict[str, dict] = {}

    for doc in usable_docs:
        objects = get_projection_objects(doc)
        actions = get_reporting_actions(doc)
        useful_headings = get_useful_headings(doc)

        projection_metadata[doc["filename"]] = {
            "objects": objects,
            "actions": actions,
            "headings": useful_headings,
        }

        for obj in objects:
            object_to_filenames[obj].add(doc["filename"])

    object_doc_frequencies = {
        obj: len(filenames) for obj, filenames in object_to_filenames.items()
    }

    skipped_high_frequency_objects = {
        obj: freq
        for obj, freq in object_doc_frequencies.items()
        if freq > MAX_OBJECT_DOC_FREQUENCY
    }

    for obj, filenames in object_to_filenames.items():
        doc_frequency = len(filenames)

        if doc_frequency > MAX_OBJECT_DOC_FREQUENCY:
            continue

        obj_weight = shared_object_weight(doc_frequency)
        for left, right in combinations(sorted(filenames), 2):
            add_or_update_edge(
                projection,
                make_doc_node_id(left),
                make_doc_node_id(right),
                weight_delta=obj_weight,
                reason_type="shared_object",
                reason_value=obj,
            )

    projection_summary = {
        "candidate_usable_documents": len(candidate_docs),
        "excluded_structural_noise_documents": len(excluded_structural_noise_docs),
        "usable_projection_documents": len(usable_docs),
    }

    return (
        projection,
        projection_metadata,
        object_doc_frequencies,
        projection_summary,
        skipped_high_frequency_objects,
    )


def identify_hub_pages(projection: nx.Graph) -> list[dict]:
    """Return a list of nodes whose titles match the generic hub titles set — these pages connect everything and would distort community detection."""
    hubs: list[dict] = []

    for node_id, data in projection.nodes(data=True):
        title_norm = normalize_text(data.get("title", ""))
        if title_norm in GENERIC_HUB_TITLES:
            hubs.append(
                {
                    "node_id": node_id,
                    "filename": data.get("filename", ""),
                    "title": data.get("title", ""),
                    "url": data.get("url", ""),
                    "reasons": ["generic_title"],
                }
            )

    hubs.sort(key=lambda item: item["filename"])
    return hubs


def prune_hub_pages(projection: nx.Graph) -> tuple[nx.Graph, list[dict]]:
    """Remove hub page nodes from the projection and return the pruned copy alongside the list of removed hubs."""
    hubs = identify_hub_pages(projection)
    pruned = projection.copy()

    for hub in hubs:
        if pruned.has_node(hub["node_id"]):
            pruned.remove_node(hub["node_id"])

    return pruned, hubs


def summarize_community(
    community_id: int,
    filenames: list[str],
    docs_by_filename: dict[str, dict],
    projection: nx.Graph,
    projection_metadata: dict[str, dict],
) -> dict:
    """Build a rich summary dict for a single community including top documents by weighted degree, most common objects/actions/headings, strongest edges, and a suggested label."""
    object_counter: Counter[str] = Counter()
    action_counter: Counter[str] = Counter()
    heading_counter: Counter[str] = Counter()

    for filename in filenames:
        meta = projection_metadata[filename]
        object_counter.update(meta["objects"])
        action_counter.update(meta["actions"])
        heading_counter.update(meta["headings"])

    subgraph_node_ids = [make_doc_node_id(filename) for filename in filenames]
    subgraph = projection.subgraph(subgraph_node_ids)

    top_docs = []
    for node_id, weighted_degree in sorted(
        subgraph.degree(weight="weight"),
        key=lambda item: (-item[1], item[0]),
    )[:MAX_TOP_DOCS]:
        filename = projection.nodes[node_id]["filename"]
        doc = docs_by_filename[filename]
        top_docs.append(
            {
                "filename": filename,
                "title": doc.get("title", ""),
                "url": doc.get("url", ""),
                "weighted_degree": weighted_degree,
            }
        )

    top_objects = []
    for obj, count in object_counter.most_common(MAX_TOP_OBJECTS):
        top_objects.append(
            {
                "label": obj,
                "document_count": count,
            }
        )

    top_actions = []
    for action, count in action_counter.most_common(MAX_TOP_ACTIONS):
        top_actions.append(
            {
                "label": action,
                "document_count": count,
            }
        )

    top_headings = []
    for heading, count in heading_counter.most_common(MAX_TOP_HEADINGS):
        top_headings.append(
            {
                "label": heading,
                "document_count": count,
            }
        )

    top_connections = []
    for source, target, data in sorted(
        subgraph.edges(data=True),
        key=lambda item: (-item[2].get("weight", 0), item[0], item[1]),
    )[:MAX_TOP_CONNECTIONS]:
        source_filename = projection.nodes[source]["filename"]
        target_filename = projection.nodes[target]["filename"]

        top_connections.append(
            {
                "source_filename": source_filename,
                "source_title": docs_by_filename[source_filename].get("title", ""),
                "target_filename": target_filename,
                "target_title": docs_by_filename[target_filename].get("title", ""),
                "weight": data.get("weight", 0),
                "link_count": data.get("link_count", 0),
                "shared_objects": json.loads(data.get("shared_objects_json", "[]")),
            }
        )

    label_parts = [item["label"] for item in top_objects[:2]]
    if not label_parts:
        label_parts = [item["label"] for item in top_actions[:2]]
    if not label_parts:
        label_parts = [item["label"] for item in top_headings[:2]]

    suggested_label = (
        " + ".join(label_parts) if label_parts else f"Community {community_id}"
    )

    return {
        "community_id": community_id,
        "suggested_label": suggested_label,
        "size": len(filenames),
        "documents": [
            {
                "filename": filename,
                "title": docs_by_filename[filename].get("title", ""),
                "url": docs_by_filename[filename].get("url", ""),
            }
            for filename in filenames
        ],
        "top_documents": top_docs,
        "top_objects": top_objects,
        "top_actions": top_actions,
        "top_headings": top_headings,
        "top_connections": top_connections,
    }


def build_communities(
    projection: nx.Graph,
    documents: list[dict],
    projection_metadata: dict[str, dict],
) -> list[dict]:
    """Run Louvain community detection on the projection and return a summary dict for each community, sorted largest-first."""
    docs_by_filename = {
        doc["filename"]: doc for doc in documents if doc.get("usable_for_graph")
    }

    if projection.number_of_nodes() == 0:
        return []

    communities = louvain_communities(projection, weight="weight", seed=42)

    community_summaries = []
    for idx, community in enumerate(
        sorted(communities, key=lambda c: (-len(c), sorted(c)[0] if c else "")),
        start=1,
    ):
        filenames = sorted(
            projection.nodes[node_id]["filename"] for node_id in community
        )

        summary = summarize_community(
            community_id=idx,
            filenames=filenames,
            docs_by_filename=docs_by_filename,
            projection=projection,
            projection_metadata=projection_metadata,
        )
        community_summaries.append(summary)

    return community_summaries


def render_report(
    communities: list[dict],
    min_size: int = MIN_REPORT_COMMUNITY_SIZE,
) -> str:
    """Render a human-readable Markdown report of all communities above the minimum size threshold."""
    visible_communities = [
        community for community in communities if community["size"] >= min_size
    ]

    lines: list[str] = []
    lines.append("# Community Report")
    lines.append("")

    if not visible_communities:
        lines.append("No communities found.")
        lines.append("")
        return "\n".join(lines)

    lines.append(f"Total communities shown: {len(visible_communities)}")
    lines.append(f"Minimum community size: {min_size}")
    lines.append("")

    for community in visible_communities:
        lines.append(
            f"## Community {community['community_id']}: {community['suggested_label']}"
        )
        lines.append("")
        lines.append(f"- Size: {community['size']}")
        lines.append("")

        if community["top_objects"]:
            lines.append("**Top objects**")
            lines.append("")
            for item in community["top_objects"]:
                lines.append(f"- {item['label']} ({item['document_count']} docs)")
            lines.append("")

        if community["top_actions"]:
            lines.append("**Top actions**")
            lines.append("")
            for item in community["top_actions"]:
                lines.append(f"- {item['label']} ({item['document_count']} docs)")
            lines.append("")

        if community["top_headings"]:
            lines.append("**Top headings**")
            lines.append("")
            for item in community["top_headings"]:
                lines.append(f"- {item['label']} ({item['document_count']} docs)")
            lines.append("")

        if community["top_documents"]:
            lines.append("**Top documents**")
            lines.append("")
            for item in community["top_documents"]:
                lines.append(
                    f"- {item['title']} — `{item['filename']}` (weighted degree: {item['weighted_degree']})"
                )
            lines.append("")

        if community["top_connections"]:
            lines.append("**Strongest connections**")
            lines.append("")
            for item in community["top_connections"]:
                shared_objects = (
                    ", ".join(item["shared_objects"])
                    if item["shared_objects"]
                    else "none"
                )
                lines.append(
                    f"- {item['source_title']} ↔ {item['target_title']} "
                    f"(weight {item['weight']}, links {item['link_count']}, shared objects: {shared_objects})"
                )
            lines.append("")

    return "\n".join(lines)


def make_graphml_safe_graph(graph: nx.Graph) -> nx.Graph:
    """Return a copy of the graph with all node and edge attributes converted to GraphML-compatible scalar types (lists and dicts are JSON-serialised, None becomes empty string)."""
    safe_graph = nx.Graph()

    for node, data in graph.nodes(data=True):
        safe_data = {}
        for key, value in data.items():
            if isinstance(value, list):
                safe_data[key] = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, dict):
                safe_data[key] = json.dumps(value, ensure_ascii=False)
            elif value is None:
                safe_data[key] = ""
            else:
                safe_data[key] = value
        safe_graph.add_node(node, **safe_data)

    for source, target, data in graph.edges(data=True):
        safe_data = {}
        for key, value in data.items():
            if isinstance(value, list):
                safe_data[key] = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, dict):
                safe_data[key] = json.dumps(value, ensure_ascii=False)
            elif value is None:
                safe_data[key] = ""
            else:
                safe_data[key] = value
        safe_graph.add_edge(source, target, **safe_data)

    return safe_graph


def main() -> None:
    """Build the document projection, prune hub pages, run Louvain clustering, and write communities, the Markdown report, hub pages, and the projected GraphML to disk."""
    documents = load_documents(INPUT_PATH)
    (
        projection,
        projection_metadata,
        object_doc_frequencies,
        projection_summary,
        skipped_high_frequency_objects,
    ) = build_document_projection(documents)
    pruned_projection, hub_pages = prune_hub_pages(projection)
    communities = build_communities(pruned_projection, documents, projection_metadata)
    report = render_report(communities, min_size=MIN_REPORT_COMMUNITY_SIZE)

    STEP_OUT_DIR.mkdir(parents=True, exist_ok=True)

    COMMUNITIES_OUTPUT_PATH.write_text(
        json.dumps(
            {
                "projection_summary": projection_summary,
                "communities": communities,
                "object_doc_frequencies": object_doc_frequencies,
                "hub_pages_removed": hub_pages,
                "skipped_high_frequency_objects": skipped_high_frequency_objects,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    REPORT_OUTPUT_PATH.write_text(report, encoding="utf-8")

    HUB_PAGES_OUTPUT_PATH.write_text(
        json.dumps(hub_pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Wrote hub pages to {HUB_PAGES_OUTPUT_PATH}")

    safe_projection = make_graphml_safe_graph(pruned_projection)
    nx.write_graphml(safe_projection, PROJECTED_GRAPH_OUTPUT_PATH)
    print(f"Wrote projected graph to {PROJECTED_GRAPH_OUTPUT_PATH}")

    print(f"Wrote communities to {COMMUNITIES_OUTPUT_PATH}")
    print(f"Wrote report to {REPORT_OUTPUT_PATH}")
    print(f"Removed {len(hub_pages)} hub pages before clustering")
    print(
        f"Excluded {projection_summary['excluded_structural_noise_documents']} structural-noise docs before projection"
    )
    print(
        f"Skipped {len(skipped_high_frequency_objects)} high-frequency objects "
        f"(>{MAX_OBJECT_DOC_FREQUENCY} docs)"
    )
    print(f"Found {len(communities)} communities")


if __name__ == "__main__":
    main()
