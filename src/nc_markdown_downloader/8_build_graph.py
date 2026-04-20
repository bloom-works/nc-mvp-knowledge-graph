from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

OUT_DIR = Path("out")
INPUT_PATH = OUT_DIR / "7_apply_concepts" / "documents_with_concepts.json"
OUTPUT_DIR = OUT_DIR / "8_build_graph"
GRAPH_OUTPUT_PATH = OUTPUT_DIR / "service_graph.graphml"
SUMMARY_OUTPUT_PATH = OUTPUT_DIR / "graph_summary.json"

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
}

IGNORE_LINK_TARGETS = {
    "www.nc.gov_privacy.md",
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

DOC_NODE = "document"
CONCEPT_NODE = "concept"
HEADING_NODE = "heading"


def normalize_heading(text: str) -> str:
    """Strip and collapse whitespace in a heading string without changing its case."""
    return " ".join((text or "").strip().split())


def heading_is_useful(text: str) -> bool:
    """Return False if the heading is empty or matches a known sitewide navigation/chrome string that should not become a graph node."""
    normalized = normalize_heading(text).casefold()
    if not normalized:
        return False
    if normalized in IGNORE_HEADINGS:
        return False
    return True


def normalize_text(text: str) -> str:
    """Strip, collapse whitespace, and lowercase a string for case-insensitive comparisons."""
    return " ".join((text or "").strip().split()).casefold()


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
    """Apply per-action inclusion rules to suppress generic actions unless the document's title or top headings confirm they are the page's primary focus."""
    if action == "contact":
        return doc_title_contains(doc, "contact")

    if action == "request":
        return doc_title_contains(doc, "request") or doc_h1_h2_contains(doc, "request")

    if action == "report":
        return False

    return True


def doc_is_structural_noise(doc: dict) -> bool:
    """Return True if a document should be excluded from the graph because its filename or content matches known structural noise patterns (e.g. attachment downloads, 404 pages, security verification screens)."""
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


def load_documents(path: Path) -> list[dict]:
    """Load and return the list of enriched document records from a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a list of documents.")

    return data


def get_doc_node_id(filename: str) -> str:
    """Return the canonical graph node ID for a document, prefixed with `doc:`."""
    return f"doc:{filename}"


def get_concept_node_id(kind: str, concept: str) -> str:
    """Return the canonical graph node ID for a concept, prefixed with `concept:<kind>:`."""
    return f"concept:{kind}:{concept}"


def get_heading_node_id(text: str) -> str:
    """Return the canonical graph node ID for a heading, prefixed with `heading:` and lowercased so identical headings across documents share a single node."""
    return f"heading:{text.casefold()}"


def add_document_node(graph: nx.Graph, doc: dict) -> str:
    """Add a document node to the graph with its key metadata attributes and return the node ID."""
    node_id = get_doc_node_id(doc["filename"])
    graph.add_node(
        node_id,
        node_type=DOC_NODE,
        filename=doc["filename"],
        title=doc.get("title", ""),
        url=doc.get("url", ""),
        base_url=doc.get("base_url", ""),
        word_count=doc.get("word_count", 0),
        manifest_status=doc.get("manifest_status", ""),
    )
    return node_id


def add_heading_edges(graph: nx.Graph, doc_node_id: str, doc: dict) -> int:
    """Add a heading node and a `HAS_HEADING` edge for each useful heading in the document, returning the count of edges added."""
    added = 0

    for heading in doc.get("headings", []):
        text = normalize_heading(heading.get("text", ""))
        if not heading_is_useful(text):
            continue

        heading_node_id = get_heading_node_id(text)
        graph.add_node(
            heading_node_id,
            node_type=HEADING_NODE,
            label=text,
        )
        graph.add_edge(
            doc_node_id,
            heading_node_id,
            edge_type="HAS_HEADING",
            weight=1,
        )
        added += 1

    return added


def add_concept_edges(graph: nx.Graph, doc_node_id: str, doc: dict) -> int:
    """Add concept nodes and `HAS_CONCEPT` edges for each matched object and filtered action in the document, returning the count of edges added."""
    added = 0

    matched_objects = doc.get("matched_objects", [])
    matched_actions = doc.get("matched_actions", [])

    for obj in matched_objects:
        concept_node_id = get_concept_node_id("object", obj)
        graph.add_node(
            concept_node_id,
            node_type=CONCEPT_NODE,
            concept_kind="object",
            label=obj,
        )
        graph.add_edge(
            doc_node_id,
            concept_node_id,
            edge_type="HAS_CONCEPT",
            concept_kind="object",
            weight=2,
        )
        added += 1

    for action in matched_actions:
        if not should_include_action(doc, action):
            continue

        concept_node_id = get_concept_node_id("action", action)
        graph.add_node(
            concept_node_id,
            node_type=CONCEPT_NODE,
            concept_kind="action",
            label=action,
        )
        graph.add_edge(
            doc_node_id,
            concept_node_id,
            edge_type="HAS_CONCEPT",
            concept_kind="action",
            weight=1,
        )
        added += 1

    return added


def add_link_edges(
    graph: nx.Graph, doc_node_id: str, doc: dict, allowed_filenames: set[str]
) -> int:
    """Add `LINKS_TO` edges for each internal link whose target is in the usable document set, skipping ignored targets, and return the count of edges added."""
    added = 0

    for link in doc.get("internal_links", []):
        target_filename = link.get("target_filename")
        if not target_filename:
            continue
        if target_filename in IGNORE_LINK_TARGETS:
            continue
        if target_filename not in allowed_filenames:
            continue

        target_doc_id = get_doc_node_id(target_filename)
        graph.add_edge(
            doc_node_id,
            target_doc_id,
            edge_type="LINKS_TO",
            weight=2,
        )
        added += 1

    return added


def build_graph(documents: list[dict]) -> tuple[nx.Graph, dict]:
    """Construct the full service graph from usable documents, adding document, heading, and concept nodes with their connecting edges, and return the graph alongside a build summary."""
    graph = nx.Graph()

    candidate_docs = [doc for doc in documents if doc.get("usable_for_graph")]
    excluded_structural_noise = [
        doc for doc in candidate_docs if doc_is_structural_noise(doc)
    ]
    usable_docs = [doc for doc in candidate_docs if not doc_is_structural_noise(doc)]

    allowed_filenames = {doc["filename"] for doc in usable_docs}

    heading_edges = 0
    concept_edges = 0
    link_edges = 0

    for doc in usable_docs:
        doc_node_id = add_document_node(graph, doc)
        heading_edges += add_heading_edges(graph, doc_node_id, doc)
        concept_edges += add_concept_edges(graph, doc_node_id, doc)
        link_edges += add_link_edges(graph, doc_node_id, doc, allowed_filenames)

    summary = {
        "input_path": str(INPUT_PATH),
        "graph_output_path": str(GRAPH_OUTPUT_PATH),
        "summary_output_path": str(SUMMARY_OUTPUT_PATH),
        "candidate_usable_documents": len(candidate_docs),
        "excluded_structural_noise_documents": len(excluded_structural_noise),
        "usable_documents": len(usable_docs),
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "document_nodes": sum(
            1 for _, data in graph.nodes(data=True) if data.get("node_type") == DOC_NODE
        ),
        "concept_nodes": sum(
            1
            for _, data in graph.nodes(data=True)
            if data.get("node_type") == CONCEPT_NODE
        ),
        "heading_nodes": sum(
            1
            for _, data in graph.nodes(data=True)
            if data.get("node_type") == HEADING_NODE
        ),
        "heading_edges_added": heading_edges,
        "concept_edges_added": concept_edges,
        "link_edges_added": link_edges,
    }

    return graph, summary


def main() -> None:
    """Build the service graph and write it as GraphML along with a JSON build summary."""
    documents = load_documents(INPUT_PATH)
    graph, summary = build_graph(documents)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nx.write_graphml(graph, GRAPH_OUTPUT_PATH)
    SUMMARY_OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote graph to {GRAPH_OUTPUT_PATH}")
    print(f"Wrote summary to {SUMMARY_OUTPUT_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
