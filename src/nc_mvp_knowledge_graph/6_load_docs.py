from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urldefrag, urlparse, urlunparse

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$", re.MULTILINE)
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)")
FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)

OUT_DIR = Path("out")

MD_DIR = OUT_DIR / "md"
MANIFEST_PATH = OUT_DIR / "1_manifest" / "manifest.csv"
MANIFEST_RELEVANT_PATH = OUT_DIR / "2_manifest_relevant" / "manifestRelevant.csv"

LOAD_DOCS_OUT_DIR = OUT_DIR / "6_load_docs"
DOCUMENTS_OUT_PATH = LOAD_DOCS_OUT_DIR / "documents.json"
GAPS_OUT_PATH = LOAD_DOCS_OUT_DIR / "manifest_gaps.json"


def canonicalize_url(url: str) -> str:
    """
    Normalize URLs enough for matching:
    - strip fragment
    - drop query string
    - trim trailing slash except for root
    """
    if not url:
        return ""

    url, _frag = urldefrag(url.strip())
    parsed = urlparse(url)
    cleaned = parsed._replace(query="", fragment="")

    path = cleaned.path or "/"
    if path != "/":
        path = path.rstrip("/")

    cleaned = cleaned._replace(path=path)
    return urlunparse(cleaned)


def strip_frontmatter(text: str) -> str:
    """Remove a leading YAML frontmatter block (`---` … `---`) from the text if present."""
    return FRONTMATTER_RE.sub("", text, count=1)


def extract_headings(text: str) -> list[dict]:
    """Return all headings in the markdown as a list of `{"level": int, "text": str}` dicts, in document order."""
    headings = []
    for match in HEADING_RE.finditer(text):
        hashes, heading_text = match.groups()
        headings.append(
            {
                "level": len(hashes),
                "text": heading_text.strip(),
            }
        )
    return headings


def extract_title(text: str, fallback_title: str = "") -> str:
    """Return the first H1 heading, falling back to the first heading of any level, then to `fallback_title`."""
    headings = extract_headings(text)
    if headings:
        for heading in headings:
            if heading["level"] == 1 and heading["text"]:
                return heading["text"]
        return headings[0]["text"]
    return fallback_title or ""


def extract_links(text: str) -> list[dict]:
    """Return all inline markdown links (excluding images) as a list of `{"text": str, "href": str}` dicts."""
    links = []
    for match in LINK_RE.finditer(text):
        label, href = match.groups()
        links.append(
            {
                "text": label.strip(),
                "href": href.strip(),
            }
        )
    return links


def parse_bool(value: str | None) -> bool | None:
    """Parse a loose string boolean (`"true"`, `"yes"`, `"1"`, etc.) into `True`, `False`, or `None` if unrecognised."""
    if value is None:
        return None

    normalized = value.strip().casefold()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    return None


def load_manifest(
    manifest_path: Path,
) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """
    Returns:
      - by_filename
      - by_canonical_url
      - issues
    """
    by_filename: dict[str, dict] = {}
    by_url: dict[str, dict] = {}
    issues: list[dict] = []
    seen_exact_rows: set[tuple[str, str, str, str]] = set()

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = (row.get("filename") or "").strip()
            url = (row.get("url") or "").strip()
            status = (row.get("status") or "").strip()
            title = (row.get("title") or "").strip()
            canon_url = canonicalize_url(url)

            row_key = (filename, canon_url, status, title)

            if row_key in seen_exact_rows:
                continue

            seen_exact_rows.add(row_key)

            if filename in by_filename:
                existing = by_filename[filename]
                existing_url = canonicalize_url(existing.get("url", ""))
                if existing_url != canon_url:
                    issues.append(
                        {
                            "type": "filename_conflict",
                            "filename": filename,
                            "existing_url": existing.get("url"),
                            "new_url": url,
                        }
                    )
            else:
                by_filename[filename] = row

            if canon_url:
                if canon_url in by_url:
                    existing = by_url[canon_url]
                    existing_filename = existing.get("filename", "")
                    if existing_filename != filename:
                        issues.append(
                            {
                                "type": "url_conflict",
                                "url": canon_url,
                                "existing_filename": existing_filename,
                                "new_filename": filename,
                            }
                        )
                else:
                    by_url[canon_url] = row

    return by_filename, by_url, issues


def load_relevance_manifest(
    relevance_manifest_path: Path,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """
    Returns:
      - relevance_by_filename
      - relevance_by_canonical_url

    Assumes the CSV has at least:
      - filename
      - isRelevant

    Optionally:
      - url
    """
    by_filename: dict[str, dict] = {}
    by_url: dict[str, dict] = {}

    with relevance_manifest_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = (row.get("filename") or "").strip()
            url = (row.get("url") or "").strip()
            canon_url = canonicalize_url(url)
            is_relevant = parse_bool(row.get("isRelevant"))

            normalized_row = dict(row)
            normalized_row["isRelevant"] = is_relevant

            if filename and filename not in by_filename:
                by_filename[filename] = normalized_row

            if canon_url and canon_url not in by_url:
                by_url[canon_url] = normalized_row

    return by_filename, by_url


def resolve_relevance_row(
    filename: str,
    url: str,
    relevance_by_filename: dict[str, dict],
    relevance_by_url: dict[str, dict],
) -> dict | None:
    """Look up a relevance row by filename first, then by canonicalized URL, returning None if neither matches."""
    if filename in relevance_by_filename:
        return relevance_by_filename[filename]

    canon_url = canonicalize_url(url)
    if canon_url and canon_url in relevance_by_url:
        return relevance_by_url[canon_url]

    return None


def resolve_internal_links(
    raw_links: list[dict],
    current_url: str,
    manifest_by_url: dict[str, dict],
    manifest_by_filename: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """Split raw links into internal (resolvable against the manifest) and external, enriching internal links with their target filename and URL."""
    internal_links = []
    external_links = []

    for link in raw_links:
        href = link["href"]
        text = link["text"]

        if (
            href.startswith("#")
            or href.startswith("mailto:")
            or href.startswith("javascript:")
        ):
            continue

        resolved_url = ""
        target_filename = None
        target_url = None

        if href.endswith(".md") and href in manifest_by_filename:
            target_row = manifest_by_filename[href]
            target_filename = target_row.get("filename")
            target_url = target_row.get("url")
            resolved_url = canonicalize_url(target_url or "")
        else:
            candidate_url = urljoin(current_url, href) if current_url else href
            canon_candidate = canonicalize_url(candidate_url)

            if canon_candidate in manifest_by_url:
                target_row = manifest_by_url[canon_candidate]
                target_filename = target_row.get("filename")
                target_url = target_row.get("url")
                resolved_url = canon_candidate

        link_obj = {
            "text": text,
            "href": href,
        }

        if target_filename:
            link_obj.update(
                {
                    "target_filename": target_filename,
                    "target_url": target_url,
                    "resolved_url": resolved_url,
                }
            )
            internal_links.append(link_obj)
        else:
            external_links.append(link_obj)

    return internal_links, external_links


def build_document_record(
    md_path: Path,
    md_root: Path,
    manifest_row: dict | None,
    relevance_row: dict | None,
    manifest_by_url: dict[str, dict],
    manifest_by_filename: dict[str, dict],
) -> dict:
    """Read a markdown file and combine its content with manifest and relevance metadata into a single document record dict."""
    raw_text = md_path.read_text(encoding="utf-8", errors="replace")
    text = strip_frontmatter(raw_text)

    manifest_title = (manifest_row or {}).get("title", "") or ""
    manifest_status = (manifest_row or {}).get("status", "") or ""
    manifest_url = (manifest_row or {}).get("url", "") or ""
    manifest_base_url = (manifest_row or {}).get("base_url", "") or ""

    headings = extract_headings(text)
    title = extract_title(text, fallback_title=manifest_title)
    raw_links = extract_links(text)
    internal_links, external_links = resolve_internal_links(
        raw_links=raw_links,
        current_url=manifest_url,
        manifest_by_url=manifest_by_url,
        manifest_by_filename=manifest_by_filename,
    )

    relative_path = md_path.relative_to(md_root).as_posix()
    is_relevant = relevance_row.get("isRelevant") if relevance_row is not None else None

    return {
        "id": md_path.name,
        "filename": md_path.name,
        "relative_path": relative_path,
        "url": manifest_url,
        "base_url": manifest_base_url,
        "timestamp_utc": (manifest_row or {}).get("timestamp_utc", "") or "",
        "manifest_status": manifest_status,
        "manifest_error": (manifest_row or {}).get("error", "") or "",
        "manifest_title": manifest_title,
        "title": title,
        "headings": headings,
        "internal_links": internal_links,
        "external_link_count": len(external_links),
        "raw_link_count": len(raw_links),
        "char_count": len(text),
        "word_count": len(text.split()),
        "body_excerpt": text[:1000],
        "has_manifest_row": manifest_row is not None,
        "has_relevance_row": relevance_row is not None,
        "isRelevant": is_relevant,
        "usable_for_graph": (manifest_status == "success" and is_relevant is not False),
    }


def collect_documents(
    md_root: Path,
    manifest_path: Path,
    relevance_manifest_path: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Walk the markdown directory, build a record for each file, exclude irrelevant documents, and collect manifest gaps and conflicts into a separate list."""
    manifest_by_filename, manifest_by_url, manifest_issues = load_manifest(
        manifest_path
    )

    relevance_by_filename: dict[str, dict] = {}
    relevance_by_url: dict[str, dict] = {}

    if relevance_manifest_path is not None and relevance_manifest_path.exists():
        relevance_by_filename, relevance_by_url = load_relevance_manifest(
            relevance_manifest_path
        )

    documents = []
    seen_filenames = set()
    manifest_gaps = []

    for md_path in sorted(md_root.rglob("*.md")):
        manifest_row = manifest_by_filename.get(md_path.name)
        manifest_url = (manifest_row or {}).get("url", "") or ""

        relevance_row = resolve_relevance_row(
            filename=md_path.name,
            url=manifest_url,
            relevance_by_filename=relevance_by_filename,
            relevance_by_url=relevance_by_url,
        )

        record = build_document_record(
            md_path=md_path,
            md_root=md_root,
            manifest_row=manifest_row,
            relevance_row=relevance_row,
            manifest_by_url=manifest_by_url,
            manifest_by_filename=manifest_by_filename,
        )

        seen_filenames.add(md_path.name)

        if record["isRelevant"] is False:
            manifest_gaps.append(
                {
                    "filename": record["filename"],
                    "url": record["url"],
                    "title": record["title"],
                    "reason": "excluded_by_relevance_manifest",
                }
            )
            continue

        documents.append(record)

    for filename, row in manifest_by_filename.items():
        if filename not in seen_filenames:
            manifest_gaps.append(
                {
                    "filename": filename,
                    "url": row.get("url", ""),
                    "status": row.get("status", ""),
                    "title": row.get("title", ""),
                    "error": row.get("error", ""),
                    "reason": "manifest_row_has_no_local_md_file",
                }
            )

    manifest_gaps.extend(manifest_issues)
    return documents, manifest_gaps


def validate_inputs() -> None:
    """Raise FileNotFoundError if the markdown directory or manifest CSV are missing."""
    missing = []

    if not MD_DIR.exists():
        missing.append(str(MD_DIR))
    if not MANIFEST_PATH.exists():
        missing.append(str(MANIFEST_PATH))

    if missing:
        joined = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing required input paths:\n{joined}")


def main() -> None:
    """Collect all document records and manifest gaps, then write them to their respective JSON output files."""
    validate_inputs()

    documents, manifest_gaps = collect_documents(
        md_root=MD_DIR,
        manifest_path=MANIFEST_PATH,
        relevance_manifest_path=MANIFEST_RELEVANT_PATH,
    )

    LOAD_DOCS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    DOCUMENTS_OUT_PATH.write_text(
        json.dumps(documents, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    GAPS_OUT_PATH.write_text(
        json.dumps(manifest_gaps, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote {len(documents)} documents to {DOCUMENTS_OUT_PATH}")
    print(f"Wrote {len(manifest_gaps)} manifest gaps/issues to {GAPS_OUT_PATH}")


if __name__ == "__main__":
    main()
