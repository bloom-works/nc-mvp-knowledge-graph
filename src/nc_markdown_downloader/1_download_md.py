from __future__ import annotations

import asyncio
import csv
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import typer
from dotenv import load_dotenv

app = typer.Typer(help="Download markdown from URLs using the Cloudflare API.")

BASE_OUT_DIR = Path("out")
MD_OUT_DIR = BASE_OUT_DIR / "md"
MANIFEST_PATH = BASE_OUT_DIR / "1_manifest" / "manifest.csv"
DEFAULT_URLS_FILE = Path("urls.txt")

URL_OVERRIDES: dict[str, dict[str, Any]] = {
    "payments.ncdot.gov": {
        "wait_until": "networkidle0",
        "goto_timeout_ms": 60000,
        "wait_for_selector": "main",
        "user_agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    },
    "www.ncrealid.gov": {
        "wait_until": "networkidle0",
        "goto_timeout_ms": 60000,
        "user_agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    },
    "www.nc.gov": {
        "wait_until": "networkidle0",
        "goto_timeout_ms": 60000,
        "user_agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
    },
}


@dataclass
class Config:
    api_token: str
    account_id: str
    concurrency: int = 1
    timeout_seconds: int = 60
    wait_until: str = "networkidle2"
    goto_timeout_ms: int = 60000
    retry_delay_seconds: float = 10.0
    request_pause_seconds: float = 0.25
    max_consecutive_429s: int = 5


@dataclass
class RunState:
    consecutive_429s: int = 0
    stop_requested: bool = False


def load_config() -> Config:
    """Load Cloudflare API credentials and download settings from environment variables."""
    load_dotenv()

    api_token = os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()

    if not api_token:
        raise typer.BadParameter("Missing CLOUDFLARE_API_TOKEN in .env")
    if not account_id:
        raise typer.BadParameter("Missing CLOUDFLARE_ACCOUNT_ID in .env")

    return Config(
        api_token=api_token,
        account_id=account_id,
        concurrency=int(os.getenv("CF_CONCURRENCY", "1")),
        timeout_seconds=int(os.getenv("CF_TIMEOUT_SECONDS", "60")),
        wait_until=os.getenv("CF_WAIT_UNTIL", "networkidle2").strip() or "networkidle2",
        goto_timeout_ms=int(os.getenv("CF_GOTO_TIMEOUT_MS", "60000")),
        retry_delay_seconds=float(os.getenv("CF_RETRY_DELAY_SECONDS", "10")),
        request_pause_seconds=float(os.getenv("CF_REQUEST_PAUSE_SECONDS", "0.25")),
        max_consecutive_429s=int(os.getenv("CF_MAX_CONSECUTIVE_429S", "5")),
    )


def read_urls(path: Path) -> list[str]:
    """Read URLs from a text file, skipping blank lines and comments starting with `#`."""
    if not path.exists():
        raise typer.BadParameter(f"URL file not found: {path}")

    urls: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)

    return urls


def url_to_filename(url: str) -> str:
    """Convert a URL to a safe filesystem filename by flattening the host and path into a `.md` file."""
    parsed = urlparse(url)
    raw = f"{parsed.netloc}{parsed.path}"

    if parsed.query:
        raw += f"__{parsed.query}"

    if raw.endswith("/"):
        raw += "index"

    raw = raw.strip("/")
    raw = raw.replace("/", "_")
    raw = raw.replace(":", "_")
    raw = re.sub(r"[^A-Za-z0-9._=-]+", "_", raw)
    raw = re.sub(r"_+", "_", raw).strip("_")

    return f"{raw}.md"


def extract_base_url(url: str) -> str:
    """Return the lowercase hostname from a URL."""
    return urlparse(url).netloc.lower()


def extract_title(markdown_text: str) -> str:
    """Return the text of the first H1 heading in the markdown, or an empty string if none is found."""
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return ""


def build_payload(url: str, config: Config) -> dict[str, Any]:
    """Build the JSON request payload for the Cloudflare Browser Rendering API, applying any per-host overrides."""
    host = extract_base_url(url)
    override = URL_OVERRIDES.get(host, {})

    payload: dict[str, Any] = {
        "url": url,
        "gotoOptions": {
            "waitUntil": override.get("wait_until", config.wait_until),
            "timeout": override.get("goto_timeout_ms", config.goto_timeout_ms),
        },
    }

    wait_for_selector = override.get("wait_for_selector")
    if wait_for_selector:
        payload["waitForSelector"] = wait_for_selector

    user_agent = override.get("user_agent")
    if user_agent:
        payload["userAgent"] = user_agent

    return payload


def classify_markdown(markdown_text: str) -> str:
    """Return `"success_with_junk"` if the markdown contains known browser-gate fallback markers, otherwise `"success"`."""
    lower = markdown_text.lower()

    junk_markers = [
        "requires a modern web browser",
        "download a modern web browser for free",
        "outdatedbrowser.com",
    ]

    for marker in junk_markers:
        if marker in lower:
            return "success_with_junk"

    return "success"


def ensure_manifest_exists() -> None:
    """Create the manifest CSV with its header row if it does not already exist."""
    BASE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    MD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    if MANIFEST_PATH.exists():
        return

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_utc",
                "url",
                "filename",
                "status",
                "base_url",
                "title",
                "error",
            ],
        )
        writer.writeheader()


def read_existing_manifest_rows() -> list[dict[str, str]]:
    """Read and return all existing rows from the manifest CSV as a list of dicts."""
    if not MANIFEST_PATH.exists():
        return []

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def should_append_manifest_row(
    existing_rows: list[dict[str, str]],
    url: str,
    status: str,
) -> bool:
    """Return True if no existing manifest row already records this URL with this status."""
    matching_rows = [row for row in existing_rows if row.get("url", "").strip() == url]

    if not matching_rows:
        return True

    existing_statuses = {row.get("status", "").strip() for row in matching_rows}
    return status not in existing_statuses


def append_manifest_row(
    row: dict[str, str],
    existing_rows: list[dict[str, str]],
) -> None:
    """Append a result row to the manifest CSV and add it to the in-memory rows list."""
    with MANIFEST_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_utc",
                "url",
                "filename",
                "status",
                "base_url",
                "title",
                "error",
            ],
        )
        writer.writerow(row)

    existing_rows.append(row)


async def fetch_markdown(
    client: httpx.AsyncClient,
    config: Config,
    url: str,
) -> str:
    """Call the Cloudflare Browser Rendering API to fetch a URL as markdown, retrying once on a 429 response."""
    endpoint = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{config.account_id}/browser-rendering/markdown"
    )

    payload = build_payload(url, config)

    headers = {
        "Authorization": f"Bearer {config.api_token}",
        "Content-Type": "application/json",
    }

    # First attempt
    response = await client.post(endpoint, headers=headers, json=payload)

    if response.status_code == 429:
        retry_after = response.headers.get("Retry-After")
        cf_ray = response.headers.get("CF-RAY")
        x_ratelimit_remaining = response.headers.get("x-ratelimit-remaining")

        typer.echo(
            "[429] "
            f"{url} | Retry-After: {retry_after if retry_after else 'missing'} "
            f"| CF-RAY: {cf_ray if cf_ray else 'missing'} "
            f"| x-ratelimit-remaining: {x_ratelimit_remaining if x_ratelimit_remaining else 'missing'}"
        )

        typer.echo(
            f"[retry] 429 for {url} - sleeping {config.retry_delay_seconds:.1f}s before one retry"
        )
        await asyncio.sleep(config.retry_delay_seconds)

        # One retry only
        response = await client.post(endpoint, headers=headers, json=payload)

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            typer.echo(
                f"[429 again] {url} | Retry-After: {retry_after if retry_after else 'missing'}"
            )

    response.raise_for_status()

    data = response.json()

    if not data.get("success"):
        errors = data.get("errors") or []
        raise RuntimeError(f"Cloudflare API returned success=false: {errors}")

    result = data.get("result")
    if not isinstance(result, str):
        raise RuntimeError(
            "Cloudflare API response did not contain string markdown in 'result'"
        )

    return result


async def process_one(
    client: httpx.AsyncClient,
    config: Config,
    run_state: RunState,
    existing_rows: list[dict[str, str]],
    url: str,
) -> dict[str, str]:
    """Download, save, and record the result for a single URL, skipping it if the output file already exists."""
    filename = url_to_filename(url)
    output_path = MD_OUT_DIR / filename
    base_url = extract_base_url(url)
    timestamp_utc = datetime.now(UTC).isoformat()

    if run_state.stop_requested:
        status = "not_started_stopped_early"
        row = {
            "timestamp_utc": timestamp_utc,
            "url": url,
            "filename": filename,
            "status": status,
            "base_url": base_url,
            "title": "",
            "error": "Run stopped early due to too many consecutive 429 errors.",
        }
        if should_append_manifest_row(existing_rows, url, status):
            append_manifest_row(row, existing_rows)
            typer.echo(f"[manifest] added row for {url} [{status}]")
        else:
            typer.echo(f"[manifest] unchanged for {url} [{status}]")
        return row

    if output_path.exists():
        typer.echo(f"[skip] {url} -> {filename} (already exists)")
        return {
            "timestamp_utc": timestamp_utc,
            "url": url,
            "filename": filename,
            "status": "skipped_existing",
            "base_url": base_url,
            "title": "",
            "error": "",
        }

    typer.echo(f"[start] {url}")

    try:
        await asyncio.sleep(config.request_pause_seconds)

        markdown_text = await fetch_markdown(client, config, url)
        status = classify_markdown(markdown_text)
        title = extract_title(markdown_text)

        output_path.write_text(markdown_text, encoding="utf-8")

        error_message = ""
        if status == "success_with_junk":
            error_message = "Returned browser-gate or low-value fallback content."

        row = {
            "timestamp_utc": timestamp_utc,
            "url": url,
            "filename": filename,
            "status": status,
            "base_url": base_url,
            "title": title,
            "error": error_message,
        }
        if should_append_manifest_row(existing_rows, url, status):
            append_manifest_row(row, existing_rows)
            typer.echo(f"[manifest] added row for {url} [{status}]")
        else:
            typer.echo(f"[manifest] unchanged for {url} [{status}]")

        run_state.consecutive_429s = 0

        typer.echo(f"[done] {url} -> {filename} [{status}]")
        return row

    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code
        status = f"failed_http_{status_code}"

        if status_code == 429:
            run_state.consecutive_429s += 1
            typer.echo(
                f"[fail] {url} [{status}] "
                f"(consecutive 429s: {run_state.consecutive_429s}/{config.max_consecutive_429s})"
            )

            if run_state.consecutive_429s >= config.max_consecutive_429s:
                run_state.stop_requested = True
                typer.echo(
                    f"[stop] Reached {config.max_consecutive_429s} consecutive 429 errors. Stopping run."
                )
        else:
            run_state.consecutive_429s = 0
            typer.echo(f"[fail] {url} [{status}]")

        row = {
            "timestamp_utc": timestamp_utc,
            "url": url,
            "filename": filename,
            "status": status,
            "base_url": base_url,
            "title": "",
            "error": str(exc),
        }
        if should_append_manifest_row(existing_rows, url, status):
            append_manifest_row(row, existing_rows)
            typer.echo(f"[manifest] added row for {url} [{status}]")
        else:
            typer.echo(f"[manifest] unchanged for {url} [{status}]")
        return row

    except Exception as exc:
        run_state.consecutive_429s = 0
        status = "failed"
        row = {
            "timestamp_utc": timestamp_utc,
            "url": url,
            "filename": filename,
            "status": status,
            "base_url": base_url,
            "title": "",
            "error": str(exc),
        }
        if should_append_manifest_row(existing_rows, url, status):
            append_manifest_row(row, existing_rows)
            typer.echo(f"[manifest] added row for {url} [{status}]")
        else:
            typer.echo(f"[manifest] unchanged for {url} [{status}]")
        typer.echo(f"[fail] {url} [{status}]")
        return row


async def run_downloader(url_file: Path) -> None:
    """Process all URLs from the given file sequentially and print a summary of results."""
    config = load_config()
    ensure_manifest_exists()

    urls = read_urls(url_file)
    existing_rows = read_existing_manifest_rows()
    run_state = RunState()

    timeout = httpx.Timeout(config.timeout_seconds)

    typer.echo(f"Loaded {len(urls)} URLs from {url_file}")
    typer.echo(f"Concurrency: {config.concurrency}")
    typer.echo("")

    results: list[dict[str, str]] = []

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        for url in urls:
            if run_state.stop_requested:
                typer.echo("[stop] Exiting request loop early.")
                break

            row = await process_one(
                client=client,
                config=config,
                run_state=run_state,
                existing_rows=existing_rows,
                url=url,
            )
            results.append(row)

    total_tried = len(results)
    total_succeeded = sum(1 for r in results if r["status"] == "success")
    total_succeeded_with_junk = sum(
        1 for r in results if r["status"] == "success_with_junk"
    )
    total_failed = sum(1 for r in results if r["status"].startswith("failed"))
    total_skipped = sum(1 for r in results if r["status"] == "skipped_existing")

    typer.echo("")
    typer.echo("Done.")
    typer.echo(f"Total URLs tried: {total_tried}")
    typer.echo(f"Total succeeded: {total_succeeded}")
    typer.echo(
        f"Total succeeded with junk/fallback content: {total_succeeded_with_junk}"
    )
    typer.echo(f"Total did not succeed: {total_failed}")
    typer.echo(f"Total skipped because file already existed: {total_skipped}")

    if total_failed or total_succeeded_with_junk:
        typer.echo("")
        typer.echo("Problem URLs:")
        for row in results:
            if (
                row["status"].startswith("failed")
                or row["status"] == "success_with_junk"
            ):
                typer.echo(f"- {row['url']}")
                typer.echo(f"  Status: {row['status']}")
                if row["error"]:
                    typer.echo(f"  Error: {row['error']}")


@app.command()
def download(
    url_file: Path = typer.Option(
        DEFAULT_URLS_FILE,
        "--url-file",
        "-u",
        exists=False,
        help="Path to text file containing one URL per line.",
    ),
) -> None:
    """CLI entry point: download markdown for each URL in the given file."""
    asyncio.run(run_downloader(url_file))


if __name__ == "__main__":
    app()
