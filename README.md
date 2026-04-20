# nc-markdown-downloader

## 1_download_md.py

Downloads a list of URLs as markdown using the [Cloudflare Browser Rendering API](https://developers.cloudflare.com/browser-rendering/) and records the results in a manifest CSV.

**Inputs**
- `urls.txt` — one URL per line; blank lines and `#` comments are ignored
- `.env` — must contain `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`; optional variables control concurrency, timeouts, and retry behaviour

**Outputs**
- `out/md/<filename>.md` — one markdown file per URL, named by flattening the URL's host and path into a filesystem-safe string
- `out/1_manifest/manifest.csv` — a running log of every attempted URL with its timestamp, derived filename, status (`success`, `success_with_junk`, `failed_http_*`, `failed`), extracted page title, and any error message

**Behaviour**
- Skips URLs whose output file already exists, so the script is safe to re-run incrementally
- Applies per-host overrides (extended timeouts, custom user-agent strings) for sites known to be slow or bot-aware
- Flags downloaded pages that contain known browser-gate fallback markers as `success_with_junk`
- Stops early if too many consecutive 429 rate-limit responses are received
