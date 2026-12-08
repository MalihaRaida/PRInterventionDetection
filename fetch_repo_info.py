"""Fetch per-repo metadata from the GitHub REST API for every repo in
filtered_agentic_prs.csv and write filtered_agentic_prs_repos.csv.

Columns: repo_id, repo_name, main_language, language_count, repo_size, contributor_count

Per repo it makes 3 requests:
  GET /repos/{owner}/{repo}                      -> id, full_name, language, size (KB)
  GET /repos/{owner}/{repo}/languages            -> language_count
  GET /repos/{owner}/{repo}/contributors?per_page=1&anon=true
        -> contributor_count = page number in the Link header's rel="last"
           (or the length of the body when there is no Link header)

Set a token first (unauthenticated limit is 60 req/hour):
    $env:GITHUB_TOKEN = "ghp_..."
    python fetch_repo_info.py

Results are cached in data/derived/repo_info_cache.jsonl, so the script can be
stopped and re-run; it resumes where it left off. It sleeps automatically when
the rate limit is exhausted.
"""
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent
IN_PRS = ROOT / "filtered_agentic_prs.csv"
OUT = ROOT / "filtered_agentic_prs_repos.csv"
CACHE = ROOT / "data" / "derived" / "repo_info_cache.jsonl"

API = "https://api.github.com"
load_dotenv()
TOKEN = os.environ.get("GITHUB_TOKEN")
WORKERS = int(os.environ.get("WORKERS", "8"))
LAST_RE = re.compile(r'[?&]page=(\d+)[^>]*>;\s*rel="last"')

_local = threading.local()
_rate_lock = threading.Lock()
_write_lock = threading.Lock()


def session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "repo-info-fetcher",
        })
        if TOKEN:
            s.headers["Authorization"] = f"Bearer {TOKEN}"
        _local.s = s
    return s


def get(url, params=None):
    """GET with rate-limit handling and retries. Returns the Response (any status)."""
    for attempt in range(6):
        try:
            r = session().get(url, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue

        remaining = r.headers.get("X-RateLimit-Remaining")
        limited = r.status_code == 429 or (
            r.status_code == 403 and (remaining == "0" or "rate limit" in r.text.lower())
        )
        if limited:
            with _rate_lock:
                reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                retry_after = r.headers.get("Retry-After")
                wait = int(retry_after) if retry_after else max(reset - int(time.time()), 0) + 5
                print(f"\n  rate limited; sleeping {wait}s", flush=True)
                time.sleep(wait)
            continue
        if r.status_code >= 500 or r.status_code == 202:  # 202 = stats being computed
            time.sleep(2 ** attempt)
            continue
        return r
    return r


def contributor_count(repo_api_url):
    r = get(f"{repo_api_url}/contributors", params={"per_page": 1, "anon": "true"})
    if r.status_code == 204:          # empty repository
        return 0
    if r.status_code != 200:          # e.g. 403 "history or contributor list is too large"
        return None
    m = LAST_RE.search(r.headers.get("Link", ""))
    if m:
        return int(m.group(1))
    return len(r.json())              # 0 or 1 contributor -> no Link header


def fetch(repo_id, repo_url):
    rec = {"repo_id": int(repo_id), "repo_url": repo_url}
    r = get(repo_url)
    rec["status"] = r.status_code
    if r.status_code != 200:
        return rec
    j = r.json()
    api_url = j["url"]  # canonical URL (follows renames/transfers)
    rec.update(repo_name=j["full_name"], main_language=j.get("language"), repo_size=j.get("size"))

    lr = get(f"{api_url}/languages")
    rec["language_count"] = len(lr.json()) if lr.status_code == 200 else None
    rec["contributor_count"] = contributor_count(api_url)
    return rec


def load_cache():
    done = {}
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Retry transient failures on the next run; keep 200/404/451 etc.
                if rec.get("status") in (200, 404, 410, 451):
                    done[rec["repo_id"]] = rec
    return done


def write_output(done, repos):
    rows = []
    for rid, url in repos:
        rec = done.get(int(rid), {})
        rows.append({
            "repo_id": int(rid),
            "repo_name": rec.get("repo_name") or url.split("/repos/", 1)[-1],
            "main_language": rec.get("main_language"),
            "language_count": rec.get("language_count"),
            "repo_size": rec.get("repo_size"),
            "contributor_count": rec.get("contributor_count"),
            "api_status": rec.get("status"),
        })
    df = pd.DataFrame(rows)
    for c in ("language_count", "repo_size", "contributor_count", "api_status"):
        df[c] = df[c].astype("Int64")
    df.to_csv(OUT, index=False)
    return df


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if not TOKEN:
        print("WARNING: no GITHUB_TOKEN set - limited to 60 requests/hour (~20 repos).")

    prs = pd.read_csv(IN_PRS, usecols=["repo_id", "repo_url"])
    repos = list(prs.drop_duplicates("repo_id")[["repo_id", "repo_url"]].itertuples(index=False, name=None))
    print(f"{len(repos):,} unique repos")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = load_cache()
    todo = [(rid, url) for rid, url in repos if int(rid) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(done):,} cached, {len(todo):,} to fetch")

    t0 = time.time()
    with open(CACHE, "a", encoding="utf-8") as cache, ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(fetch, rid, url): rid for rid, url in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except Exception as e:  # keep going; failed repo is retried next run
                rec = {"repo_id": int(futs[fut]), "status": f"error: {e}"}
            with _write_lock:
                cache.write(json.dumps(rec) + "\n")
                cache.flush()
            if rec.get("status") in (200, 404, 410, 451):
                done[rec["repo_id"]] = rec
            if i % 50 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-9)
                print(f"\r  {i:,}/{len(todo):,}  ({rate:.1f} repos/s)", end="", flush=True)
    print()

    df = write_output(done, repos)
    print(f"wrote {OUT.name}: {len(df):,} rows, "
          f"{df['contributor_count'].notna().sum():,} with contributor_count")


if __name__ == "__main__":
    main()
