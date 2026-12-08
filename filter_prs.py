import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CACHE = DATA / "derived"
HF_REPO = "datasets/hao-li/AIDev@v5"

AGENTS = {"OpenAI_Codex", "Copilot", "Devin", "Cursor", "Claude_Code"}

OUT_PRS = ROOT / "filtered_agentic_prs.csv"
OUT_COMMITS = ROOT / "filtered_agentic_prs_commits.csv"
OUT_REVIEWS = ROOT / "filtered_agentic_prs_reviews.csv"


def step(label, df):
    print(f"  {label}: {len(df):,}")
    return df


def drop_blank(df, cols):
    df = df.dropna(subset=cols)
    for c in cols:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df = df[df[c].astype(str).str.strip() != ""]
    return df


# --------------------------------------------------------------------------------------
# Task type (rule-based: Conventional Commit prefix, then title keywords)
# --------------------------------------------------------------------------------------
CC_TYPES = {"feat", "fix", "docs", "style", "refactor", "perf", "test",
            "build", "ci", "chore", "revert"}
CC_ALIASES = {"feature": "feat", "bugfix": "fix", "hotfix": "fix", "bug": "fix",
              "doc": "docs", "tests": "test", "deps": "build", "dep": "build",
              "performance": "perf", "refactoring": "refactor"}
CC_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?([a-zA-Z]+)(?:\([^)]*\))?!?\s*:")

# Order matters: first match wins.
KEYWORD_RULES = [
    ("revert",   r"^\s*revert\b"),
    ("fix",      r"\b(fix(es|ed|ing)?|bug|issue|error|crash|broken|resolve[sd]?|patch|correct(s|ed)?|handle)\b"),
    ("docs",     r"\b(docs?|documentation|readme|changelog|comments?|typo|guide|tutorial)\b"),
    ("test",     r"\b(tests?|testing|unit[- ]?tests?|e2e|coverage|spec)\b"),
    ("ci",       r"\b(ci|workflows?|github actions?|pipeline|gitlab-ci|travis|circleci)\b"),
    ("build",    r"\b(build|deps?|dependenc(y|ies)|bump|upgrade|package\.json|requirements|dockerfile|docker|webpack|vite|gradle|maven|npm|pip|cargo)\b"),
    ("perf",     r"\b(perf|performance|optimi[sz](e|es|ed|ation)|speed( ?up)?|faster|improve performance|cache|caching|latency|memory)\b"),
    ("refactor", r"\b(refactor(s|ed|ing)?|restructure|reorgani[sz]e|clean ?up|cleanup|simplif(y|ies|ied)|rename|extract|move|migrate)\b"),
    ("style",    r"\b(style|format(ting)?|lint(ing)?|prettier|eslint|black|whitespace|indent)\b"),
    ("chore",    r"\b(chore|config(uration)?|setup|gitignore|housekeeping|remove unused|update version|release)\b"),
    ("feat",     r"\b(add(s|ed|ing)?|implement(s|ed|ing)?|introduce|create|support|new|feature|enable|allow|integrate)\b"),
]
KEYWORD_RULES = [(t, re.compile(p, re.IGNORECASE)) for t, p in KEYWORD_RULES]


def classify_task(title: str) -> tuple[str, str]:
    m = CC_RE.match(title)
    if m:
        t = m.group(1).lower()
        t = CC_ALIASES.get(t, t)
        if t in CC_TYPES:
            return t, "conventional_prefix"
    for t, rx in KEYWORD_RULES:
        if rx.search(title):
            return t, "keyword"
    return "other", "none"


# --------------------------------------------------------------------------------------
# English detection
# --------------------------------------------------------------------------------------
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`]*`")
URL = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG = re.compile(r"<[^>]+>")
MD_IMAGE_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")


def clean_for_langdetect(title: str, body: str, max_chars: int = 1500) -> str:
    text = f"{title}\n{body}"
    text = CODE_BLOCK.sub(" ", text)
    text = MD_IMAGE_LINK.sub(r"\1", text)
    text = INLINE_CODE.sub(" ", text)
    text = URL.sub(" ", text)
    text = HTML_TAG.sub(" ", text)
    text = re.sub(r"[#*_>|\-=]{2,}", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:max_chars]


def detect_english(df: pd.DataFrame) -> pd.Series:
    from lingua import Language, LanguageDetectorBuilder

    detector = (LanguageDetectorBuilder.from_all_languages()
                .with_preloaded_language_models().build())
    texts = [clean_for_langdetect(t, b) for t, b in zip(df["title"], df["description"])]
    langs = detector.detect_languages_in_parallel_of(texts)
    names = [l.name if l is not None else "UNKNOWN" for l in langs]
    return pd.Series(names, index=df.index)


# --------------------------------------------------------------------------------------
# Hub streaming for commit tables (cached)
# --------------------------------------------------------------------------------------
def stream_from_hub(table: str, columns: list[str], pr_ids: pa.Array, row_filter=None) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    out_path = CACHE / f"{table}_slim.parquet"
    if out_path.exists():
        print(f"  using cached {out_path}")
        df = pd.read_parquet(out_path)
        return df[df["pr_id"].isin(pr_ids.to_pylist())]

    from huggingface_hub import HfFileSystem

    tmp_path = out_path.with_suffix(".tmp")
    fs = HfFileSystem()
    with fs.open(f"{HF_REPO}/{table}.parquet", block_size=64 * 1024 * 1024) as f:
        pf = pq.ParquetFile(f)
        writer, kept = None, 0
        for i in range(pf.num_row_groups):
            t = pf.read_row_group(i, columns=columns)
            mask = pc.is_in(t["pr_id"], value_set=pr_ids)
            if row_filter is not None:
                mask = pc.and_(mask, row_filter(t))
            t = t.filter(mask)
            kept += t.num_rows
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, t.schema)
            writer.write_table(t)
            print(f"  {table}: row group {i + 1}/{pf.num_row_groups}, kept {kept:,}", flush=True)
        writer.close()
    tmp_path.replace(out_path)
    return pd.read_parquet(out_path)


# --------------------------------------------------------------------------------------
# Human vs. bot/agent commit author
# --------------------------------------------------------------------------------------
# Author names that are AI agents or automation accounts but don't match the token rules.
BOT_AUTHORS = {"copilot", "github copilot", "cursoragent", "cyrusagent", "codex", "openai",
               "actions-user", "agentwrapper", "claudespice"}
# Whole-word tokens (split on non-alphanumerics) that mark a bot/agent author.
BOT_TOKENS = {"bot", "bots", "robot", "agent", "agents", "claude", "copilot", "codex",
              "openhands", "jules"}
TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def is_human_author(author: str) -> int:
    a = str(author).strip().lower()
    if a.endswith("[bot]") or a in BOT_AUTHORS:
        return 0
    tokens = [t for t in TOKEN_SPLIT.split(a) if t]
    if any(t in BOT_TOKENS for t in tokens):
        return 0
    # e.g. duyetbot, worktrunkbot (but not short names like "abbot")
    if any(t.endswith("bot") and len(t) > 6 for t in tokens):
        return 0
    return 1


# --------------------------------------------------------------------------------------
# Commit labelling: human_commit = human author AND not agent-signed AND not a sync commit
# --------------------------------------------------------------------------------------
# (1) Agent signature in the message. Claude Code (and some other agents) commit under the
#     user's own GitHub identity, so the author login looks human; the trailer gives it away.
AGENT_SIGNATURE = re.compile(
    r"co-authored-by:[^\n]*(?:claude|copilot|cursor|codex|devin|openai|anthropic)"
    r"|generated with \[?claude code", re.IGNORECASE)
# (2) Branch-sync commits: they only bring the PR branch up to date and are not work on
#     the PR. Merge commits ("Merge branch 'main' into ...", GitHub's "Update branch",
#     "merge: resolve conflicts with main") and commits pulled in from other PRs, whose
#     subject ends in "(#N)" for a PR number N other than this PR's.
#     Web-editor commits (committer "web-flow") are NOT excluded wholesale: besides
#     "Update branch" merges they include "Apply suggestions from code review" and direct
#     file edits, which are real human interventions.
MERGE_SUBJECT = re.compile(r"^\s*merge\b", re.IGNORECASE)
OTHER_PR_SUBJECT = re.compile(r"\(#(\d+)\)\s*$")


def label_commits(commits: pd.DataFrame) -> pd.DataFrame:
    """Add agent_signed, sync_commit and human_commit columns.

    Needs columns pr_id, sha, author. Messages come from data/pr_commits.parquet and PR
    numbers from data/pull_request.parquet.
    """
    msgs = (pd.read_parquet(DATA / "pr_commits.parquet", columns=["pr_id", "sha", "message"])
            .drop_duplicates(["pr_id", "sha"]))
    numbers = (pd.read_parquet(DATA / "pull_request.parquet", columns=["id", "number"])
               .drop_duplicates("id").set_index("id")["number"])
    out = commits.drop(columns=["agent_signed", "sync_commit", "by_opener", "human_commit"],
                       errors="ignore")
    msg = out.merge(msgs, on=["pr_id", "sha"], how="left")["message"].fillna("").astype(str)
    msg.index = out.index
    subject = msg.str.split("\n", n=1).str[0]

    other_pr = pd.to_numeric(subject.str.extract(OTHER_PR_SUBJECT)[0], errors="coerce")
    own_number = out["pr_id"].map(numbers)
    out["agent_signed"] = msg.str.contains(AGENT_SIGNATURE).astype(int)
    out["sync_commit"] = (subject.str.contains(MERGE_SUBJECT)
                          | (other_pr.notna() & (other_pr != own_number))).astype(int)
    out["human_commit"] = ((out["author"].map(is_human_author) == 1)
                           & (out["agent_signed"] == 0)
                           & (out["sync_commit"] == 0)).astype(int)
    print(f"  agent-signed commits: {out['agent_signed'].sum():,}")
    print(f"  sync commits:         {out['sync_commit'].sum():,}")
    print(f"  human commits:        {out['human_commit'].sum():,}")
    return out


COMMIT_COLUMNS = ["pr_id", "sha", "author", "committer", "additions", "deletions",
                  "files_changed", "file_types", "agent_signed", "sync_commit", "human_commit"]


def relabel_commits():
    """Recompute commit labels in the existing commits CSV (no Hub download, no PR rebuild)."""
    print("Relabelling commits")
    commits = pd.read_csv(OUT_COMMITS)
    commits = label_commits(commits)
    commits[COMMIT_COLUMNS].to_csv(OUT_COMMITS, index=False)
    print(f"  saved {len(commits):,} -> {OUT_COMMITS}\n")


def file_type(filename: str) -> str:
    name = filename.rsplit("/", 1)[-1]
    if "." not in name.strip("."):
        return name.lower()            # e.g. Dockerfile, Makefile, LICENSE
    return "." + name.rsplit(".", 1)[-1].lower()


# --------------------------------------------------------------------------------------
# 1. PRs
# --------------------------------------------------------------------------------------
def build_prs() -> pd.DataFrame:
    print("PRs")
    cols = ["id", "title", "body", "created_at", "closed_at", "merged_at",
            "state", "agent", "repo_id", "repo_url", "html_url"]
    df = step("loaded", pd.read_parquet(DATA / "pull_request.parquet", columns=cols))
    df = step("agent filter", df[df["agent"].isin(AGENTS)])
    df = step("closed only", df[df["state"] == "closed"])
    df = step("de-duplicated", df.drop_duplicates("id").drop_duplicates("html_url"))

    repos = pd.read_parquet(DATA / "repository.parquet", columns=["url", "language"])
    repos = repos.drop_duplicates("url")
    df = df.merge(repos.rename(columns={"url": "repo_url", "language": "programming_language"}),
                  on="repo_url", how="left")

    df = df.rename(columns={"id": "pr_id", "body": "description"})
    df["merged"] = df["merged_at"].notna()   # merged_at is empty for closed-unmerged PRs
    df = step("no missing info",
              drop_blank(df, ["pr_id", "title", "description", "created_at", "closed_at",
                              "agent", "programming_language"]))

    print("  detecting language (this takes a while)...")
    df["text_language"] = detect_english(df)
    print(df["text_language"].value_counts().head(10).to_string())
    df = step("English only", df[df["text_language"] == "ENGLISH"])

    tt = df["title"].map(classify_task)
    df["task_type"] = tt.str[0]
    df["task_type_source"] = tt.str[1]
    print(df["task_type"].value_counts().to_string())

    out = df[["pr_id", "title", "description", "created_at", "closed_at", "merged_at",
              "merged", "agent", "task_type", "task_type_source", "programming_language",
              "repo_id", "repo_url"]]
    out.to_csv(OUT_PRS, index=False)
    print(f"  saved {len(out):,} -> {OUT_PRS}\n")
    return out


# --------------------------------------------------------------------------------------
# 2. Commits
# --------------------------------------------------------------------------------------
def build_commits(pr_ids: pa.Array) -> pd.DataFrame:
    print("Commits")
    details = stream_from_hub(
        "pr_commit_details",
        ["sha", "pr_id", "author", "commit_stats_additions", "commit_stats_deletions",
         "filename"],
        pr_ids,
    )
    # NOTE: AIDev has no commit dates. pr_timeline "committed" events exist but their
    # created_at is always empty, and pr_commits / pr_commit_details carry no date column.
    # Commit timestamps would have to be fetched from the GitHub API.

    details = details.dropna(subset=["filename"])
    details["file_type"] = details["filename"].map(file_type)
    commits = (details.groupby(["pr_id", "sha"], as_index=False)
               .agg(author=("author", "first"),
                    additions=("commit_stats_additions", "first"),
                    deletions=("commit_stats_deletions", "first"),
                    files_changed=("filename", "nunique"),
                    file_types=("file_type", lambda s: ";".join(sorted(set(s))))))
    step("commits from details", commits)

    # Committer comes from the local pr_commits table (same pr_id + sha keys).
    committers = (pd.read_parquet(DATA / "pr_commits.parquet", columns=["pr_id", "sha", "committer"])
                  .drop_duplicates(["pr_id", "sha"]))
    commits = commits.merge(committers, on=["pr_id", "sha"], how="left")
    print(f"  commits with no committer: {commits['committer'].isna().sum():,}")

    commits = step("de-duplicated", commits.drop_duplicates(["pr_id", "sha"]))
    commits = step("no missing info",
                   drop_blank(commits, ["pr_id", "sha", "author", "committer",
                                        "additions", "deletions", "file_types"]))
    commits[["additions", "deletions"]] = commits[["additions", "deletions"]].astype("int64")
    commits = label_commits(commits)

    out = commits[COMMIT_COLUMNS]
    out.to_csv(OUT_COMMITS, index=False)
    print(f"  saved {len(out):,} -> {OUT_COMMITS}\n")
    return out


# --------------------------------------------------------------------------------------
# 3. Reviews
# --------------------------------------------------------------------------------------
def build_reviews(pr_ids: set) -> pd.DataFrame:
    print("Reviews")
    rv = pd.read_parquet(DATA / "pr_reviews.parquet",
                         columns=["id", "pr_id", "user", "user_type", "state", "submitted_at"])
    rv = step("loaded", rv)
    rv = step("for filtered PRs", rv[rv["pr_id"].isin(pr_ids)])
    rv = step("de-duplicated", rv.drop_duplicates("id"))
    # Bots: GitHub account type "Bot", or a login ending in [bot] / -bot / _bot
    # (some bot accounts are registered as regular users, e.g. worktrunk-bot).
    is_bot = (rv["user_type"].eq("Bot")
              | rv["user"].str.contains(r"(?:\[bot\]|[-_]bot)$", case=False, na=False))
    rv = step("human reviewers only", rv[~is_bot])
    rv = rv.rename(columns={"id": "review_id", "user": "reviewer",
                            "user_type": "reviewer_type", "state": "review_state"})
    rv = step("no missing info",
              drop_blank(rv, ["review_id", "pr_id", "reviewer", "review_state", "submitted_at"]))
    print(rv["review_state"].value_counts().to_string())

    out = rv[["review_id", "pr_id", "reviewer", "reviewer_type", "review_state", "submitted_at"]]
    out.to_csv(OUT_REVIEWS, index=False)
    print(f"  saved {len(out):,} -> {OUT_REVIEWS}\n")
    return out


if __name__ == "__main__":
    import sys

    if "--relabel-commits" in sys.argv:
        relabel_commits()
        sys.exit()

    prs = build_prs()
    commits = build_commits(pa.array(prs["pr_id"].unique(), type=pa.int64()))

    # Keep only PRs that have at least one commit record.
    print("PRs with commits")
    prs = step("PRs with >= 1 commit", prs[prs["pr_id"].isin(commits["pr_id"])])
    prs.to_csv(OUT_PRS, index=False)
    print(f"  saved {len(prs):,} -> {OUT_PRS}\n")

    build_reviews(set(prs["pr_id"]))
