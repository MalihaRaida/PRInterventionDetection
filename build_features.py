
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "pr_features.csv"
TARGETS = ROOT / "pr_targets.csv"


def initial_commit_features(pr_ids: set) -> pd.DataFrame:
    commits = pd.read_csv(ROOT / "filtered_agentic_prs_commits.csv",
                          usecols=["pr_id", "sha", "author", "additions", "deletions",
                                   "sync_commit", "human_commit"])
    # Branch-sync commits (merges from the base branch, commits pulled in from other PRs)
    # are neither agent work nor a human intervention: leave them out entirely.
    commits = commits[commits["sync_commit"] == 0]

    order = pd.read_parquet(DATA / "pr_commits.parquet", columns=["pr_id", "sha"])
    order = order[order["pr_id"].isin(pr_ids)].drop_duplicates(["pr_id", "sha"])
    order["pos"] = order.groupby("pr_id").cumcount()
    commits = commits.merge(order, on=["pr_id", "sha"], how="left")

    # human_commit already excludes agent-signed and sync commits (filter_prs.label_commits).
    openers = (pd.read_parquet(DATA / "pull_request.parquet", columns=["id", "user"])
               .drop_duplicates("id").set_index("id")["user"])
    by_opener = (commits["author"].str.lower()
                 == commits["pr_id"].map(openers).str.lower()).fillna(False)
    commits["other_human"] = ((commits["human_commit"] == 1) & ~by_opener).astype(int)
    missing = commits["pos"].isna().sum()
    if missing:
        print(f"  commits without an order position (put last): {missing:,}")
        commits["pos"] = commits["pos"].fillna(10**9)
    commits = commits.sort_values(["pr_id", "pos"], kind="stable")

    # Leading run of agent commits: no other-human commit at or before this position.
    seen_human = commits.groupby("pr_id")["other_human"].cummax()
    initial = commits[seen_human == 0]

    feats = initial.groupby("pr_id").agg(initial_agent_commits=("sha", "nunique"),
                                         initial_additions=("additions", "sum"),
                                         initial_deletions=("deletions", "sum"))

    details = pd.read_parquet(DATA / "derived" / "pr_commit_details_slim.parquet",
                              columns=["pr_id", "sha", "filename"])
    details = details.dropna(subset=["filename"])
    details = details.merge(initial[["pr_id", "sha"]], on=["pr_id", "sha"], how="inner")
    feats["initial_files_changed"] = details.groupby("pr_id")["filename"].nunique()
    return feats


def main():
    prs = pd.read_csv(ROOT / "filtered_agentic_prs.csv",
                      usecols=["pr_id", "title", "description", "created_at", "agent",
                               "task_type", "programming_language", "repo_id"])
    print(f"PRs: {len(prs):,}")

    feats = initial_commit_features(set(prs["pr_id"]))
    repos = pd.read_csv(ROOT / "filtered_agentic_prs_repos.csv",
                        usecols=["repo_id", "repo_size", "contributor_count"])

    df = prs.merge(feats, left_on="pr_id", right_index=True, how="left")
    df = df.merge(repos, on="repo_id", how="left")

    count_cols = ["initial_agent_commits", "initial_files_changed",
                  "initial_additions", "initial_deletions"]
    df[count_cols] = df[count_cols].fillna(0).astype("int64")
    df["initial_code_changes"] = df["initial_additions"] + df["initial_deletions"]
    df["repo_size"] = df["repo_size"].astype("Int64")
    df["contributor_count"] = df["contributor_count"].astype("Int64")

    df["pr_title"] = df["title"].fillna("").astype(str)
    df["pr_description"] = df["description"].fillna("").astype(str)
    df["title_length"] = df["pr_title"].str.len()
    df["description_length"] = df["pr_description"].str.len()
    created = pd.to_datetime(df["created_at"], utc=True)
    df["creation_time"] = ((created - pd.Timestamp("1970-01-01", tz="UTC"))
                           // pd.Timedelta(seconds=1)).astype("int64")

    out = df.rename(columns={"agent": "agent_name"})[[
        "pr_id", "agent_name",
        "initial_agent_commits", "initial_files_changed", "initial_additions",
        "initial_deletions", "initial_code_changes",
        "task_type", "programming_language",
        "repo_size", "contributor_count",
        "pr_title", "pr_description", "title_length", "description_length",
        "creation_time",
    ]]

    # Drop PRs with any missing feature (NaN, or blank text), report per column.
    missing = out.isna()
    for c in ["agent_name", "task_type", "programming_language", "pr_title", "pr_description"]:
        missing[c] |= out[c].astype(str).str.strip().eq("")
    print("rows missing each feature:")
    print(missing.sum()[missing.sum() > 0].to_string())
    out = out[~missing.any(axis=1)].copy()
    out[["repo_size", "contributor_count"]] = out[["repo_size", "contributor_count"]].astype("int64")
    print(f"PRs with all features: {len(out):,}")

    out.to_csv(OUT, index=False)
    print(f"saved {len(out):,} rows -> {OUT}")

    # Keep pr_targets.csv to the same PRs (run after build_targets.py).
    targets = pd.read_csv(TARGETS)
    before = len(targets)
    targets = targets[targets["PR ID"].isin(set(out["pr_id"]))]
    targets.to_csv(TARGETS, index=False)
    print(f"pr_targets.csv: {before:,} -> {len(targets):,} rows")
    print(out.drop(columns=["pr_title", "pr_description"]).describe(include="all").T.to_string())
    print("\nshare of PRs with 0 initial agent commits, by agent:")
    print((out["initial_agent_commits"] == 0).groupby(out["agent_name"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
