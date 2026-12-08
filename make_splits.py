
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "pr_splits.csv"

SEED = 42
N_FOLDS = 5
TEST_FRAC = 0.20
MAX_PRS_PER_REPO = 1000
STRATA = ["agent_name", "Intervention", "Outcome"]


def load() -> pd.DataFrame:
    feats = pd.read_csv(ROOT / "pr_features.csv", usecols=["pr_id", "agent_name"])
    targets = pd.read_csv(ROOT / "pr_targets.csv", usecols=["PR ID", "Intervention", "Outcome"])
    targets = targets.rename(columns={"PR ID": "pr_id"})
    repos = pd.read_csv(ROOT / "filtered_agentic_prs.csv", usecols=["pr_id", "repo_id"])
    df = feats.merge(targets, on="pr_id", how="inner").merge(repos, on="pr_id", how="left")
    assert len(df) == len(feats) == len(targets), "features/targets PR sets differ"
    assert df["repo_id"].notna().all(), "PR without repo_id"
    assert not df["pr_id"].duplicated().any()
    return df


def cap_per_repo(df: pd.DataFrame, cap: int, seed: int) -> pd.Series:
    """Boolean mask keeping at most `cap` randomly chosen PRs per repo."""
    rank = (df.sample(frac=1, random_state=seed)
              .groupby("repo_id").cumcount()
              .reindex(df.index))
    return rank < cap


def assign_buckets(df: pd.DataFrame, target_fracs: np.ndarray, seed: int) -> pd.Series:
    """Greedy stratified group assignment. Returns repo_id -> bucket index."""
    stratum = df[STRATA].astype(str).agg("|".join, axis=1)
    counts = pd.crosstab(df["repo_id"], stratum)          # repos x strata
    repo_ids = counts.index.to_numpy()
    X = counts.to_numpy(dtype=float)
    sizes = X.sum(axis=1)

    # Big repos first (they constrain the solution most), small ones in random order so
    # ties don't follow repo_id order.
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(sizes)), -sizes))

    n_buckets = len(target_fracs)
    # Scale so that a perfectly balanced bucket has value 1 in every stratum (and in the
    # size column) once all repos are placed; small strata then weigh as much as big ones.
    X = np.hstack([X, sizes[:, None]])
    X = X / X.sum(axis=0)
    w = 1 / target_fracs[:, None]

    fill = np.zeros((n_buckets, X.shape[1]))             # scaled counts per bucket x stratum
    bucket = np.empty(len(repo_ids), dtype=int)
    for i in order:
        # Cost of each candidate: spread across buckets of (fill / target) per stratum.
        cand = np.repeat(fill[None], n_buckets, axis=0)  # candidate x bucket x stratum
        cand[np.arange(n_buckets), np.arange(n_buckets)] += X[i]
        cost = (cand * w).std(axis=1).sum(axis=1)
        best = int(np.argmin(cost))
        fill[best] += X[i]
        bucket[i] = best
    return pd.Series(bucket, index=repo_ids)


def main() -> None:
    df = load()
    keep = cap_per_repo(df, MAX_PRS_PER_REPO, SEED)
    # bucket 0 = test, buckets 1..N_FOLDS = CV folds 0..N_FOLDS-1
    target_fracs = np.array([TEST_FRAC] + [(1 - TEST_FRAC) / N_FOLDS] * N_FOLDS)
    repo_bucket = assign_buckets(df[keep], target_fracs, SEED)

    b = df["repo_id"].map(repo_bucket)
    out = pd.DataFrame({
        "pr_id": df["pr_id"],
        "repo_id": df["repo_id"],
        "split": np.select([~keep, b == 0], ["excluded", "test"], "trainval"),
        "fold": np.select([~keep, b == 0], [-2, -1], b - 1),
    })
    out.to_csv(OUT, index=False)

    # Report
    kept = out[keep]
    assert kept.groupby("repo_id")["fold"].nunique().max() == 1, "repo leaks across buckets"
    assert kept.groupby("repo_id").size().max() <= MAX_PRS_PER_REPO
    print(f"Capped {(df.loc[~keep, 'repo_id'].nunique())} repos at {MAX_PRS_PER_REPO} PRs: "
          f"excluded {(~keep).sum()} of {len(df)} PRs")
    df = df[keep].copy()
    b = b[keep]
    df["bucket"] = np.where(b == 0, "test", "fold" + (b - 1).astype(str))
    summary = df.groupby("bucket").agg(
        prs=("pr_id", "size"),
        repos=("repo_id", "nunique"),
        intervention=("Intervention", "mean"),
        merged=("Outcome", "mean"),
    )
    summary.insert(1, "pr_frac", summary["prs"] / len(df))
    print(f"Wrote {OUT.name}: {len(df)} PRs kept, {df['repo_id'].nunique()} repos")
    print(summary.round(3).to_string())
    print("\nAgent share per bucket:")
    print(pd.crosstab(df["bucket"], df["agent_name"], normalize="index").round(3).to_string())
    print(f"\nOverall: intervention={df['Intervention'].mean():.3f} "
          f"merged={df['Outcome'].mean():.3f}")


if __name__ == "__main__":
    main()
