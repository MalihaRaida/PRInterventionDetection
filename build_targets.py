
import re
from pathlib import Path

import pandas as pd

from filter_prs import is_human_author

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUT = ROOT / "pr_targets.csv"

QUALIFYING_STATES = {"APPROVED", "CHANGES_REQUESTED"}

# Comment text that carries no review content on its own.
TRIVIAL = re.compile(
    r"^(lgtm|looks good( to me)?|\+1|ok(ay)?|thanks?( you)?|thx|ty|nice|great|done|"
    r"ship it|approved?|:\+1:|:shipit:|👍|🚀|🎉)[\s!.]*$",
    re.IGNORECASE,
)
MIN_CHARS = 10


def is_substantive(text: str) -> bool:
    t = re.sub(r"\s+", " ", str(text)).strip()
    return len(t) >= MIN_CHARS and not TRIVIAL.match(t)


def review_text(review_ids: set) -> pd.Series:
    """Review body + all inline comment bodies, keyed by review id."""
    rb = pd.read_parquet(DATA / "pr_reviews.parquet", columns=["id", "body"])
    rb = rb[rb["id"].isin(review_ids)].drop_duplicates("id")
    cm = pd.read_parquet(DATA / "pr_review_comments.parquet",
                         columns=["pull_request_review_id", "body"])
    cm = cm[cm["pull_request_review_id"].isin(review_ids)]
    cm = cm.groupby("pull_request_review_id")["body"].agg(
        lambda s: "\n".join(s.fillna("").astype(str)))
    text = rb.set_index("id")["body"].fillna("").astype(str)
    return text.add("\n" + cm.reindex(text.index).fillna(""), fill_value="")


def main():
    prs = pd.read_csv(ROOT / "filtered_agentic_prs.csv",
                      usecols=["pr_id", "created_at", "closed_at", "merged_at", "merged"])
    for c in ["created_at", "closed_at", "merged_at"]:
        prs[c] = pd.to_datetime(prs[c], utc=True)
    print(f"PRs: {len(prs):,}")

    # ---- human commits --------------------------------------------------------------
    commits = pd.read_csv(ROOT / "filtered_agentic_prs_commits.csv",
                          usecols=["pr_id", "sha", "human_commit"])
    human_commits = commits[commits["human_commit"] == 1].groupby("pr_id")["sha"].nunique()

    # ---- human reviews --------------------------------------------------------------
    rv = pd.read_csv(ROOT / "filtered_agentic_prs_reviews.csv")
    rv["submitted_at"] = pd.to_datetime(rv["submitted_at"], utc=True)
    rv = rv[(rv["reviewer_type"] == "User") & (rv["reviewer"].map(is_human_author) == 1)]

    rv = rv.merge(prs[["pr_id", "created_at", "closed_at"]], on="pr_id", how="inner")
    rv = rv[(rv["submitted_at"] > rv["created_at"]) & (rv["submitted_at"] <= rv["closed_at"])]

    commented = rv["review_state"] == "COMMENTED"
    text = review_text(set(rv.loc[commented, "review_id"]))
    substantive_ids = set(text[text.map(is_substantive)].index)
    qualifies = rv["review_state"].isin(QUALIFYING_STATES) | (
        commented & rv["review_id"].isin(substantive_ids))
    rv = rv[qualifies]
    print("qualifying human reviews by state:")
    print(rv["review_state"].value_counts().to_string())
    human_reviews = rv.groupby("pr_id")["review_id"].nunique()

    # ---- assemble -------------------------------------------------------------------
    out = pd.DataFrame({"PR ID": prs["pr_id"]})
    out["Human commits"] = prs["pr_id"].map(human_commits).fillna(0).astype(int)
    out["Human reviews"] = prs["pr_id"].map(human_reviews).fillna(0).astype(int)
    out["Intervention"] = ((out["Human commits"] > 0) | (out["Human reviews"] > 0)).astype(int)
    out["Outcome"] = prs["merged"].astype(bool).astype(int)
    out["Resolution time(hour)"] = (
        (prs["closed_at"] - prs["created_at"]).dt.total_seconds() / 3600).round(4)

    out.to_csv(OUT, index=False)
    print(f"\nsaved {len(out):,} rows -> {OUT}")
    print(out.describe().T.to_string())
    print("\nIntervention x Outcome:")
    print(pd.crosstab(out["Intervention"], out["Outcome"], margins=True).to_string())


if __name__ == "__main__":
    main()
