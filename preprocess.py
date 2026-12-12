
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "data" / "derived" / "encoded"

N_FOLDS = 5
MAX_LANGUAGES = 30

CATEGORICAL = ["agent_name", "task_type", "programming_language"]
LOG_NUMERIC = [
    "initial_agent_commits", "initial_files_changed", "initial_additions",
    "initial_deletions", "initial_code_changes", "repo_size", "contributor_count",
    "description_length",
]
NUMERIC = ["title_length", "creation_time"]
TARGETS = ["Intervention", "Outcome", "Resolution time(hour)"]


def build_preprocessor() -> ColumnTransformer:
    onehot = lambda **kw: OneHotEncoder(handle_unknown="infrequent_if_exist",
                                        sparse_output=False, dtype=np.float32, **kw)
    pre = ColumnTransformer(
        [
            ("agent", onehot(), ["agent_name"]),
            ("task", onehot(), ["task_type"]),
            ("lang", onehot(max_categories=MAX_LANGUAGES + 1), ["programming_language"]),
            ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                  StandardScaler()), LOG_NUMERIC),
            ("num", StandardScaler(), NUMERIC),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return pre.set_output(transform="pandas")


@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    feats = pd.read_csv(ROOT / "pr_features.csv",
                        usecols=["pr_id", *CATEGORICAL, *LOG_NUMERIC, *NUMERIC])
    targets = pd.read_csv(ROOT / "pr_targets.csv").rename(columns={"PR ID": "pr_id"})
    splits = pd.read_csv(ROOT / "pr_splits.csv", usecols=["pr_id", "split", "fold"])
    df = feats.merge(targets, on="pr_id", validate="1:1").merge(splits, on="pr_id",
                                                                validate="1:1")
    assert len(df) == len(feats), "pr_features / pr_targets / pr_splits PR sets differ"
    df[LOG_NUMERIC + NUMERIC] = df[LOG_NUMERIC + NUMERIC].astype("float64")
    return df[df["split"] != "excluded"].set_index("pr_id")


def get_split(k: int | None):
    """Return X_train, X_holdout, y_train, y_holdout, fitted preprocessor.

    k in 0..N_FOLDS-1: CV round k (holdout = fold k, train = the other trainval folds).
    k is None:         final split (train = all trainval, holdout = test).
    """
    df = load_dataset()
    if k is None:
        train_mask, ho_mask = df["split"] == "trainval", df["split"] == "test"
    else:
        if not 0 <= k < N_FOLDS:
            raise ValueError(f"fold must be in 0..{N_FOLDS - 1} or None")
        train_mask = (df["split"] == "trainval") & (df["fold"] != k)
        ho_mask = df["fold"] == k
    train, ho = df[train_mask], df[ho_mask]

    pre = build_preprocessor()
    X_train = pre.fit_transform(train).astype(np.float32)
    X_ho = pre.transform(ho).astype(np.float32)
    return X_train, X_ho, train[TARGETS], ho[TARGETS], pre


def _check(name: str, X_train: pd.DataFrame, X_ho: pd.DataFrame) -> None:
    assert not X_train.isna().any().any() and not X_ho.isna().any().any(), f"{name}: NaN"
    scaled = [c for c in X_train.columns if c.startswith(("log__", "num__"))]
    mu, sd = X_train[scaled].mean(), X_train[scaled].std(ddof=0)
    assert np.allclose(mu, 0, atol=1e-3) and np.allclose(sd, 1, atol=1e-3), \
        f"{name}: train not standardized"
    onehot = X_train.columns.difference(scaled)
    for block in ("agent__", "task__", "lang__"):
        cols = [c for c in onehot if c.startswith(block)]
        assert (X_ho[cols].sum(axis=1) == 1).all(), f"{name}: {block} not one-hot"
    ho_mu = X_ho[scaled].mean().abs().max()
    print(f"  {name:6s} train={len(X_train):6d} holdout={len(X_ho):6d} "
          f"features={X_train.shape[1]}  max |holdout mean| of scaled cols={ho_mu:.3f}")


def main() -> None:
    print("Fitting and checking each split:")
    for k in range(N_FOLDS):
        X_tr, X_ho, *_ = get_split(k)
        _check(f"fold{k}", X_tr, X_ho)
    X_tr, X_te, y_tr, y_te, pre = get_split(None)
    _check("test", X_tr, X_te)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_tr.join(y_tr).reset_index().to_parquet(OUT_DIR / "trainval.parquet", index=False)
    X_te.join(y_te).reset_index().to_parquet(OUT_DIR / "test.parquet", index=False)
    print(f"\nWrote {OUT_DIR.relative_to(ROOT)}/trainval.parquet and test.parquet")
    print(f"{X_tr.shape[1]} features:")
    for name, cols in pd.Series(X_tr.columns).groupby(
            pd.Series(X_tr.columns).str.split("__").str[0], sort=False):
        print(f"  {name:6s} ({len(cols):2d}) " + ", ".join(c.split("__", 1)[1] for c in cols))


if __name__ == "__main__":
    main()
