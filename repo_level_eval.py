
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from mtl_model import RESULTS, SEEDS

ROOT = RESULTS.parent
MODELS = {"single_task": "Single-Task NN", "full_mtl": "Full MTL"}
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
TEAM_ORDER = ["Small", "Medium", "Large"]
SIZE_ORDER = ["Q1", "Q2", "Q3", "Q4"]
N_BOOT = 1000
RNG_SEED = 0


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    two = len(np.unique(y)) == 2
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load() -> tuple[pd.DataFrame, dict]:
    """Test PRs with repo groups + one prob column per model x seed."""
    splits = pd.read_csv(ROOT / "pr_splits.csv")
    feats = pd.read_csv(ROOT / "pr_features.csv", usecols=["pr_id", "repo_size", "contributor_count"])
    d = splits.merge(feats, on="pr_id", how="left")
    # both are per-repository values; check they are constant within a repository
    assert (d.groupby("repo_id")[["repo_size", "contributor_count"]].nunique(dropna=False) <= 1).all().all()

    # 4.2 quartiles on unique TRAINING repositories
    train_repos = d[d["split"] == "trainval"].drop_duplicates("repo_id")
    sizes = train_repos["repo_size"].dropna()
    q = {f"p{k}": float(np.percentile(sizes, k)) for k in (25, 50, 75)}
    q["n_train_repos"] = int(len(sizes))
    (RESULTS / "repo_codebase_quartiles.json").write_text(json.dumps(q, indent=2))

    test = d[d["split"] == "test"][["pr_id", "repo_id", "repo_size", "contributor_count"]].copy()
    assert test[["repo_size", "contributor_count"]].notna().all().all()
    test["size_group"] = pd.cut(test["repo_size"], [-np.inf, q["p25"], q["p50"], q["p75"], np.inf],
                                labels=SIZE_ORDER).astype(str)

    # 4.1 team size (fixed classes)
    n = test["contributor_count"]
    test["team_group"] = np.select([n <= 5, n <= 15], ["Small", "Medium"], "Large")

    for m in MODELS:
        for s in SEEDS:
            p = pd.read_csv(RESULTS / "predictions" / f"{m}__none__{s}.csv")
            test = test.merge(p[["pr_id", "y", "prob"]].rename(columns={"prob": f"p_{m}_{s}",
                                                                         "y": "y_chk"}),
                              on="pr_id", how="left")
            if "y" not in test:
                test["y"] = test["y_chk"]
            assert (test["y"] == test["y_chk"]).all() and test[f"p_{m}_{s}"].notna().all()
            test = test.drop(columns="y_chk")
    return test, q


# --------------------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------------------
def seed_scores(d: pd.DataFrame, model: str) -> pd.DataFrame:
    y = d["y"].to_numpy()
    return pd.DataFrame([metrics(y, d[f"p_{model}_{s}"].to_numpy()) for s in SEEDS])


def cluster_boot(d: pd.DataFrame, model: str, rng, n_boot=N_BOOT) -> np.ndarray:
    """(n_boot, n_metrics) seed-averaged metrics on repository-resampled data."""
    y = d["y"].to_numpy()
    probs = np.stack([d[f"p_{model}_{s}"].to_numpy() for s in SEEDS])
    codes, uniq = pd.factorize(d["repo_id"])
    idx_by_repo = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    out = np.empty((n_boot, len(METRICS)))
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([idx_by_repo[k] for k in pick])
        out[b] = np.nanmean([list(metrics(y[i], pr[i]).values()) for pr in probs], axis=0)
    return out


def group_table(test: pd.DataFrame, col: str, order: list[str], extra=None) -> tuple[pd.DataFrame, dict]:
    rows, boots = [], {}
    for model, label in MODELS.items():
        rng = np.random.default_rng(RNG_SEED)
        for g in ["All", *order]:
            d = test if g == "All" else test[test[col] == g]
            if d.empty:
                continue
            sc = seed_scores(d, model)
            bt = cluster_boot(d, model, rng)
            boots[(model, g)] = bt
            rate = d["y"].mean()
            row = {"Model": label, "Group": g, "Repositories": d["repo_id"].nunique(),
                   "Test PRs": len(d), "Intervention rate": round(rate, 4),
                   "F1 all-positive": round(2 * rate / (1 + rate), 4)}
            if extra is not None:
                row.update(extra.get(g, {}))
            for j, (k, name) in enumerate(METRICS.items()):
                lo, hi = np.nanpercentile(bt[:, j], [2.5, 97.5])
                row[name] = f"{sc[k].mean():.3f} ± {sc[k].std():.3f}"
                row[f"{name} 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
                row[f"{k}_mean"] = sc[k].mean()
                row[f"{k}_std"] = sc[k].std()
            rows.append(row)
    return pd.DataFrame(rows), boots


def differences(boots: dict, tables: dict[str, tuple[pd.DataFrame, list[str]]]) -> pd.DataFrame:
    """Group − reference group (first in order), repository-clustered bootstrap CI.
    Groups are disjoint sets of repositories, so independent resamples are valid."""
    rows = []
    for dim, (tab, order) in tables.items():
        for model, label in MODELS.items():
            ref = order[0]
            for g in order[1:]:
                if (model, g) not in boots[dim] or (model, ref) not in boots[dim]:
                    continue
                diff = boots[dim][(model, g)] - boots[dim][(model, ref)]
                for j, (k, name) in enumerate(METRICS.items()):
                    pt = (tab.loc[(tab.Model == label) & (tab.Group == g), f"{k}_mean"].iloc[0]
                          - tab.loc[(tab.Model == label) & (tab.Group == ref), f"{k}_mean"].iloc[0])
                    lo, hi = np.nanpercentile(diff[:, j], [2.5, 97.5])
                    rows.append({"Dimension": dim, "Model": label, "Comparison": f"{g} - {ref}",
                                 "Metric": name, "Difference": round(pt, 4),
                                 "CI low": round(lo, 4), "CI high": round(hi, 4),
                                 "CI excludes 0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------------------
def figure(team: pd.DataFrame, size: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import visualize as V

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r, (tab, order, dim) in enumerate([(team, TEAM_ORDER, "Team size (contributors)"),
                                           (size, SIZE_ORDER, "Codebase size (training-set quartiles)")]):
        rates = tab[tab.Model == MODELS["single_task"]].set_index("Group")
        ticks = [f"{g}\n{rates.loc[g, 'Test PRs']:,} PRs · {rates.loc[g, 'Intervention rate']:.0%} int."
                 for g in order]
        for c, k in enumerate(["f1", "roc_auc"]):
            ax = axes[r, c]
            x = np.arange(len(order))
            for i, (m, color) in enumerate([("single_task", V.BLUE), ("full_mtl", V.ORANGE)]):
                g = tab[tab.Model == MODELS[m]].set_index("Group").reindex(order)
                bars = ax.bar(x + (i - 0.5) * 0.4, g[f"{k}_mean"], 0.37, yerr=g[f"{k}_std"],
                              color=color, label=MODELS[m], capsize=2, error_kw={"lw": 0.8})
                for b, v in zip(bars, g[f"{k}_mean"]):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center",
                            va="bottom", fontsize=8, color=V.TEXT)
            ax.set_xticks(x, ticks, fontsize=8)
            ax.set_ylim(0.4 if k == "roc_auc" else 0, 1.05)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel("ROC-AUC" if k == "roc_auc" else "F1")
            ax.set_title(f"{dim}: {'ROC-AUC' if k == 'roc_auc' else 'F1'}", fontsize=10)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncols=2, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    V.save(fig, "15_repo_level_performance.png")


def show(tab: pd.DataFrame, extra_cols=()) -> str:
    cols = ["Model", "Group", *extra_cols, "Repositories", "Test PRs", "Intervention rate",
            "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    return tab[cols].to_string(index=False)


def main():
    test, q = load()
    print(f"Codebase quartiles from {q['n_train_repos']:,} unique training repos (KB): "
          f"p25={q['p25']:,.0f}  p50={q['p50']:,.0f}  p75={q['p75']:,.0f}")

    bounds = {"Q1": f"<= {q['p25']:,.0f}", "Q2": f"{q['p25']:,.0f}-{q['p50']:,.0f}",
              "Q3": f"{q['p50']:,.0f}-{q['p75']:,.0f}", "Q4": f"> {q['p75']:,.0f}"}
    team, team_boots = group_table(test, "team_group", TEAM_ORDER,
                                   extra={"Small": {"Contributors": "1-5"},
                                          "Medium": {"Contributors": "6-15"},
                                          "Large": {"Contributors": "16+"}})
    size, size_boots = group_table(test, "size_group", SIZE_ORDER,
                                   extra={g: {"Repo size (KB)": b} for g, b in bounds.items()})
    team.to_csv(RESULTS / "repo_team_size_performance.csv", index=False)
    size.to_csv(RESULTS / "repo_codebase_size_performance.csv", index=False)
    diff = differences({"team_size": team_boots, "codebase_size": size_boots},
                       {"team_size": (team, TEAM_ORDER), "codebase_size": (size, SIZE_ORDER)})
    diff.to_csv(RESULTS / "repo_group_differences.csv", index=False)

    print("\n4.1 Team size")
    print(show(team, ["Contributors"]))
    print("\n4.2 Codebase size")
    print(show(size, ["Repo size (KB)"]))
    print("\nDifferences vs reference group (repository-clustered bootstrap 95% CI)")
    print(diff[diff.Metric.isin(["F1", "ROC-AUC", "Accuracy"])].to_string(index=False))
    figure(team, size)


if __name__ == "__main__":
    main()
