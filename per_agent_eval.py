
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import mtl_model
from compare_single_vs_mtl import scores
from feature_ablation import GROUPS, LABELS, MODEL_LABELS, get_data as get_ablation_data
from mtl_model import INTERVENTION, RESULTS, VAL_FOLD, load_best, train_model
from preprocess import load_dataset

PRED_DIR = RESULTS / "predictions"
FEATURE_SETS = ["none", *GROUPS]
METRICS = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
N_BOOT = 1000
AGENTS_ORDER = ["Claude_Code", "Copilot", "OpenAI_Codex", "Cursor", "Devin"]


def pred_path(model: str, dropped: str, seed: int):
    return PRED_DIR / f"{model}__{dropped}__{seed}.csv"


# --------------------------------------------------------------------------------------
# Stage 1: regenerate and store test predictions (the only stage that trains)
# --------------------------------------------------------------------------------------
def predict(model: str, seeds: list[int], sets: list[str]) -> None:
    PRED_DIR.mkdir(exist_ok=True)
    cfg, weights = load_best()
    agents = load_dataset()["agent_name"]
    for dropped in sets:
        todo = [s for s in seeds if not pred_path(model, dropped, s).exists()]
        if not todo:
            continue
        # "none" uses the exact pipeline of compare_single_vs_mtl.py
        data = (mtl_model.get_data(VAL_FOLD, with_test=True) if dropped == "none"
                else get_ablation_data(GROUPS[dropped]))
        yt = data.y["test"]
        for seed in todo:
            t0 = time.time()
            net, info = train_model(model, weights[model], cfg, data, seed)
            p = net.predict(data.X["test"])["intervention"].numpy()
            out = pd.DataFrame({"pr_id": yt.index, "agent": agents.loc[yt.index].to_numpy(),
                                "y": yt[INTERVENTION].to_numpy(), "prob": p})
            out.to_csv(pred_path(model, dropped, seed), index=False)
            s = scores(out["y"].to_numpy(), p)
            print(f"{model:12s} -{dropped:15s} seed {seed:4d} epoch {info['best_epoch']:3d}: "
                  + "  ".join(f"{m} {v:.4f}" for m, v in s.items())
                  + f"  ({time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------------------------------
# Stage 2: analysis (reads stored predictions only)
# --------------------------------------------------------------------------------------
def load_preds() -> pd.DataFrame:
    frames = []
    for model in MODEL_LABELS:
        for dropped in FEATURE_SETS:
            for seed in mtl_model.SEEDS:
                f = pred_path(model, dropped, seed)
                if f.exists():
                    d = pd.read_csv(f)
                    d["model"], d["dropped"], d["seed"] = model, dropped, seed
                    frames.append(d)
    return pd.concat(frames, ignore_index=True)


def repro_check(preds: pd.DataFrame) -> pd.DataFrame:
    """Compare the regenerated aggregate metrics with what the original runs logged."""
    ref = pd.concat([
        pd.read_csv(RESULTS / "single_vs_mtl_runs.csv").assign(dropped="none"),
        pd.read_csv(RESULTS / "feature_ablation_runs.csv"),
    ])[["model", "dropped", "seed", "f1", "roc_auc", "pr_auc"]]
    rows = []
    for (m, g, s), d in preds.groupby(["model", "dropped", "seed"]):
        rows.append({"model": m, "dropped": g, "seed": s,
                     **{f"new_{k}": v for k, v in scores(d["y"].values, d["prob"].values).items()
                        if k in ("f1", "roc_auc", "pr_auc")}})
    chk = pd.DataFrame(rows).merge(ref, on=["model", "dropped", "seed"], how="left")
    chk["max_abs_diff"] = np.max(np.abs(chk[["new_f1", "new_roc_auc", "new_pr_auc"]].values
                                        - chk[["f1", "roc_auc", "pr_auc"]].values), axis=1)
    chk["reproduced"] = chk["max_abs_diff"] < 1e-6
    chk.to_csv(RESULTS / "per_agent_repro_check.csv", index=False)
    return chk


def per_group_scores(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per model x dropped x seed x agent (agent 'All' = whole test set)."""
    rows = []
    for (m, g, s), d in preds.groupby(["model", "dropped", "seed"]):
        for agent, da in [("All", d), *d.groupby("agent")]:
            rows.append({"model": m, "dropped": g, "seed": s, "agent": agent,
                         "n": len(da), "pos_rate": da["y"].mean(),
                         **scores(da["y"].values, da["prob"].values)})
    return pd.DataFrame(rows)


def fmt(x: pd.Series) -> str:
    return f"{x.mean():.4f} ± {x.std():.4f}"


def performance_table(sc: pd.DataFrame) -> pd.DataFrame:
    ref = sc[sc["dropped"] == "none"]
    out = []
    for (m, a), d in ref.groupby(["model", "agent"], sort=False):
        out.append({"Model": MODEL_LABELS[m], "Agent": a, "N": int(d["n"].iloc[0]),
                    "Intervention rate": round(d["pos_rate"].iloc[0], 4),
                    # F1 of predicting "intervention" for every PR of this agent
                    "F1 all-positive": round(2 * d["pos_rate"].iloc[0] / (1 + d["pos_rate"].iloc[0]), 4),
                    **{k.upper(): fmt(d[k]) for k in METRICS},
                    **{f"{k}_mean": d[k].mean() for k in METRICS}})
    t = pd.DataFrame(out)
    order = {a: i for i, a in enumerate(["All", *AGENTS_ORDER])}
    t = t.sort_values(["Model", "Agent"], key=lambda c: c.map(order) if c.name == "Agent"
                      else c.map({v: i for i, v in enumerate(MODEL_LABELS.values())}))
    t.to_csv(RESULTS / "per_agent_performance.csv", index=False)
    return t


def single_vs_mtl(preds: pd.DataFrame, sc: pd.DataFrame) -> pd.DataFrame:
    """MTL − Single-Task per agent. Seed-averaged difference; 95% CI from a paired
    bootstrap over test PRs (same resample applied to both models and all seeds)."""
    ref = preds[preds["dropped"] == "none"]
    wide = ref.pivot_table(index=["pr_id", "agent", "y"], columns=["model", "seed"],
                           values="prob").reset_index()
    rng = np.random.default_rng(0)
    out = []
    for agent in ["All", *AGENTS_ORDER]:
        d = wide if agent == "All" else wide[wide["agent"] == agent]
        y = d["y"].to_numpy()
        P = {k: d[k].to_numpy() for k in d.columns if isinstance(k, tuple) and k[0] in MODEL_LABELS}

        def diff(idx):
            res = {}
            for metric in ("f1", "roc_auc", "pr_auc"):
                vals = [scores(y[idx], P["full_mtl", s][idx])[metric]
                        - scores(y[idx], P["single_task", s][idx])[metric]
                        for s in mtl_model.SEEDS]
                res[metric] = np.mean(vals)
            return res

        point = diff(np.arange(len(y)))
        boots = [diff(rng.integers(0, len(y), len(y))) for _ in range(N_BOOT)]
        row = {"Agent": agent, "N": len(y)}
        for metric in ("f1", "roc_auc", "pr_auc"):
            b = np.array([x[metric] for x in boots])
            lo, hi = np.percentile(b, [2.5, 97.5])
            p = 2 * min((b <= 0).mean(), (b >= 0).mean())
            st = sc[(sc.dropped == "none") & (sc.model == "single_task") & (sc.agent == agent)][metric].mean()
            mt = sc[(sc.dropped == "none") & (sc.model == "full_mtl") & (sc.agent == agent)][metric].mean()
            row.update({f"ST {metric.upper()}": round(st, 4), f"MTL {metric.upper()}": round(mt, 4),
                        f"Δ {metric.upper()} (MTL−ST)": round(point[metric], 4),
                        f"Δ {metric.upper()} 95% CI": f"[{lo:+.4f}, {hi:+.4f}]",
                        f"Δ {metric.upper()} p": round(min(p, 1.0), 4)})
        out.append(row)
        print(f"  bootstrap done: {agent}", flush=True)
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / "per_agent_single_vs_mtl.csv", index=False)
    return t


def ablation_table(sc: pd.DataFrame) -> pd.DataFrame:
    """Δ metric = all features − without group, paired by seed, per agent."""
    base = sc[sc["dropped"] == "none"].set_index(["model", "seed", "agent"])
    out = []
    for (m, g, a), d in sc[sc["dropped"] != "none"].groupby(["model", "dropped", "agent"]):
        d = d.set_index(["model", "seed", "agent"])
        row = {"model": m, "Model": MODEL_LABELS[m], "group": g, "Group": LABELS[g],
               "agent": a, "N": int(d["n"].iloc[0]), "seeds": len(d)}
        for k in ("f1", "roc_auc", "pr_auc"):
            delta = base.loc[d.index, k] - d[k]
            row[f"F_{k}"] = d[k].mean()
            row[f"d_{k}_mean"] = delta.mean()
            row[f"d_{k}_std"] = delta.std()
            row[f"Δ {k.upper()}"] = f"{delta.mean():+.4f} ± {delta.std():.4f}"
        out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / "per_agent_ablation.csv", index=False)
    return t


def feature_auc_table() -> pd.DataFrame:
    """Univariate discriminative power of each raw numeric feature for intervention,
    within each agent, on the TEST split (AUC; 0.5 = uninformative, <0.5 = larger values
    mean LESS intervention). Model-free complement to the ablation."""
    df = load_dataset()
    df = df[df["split"] == "test"].copy()
    feats = ["initial_agent_commits", "initial_files_changed", "initial_additions",
             "initial_deletions", "initial_code_changes", "repo_size", "contributor_count",
             "title_length", "description_length", "creation_time"]
    feats = [f for f in feats if f in df.columns]
    rows = []
    for agent, d in [("All", df), *df.groupby("agent_name")]:
        row = {"agent": agent, "N": len(d), "intervention_rate": d[INTERVENTION].mean()}
        for f in feats:
            x = d[f].astype(float).fillna(d[f].median())
            row[f] = roc_auc_score(d[INTERVENTION], x) if d[INTERVENTION].nunique() == 2 else np.nan
        rows.append(row)
    # categorical features: intervention rate spread across levels (max − min, levels n>=30)
    for r in rows:
        d = df if r["agent"] == "All" else df[df["agent_name"] == r["agent"]]
        for c in ("task_type", "programming_language"):
            g = d.groupby(c)[INTERVENTION].agg(["mean", "size"])
            g = g[g["size"] >= 30]
            r[f"{c}_rate_spread"] = g["mean"].max() - g["mean"].min() if len(g) > 1 else np.nan
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "per_agent_feature_auc.csv", index=False)
    return t


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def figures(sc: pd.DataFrame, abl: pd.DataFrame, fauc: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    import visualize as V   # shared palette / rcParams

    names = lambda xs: [x.replace("_", "\n") for x in xs]
    agents = ["All", *AGENTS_ORDER]

    # 12: F1 per agent, Single-Task vs Full MTL (mean ± std over seeds)
    ref = sc[sc["dropped"] == "none"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, metric, title in [(axes[0], "f1", "Intervention F1 by agent"),
                              (axes[1], "roc_auc", "Intervention ROC-AUC by agent")]:
        x = np.arange(len(agents))
        for i, (m, color) in enumerate([("single_task", V.BLUE), ("full_mtl", V.ORANGE)]):
            g = ref[ref.model == m].groupby("agent")[metric].agg(["mean", "std"]).reindex(agents)
            bars = ax.bar(x + (i - 0.5) * 0.4, g["mean"], 0.37, yerr=g["std"], color=color,
                          label=MODEL_LABELS[m], capsize=2, error_kw={"lw": 0.8})
            for b, v in zip(bars, g["mean"]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8, color=V.TEXT)
        ax.set_xticks(x, names(agents))
        ax.set_ylim(0.4 if metric == "roc_auc" else 0, 1.08)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        ax.set_ylabel(metric.upper().replace("_", "-"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncols=2, bbox_to_anchor=(1.0, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    V.save(fig, "12_per_agent_f1.png")

    # 13: ΔF1 heatmap (group x agent), one panel per model
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    lim = np.nanmax(np.abs(abl["d_f1_mean"]))
    for ax, m in zip(axes, MODEL_LABELS):
        h = abl[abl.model == m].pivot(index="Group", columns="agent", values="d_f1_mean")
        h = h.reindex(columns=agents).reindex(LABELS.values())
        im = ax.imshow(h.values, cmap=V.DIVERGING.reversed(), vmin=-lim, vmax=lim, aspect="auto")
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.values[i, j]
                ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.6 * lim else V.TEXT)
        ax.set_xticks(range(len(agents)), names(agents))
        ax.set_yticks(range(len(h.index)), [s.replace("G", "−G", 1) for s in h.index])
        ax.grid(False)
        ax.set_title(MODEL_LABELS[m])
    fig.suptitle("Per-agent F1 drop when a feature group is removed (mean over 3 seeds)",
                 x=0.06, ha="left", fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.85, label="ΔF1 = all − without group\n(positive = group helps)")
    V.save(fig, "13_per_agent_ablation_f1.png")

    # 14: univariate feature AUC per agent (distance from 0.5)
    feats = [c for c in fauc.columns if c not in ("agent", "N", "intervention_rate")
             and not c.endswith("_rate_spread")]
    h = fauc.set_index("agent").reindex(agents)[feats].T
    fig, ax = plt.subplots(figsize=(8, 5))
    lim = np.nanmax(np.abs(h.values - 0.5))
    im = ax.imshow(h.values - 0.5, cmap=V.DIVERGING.reversed(), vmin=-lim, vmax=lim, aspect="auto")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v - 0.5) > 0.6 * lim else V.TEXT)
    ax.set_xticks(range(len(agents)), names(agents))
    ax.set_yticks(range(len(feats)), feats)
    ax.grid(False)
    ax.set_title("Univariate AUC of each feature for intervention (test set)")
    fig.colorbar(im, ax=ax, shrink=0.85, label="AUC − 0.5")
    V.save(fig, "14_per_agent_feature_auc.png")


def analyze() -> None:
    preds = load_preds()
    n_runs = preds.groupby(["model", "dropped", "seed"]).ngroups
    print(f"loaded {n_runs} prediction files")
    chk = repro_check(preds)
    print("\nReproducibility vs. originally logged metrics:")
    print(chk[["model", "dropped", "seed", "new_f1", "f1", "max_abs_diff", "reproduced"]]
          .to_string(index=False))

    sc = per_group_scores(preds)
    perf = performance_table(sc)
    print("\nTable A. Per-agent test performance (mean ± std over seeds)")
    print(perf[["Model", "Agent", "N", "Intervention rate", "F1 all-positive", "PRECISION", "RECALL", "F1",
                "ROC_AUC", "PR_AUC"]].to_string(index=False))

    print("\nTable B. Full MTL − Single-Task per agent (paired bootstrap over PRs)")
    svm = single_vs_mtl(preds, sc)
    print(svm.to_string(index=False))

    abl = ablation_table(sc)
    print("\nTable C. Per-agent ΔF1 when a feature group is removed (all − without; mean over seeds)")
    for m in MODEL_LABELS:
        h = abl[abl.model == m].pivot(index="Group", columns="agent", values="d_f1_mean")
        print(f"\n{MODEL_LABELS[m]}")
        print(h.reindex(columns=["All", *AGENTS_ORDER]).reindex(LABELS.values()).round(4)
              .to_string())

    fauc = feature_auc_table()
    print("\nTable D. Univariate AUC per feature, per agent (test split)")
    print(fauc.set_index("agent").round(3).T.to_string())

    figures(sc, abl, fauc)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["predict", "analyze", "figures"])
    ap.add_argument("--model", choices=list(MODEL_LABELS), default="single_task")
    ap.add_argument("--seeds", type=int, nargs="+", default=mtl_model.SEEDS)
    ap.add_argument("--sets", nargs="+", choices=FEATURE_SETS, default=FEATURE_SETS)
    # Thread count changes CPU float reductions, so match the original runs exactly:
    # compare_single_vs_mtl.py (feature set "none") ran with torch's default (8 here),
    # feature_ablation.py (G1..G5) with --threads 4.
    ap.add_argument("--threads", type=int, default=None,
                    help="default: 8 for 'none', 4 for ablation sets")
    args = ap.parse_args()
    if args.stage == "figures":     # redraw only; no bootstrap
        preds = load_preds()
        sc = per_group_scores(preds)
        figures(sc, ablation_table(sc), feature_auc_table())
    elif args.stage == "predict":
        for s in args.sets:
            torch.set_num_threads(args.threads or (8 if s == "none" else 4))
            predict(args.model, args.seeds, [s])
    else:
        analyze()


if __name__ == "__main__":
    main()
