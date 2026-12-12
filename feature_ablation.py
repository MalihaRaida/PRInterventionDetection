import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import mtl_model
from compare_single_vs_mtl import scores
from mtl_model import (INTERVENTION, OUTCOME, RESULTS, TIME, VAL_FOLD, Split, TimeScaler,
                       load_best, train_model)
from preprocess import LOG_NUMERIC, MAX_LANGUAGES, load_dataset

GROUPS = {
    "G1_agent": ["agent_name"],
    "G2_code_change": ["initial_agent_commits", "initial_files_changed", "initial_additions",
                       "initial_deletions", "initial_code_changes"],
    "G3_task": ["task_type", "programming_language"],
    "G4_repository": ["repo_size", "contributor_count"],
    "G5_pr_metadata": ["title_length", "description_length", "creation_time"],
}
LABELS = {"G1_agent": "G1: Agent", "G2_code_change": "G2: Code change", "G3_task": "G3: Task",
          "G4_repository": "G4: Repository", "G5_pr_metadata": "G5: PR metadata"}
MODEL_LABELS = {"single_task": "Single-Task NN", "full_mtl": "Full MTL"}
RUNS_FMT = "feature_ablation_runs_{}.csv"   # one file per model (runs go in parallel)
METRICS = ["f1", "roc_auc", "pr_auc"]


def build_preprocessor(drop: list[str]) -> ColumnTransformer:
    """preprocess.build_preprocessor() without the columns in `drop`."""
    onehot = lambda **kw: OneHotEncoder(handle_unknown="infrequent_if_exist",
                                        sparse_output=False, dtype=np.float32, **kw)
    keep = lambda cols: [c for c in cols if c not in drop]
    blocks = [
        ("agent", onehot(), keep(["agent_name"])),
        ("task", onehot(), keep(["task_type"])),
        ("lang", onehot(max_categories=MAX_LANGUAGES + 1), keep(["programming_language"])),
        ("log", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                              StandardScaler()), keep(LOG_NUMERIC)),
        ("num", StandardScaler(), keep(["title_length", "creation_time"])),
    ]
    pre = ColumnTransformer([b for b in blocks if b[2]], remainder="drop")
    return pre.set_output(transform="pandas")


def get_data(drop: list[str]) -> Split:
    """mtl_model.get_data(VAL_FOLD, with_test=True) with some raw columns removed."""
    df = load_dataset()
    trainval = df[df["split"] == "trainval"]
    parts = {"train": trainval[trainval["fold"] != VAL_FOLD],
             "val": trainval[trainval["fold"] == VAL_FOLD],
             "test": df[df["split"] == "test"]}
    pre = build_preprocessor(drop).fit(parts["train"])
    scaler = TimeScaler().fit(parts["train"][TIME].to_numpy())
    X, y, t = {}, {}, {}
    for name, part in parts.items():
        X[name] = torch.tensor(pre.transform(part).to_numpy(np.float32))
        y[name] = part[[INTERVENTION, OUTCOME, TIME]]
        t[name] = {
            "intervention": torch.tensor(part[INTERVENTION].to_numpy(np.float32)),
            "outcome": torch.tensor(part[OUTCOME].to_numpy(np.float32)),
            "time": torch.tensor(scaler.transform(part[TIME].to_numpy()), dtype=torch.float32),
        }
    return Split(X, y, t, scaler, X["train"].shape[1])


def run(model: str, seeds: list[int], groups: list[str]) -> None:
    cfg, weights = load_best()
    RUNS = RESULTS / RUNS_FMT.format(model)
    done = set()
    if RUNS.exists():
        prev = pd.read_csv(RUNS)
        done = set(zip(prev["model"], prev["dropped"], prev["seed"]))
    for g in groups:
        todo = [s for s in seeds if (model, g, s) not in done]
        if not todo:
            continue
        data = get_data(GROUPS[g])
        y = data.y["test"][INTERVENTION].to_numpy()
        for seed in todo:
            t0 = time.time()
            net, info = train_model(model, weights[model], cfg, data, seed)
            s = scores(y, net.predict(data.X["test"])["intervention"].numpy())
            row = {"model": model, "dropped": g, "seed": seed, "n_features": data.n_features,
                   "best_epoch": info["best_epoch"], **s,
                   "seconds": round(time.time() - t0, 1)}
            pd.DataFrame([row]).to_csv(RUNS, mode="a", header=not RUNS.exists(), index=False)
            print(f"{model:12s} -{g:15s} seed {seed:4d} ({data.n_features} feats): " +
                  "  ".join(f"{m} {v:.4f}" for m, v in s.items()) +
                  f"  ({row['seconds']:.0f}s)", flush=True)


def table() -> None:
    runs = pd.concat([pd.read_csv(RESULTS / RUNS_FMT.format(m)) for m in MODEL_LABELS
                      if (RESULTS / RUNS_FMT.format(m)).exists()], ignore_index=True)
    runs.to_csv(RESULTS / "feature_ablation_runs.csv", index=False)
    ref = pd.read_csv(RESULTS / "single_vs_mtl_runs.csv").set_index(["model", "seed"])
    out = []
    for model, mlabel in MODEL_LABELS.items():
        base = ref.loc[model]
        out.append({"Model": mlabel, "Features": "All features",
                    **{m.upper(): f"{base[m].mean():.4f} ± {base[m].std():.4f}"
                       for m in METRICS},
                    **{f"Δ {m.upper()}": "Reference" for m in METRICS}})
        for g, glabel in LABELS.items():
            r = runs[(runs["model"] == model) & (runs["dropped"] == g)].set_index("seed")
            if r.empty:
                continue
            row = {"Model": mlabel, "Features": f"− {glabel}"}
            for m in METRICS:
                row[m.upper()] = f"{r[m].mean():.4f} ± {r[m].std():.4f}"
            for m in METRICS:
                d = base.loc[r.index, m] - r[m]      # importance: drop in performance
                row[f"Δ {m.upper()}"] = f"{d.mean():+.4f} ± {d.std():.4f}"
            row["seeds"] = len(r)
            out.append(row)
    t = pd.DataFrame(out)
    t.to_csv(RESULTS / "feature_ablation_table.csv", index=False)
    print("Table 4. Leave-one-feature-group-out ablation (test, mean ± std over seeds)")
    print("Δ = all features − without group (positive = group helps)\n")
    print(t.to_string(index=False))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Leave-one-feature-group-out ablation.")
    ap.add_argument("stage", choices=["run", "table"])
    ap.add_argument("--model", choices=list(MODEL_LABELS), default="single_task")
    ap.add_argument("--seeds", type=int, nargs="+", default=mtl_model.SEEDS)
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage == "run":
        run(args.model, args.seeds, args.groups)
    else:
        table()


if __name__ == "__main__":
    main()
