
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from mtl_model import RESULTS, VAL_FOLD, get_data, load_best, train_model

METRICS = {"precision": "Precision", "recall": "Recall", "f1": "F1-score",
           "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
N_BOOT = 1000


def scores(y, prob) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob),
            "pr_auc": average_precision_score(y, prob)}


def paired_bootstrap(y, prob_a, prob_b, rng) -> dict[str, np.ndarray]:
    n = len(y)
    diffs = {m: [] for m in METRICS}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        a, b = scores(y[i], prob_a[i]), scores(y[i], prob_b[i])
        for m in METRICS:
            diffs[m].append(a[m] - b[m])
    return {m: np.asarray(v) for m, v in diffs.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = ap.parse_args()

    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    from mtl_model import INTERVENTION
    y = data.y["test"][INTERVENTION].to_numpy()

    probs, rows = {}, []
    for name in ["single_task", "full_mtl"]:
        for seed in args.seeds:
            t0 = time.time()
            model, info = train_model(name, weights[name], cfg, data, seed)
            p = model.predict(data.X["test"])["intervention"].numpy()
            probs[name, seed] = p
            s = scores(y, p)
            rows.append({"model": name, "seed": seed, "best_epoch": info["best_epoch"], **s})
            print(f"{name:12s} seed {seed:4d}: " +
                  "  ".join(f"{m} {v:.4f}" for m, v in s.items()) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "single_vs_mtl_runs.csv", index=False)

    # Reproducibility check against the original final runs.
    ref = pd.read_csv(RESULTS / "final_runs.csv")
    ref = ref[ref["model"].isin(["single_task", "full_mtl"])][
        ["model", "seed", "test_intervention_f1", "test_intervention_auc"]]
    chk = runs.merge(ref, on=["model", "seed"])
    chk["f1_delta"] = chk["f1"] - chk["test_intervention_f1"]
    chk["auc_delta"] = chk["roc_auc"] - chk["test_intervention_auc"]
    print("\nRetrained vs. final_runs.csv (should be ~0):")
    print(chk[["model", "seed", "f1_delta", "auc_delta"]].to_string(index=False))

    g = runs.groupby("model")[list(METRICS)]
    mean, std = g.mean(), g.std()
    table = pd.DataFrame({
        "Metric": list(METRICS.values()),
        "Single-Task": [f"{mean.loc['single_task', m]:.4f} ± {std.loc['single_task', m]:.4f}"
                        for m in METRICS],
        "Full MTL": [f"{mean.loc['full_mtl', m]:.4f} ± {std.loc['full_mtl', m]:.4f}"
                     for m in METRICS],
        "Difference": [f"{mean.loc['full_mtl', m] - mean.loc['single_task', m]:+.4f}"
                       for m in METRICS],
    })
    table.to_csv(RESULTS / "single_vs_mtl_table.csv", index=False)

    rng = np.random.default_rng(0)
    prow = []
    for seed in args.seeds:
        boot = paired_bootstrap(y, probs["full_mtl", seed], probs["single_task", seed], rng)
        a, b = scores(y, probs["full_mtl", seed]), scores(y, probs["single_task", seed])
        for m, d in boot.items():
            prow.append({"seed": seed, "metric": m, "full_mtl": a[m], "single_task": b[m],
                         "diff": a[m] - b[m], "ci95_low": np.percentile(d, 2.5),
                         "ci95_high": np.percentile(d, 97.5),
                         "boot_p_two_sided": min(1.0, 2 * min((d <= 0).mean(),
                                                              (d >= 0).mean()))})
    paired = pd.DataFrame(prow)
    paired.to_csv(RESULTS / "single_vs_mtl_paired.csv", index=False)

    print("\nTable 2. Single-task vs. multi-task learning (test, mean ± std over seeds)")
    print(table.to_string(index=False))
    print("\nPaired bootstrap, full_mtl - single_task:")
    print(paired.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
