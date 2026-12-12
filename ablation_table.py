import argparse
import sys
import time

import pandas as pd

from compare_single_vs_mtl import scores
from mtl_model import INTERVENTION, RESULTS, VAL_FOLD, get_data, load_best, train_model

ORDER = {"single_task": "Single-Task", "mtl_outcome": "MTL-Outcome",
         "mtl_time": "MTL-Time", "full_mtl": "Full MTL"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = ap.parse_args()

    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    y = data.y["test"][INTERVENTION].to_numpy()

    rows = []
    for name in ["mtl_outcome", "mtl_time"]:
        for seed in args.seeds:
            t0 = time.time()
            model, info = train_model(name, weights[name], cfg, data, seed)
            p = model.predict(data.X["test"])["intervention"].numpy()
            s = scores(y, p)
            rows.append({"model": name, "seed": seed, "best_epoch": info["best_epoch"], **s})
            print(f"{name:12s} seed {seed:4d}: " +
                  "  ".join(f"{m} {v:.4f}" for m, v in s.items()) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    prev = pd.read_csv(RESULTS / "single_vs_mtl_runs.csv")
    runs = pd.concat([prev, pd.DataFrame(rows)], ignore_index=True)
    runs = runs[runs["seed"].isin(args.seeds)]
    runs.to_csv(RESULTS / "ablation_runs.csv", index=False)

    # Reproducibility check against final_runs.csv.
    ref = pd.read_csv(RESULTS / "final_runs.csv")[["model", "seed", "test_intervention_f1"]]
    chk = runs.merge(ref, on=["model", "seed"])
    print("\nmax |F1 - final_runs F1|:", (chk["f1"] - chk["test_intervention_f1"]).abs().max())

    stl = runs[runs["model"] == "single_task"].set_index("seed")["f1"]
    out = []
    for name, label in ORDER.items():
        r = runs[runs["model"] == name].set_index("seed")
        fmt = lambda m: f"{r[m].mean():.4f} ± {r[m].std():.4f}"
        if name == "single_task":
            delta = "Reference"
        else:
            d = r["f1"] - stl.loc[r.index]
            delta = f"{d.mean():+.4f} ± {d.std():.4f}"
        out.append({"Configuration": label, "F1": fmt("f1"), "ROC-AUC": fmt("roc_auc"),
                    "PR-AUC": fmt("pr_auc"), "Δ F1 from STL": delta})
    table = pd.DataFrame(out)
    table.to_csv(RESULTS / "ablation_table.csv", index=False)
    print("\nTable 3. Auxiliary-task ablation study (test, mean ± std over seeds)")
    print(table.to_string(index=False))
    print("\nPer-seed F1:")
    print(runs.pivot(index="seed", columns="model", values="f1")[list(ORDER)]
          .to_string(float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
