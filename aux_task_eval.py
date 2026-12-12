
import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)

from mtl_model import OUTCOME, RESULTS, TIME, VAL_FOLD, get_data, load_best, train_model

LABELS = {"mtl_outcome": "MTL-Outcome", "mtl_time": "MTL-Time", "full_mtl": "Full MTL"}


def outcome_scores(y, prob) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {"outcome_precision": precision_score(y, pred, zero_division=0),
            "outcome_recall": recall_score(y, pred, zero_division=0),
            "outcome_f1": f1_score(y, pred, zero_division=0),
            "outcome_roc_auc": roc_auc_score(y, prob) if len(np.unique(prob)) > 1 else 0.5}


def time_scores(hours, pred_h) -> dict[str, float]:
    log_t, log_p = np.log1p(hours), np.log1p(np.clip(pred_h, 0, None))
    return {"time_mae_h": mean_absolute_error(hours, pred_h),
            "time_rmse_h": float(np.sqrt(mean_squared_error(hours, pred_h))),
            "time_r2_h": r2_score(hours, pred_h),
            "time_medae_h": float(np.median(np.abs(hours - pred_h))),
            "time_mae_log1p": mean_absolute_error(log_t, log_p),
            "time_r2_log1p": r2_score(log_t, log_p)}


def fmt(s: pd.Series, d: int) -> str:
    return f"{s.mean():.{d}f} ± {s.std():.{d}f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = ap.parse_args()

    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    y_out = data.y["test"][OUTCOME].to_numpy()
    hours = data.y["test"][TIME].to_numpy()

    rows = []
    for name in LABELS:
        for seed in args.seeds:
            t0 = time.time()
            model, info = train_model(name, weights[name], cfg, data, seed)
            p = {k: v.numpy() for k, v in model.predict(data.X["test"]).items()}
            row = {"model": name, "seed": seed, "best_epoch": info["best_epoch"]}
            if "outcome" in p:
                row.update(outcome_scores(y_out, p["outcome"]))
            if "time" in p:
                row.update(time_scores(hours, data.scaler.inverse(p["time"])))
            rows.append(row)
            shown = {k: v for k, v in row.items() if k.startswith(("outcome_", "time_"))}
            print(f"{name:12s} seed {seed:4d}: " +
                  "  ".join(f"{k} {v:.4f}" for k, v in shown.items()) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "aux_task_runs.csv", index=False)

    # Reproducibility check against final_runs.csv.
    ref = pd.read_csv(RESULTS / "final_runs.csv")[
        ["model", "seed", "test_outcome_f1", "test_outcome_auc", "test_time_mae_hours"]]
    chk = runs.merge(ref, on=["model", "seed"])
    print("\nmax |retrained - final_runs|:",
          "outcome F1", np.nanmax(np.abs(chk["outcome_f1"] - chk["test_outcome_f1"])),
          "outcome AUC", np.nanmax(np.abs(chk["outcome_roc_auc"] - chk["test_outcome_auc"])),
          "time MAE", np.nanmax(np.abs(chk["time_mae_h"] - chk["test_time_mae_hours"])))

    t4, t5 = [], []
    for name in ["mtl_outcome", "full_mtl"]:
        r = runs[runs["model"] == name]
        t4.append({"Model": LABELS[name], "Precision": fmt(r["outcome_precision"], 4),
                   "Recall": fmt(r["outcome_recall"], 4), "F1": fmt(r["outcome_f1"], 4),
                   "ROC-AUC": fmt(r["outcome_roc_auc"], 4)})
    for name in ["mtl_time", "full_mtl"]:
        r = runs[runs["model"] == name]
        t5.append({"Model": LABELS[name], "MAE (hours)": fmt(r["time_mae_h"], 2),
                   "RMSE (hours)": fmt(r["time_rmse_h"], 2), "R²": fmt(r["time_r2_h"], 4)})
    t4, t5 = pd.DataFrame(t4), pd.DataFrame(t5)
    t4.to_csv(RESULTS / "aux_outcome_table.csv", index=False)
    t5.to_csv(RESULTS / "aux_time_table.csv", index=False)

    # Naive references, fitted on the training part.
    tr_out = data.y["train"][OUTCOME].to_numpy()
    tr_h = data.y["train"][TIME].to_numpy()
    pos = tr_out.mean()
    base = [
        {"reference": "outcome: majority class", **outcome_scores(
            y_out, np.full(len(y_out), float(pos >= 0.5)))},
        {"reference": "outcome: train positive rate (score)", **outcome_scores(
            y_out, np.full(len(y_out), pos))},
        {"reference": "time: train median", **time_scores(
            hours, np.full(len(hours), np.median(tr_h)))},
        {"reference": "time: train mean", **time_scores(
            hours, np.full(len(hours), tr_h.mean()))},
    ]
    base = pd.DataFrame(base)
    base.to_csv(RESULTS / "aux_baselines.csv", index=False)

    print("\nTable 4. PR outcome prediction (test, mean ± std over seeds)")
    print(t4.to_string(index=False))
    print("\nTable 5. Resolution-time prediction (test, hours, mean ± std over seeds)")
    print(t5.to_string(index=False))
    print("\nLog-scale and median-error reference (mean over seeds):")
    print(runs.groupby("model")[["time_medae_h", "time_mae_log1p", "time_r2_log1p"]].mean()
          .dropna().to_string(float_format="{:.4f}".format))
    print("\nNaive references:")
    print(base.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nTest set: n={len(hours)}, outcome positive rate {y_out.mean():.4f}, "
          f"hours median {np.median(hours):.2f}, mean {hours.mean():.2f}, "
          f"max {hours.max():.0f}")


if __name__ == "__main__":
    main()
