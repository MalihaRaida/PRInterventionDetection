import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

from preprocess import build_preprocessor, load_dataset

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

INTERVENTION = "Intervention"
VAL_FOLD = 0                 # same as mtl_model.VAL_FOLD
IMBALANCE_THRESHOLD = 0.40   # same as mtl_model.IMBALANCE_THRESHOLD
GRID_C = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
METRICS = ["f1", "precision", "recall", "acc", "auc"]
N_BOOT = 2000


def load_split():
    """Same partition and preprocessing as mtl_model.get_data(VAL_FOLD, with_test=True)."""
    df = load_dataset()
    trainval = df[df["split"] == "trainval"]
    parts = {"train": trainval[trainval["fold"] != VAL_FOLD],
             "val": trainval[trainval["fold"] == VAL_FOLD],
             "test": df[df["split"] == "test"]}
    pre = build_preprocessor().fit(parts["train"])
    X = {k: pre.transform(v).to_numpy(np.float32) for k, v in parts.items()}
    y = {k: v[INTERVENTION].to_numpy() for k, v in parts.items()}
    return X, y, list(pre.get_feature_names_out())


def scores(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(int)
    return {"f1": f1_score(y_true, pred, zero_division=0),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "acc": accuracy_score(y_true, pred),
            "auc": roc_auc_score(y_true, prob)}


def fit_lr(X, y, C: float, class_weight) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight=class_weight, max_iter=2000,
                              solver="lbfgs").fit(X, y)


# --------------------------------------------------------------------------------------
# Paired tests (need the MLP's test predictions)
# --------------------------------------------------------------------------------------
def mlp_test_probs(seeds: list[int]) -> dict[int, np.ndarray]:
    import torch
    from mtl_model import evaluate, get_data, load_best, train_model
    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    probs = {}
    for seed in seeds:
        t0 = time.time()
        model, info = train_model("single_task", weights["single_task"], cfg, data, seed)
        probs[seed] = model.predict(data.X["test"])["intervention"].numpy()
        f1 = evaluate(model, data, "test")["intervention_f1"]
        print(f"  MLP seed {seed}: best epoch {info['best_epoch']}, test F1 {f1:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return probs


def mcnemar(y, pred_a, pred_b) -> tuple[int, int, float]:
    """Continuity-corrected McNemar test on paired 0/1 predictions."""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
    return n01, n10, float(chi2.sf(stat, df=1))


def paired_bootstrap(y, prob_a, prob_b, rng) -> dict[str, np.ndarray]:
    """Bootstrap distribution of metric(A) - metric(B) on the same resampled rows."""
    n = len(y)
    pa, pb = (prob_a >= 0.5).astype(int), (prob_b >= 0.5).astype(int)
    diffs = {"f1": [], "auc": [], "acc": []}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        yi = y[i]
        diffs["f1"].append(f1_score(yi, pa[i]) - f1_score(yi, pb[i]))
        diffs["acc"].append((pa[i] == yi).mean() - (pb[i] == yi).mean())
        diffs["auc"].append(roc_auc_score(yi, prob_a[i]) - roc_auc_score(yi, prob_b[i]))
    return {k: np.asarray(v) for k, v in diffs.items()}


def paired_tests(y_test, lr_prob, seeds) -> pd.DataFrame:
    print(f"\nRetraining the single-task MLP for paired tests (seeds {seeds}) ...")
    probs = mlp_test_probs(seeds)
    rng = np.random.default_rng(0)
    lr_pred = (lr_prob >= 0.5).astype(int)
    rows = []
    for seed, mlp_prob in probs.items():
        mlp_pred = (mlp_prob >= 0.5).astype(int)
        boot = paired_bootstrap(y_test, mlp_prob, lr_prob, rng)
        mlp_s, lr_s = scores(y_test, mlp_prob), scores(y_test, lr_prob)
        n01, n10, p = mcnemar(y_test, mlp_pred, lr_pred)
        for m in ["f1", "auc", "acc"]:
            d = boot[m]
            rows.append({"mlp_seed": seed, "metric": m, "mlp": mlp_s[m], "logreg": lr_s[m],
                         "diff_mlp_minus_lr": mlp_s[m] - lr_s[m],
                         "ci95_low": np.percentile(d, 2.5), "ci95_high": np.percentile(d, 97.5),
                         "boot_p_two_sided": 2 * min((d <= 0).mean(), (d >= 0).mean()),
                         "mcnemar_mlp_right_lr_wrong": n01, "mcnemar_lr_right_mlp_wrong": n10,
                         "mcnemar_p": p})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "logreg_paired_tests.csv", index=False)
    print("\nPaired comparison on the test set (MLP - LR), 95% bootstrap CI:")
    for _, r in out.iterrows():
        print(f"  seed {r.mlp_seed:4d} {r.metric:3s}  MLP {r.mlp:.4f}  LR {r.logreg:.4f}  "
              f"diff {r.diff_mlp_minus_lr:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]  "
              f"boot p={r.boot_p_two_sided:.3f}" +
              (f"  McNemar {r.mcnemar_mlp_right_lr_wrong}/{r.mcnemar_lr_right_mlp_wrong} "
               f"p={r.mcnemar_p:.2g}" if r.metric == "acc" else ""))
    return out


# --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--paired", action="store_true",
                    help="retrain the single-task MLP and run paired significance tests")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    X, y, names = load_split()
    pos = y["train"].mean()
    cw = "balanced" if min(pos, 1 - pos) < IMBALANCE_THRESHOLD else None
    print(f"train={len(y['train'])} val={len(y['val'])} test={len(y['test'])} "
          f"features={X['train'].shape[1]}  train positive rate={pos:.3f}  class_weight={cw}")

    # 1. Tune C on the validation fold.
    tune = []
    for C in GRID_C:
        t0 = time.time()
        lr = fit_lr(X["train"], y["train"], C, cw)
        s = scores(y["val"], lr.predict_proba(X["val"])[:, 1])
        tune.append({"C": C, **{f"val_{k}": v for k, v in s.items()},
                     "fit_seconds": round(time.time() - t0, 1)})
        print(f"  C={C:<8g} val F1={s['f1']:.4f} AUC={s['auc']:.4f} acc={s['acc']:.4f}")
    tune = pd.DataFrame(tune)
    tune.to_csv(RESULTS / "logreg_tune.csv", index=False)
    best_C = float(tune.sort_values("val_f1", ascending=False).iloc[0]["C"])
    print(f"Selected C={best_C:g}")

    # 2. Final model (same training data) -> test.
    lr = fit_lr(X["train"], y["train"], best_C, cw)
    val_s = scores(y["val"], lr.predict_proba(X["val"])[:, 1])
    test_prob = lr.predict_proba(X["test"])[:, 1]
    test_s = scores(y["test"], test_prob)
    pd.DataFrame([{"C": best_C, "class_weight": cw,
                   **{f"val_{k}": v for k, v in val_s.items()},
                   **{f"test_{k}": v for k, v in test_s.items()}}]).to_csv(
        RESULTS / "logreg_test.csv", index=False)

    coef = pd.DataFrame({"feature": names, "coef": lr.coef_[0],
                         "odds_ratio": np.exp(lr.coef_[0])})
    coef = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index)
    coef.to_csv(RESULTS / "logreg_coefficients.csv", index=False)
    print("\nTop 15 coefficients (features are standardized / one-hot):")
    print(coef.head(15).to_string(index=False, float_format="{:+.3f}".format))

    # 3. Majority-class baseline: always predicts the training majority class, with the
    #    training prior as its constant probability (so AUC = 0.5).
    dummy = DummyClassifier(strategy="prior").fit(X["train"], y["train"])
    maj_val = scores(y["val"], dummy.predict_proba(X["val"])[:, 1])
    maj_test = scores(y["test"], dummy.predict_proba(X["test"])[:, 1])
    pd.DataFrame([{"majority_class": int(dummy.classes_[dummy.class_prior_.argmax()]),
                   "train_positive_rate": pos,
                   **{f"val_{k}": v for k, v in maj_val.items()},
                   **{f"test_{k}": v for k, v in maj_test.items()}}]).to_csv(
        RESULTS / "majority_test.csv", index=False)

    # 4. Compare with the single-task MLP from mtl_model.py final runs.
    runs_path = RESULTS / "final_runs.csv"
    rows = {"majority_baseline": {}, "logistic_regression": {}, "single_task_mlp": {}}
    for name, parts in [("majority_baseline", [("val", maj_val), ("test", maj_test)]),
                        ("logistic_regression", [("val", val_s), ("test", test_s)])]:
        for part, s in parts:
            for m in METRICS:
                rows[name][f"{part}_{m}"] = f"{s[m]:.4f}"
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        st = runs[runs["model"] == "single_task"]
        for part in ["val", "test"]:
            for m in METRICS:
                c = st[f"{part}_intervention_{m}"]
                rows["single_task_mlp"][f"{part}_{m}"] = f"{c.mean():.4f} ± {c.std():.4f}"
        delta = {f"test_{m}": f"{st[f'test_intervention_{m}'].mean() - test_s[m]:+.4f}"
                 for m in METRICS}
        rows["mlp_minus_lr"] = delta
    else:
        print(f"\n{runs_path} not found: run `python mtl_model.py final` for the MLP side.")
    cmp = pd.DataFrame(rows).T
    cmp.to_csv(RESULTS / "logreg_vs_single_task.csv")
    print("\nIntervention: majority vs LR vs single-task MLP (MLP: mean ± std over seeds):")
    print(cmp[[f"test_{m}" for m in METRICS]].fillna("—").to_string())

    if args.paired:
        paired_tests(y["test"], test_prob, args.seeds)


if __name__ == "__main__":
    main()
