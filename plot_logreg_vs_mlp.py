
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualize import BLUE, NEUTRAL, OUT, ROOT, TEXT, TEXT_2, save

RESULTS = ROOT / "results"
LIGHT = "#cfcfcf"   # majority baseline: lighter than the LR gray
METRICS = [("f1", "F1"), ("precision", "Precision"), ("recall", "Recall"),
           ("acc", "Accuracy"), ("auc", "ROC AUC")]


def bars(ax, maj: pd.Series, lr: pd.Series, runs: pd.DataFrame) -> None:
    x = np.arange(len(METRICS))
    w = 0.27
    maj_v = [maj[f"test_{m}"] for m, _ in METRICS]
    lr_v = [lr[f"test_{m}"] for m, _ in METRICS]
    mlp = [runs[f"test_intervention_{m}"] for m, _ in METRICS]
    mlp_v, mlp_e = [s.mean() for s in mlp], [s.std() for s in mlp]
    b0 = ax.bar(x - w, maj_v, w, color=LIGHT, label="Majority class (always 'intervention')")
    b1 = ax.bar(x, lr_v, w, color=NEUTRAL, label="Logistic regression")
    b2 = ax.bar(x + w, mlp_v, w, color=BLUE, label=f"Single-task MLP (n={len(runs)} seeds)",
                yerr=mlp_e, capsize=3, error_kw=dict(ecolor=TEXT_2, linewidth=1))
    zeros = [0] * len(METRICS)
    for bs, vals, errs in [(b0, maj_v, zeros), (b1, lr_v, zeros), (b2, mlp_v, mlp_e)]:
        for b, v, e in zip(bs, vals, errs):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v + e),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_xticks(x, [label for _, label in METRICS])
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Test score (threshold 0.5)")
    ax.set_title("Human intervention: test performance")
    ax.legend(loc="upper center", fontsize=8.5, ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)


def forest(ax, paired: pd.DataFrame) -> None:
    names = {"f1": "F1", "auc": "ROC AUC", "acc": "Accuracy"}
    paired = paired.sort_values(["metric", "mlp_seed"])
    y = np.arange(len(paired))[::-1]
    lo = paired["diff_mlp_minus_lr"] - paired["ci95_low"]
    hi = paired["ci95_high"] - paired["diff_mlp_minus_lr"]
    ax.errorbar(paired["diff_mlp_minus_lr"], y, xerr=[lo, hi], fmt="o", color=BLUE,
                ecolor=BLUE, capsize=3, markersize=5)
    ax.axvline(0, color=TEXT_2, linewidth=1, linestyle="--")
    ax.set_yticks(y, [f"{names[m]} · seed {s}" for m, s in
                      zip(paired["metric"], paired["mlp_seed"])], fontsize=9)
    ax.set_xlabel("MLP − LR on test (95% paired bootstrap CI)")
    ax.set_title("Paired difference")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(min(0, paired["ci95_low"].min()) - 0.005, paired["ci95_high"].max() + 0.005)


def main() -> None:
    runs = pd.read_csv(RESULTS / "final_runs.csv")
    runs = runs[runs["model"] == "single_task"]
    lr = pd.read_csv(RESULTS / "logreg_test.csv").iloc[0]
    maj = pd.read_csv(RESULTS / "majority_test.csv").iloc[0]
    paired_path = RESULTS / "logreg_paired_tests.csv"
    has_paired = paired_path.exists()

    if has_paired:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6),
                                     gridspec_kw={"width_ratios": [1.5, 1]})
        bars(a1, maj, lr, runs)
        forest(a2, pd.read_csv(paired_path))
    else:
        fig, a1 = plt.subplots(figsize=(8, 4.6))
        bars(a1, maj, lr, runs)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    save(fig, "10_logreg_vs_single_task.png")


if __name__ == "__main__":
    main()
