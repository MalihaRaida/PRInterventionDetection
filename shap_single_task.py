
import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from torch import nn

from mtl_model import INTERVENTION, RESULTS, VAL_FOLD, get_data, load_best, train_model
from preprocess import build_preprocessor, load_dataset
from visualize import BLUE, ORANGE, TEXT_2, save  # also applies the shared rcParams

TOP_K = 20
PRETTY_GROUP = {"agent": "Agent", "task": "Task type", "lang": "Language"}


class InterventionLogit(nn.Module):
    """Wraps the single-task net so it returns the intervention logit, shape (n, 1)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["intervention"].unsqueeze(-1)


def feature_names() -> list[str]:
    """Encoded column names, from the preprocessor fitted exactly as in get_data()."""
    df = load_dataset()
    tv = df[df["split"] == "trainval"]
    pre = build_preprocessor().fit(tv[tv["fold"] != VAL_FOLD])
    return list(pre.get_feature_names_out())


def group_of(name: str) -> str:
    """'agent__agent_name_Copilot' -> 'Agent'; 'log__repo_size' -> 'repo_size'."""
    block, rest = name.split("__", 1)
    return PRETTY_GROUP.get(block, rest)


def pretty(name: str) -> str:
    block, rest = name.split("__", 1)
    for prefix in ("agent_name_", "task_type_", "programming_language_"):
        if rest.startswith(prefix):
            return f"{PRETTY_GROUP[block]} = {rest.removeprefix(prefix)}"
    return f"{rest} (log)" if block == "log" else rest


def stratified_sample(y: np.ndarray, n: int, rng) -> np.ndarray:
    if n >= len(y):
        return np.arange(len(y))
    idx = []
    for c in (0, 1):
        pool = np.flatnonzero(y == c)
        k = int(round(n * len(pool) / len(y)))
        idx.append(rng.choice(pool, k, replace=False))
    return np.sort(np.concatenate(idx))


def explain(net, X_bg: torch.Tensor, X_ex: torch.Tensor) -> tuple[np.ndarray, float]:
    model = InterventionLogit(net).eval()
    expl = shap.DeepExplainer(model, X_bg)
    sv = np.asarray(expl.shap_values(X_ex, check_additivity=True)).reshape(len(X_ex), -1)
    base = float(np.ravel(expl.expected_value)[0])
    # Additivity: base + sum(SHAP) should equal the model's logit.
    with torch.no_grad():
        logit = model(X_ex).squeeze(-1).numpy()
    err = np.abs(base + sv.sum(1) - logit).max()
    print(f"    additivity max |error| = {err:.2e} (logit units)")
    return sv, base


def plot_bar(imp: pd.DataFrame) -> None:
    top = imp.head(TOP_K).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(top) + 1.2))
    ax.barh([pretty(f) for f in top["feature"]], top["mean_abs_shap_mean"],
            xerr=top["mean_abs_shap_std"], color=BLUE, capsize=2,
            error_kw=dict(ecolor=TEXT_2, linewidth=1))
    ax.set_xlabel("Mean |SHAP| on test (log-odds of intervention), mean ± std over seeds")
    ax.set_title(f"Single-task MLP: top {len(top)} features by SHAP importance")
    ax.grid(axis="y", visible=False)
    save(fig, "16_shap_single_task_bar.png")


def plot_beeswarm(sv: np.ndarray, X: np.ndarray, names: list[str], base: float) -> None:
    exp = shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=X,
                           feature_names=[pretty(n) for n in names])
    shap.plots.beeswarm(exp, max_display=TOP_K, show=False, plot_size=(8, 0.32 * TOP_K + 1.5))
    fig = plt.gcf()
    fig.axes[0].set_title("Single-task MLP: per-PR SHAP values (test, seed 42)")
    fig.axes[0].set_xlabel("SHAP value (impact on log-odds of intervention)")
    save(fig, "17_shap_single_task_beeswarm.png")


def plot_grouped(grp: pd.DataFrame) -> None:
    g = grp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(g) + 1.2))
    colors = [ORANGE if n in PRETTY_GROUP.values() else BLUE for n in g["group"]]
    ax.barh(g["group"], g["mean_abs_shap_mean"], xerr=g["mean_abs_shap_std"], color=colors,
            capsize=2, error_kw=dict(ecolor=TEXT_2, linewidth=1))
    ax.set_xlabel("Mean |Σ SHAP| per source column (log-odds), mean ± std over seeds")
    ax.set_title("Single-task MLP: SHAP importance by source column")
    ax.grid(axis="y", visible=False)
    save(fig, "18_shap_single_task_grouped.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    ap.add_argument("--n-explain", type=int, default=5000)
    ap.add_argument("--n-background", type=int, default=500)
    args = ap.parse_args()

    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    names = feature_names()
    assert len(names) == data.n_features, (len(names), data.n_features)

    rng = np.random.default_rng(0)
    y_test = data.y["test"][INTERVENTION].to_numpy()
    ex_idx = stratified_sample(y_test, args.n_explain, rng)
    bg_idx = rng.choice(len(data.X["train"]), args.n_background, replace=False)
    X_bg, X_ex = data.X["train"][bg_idx], data.X["test"][ex_idx]
    print(f"explaining {len(ex_idx)} test rows against {len(bg_idx)} background rows, "
          f"{len(names)} features")

    per_seed, grouped, keep = {}, {}, None
    groups = pd.Series([group_of(n) for n in names])
    for seed in args.seeds:
        t0 = time.time()
        net, info = train_model("single_task", weights["single_task"], cfg, data, seed)
        print(f"  seed {seed}: trained (best epoch {info['best_epoch']}), explaining...")
        sv, base = explain(net, X_bg, X_ex)
        per_seed[seed] = np.abs(sv).mean(axis=0)
        # Sum SHAP within each source column per row, then mean |.| (additive grouping).
        g = pd.DataFrame(sv, columns=names).T.groupby(groups.values, sort=False).sum().T
        grouped[seed] = g.abs().mean(axis=0)
        if keep is None:
            keep = (seed, sv, base)
        print(f"    done in {time.time() - t0:.0f}s, base value (logit) = {base:.4f}")

    S = pd.DataFrame(per_seed, index=names)
    imp = pd.DataFrame({"feature": names, "group": groups.values,
                        "mean_abs_shap_mean": S.mean(axis=1).values,
                        "mean_abs_shap_std": S.std(axis=1).fillna(0).values,
                        **{f"mean_abs_shap_seed{s}": S[s].values for s in args.seeds}})
    imp = imp.sort_values("mean_abs_shap_mean", ascending=False).reset_index(drop=True)
    imp["share"] = imp["mean_abs_shap_mean"] / imp["mean_abs_shap_mean"].sum()
    imp["rank"] = np.arange(1, len(imp) + 1)
    imp.to_csv(RESULTS / "shap_single_task_importance.csv", index=False)

    G = pd.DataFrame(grouped)
    grp = pd.DataFrame({"group": G.index, "mean_abs_shap_mean": G.mean(axis=1).values,
                        "mean_abs_shap_std": G.std(axis=1).fillna(0).values})
    grp = grp.sort_values("mean_abs_shap_mean", ascending=False).reset_index(drop=True)
    grp.to_csv(RESULTS / "shap_single_task_grouped.csv", index=False)

    seed, sv, base = keep
    X_np = X_ex.numpy()
    vals = pd.DataFrame(sv, columns=[f"shap__{n}" for n in names])
    vals.insert(0, "pr_id", data.y["test"].index[ex_idx])
    vals.insert(1, INTERVENTION, y_test[ex_idx])
    vals.insert(2, "base_value", base)
    vals = pd.concat([vals, pd.DataFrame(X_np, columns=[f"x__{n}" for n in names])], axis=1)
    vals.to_csv(RESULTS / "shap_single_task_values.csv", index=False)

    plot_bar(imp)
    plot_beeswarm(sv, X_np, names, base)
    plot_grouped(grp)

    print("\nTop features (mean |SHAP|, log-odds, mean ± std over seeds):")
    print(imp.head(TOP_K)[["rank", "feature", "mean_abs_shap_mean", "mean_abs_shap_std",
                           "share"]].to_string(index=False, float_format="{:.4f}".format))
    print("\nGrouped by source column:")
    print(grp.to_string(index=False, float_format="{:.4f}".format))


if __name__ == "__main__":
    main()
