
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent
OUT = ROOT / "results" / "stat_tests.csv"
TIME = "Resolution time(hour)"


def cramers_v(table: np.ndarray, chi2: float) -> float:
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


def cramers_v_label(v: float, df: int = 1) -> str:
    # Cohen (1988) thresholds for df* = 1
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


def cliffs_delta(x: np.ndarray, y: np.ndarray, u: float) -> float:
    """Cliff's delta = P(X > Y) - P(X < Y), computed from Mann-Whitney U of x (ties count 1/2)."""
    return float(2 * u / (len(x) * len(y)) - 1)


def cliffs_label(d: float) -> str:
    # Romano et al. (2006) thresholds
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


def describe(s: pd.Series) -> str:
    q1, med, q3 = s.quantile([.25, .5, .75])
    return f"n={len(s):,}  median={med:.2f}h  IQR=[{q1:.2f}, {q3:.2f}]h  mean={s.mean():.2f}h"


def chi_square(df: pd.DataFrame, a: str, b: str) -> dict:
    ct = pd.crosstab(df[a], df[b])
    chi2, p, dof, expected = stats.chi2_contingency(ct.values, correction=False)
    chi2_yates, p_yates, _, _ = stats.chi2_contingency(ct.values, correction=True)
    v = cramers_v(ct.values, chi2)
    print(f"\n=== {a} vs. {b}: Chi-square test of independence ===")
    print("Observed counts:")
    print(pd.crosstab(df[a], df[b], margins=True).to_string())
    print("\nRow percentages (% merged within each intervention group):")
    print((pd.crosstab(df[a], df[b], normalize="index") * 100).round(2).to_string())
    print(f"\nmin expected cell count = {expected.min():.1f}")
    print(f"chi2({dof}) = {chi2:.3f}, p = {p:.3g}   (Yates-corrected: chi2 = {chi2_yates:.3f}, p = {p_yates:.3g})")
    print(f"Cramer's V = {v:.4f}  ({cramers_v_label(v)})")
    # odds ratio as a directional supplement
    (a00, a01), (a10, a11) = ct.values
    or_ = (a11 * a00) / (a10 * a01)
    print(f"Odds ratio (merge | intervention=1 vs 0) = {or_:.3f}")
    return dict(relationship=f"{a} vs. {b}", test="Chi-square", statistic=chi2, dof=dof, p_value=p,
                effect_size_name="Cramer's V", effect_size=v, magnitude=cramers_v_label(v),
                n=int(ct.values.sum()), note=f"odds ratio={or_:.3f}")


def mann_whitney(df: pd.DataFrame, group: str, value: str, labels: dict) -> dict:
    g1 = df.loc[df[group] == 1, value].dropna().to_numpy()
    g0 = df.loc[df[group] == 0, value].dropna().to_numpy()
    res = stats.mannwhitneyu(g1, g0, alternative="two-sided", method="asymptotic")
    d = cliffs_delta(g1, g0, res.statistic)
    n1, n0 = len(g1), len(g0)
    # standardized z from U (normal approximation with tie correction)
    ranks = stats.rankdata(np.concatenate([g1, g0]))
    _, tie_counts = np.unique(ranks, return_counts=True)
    n = n1 + n0
    tie_term = (tie_counts ** 3 - tie_counts).sum() / (n * (n - 1))
    sigma = np.sqrt(n1 * n0 / 12 * ((n + 1) - tie_term))
    z = (res.statistic - n1 * n0 / 2) / sigma
    print(f"\n=== {group} vs. {value}: Mann-Whitney U (two-sided) ===")
    print(f"  {labels[1]:<22} {describe(pd.Series(g1))}")
    print(f"  {labels[0]:<22} {describe(pd.Series(g0))}")
    print(f"U = {res.statistic:,.0f}, z = {z:.2f}, p = {res.pvalue:.3g}")
    print(f"Cliff's delta ({labels[1]} vs {labels[0]}) = {d:+.4f}  ({cliffs_label(d)})")
    print(f"  -> P({labels[1]} slower) - P({labels[1]} faster) = {d:+.3f}")
    return dict(relationship=f"{group} vs. resolution time", test="Mann-Whitney U", statistic=res.statistic,
                dof=np.nan, p_value=res.pvalue, effect_size_name="Cliff's delta", effect_size=d,
                magnitude=cliffs_label(d), n=n1 + n0,
                note=f"median {labels[1]}={np.median(g1):.2f}h (n={n1}), {labels[0]}={np.median(g0):.2f}h (n={n0}); z={z:.2f}")


def main():
    df = pd.read_csv(ROOT / "pr_targets.csv")
    print(f"PRs: {len(df):,}  |  intervention rate = {df['Intervention'].mean():.1%}  |  merge rate = {df['Outcome'].mean():.1%}")

    rows = [
        chi_square(df, "Intervention", "Outcome"),
        mann_whitney(df, "Intervention", TIME, {1: "intervention", 0: "no intervention"}),
        mann_whitney(df, "Outcome", TIME, {1: "merged", 0: "closed (not merged)"}),
    ]
    out = pd.DataFrame(rows)
    # Bonferroni across the three tests
    out["p_bonferroni"] = (out["p_value"] * len(out)).clip(upper=1)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False)
    print("\n=== Summary ===")
    with pd.option_context("display.width", 200, "display.max_colwidth", 80):
        print(out[["relationship", "test", "statistic", "p_value", "p_bonferroni",
                   "effect_size_name", "effect_size", "magnitude"]].to_string(index=False))
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
