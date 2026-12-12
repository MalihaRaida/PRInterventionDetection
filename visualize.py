
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).parent
OUT = ROOT / "figures"

# ---- palette (validated reference categorical order, light mode) -------------------
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#9c9c9c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# diverging: blue <- neutral gray -> red
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#f0f0f0", "#c9302f"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "text.color": TEXT, "legend.frameon": False,
})

INTERVENTION_LABELS = {1: "With intervention", 0: "No intervention"}
OUTCOME_LABELS = {1: "Merged", 0: "Closed (not merged)"}

NUMERIC_FEATURES = [
    "initial_agent_commits", "initial_files_changed", "initial_additions",
    "initial_deletions", "initial_code_changes", "repo_size", "contributor_count",
    "title_length", "description_length",
]


def load() -> pd.DataFrame:
    feats = pd.read_csv(ROOT / "pr_features.csv",
                        usecols=["pr_id", "agent_name", *NUMERIC_FEATURES])
    tg = pd.read_csv(ROOT / "pr_targets.csv").rename(columns={
        "PR ID": "pr_id", "Human commits": "human_commits", "Human reviews": "human_reviews",
        "Intervention": "intervention", "Outcome": "outcome",
        "Resolution time(hour)": "resolution_hours"})
    df = feats.merge(tg, on="pr_id", how="inner", validate="one_to_one")
    df["agent"] = df["agent_name"].str.replace("_", " ")
    return df


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", OUT / name)


def label_bars(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=TEXT)


def pct_axis(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    ax.set_ylim(0, 105)


def grouped_bars(ax, table, colors):
    """table: rows = groups on x, columns = series. Values in %."""
    n = len(table.columns)
    width = 0.8 / n
    x = np.arange(len(table.index))
    for i, (col, color) in enumerate(zip(table.columns, colors)):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, table[col], width * 0.92,
                      color=color, label=col)
        label_bars(ax, bars, lambda v: f"{v:.1f}%")
    ax.set_xticks(x, table.index)
    ax.grid(axis="x", visible=False)


def boxplot_by_intervention(ax, df, col, ylabel, fmt="{:,.2f}"):
    groups = [df.loc[df["intervention"] == k, col] for k in (1, 0)]
    bp = ax.boxplot(groups, tick_labels=[INTERVENTION_LABELS[k] for k in (1, 0)],
                    whis=(5, 95), showfliers=False, patch_artist=True, widths=0.5,
                    medianprops=dict(color=TEXT, linewidth=2),
                    whiskerprops=dict(color=TEXT_2), capprops=dict(color=TEXT_2))
    for patch, color in zip(bp["boxes"], (BLUE, ORANGE)):
        patch.set(facecolor=color, alpha=0.75, edgecolor=color)
    for i, g in enumerate(groups, start=1):
        ax.annotate(f"median {g.median():,.2f}\nn = {len(g):,}", (i + 0.28, g.median()),
                    va="center", fontsize=9, color=TEXT)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


# ---- analyses ---------------------------------------------------------------------
def prs_per_agent(df):
    counts = df["agent"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index, counts.values, color=BLUE, width=0.6)
    label_bars(ax, bars, lambda v: f"{v:,.0f}")
    ax.set_title("Number of PRs per agent")
    ax.set_ylabel("PRs")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    save(fig, "01_prs_per_agent.png")


def intervention_distribution(df):
    c, r = df["human_commits"] > 0, df["human_reviews"] > 0
    kind = np.select([c & r, c & ~r, ~c & r], ["Commits + reviews", "Commits only",
                                                  "Reviews only"], "No intervention")
    order = ["No intervention", "Commits only", "Reviews only", "Commits + reviews"]
    counts = pd.Series(kind).value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(order, counts.values, width=0.6,
                  color=[NEUTRAL, BLUE, BLUE, BLUE])
    total = counts.sum()
    label_bars(ax, bars, lambda v: f"{v:,.0f} ({v / total:.1%})")
    ax.set_title("Human intervention distribution")
    ax.set_ylabel("PRs")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    save(fig, "02_intervention_distribution.png")


def intervention_rate_per_agent(df):
    order = df["agent"].value_counts().index
    tab = (pd.crosstab(df["agent"], df["intervention"], normalize="index") * 100)
    tab = tab.reindex(order)[[1, 0]].rename(columns=INTERVENTION_LABELS)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    grouped_bars(ax, tab, (BLUE, ORANGE))
    pct_axis(ax)
    ax.set_title("Intervention rate per agent")
    ax.set_ylabel("Share of agent's PRs")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "03_intervention_rate_per_agent.png")


def outcome_distribution(df):
    counts = df["outcome"].map(OUTCOME_LABELS).value_counts().reindex(OUTCOME_LABELS.values())
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(counts.index, counts.values, width=0.5, color=[AQUA, NEUTRAL])
    total = counts.sum()
    label_bars(ax, bars, lambda v: f"{v:,.0f} ({v / total:.1%})")
    ax.set_title("PR outcome distribution")
    ax.set_ylabel("PRs")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    save(fig, "04_outcome_distribution.png")


def intervention_by_outcome(df):
    tab = pd.crosstab(df["outcome"], df["intervention"], normalize="index") * 100
    tab = tab.reindex([1, 0])[[1, 0]].rename(index=OUTCOME_LABELS, columns=INTERVENTION_LABELS)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    grouped_bars(ax, tab, (BLUE, ORANGE))
    pct_axis(ax)
    ax.set_title("Intervention rate by PR outcome")
    ax.set_ylabel("Share of PRs with that outcome")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "05_intervention_by_outcome.png")


def resolution_hist(df):
    h = df["resolution_hours"]
    floor = 1 / 60  # 1 minute; sub-minute resolutions are clipped into the first bin
    bins = np.logspace(np.log10(floor), np.log10(h.max()), 60)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(h.clip(lower=floor), bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    for v, lbl in [(1, "1 h"), (24, "1 day"), (24 * 7, "1 week"), (24 * 30, "30 days")]:
        ax.axvline(v, color=TEXT_2, linewidth=0.8, linestyle=":")
        ax.annotate(lbl, (v, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                    textcoords="offset points", fontsize=8, color=TEXT_2)
    ax.axvline(h.median(), color=ORANGE, linewidth=2)
    ax.annotate(f"median {h.median():.2f} h", (h.median(), 0.85),
                xycoords=("data", "axes fraction"), xytext=(5, 0),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_title("Resolution-time distribution (log scale)")
    ax.set_xlabel("Resolution time (hours, log scale; < 1 min shown at 1 min)")
    ax.set_ylabel("PRs")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    save(fig, "06_resolution_time_hist.png")


def resolution_by_intervention(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    boxplot_by_intervention(ax, df.assign(r=df["resolution_hours"].clip(lower=1 / 3600)),
                            "r", "Resolution time (hours, log scale)", fmt="{:,.2f} h")
    ax.set_yscale("log")
    ax.set_title("Resolution time with and without intervention")
    ax.text(0, -0.12, "Box = IQR, whiskers = 5th-95th percentile; outliers hidden.", transform=ax.transAxes,
            fontsize=8, color=TEXT_2)
    save(fig, "07_resolution_by_intervention.png")


def correlation_heatmap(df):
    cols = NUMERIC_FEATURES + ["human_commits", "human_reviews", "intervention",
                               "outcome", "resolution_hours"]
    corr = df[cols].corr(method="spearman")  # rank-based: counts are heavy-tailed
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(v) > 0.6 else TEXT)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cols)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Spearman ρ")
    ax.set_title("Numerical feature relationships (Spearman correlation)")
    save(fig, "08_correlation_heatmap.png")


def code_size_by_intervention(df):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    boxplot_by_intervention(ax, df.assign(c=df["initial_code_changes"].clip(lower=1)), "c",
                            "Initial code changes (additions + deletions, log scale)",
                            fmt="{:,.0f} lines")
    ax.set_yscale("log")
    ax.set_title("Code change size by intervention status")
    ax.text(0, -0.12, "Box = IQR, whiskers = 5th-95th percentile; outliers hidden; 0-line PRs shown at 1.",
            transform=ax.transAxes, fontsize=8, color=TEXT_2)
    save(fig, "09_code_size_by_intervention.png")


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    print(f"loaded {len(df):,} PRs")
    for fn in (prs_per_agent, intervention_distribution, intervention_rate_per_agent,
               outcome_distribution, intervention_by_outcome, resolution_hist,
               resolution_by_intervention, correlation_heatmap, code_size_by_intervention):
        fn(df)


if __name__ == "__main__":
    main()
