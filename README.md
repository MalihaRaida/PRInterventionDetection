# Predicting Human Intervention in Agentic Pull Requests

This project studies pull requests (PRs) opened by AI coding agents (OpenAI Codex, Copilot, Devin, Cursor, Claude Code) using the [AIDev dataset](https://huggingface.co/datasets/hao-li/AIDev). It predicts whether a human has to step in on an agent's PR (**Intervention**). It compares a single-task neural network with multi-task learning (MTL) models that also learn the PR's **Outcome** (merged or not) and **Resolution time**, and with a logistic-regression baseline.

## Setup

Requires Python 3.10+.

```powershell
pip install -r requirements.txt
```

```powershell
pip install torch scipy matplotlib shap
```

`requirements.txt` covers the data scripts. The second command adds the packages the modeling and plotting scripts need.

The raw AIDev parquet files go in `data/`. This folder is git-ignored. `data/scripts/load_aidev.py` is a helper for loading them.

## How to run

The processed CSVs (`pr_features.csv`, `pr_targets.csv`, `pr_splits.csv`) and the results are already in the repo. To work only with the models, start at step 2.

### 1. Build the dataset

```powershell
python filter_prs.py        # filter agentic PRs, commits and reviews from AIDev
python fetch_repo_info.py   # repo metadata from the GitHub API (set $env:GITHUB_TOKEN first)
python build_targets.py     # Intervention / Outcome / Resolution-time labels
python build_features.py    # PR features
python make_splits.py       # stratified train/test split + 5 CV folds
python visualize.py         # exploratory figures -> figures/
python stat_analysis.py     # statistical tests on the targets
```

### 2. Train and evaluate models

```powershell
python logreg_baseline.py          # logistic regression + majority-class baselines
python mtl_model.py all            # tune architecture, tune aux-task weights, final runs
python compare_single_vs_mtl.py    # single-task vs MTL comparison
python ablation_table.py           # MTL variant ablation table
python aux_task_eval.py            # performance on the auxiliary tasks
```

`mtl_model.py` stages can also be run separately: `tune-arch`, `tune-aux`, `final`, `train`.

### 3. Further analysis

```powershell
python feature_ablation.py run --model single_task   # leave-one-feature-group-out
python feature_ablation.py table
python per_agent_eval.py predict                      # then: analyze, figures
python repo_level_eval.py                             # performance by repo size / team size
python shap_single_task.py                            # SHAP feature importance
python representation_analysis.py train               # then: analyze
python plot_logreg_vs_mlp.py                          # baseline vs MLP figure
```

Most scripts accept `--seeds` (default `42 123 2026`). Run any script with `-h` to see its options.

## Important files

| File | Description |
|---|---|
| `filter_prs.py` | Selects agentic PRs from AIDev and writes the `filtered_agentic_prs*.csv` files |
| `fetch_repo_info.py` | Fetches repository size, language and contributor count from GitHub |
| `build_targets.py` | Builds the three targets → `pr_targets.csv` |
| `build_features.py` | Builds PR-level input features → `pr_features.csv` |
| `make_splits.py` | Creates the train/test split and CV folds → `pr_splits.csv` |
| `preprocess.py` | Loads the dataset and builds the shared feature preprocessing pipeline |
| `mtl_model.py` | Single-task and multi-task neural network models: tuning, training, final evaluation |
| `logreg_baseline.py` | Logistic regression and majority-class baselines |
| `compare_single_vs_mtl.py`, `ablation_table.py`, `aux_task_eval.py` | Model comparisons and ablations |
| `feature_ablation.py`, `per_agent_eval.py`, `repo_level_eval.py` | Feature-group, per-agent and per-repository analysis |
| `shap_single_task.py`, `representation_analysis.py` | Interpretability (SHAP) and shared-representation analysis |
| `visualize.py`, `plot_logreg_vs_mlp.py`, `stat_analysis.py` | Exploratory figures, result plots and statistical tests |

## Outputs

- `results/`: result tables (CSV), the tuned configuration (`best_config.json`) and saved model weights (`models/`)
- `figures/`: all generated plots
