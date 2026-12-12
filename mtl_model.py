import argparse
import itertools
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             precision_score, recall_score, roc_auc_score)
from torch import nn

from preprocess import build_preprocessor, load_dataset

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

IMBALANCE_THRESHOLD = 0.40   # minority share below this -> weighted BCE
VAL_FOLD = 0                 # trainval fold used for early stopping in the final runs
SEEDS = [42, 123, 2026]

INTERVENTION, OUTCOME, TIME = "Intervention", "Outcome", "Resolution time(hour)"

# Step 5.2 / 5.3: which heads each model has, and the starting loss weights.
MODELS = {
    "single_task": {"intervention": 1.0, "outcome": 0.0, "time": 0.0},
    "mtl_outcome": {"intervention": 1.0, "outcome": 0.5, "time": 0.0},
    "mtl_time":    {"intervention": 1.0, "outcome": 0.0, "time": 0.5},
    "full_mtl":    {"intervention": 1.0, "outcome": 0.5, "time": 0.5},
}

# Step 6.2 search space.
GRID_LR = [1e-4, 1e-3]
GRID_HIDDEN = [(64, 32), (128, 64)]
GRID_DROPOUT = [0.2, 0.3, 0.5]
GRID_BATCH = [32, 64, 128]
GRID_AUX = [0.1, 0.5, 1.0]


@dataclass(frozen=True)
class Config:
    """Training hyperparameters (Step 6.1 initial values)."""
    lr: float = 1e-3
    hidden: tuple[int, int] = (128, 64)
    head_dim: int = 32
    dropout: float = 0.3
    batch_size: int = 64
    weight_decay: float = 1e-4
    max_epochs: int = 100
    patience: int = 10


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class MultiTaskNet(nn.Module):
    def __init__(self, n_features: int, tasks: list[str], hidden=(128, 64),
                 head_dim: int = 32, dropout: float = 0.3):
        super().__init__()
        h1, h2 = hidden
        self.shared = nn.Sequential(
            nn.Linear(n_features, h1), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(),
        )
        # One task-specific hidden layer + single output neuron per active task.
        # intervention / outcome output raw logits, time is a linear regression output.
        self.heads = nn.ModuleDict({
            t: nn.Sequential(nn.Linear(h2, head_dim), nn.ReLU(), nn.Linear(head_dim, 1))
            for t in tasks
        })

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.shared(x)
        return {t: head(h).squeeze(-1) for t, head in self.heads.items()}

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Inference: sigmoid probabilities for classification heads, raw value for time."""
        self.eval()
        out = self(x)
        return {t: (v if t == "time" else torch.sigmoid(v)) for t, v in out.items()}


class TimeScaler:
    """Resolution-time transform: log1p(hours), then z-score with training statistics."""

    def fit(self, hours: np.ndarray) -> "TimeScaler":
        z = np.log1p(np.clip(hours, 0, None))
        self.mu, self.sd = float(z.mean()), float(z.std())
        return self

    def transform(self, hours: np.ndarray) -> np.ndarray:
        return (np.log1p(np.clip(hours, 0, None)) - self.mu) / self.sd

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.expm1(z * self.sd + self.mu)


def pos_weight_if_imbalanced(y: np.ndarray) -> torch.Tensor | None:
    pos = float(y.mean())
    if min(pos, 1 - pos) < IMBALANCE_THRESHOLD:
        return torch.tensor((1 - pos) / pos, dtype=torch.float32)
    return None


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
@dataclass
class Split:
    X: dict[str, torch.Tensor]        # "train", "val", optional "test"
    y: dict[str, pd.DataFrame]        # raw targets per part
    t: dict[str, dict[str, torch.Tensor]]   # training-ready targets per part
    scaler: TimeScaler
    n_features: int


_SPLIT_CACHE: dict = {}


def get_data(val_fold: int, with_test: bool) -> Split:
    """Train = trainval folds != val_fold, val = val_fold, test = test split (optional)."""
    key = (val_fold, with_test)
    if key in _SPLIT_CACHE:
        return _SPLIT_CACHE[key]
    df = load_dataset()
    trainval = df[df["split"] == "trainval"]
    parts = {"train": trainval[trainval["fold"] != val_fold],
             "val": trainval[trainval["fold"] == val_fold]}
    if with_test:
        parts["test"] = df[df["split"] == "test"]

    pre = build_preprocessor()
    pre.fit(parts["train"])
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
    split = Split(X, y, t, scaler, X["train"].shape[1])
    _SPLIT_CACHE[key] = split
    return split


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def make_losses(weights: dict[str, float], y_train: pd.DataFrame) -> dict[str, nn.Module]:
    losses = {}
    if weights["intervention"] > 0:
        losses["intervention"] = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight_if_imbalanced(y_train[INTERVENTION].to_numpy()))
    if weights["outcome"] > 0:
        losses["outcome"] = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight_if_imbalanced(y_train[OUTCOME].to_numpy()))
    if weights["time"] > 0:
        losses["time"] = nn.L1Loss()   # MAE on the transformed target
    return losses


def evaluate(model: MultiTaskNet, data: Split, part: str) -> dict[str, float]:
    p = {k: v.numpy() for k, v in model.predict(data.X[part]).items()}
    y = data.y[part]
    res = {}
    for task, col in [("intervention", INTERVENTION), ("outcome", OUTCOME)]:
        if task not in p:
            continue
        true, prob = y[col].to_numpy(), p[task]
        pred = (prob >= 0.5).astype(int)
        res[f"{task}_f1"] = f1_score(true, pred, zero_division=0)
        res[f"{task}_precision"] = precision_score(true, pred, zero_division=0)
        res[f"{task}_recall"] = recall_score(true, pred, zero_division=0)
        res[f"{task}_acc"] = accuracy_score(true, pred)
        res[f"{task}_auc"] = roc_auc_score(true, prob)
    if "time" in p:
        hours = y[TIME].to_numpy()
        pred_h = data.scaler.inverse(p["time"])
        res["time_mae_transformed"] = float(np.abs(
            data.scaler.transform(hours) - p["time"]).mean())
        res["time_mae_hours"] = mean_absolute_error(hours, pred_h)
        res["time_medae_hours"] = float(np.median(np.abs(hours - pred_h)))
    return res


def train_model(model_name: str, weights: dict[str, float], cfg: Config, data: Split,
                seed: int, verbose: bool = False) -> tuple[MultiTaskNet, dict]:
    """Train one model; early stopping on validation intervention F1. Returns the best
    model (restored to its best epoch) and a dict with the training summary."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    tasks = [t for t, w in weights.items() if w > 0]
    model = MultiTaskNet(data.n_features, tasks, cfg.hidden, cfg.head_dim, cfg.dropout)
    losses = make_losses(weights, data.y["train"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    X, T = data.X["train"], data.t["train"]
    n = len(X)
    best_f1, best_epoch, best_state, bad = -1.0, 0, None, 0
    t0 = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            out = model(X[idx])
            loss = sum(weights[t] * losses[t](out[t], T[t][idx]) for t in tasks)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        val_f1 = evaluate(model, data, "val")["intervention_f1"]
        if verbose:
            print(f"    epoch {epoch:3d}  train_loss={total / n:.4f}  val_int_f1={val_f1:.4f}")
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, bad = val_f1, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    info = {"model": model_name, "seed": seed, "best_epoch": best_epoch,
            "epochs_run": epoch, "train_seconds": round(time.time() - t0, 1),
            **{f"lambda_{t}": w for t, w in weights.items()}}
    return model, info


def run(model_name: str, weights: dict, cfg: Config, folds: list[int], seeds: list[int],
        with_test: bool = False, verbose: bool = False) -> list[dict]:
    rows = []
    for fold in folds:
        data = get_data(fold, with_test)
        for seed in seeds:
            model, info = train_model(model_name, weights, cfg, data, seed, verbose)
            row = {**info, "val_fold": fold, **asdict(cfg)}
            row.update({f"val_{k}": v for k, v in evaluate(model, data, "val").items()})
            if with_test:
                row.update({f"test_{k}": v for k, v in evaluate(model, data, "test").items()})
            print(f"  {model_name:12s} fold={fold} seed={seed:4d} lr={cfg.lr:g} "
                  f"hidden={cfg.hidden} drop={cfg.dropout} bs={cfg.batch_size} "
                  f"lambdas={tuple(weights.values())} -> val_int_f1={row['val_intervention_f1']:.4f}"
                  f" (best epoch {info['best_epoch']}, {info['train_seconds']}s)", flush=True)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------
def _append(path: Path, rows: list[dict]) -> None:
    """Append rows, rewriting the file when the column set changes (models with
    different heads report different metric columns; a plain mode="a" append would
    leave rows longer than the header and make the CSV unreadable)."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        if list(new.columns) != list(old.columns):
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            return
    new.to_csv(path, mode="a", header=not path.exists(), index=False)


def _done(path: Path, keys: list[str]) -> set:
    """Configs already in a results CSV (lets an interrupted stage resume)."""
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(map(tuple, df[keys].astype(str).to_numpy()))


def tune_arch(folds: list[int], seeds: list[int]) -> Config:
    """Stage 1: architecture / optimisation grid on the single-task model."""
    path = RESULTS / "tune_arch.csv"
    keys = ["lr", "hidden", "dropout", "batch_size", "val_fold", "seed"]
    done = _done(path, keys)
    grid = list(itertools.product(GRID_LR, GRID_HIDDEN, GRID_DROPOUT, GRID_BATCH))
    print(f"Stage 1: {len(grid)} configs x {len(folds)} folds x {len(seeds)} seeds")
    for lr, hidden, dropout, bs in grid:
        cfg = Config(lr=lr, hidden=hidden, dropout=dropout, batch_size=bs)
        todo_folds = [f for f in folds if any(
            (str(lr), str(hidden), str(dropout), str(bs), str(f), str(s)) not in done
            for s in seeds)]
        for f in todo_folds:
            todo_seeds = [s for s in seeds if (str(lr), str(hidden), str(dropout), str(bs),
                                               str(f), str(s)) not in done]
            _append(path, run("single_task", MODELS["single_task"], cfg, [f], todo_seeds))

    df = pd.read_csv(path)
    df = df[df["val_fold"].isin(folds) & df["seed"].isin(seeds)]
    summary = (df.groupby(["lr", "hidden", "dropout", "batch_size"])["val_intervention_f1"]
                 .agg(["mean", "std", "count"]).sort_values("mean", ascending=False))
    print("\nStage 1 ranking (validation intervention F1):")
    print(summary.head(10).to_string())
    lr, hidden, dropout, bs = summary.index[0]
    best = Config(lr=float(lr), hidden=tuple(json.loads(hidden.replace("(", "[").replace(")", "]"))),
                  dropout=float(dropout), batch_size=int(bs))
    print(f"Best architecture: {best}")
    return best


def tune_aux(cfg: Config, folds: list[int], seeds: list[int]) -> dict[str, dict]:
    """Stage 2: architecture fixed, tune the auxiliary loss weight of each MTL model."""
    path = RESULTS / "tune_aux.csv"
    keys = ["model", "lambda_outcome", "lambda_time", "val_fold", "seed"]
    done = _done(path, keys)
    mtl = [m for m in MODELS if m != "single_task"]
    print(f"\nStage 2: {len(mtl)} models x {len(GRID_AUX)} aux weights "
          f"x {len(folds)} folds x {len(seeds)} seeds  (arch: {cfg})")
    for name in mtl:
        for aux in GRID_AUX:
            w = {t: (aux if (t != "intervention" and v > 0) else v)
                 for t, v in MODELS[name].items()}
            for f in folds:
                todo = [s for s in seeds if (name, str(w["outcome"]), str(w["time"]),
                                             str(f), str(s)) not in done]
                if todo:
                    rows = run(name, w, cfg, [f], todo)
                    _append(path, rows)

    df = pd.read_csv(path)
    df = df[df["val_fold"].isin(folds) & df["seed"].isin(seeds)
            & (df["lr"] == cfg.lr) & (df["hidden"] == str(cfg.hidden))
            & (df["dropout"] == cfg.dropout) & (df["batch_size"] == cfg.batch_size)]
    summary = (df.groupby(["model", "lambda_outcome", "lambda_time"])["val_intervention_f1"]
                 .agg(["mean", "std", "count"]).reset_index())
    print("\nStage 2 results (validation intervention F1):")
    print(summary.to_string(index=False))
    best = {"single_task": dict(MODELS["single_task"])}
    for name in mtl:
        r = summary[summary["model"] == name].sort_values("mean", ascending=False).iloc[0]
        best[name] = {"intervention": 1.0, "outcome": float(r["lambda_outcome"]),
                      "time": float(r["lambda_time"])}
    return best


def final(cfg: Config, weights: dict[str, dict], seeds: list[int]) -> None:
    """Train each of the four models with every seed; report on the test split."""
    print(f"\nFinal: train on trainval folds != {VAL_FOLD}, early-stop on fold {VAL_FOLD}, "
          f"evaluate on test. arch: {cfg}")
    rows = []
    for name in MODELS:
        rows += run(name, weights[name], cfg, [VAL_FOLD], seeds, with_test=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS / "final_runs.csv", index=False)

    metrics = [c for c in runs.columns if c.startswith(("val_", "test_")) and c != "val_fold"]
    summary = runs.groupby("model", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.to_csv(RESULTS / "final_summary.csv")

    show = ["test_intervention_f1", "test_intervention_auc", "test_intervention_acc",
            "test_outcome_f1", "test_outcome_auc", "test_time_mae_hours",
            "test_time_medae_hours"]
    table = pd.DataFrame(index=runs["model"].unique())
    for m in show:
        if m in runs:
            g = runs.groupby("model")[m]
            table[m.removeprefix("test_")] = (g.mean().map("{:.4f}".format) + " ± "
                                              + g.std().map("{:.4f}".format))
    print(f"\nTest results, mean ± std over seeds {seeds}:")
    print(table.fillna("—").to_string())


def load_best() -> tuple[Config, dict]:
    path = RESULTS / "best_config.json"
    if not path.exists():
        print("No results/best_config.json; using the initial hyperparameters and weights.")
        return Config(), MODELS
    best = json.loads(path.read_text())
    cfg = Config(**{**best["config"], "hidden": tuple(best["config"]["hidden"])})
    return cfg, best["weights"]


def save_best(cfg: Config, weights: dict) -> None:
    (RESULTS / "best_config.json").write_text(
        json.dumps({"config": asdict(cfg), "weights": weights}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["tune-arch", "tune-aux", "final", "all", "train"])
    ap.add_argument("--folds", type=int, nargs="+", default=[0],
                    help="CV folds used as validation during tuning (default: 0)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="tuning default: 42; final default: 42 123 2026")
    ap.add_argument("--model", choices=list(MODELS), default="full_mtl")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    tune_seeds = args.seeds or [42]
    final_seeds = args.seeds or SEEDS

    if args.stage == "train":
        cfg, weights = load_best()
        data = get_data(args.fold, with_test=False)
        model, info = train_model(args.model, weights[args.model], cfg, data, args.seed,
                                  verbose=True)
        print(info)
        for k, v in evaluate(model, data, "val").items():
            print(f"  val_{k:24s} {v:.4f}")
        return

    if args.stage in ("tune-arch", "all"):
        cfg = tune_arch(args.folds, tune_seeds)
        save_best(cfg, MODELS)
    if args.stage in ("tune-aux", "all"):
        cfg, _ = load_best()
        weights = tune_aux(cfg, args.folds, tune_seeds)
        save_best(cfg, weights)
    if args.stage in ("final", "all"):
        cfg, weights = load_best()
        final(cfg, weights, final_seeds)


if __name__ == "__main__":
    main()
