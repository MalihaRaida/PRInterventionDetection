
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import mtl_model as M
from mtl_model import RESULTS, VAL_FOLD, MultiTaskNet, get_data, load_best, train_model

MODEL_DIR = RESULTS / "models"
ORDER = ["single_task", "mtl_outcome", "mtl_time", "full_mtl"]
LABEL = {"single_task": "Single-Task", "mtl_outcome": "MTL-Outcome",
         "mtl_time": "MTL-Time", "full_mtl": "Full MTL",
         "input": "Raw input (58)", "init": "Untrained trunk"}
THREADS = 8            # thread count of the final runs (affects float reductions)
N_PROBE_TRAIN = 40_000
N_CKA = 10_000
N_GRAD_BATCHES, GRAD_BS = 30, 512


def ckpt(model: str, seed: int):
    return MODEL_DIR / f"{model}__{seed}.pt"


def build(model: str, seed: int, cfg, weights, n_features: int) -> MultiTaskNet:
    """Same construction as train_model (seed set right before building => same init)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tasks = [t for t, w in weights[model].items() if w > 0]
    return MultiTaskNet(n_features, tasks, cfg.hidden, cfg.head_dim, cfg.dropout)


# --------------------------------------------------------------------------------------
# Stage 1: retrain and save
# --------------------------------------------------------------------------------------
def train(models: list[str], seeds: list[int]) -> None:
    torch.set_num_threads(THREADS)
    MODEL_DIR.mkdir(exist_ok=True)
    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    ref = pd.read_csv(RESULTS / "final_runs.csv").set_index(["model", "seed"])
    rows = []
    for m in models:
        for s in seeds:
            if ckpt(m, s).exists():
                continue
            net, info = train_model(m, weights[m], cfg, data, s)
            ev = M.evaluate(net, data, "test")
            r = ref.loc[(m, s)]
            diff = max(abs(ev["intervention_f1"] - r["test_intervention_f1"]),
                       abs(ev["intervention_auc"] - r["test_intervention_auc"]))
            torch.save({"state_dict": net.state_dict(), "info": info}, ckpt(m, s))
            row = {"model": m, "seed": s, "best_epoch": info["best_epoch"],
                   "test_f1": ev["intervention_f1"], "test_auc": ev["intervention_auc"],
                   "max_abs_diff_vs_final_runs": diff, "reproduced": diff < 1e-9}
            rows.append(row)
            print(f"{m:12s} seed {s:4d} epoch {info['best_epoch']:3d} f1 {row['test_f1']:.4f} "
                  f"auc {row['test_auc']:.4f} diff {diff:.2e} ({info['train_seconds']}s)",
                  flush=True)
    if rows:
        path = RESULTS / "repr_train_check.csv"
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


# --------------------------------------------------------------------------------------
# Stage 2: analysis
# --------------------------------------------------------------------------------------
@torch.no_grad()
def reps(net: MultiTaskNet, X: torch.Tensor) -> dict[str, np.ndarray]:
    net.eval()
    h1 = net.shared[1](net.shared[0](X))             # Linear -> ReLU (dropout is a no-op)
    h2 = net.shared[4](net.shared[3](h1))
    return {"layer1": h1.numpy(), "layer2": h2.numpy()}


def probe(Ztr, Zte, ytr: dict, yte: dict) -> dict[str, float]:
    sc = StandardScaler().fit(Ztr)
    Ztr, Zte = sc.transform(Ztr), sc.transform(Zte)
    out = {}
    for t in ("intervention", "outcome"):
        clf = LogisticRegression(max_iter=3000).fit(Ztr, ytr[t])
        out[f"{t}_auc"] = roc_auc_score(yte[t], clf.predict_proba(Zte)[:, 1])
    reg = Ridge(alpha=1.0).fit(Ztr, ytr["time"])
    out["time_r2"] = r2_score(yte["time"], reg.predict(Zte))
    return out


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    num = np.linalg.norm(Y.T @ X) ** 2
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(num / den) if den > 0 else float("nan")


def grad_alignment(net, weights_m: dict, losses: dict, X, T, batches) -> list[dict]:
    net.train()          # gradients as seen during training (dropout on, fixed seed below)
    shared = [p for p in net.shared.parameters()]
    rows = []
    for b, idx in enumerate(batches):
        torch.manual_seed(10_000 + b)
        out = net(X[idx])
        g = {}
        for t in losses:
            lt = losses[t](out[t], T[t][idx])
            gr = torch.autograd.grad(lt, shared, retain_graph=True)
            g[t] = torch.cat([x.flatten() for x in gr])
        for t in g:
            if t == "intervention":
                continue
            gi, ga = g["intervention"], g[t]
            rows.append({"batch": b, "aux": t,
                         "cosine": float(torch.nn.functional.cosine_similarity(gi, ga, dim=0)),
                         "norm_ratio": float(weights_m[t] * ga.norm() / gi.norm())})
    return rows


def analyze(seeds: list[int]) -> None:
    torch.set_num_threads(THREADS)
    cfg, weights = load_best()
    data = get_data(VAL_FOLD, with_test=True)
    rng = np.random.default_rng(0)
    n_tr, n_te = len(data.X["train"]), len(data.X["test"])
    tr_idx = np.sort(rng.choice(n_tr, N_PROBE_TRAIN, replace=False))
    cka_idx = np.sort(rng.choice(n_te, N_CKA, replace=False))
    Xtr, Xte = data.X["train"][tr_idx], data.X["test"]
    ytr = {t: data.t["train"][t].numpy()[tr_idx] for t in ("intervention", "outcome", "time")}
    yte = {t: data.t["test"][t].numpy() for t in ("intervention", "outcome", "time")}

    nets, R = {}, {}
    for m in ORDER:
        for s in seeds:
            net = build(m, s, cfg, weights, data.n_features)
            net.load_state_dict(torch.load(ckpt(m, s))["state_dict"])
            nets[(m, s)] = net
            R[(m, s)] = {"train": reps(net, Xtr), "test": reps(net, Xte)}
    for s in seeds:          # untrained trunk (identical for every config with this seed)
        net = build("single_task", s, cfg, weights, data.n_features)
        R[("init", s)] = {"train": reps(net, Xtr), "test": reps(net, Xte)}

    # 0. sanity: reloaded models reproduce the logged test F1
    ref = pd.read_csv(RESULTS / "final_runs.csv").set_index(["model", "seed"])
    for (m, s), net in nets.items():
        p = net.predict(Xte)["intervention"].numpy()
        f1 = f1_score(yte["intervention"], (p >= 0.5).astype(int))
        assert abs(f1 - ref.loc[(m, s), "test_intervention_f1"]) < 1e-9, (m, s, f1)
    print("reloaded checkpoints reproduce final_runs.csv")

    # 1. probes
    rows = [{"model": "input", "seed": -1, "layer": "input",
             **probe(Xtr.numpy(), Xte.numpy(), ytr, yte)}]
    for (m, s), r in R.items():
        for layer in ("layer1", "layer2"):
            rows.append({"model": m, "seed": s, "layer": layer,
                         **probe(r["train"][layer], r["test"][layer], ytr, yte)})
        print(f"probe {m:12s} seed {s}", flush=True)
    pr = pd.DataFrame(rows)
    pr.to_csv(RESULTS / "repr_probe.csv", index=False)

    # 2. CKA
    rows = []
    for layer in ("layer1", "layer2"):
        Z = {k: v["test"][layer][cka_idx] for k, v in R.items()}
        for s in seeds:
            for m in ORDER[1:] + ["init"]:
                rows.append({"layer": layer, "kind": "vs single_task (same seed)", "a": m,
                             "b": "single_task", "seed_a": s, "seed_b": s,
                             "cka": cka(Z[(m, s)], Z[("single_task", s)])})
            rows.append({"layer": layer, "kind": "outcome vs time (same seed)",
                         "a": "mtl_outcome", "b": "mtl_time", "seed_a": s, "seed_b": s,
                         "cka": cka(Z[("mtl_outcome", s)], Z[("mtl_time", s)])})
        for m in ORDER:
            for i, s1 in enumerate(seeds):
                for s2 in seeds[i + 1:]:
                    rows.append({"layer": layer, "kind": "seed vs seed (same model)", "a": m,
                                 "b": m, "seed_a": s1, "seed_b": s2,
                                 "cka": cka(Z[(m, s1)], Z[(m, s2)])})
    ck = pd.DataFrame(rows)
    ck.to_csv(RESULTS / "repr_cka.csv", index=False)

    # 3. gradient alignment
    gen = np.random.default_rng(1)
    batches = [torch.tensor(gen.choice(n_tr, GRAD_BS, replace=False))
               for _ in range(N_GRAD_BATCHES)]
    X, T = data.X["train"], data.t["train"]
    rows = []
    for m in ORDER[1:]:
        losses = M.make_losses(weights[m], data.y["train"])
        for s in seeds:
            for state in ("init", "trained"):
                net = build(m, s, cfg, weights, data.n_features)
                if state == "trained":
                    net.load_state_dict(torch.load(ckpt(m, s))["state_dict"])
                for r in grad_alignment(net, weights[m], losses, X, T, batches):
                    rows.append({"model": m, "seed": s, "state": state, **r})
    gr = pd.DataFrame(rows)
    gr.to_csv(RESULTS / "repr_grad.csv", index=False)

    # 4. unit usage (layer 2)
    rows = []
    for (m, s), r in R.items():
        z = r["test"]["layer2"]
        rows.append({"model": m, "seed": s, "dead_units": int((z.max(0) <= 0).sum()),
                     "units": z.shape[1], "mean_active_frac": float((z > 0).mean())})
    un = pd.DataFrame(rows)
    un.to_csv(RESULTS / "repr_units.csv", index=False)

    tables(pr, ck, gr, un)
    figure(pr, ck, gr)


def ms(g: pd.Series, fmt="{:.4f}") -> str:
    return (fmt + " ± " + fmt).format(g.mean(), g.std()) if len(g) > 1 else fmt.format(g.mean())


def tables(pr, ck, gr, un) -> None:
    pd.set_option("display.width", 200)
    rows = []
    for layer in ("input", "layer1", "layer2"):
        for m in (["input"] if layer == "input" else ["init"] + ORDER):
            g = pr[(pr.model == m) & (pr.layer == layer)]
            rows.append({"Layer": layer, "Representation": LABEL[m],
                         "Intervention AUC": ms(g.intervention_auc),
                         "Outcome AUC": ms(g.outcome_auc), "Time R² (log)": ms(g.time_r2)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "repr_probe_table.csv", index=False)
    print("\nLinear probes (test; mean ± std over seeds)\n" + t.to_string(index=False))

    rows = []
    for layer in ("layer1", "layer2"):
        c = ck[ck.layer == layer]
        floor = c[(c.kind == "seed vs seed (same model)") & (c.a == "single_task")].cka
        rows.append({"Layer": layer, "Comparison": "Single-Task seed vs seed (noise floor)",
                     "CKA": ms(floor)})
        for m in ORDER[1:] + ["init"]:
            g = c[(c.kind == "vs single_task (same seed)") & (c.a == m)].cka
            rows.append({"Layer": layer, "Comparison": f"{LABEL[m]} vs Single-Task", "CKA": ms(g)})
        g = c[c.kind == "outcome vs time (same seed)"].cka
        rows.append({"Layer": layer, "Comparison": "MTL-Outcome vs MTL-Time", "CKA": ms(g)})
        for m in ORDER[1:]:
            g = c[(c.kind == "seed vs seed (same model)") & (c.a == m)].cka
            rows.append({"Layer": layer, "Comparison": f"{LABEL[m]} seed vs seed", "CKA": ms(g)})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "repr_cka_table.csv", index=False)
    print("\nLinear CKA (test sample of 10,000 PRs)\n" + t.to_string(index=False))

    per_seed = gr.groupby(["model", "aux", "state", "seed"]).agg(
        cosine=("cosine", "mean"), conflict=("cosine", lambda x: (x < 0).mean()),
        norm_ratio=("norm_ratio", "mean")).reset_index()
    rows = []
    for (m, a, st), g in per_seed.groupby(["model", "aux", "state"], sort=False):
        rows.append({"Model": LABEL[m], "Aux task": a, "State": st,
                     "cos(∇L_I, ∇L_aux)": ms(g.cosine), "Conflicting batches": ms(g.conflict, "{:.2f}"),
                     "λ·|∇L_aux| / |∇L_I|": ms(g.norm_ratio, "{:.3f}")})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "repr_grad_table.csv", index=False)
    print("\nGradient alignment on shared-trunk parameters (30 batches x 512)\n" + t.to_string(index=False))

    u = un.groupby("model").agg(dead=("dead_units", "mean"), active=("mean_active_frac", "mean"))
    print("\nLayer-2 unit usage (of 64 units; mean over seeds)\n" + u.round(3).to_string())


def figure(pr, ck, gr) -> None:
    import matplotlib.pyplot as plt
    import visualize as V
    colors = {"init": V.NEUTRAL, "single_task": V.BLUE, "mtl_outcome": V.ORANGE,
              "mtl_time": V.AQUA, "full_mtl": "#7b5cd6"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    # (a) probes, layer 2
    ax = axes[0]
    p = pr[pr.layer == "layer2"]
    targets = [("intervention_auc", "Intervention\nROC-AUC"), ("outcome_auc", "Outcome\nROC-AUC"),
               ("time_r2", "Time R²\n(log hours)")]
    models = ["init"] + ORDER
    w = 0.16
    for i, m in enumerate(models):
        g = p[p.model == m]
        x = np.arange(len(targets)) + (i - 2) * w
        ax.bar(x, [g[c].mean() for c, _ in targets], w * 0.92,
               yerr=[g[c].std() for c, _ in targets], color=colors[m], label=LABEL[m],
               capsize=2, error_kw={"lw": 0.8})
    inp = pr[pr.model == "input"].iloc[0]
    for j, (c, _) in enumerate(targets):
        ax.hlines(inp[c], j - 0.45, j + 0.45, colors=V.TEXT, linestyles="--", lw=1)
    ax.plot([], [], "--", color=V.TEXT, lw=1, label="Raw input features")
    ax.set_xticks(range(len(targets)), [l for _, l in targets])
    ax.set_ylim(0, 0.9)
    ax.grid(axis="x", visible=False)
    ax.set_title("Linear probes on the shared layer (64 units)")
    ax.set_ylabel("Test score of a linear probe")
    ax.legend(ncols=3, fontsize=8, loc="upper right")

    # (b) CKA vs single task, layer 2, with noise floor
    ax = axes[1]
    c = ck[ck.layer == "layer2"]
    items = [("Single-Task\n(other seed)", c[(c.kind == "seed vs seed (same model)") & (c.a == "single_task")].cka, colors["single_task"])]
    for m in ORDER[1:]:
        items.append((LABEL[m].replace(" ", "\n", 1) if m == "full_mtl" else LABEL[m].replace("-", "-\n"),
                      c[(c.kind == "vs single_task (same seed)") & (c.a == m)].cka, colors[m]))
    items.append(("Untrained\ntrunk", c[(c.kind == "vs single_task (same seed)") & (c.a == "init")].cka, colors["init"]))
    for j, (lab, v, col) in enumerate(items):
        ax.bar(j, v.mean(), 0.7, yerr=v.std(), color=col, capsize=3, error_kw={"lw": 0.8})
        ax.text(j, v.mean() + 0.02, f"{v.mean():.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(items)), [l for l, _, _ in items], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title("Similarity to the Single-Task representation")
    ax.set_ylabel("Linear CKA, shared layer 2")

    # (c) gradient cosine
    ax = axes[2]
    per_seed = gr.groupby(["model", "aux", "state", "seed"]).cosine.mean().reset_index()
    combos = [("mtl_outcome", "outcome"), ("full_mtl", "outcome"), ("mtl_time", "time"), ("full_mtl", "time")]
    for j, (m, a) in enumerate(combos):
        for k, (st, alpha) in enumerate([("init", 0.45), ("trained", 1.0)]):
            v = per_seed[(per_seed.model == m) & (per_seed.aux == a) & (per_seed.state == st)].cosine
            ax.bar(j + (k - 0.5) * 0.38, v.mean(), 0.35, yerr=v.std(), capsize=2,
                   color=colors[m] if m != "full_mtl" else (V.ORANGE if a == "outcome" else V.AQUA),
                   alpha=alpha, error_kw={"lw": 0.8}, label=None)
    ax.axhline(0, color=V.TEXT_2, lw=0.8)
    ax.set_xticks(range(len(combos)),
                  ["Outcome\n(MTL-Outcome)", "Outcome\n(Full MTL)", "Time\n(MTL-Time)", "Time\n(Full MTL)"],
                  fontsize=9)
    ax.bar(0, 0, color=V.NEUTRAL, alpha=0.45, label="At initialisation")
    ax.bar(0, 0, color=V.NEUTRAL, alpha=1.0, label="Trained model")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Gradient alignment with intervention")
    ax.set_ylabel("cos(∇ intervention loss, ∇ aux loss)")
    fig.tight_layout()
    V.save(fig, "19_representation_analysis.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="RQ3 shared-representation analysis")
    ap.add_argument("stage", choices=["train", "analyze"])
    ap.add_argument("--model", nargs="+", choices=ORDER, default=ORDER)
    ap.add_argument("--seeds", type=int, nargs="+", default=M.SEEDS)
    args = ap.parse_args()
    if args.stage == "train":
        train(args.model, args.seeds)
    else:
        analyze(args.seeds)


if __name__ == "__main__":
    main()
