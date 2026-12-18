#!/usr/bin/env python3
from pathlib import Path
from types import SimpleNamespace
import argparse
import importlib.util
import numpy as np
import pandas as pd
import torch

from blumecapel.paths import ROOT

GAMMAS_28 = [
    0.25, 0.5, 0.75,
    1.0, 1.25, 1.5, 1.75,
    2.0, 2.25, 2.5, 2.75,
    3.0, 3.25, 3.5, 3.75,
    4.0, 4.25, 4.5, 4.75,
    5.0, 5.5, 6.0, 7.0, 8.0,
    9.0, 10.0, 12.0, 15.0,
]

def load_train_bc(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find train_bc.py: {path}")

    spec = importlib.util.spec_from_file_location("train_bc_core", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = ["make_init", "bc_loss", "evaluate_state", "minibatch_or_fullbatch", "relerr_np"]
    for name in required:
        if not hasattr(mod, name):
            raise AttributeError(f"train_bc.py missing required function: {name}")

    return mod

def core_args(args, gamma):
    return SimpleNamespace(
        gamma=float(gamma),
        delta=float(args.delta),

        init_b=args.init_b,
        init_b_value=float(args.init_b_value),
        init_b_noise=float(args.init_b_noise),

        init_a=args.init_a,
        init_a_value=float(args.init_a_value),
        init_a_noise=float(args.init_a_noise),

        init_c=args.init_c,
        init_c_value=float(args.init_c_value),
        init_c_noise=float(args.init_c_noise),

        steps=int(args.steps_per_gamma),
        lr=float(args.lr),
        lr_final=float(args.lr_final),
        eval_every=int(args.eval_every),

        batch_size=int(args.batch_size),
        drop_tail_below=int(args.drop_tail_below),

        w_floor=float(args.w_floor),
        w_floor_tau=float(args.w_floor_tau),

        device=args.device,

        save_diagnostics=False,
        diagnostic_every=0,
        diagnostic_print=False,
        select_metric="hardval",
    )

def set_seed(seed, device):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device) == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_state(b, a, c):
    return b.detach().clone(), a.detach().clone(), c.detach().clone()

def restore_state(b, a, c, state):
    with torch.no_grad():
        b.copy_(state[0])
        a.copy_(state[1])
        c.copy_(state[2])

def better_candidate(row, old):
    if old is None:
        return True
    key_new = (row["val_hard_err"], row["K_dist"], row["train_hard_err"], row["gamma_idx"], row["step"])
    key_old = (old["val_hard_err"], old["K_dist"], old["train_hard_err"], old["gamma_idx"], old["step"])
    return key_new < key_old

def update_targetK_best(best_by_targetK, row, targetK_max):
    K = int(row["K"])
    for targetK in range(1, targetK_max + 1):
        Kdist = abs(K - targetK)
        if Kdist > 1:
            continue
        r = dict(row)
        r["targetK"] = int(targetK)
        r["K_dist"] = float(Kdist)
        old = best_by_targetK.get(targetK)
        if better_candidate(r, old):
            best_by_targetK[targetK] = r


def f1_from_sets(pred, true):
    pred = set(int(x) for x in pred)
    true = set(int(x) for x in true)
    tp = len(pred & true)
    fp = len(pred - true)
    fn = len(true - pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return tp, fp, fn, prec, rec, f1

def support_metrics_from_eff(eff, hardK, active_idx, block_id):
    hardK = int(max(0, min(int(hardK), len(eff))))
    if hardK <= 0:
        support = []
    else:
        support = np.argsort(-np.abs(eff))[:hardK].astype(int).tolist()

    active_idx = [int(x) for x in active_idx]
    tp, fp, fn, prec, rec, f1 = f1_from_sets(support, active_idx)

    support_blocks = sorted(set(int(block_id[j]) for j in support)) if len(support) else []
    active_blocks = sorted(set(int(block_id[j]) for j in active_idx))
    btp, bfp, bfn, bprec, brec, bf1 = f1_from_sets(support_blocks, active_blocks)

    return {
        "support_idx": ",".join(map(str, support)),
        "support_blocks": ",".join(map(str, support_blocks)),
        "true_active_idx": ",".join(map(str, active_idx)),
        "true_active_blocks": ",".join(map(str, active_blocks)),
        "exact_tp": tp,
        "exact_fp": fp,
        "exact_fn": fn,
        "exact_precision": prec,
        "exact_recall": rec,
        "exact_f1": f1,
        "block_tp": btp,
        "block_fp": bfp,
        "block_fn": bfn,
        "block_precision": bprec,
        "block_recall": brec,
        "block_f1": bf1,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--M", type=int, required=True)
    p.add_argument("--repeat", type=int, required=True)
    p.add_argument("--path-seed", type=int, required=True)
    p.add_argument("--direction", choices=["forward", "backward"], required=True)

    p.add_argument("--train-bc-py", default=str(ROOT / "blumecapel/bc.py"))
    p.add_argument("--data-npz", required=True)
    p.add_argument("--outdir", required=True)

    p.add_argument("--steps-per-gamma", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--targetK-max", type=int, default=50)

    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--init-b", default="u", choices=["u", "zero", "const", "pol"])
    p.add_argument("--init-b-value", type=float, default=0.2)
    p.add_argument("--init-b-noise", type=float, default=0.0)
    p.add_argument("--init-a", default="u", choices=["u", "zero", "const", "pol"])
    p.add_argument("--init-a-value", type=float, default=0.2)
    p.add_argument("--init-a-noise", type=float, default=0.0)
    p.add_argument("--init-c", default="u", choices=["u", "zero", "const", "pol"])
    p.add_argument("--init-c-value", type=float, default=0.2)
    p.add_argument("--init-c-noise", type=float, default=0.0)

    p.add_argument("--batch-size", type=int, default=999999)
    p.add_argument("--drop-tail-below", type=int, default=2)
    p.add_argument("--w-floor", type=float, default=0.01)
    p.add_argument("--w-floor-tau", type=float, default=1e-3)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--lr-final", type=float, default=1e-5)
    p.add_argument("--base-seed", type=int, default=26061530)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    data_npz = Path(args.data_npz)
    if not data_npz.exists():
        raise FileNotFoundError(data_npz)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    out = outdir / (
        f"BCfwdbwd_extvalRestore_{args.dataset}_M{args.M}_"
        f"rep{args.repeat:03d}_seed{args.path_seed:02d}_{args.direction}.csv"
    )
    if out.exists() and out.stat().st_size > 0:
        print("SKIP existing:", out, flush=True)
        return

    core = load_train_bc(args.train_bc_py)
    D = np.load(data_npz, allow_pickle=True)

    active_idx = D["active_idx"][args.repeat].astype(int) if "active_idx" in D.files and D["active_idx"].ndim == 2 else D["active_idx"].astype(int)
    block_id = D["block_id"].astype(int) if "block_id" in D.files else np.arange(D["X"].shape[-1], dtype=int)

    Xtr_np = D["X"][args.repeat].astype(np.float32)
    ytr_np = D["y"][args.repeat].astype(np.float32)
    Xval_np = D["Xvalid"][args.repeat].astype(np.float32)
    yval_np = D["yvalid"][args.repeat].astype(np.float32)
    Xtest_np = D["Xtest"][args.repeat].astype(np.float32)
    ytest_np = D["ytest"][args.repeat].astype(np.float32)

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")

    seed_raw = args.base_seed + 100000 * args.path_seed + args.repeat
    seed = int(seed_raw % (2**32 - 1))
    set_seed(seed, device)

    Xtr_t = torch.tensor(Xtr_np, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr_np, dtype=torch.float32, device=device)

    init_args = core_args(args, gamma=GAMMAS_28[0])
    b, a, c = core.make_init(Xtr_np.shape[1], device, init_args)

    gamma_order = list(GAMMAS_28)
    if args.direction == "backward":
        gamma_order = list(reversed(gamma_order))

    best_by_targetK = {}

    print("=" * 100, flush=True)
    print("BC fwd-bwd extval restore worker", flush=True)
    print("dataset:", args.dataset, "M:", args.M, "repeat:", args.repeat, "path_seed:", args.path_seed, "direction:", args.direction, flush=True)
    print("data:", data_npz, flush=True)
    print("train:", Xtr_np.shape, "valid:", Xval_np.shape, "test:", Xtest_np.shape, flush=True)
    print("Uses train_bc.py:", args.train_bc_py, flush=True)
    print("gammas:", gamma_order, flush=True)
    print("steps_per_gamma:", args.steps_per_gamma, "eval_every:", args.eval_every, flush=True)
    print("=" * 100, flush=True)

    for gi, gamma in enumerate(gamma_order):
        cargs = core_args(args, gamma=gamma)

        opt = torch.optim.AdamW([b, a, c], lr=args.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps_per_gamma, eta_min=args.lr_final
        )
        mb_state = {}

        best_gamma_val = np.inf
        best_gamma_state = clone_state(b, a, c)
        best_gamma_step = 0
        best_gamma_K = None

        for step in range(1, args.steps_per_gamma + 1):
            Xb, yb = core.minibatch_or_fullbatch(
                Xtr_t, ytr_t, args.batch_size,
                drop_tail_below=args.drop_tail_below,
                state=mb_state,
            )

            opt.zero_grad(set_to_none=True)
            loss, m, pp, w, eff = core.bc_loss(
                Xb, yb, b, a, c,
                cargs.gamma, cargs.delta, cargs.w_floor, cargs.w_floor_tau
            )
            loss.backward()
            opt.step()
            scheduler.step()

            with torch.no_grad():
                a.clamp_(-20, 20)
                c.clamp_(-20, 20)
                b.clamp_(-30, 30)

            if step % args.eval_every == 0 or step == args.steps_per_gamma:
                E_train = core.evaluate_state(Xtr_t, ytr_t, Xtr_np, ytr_np, b, a, c, cargs)
                E_valid = core.evaluate_state(Xtr_t, ytr_t, Xval_np, yval_np, b, a, c, cargs)
                E_test = core.evaluate_state(Xtr_t, ytr_t, Xtest_np, ytest_np, b, a, c, cargs)

                row = {
                    "dataset": args.dataset,
                    "M": int(args.M),
                    "repeat_index": int(args.repeat),
                    "path_seed": int(args.path_seed),
                    "direction": args.direction,
                    "gamma_order_index": int(gi),
                    "gamma_idx": int(GAMMAS_28.index(float(gamma))),
                    "gamma": float(gamma),
                    "step": int(step),
                    "K": int(E_valid["hardK"]),
                    "n_eff": float(E_valid["n_eff"]),
                    "train_loss": float(E_train["loss"]),
                    "train_soft_err": float(E_train["err"]),
                    "train_hard_err": float(E_train["hard_err"]),
                    "val_soft_err": float(E_valid["err"]),
                    "val_hard_err": float(E_valid["hard_err"]),
                    "test_soft_err": float(E_test["err"]),
                    "test_err": float(E_test["hard_err"]),
                    "valid_n": int(Xval_np.shape[0]),
                    "test_n": int(Xtest_np.shape[0]),
                    "train_bc_py": str(args.train_bc_py),
                    "data_npz": str(data_npz),
                }

                row.update(support_metrics_from_eff(E_valid["eff"], E_valid["hardK"], active_idx, block_id))

                update_targetK_best(best_by_targetK, row, args.targetK_max)

                if E_valid["hard_err"] < best_gamma_val:
                    best_gamma_val = float(E_valid["hard_err"])
                    best_gamma_state = clone_state(b, a, c)
                    best_gamma_step = int(step)
                    best_gamma_K = int(E_valid["hardK"])

        restore_state(b, a, c, best_gamma_state)

        print(
            f"gamma done dataset={args.dataset} M={args.M} rep={args.repeat} "
            f"seed={args.path_seed} dir={args.direction} gamma={gamma} "
            f"best_step={best_gamma_step} best_val={best_gamma_val:.6g} best_K={best_gamma_K}",
            flush=True,
        )

    rows = [best_by_targetK[k] for k in sorted(best_by_targetK)]
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved:", out, "rows:", len(rows), flush=True)

if __name__ == "__main__":
    main()
