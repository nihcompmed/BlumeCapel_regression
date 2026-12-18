#!/usr/bin/env python3
"""
Stateful external-validation VG forward/backward worker.

Purpose
-------
Run VG in the same style as the final BC external-validation path runs:
  - fixed train/valid/test arrays from a prepared .npz
  - one dataset, one M, one repeat, one path seed, one direction
  - forward/backward gamma continuation
  - hard-pruned validation error used for target-K selection
  - save compact target-K rows
  - save w, m, p, alpha_eff, hard-pruned alpha_eff for the saved target-K models

For VG, p is not a model variable. We save p as NaN vector for compatibility with BC state files.
"""

from pathlib import Path
from types import SimpleNamespace
from blumecapel.paths import ROOT
import argparse
import importlib.util
import json
import numpy as np
import pandas as pd
import torch


def load_train_vg(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot find train_vg.py: {path}")
    spec = importlib.util.spec_from_file_location("train_vg_core", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    required = ["make_init", "vg_loss", "minibatch_or_fullbatch", "relerr_np"]
    for name in required:
        if not hasattr(mod, name):
            raise AttributeError(f"train_vg.py missing required function: {name}")
    return mod


def parse_gamma_grid(s):
    return [float(x) for x in str(s).replace(";", ",").split(",") if str(x).strip()]


def jdump(x):
    return json.dumps(x, separators=(",", ":"))


def relerr(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return float(np.sqrt(np.sum((y - pred) ** 2) / (np.sum(y ** 2) + 1e-30)))


def hard_eval(X, y, eff):
    n_eff = np.nan
    raise RuntimeError("unused")


def topk_hard_error(X, y, eff, K):
    K = int(max(1, min(K, eff.shape[0])))
    idx = np.argsort(-np.abs(eff))[:K]
    hard = np.zeros_like(eff)
    hard[idx] = eff[idx]
    return relerr(y, X @ hard), idx.astype(int), hard


def eval_state_np(Xtr, ytr, Xvalid, yvalid, Xtest, ytest, w_np, m_np):
    eff = w_np * m_np
    n_eff = float(np.sum(m_np))
    K = int(max(1, min(round(n_eff), eff.shape[0])))

    train_soft = relerr(ytr, Xtr @ eff)
    valid_soft = relerr(yvalid, Xvalid @ eff)
    test_soft = relerr(ytest, Xtest @ eff)

    train_hard, idx, hard_eff = topk_hard_error(Xtr, ytr, eff, K)
    valid_hard, _, _ = topk_hard_error(Xvalid, yvalid, eff, K)
    test_hard, _, _ = topk_hard_error(Xtest, ytest, eff, K)

    return {
        "eff": eff.astype(np.float32),
        "n_eff": n_eff,
        "K": int(K),
        "support_idx": idx.astype(int).tolist(),
        "hard_eff": hard_eff.astype(np.float32),
        "train_soft_err": float(train_soft),
        "val_soft_err": float(valid_soft),
        "test_soft_err": float(test_soft),
        "train_hard_err": float(train_hard),
        "val_hard_err": float(valid_hard),
        "test_err": float(test_hard),
        "test_hard_err": float(test_hard),
    }


def core_args(args, gamma):
    return SimpleNamespace(
        gamma=float(gamma),
        init_b=args.init_b,
        init_b_value=float(args.init_b_value),
        init_b_noise=float(args.init_b_noise),
        init_a=args.init_a,
        init_a_value=float(args.init_a_value),
        init_a_noise=float(args.init_a_noise),
        eps=float(args.eps),
        lr=float(args.lr),
        lr_final=float(args.lr_final),
        steps=int(args.steps_per_gamma),
        eval_every=int(args.eval_every),
        batch_size=int(args.batch_size),
        drop_tail_below=int(args.drop_tail_below),
        device=args.device,
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--dataset", required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--path-seed", type=int, required=True)
    ap.add_argument("--direction", choices=["forward", "backward"], required=True)

    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--train-vg-py", default=str(ROOT / "blumecapel/vg.py"))
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--state-outdir", required=True)

    ap.add_argument("--gamma-grid", default="0.25,0.5,0.75,1,1.5,2,2.5,3,4,5,6,8")
    ap.add_argument("--steps-per-gamma", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--targetK-max", type=int, default=25)

    ap.add_argument("--patience-steps", type=int, default=0)
    ap.add_argument("--min-steps-per-gamma", type=int, default=50)

    ap.add_argument("--init-b", default="normal")
    ap.add_argument("--init-b-value", type=float, default=1.0)
    ap.add_argument("--init-b-noise", type=float, default=0.0)
    ap.add_argument("--init-a", default="u")
    ap.add_argument("--init-a-value", type=float, default=0.2)
    ap.add_argument("--init-a-noise", type=float, default=0.0)

    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=999999)
    ap.add_argument("--drop-tail-below", type=int, default=2)
    ap.add_argument("--eps", type=float, default=1e-12)
    ap.add_argument("--base-seed", type=int, default=260617)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overwrite", action="store_true")

    args = ap.parse_args()

    outdir = Path(args.outdir)
    state_outdir = Path(args.state_outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    state_outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"VG_extval_stateful_{args.dataset}_M{args.M}_"
        f"rep{args.repeat:03d}_seed{args.path_seed:02d}_{args.direction}.csv"
    )
    statefile = state_outdir / (
        f"VG_state_{args.dataset}_M{args.M}_"
        f"rep{args.repeat:03d}_seed{args.path_seed:02d}_{args.direction}.npz"
    )

    if outfile.exists() and outfile.stat().st_size > 0 and statefile.exists() and statefile.stat().st_size > 0 and not args.overwrite:
        print("SKIP existing:", outfile, flush=True)
        return

    D = np.load(args.data_npz, allow_pickle=True)
    X = D["X"][args.repeat].astype(np.float32)
    y = D["y"][args.repeat].astype(np.float32)
    Xvalid = D["Xvalid"][args.repeat].astype(np.float32)
    yvalid = D["yvalid"][args.repeat].astype(np.float32)
    Xtest = D["Xtest"][args.repeat].astype(np.float32)
    ytest = D["ytest"][args.repeat].astype(np.float32)

    feature_names = D["feature_names"] if "feature_names" in D.files else np.array([f"x{i}" for i in range(X.shape[1])], dtype=object)

    vg = load_train_vg(args.train_vg_py)

    seed_raw = int(args.base_seed + 100000 * args.path_seed + args.repeat)
    seed = int(seed_raw % (2**32 - 1))
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    Xtr_t = torch.tensor(X, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(y, dtype=torch.float32, device=device)

    p_dim = X.shape[1]
    init_args = core_args(args, gamma=parse_gamma_grid(args.gamma_grid)[0])
    w, a = vg.make_init(p_dim, device, init_args)

    gamma_order = parse_gamma_grid(args.gamma_grid)
    if args.direction == "backward":
        gamma_order = list(reversed(gamma_order))

    print("=" * 100, flush=True)
    print("VG external-validation stateful worker", flush=True)
    print("dataset:", args.dataset, "M:", args.M, "repeat:", args.repeat, "seed:", args.path_seed, "direction:", args.direction, flush=True)
    print("data:", args.data_npz, flush=True)
    print("train:", X.shape, "valid:", Xvalid.shape, "test:", Xtest.shape, flush=True)
    print("gammas:", gamma_order, flush=True)
    print("steps_per_gamma:", args.steps_per_gamma, "eval_every:", args.eval_every, flush=True)
    print("targetK_max:", args.targetK_max, flush=True)
    print("statefile:", statefile, flush=True)
    print("=" * 100, flush=True)

    all_rows = []
    eval_states = []

    for gi, gamma in enumerate(gamma_order):
        cargs = core_args(args, gamma=gamma)

        opt = torch.optim.AdamW([w, a], lr=args.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps_per_gamma, eta_min=args.lr_final
        )

        mb_state = {}
        best_gamma_val = np.inf
        best_gamma_step = 0

        for step in range(1, args.steps_per_gamma + 1):
            Xb, yb = vg.minibatch_or_fullbatch(
                Xtr_t, ytr_t, args.batch_size,
                drop_tail_below=args.drop_tail_below,
                state=mb_state,
            )

            opt.zero_grad(set_to_none=True)
            loss, m_t, w_t, eff_t = vg.vg_loss(Xb, yb, w, a, float(gamma), float(args.eps))
            loss.backward()
            opt.step()
            scheduler.step()

            with torch.no_grad():
                a.clamp_(-20, 20)
                w.clamp_(-30, 30)

            do_eval = (step % args.eval_every == 0) or (step == args.steps_per_gamma)
            if do_eval:
                with torch.no_grad():
                    loss_eval, m_eval, w_eval, eff_eval = vg.vg_loss(Xtr_t, ytr_t, w, a, float(gamma), float(args.eps))
                    m_np = m_eval.detach().cpu().numpy().astype(np.float32)
                    w_np = w_eval.detach().cpu().numpy().astype(np.float32)

                E = eval_state_np(X, y, Xvalid, yvalid, Xtest, ytest, w_np, m_np)

                state_id = len(eval_states)
                eval_states.append({
                    "w": w_np,
                    "m": m_np,
                    "alpha_eff": E["eff"],
                    "alpha_eff_hard": E["hard_eff"],
                })

                row = {
                    "method": "VG_extval_stateful",
                    "dataset": args.dataset,
                    "M": int(args.M),
                    "repeat_index": int(args.repeat),
                    "path_seed": int(args.path_seed),
                    "direction": args.direction,
                    "gamma_order_index": int(gi),
                    "gamma": float(gamma),
                    "step": int(step),
                    "K": int(E["K"]),
                    "n_eff": float(E["n_eff"]),
                    "train_loss": float(loss_eval.detach().cpu()),
                    "train_soft_err": float(E["train_soft_err"]),
                    "train_hard_err": float(E["train_hard_err"]),
                    "val_soft_err": float(E["val_soft_err"]),
                    "val_hard_err": float(E["val_hard_err"]),
                    "test_soft_err": float(E["test_soft_err"]),
                    "test_err": float(E["test_err"]),
                    "valid_n": int(len(yvalid)),
                    "test_n": int(len(ytest)),
                    "support_idx": jdump(E["support_idx"]),
                    "state_eval_id": int(state_id),
                    "state_npz": str(statefile),
                    "data_npz": str(args.data_npz),
                    "train_vg_py": str(args.train_vg_py),
                }
                all_rows.append(row)

                if E["val_hard_err"] < best_gamma_val:
                    best_gamma_val = float(E["val_hard_err"])
                    best_gamma_step = int(step)

            if int(args.patience_steps) > 0:
                if step >= int(args.min_steps_per_gamma) and (step - best_gamma_step) >= int(args.patience_steps):
                    break

        print(
            f"gamma done dataset={args.dataset} M={args.M} rep={args.repeat} "
            f"seed={args.path_seed} dir={args.direction} gamma={gamma} "
            f"best_step={best_gamma_step} best_val={best_gamma_val:.6g}",
            flush=True,
        )

    if not all_rows:
        raise RuntimeError("No rows recorded.")

    # Select one row per targetK within this path by validation hard error.
    selected = []
    selected_state_ids = []
    for targetK in range(1, int(args.targetK_max) + 1):
        tmp = []
        for r in all_rows:
            rr = dict(r)
            rr["targetK"] = int(targetK)
            rr["K_dist"] = abs(float(rr["K"]) - float(targetK))
            tmp.append(rr)
        tmp.sort(key=lambda r: (r["K_dist"], r["val_hard_err"], r["train_loss"], r["gamma_order_index"], r["step"]))
        best = tmp[0]
        best["state_row"] = len(selected)
        selected.append(best)
        selected_state_ids.append(int(best["state_eval_id"]))

    w_arr = np.stack([eval_states[i]["w"] for i in selected_state_ids]).astype(np.float32)
    m_arr = np.stack([eval_states[i]["m"] for i in selected_state_ids]).astype(np.float32)
    alpha_eff_arr = np.stack([eval_states[i]["alpha_eff"] for i in selected_state_ids]).astype(np.float32)
    alpha_eff_hard_arr = np.stack([eval_states[i]["alpha_eff_hard"] for i in selected_state_ids]).astype(np.float32)

    # Compatibility with BC state files; VG has no sign probability p.
    p_arr = np.full_like(m_arr, np.nan, dtype=np.float32)

    np.savez_compressed(
        statefile,
        method=np.array("VG_extval_stateful"),
        dataset=np.array(args.dataset),
        M=np.array(args.M),
        repeat_index=np.array(args.repeat),
        path_seed=np.array(args.path_seed),
        direction=np.array(args.direction),
        targetK=np.array([r["targetK"] for r in selected], dtype=np.int32),
        K=np.array([r["K"] for r in selected], dtype=np.int32),
        K_dist=np.array([r["K_dist"] for r in selected], dtype=np.float32),
        gamma=np.array([r["gamma"] for r in selected], dtype=np.float32),
        step=np.array([r["step"] for r in selected], dtype=np.int32),
        val_hard_err=np.array([r["val_hard_err"] for r in selected], dtype=np.float32),
        test_err=np.array([r["test_err"] for r in selected], dtype=np.float32),
        w=w_arr,
        m=m_arr,
        p=p_arr,
        alpha_eff=alpha_eff_arr,
        beta_eff=alpha_eff_arr,
        alpha_eff_hard=alpha_eff_hard_arr,
        beta_eff_hard=alpha_eff_hard_arr,
        feature_names=feature_names,
        note=np.array("VG has no p; p is saved as NaN for compatibility. alpha_eff = w*m."),
    )

    pd.DataFrame(selected).to_csv(outfile, index=False)
    print("saved:", outfile, "rows:", len(selected), flush=True)
    print("saved state:", statefile, "state rows:", len(selected), flush=True)


if __name__ == "__main__":
    main()
