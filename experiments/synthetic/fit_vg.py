#!/usr/bin/env python3
from blumecapel.paths import ROOT
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import re
import numpy as np
import pandas as pd
import torch

def import_train_vg(path):
    spec = importlib.util.spec_from_file_location("train_vg_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def parse_gamma_grid(s):
    return [float(x) for x in str(s).split(",") if str(x).strip() != ""]

def relerr_np(y, pred):
    return float(np.sqrt(np.sum((y - pred) ** 2) / (np.sum(y ** 2) + 1e-30)))

def parse_int_list(x):
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    s = str(x).strip()
    if s == "" or s.lower() == "nan" or s == "[]":
        return []
    return [int(v) for v in re.findall(r"-?\d+", s)]

def get_split(D, name1, name2=None):
    if name1 in D:
        return D[name1]
    if name2 is not None and name2 in D:
        return D[name2]
    raise KeyError(f"Cannot find {name1} or {name2} in npz keys={list(D.keys())}")

def support_metrics(support_idx, active_idx, block_id):
    support = set(map(int, support_idx))
    true = set(map(int, active_idx))

    tp = len(support & true)
    fp = len(support - true)
    fn = len(true - support)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    if block_id is not None:
        sblocks = set(int(block_id[j]) for j in support)
        tblocks = set(int(block_id[j]) for j in true)

        btp = len(sblocks & tblocks)
        bfp = len(sblocks - tblocks)
        bfn = len(tblocks - sblocks)

        bprec = btp / (btp + bfp) if (btp + bfp) > 0 else 0.0
        brec = btp / (btp + bfn) if (btp + bfn) > 0 else 0.0
        bf1 = 2 * bprec * brec / (bprec + brec) if (bprec + brec) > 0 else 0.0
    else:
        sblocks = set()
        tblocks = set()
        btp = bfp = bfn = 0
        bprec = brec = bf1 = np.nan

    return {
        "support_idx": ",".join(map(str, support_idx)),
        "support_blocks": ",".join(map(str, sorted(sblocks))),
        "true_active_idx": ",".join(map(str, sorted(true))),
        "true_active_blocks": ",".join(map(str, sorted(tblocks))),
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

def hard_eval(X_np, y_np, eff_np, K):
    p = eff_np.shape[0]
    K = int(max(1, min(K, p)))
    idx = np.argsort(-np.abs(eff_np))[:K]
    beta = np.zeros_like(eff_np)
    beta[idx] = eff_np[idx]
    return relerr_np(y_np, X_np @ beta), idx, beta[idx]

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

    ap.add_argument("--gamma-grid", default="0.25,0.5,0.75,1,1.5,2,2.5,3,4,5,6,8")
    ap.add_argument("--steps-per-gamma", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--targetK-max", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--lr-final", type=float, default=1e-5)
    ap.add_argument("--device", default="cpu")

    ap.add_argument("--init-b", default="normal")
    ap.add_argument("--init-b-value", type=float, default=1.0)
    ap.add_argument("--init-b-noise", type=float, default=0.0)
    ap.add_argument("--init-a", default="u")
    ap.add_argument("--init-a-value", type=float, default=0.2)
    ap.add_argument("--init-a-noise", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=1e-12)
    ap.add_argument("--batch-size", type=int, default=999999)
    args = ap.parse_args()

    outdir = Path(args.outdir) / args.dataset / f"M{args.M}" / f"rep{args.repeat:03d}"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / (
        f"VGfwdbwd_extval_{args.dataset}_M{args.M}_rep{args.repeat:03d}"
        f"_seed{args.path_seed:02d}_{args.direction}.csv"
    )
    if outfile.exists() and outfile.stat().st_size > 0:
        print("SKIP existing:", outfile, flush=True)
        return

    vg = import_train_vg(args.train_vg_py)

    D = np.load(args.data_npz, allow_pickle=True)
    Xtr_all = get_split(D, "X", "X_train")
    ytr_all = get_split(D, "y", "y_train")
    Xva_all = get_split(D, "Xvalid", "X_val")
    yva_all = get_split(D, "yvalid", "y_val")
    Xte_all = get_split(D, "Xtest", "X_test")
    yte_all = get_split(D, "ytest", "y_test")

    Xtr = Xtr_all[args.repeat].astype(np.float32)
    ytr = ytr_all[args.repeat].astype(np.float32)
    Xva = Xva_all[args.repeat].astype(np.float32)
    yva = yva_all[args.repeat].astype(np.float32)
    Xte = Xte_all[args.repeat].astype(np.float32)
    yte = yte_all[args.repeat].astype(np.float32)

    active_idx = D["active_idx"][args.repeat] if "active_idx" in D else np.array([], dtype=int)
    block_id = D["block_id"].astype(int) if "block_id" in D else None

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    torch.manual_seed(260617 + 100000 * args.path_seed + args.repeat)
    np.random.seed(260617 + 100000 * args.path_seed + args.repeat)

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(ytr, dtype=torch.float32, device=device)

    p_dim = Xtr.shape[1]

    core_args = SimpleNamespace(
        init_b=args.init_b,
        init_b_value=args.init_b_value,
        init_b_noise=args.init_b_noise,
        init_a=args.init_a,
        init_a_value=args.init_a_value,
        init_a_noise=args.init_a_noise,
        eps=args.eps,
    )

    w, a = vg.make_init(p_dim, device, core_args)

    gamma_grid = parse_gamma_grid(args.gamma_grid)
    if args.direction == "backward":
        gamma_grid = list(reversed(gamma_grid))

    all_rows = []

    for gamma_order_index, gamma in enumerate(gamma_grid):
        opt = torch.optim.AdamW([w, a], lr=args.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.steps_per_gamma, eta_min=args.lr_final
        )

        for step in range(args.steps_per_gamma):
            opt.zero_grad(set_to_none=True)
            loss, m, w_state, eff = vg.vg_loss(Xtr_t, ytr_t, w, a, gamma, args.eps)
            loss.backward()
            opt.step()
            scheduler.step()

            with torch.no_grad():
                a.clamp_(-20, 20)
                w.clamp_(-30, 30)

            do_eval = (step % args.eval_every == 0) or (step == args.steps_per_gamma - 1)
            if not do_eval:
                continue

            with torch.no_grad():
                loss_eval, m_eval, w_eval, eff_eval = vg.vg_loss(Xtr_t, ytr_t, w, a, gamma, args.eps)
                eff_np = eff_eval.detach().cpu().numpy().astype(np.float32)
                m_np = m_eval.detach().cpu().numpy().astype(np.float32)

            n_eff = float(np.sum(m_np))
            hardK = int(max(1, min(round(n_eff), p_dim)))

            train_soft_err = relerr_np(ytr, Xtr @ eff_np)
            val_soft_err = relerr_np(yva, Xva @ eff_np)
            test_soft_err = relerr_np(yte, Xte @ eff_np)

            train_hard_err, hidx, hcoef = hard_eval(Xtr, ytr, eff_np, hardK)
            val_hard_err, _, _ = hard_eval(Xva, yva, eff_np, hardK)
            test_hard_err, _, _ = hard_eval(Xte, yte, eff_np, hardK)

            sm = support_metrics(hidx, active_idx, block_id)

            all_rows.append({
                "dataset": args.dataset,
                "method": "VG",
                "M": args.M,
                "repeat_index": args.repeat,
                "path_seed": args.path_seed,
                "direction": args.direction,
                "gamma_order_index": gamma_order_index,
                "gamma": gamma,
                "step": step,
                "K": hardK,
                "n_eff": n_eff,
                "train_loss": float(loss_eval.detach().cpu()),
                "train_soft_err": train_soft_err,
                "train_hard_err": train_hard_err,
                "val_soft_err": val_soft_err,
                "val_hard_err": val_hard_err,
                "test_soft_err": test_soft_err,
                "test_err": test_hard_err,
                "support_coef": ",".join([f"{x:.10g}" for x in hcoef]),
                **sm,
            })

    raw = pd.DataFrame(all_rows)
    if raw.empty:
        raise RuntimeError("No VG rows produced.")

    selected_rows = []
    for targetK in range(1, args.targetK_max + 1):
        tmp = raw.copy()
        tmp["targetK"] = targetK
        tmp["K_dist"] = (tmp["K"] - targetK).abs()
        tmp = tmp.sort_values(["K_dist", "val_hard_err", "gamma_order_index", "step"])
        selected_rows.append(tmp.iloc[0].to_dict())

    out = pd.DataFrame(selected_rows)
    out.to_csv(outfile, index=False)
    print("saved:", outfile, out.shape, flush=True)

if __name__ == "__main__":
    main()
