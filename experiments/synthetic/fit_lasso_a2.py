#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso

def relerr(y, pred):
    return float(np.sqrt(np.sum((y - pred) ** 2) / (np.sum(y ** 2) + 1e-30)))

def f1_from_sets(pred, true):
    pred = set(int(x) for x in pred)
    true = set(int(x) for x in true)
    tp = len(pred & true)
    fp = len(pred - true)
    fn = len(true - pred)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return tp, fp, fn, prec, rec, f1

def fmt_ints(x):
    return ",".join(str(int(v)) for v in x)

def fmt_floats(x):
    return ",".join(f"{float(v):.10g}" for v in x)

def support_info(coef, active_idx, block_id, tol=1e-8):
    coef = np.asarray(coef, dtype=float)
    nz = np.where(np.abs(coef) > tol)[0].astype(int)
    nz = nz[np.argsort(-np.abs(coef[nz]))]

    support = nz.tolist()
    support_coef = coef[nz].tolist()
    support_abs = np.abs(coef[nz]).tolist()

    active_idx = [int(x) for x in active_idx]
    tp, fp, fn, prec, rec, f1 = f1_from_sets(support, active_idx)

    support_blocks = sorted(set(int(block_id[j]) for j in support)) if support else []
    active_blocks = sorted(set(int(block_id[j]) for j in active_idx))
    btp, bfp, bfn, bprec, brec, bf1 = f1_from_sets(support_blocks, active_blocks)

    return {
        "K": len(support),
        "support_idx": fmt_ints(support),
        "support_coef": fmt_floats(support_coef),
        "support_abs_coef": fmt_floats(support_abs),
        "support_blocks": fmt_ints(support_blocks),
        "true_active_idx": fmt_ints(active_idx),
        "true_active_blocks": fmt_ints(active_blocks),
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

def add_top_targetK_columns(row, targetK, active_idx, block_id):
    idx = [int(x) for x in str(row.get("support_idx", "")).split(",") if x != ""]
    coef = [float(x) for x in str(row.get("support_coef", "")).split(",") if x != ""]

    if len(idx) != len(coef):
        idx, coef = [], []

    order = np.argsort(-np.abs(np.asarray(coef))) if len(coef) else []
    idx_top = [idx[i] for i in order[:targetK]]
    coef_top = [coef[i] for i in order[:targetK]]
    abs_top = [abs(x) for x in coef_top]

    active_idx = [int(x) for x in active_idx]
    tp, fp, fn, prec, rec, f1 = f1_from_sets(idx_top, active_idx)

    support_blocks = sorted(set(int(block_id[j]) for j in idx_top)) if idx_top else []
    active_blocks = sorted(set(int(block_id[j]) for j in active_idx))
    btp, bfp, bfn, bprec, brec, bf1 = f1_from_sets(support_blocks, active_blocks)

    row["targetK_top_idx"] = fmt_ints(idx_top)
    row["targetK_top_coef"] = fmt_floats(coef_top)
    row["targetK_top_abs_coef"] = fmt_floats(abs_top)
    row["targetK_top_blocks"] = fmt_ints(support_blocks)
    row["targetK_top_n"] = len(idx_top)

    row["exact_f1_topTargetK"] = f1
    row["exact_precision_topTargetK"] = prec
    row["exact_recall_topTargetK"] = rec
    row["block_f1_topTargetK"] = bf1
    row["block_precision_topTargetK"] = bprec
    row["block_recall_topTargetK"] = brec
    return row

def choose_nearest(raw, targetK_max, active_idx, block_id):
    out = []
    for targetK in range(1, targetK_max + 1):
        tmp = raw.copy()
        tmp["targetK"] = targetK
        tmp["K_dist"] = (tmp["K"] - targetK).abs()
        tmp = tmp[tmp["K_dist"] <= 1].copy()
        if tmp.empty:
            continue
        tmp = tmp.sort_values(["K_dist", "val_err", "train_err", "alpha"], ascending=[True, True, True, False])
        row = tmp.iloc[0].copy()
        row = add_top_targetK_columns(row, targetK, active_idx, block_id)
        out.append(row)
    return pd.DataFrame(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="A1b_unequal_noise0p15")
    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--rep-start", type=int, required=True)
    ap.add_argument("--rep-end", type=int, required=True)
    ap.add_argument("--n-alpha", type=int, default=120)
    ap.add_argument("--alpha-ratio", type=float, default=1e-5)
    ap.add_argument("--targetK-max", type=int, default=50)
    ap.add_argument("--max-iter", type=int, default=300000)
    ap.add_argument("--tol", type=float, default=1e-7)
    args = ap.parse_args()

    outdir = Path(args.outdir) / args.dataset / f"M{args.M}"
    outdir.mkdir(parents=True, exist_ok=True)

    D = np.load(args.data_npz, allow_pickle=True)
    block_id = D["block_id"].astype(int)

    for r in range(args.rep_start, args.rep_end):
        raw_path = outdir / f"Lasso_{args.dataset}_M{args.M}_repeat{r:03d}_raw_alpha_path.csv"
        near_path = outdir / f"Lasso_{args.dataset}_M{args.M}_repeat{r:03d}_nearestK.csv"

        if raw_path.exists() and near_path.exists() and raw_path.stat().st_size > 0 and near_path.stat().st_size > 0:
            print("SKIP existing Lasso", args.M, r, flush=True)
            continue

        X = D["X"][r].astype(float)
        y = D["y"][r].astype(float)
        Xv = D["Xvalid"][r].astype(float)
        yv = D["yvalid"][r].astype(float)
        Xt = D["Xtest"][r].astype(float)
        yt = D["ytest"][r].astype(float)
        active_idx = D["active_idx"][r].astype(int) if D["active_idx"].ndim == 2 else D["active_idx"].astype(int)

        alpha_max = float(np.max(np.abs(X.T @ y)) / max(1, X.shape[0]))
        if not np.isfinite(alpha_max) or alpha_max <= 0:
            alpha_max = 1.0
        alpha_min = alpha_max * args.alpha_ratio
        alphas = np.exp(np.linspace(np.log(alpha_max), np.log(alpha_min), args.n_alpha))

        rows = []
        for ai, alpha in enumerate(alphas):
            fit = Lasso(
                alpha=float(alpha),
                fit_intercept=False,
                max_iter=args.max_iter,
                tol=args.tol,
                selection="cyclic",
            )
            fit.fit(X, y)
            coef = fit.coef_.astype(float)

            row = {
                "dataset": args.dataset,
                "method": "Lasso",
                "M": args.M,
                "repeat_index": r,
                "alpha_index": ai,
                "alpha": float(alpha),
                "train_err": relerr(y, X @ coef),
                "val_err": relerr(yv, Xv @ coef),
                "test_err": relerr(yt, Xt @ coef),
                "n_iter": int(fit.n_iter_),
                "data_npz": args.data_npz,
            }
            row.update(support_info(coef, active_idx, block_id))
            rows.append(row)

        raw = pd.DataFrame(rows)
        raw.to_csv(raw_path, index=False)

        near = choose_nearest(raw, args.targetK_max, active_idx, block_id)
        near.to_csv(near_path, index=False)

        print("DONE Lasso", "M", args.M, "repeat", r,
              "raw rows", len(raw), "nearest rows", len(near),
              "K range", raw["K"].min(), raw["K"].max(), flush=True)

if __name__ == "__main__":
    main()
