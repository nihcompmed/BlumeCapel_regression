#!/usr/bin/env python3
import argparse
import os
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

def write_vec(path, x):
    pd.DataFrame(np.asarray(x).reshape(-1, 1)).to_csv(path, header=False, index=False)

def write_mat(path, X):
    pd.DataFrame(np.asarray(X)).to_csv(path, header=False, index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="A1b_unequal_noise0p15")
    ap.add_argument("--data-npz", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--M", type=int, required=True)
    ap.add_argument("--rep-start", type=int, required=True)
    ap.add_argument("--rep-end", type=int, required=True)
    ap.add_argument("--penalty", required=True, choices=["MCP", "SCAD"])
    ap.add_argument("--nlambda", type=int, default=120)
    ap.add_argument("--targetK-max", type=int, default=50)
    ap.add_argument("--r-helper", default=str(Path(__file__).with_name("ncvreg_a1.R")))
    args = ap.parse_args()

    D = np.load(args.data_npz, allow_pickle=True)
    block_id = D["block_id"].astype(int)

    tmpbase = Path(os.environ.get("LSCRATCH", "")) if os.environ.get("LSCRATCH") else Path(args.outdir) / "_tmp_csv"
    tmpbase.mkdir(parents=True, exist_ok=True)

    for r in range(args.rep_start, args.rep_end):
        outdir2 = Path(args.outdir) / args.penalty / args.dataset / f"M{args.M}"
        raw = outdir2 / f"{args.penalty}_{args.dataset}_M{args.M}_repeat{r:03d}_raw_path.csv"
        near = outdir2 / f"{args.penalty}_{args.dataset}_M{args.M}_repeat{r:03d}_nearestK.csv"

        if raw.exists() and near.exists() and raw.stat().st_size > 0 and near.stat().st_size > 0:
            print("SKIP existing", args.penalty, args.M, r, flush=True)
            continue

        tdir = tmpbase / f"{args.penalty}_M{args.M}_rep{r:03d}"
        tdir.mkdir(parents=True, exist_ok=True)

        Xtr = tdir / "Xtr.csv"
        ytr = tdir / "ytr.csv"
        Xva = tdir / "Xva.csv"
        yva = tdir / "yva.csv"
        Xte = tdir / "Xte.csv"
        yte = tdir / "yte.csv"

        write_mat(Xtr, D["X"][r])
        write_vec(ytr, D["y"][r])
        write_mat(Xva, D["Xvalid"][r])
        write_vec(yva, D["yvalid"][r])
        write_mat(Xte, D["Xtest"][r])
        write_vec(yte, D["ytest"][r])

        active_idx = D["active_idx"][r].astype(int) if D["active_idx"].ndim == 2 else D["active_idx"].astype(int)

        cmd = [
            "Rscript", args.r_helper,
            "--dataset", args.dataset,
            "--data-npz", args.data_npz,
            "--outdir", args.outdir,
            "--M", str(args.M),
            "--repeat", str(r),
            "--penalty", args.penalty,
            "--nlambda", str(args.nlambda),
            "--targetK-max", str(args.targetK_max),
            "--Xtr", str(Xtr),
            "--ytr", str(ytr),
            "--Xva", str(Xva),
            "--yva", str(yva),
            "--Xte", str(Xte),
            "--yte", str(yte),
            "--active-idx", ",".join(map(str, active_idx.tolist())),
            "--block-id", ",".join(map(str, block_id.tolist())),
        ]

        print("RUN", " ".join(cmd), flush=True)
        ret = subprocess.run(cmd)
        if ret.returncode != 0:
            raise SystemExit(ret.returncode)

    print("DONE chunk", args.penalty, "M", args.M, "reps", args.rep_start, args.rep_end, flush=True)

if __name__ == "__main__":
    main()
