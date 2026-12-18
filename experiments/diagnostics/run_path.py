#!/usr/bin/env python3
"""Run one task021 A1/A2 diagnostic path.

The path is one dataset, one training size, one repeat, one path seed, one
continuation direction, and one method.  It writes a single NPZ containing
full latent trajectories at evaluation checkpoints plus scalar diagnostics.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


BC_METHODS = {"bc_full", "bc_no_sign_entropy", "bc_vg_variance"}
ALL_METHODS = sorted(BC_METHODS | {"vg"})
LN2 = math.log(2.0)


def import_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_float_list(text: str) -> List[float]:
    return [float(x) for x in str(text).replace(" ", "").split(",") if x]


def get_array(npz, keys: Iterable[str]):
    for key in keys:
        if key in npz.files:
            return npz[key]
    raise KeyError(f"None of {list(keys)} found. Available: {npz.files}")


def take_repeat(array: np.ndarray, repeat: int) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim >= 2:
        return array[repeat]
    return array


def load_split_data(data_npz: Path, repeat: int) -> Dict[str, np.ndarray]:
    data = np.load(data_npz, allow_pickle=True)
    X = take_repeat(get_array(data, ["X", "Xtrain", "X_train", "Xtr"]), repeat).astype(np.float32)
    y = take_repeat(get_array(data, ["y", "ytrain", "y_train", "ytr"]), repeat).astype(np.float32)
    Xv = take_repeat(get_array(data, ["Xvalid", "Xval", "X_valid", "X_validation", "Xva"]), repeat).astype(np.float32)
    yv = take_repeat(get_array(data, ["yvalid", "yval", "y_valid", "y_validation", "yva"]), repeat).astype(np.float32)
    Xt = take_repeat(get_array(data, ["Xtest", "X_test", "Xte"]), repeat).astype(np.float32)
    yt = take_repeat(get_array(data, ["ytest", "y_test", "yte"]), repeat).astype(np.float32)

    if "active_idx" in data.files:
        active = np.asarray(data["active_idx"])
        active = active[repeat] if active.ndim >= 2 else active
        active_idx = np.asarray(active, dtype=np.int64).reshape(-1)
    else:
        beta = None
        for key in ["beta", "beta_true", "true_beta", "coef_true"]:
            if key in data.files:
                beta = np.asarray(data[key])
                beta = beta[repeat] if beta.ndim >= 2 else beta
                break
        active_idx = np.flatnonzero(np.abs(beta) > 1e-12).astype(np.int64) if beta is not None else np.array([], dtype=np.int64)

    if "block_id" in data.files:
        block_id = np.asarray(data["block_id"], dtype=np.int64).reshape(-1)
    else:
        block_id = np.digitize(np.arange(X.shape[1]), [120, 240, 360, 480]).astype(np.int64)

    return {
        "X": X,
        "y": y,
        "Xvalid": Xv,
        "yvalid": yv,
        "Xtest": Xt,
        "ytest": yt,
        "active_idx": np.asarray(active_idx, dtype=np.int64),
        "block_id": block_id,
    }


def relerr(y: np.ndarray, pred: np.ndarray) -> float:
    denom = float(np.sum(y * y))
    return float(np.sqrt(np.sum((y - pred) ** 2) / max(denom, 1e-30)))


def hard_prune(eff: np.ndarray, k_soft: float) -> Tuple[np.ndarray, np.ndarray, int]:
    p_dim = eff.shape[0]
    k = int(max(1, min(round(float(k_soft)), p_dim)))
    idx = np.argsort(-np.abs(eff))[:k].astype(np.int64)
    hard = np.zeros_like(eff)
    hard[idx] = eff[idx]
    return hard, idx, k


def f1_counts(selected: Iterable[int], truth: Iterable[int]) -> Tuple[int, int, int, float, float, float]:
    selected_set = set(int(x) for x in selected)
    truth_set = set(int(x) for x in truth)
    tp = len(selected_set & truth_set)
    fp = len(selected_set - truth_set)
    fn = len(truth_set - selected_set)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def support_metrics(idx: np.ndarray, active_idx: np.ndarray, block_id: np.ndarray) -> Dict[str, float]:
    tp, fp, fn, precision, recall, f1 = f1_counts(idx, active_idx)
    support_blocks = sorted(set(int(block_id[int(j)]) for j in idx if 0 <= int(j) < len(block_id)))
    active_blocks = sorted(set(int(block_id[int(j)]) for j in active_idx if 0 <= int(j) < len(block_id)))
    btp, bfp, bfn, bprecision, brecall, bf1 = f1_counts(support_blocks, active_blocks)
    return {
        "exact_tp": tp,
        "exact_fp": fp,
        "exact_fn": fn,
        "exact_precision": precision,
        "exact_recall": recall,
        "exact_f1": f1,
        "block_tp": btp,
        "block_fp": bfp,
        "block_fn": bfn,
        "block_precision": bprecision,
        "block_recall": brecall,
        "block_f1": bf1,
    }


def make_bc_init_args(args: argparse.Namespace, gamma: float) -> SimpleNamespace:
    return SimpleNamespace(
        gamma=float(gamma),
        delta=float(args.delta),
        init_b="u",
        init_b_value=0.2,
        init_b_noise=0.0,
        init_a="u",
        init_a_value=0.2,
        init_a_noise=0.0,
        init_c="u",
        init_c_value=0.2,
        init_c_noise=0.0,
        steps=int(args.steps_per_gamma),
        lr=float(args.lr),
        lr_final=float(args.lr_final),
        eval_every=int(args.eval_every),
        batch_size=int(args.batch_size),
        drop_tail_below=2,
        w_floor=float(args.w_floor),
        w_floor_tau=float(args.w_floor_tau),
        device=args.device,
        save_diagnostics=False,
        diagnostic_every=0,
        diagnostic_print=False,
        select_metric="hardval",
    )


def make_vg_init_args(args: argparse.Namespace, gamma: float) -> SimpleNamespace:
    return SimpleNamespace(
        gamma=float(gamma),
        init_b="normal",
        init_b_value=1.0,
        init_b_noise=0.0,
        init_a="u",
        init_a_value=0.2,
        init_a_noise=0.0,
        init_c="u",
        init_c_value=0.2,
        init_c_noise=0.0,
        steps=int(args.steps_per_gamma),
        lr=float(args.lr),
        lr_final=float(args.lr_final),
        eval_every=int(args.eval_every),
        batch_size=int(args.batch_size),
        drop_tail_below=2,
        eps=1e-12,
        device=args.device,
    )


def bc_state(
    X: torch.Tensor,
    y: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    c: torch.Tensor,
    gamma_old: float,
    args: argparse.Namespace,
    method: str,
) -> Dict[str, torch.Tensor]:
    eps = torch.as_tensor(1e-12, dtype=X.dtype, device=X.device)
    m = torch.sigmoid(a)
    p = torch.sigmoid(c)
    q = 2.0 * p - 1.0
    w_raw = F.softplus(b)
    w = float(args.w_floor) + float(args.w_floor_tau) * F.softplus(
        (w_raw - float(args.w_floor)) / float(args.w_floor_tau)
    )
    eff = w * m * q
    residual = y - X @ eff
    rss = torch.sum(residual * residual)
    x2_sum = torch.sum(X * X, dim=0)

    if method in {"bc_full", "bc_no_sign_entropy"}:
        var_s = m - (m * q) ** 2
    elif method == "bc_vg_variance":
        var_s = (q * q) * m * (1.0 - m)
    else:
        raise ValueError(method)

    varcorr = torch.sum(var_s * w * w * x2_sum)
    neg_entropy_m = torch.sum(m * torch.log(m + eps) + (1.0 - m) * torch.log(1.0 - m + eps))
    if method == "bc_full":
        neg_entropy_p = torch.sum(m * (p * torch.log(p + eps) + (1.0 - p) * torch.log(1.0 - p + eps)))
    else:
        neg_entropy_p = torch.zeros((), dtype=X.dtype, device=X.device)

    delta_t = torch.as_tensor(args.delta, dtype=X.dtype, device=X.device)
    gamma_t = torch.as_tensor(gamma_old, dtype=X.dtype, device=X.device)
    prior = (gamma_t + torch.log(2.0 * torch.cosh(delta_t))) * torch.sum(m)
    prior = prior + delta_t * torch.sum(m * q)
    loss = 0.5 * X.shape[0] * torch.log(rss + varcorr + eps) + neg_entropy_m + neg_entropy_p + prior

    return {
        "loss": loss,
        "m": m,
        "p": p,
        "w": w,
        "eff": eff,
        "rss": rss,
        "varcorr": varcorr,
        "neg_entropy_m": neg_entropy_m,
        "neg_entropy_p": neg_entropy_p,
        "prior": prior,
        "sum_m": torch.sum(m),
        "sum_abs_mq": torch.sum(torch.abs(m * q)),
        "mean_abs_q": torch.mean(torch.abs(q)),
        "U_sign": torch.sum(m * 4.0 * p * (1.0 - p)),
        "Uw_sign": torch.sum(4.0 * w * w * x2_sum * m * p * (1.0 - p)),
    }


def vg_state(
    X: torch.Tensor,
    y: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    gamma: float,
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    eps = torch.as_tensor(1e-12, dtype=X.dtype, device=X.device)
    m = torch.sigmoid(a)
    eff = v * m
    residual = y - X @ eff
    rss = torch.sum(residual * residual)
    x2_sum = torch.sum(X * X, dim=0)
    varcorr = torch.sum(m * (1.0 - m) * v * v * x2_sum)
    neg_entropy_m = torch.sum(m * torch.log(m + eps) + (1.0 - m) * torch.log(1.0 - m + eps))
    prior = torch.as_tensor(gamma, dtype=X.dtype, device=X.device) * torch.sum(m)
    loss = 0.5 * X.shape[0] * torch.log(rss + varcorr + eps) + neg_entropy_m + prior
    return {
        "loss": loss,
        "m": m,
        "v": v,
        "eff": eff,
        "rss": rss,
        "varcorr": varcorr,
        "neg_entropy_m": neg_entropy_m,
        "neg_entropy_p": torch.zeros((), dtype=X.dtype, device=X.device),
        "prior": prior,
        "sum_m": torch.sum(m),
        "sum_abs_mq": torch.sum(m),
        "mean_abs_q": torch.ones((), dtype=X.dtype, device=X.device),
        "U_sign": torch.zeros((), dtype=X.dtype, device=X.device),
        "Uw_sign": torch.zeros((), dtype=X.dtype, device=X.device),
    }


def eval_numpy(
    state: Dict[str, torch.Tensor],
    arrays: Dict[str, np.ndarray],
    active_idx: np.ndarray,
    block_id: np.ndarray,
) -> Dict[str, object]:
    eff = state["eff"].detach().cpu().numpy().astype(np.float32)
    k_soft = float(state["sum_abs_mq"].detach().cpu())
    hard, idx, k = hard_prune(eff, k_soft)
    train_soft = relerr(arrays["y"], arrays["X"] @ eff)
    valid_soft = relerr(arrays["yvalid"], arrays["Xvalid"] @ eff)
    test_soft = relerr(arrays["ytest"], arrays["Xtest"] @ eff)
    train_hard = relerr(arrays["y"], arrays["X"] @ hard)
    valid_hard = relerr(arrays["yvalid"], arrays["Xvalid"] @ hard)
    test_hard = relerr(arrays["ytest"], arrays["Xtest"] @ hard)
    metrics = support_metrics(idx, active_idx, block_id)
    return {
        "eff": eff,
        "K_soft": k_soft,
        "K": k,
        "support_idx": idx,
        "train_soft_err": train_soft,
        "val_soft_err": valid_soft,
        "test_soft_err": test_soft,
        "train_hard_err": train_hard,
        "val_hard_err": valid_hard,
        "test_hard_err": test_hard,
        **metrics,
    }


def scalar_float(state: Dict[str, torch.Tensor], name: str) -> float:
    return float(state[name].detach().cpu())


def clone_bc(b: torch.Tensor, a: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return b.detach().clone(), a.detach().clone(), c.detach().clone()


def restore_bc(b: torch.Tensor, a: torch.Tensor, c: torch.Tensor, saved) -> None:
    with torch.no_grad():
        b.copy_(saved[0])
        a.copy_(saved[1])
        c.copy_(saved[2])


def clone_vg(v: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return v.detach().clone(), a.detach().clone()


def restore_vg(v: torch.Tensor, a: torch.Tensor, saved) -> None:
    with torch.no_grad():
        v.copy_(saved[0])
        a.copy_(saved[1])


def append_support(matrix_rows: List[np.ndarray], idx: np.ndarray, width: int) -> None:
    row = np.full(width, -1, dtype=np.int16)
    take = min(width, len(idx))
    if take:
        row[:take] = idx[:take].astype(np.int16)
    matrix_rows.append(row)


def save_npz(path: Path, compress: bool, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f"{path.name}.tmp"
    with temporary.open("wb") as handle:
        if compress:
            np.savez_compressed(handle, **arrays)
        else:
            np.savez(handle, **arrays)
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    if args.method not in ALL_METHODS:
        raise ValueError(f"Unknown method {args.method}; choices: {ALL_METHODS}")
    output = Path(args.output)
    completion = Path(args.completion)
    if output.exists() and output.stat().st_size > 0 and completion.exists() and not args.overwrite:
        print(f"SKIP existing {output}", flush=True)
        return

    from blumecapel import bc as bc_mod, vg as vg_mod

    data = load_split_data(Path(args.data_npz), args.repeat)
    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    seed = int((args.base_seed + 100000 * args.path_seed + args.repeat) % (2**32 - 1))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    X_t = torch.tensor(data["X"], dtype=torch.float32, device=device)
    y_t = torch.tensor(data["y"], dtype=torch.float32, device=device)
    p_dim = int(data["X"].shape[1])

    gamma_grid_old = parse_float_list(args.gamma_grid)
    gamma_order_old = list(reversed(gamma_grid_old)) if args.direction == "backward" else list(gamma_grid_old)

    scalar_rows: Dict[str, List[float]] = {
        key: [] for key in [
            "gamma_bc_old", "gamma_reported", "gamma_objective", "gamma_order_index",
            "gamma_idx", "local_step", "global_step", "loss", "rss", "varcorr",
            "neg_entropy_m", "neg_entropy_p", "prior", "K_soft", "K",
            "train_soft_err", "val_soft_err", "test_soft_err", "train_hard_err",
            "val_hard_err", "test_hard_err", "sum_m", "sum_abs_mq", "mean_abs_q",
            "U_sign", "Uw_sign", "exact_tp", "exact_fp", "exact_fn",
            "exact_precision", "exact_recall", "exact_f1", "block_tp", "block_fp",
            "block_fn", "block_precision", "block_recall", "block_f1",
        ]
    }
    support_rows: List[np.ndarray] = []
    latent: Dict[str, List[np.ndarray]] = {"m": []}
    if args.method in BC_METHODS:
        latent["p"] = []
        latent["w"] = []
        init_args = make_bc_init_args(args, gamma_grid_old[0])
        b, a, c = bc_mod.make_init(p_dim, device, init_args)
        params = [b, a, c]
    else:
        latent["v"] = []
        init_args = make_vg_init_args(args, gamma_grid_old[0] + LN2)
        v, a = vg_mod.make_init(p_dim, device, init_args)
        params = [v, a]

    print(
        f"START method={args.method} dataset={args.dataset} M={args.M} rep={args.repeat} "
        f"seed={args.path_seed} direction={args.direction} gammas={len(gamma_order_old)} "
        f"steps={args.steps_per_gamma} eval_every={args.eval_every}",
        flush=True,
    )

    global_step = 0
    best_overall_val = float("inf")
    best_overall_meta = {}
    for gamma_order_index, gamma_old in enumerate(gamma_order_old):
        gamma_reported = float(gamma_old + math.log(2.0 * math.cosh(float(args.delta))))
        gamma_objective = gamma_reported if args.method == "vg" else float(gamma_old)
        gamma_idx = gamma_grid_old.index(float(gamma_old))
        opt = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=int(args.steps_per_gamma), eta_min=float(args.lr_final)
        )
        best_gamma_val = float("inf")
        best_gamma_state = None

        for local_step in range(1, int(args.steps_per_gamma) + 1):
            opt.zero_grad(set_to_none=True)
            if args.method in BC_METHODS:
                state = bc_state(X_t, y_t, b, a, c, gamma_old, args, args.method)
            else:
                state = vg_state(X_t, y_t, v, a, gamma_objective, args)
            state["loss"].backward()
            opt.step()
            scheduler.step()
            global_step += 1

            with torch.no_grad():
                a.clamp_(-20.0, 20.0)
                if args.method in BC_METHODS:
                    b.clamp_(-30.0, 30.0)
                    c.clamp_(-20.0, 20.0)
                else:
                    v.clamp_(-30.0, 30.0)

            if local_step % int(args.eval_every) == 0 or local_step == int(args.steps_per_gamma):
                with torch.no_grad():
                    if args.method in BC_METHODS:
                        state_eval = bc_state(X_t, y_t, b, a, c, gamma_old, args, args.method)
                    else:
                        state_eval = vg_state(X_t, y_t, v, a, gamma_objective, args)
                evals = eval_numpy(state_eval, data, data["active_idx"], data["block_id"])

                scalar_values = {
                    "gamma_bc_old": float(gamma_old),
                    "gamma_reported": float(gamma_reported),
                    "gamma_objective": float(gamma_objective),
                    "gamma_order_index": float(gamma_order_index),
                    "gamma_idx": float(gamma_idx),
                    "local_step": float(local_step),
                    "global_step": float(global_step),
                    "loss": scalar_float(state_eval, "loss"),
                    "rss": scalar_float(state_eval, "rss"),
                    "varcorr": scalar_float(state_eval, "varcorr"),
                    "neg_entropy_m": scalar_float(state_eval, "neg_entropy_m"),
                    "neg_entropy_p": scalar_float(state_eval, "neg_entropy_p"),
                    "prior": scalar_float(state_eval, "prior"),
                    "K_soft": float(evals["K_soft"]),
                    "K": float(evals["K"]),
                    "train_soft_err": float(evals["train_soft_err"]),
                    "val_soft_err": float(evals["val_soft_err"]),
                    "test_soft_err": float(evals["test_soft_err"]),
                    "train_hard_err": float(evals["train_hard_err"]),
                    "val_hard_err": float(evals["val_hard_err"]),
                    "test_hard_err": float(evals["test_hard_err"]),
                    "sum_m": scalar_float(state_eval, "sum_m"),
                    "sum_abs_mq": scalar_float(state_eval, "sum_abs_mq"),
                    "mean_abs_q": scalar_float(state_eval, "mean_abs_q"),
                    "U_sign": scalar_float(state_eval, "U_sign"),
                    "Uw_sign": scalar_float(state_eval, "Uw_sign"),
                    "exact_tp": float(evals["exact_tp"]),
                    "exact_fp": float(evals["exact_fp"]),
                    "exact_fn": float(evals["exact_fn"]),
                    "exact_precision": float(evals["exact_precision"]),
                    "exact_recall": float(evals["exact_recall"]),
                    "exact_f1": float(evals["exact_f1"]),
                    "block_tp": float(evals["block_tp"]),
                    "block_fp": float(evals["block_fp"]),
                    "block_fn": float(evals["block_fn"]),
                    "block_precision": float(evals["block_precision"]),
                    "block_recall": float(evals["block_recall"]),
                    "block_f1": float(evals["block_f1"]),
                }
                for key, value in scalar_values.items():
                    scalar_rows[key].append(value)
                append_support(support_rows, evals["support_idx"], int(args.support_k_max))

                latent["m"].append(state_eval["m"].detach().cpu().numpy().astype(np.float32))
                if args.method in BC_METHODS:
                    latent["p"].append(state_eval["p"].detach().cpu().numpy().astype(np.float32))
                    latent["w"].append(state_eval["w"].detach().cpu().numpy().astype(np.float32))
                    if float(evals["val_hard_err"]) < best_gamma_val:
                        best_gamma_val = float(evals["val_hard_err"])
                        best_gamma_state = clone_bc(b, a, c)
                else:
                    latent["v"].append(state_eval["v"].detach().cpu().numpy().astype(np.float32))
                    if float(evals["val_hard_err"]) < best_gamma_val:
                        best_gamma_val = float(evals["val_hard_err"])
                        best_gamma_state = clone_vg(v, a)

                if float(evals["val_hard_err"]) < best_overall_val:
                    best_overall_val = float(evals["val_hard_err"])
                    best_overall_meta = {
                        "gamma_bc_old": float(gamma_old),
                        "gamma_reported": float(gamma_reported),
                        "gamma_objective": float(gamma_objective),
                        "local_step": int(local_step),
                        "global_step": int(global_step),
                        "K": int(evals["K"]),
                        "val_hard_err": float(evals["val_hard_err"]),
                        "test_hard_err": float(evals["test_hard_err"]),
                    }
        if args.restore_best_per_gamma and best_gamma_state is not None:
            if args.method in BC_METHODS:
                restore_bc(b, a, c, best_gamma_state)
            else:
                restore_vg(v, a, best_gamma_state)

        print(
            f"done gamma {gamma_order_index + 1}/{len(gamma_order_old)} "
            f"old={gamma_old:g} reported={gamma_reported:g} objective={gamma_objective:g} "
            f"best_val={best_gamma_val:.6g}",
            flush=True,
        )

    meta = {
        "task": "bc260930_task021_a1a2_mechanism_diagnostics",
        "method": args.method,
        "dataset": args.dataset,
        "M": int(args.M),
        "repeat": int(args.repeat),
        "path_seed": int(args.path_seed),
        "direction": args.direction,
        "data_npz": str(args.data_npz),
        "seed": int(seed),
        "gamma_grid_old_bc": gamma_grid_old,
        "vg_gamma_rule": "gamma_vg = gamma_bc_old + ln2",
        "delta": float(args.delta),
        "steps_per_gamma": int(args.steps_per_gamma),
        "eval_every": int(args.eval_every),
        "restore_best_per_gamma": bool(args.restore_best_per_gamma),
        "saved_dense_vectors": ["m", "p", "w"] if args.method in BC_METHODS else ["m", "v"],
        "best_overall": best_overall_meta,
    }
    output_arrays = {
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
        "support_idx": np.vstack(support_rows).astype(np.int16) if support_rows else np.empty((0, int(args.support_k_max)), dtype=np.int16),
    }
    for key, values in scalar_rows.items():
        dtype = np.float32
        if key in {"gamma_order_index", "gamma_idx", "local_step", "global_step", "K", "exact_tp", "exact_fp", "exact_fn", "block_tp", "block_fp", "block_fn"}:
            dtype = np.int32
        output_arrays[key] = np.asarray(values, dtype=dtype)
    for key, values in latent.items():
        output_arrays[key] = np.stack(values).astype(np.float32) if values else np.empty((0, p_dim), dtype=np.float32)

    save_npz(output, bool(args.compress), **output_arrays)
    elapsed = time.perf_counter() - t0
    completion.parent.mkdir(parents=True, exist_ok=True)
    completion.write_text(json.dumps({
        "status": "complete",
        "output": str(output),
        "elapsed_sec": elapsed,
        "output_bytes": output.stat().st_size,
        "n_eval": int(len(output_arrays["K"])),
        "method": args.method,
        "dataset": args.dataset,
        "M": int(args.M),
        "repeat": int(args.repeat),
        "path_seed": int(args.path_seed),
        "direction": args.direction,
        "best_overall": best_overall_meta,
    }, indent=2, sort_keys=True) + "\n")
    print(f"saved {output} elapsed_sec={elapsed:.2f} bytes={output.stat().st_size}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data-npz", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--M", type=int, required=True)
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--path-seed", type=int, required=True)
    parser.add_argument("--direction", choices=["forward", "backward"], required=True)
    parser.add_argument("--method", choices=ALL_METHODS, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--completion", required=True)
    parser.add_argument("--gamma-grid", required=True)
    parser.add_argument("--steps-per-gamma", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--support-k-max", type=int, default=80)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--w-floor", type=float, default=0.01)
    parser.add_argument("--w-floor-tau", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=999999)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--lr-final", type=float, default=1e-5)
    parser.add_argument("--base-seed", type=int, default=26093021)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--restore-best-per-gamma", action="store_true")
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
