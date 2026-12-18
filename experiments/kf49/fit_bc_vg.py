#!/usr/bin/env python3
"""Fit one numerical path for one semi-synthetic response and noise level."""

from __future__ import annotations

from blumecapel.paths import ROOT
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from blumecapel.kf49_variational import (
    ALL_METHODS,
    FINITE_BC,
    PINNED_BC,
    VG_POS_MATCHED,
    clamp_parameters,
    delta_from_pplus,
    evaluate_objective,
    gamma_for_objective,
    initialize_parameters,
    trainable_tensors,
)


def atomic_savez(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def stable_seed(base: int, *parts: object) -> int:
    payload = "|".join(str(part) for part in (base,) + parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def build_windows(
    X: np.ndarray,
    y: np.ndarray,
    starts: np.ndarray,
    months: int,
    validation_months: int,
    test_months: int,
) -> Tuple[np.ndarray, ...]:
    train_X, train_y, validation_X, validation_y, test_X, test_y = [], [], [], [], [], []
    for start_value in starts:
        start = int(start_value)
        train_end = start - validation_months
        train_start = train_end - months
        train_X.append(X[train_start:train_end])
        train_y.append(y[train_start:train_end])
        validation_X.append(X[train_end:start])
        validation_y.append(y[train_end:start])
        test_X.append(X[start:start + test_months])
        test_y.append(y[start:start + test_months])
    return tuple(np.asarray(value, dtype=np.float32) for value in (
        train_X, train_y, validation_X, validation_y, test_X, test_y,
    ))


def hard_prune(effective: np.ndarray, k_soft: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    result = np.zeros_like(effective)
    k_hard = np.clip(np.rint(k_soft).astype(np.int64), 0, effective.shape[1])
    for row, k in enumerate(k_hard):
        if int(k) > 0:
            chosen = np.argpartition(np.abs(effective[row]), -int(k))[-int(k):]
            result[row, chosen] = effective[row, chosen]
    return result, k_hard


def prediction_metrics(X: np.ndarray, y: np.ndarray, coefficients: np.ndarray) -> Dict[str, np.ndarray]:
    prediction = np.einsum("bmn,bn->bm", X, coefficients, optimize=True)
    residual = y - prediction
    rmse = np.sqrt(np.mean(residual * residual, axis=1))
    mae = np.mean(np.abs(residual), axis=1)
    corr = np.full(y.shape[0], np.nan, dtype=np.float64)
    for row in range(y.shape[0]):
        if np.std(y[row]) > 0.0 and np.std(prediction[row]) > 0.0:
            corr[row] = np.corrcoef(y[row], prediction[row])[0, 1]
    denominator = np.maximum(np.sum(np.abs(coefficients), axis=1), 1e-15)
    return {
        "rmse": rmse.astype(np.float64),
        "mae": mae.astype(np.float64),
        "corr": corr,
        "negative_mass": (
            np.sum(np.maximum(-coefficients, 0.0), axis=1) / denominator
        ).astype(np.float64),
        "negative_count": np.sum(coefficients < 0.0, axis=1).astype(np.int64),
        "coefficient_sum": np.sum(coefficients, axis=1).astype(np.float64),
        "coefficient_l1": np.sum(np.abs(coefficients), axis=1).astype(np.float64),
    }


def allocate_candidates(
    n_gamma: int, k_max: int, n_folds: int, n_features: int
) -> Dict[str, np.ndarray]:
    shape = (n_gamma, k_max, n_folds)
    arrays: Dict[str, np.ndarray] = {
        "eligible": np.zeros(shape, dtype=np.uint8),
        "best_step": np.full(shape, -1, dtype=np.int32),
        "k_soft": np.full(shape, np.nan, dtype=np.float32),
        "validation_rmse": np.full(shape, np.inf, dtype=np.float64),
        "test_rmse": np.full(shape, np.nan, dtype=np.float64),
        "test_mae": np.full(shape, np.nan, dtype=np.float64),
        "test_corr": np.full(shape, np.nan, dtype=np.float64),
        "negative_mass": np.full(shape, np.nan, dtype=np.float64),
        "negative_count": np.full(shape, -1, dtype=np.int16),
        "coefficient_sum": np.full(shape, np.nan, dtype=np.float64),
        "coefficient_l1": np.full(shape, np.nan, dtype=np.float64),
        "coefficient_l2_error": np.full(shape, np.nan, dtype=np.float64),
        "true_positive_count": np.full(shape, -1, dtype=np.int16),
        "exact_support": np.zeros(shape, dtype=np.uint8),
        "true_positive_sign_count": np.full(shape, -1, dtype=np.int16),
        "vfe": np.full(shape, np.nan, dtype=np.float64),
        "data_term": np.full(shape, np.nan, dtype=np.float64),
        "occupancy_negative_entropy": np.full(shape, np.nan, dtype=np.float64),
        "sign_negative_entropy": np.full(shape, np.nan, dtype=np.float64),
        "prior_term": np.full(shape, np.nan, dtype=np.float64),
        "variance_correction": np.full(shape, np.nan, dtype=np.float64),
        "profiled_beta": np.full(shape, np.nan, dtype=np.float64),
        "coefficient_indices": np.full(shape + (k_max,), -1, dtype=np.int16),
        "coefficient_values": np.zeros(shape + (k_max,), dtype=np.float32),
    }
    return arrays


def update_candidates(
    arrays: Dict[str, np.ndarray],
    gamma_index: int,
    step: int,
    state: Dict[str, torch.Tensor],
    validation_X: np.ndarray,
    validation_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    beta_true: np.ndarray,
    support_indices: np.ndarray,
    k_max: int,
) -> int:
    effective = state["eff"].detach().cpu().numpy()
    k_soft = state["k_soft"].detach().cpu().numpy()
    hard, nominal_k_hard = hard_prune(effective, k_soft)
    validation = prediction_metrics(validation_X, validation_y, hard)
    test = prediction_metrics(test_X, test_y, hard)
    state_numpy = {
        key: state[key].detach().cpu().numpy()
        for key in (
            "loss_vec", "data_term", "occupancy_negative_entropy",
            "sign_negative_entropy", "prior_term", "varcorr", "profiled_beta",
        )
    }
    true_support = set(int(value) for value in support_indices)
    updates = 0
    for fold, _nominal_k in enumerate(nominal_k_hard):
        coefficient = hard[fold]
        # Usually this equals round(K_soft).  Hard-positive VG is the one
        # exception: its projection can create exact-zero magnitudes, so the
        # scientifically meaningful realized sparsity is the number of
        # nonzero effective coefficients after pruning.
        k = int(np.count_nonzero(coefficient))
        if k < 1 or k > k_max:
            continue
        slot = k - 1
        candidate_validation = float(validation["rmse"][fold])
        if not candidate_validation < float(arrays["validation_rmse"][gamma_index, slot, fold]):
            continue
        selected_indices = np.flatnonzero(coefficient != 0.0)
        if len(selected_indices) != k:
            raise RuntimeError(f"Hard support mismatch: expected {k}, found {len(selected_indices)}")
        selected_indices = np.sort(selected_indices)
        selected_set = set(int(value) for value in selected_indices)
        true_positive_count = len(selected_set.intersection(true_support))
        arrays["eligible"][gamma_index, slot, fold] = 1
        arrays["best_step"][gamma_index, slot, fold] = int(step)
        arrays["k_soft"][gamma_index, slot, fold] = float(k_soft[fold])
        arrays["validation_rmse"][gamma_index, slot, fold] = candidate_validation
        for metric in (
            "test_rmse", "test_mae", "test_corr", "negative_mass", "negative_count",
            "coefficient_sum", "coefficient_l1",
        ):
            source_name = metric[5:] if metric.startswith("test_") else metric
            arrays[metric][gamma_index, slot, fold] = test[source_name][fold]
        arrays["coefficient_l2_error"][gamma_index, slot, fold] = float(
            np.linalg.norm(coefficient.astype(np.float64) - beta_true)
        )
        arrays["true_positive_count"][gamma_index, slot, fold] = true_positive_count
        arrays["exact_support"][gamma_index, slot, fold] = int(selected_set == true_support)
        arrays["true_positive_sign_count"][gamma_index, slot, fold] = int(
            np.sum(coefficient[support_indices] > 0.0)
        )
        arrays["vfe"][gamma_index, slot, fold] = state_numpy["loss_vec"][fold]
        arrays["data_term"][gamma_index, slot, fold] = state_numpy["data_term"][fold]
        arrays["occupancy_negative_entropy"][gamma_index, slot, fold] = state_numpy[
            "occupancy_negative_entropy"
        ][fold]
        arrays["sign_negative_entropy"][gamma_index, slot, fold] = state_numpy[
            "sign_negative_entropy"
        ][fold]
        arrays["prior_term"][gamma_index, slot, fold] = state_numpy["prior_term"][fold]
        arrays["variance_correction"][gamma_index, slot, fold] = state_numpy["varcorr"][fold]
        arrays["profiled_beta"][gamma_index, slot, fold] = state_numpy["profiled_beta"][fold]
        arrays["coefficient_indices"][gamma_index, slot, fold, :k] = selected_indices
        arrays["coefficient_indices"][gamma_index, slot, fold, k:] = -1
        arrays["coefficient_values"][gamma_index, slot, fold, :k] = coefficient[selected_indices]
        arrays["coefficient_values"][gamma_index, slot, fold, k:] = 0.0
        updates += 1
    return updates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default=str(ROOT / "data/kf49/inputs.npz"))
    parser.add_argument("--config", default=str(ROOT / "experiments/kf49/bc_production.json"))
    parser.add_argument("--method", required=True, choices=ALL_METHODS)
    parser.add_argument("--p-plus", type=float, default=float("nan"))
    parser.add_argument("--r2-index", type=int, required=True)
    parser.add_argument("--response-replicate", type=int, required=True)
    parser.add_argument("--path-seed", type=int, required=True)
    parser.add_argument("--direction", choices=["forward", "backward"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--completion-json", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    started = time.time()
    config = json.loads(Path(args.config).read_text())
    with np.load(args.prepared, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float64)
        Y = np.asarray(data["Y"], dtype=np.float64)
        beta_true = np.asarray(data["beta_true"], dtype=np.float64)
        support_indices = np.asarray(data["support_indices"], dtype=np.int64)
        starts = np.asarray(data["test_start_indices"], dtype=np.int64)
        r2_grid = np.asarray(data["r2_grid"], dtype=np.float64)
        response_seeds = np.asarray(data["response_seeds"], dtype=np.int64)
    if not 0 <= args.r2_index < len(r2_grid):
        raise IndexError("r2-index out of range")
    if not 0 <= args.response_replicate < Y.shape[1]:
        raise IndexError("response-replicate out of range")
    y = Y[args.r2_index, args.response_replicate]

    method = str(args.method)
    if method == FINITE_BC:
        if not np.isfinite(args.p_plus):
            raise ValueError("bc_delta requires --p-plus")
        p_plus = float(args.p_plus)
        delta = delta_from_pplus(p_plus)
    else:
        p_plus = 1.0 if method in (
            PINNED_BC, VG_POS_MATCHED, "vg_positive_hard", "vg_positive_softplus"
        ) else None
        delta = None

    device = torch.device(args.device)
    if device.type != "cpu":
        raise ValueError("Task010 is CPU-only")
    torch.set_num_threads(max(1, int(config.get("torch_threads", 1))))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # The parameterization-matched positive VG exists only as an implementation
    # audit for pinned-positive BC.  Give those two labels the same numerical
    # seed so identical objectives also traverse identical optimizer paths.
    seed_method = PINNED_BC if method == VG_POS_MATCHED else method
    numerical_seed = stable_seed(
        int(config["base_seed"]), seed_method, p_plus, args.r2_index,
        args.response_replicate, args.path_seed, args.direction,
    )
    np.random.seed(numerical_seed)
    gammas = [float(value) for value in config["gamma_bc_grid"]]
    path_gammas = gammas if args.direction == "forward" else list(reversed(gammas))
    gamma_indices = {value: index for index, value in enumerate(gammas)}
    months_grid = [int(value) for value in config["train_months_grid"]]
    validation_months = int(config["validation_months"])
    test_months = int(config["test_months"])
    k_max = int(config["k_max"])
    all_month_records = []
    numerical_failure_count = 0

    print(
        f"START method={method} p_plus={p_plus} R2={r2_grid[args.r2_index]:g} "
        f"response={args.response_replicate} path_seed={args.path_seed} "
        f"direction={args.direction} folds={len(starts)}",
        flush=True,
    )
    for months in months_grid:
        train_X, train_y, validation_X, validation_y, test_X, test_y = build_windows(
            X, y, starts, months, validation_months, test_months
        )
        X_t = torch.tensor(train_X, dtype=torch.float32, device=device)
        y_t = torch.tensor(train_y, dtype=torch.float32, device=device)
        torch.manual_seed(stable_seed(numerical_seed, months))
        params = initialize_parameters(
            method, len(starts), X.shape[1], device,
            p_plus=p_plus if method == FINITE_BC else None,
            finite_bc_initialization=str(config["finite_bc_initialization"]),
        )
        candidate_arrays = allocate_candidates(
            len(gammas), k_max, len(starts), X.shape[1]
        )
        for order, gamma_label in enumerate(path_gammas):
            gamma_index = gamma_indices[gamma_label]
            gamma_objective = gamma_for_objective(
                method, gamma_label, bool(config["vg_signed_gamma_shift_log2"])
            )
            optimizer = torch.optim.AdamW(
                trainable_tensors(params),
                lr=float(config["learning_rate"]),
                weight_decay=0.0,
            )
            gamma_updates = 0
            gamma_started = time.perf_counter()
            steps = int(config["steps_per_gamma"])
            for step in range(steps + 1):
                evaluate = step == 0 or step % int(config["eval_every"]) == 0 or step == steps
                if evaluate:
                    with torch.no_grad():
                        state = evaluate_objective(
                            method, X_t, y_t, params, gamma_objective,
                            float(delta) if delta is not None else 0.0,
                            float(config["w_floor"]), float(config["w_floor_tau"]),
                            float(config["eps"]),
                        )
                    if not bool(torch.isfinite(state["loss"])):
                        numerical_failure_count += 1
                    else:
                        gamma_updates += update_candidates(
                            candidate_arrays, gamma_index, step, state,
                            validation_X, validation_y, test_X, test_y,
                            beta_true, support_indices, k_max,
                        )
                if step == steps:
                    break
                fraction = step / max(1, steps)
                learning_rate = float(config["learning_rate_final"]) + 0.5 * (
                    float(config["learning_rate"]) - float(config["learning_rate_final"])
                ) * (1.0 + math.cos(math.pi * fraction))
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                state_for_gradient = evaluate_objective(
                    method, X_t, y_t, params, gamma_objective,
                    float(delta) if delta is not None else 0.0,
                    float(config["w_floor"]), float(config["w_floor_tau"]),
                    float(config["eps"]),
                )
                if not bool(torch.isfinite(state_for_gradient["loss"])):
                    raise FloatingPointError("Nonfinite training objective")
                state_for_gradient["loss"].backward()
                optimizer.step()
                clamp_parameters(method, params)
            print(
                f"M={months} gamma={order+1}/{len(path_gammas)} label={gamma_label:g} "
                f"candidate_updates={gamma_updates} elapsed={time.perf_counter()-gamma_started:.1f}s",
                flush=True,
            )
        all_month_records.append(candidate_arrays)

    arrays: Dict[str, object] = {
        "metadata_json": np.asarray(json.dumps({
            "task_name": config["task_name"],
            "method": method,
            "p_plus": p_plus,
            "delta": delta,
            "r2_index": int(args.r2_index),
            "target_r2": float(r2_grid[args.r2_index]),
            "response_replicate": int(args.response_replicate),
            "response_seed": int(response_seeds[args.response_replicate]),
            "path_seed": int(args.path_seed),
            "numerical_seed": int(numerical_seed),
            "seed_method": seed_method,
            "direction": args.direction,
            "finite_bc_initialization": config["finite_bc_initialization"],
            "candidate_rule": "minimum validation RMSE checkpoint within path/gamma/exact-natural-K",
            "post_selection_refit": False,
            "elapsed_sec": time.time() - started,
        }, sort_keys=True, allow_nan=False)),
        "train_months": np.asarray(months_grid, dtype=np.int64),
        "gamma_bc_label": np.asarray(gammas, dtype=np.float64),
        "test_start_indices": starts,
        "target_r2": np.asarray(float(r2_grid[args.r2_index])),
        "response_seed": np.asarray(int(response_seeds[args.response_replicate])),
        "beta_true": beta_true,
        "support_indices": support_indices,
        "numerical_failure_count": np.asarray(numerical_failure_count, dtype=np.int64),
    }
    for key in all_month_records[0]:
        arrays[f"candidate_{key}"] = np.stack([record[key] for record in all_month_records])

    output = Path(args.output).resolve()
    atomic_savez(output, **arrays)
    completion = Path(args.completion_json).resolve()
    completion.parent.mkdir(parents=True, exist_ok=True)
    completion.write_text(json.dumps({
        "status": "complete",
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "method": method,
        "p_plus": p_plus,
        "r2_index": int(args.r2_index),
        "response_replicate": int(args.response_replicate),
        "path_seed": int(args.path_seed),
        "direction": args.direction,
        "numerical_failure_count": numerical_failure_count,
    }, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"DONE output={output}", flush=True)


if __name__ == "__main__":
    main()
