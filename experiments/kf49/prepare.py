#!/usr/bin/env python3
"""Create the frozen positive-coefficient KF49 semi-synthetic responses."""

from __future__ import annotations

from blumecapel.paths import ROOT
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_savez(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def normalize_name(value: str) -> str:
    value = str(value)
    return value[:-7] if value.endswith("_excess") else value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-npz", required=True, help="Original KF49 source matching the configured SHA256")
    parser.add_argument("--config", default=str(ROOT / "experiments/kf49/bc_production.json"))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text())
    source = Path(args.source_npz).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    actual_hash = sha256(source)
    if actual_hash != str(config["dataset_npz_sha256"]):
        raise RuntimeError(f"Dataset SHA256 mismatch: {actual_hash}")

    # The hash-verified source stores metadata as object arrays.  Normalize
    # those fields immediately; the prepared archive never requires pickle.
    with np.load(source, allow_pickle=True) as data:
        X = np.asarray(data["X"], dtype=np.float64)
        original_y = np.asarray(data["y"], dtype=np.float64)
        dates = np.asarray(data["dates"]).astype(str)
        raw_feature_names = np.asarray(data["feature_names"]).astype(str)
    feature_names = np.asarray([normalize_name(value) for value in raw_feature_names])

    if X.shape != (685, 49) or original_y.shape != (685,):
        raise RuntimeError(f"Unexpected source shapes: X={X.shape}, y={original_y.shape}")
    if len(set(feature_names.tolist())) != X.shape[1]:
        raise RuntimeError("Feature names are not unique after normalization")
    if not np.all(np.isfinite(X)):
        raise RuntimeError("Nonfinite design values")

    support_names = [normalize_name(value) for value in config["true_support_names"]]
    support_coefficients = np.asarray(config["true_support_coefficients"], dtype=np.float64)
    if len(support_names) != len(support_coefficients):
        raise RuntimeError("Support names and coefficients differ in length")
    if len(set(support_names)) != len(support_names):
        raise RuntimeError("Duplicate true-support feature")
    if np.any(support_coefficients <= 0.0):
        raise RuntimeError("All active ground-truth coefficients must be strictly positive")
    if not np.isclose(np.sum(support_coefficients), 1.0, atol=1e-12):
        raise RuntimeError("Ground-truth coefficients must sum to one")

    lookup = {name: index for index, name in enumerate(feature_names.tolist())}
    missing = [name for name in support_names if name not in lookup]
    if missing:
        raise RuntimeError(f"Missing support features: {missing}")
    support_indices = np.asarray([lookup[name] for name in support_names], dtype=np.int64)
    beta_true = np.zeros(X.shape[1], dtype=np.float64)
    beta_true[support_indices] = support_coefficients
    signal = X @ beta_true

    reference_months = int(config["noise_scale_reference_months"])
    if not 2 <= reference_months <= len(signal):
        raise RuntimeError("Invalid noise-scale reference length")
    signal_sd_reference = float(np.std(signal[:reference_months], ddof=1))
    if not signal_sd_reference > 0.0:
        raise RuntimeError("Ground-truth signal has zero reference variance")

    r2_grid = np.asarray(config["noise_r2_grid"], dtype=np.float64)
    if np.any((r2_grid <= 0.0) | (r2_grid >= 1.0)):
        raise RuntimeError("Every target R2 must lie strictly between zero and one")
    noise_sigma = signal_sd_reference * np.sqrt((1.0 - r2_grid) / r2_grid)
    response_replicates = int(config["response_replicates"])
    response_seeds = np.arange(
        int(config["response_seed_base"]),
        int(config["response_seed_base"]) + response_replicates,
        dtype=np.int64,
    )
    standard_noise = np.empty((response_replicates, len(signal)), dtype=np.float64)
    for replicate, seed in enumerate(response_seeds):
        generator = np.random.Generator(np.random.PCG64(int(seed)))
        standard_noise[replicate] = generator.standard_normal(len(signal))
    Y = signal[None, None, :] + noise_sigma[:, None, None] * standard_noise[None, :, :]

    first_test = int(config["first_test_index"])
    horizon = int(config["test_months"])
    step = int(config["test_step_months"])
    starts = np.arange(first_test, len(signal) - horizon + 1, step, dtype=np.int64)
    if config.get("max_folds") is not None:
        starts = starts[: int(config["max_folds"])]
    validation = int(config["validation_months"])
    maximum_window = max(int(value) for value in config["train_months_grid"])
    if starts.size == 0 or int(starts[0]) < maximum_window + validation:
        raise RuntimeError("Rolling windows are not feasible")

    correlation_reference = np.corrcoef(X[:reference_months], rowvar=False)
    support_correlation = correlation_reference[np.ix_(support_indices, support_indices)]
    off_diagonal = support_correlation[np.triu_indices(len(support_indices), 1)]
    provenance = {
        "task_name": str(config["task_name"]),
        "config": str(config_path),
        "source": str(source),
        "source_sha256": actual_hash,
        "shape": list(X.shape),
        "date_min": str(dates[0]),
        "date_max": str(dates[-1]),
        "original_response_used": False,
        "response_model": "Y[r2,rep,t] = X[t] @ beta_true + sigma[r2] * z[rep,t]",
        "standard_noise_paired_across_r2": True,
        "true_support_names": support_names,
        "true_support_indices_zero_based": support_indices.tolist(),
        "true_coefficients": support_coefficients.tolist(),
        "true_K": int(len(support_indices)),
        "beta_sum": float(np.sum(beta_true)),
        "noise_r2_grid": r2_grid.tolist(),
        "noise_sigma": noise_sigma.tolist(),
        "noise_scale_reference_months": reference_months,
        "signal_sd_reference": signal_sd_reference,
        "support_mean_pairwise_correlation_reference": float(np.mean(off_diagonal)),
        "support_min_pairwise_correlation_reference": float(np.min(off_diagonal)),
        "support_max_pairwise_correlation_reference": float(np.max(off_diagonal)),
        "response_replicates": response_replicates,
        "n_folds": int(starts.size),
        "train_months_grid": list(config["train_months_grid"]),
        "validation_months": validation,
        "test_months": horizon,
        "preprocessing": "decimal excess returns; no centering or featurewise scaling",
    }

    output = Path(args.output).resolve()
    atomic_savez(
        output,
        X=X,
        Y=Y,
        signal=signal,
        beta_true=beta_true,
        support_indices=support_indices,
        support_names=np.asarray(support_names),
        feature_names=feature_names,
        dates=dates,
        r2_grid=r2_grid,
        noise_sigma=noise_sigma,
        response_seeds=response_seeds,
        test_start_indices=starts,
        provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)),
    )
    print(json.dumps({**provenance, "prepared": str(output), "prepared_sha256": sha256(output)}, indent=2))


if __name__ == "__main__":
    main()
