#!/usr/bin/env python3
"""Recompute two-feature toy landscapes under the current BC prior.

Purpose
-------
This script creates fresh landscape grids for the manuscript toy model using
the current prior notation

    P(s_i | gamma, delta)
      = exp(-gamma * s_i^2 - delta * s_i)
        / (1 + 2 * exp(-gamma) * cosh(delta)).

It deliberately does not reuse the old Task002/Task005 gamma convention.  The
gamma values passed here are the gamma values that should appear in the revised
manuscript.

Default sweep
-------------
The default gamma grid is

    gamma in {-20, -5, 0, log(2), 5, 10}.

The default sign-prior grid is specified by

    pi_plus = P(s_i = +1 | s_i != 0)
            in {0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99},

which corresponds to

    delta = 0.5 * log((1 - pi_plus) / pi_plus).

Thus pi_plus=0.30 gives one positive delta, pi_plus=0.50 gives neutral BC,
and larger pi_plus values give increasingly negative delta values favoring the
positive active state.  This is the useful grid for a later nonnegative-sign
prior discussion without hiding the fact that delta is a soft sign prior, not
a hard nonnegative constraint.

What is computed
----------------
For each (gamma, delta, w1, w2) grid point, the script computes:

* exact nine-state BC negative log marginal;
* BC mean-field optimum over (m1, m2, p1, p2);
* VG mean-field optimum over all four signed amplitude branches, using the
  same gamma value as the BC run.  VG has no delta parameter.  A constant-shifted
  VG value is also written for display, but panelwise landscape normalization is
  unaffected by additive constants.

How to run locally
------------------
From /Users/duanx3/Documents/VarGarrote:

    python Biowulfmirror/biowulf_vg2bc_upload/scripts/compute_toy_current_prior_landscapes.py \
      --workers 4

For a quick smoke test:

    python Biowulfmirror/biowulf_vg2bc_upload/scripts/compute_toy_current_prior_landscapes.py \
      --gamma-values=0 \
      --pplus-values=0.5 \
      --grid-size 5 \
      --starts 3 \
      --output-dir /tmp/toy_current_prior_smoke

If the full 51 x 51 x 6 x 7 sweep is too slow locally, run the same command in
a Biowulf interactive session.  It is a CPU-only deterministic recomputation
and does not require the old Task002/Task005 output files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp


SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[3]
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "Biowulfmirror"
    / "biowulf_vg2bc_upload"
    / "results"
    / "toy_current_prior_landscapes"
)

BC_STATES = np.asarray(list(itertools.product((-1, 0, 1), repeat=2)), dtype=float)
VG_STATES = np.asarray(list(itertools.product((0, 1), repeat=2)), dtype=float)
SIGN_STATES = ((1, 1), (1, -1), (-1, 1), (-1, -1))
LOWER = 1e-9
UPPER = 1.0 - 1e-9


@dataclass(frozen=True)
class ToyData:
    X1: np.ndarray
    X2: np.ndarray
    y: np.ndarray
    seed: int
    response_noise_sd: float

    @property
    def M(self) -> int:
        return int(self.y.size)


@dataclass(frozen=True)
class PanelSpec:
    gamma: float
    gamma_label: str
    gamma_tag: str
    pplus: float
    delta: float
    pplus_tag: str
    output_dir: str
    beta: float
    starts: int
    maxiter: int
    seed: int
    grid_size: int
    w_min: float
    w_max: float
    kkt_tol: float
    overwrite: bool


def make_toy_data(seed: int = 42, M: int = 30) -> ToyData:
    """Reproduce the two-feature toy data used in the earlier landscape tasks."""
    rng = np.random.RandomState(int(seed))
    X1 = rng.normal(0.0, 1.0, int(M))
    X2 = X1 + rng.normal(0.0, 0.1, int(M))
    response_noise_sd = 0.5
    y = 1.5 * X1 + 1.5 * X2 + rng.normal(0.0, response_noise_sd, int(M))
    return ToyData(X1=X1, X2=X2, y=y, seed=int(seed), response_noise_sd=response_noise_sd)


def log_z_bc(gamma: float, delta: float) -> float:
    return float(logsumexp([0.0, -float(gamma) - float(delta), -float(gamma) + float(delta)]))


def log_z_vg(gamma: float) -> float:
    return float(np.logaddexp(0.0, -float(gamma)))


def pplus_to_delta(pplus: float) -> float:
    p = float(pplus)
    if not (0.0 < p < 1.0):
        raise ValueError(f"pplus must be in (0, 1), got {pplus}")
    return float(0.5 * math.log((1.0 - p) / p))


def delta_to_pplus(delta: float) -> float:
    return float(1.0 / (1.0 + math.exp(2.0 * float(delta))))


def prior_activity_probability(gamma: float, delta: float) -> float:
    log_active_weight = float(logsumexp([-float(gamma) - float(delta), -float(gamma) + float(delta)]))
    return float(math.exp(log_active_weight - log_z_bc(gamma, delta)))


def _binary_neg_entropy(u: np.ndarray) -> np.ndarray:
    return u * np.log(u) + (1.0 - u) * np.log(1.0 - u)


def _binary_neg_entropy_grad(u: np.ndarray) -> np.ndarray:
    return np.log(u) - np.log1p(-u)


def exact_bc_stats(data: ToyData, w1: float, w2: float, gamma: float, delta: float, beta: float) -> dict[str, float]:
    s1 = BC_STATES[:, 0, None]
    s2 = BC_STATES[:, 1, None]
    pred = float(w1) * s1 * data.X1 + float(w2) * s2 * data.X2
    energy = 0.5 * np.sum((data.y - pred) ** 2, axis=1)
    activity = np.sum(BC_STATES * BC_STATES, axis=1)
    polarization = np.sum(BC_STATES, axis=1)
    log_prior = -float(gamma) * activity - float(delta) * polarization - 2.0 * log_z_bc(gamma, delta)
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    log_terms = log_prior + log_lik_norm - float(beta) * energy
    log_marginal = float(logsumexp(log_terms))
    posterior = np.exp(log_terms - log_marginal)
    return {
        "nll": -log_marginal,
        "mean_s1": float(posterior @ BC_STATES[:, 0]),
        "mean_s2": float(posterior @ BC_STATES[:, 1]),
        "activity1": float(posterior @ (BC_STATES[:, 0] ** 2)),
        "activity2": float(posterior @ (BC_STATES[:, 1] ** 2)),
        "map_s1": float(BC_STATES[int(np.argmax(posterior)), 0]),
        "map_s2": float(BC_STATES[int(np.argmax(posterior)), 1]),
    }


def exact_vg_stats(data: ToyData, signed_w1: float, signed_w2: float, gamma: float, beta: float) -> dict[str, float]:
    z1 = VG_STATES[:, 0, None]
    z2 = VG_STATES[:, 1, None]
    pred = float(signed_w1) * z1 * data.X1 + float(signed_w2) * z2 * data.X2
    energy = 0.5 * np.sum((data.y - pred) ** 2, axis=1)
    activity = np.sum(VG_STATES, axis=1)
    log_prior = -float(gamma) * activity - 2.0 * log_z_vg(gamma)
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    log_terms = log_prior + log_lik_norm - float(beta) * energy
    log_marginal = float(logsumexp(log_terms))
    posterior = np.exp(log_terms - log_marginal)
    return {
        "nll": -log_marginal,
        "activity1": float(posterior @ VG_STATES[:, 0]),
        "activity2": float(posterior @ VG_STATES[:, 1]),
    }


def bc_objective_and_grad(
    params: np.ndarray,
    data: ToyData,
    w1: float,
    w2: float,
    gamma: float,
    delta: float,
    beta: float,
) -> tuple[float, np.ndarray]:
    m = np.asarray(params[:2], dtype=float)
    p = np.asarray(params[2:], dtype=float)
    q = 2.0 * p - 1.0
    w = np.asarray((w1, w2), dtype=float)
    X = np.column_stack((data.X1, data.X2))
    x2 = np.sum(X * X, axis=0)

    eff = w * m * q
    residual = data.y - X @ eff
    rss = float(residual @ residual)
    var_s = m - (m * q) ** 2
    varcorr = float(np.sum(w * w * x2 * var_s))
    energy = 0.5 * (rss + varcorr)

    neg_entropy_p = _binary_neg_entropy(p)
    neg_entropy = float(np.sum(_binary_neg_entropy(m) + m * neg_entropy_p))
    prior = float(gamma) * float(np.sum(m))
    prior += float(delta) * float(np.sum(m * q))
    prior += 2.0 * log_z_bc(gamma, delta)
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    value = float(beta) * energy - log_lik_norm + prior + neg_entropy

    xtr = X.T @ residual
    grad_m = float(beta) * (
        -w * q * xtr + 0.5 * w * w * x2 * (1.0 - 2.0 * m * q * q)
    )
    grad_m += float(gamma) + float(delta) * q
    grad_m += _binary_neg_entropy_grad(m) + neg_entropy_p

    grad_p = float(beta) * (
        -2.0 * w * m * xtr - 2.0 * w * w * x2 * m * m * q
    )
    grad_p += 2.0 * float(delta) * m
    grad_p += m * _binary_neg_entropy_grad(p)
    return float(value), np.concatenate((grad_m, grad_p))


def vg_objective_and_grad(
    params: np.ndarray,
    data: ToyData,
    signed_w1: float,
    signed_w2: float,
    gamma: float,
    beta: float,
) -> tuple[float, np.ndarray]:
    m = np.asarray(params, dtype=float)
    w = np.asarray((signed_w1, signed_w2), dtype=float)
    X = np.column_stack((data.X1, data.X2))
    x2 = np.sum(X * X, axis=0)

    eff = w * m
    residual = data.y - X @ eff
    rss = float(residual @ residual)
    varcorr = float(np.sum(w * w * x2 * m * (1.0 - m)))
    energy = 0.5 * (rss + varcorr)

    prior = float(gamma) * float(np.sum(m)) + 2.0 * log_z_vg(gamma)
    neg_entropy = float(np.sum(_binary_neg_entropy(m)))
    log_lik_norm = 0.5 * data.M * math.log(float(beta) / (2.0 * math.pi))
    value = float(beta) * energy - log_lik_norm + prior + neg_entropy

    xtr = X.T @ residual
    grad = float(beta) * (
        -w * xtr + 0.5 * w * w * x2 * (1.0 - 2.0 * m)
    )
    grad += float(gamma) + _binary_neg_entropy_grad(m)
    return float(value), grad


def _structured_starts(kind: str) -> list[np.ndarray]:
    if kind == "bc":
        values = (
            (0.50, 0.50, 0.50, 0.50),
            (0.95, 0.05, 0.95, 0.95),
            (0.05, 0.95, 0.95, 0.95),
            (0.95, 0.95, 0.95, 0.95),
            (0.95, 0.95, 0.95, 0.05),
            (0.95, 0.95, 0.05, 0.95),
            (0.95, 0.95, 0.05, 0.05),
            (0.05, 0.05, 0.50, 0.50),
        )
    elif kind == "vg":
        values = ((0.50, 0.50), (0.95, 0.05), (0.05, 0.95), (0.95, 0.95), (0.05, 0.05))
    else:
        raise ValueError(kind)
    return [np.asarray(value, dtype=float) for value in values]


def _make_starts(kind: str, n_starts: int, seed: int) -> list[np.ndarray]:
    starts = _structured_starts(kind)[: max(0, int(n_starts))]
    rng = np.random.default_rng(int(seed))
    dim = 4 if kind == "bc" else 2
    while len(starts) < int(n_starts):
        starts.append(rng.uniform(0.02, 0.98, size=dim))
    return starts


def _projected_grad_inf(x: np.ndarray, grad: np.ndarray) -> float:
    projected = np.asarray(grad, dtype=float).copy()
    at_lower = np.asarray(x) <= LOWER * 10.0
    at_upper = np.asarray(x) >= 1.0 - LOWER * 10.0
    projected[at_lower & (projected > 0.0)] = 0.0
    projected[at_upper & (projected < 0.0)] = 0.0
    return float(np.max(np.abs(projected)))


def _deduplicate(solutions: list[dict[str, object]], value_tol: float = 1e-8, parameter_tol: float = 1e-5) -> list[dict[str, object]]:
    distinct: list[dict[str, object]] = []
    for sol in sorted(solutions, key=lambda item: float(item["value"])):
        if not any(
            abs(float(sol["value"]) - float(old["value"])) <= value_tol
            and np.linalg.norm(np.asarray(sol["params"]) - np.asarray(old["params"])) <= parameter_tol
            for old in distinct
        ):
            distinct.append(sol)
    return distinct


def _solve(kind: str, objective, args: tuple[object, ...], n_starts: int, seed: int, maxiter: int) -> list[dict[str, object]]:
    solutions: list[dict[str, object]] = []
    dim = 4 if kind == "bc" else 2
    for start_index, x0 in enumerate(_make_starts(kind, n_starts, seed)):
        result = minimize(
            objective,
            x0,
            args=args,
            method="L-BFGS-B",
            jac=True,
            bounds=[(LOWER, UPPER)] * dim,
            options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-10, "maxls": 50},
        )
        params = np.asarray(result.x, dtype=float)
        final_value, final_grad = objective(params, *args)
        final_grad = np.asarray(final_grad, dtype=float)
        solutions.append(
            {
                "value": float(final_value),
                "params": params,
                "success": bool(result.success),
                "status": int(result.status),
                "message": str(result.message),
                "nit": int(result.nit),
                "nfev": int(result.nfev),
                "raw_grad_inf": float(np.max(np.abs(final_grad))),
                "projected_grad_inf": _projected_grad_inf(params, final_grad),
                "start_index": int(start_index),
            }
        )
    return _deduplicate(solutions)


def solve_bc(data: ToyData, w1: float, w2: float, gamma: float, delta: float, beta: float, n_starts: int, seed: int, maxiter: int) -> list[dict[str, object]]:
    return _solve(
        "bc",
        bc_objective_and_grad,
        (data, float(w1), float(w2), float(gamma), float(delta), float(beta)),
        n_starts,
        seed,
        maxiter,
    )


def solve_vg(data: ToyData, signed_w1: float, signed_w2: float, gamma: float, beta: float, n_starts: int, seed: int, maxiter: int) -> list[dict[str, object]]:
    return _solve(
        "vg",
        vg_objective_and_grad,
        (data, float(signed_w1), float(signed_w2), float(gamma), float(beta)),
        n_starts,
        seed,
        maxiter,
    )


def bc_branch_label(params: np.ndarray, threshold: float = 0.5) -> str:
    m1, m2 = np.asarray(params[:2])
    if m1 >= threshold and m2 >= threshold:
        return "both"
    if m1 >= threshold:
        return "feature1"
    if m2 >= threshold:
        return "feature2"
    return "neither"


def vg_branch_label(params: np.ndarray, threshold: float = 0.5) -> str:
    m1, m2 = np.asarray(params[:2])
    if m1 >= threshold and m2 >= threshold:
        return "both"
    if m1 >= threshold:
        return "feature1"
    if m2 >= threshold:
        return "feature2"
    return "neither"


def profile_vg(
    data: ToyData,
    abs_w1: float,
    abs_w2: float,
    gamma: float,
    beta: float,
    n_starts: int,
    seed: int,
    maxiter: int,
) -> dict[str, object]:
    exact_candidates: list[dict[str, object]] = []
    meanfield_candidates: list[dict[str, object]] = []
    for sign_index, (sign1, sign2) in enumerate(SIGN_STATES):
        signed_w1 = int(sign1) * float(abs_w1)
        signed_w2 = int(sign2) * float(abs_w2)
        exact = exact_vg_stats(data, signed_w1, signed_w2, gamma, beta)
        exact.update({"sign1": int(sign1), "sign2": int(sign2)})
        exact_candidates.append(exact)
        solutions = solve_vg(
            data,
            signed_w1,
            signed_w2,
            gamma,
            beta,
            n_starts,
            seed=int(seed) + 1009 * sign_index,
            maxiter=maxiter,
        )
        for solution in solutions:
            item = dict(solution)
            item.update({"sign1": int(sign1), "sign2": int(sign2)})
            meanfield_candidates.append(item)
    return {
        "exact_best": min(exact_candidates, key=lambda item: float(item["nll"])),
        "mf_best": min(meanfield_candidates, key=lambda item: float(item["value"])),
        "mf_candidates": sorted(meanfield_candidates, key=lambda item: float(item["value"])),
    }


def parse_number_token(token: str) -> tuple[float, str, str]:
    text = token.strip()
    lowered = text.lower().replace(" ", "")
    if lowered in {"ln2", "log2", "log(2)", "ln(2)"}:
        return float(math.log(2.0)), r"\ln 2", "ln2"
    if lowered in {"-ln2", "-log2", "-log(2)", "-ln(2)"}:
        return -float(math.log(2.0)), r"-\ln 2", "mln2"
    value = float(text)
    if math.isclose(value, math.log(2.0), rel_tol=0.0, abs_tol=1e-12):
        return value, r"\ln 2", "ln2"
    if math.isclose(value, -math.log(2.0), rel_tol=0.0, abs_tol=1e-12):
        return value, r"-\ln 2", "mln2"
    if math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-12):
        label = str(int(round(value)))
    else:
        label = f"{value:.6g}"
    return value, label, float_tag(value, prefix="g")


def parse_gamma_values(text: str) -> list[tuple[float, str, str]]:
    out = [parse_number_token(token) for token in text.split(",") if token.strip()]
    if not out:
        raise ValueError("gamma list is empty")
    return out


def parse_pplus_values(text: str) -> list[float]:
    out = [float(token.strip()) for token in text.split(",") if token.strip()]
    if not out:
        raise ValueError("pplus list is empty")
    for value in out:
        if not (0.0 < value < 1.0):
            raise ValueError(f"pplus must be in (0, 1), got {value}")
    return out


def float_tag(value: float, prefix: str = "") -> str:
    if math.isclose(value, 0.0, rel_tol=0.0, abs_tol=1e-12):
        body = "0"
    elif math.isclose(value, round(value), rel_tol=0.0, abs_tol=1e-12):
        integer = int(round(value))
        body = f"m{abs(integer)}" if integer < 0 else str(integer)
    else:
        body = f"{value:.6g}".replace("-", "m").replace(".", "p")
    return f"{prefix}{body}"


def pplus_tag(value: float) -> str:
    return "pplus" + f"{value:.6g}".replace(".", "p")


def row_fieldnames() -> list[str]:
    return [
        "gamma",
        "gamma_label",
        "gamma_tag",
        "delta",
        "pplus",
        "pplus_tag",
        "prior_activity_probability",
        "beta",
        "toy_seed",
        "M",
        "w1",
        "w2",
        "exact_bc_nll",
        "exact_bc_mean_s1",
        "exact_bc_mean_s2",
        "exact_bc_activity1",
        "exact_bc_activity2",
        "exact_bc_map_s1",
        "exact_bc_map_s2",
        "bc_mf_value",
        "bc_gap",
        "bc_success",
        "bc_projected_grad_inf",
        "bc_n_distinct",
        "bc_m1",
        "bc_m2",
        "bc_p1",
        "bc_p2",
        "bc_effective1",
        "bc_effective2",
        "bc_branch",
        "vg_gamma",
        "vg_alignment_constant",
        "exact_vg_raw_nll",
        "exact_vg_aligned_nll",
        "exact_vg_activity1",
        "exact_vg_activity2",
        "exact_vg_sign1",
        "exact_vg_sign2",
        "vg_mf_raw_value",
        "vg_mf_aligned_value",
        "vg_gap",
        "vg_success",
        "vg_projected_grad_inf",
        "vg_n_candidates",
        "vg_m1",
        "vg_m2",
        "vg_sign1",
        "vg_sign2",
        "vg_effective1",
        "vg_effective2",
        "vg_branch",
        "bc_minus_vg_mf_aligned",
    ]


def compute_panel(spec: PanelSpec) -> dict[str, object]:
    output_dir = Path(spec.output_dir)
    grid_dir = output_dir / "grids"
    summary_dir = output_dir / "summaries"
    grid_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    tag = f"toy_current_prior_{spec.gamma_tag}_{spec.pplus_tag}"
    csv_path = grid_dir / f"{tag}.csv.gz"
    summary_path = summary_dir / f"{tag}.json"
    if csv_path.exists() and summary_path.exists() and not spec.overwrite:
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        summary["skipped_existing"] = True
        return summary

    started = time.perf_counter()
    data = make_toy_data(seed=42, M=30)
    values = np.linspace(float(spec.w_min), float(spec.w_max), int(spec.grid_size))
    points = [(float(w1), float(w2)) for w2 in values for w1 in values]

    # For the manuscript comparison here, VG uses the same gamma field and no
    # sign field.  At delta=0 this is the sign-resolved boundary match; at
    # delta!=0 it is a neutral VG reference rather than an exact BC branch match.
    gamma_vg = float(spec.gamma)
    alignment_constant = 2.0 * (log_z_bc(spec.gamma, spec.delta) - log_z_vg(gamma_vg))
    rows: list[dict[str, object]] = []
    bc_failures = 0
    vg_failures = 0

    for point_index, (w1, w2) in enumerate(points):
        point_seed = int(spec.seed) + 100003 * point_index
        exact_bc = exact_bc_stats(data, w1, w2, spec.gamma, spec.delta, spec.beta)
        bc_solutions = solve_bc(
            data,
            w1,
            w2,
            spec.gamma,
            spec.delta,
            spec.beta,
            spec.starts,
            seed=point_seed,
            maxiter=spec.maxiter,
        )
        bc_best = bc_solutions[0]
        bc_failures += int(not bool(bc_best["success"]) and float(bc_best["projected_grad_inf"]) > float(spec.kkt_tol))

        vg = profile_vg(
            data,
            w1,
            w2,
            gamma_vg,
            spec.beta,
            spec.starts,
            seed=point_seed + 700001,
            maxiter=spec.maxiter,
        )
        vg_best = vg["mf_best"]
        vg_exact = vg["exact_best"]
        vg_failures += int(not bool(vg_best["success"]) and float(vg_best["projected_grad_inf"]) > float(spec.kkt_tol))

        bc_m1, bc_m2, bc_p1, bc_p2 = np.asarray(bc_best["params"], dtype=float)
        vg_m1, vg_m2 = np.asarray(vg_best["params"], dtype=float)
        bc_value = float(bc_best["value"])
        vg_raw_value = float(vg_best["value"])
        vg_aligned_value = vg_raw_value + alignment_constant

        rows.append(
            {
                "gamma": float(spec.gamma),
                "gamma_label": spec.gamma_label,
                "gamma_tag": spec.gamma_tag,
                "delta": float(spec.delta),
                "pplus": float(spec.pplus),
                "pplus_tag": spec.pplus_tag,
                "prior_activity_probability": prior_activity_probability(spec.gamma, spec.delta),
                "beta": float(spec.beta),
                "toy_seed": data.seed,
                "M": data.M,
                "w1": w1,
                "w2": w2,
                "exact_bc_nll": exact_bc["nll"],
                "exact_bc_mean_s1": exact_bc["mean_s1"],
                "exact_bc_mean_s2": exact_bc["mean_s2"],
                "exact_bc_activity1": exact_bc["activity1"],
                "exact_bc_activity2": exact_bc["activity2"],
                "exact_bc_map_s1": exact_bc["map_s1"],
                "exact_bc_map_s2": exact_bc["map_s2"],
                "bc_mf_value": bc_value,
                "bc_gap": bc_value - float(exact_bc["nll"]),
                "bc_success": int(bool(bc_best["success"])),
                "bc_projected_grad_inf": float(bc_best["projected_grad_inf"]),
                "bc_n_distinct": len(bc_solutions),
                "bc_m1": bc_m1,
                "bc_m2": bc_m2,
                "bc_p1": bc_p1,
                "bc_p2": bc_p2,
                "bc_effective1": w1 * bc_m1 * (2.0 * bc_p1 - 1.0),
                "bc_effective2": w2 * bc_m2 * (2.0 * bc_p2 - 1.0),
                "bc_branch": bc_branch_label(np.asarray(bc_best["params"], dtype=float)),
                "vg_gamma": gamma_vg,
                "vg_alignment_constant": alignment_constant,
                "exact_vg_raw_nll": float(vg_exact["nll"]),
                "exact_vg_aligned_nll": float(vg_exact["nll"]) + alignment_constant,
                "exact_vg_activity1": float(vg_exact["activity1"]),
                "exact_vg_activity2": float(vg_exact["activity2"]),
                "exact_vg_sign1": int(vg_exact["sign1"]),
                "exact_vg_sign2": int(vg_exact["sign2"]),
                "vg_mf_raw_value": vg_raw_value,
                "vg_mf_aligned_value": vg_aligned_value,
                "vg_gap": vg_raw_value - float(vg_exact["nll"]),
                "vg_success": int(bool(vg_best["success"])),
                "vg_projected_grad_inf": float(vg_best["projected_grad_inf"]),
                "vg_n_candidates": len(vg["mf_candidates"]),
                "vg_m1": vg_m1,
                "vg_m2": vg_m2,
                "vg_sign1": int(vg_best["sign1"]),
                "vg_sign2": int(vg_best["sign2"]),
                "vg_effective1": w1 * vg_m1 * int(vg_best["sign1"]),
                "vg_effective2": w2 * vg_m2 * int(vg_best["sign2"]),
                "vg_branch": vg_branch_label(np.asarray(vg_best["params"], dtype=float)),
                "bc_minus_vg_mf_aligned": bc_value - vg_aligned_value,
            }
        )

    with gzip.open(csv_path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row_fieldnames())
        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.perf_counter() - started
    bc_gaps = np.asarray([float(row["bc_gap"]) for row in rows])
    vg_gaps = np.asarray([float(row["vg_gap"]) for row in rows])
    summary = {
        "status": "complete",
        "tag": tag,
        "gamma": float(spec.gamma),
        "gamma_label": spec.gamma_label,
        "gamma_tag": spec.gamma_tag,
        "delta": float(spec.delta),
        "pplus": float(spec.pplus),
        "pplus_tag": spec.pplus_tag,
        "prior_activity_probability": prior_activity_probability(spec.gamma, spec.delta),
        "vg_gamma": gamma_vg,
        "vg_alignment_constant": alignment_constant,
        "beta": float(spec.beta),
        "starts": int(spec.starts),
        "maxiter": int(spec.maxiter),
        "kkt_tol": float(spec.kkt_tol),
        "grid_size": int(spec.grid_size),
        "n_points": len(rows),
        "elapsed_seconds": elapsed,
        "seconds_per_point": elapsed / max(1, len(rows)),
        "bc_numerical_failure_count": bc_failures,
        "vg_numerical_failure_count": vg_failures,
        "bc_gap_violation_count_tol_1e_7": int(np.sum(bc_gaps < -1e-7)),
        "vg_gap_violation_count_tol_1e_7": int(np.sum(vg_gaps < -1e-7)),
        "bc_min_gap": float(np.min(bc_gaps)),
        "vg_min_gap": float(np.min(vg_gaps)),
        "toy_seed": data.seed,
        "M": data.M,
        "predictor_noise_sd": 0.1,
        "response_noise_sd": data.response_noise_sd,
        "known_true_beta": 1.0 / data.response_noise_sd**2,
        "realized_x_correlation": float(np.corrcoef(data.X1, data.X2)[0, 1]),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "csv_gz": str(csv_path),
        "skipped_existing": False,
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if summary["bc_gap_violation_count_tol_1e_7"] or summary["vg_gap_violation_count_tol_1e_7"]:
        raise RuntimeError(f"variational-bound audit failed for {tag}")
    if bc_failures or vg_failures:
        raise RuntimeError(f"numerical KKT audit failed for {tag}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gamma-values",
        default="-20,-5,0,ln2,5,10",
        help="Comma-separated current-manuscript gamma values. Use --gamma-values=-20,-5,0,ln2,5,10.",
    )
    parser.add_argument(
        "--pplus-values",
        default="0.30,0.50,0.70,0.80,0.90,0.95,0.99",
        help="Comma-separated P(s=+1 | s!=0) values. Delta is computed from these.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--beta", type=float, default=4.0)
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=750)
    parser.add_argument("--seed", type=int, default=261007001)
    parser.add_argument("--grid-size", type=int, default=51)
    parser.add_argument("--w-min", type=float, default=0.5)
    parser.add_argument("--w-max", type=float, default=4.5)
    parser.add_argument("--kkt-tol", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_manifest(output_dir: Path, panel_summaries: Iterable[dict[str, object]], args: argparse.Namespace) -> Path:
    summaries = list(panel_summaries)
    manifest = {
        "purpose": "current-prior two-feature toy landscape recomputation",
        "prior": "P(s_i|gamma,delta)=exp(-gamma s_i^2-delta s_i)/(1+2 exp(-gamma) cosh(delta))",
        "gamma_values_are_current_manuscript_gamma": True,
        "delta_definition": "delta=0.5*log((1-pplus)/pplus), where pplus=P(s_i=+1|s_i!=0)",
        "vg_reference": "VG uses the same gamma and no delta; exact branch matching is only automatic at delta=0.",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "output_dir": str(output_dir),
        "args": {
            "gamma_values": args.gamma_values,
            "pplus_values": args.pplus_values,
            "beta": args.beta,
            "starts": args.starts,
            "maxiter": args.maxiter,
            "seed": args.seed,
            "grid_size": args.grid_size,
            "w_min": args.w_min,
            "w_max": args.w_max,
            "kkt_tol": args.kkt_tol,
            "workers": args.workers,
        },
        "panels": summaries,
    }
    path = output_dir / "toy_current_prior_landscapes_manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gamma_values = parse_gamma_values(args.gamma_values)
    pplus_values = parse_pplus_values(args.pplus_values)
    specs: list[PanelSpec] = []
    for gamma, gamma_label, gamma_tag in gamma_values:
        for pplus in pplus_values:
            specs.append(
                PanelSpec(
                    gamma=gamma,
                    gamma_label=gamma_label,
                    gamma_tag=gamma_tag,
                    pplus=pplus,
                    delta=pplus_to_delta(pplus),
                    pplus_tag=pplus_tag(pplus),
                    output_dir=str(output_dir),
                    beta=float(args.beta),
                    starts=int(args.starts),
                    maxiter=int(args.maxiter),
                    seed=int(args.seed),
                    grid_size=int(args.grid_size),
                    w_min=float(args.w_min),
                    w_max=float(args.w_max),
                    kkt_tol=float(args.kkt_tol),
                    overwrite=bool(args.overwrite),
                )
            )

    started = time.perf_counter()
    summaries: list[dict[str, object]] = []
    if int(args.workers) <= 1:
        for index, spec in enumerate(specs, start=1):
            print(f"[{index}/{len(specs)}] gamma={spec.gamma_label} pplus={spec.pplus:.2f}", flush=True)
            summaries.append(compute_panel(spec))
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {executor.submit(compute_panel, spec): spec for spec in specs}
            for index, future in enumerate(as_completed(futures), start=1):
                spec = futures[future]
                summary = future.result()
                summaries.append(summary)
                print(
                    f"[{index}/{len(specs)}] done gamma={spec.gamma_label} "
                    f"pplus={spec.pplus:.2f} elapsed={summary.get('elapsed_seconds', 0.0):.1f}s",
                    flush=True,
                )

    summaries.sort(key=lambda item: (float(item["pplus"]), float(item["gamma"])))
    manifest_path = write_manifest(output_dir, summaries, args)
    elapsed = time.perf_counter() - started
    print(f"wrote {manifest_path}", flush=True)
    print(f"completed_panels={len(summaries)} elapsed_seconds={elapsed:.1f}", flush=True)


if __name__ == "__main__":
    main()
