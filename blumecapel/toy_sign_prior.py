#!/usr/bin/env python3
"""Delta-aware fixed-beta calculations for the manuscript two-feature toy model.

This file is a deliberately small extension of Task 002's
``toy_matched_core.py``.  The data, fixed-beta likelihood, state spaces,
probability bounds, and optimizers are unchanged.  The only scientific model
extension is that the BC sign field ``delta`` is now an explicit argument.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


BC_STATES = np.asarray(list(itertools.product((-1, 0, 1), repeat=2)), dtype=float)
VG_STATES = np.asarray(list(itertools.product((0, 1), repeat=2)), dtype=float)
SIGN_STATES = ((1, 1), (1, -1), (-1, 1), (-1, -1))
BRANCHES = ("neither", "feature1", "feature2", "both")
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


def make_toy_data(seed: int = 42, M: int = 30) -> ToyData:
    """Reproduce the PI toy data exactly using NumPy's legacy RandomState."""
    rng = np.random.RandomState(int(seed))
    X1 = rng.normal(0.0, 1.0, int(M))
    X2 = X1 + rng.normal(0.0, 0.1, int(M))
    response_noise_sd = 0.5
    y = 1.5 * X1 + 1.5 * X2 + rng.normal(0.0, response_noise_sd, int(M))
    return ToyData(X1=X1, X2=X2, y=y, seed=int(seed),
                   response_noise_sd=response_noise_sd)


def log_z_activity(gamma: float) -> float:
    return float(np.logaddexp(0.0, -float(gamma)))


def positive_probability(delta: float) -> float:
    """Return P(s=+1 | s!=0) under the manuscript sign convention."""
    return float(1.0 / (1.0 + np.exp(2.0 * float(delta))))


def legacy_vg_gamma(gamma_bc: float) -> float:
    """Task-002 mapping, which matches one BC sign sector at delta=0."""
    return float(gamma_bc) + float(np.log(2.0))


def positive_sector_vg_gamma(gamma_bc: float, delta: float) -> float:
    """VG field that exactly matches the fully positive BC endpoint."""
    return float(
        gamma_bc + np.log(2.0 * np.cosh(float(delta))) + float(delta)
    )


def negative_sector_vg_gamma(gamma_bc: float, delta: float) -> float:
    """VG field that exactly matches the fully negative BC endpoint."""
    return float(
        gamma_bc + np.log(2.0 * np.cosh(float(delta))) - float(delta)
    )


def vg_alignment_constant(gamma_bc: float, gamma_vg: float) -> float:
    """Constant added to VG free energies to use the BC normalization."""
    return 2.0 * (log_z_activity(gamma_bc) - log_z_activity(gamma_vg))


def _binary_neg_entropy(u: np.ndarray) -> np.ndarray:
    return u * np.log(u) + (1.0 - u) * np.log(1.0 - u)


def _binary_neg_entropy_grad(u: np.ndarray) -> np.ndarray:
    return np.log(u) - np.log1p(-u)


def exact_bc_stats(data: ToyData, w1: float, w2: float, gamma: float,
                   delta: float, beta: float):
    """Exact nine-state BC marginal and selected posterior moments."""
    s1 = BC_STATES[:, 0, None]
    s2 = BC_STATES[:, 1, None]
    pred = float(w1) * s1 * data.X1 + float(w2) * s2 * data.X2
    energy = 0.5 * np.sum((data.y - pred) ** 2, axis=1)
    activity = np.sum(BC_STATES * BC_STATES, axis=1)
    polarization = np.sum(BC_STATES, axis=1)
    crystal = float(gamma) + np.log(2.0 * np.cosh(float(delta)))
    log_prior = (
        -crystal * activity
        - float(delta) * polarization
        - 2.0 * log_z_activity(gamma)
    )
    log_lik_norm = 0.5 * data.M * np.log(float(beta) / (2.0 * np.pi))
    log_terms = log_prior + log_lik_norm - float(beta) * energy
    log_marginal = float(logsumexp(log_terms))
    posterior = np.exp(log_terms - log_marginal)
    return {
        "nll": -log_marginal,
        "mean_s1": float(posterior @ BC_STATES[:, 0]),
        "mean_s2": float(posterior @ BC_STATES[:, 1]),
        "activity1": float(posterior @ (BC_STATES[:, 0] ** 2)),
        "activity2": float(posterior @ (BC_STATES[:, 1] ** 2)),
        "map_s1": int(BC_STATES[int(np.argmax(posterior)), 0]),
        "map_s2": int(BC_STATES[int(np.argmax(posterior)), 1]),
    }


def exact_bc_nll(data: ToyData, w1: float, w2: float, gamma: float,
                 delta: float, beta: float) -> float:
    return float(exact_bc_stats(data, w1, w2, gamma, delta, beta)["nll"])


def exact_vg_stats(data: ToyData, signed_w1: float, signed_w2: float,
                   gamma: float, beta: float):
    """Exact four-state binary-VG marginal at fixed signed weights."""
    z1 = VG_STATES[:, 0, None]
    z2 = VG_STATES[:, 1, None]
    pred = float(signed_w1) * z1 * data.X1 + float(signed_w2) * z2 * data.X2
    energy = 0.5 * np.sum((data.y - pred) ** 2, axis=1)
    activity = np.sum(VG_STATES, axis=1)
    log_prior = -float(gamma) * activity - 2.0 * log_z_activity(gamma)
    log_lik_norm = 0.5 * data.M * np.log(float(beta) / (2.0 * np.pi))
    log_terms = log_prior + log_lik_norm - float(beta) * energy
    log_marginal = float(logsumexp(log_terms))
    posterior = np.exp(log_terms - log_marginal)
    return {
        "nll": -log_marginal,
        "activity1": float(posterior @ VG_STATES[:, 0]),
        "activity2": float(posterior @ VG_STATES[:, 1]),
    }


def bc_objective_and_grad(params: np.ndarray, data: ToyData, w1: float,
                          w2: float, gamma: float, delta: float, beta: float):
    """Normalized fixed-beta BC mean-field free energy and analytic gradient."""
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

    crystal = float(gamma) + np.log(2.0 * np.cosh(float(delta)))
    prior = crystal * float(np.sum(m))
    prior += float(delta) * float(np.sum(m * q))
    prior += 2.0 * log_z_activity(gamma)
    neg_entropy_p = _binary_neg_entropy(p)
    neg_entropy = float(np.sum(_binary_neg_entropy(m) + m * neg_entropy_p))
    log_lik_norm = 0.5 * data.M * np.log(float(beta) / (2.0 * np.pi))
    value = float(beta) * energy - log_lik_norm + prior + neg_entropy

    xtr = X.T @ residual
    grad_m = float(beta) * (
        -w * q * xtr + 0.5 * w * w * x2 * (1.0 - 2.0 * m * q * q)
    )
    grad_m += crystal + float(delta) * q
    grad_m += _binary_neg_entropy_grad(m) + neg_entropy_p

    grad_p = float(beta) * (
        -2.0 * w * m * xtr - 2.0 * w * w * x2 * m * m * q
    )
    grad_p += 2.0 * float(delta) * m
    grad_p += m * _binary_neg_entropy_grad(p)
    return value, np.concatenate((grad_m, grad_p))


def vg_objective_and_grad(params: np.ndarray, data: ToyData, signed_w1: float,
                          signed_w2: float, gamma: float, beta: float):
    """Normalized fixed-beta binary-VG mean-field free energy and gradient."""
    m = np.asarray(params, dtype=float)
    w = np.asarray((signed_w1, signed_w2), dtype=float)
    X = np.column_stack((data.X1, data.X2))
    x2 = np.sum(X * X, axis=0)

    eff = w * m
    residual = data.y - X @ eff
    rss = float(residual @ residual)
    varcorr = float(np.sum(w * w * x2 * m * (1.0 - m)))
    energy = 0.5 * (rss + varcorr)

    prior = float(gamma) * float(np.sum(m)) + 2.0 * log_z_activity(gamma)
    neg_entropy = float(np.sum(_binary_neg_entropy(m)))
    log_lik_norm = 0.5 * data.M * np.log(float(beta) / (2.0 * np.pi))
    value = float(beta) * energy - log_lik_norm + prior + neg_entropy

    xtr = X.T @ residual
    grad = float(beta) * (
        -w * xtr + 0.5 * w * w * x2 * (1.0 - 2.0 * m)
    )
    grad += float(gamma) + _binary_neg_entropy_grad(m)
    return value, grad


def _structured_starts(kind: str):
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
        values = ((0.50, 0.50), (0.95, 0.05), (0.05, 0.95),
                  (0.95, 0.95), (0.05, 0.05))
    else:
        raise ValueError(kind)
    return [np.asarray(value, dtype=float) for value in values]


def _make_starts(kind: str, n_starts: int, seed: int):
    starts = _structured_starts(kind)[:max(0, int(n_starts))]
    rng = np.random.default_rng(int(seed))
    dim = 4 if kind == "bc" else 2
    while len(starts) < int(n_starts):
        starts.append(rng.uniform(0.02, 0.98, size=dim))
    return starts


def _projected_grad_inf(x: np.ndarray, grad: np.ndarray) -> float:
    """KKT residual appropriate for solutions on L-BFGS-B bounds."""
    projected = np.asarray(grad, dtype=float).copy()
    at_lower = np.asarray(x) <= LOWER * 10.0
    at_upper = np.asarray(x) >= 1.0 - LOWER * 10.0
    projected[at_lower & (projected > 0.0)] = 0.0
    projected[at_upper & (projected < 0.0)] = 0.0
    return float(np.max(np.abs(projected)))


def _deduplicate(solutions, value_tol=1e-8, parameter_tol=1e-5):
    distinct = []
    for sol in sorted(solutions, key=lambda item: item["value"]):
        if not any(
            abs(sol["value"] - old["value"]) <= value_tol
            and np.linalg.norm(sol["params"] - old["params"]) <= parameter_tol
            for old in distinct
        ):
            distinct.append(sol)
    return distinct


def _solve(kind: str, objective, args, n_starts: int, seed: int, maxiter: int):
    solutions = []
    dim = 4 if kind == "bc" else 2
    for start_index, x0 in enumerate(_make_starts(kind, n_starts, seed)):
        result = minimize(
            objective, x0, args=args, method="L-BFGS-B", jac=True,
            bounds=[(LOWER, UPPER)] * dim,
            options={"maxiter": int(maxiter), "ftol": 1e-13, "gtol": 1e-10,
                     "maxls": 50},
        )
        params = np.asarray(result.x, dtype=float)
        solutions.append({
            "value": float(result.fun),
            "params": params,
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nit": int(result.nit),
            "nfev": int(result.nfev),
            "raw_grad_inf": float(np.max(np.abs(result.jac))),
            "projected_grad_inf": _projected_grad_inf(params, result.jac),
            "start_index": int(start_index),
        })
    return _deduplicate(solutions)


def solve_bc(data: ToyData, w1: float, w2: float, gamma: float, delta: float,
             beta: float, n_starts: int, seed: int, maxiter: int = 500):
    return _solve(
        "bc", bc_objective_and_grad,
        (data, float(w1), float(w2), float(gamma), float(delta), float(beta)),
        n_starts, seed, maxiter,
    )


def solve_vg(data: ToyData, signed_w1: float, signed_w2: float, gamma: float,
             beta: float, n_starts: int, seed: int, maxiter: int = 500):
    return _solve(
        "vg", vg_objective_and_grad,
        (data, float(signed_w1), float(signed_w2), float(gamma), float(beta)),
        n_starts, seed, maxiter,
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


def profile_vg(data: ToyData, abs_w1: float, abs_w2: float, gamma: float,
               beta: float, n_starts: int, seed: int, maxiter: int = 500):
    """Return all signed-VG candidates plus the exact and MF optima."""
    exact_candidates = []
    meanfield_candidates = []
    for sign_index, (sign1, sign2) in enumerate(SIGN_STATES):
        signed_w1 = sign1 * float(abs_w1)
        signed_w2 = sign2 * float(abs_w2)
        exact = exact_vg_stats(data, signed_w1, signed_w2, gamma, beta)
        exact.update({"sign1": int(sign1), "sign2": int(sign2)})
        exact_candidates.append(exact)
        solutions = solve_vg(
            data, signed_w1, signed_w2, gamma, beta, n_starts,
            seed=int(seed) + 1009 * sign_index, maxiter=maxiter,
        )
        for solution in solutions:
            item = dict(solution)
            item.update({"sign1": int(sign1), "sign2": int(sign2)})
            meanfield_candidates.append(item)
    return {
        "exact_best": min(exact_candidates, key=lambda item: item["nll"]),
        "exact_candidates": exact_candidates,
        "mf_best": min(meanfield_candidates, key=lambda item: item["value"]),
        "mf_candidates": sorted(meanfield_candidates,
                                key=lambda item: item["value"]),
    }


def branch_minima(candidates, label_function, value_key="value"):
    """Best discovered candidate in each activity branch."""
    answer = {}
    for candidate in candidates:
        branch = label_function(candidate["params"])
        if branch not in answer or candidate[value_key] < answer[branch][value_key]:
            answer[branch] = candidate
    return answer
