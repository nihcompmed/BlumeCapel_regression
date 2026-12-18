#!/usr/bin/env python3
"""Fast correctness checks for the matched Task-002 implementation."""

from __future__ import annotations

import json

import numpy as np

from blumecapel.toy_matched_core import (
    bc_objective_and_grad,
    exact_bc_nll,
    make_toy_data,
    matched_vg_gamma,
    profile_vg,
    solve_bc,
    vg_alignment_constant,
    vg_objective_and_grad,
)


def finite_difference(fun, x, step=1e-6):
    answer = np.empty_like(x, dtype=float)
    for index in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[index] += step
        xm[index] -= step
        answer[index] = (fun(xp) - fun(xm)) / (2.0 * step)
    return answer


def main():
    data = make_toy_data(seed=42, M=30)
    gamma_bc = 10.0
    gamma_vg = matched_vg_gamma(gamma_bc)
    beta = 4.0
    w1, w2 = 1.88, 4.20

    bc_x = np.asarray((0.72, 0.61, 0.23, 0.81))
    bc_value, bc_grad = bc_objective_and_grad(
        bc_x, data, w1, w2, gamma_bc, beta
    )
    bc_fd = finite_difference(
        lambda x: bc_objective_and_grad(
            x, data, w1, w2, gamma_bc, beta
        )[0],
        bc_x,
    )

    vg_x = np.asarray((0.68, 0.57))
    vg_value, vg_grad = vg_objective_and_grad(
        vg_x, data, -w1, w2, gamma_vg, beta
    )
    vg_fd = finite_difference(
        lambda x: vg_objective_and_grad(
            x, data, -w1, w2, gamma_vg, beta
        )[0],
        vg_x,
    )

    exact_bc = exact_bc_nll(data, w1, w2, gamma_bc, beta)
    bc_best = solve_bc(
        data, w1, w2, gamma_bc, beta, n_starts=12,
        seed=260722002, maxiter=750,
    )[0]
    vg = profile_vg(
        data, w1, w2, gamma_vg, beta, n_starts=12,
        seed=260722003, maxiter=750,
    )
    vg_best = vg["mf_best"]
    exact_vg = vg["exact_best"]

    # At a sign-polarized BC point, aligned VG must reproduce the same objective.
    endpoint_bc = np.asarray((0.71, 0.83, 1.0 - 1e-9, 1e-9))
    endpoint_vg = endpoint_bc[:2]
    endpoint_bc_value = bc_objective_and_grad(
        endpoint_bc, data, w1, w2, gamma_bc, beta
    )[0]
    endpoint_vg_value = vg_objective_and_grad(
        endpoint_vg, data, w1, -w2, gamma_vg, beta
    )[0] + vg_alignment_constant(gamma_bc)
    endpoint_error = abs(endpoint_bc_value - endpoint_vg_value)

    report = {
        "status": "validation_passed",
        "M": data.M,
        "beta": beta,
        "gamma_bc": gamma_bc,
        "gamma_vg_matched": gamma_vg,
        "vg_alignment_constant": vg_alignment_constant(gamma_bc),
        "bc_test_value": bc_value,
        "vg_test_value": vg_value,
        "bc_gradient_max_abs_error": float(np.max(np.abs(bc_grad - bc_fd))),
        "vg_gradient_max_abs_error": float(np.max(np.abs(vg_grad - vg_fd))),
        "endpoint_reduction_abs_error": float(endpoint_error),
        "bc_representative_variational_gap": float(bc_best["value"] - exact_bc),
        "vg_representative_variational_gap": float(
            vg_best["value"] - exact_vg["nll"]
        ),
        "bc_projected_grad_inf": bc_best["projected_grad_inf"],
        "vg_projected_grad_inf": vg_best["projected_grad_inf"],
        "realized_x_correlation": float(np.corrcoef(data.X1, data.X2)[0, 1]),
    }
    if report["bc_gradient_max_abs_error"] > 2e-5:
        raise RuntimeError("BC gradient validation failed")
    if report["vg_gradient_max_abs_error"] > 2e-5:
        raise RuntimeError("VG gradient validation failed")
    if report["endpoint_reduction_abs_error"] > 2e-5:
        raise RuntimeError("BC-to-VG endpoint reduction validation failed")
    if report["bc_representative_variational_gap"] < -1e-7:
        raise RuntimeError("BC variational bound failed")
    if report["vg_representative_variational_gap"] < -1e-7:
        raise RuntimeError("VG variational bound failed")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
