"""Recorded per-case computation; see docs/source_map.json for provenance."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from blumecapel.paths import ROOT
from blumecapel.nonnegative_scad import fit_path
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)

def work(data, cfg, job, mode, out):
    r, rep, m, fold = job
    tag = f'r{r}_rep{rep:02d}_M{m}_fold{fold:02d}'
    X, y = (data['X'], data['Y'][r, rep])
    s = int(data['test_start_indices'][fold])
    x, yt = (X[s - 12 - m:s - 12], y[s - 12 - m:s - 12])
    xv, yv = (X[s - 12:s], y[s - 12:s])
    G, c = (np.ascontiguousarray(x.T @ x / m), np.ascontiguousarray(x.T @ yt / m))
    fractions = np.unique(np.r_[np.linspace(1, 0.8, 201), np.geomspace(0.8, 1e-05, 401)])[::-1]
    controls = cfg['numerical_controls']
    tol = controls['support_tolerance']
    shape = cfg['algorithm']['shape_grid'][0]
    started = time.perf_counter()
    upper, beta, stats = fit_path(G, c, float(yt @ yt / m), fractions, shape, controls['nominal_iteration_cap'], controls['coefficient_tolerance'], controls['kkt_tolerance'], tol)
    fit_seconds = time.perf_counter() - started
    retained = np.where(beta > tol, beta, 0.0)
    counts = np.count_nonzero(retained, axis=1)
    val = np.sqrt(np.mean((xv @ retained.T - yv[:, None]) ** 2, axis=0))
    lam = upper * fractions
    penalty = np.where(beta <= lam[:, None], lam[:, None] * beta, np.where(beta <= shape * lam[:, None], (-beta ** 2 + 2 * shape * lam[:, None] * beta - lam[:, None] ** 2) / (2 * (shape - 1)), (shape + 1) * lam[:, None] ** 2 / 2))
    obj = np.mean((x @ beta.T - yt[:, None]) ** 2, axis=0) / 2 + penalty.sum(axis=1)
    valid = (stats[:, 0] == 0) & np.isfinite(val) & np.isfinite(beta).all(axis=1)
    selected = []
    for K in cfg['search']['K_targets']:
        choices = np.flatnonzero(valid & (counts == K))
        if not len(choices):
            continue
        li = int(choices[np.argmin(val[choices])])
        raw, kept = (beta[li], retained[li])
        support = np.flatnonzero(kept)
        derivative = np.where(raw <= lam[li], lam[li], np.maximum((shape * lam[li] - raw) / (shape - 1), 0.0))
        grad = x.T @ (x @ raw - yt) / m + derivative
        kkt = float(np.max(np.where(raw > tol, np.abs(grad), np.maximum(-grad, 0.0))))
        comp = float(np.max(np.abs(raw * grad)))
        assert kkt <= 1.05e-10 and comp <= 1.05e-10
        middle = (raw[support] > lam[li]) & (raw[support] <= shape * lam[li])
        hess = G[np.ix_(support, support)] - np.diag(middle.astype(float)) / (shape - 1)
        row = dict(target_r2=float(data['r2_grid'][r]), r2_index=r, response_replicate=rep, response_seed=int(data['response_seeds'][rep]), train_months=m, fold=fold, K=K, initialization='abs(X_train.T@y_train)/n', shape=shape, shape_index=0, lambda_index=li, alpha=float(lam[li]), lambda_fraction=float(fractions[li]), validation_rmse=float(val[li]), training_objective=float(obj[li]), iterations=int(stats[li, 1]), direct_X_kkt=kkt, complementarity=comp, minimum_active_hessian_eigenvalue=float(np.linalg.eigvalsh(hess).min()), available_candidates=int(len(choices)), selected_support_indices=';'.join(map(str, support)), retained_coefficients=';'.join((f'{v:.17g}' for v in kept)), raw_coefficients=';'.join((f'{v:.17g}' for v in raw)))
        if mode == 'full':
            test = y[s:s + 12]
            tp = len(set(support).intersection(data['support_indices']))
            row.update(test_nrmse=float(np.linalg.norm(test - X[s:s + 12] @ kept) / np.linalg.norm(test)), support_f1=2 * tp / (K + 5))
        selected.append(row)
    compute_seconds = time.perf_counter() - started
    with (out / f'{tag}_candidates.npz').open('xb') as stream:
        np.savez_compressed(stream, coefficients=beta[None], stats=stats[None], validation_rmse=val[None], training_objective=obj[None], support_counts=counts[None], valid=valid[None], alpha_max=np.array([upper]), fractions=fractions, shapes=np.array([shape]), initial_coefficients=np.abs(c))
    write_json(out / f'{tag}_selected.json', selected)
    statuses, frequencies = np.unique(stats[:, 0], return_counts=True)
    diagnostic = dict(case=tag, target_r2=float(data['r2_grid'][r]), response_replicate=rep, train_months=m, fold=fold, initialization='abs(X_train.T@y_train)/n', candidate_count=len(fractions), converged_candidates=int(valid.sum()), failed_sparse_candidates=int((~valid & (counts >= 1) & (counts <= 10)).sum()), statuses={str(int(k)): int(v) for k, v in zip(statuses, frequencies)}, available_K=[row['K'] for row in selected], fit_seconds=fit_seconds, compute_seconds=compute_seconds, total_case_seconds=time.perf_counter() - started, fits_with_sampled_objective_increase=int(np.count_nonzero(stats[:, 6])), selected_negative_active_curvature=sum((row['minimum_active_hessian_eigenvalue'] < -1e-10 for row in selected)), test_metrics_evaluated=mode == 'full')
    write_json(out / f'{tag}_diagnostics.json', diagnostic)
    return (selected, diagnostic)
