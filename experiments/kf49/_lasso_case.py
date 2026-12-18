"""Recorded per-case computation; see docs/source_map.json for provenance."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from blumecapel.paths import ROOT
from blumecapel.nonnegative_lasso import fit_path, direct_audit
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)

def work(data, cfg, job, mode, out):
    r, rep, m, fold = job
    tag = f'r{r}_rep{rep:02d}_M{m}_fold{fold:02d}'
    s = int(data['test_start_indices'][fold])
    x, yt = (data['X'][s - 12 - m:s - 12], data['Y'][r, rep, s - 12 - m:s - 12])
    xv, yv = (data['X'][s - 12:s], data['Y'][r, rep, s - 12:s])
    G, c = (np.ascontiguousarray(x.T @ x / m), np.ascontiguousarray(x.T @ yt / m))
    fractions = np.unique(np.r_[np.linspace(1.0, 0.8, 201), np.geomspace(0.8, 1e-05, 401)])[::-1]
    controls = cfg['numerical_controls']
    tol = controls['support_tolerance']
    started = time.perf_counter()
    upper, beta, stats = fit_path(G, c, float(yt @ yt / m), fractions, 1.0, controls['nominal_iteration_cap'], controls['coefficient_tolerance'], controls['kkt_tolerance'], tol)
    fit_seconds = time.perf_counter() - started
    retained = np.where(beta > tol, beta, 0.0)
    counts = np.count_nonzero(retained, axis=1)
    val = np.sqrt(np.mean((xv @ retained.T - yv[:, None]) ** 2, axis=0))
    alphas = upper * fractions
    checked = direct_audit(x, yt, beta, alphas, tol)
    valid = (stats[:, 0] == 0) & np.isfinite(val) & np.isfinite(beta).all(axis=1)
    assert np.min(beta) >= 0 and np.isfinite(beta).all()
    assert checked['kkt'][valid].max(initial=0.0) <= 1.05e-10
    assert checked['complementarity'][valid].max(initial=0.0) <= 1.05e-10
    assert checked['dual_feasibility_violation'].max(initial=0.0) < 1e-12
    assert checked['duality_gap'].min(initial=0.0) > -1e-12
    selected = []
    for K in cfg['search']['K_targets']:
        choices = np.flatnonzero(valid & (counts == K))
        if not len(choices):
            continue
        li = int(choices[np.argmin(val[choices])])
        raw, kept = (beta[li], retained[li])
        support = np.flatnonzero(kept)
        row = dict(target_r2=float(data['r2_grid'][r]), r2_index=r, response_replicate=rep, response_seed=int(data['response_seeds'][rep]), train_months=m, fold=fold, K=K, initialization='independent_uniform_1/49', lambda_index=li, alpha=float(alphas[li]), paper_lambda_n=float(2 * m * alphas[li]), lambda_fraction=float(fractions[li]), validation_rmse=float(val[li]), training_objective=float(checked['objective'][li]), iterations=int(stats[li, 1]), direct_X_kkt=float(checked['kkt'][li]), complementarity=float(checked['complementarity'][li]), duality_gap=float(checked['duality_gap'][li]), dual_feasibility_violation=float(checked['dual_feasibility_violation'][li]), available_candidates=int(len(choices)), selected_support_indices=';'.join(map(str, support)), retained_coefficients=';'.join((f'{v:.17g}' for v in kept)), raw_coefficients=';'.join((f'{v:.17g}' for v in raw)))
        if mode == 'full':
            test = data['Y'][r, rep, s:s + 12]
            tp = len(set(support).intersection(data['support_indices']))
            row.update(test_nrmse=float(np.linalg.norm(test - data['X'][s:s + 12] @ kept) / np.linalg.norm(test)), support_f1=2 * tp / (K + 5))
        selected.append(row)
    compute_seconds = time.perf_counter() - started
    with (out / f'{tag}_candidates.npz').open('xb') as stream:
        np.savez_compressed(stream, coefficients=beta, stats=stats, validation_rmse=val, support_counts=counts, valid=valid, alpha_max=np.array(upper), fractions=fractions, initial_coefficients=np.full(len(c), 1.0 / len(c)), **checked)
    write_json(out / f'{tag}_selected.json', selected)
    statuses, frequencies = np.unique(stats[:, 0], return_counts=True)
    diagnostic = dict(case=tag, target_r2=float(data['r2_grid'][r]), response_replicate=rep, train_months=m, fold=fold, initialization='independent_uniform_1/49', candidate_count=len(fractions), converged_candidates=int(valid.sum()), failed_sparse_candidates=int((~valid & (counts >= 1) & (counts <= 10)).sum()), statuses={str(int(k)): int(v) for k, v in zip(statuses, frequencies)}, available_K=[row['K'] for row in selected], fit_seconds=fit_seconds, compute_seconds=compute_seconds, total_case_seconds=time.perf_counter() - started, fits_with_sampled_objective_increase=int(np.count_nonzero(stats[:, 6])), max_converged_duality_gap=float(checked['duality_gap'][valid].max(initial=0.0)), max_selected_duality_gap=max([row['duality_gap'] for row in selected], default=0.0), test_metrics_evaluated=mode == 'full')
    write_json(out / f'{tag}_diagnostics.json', diagnostic)
    return (selected, diagnostic)
