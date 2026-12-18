"""Recorded per-case computation; see docs/source_map.json for provenance."""
from pathlib import Path
import hashlib,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from blumecapel.paths import ROOT
from blumecapel.nonnegative_mcp import fit_path
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)

def work(job):
    r, rep, m, fold, multiplier, mode, output = job
    cfg = json.loads((ROOT / 'experiments/kf49/mcp.json').read_text())
    shapes = cfg['algorithm']['shape_grid']
    fractions = np.unique(np.r_[np.linspace(1, 0.8, 201), np.geomspace(0.8, 1e-05, 401)])[::-1]
    zero_tol = cfg['numerical_controls']['support_tolerance']
    out = Path(output)
    tag = f'r{r}_rep{rep:02d}_M{m}_fold{fold:02d}_start{multiplier:g}'
    data = np.load(ROOT / 'data/kf49/inputs.npz')
    s = int(data['test_start_indices'][fold])
    X = data['X']
    y = data['Y'][r, rep]
    x = X[s - 12 - m:s - 12]
    yt = y[s - 12 - m:s - 12]
    xv, yv = (X[s - 12:s], y[s - 12:s])
    G = np.ascontiguousarray(x.T @ x / m)
    c = np.ascontiguousarray(x.T @ yt / m)
    y2 = float(yt @ yt / m)
    initial = float(multiplier / X.shape[1])
    coefs, stats, validation, objectives, maxima = ([], [], [], [], [])
    shape_seconds = []
    tick = time.perf_counter()
    with threadpool_limits(limits=1):
        for shape in shapes:
            begin = time.perf_counter()
            amax, beta, diag = fit_path(G, c, y2, fractions, float(shape), cfg['numerical_controls']['nominal_iteration_cap'], cfg['numerical_controls']['coefficient_tolerance'], cfg['numerical_controls']['kkt_tolerance'], zero_tol, initial)
            shape_seconds.append(time.perf_counter() - begin)
            retained = np.where(beta > zero_tol, beta, 0.0)
            val = np.sqrt(np.mean((xv @ retained.T - yv[:, None]) ** 2, axis=0))
            lambdas = amax * fractions
            penalties = np.where(beta <= shape * lambdas[:, None], lambdas[:, None] * beta - beta ** 2 / (2 * shape), shape * lambdas[:, None] ** 2 / 2)
            obj = np.mean((x @ beta.T - yt[:, None]) ** 2, axis=0) / 2 + penalties.sum(axis=1)
            coefs.append(beta)
            stats.append(diag)
            validation.append(val)
            objectives.append(obj)
            maxima.append(amax)
        coefs = np.asarray(coefs)
        stats = np.asarray(stats)
        validation = np.asarray(validation)
        objectives = np.asarray(objectives)
        maxima = np.asarray(maxima)
        counts = (coefs > zero_tol).sum(axis=2)
        valid = (stats[:, :, 0] == 0) & np.isfinite(validation) & np.isfinite(coefs).all(axis=2)
        selected = []
        for K in cfg['search']['K_targets']:
            candidates = np.argwhere(valid & (counts == K))
            if not len(candidates):
                continue
            gi, li = min(candidates, key=lambda ij: validation[tuple(ij)])
            raw = coefs[gi, li]
            retained = np.where(raw > zero_tol, raw, 0.0)
            support = np.flatnonzero(retained)
            lam, shape = (maxima[gi] * fractions[li], shapes[gi])
            grad = x.T @ (x @ raw - yt) / m + np.maximum(0.0, lam - raw / shape)
            kkt = float(np.max(np.where(raw > zero_tol, np.abs(grad), np.maximum(-grad, 0.0))))
            assert kkt <= 1.02e-10
            assert len(support) == K
            assert float(validation[gi, li]) == float(np.min(validation[valid & (counts == K)]))
            hess = G[np.ix_(support, support)] - np.diag((raw[support] <= shape * lam).astype(float) / shape)
            row = dict(target_r2=float(data['r2_grid'][r]), r2_index=r, response_replicate=rep, response_seed=int(data['response_seeds'][rep]), train_months=m, fold=fold, K=K, initial_multiplier=multiplier, initial_value=initial, shape=shape, shape_index=int(gi), lambda_index=int(li), alpha=float(lam), lambda_fraction=float(fractions[li]), validation_rmse=float(validation[gi, li]), training_objective=float(objectives[gi, li]), iterations=int(stats[gi, li, 1]), direct_X_kkt=kkt, complementarity=float(np.max(np.abs(raw * grad))), minimum_active_hessian_eigenvalue=float(np.linalg.eigvalsh(hess).min()), available_candidates=int(len(candidates)), selected_support_indices=';'.join(map(str, support)), retained_coefficients=';'.join((f'{v:.17g}' for v in retained)), raw_coefficients=';'.join((f'{v:.17g}' for v in raw)))
            if mode == 'full':
                test = y[s:s + 12]
                prediction = X[s:s + 12] @ retained
                tp = len(set(support).intersection(data['support_indices']))
                row.update(test_nrmse=float(np.linalg.norm(test - prediction) / np.linalg.norm(test)), support_f1=2 * tp / (K + 5))
            selected.append(row)
    compute_seconds = time.perf_counter() - tick
    with (out / f'{tag}_candidates.npz').open('xb') as stream:
        np.savez_compressed(stream, coefficients=coefs, stats=stats, validation_rmse=validation, training_objective=objectives, support_counts=counts, valid=valid, alpha_max=maxima, fractions=fractions, shapes=np.array(shapes))
    with (out / f'{tag}_selected.json').open('x') as stream:
        json.dump(selected, stream, indent=2)
    statuses, frequencies = np.unique(stats[:, :, 0], return_counts=True)
    report = dict(case=tag, target_r2=float(data['r2_grid'][r]), response_replicate=rep, train_months=m, fold=fold, initial_multiplier=multiplier, candidate_count=int(valid.size), converged_candidates=int(valid.sum()), failed_sparse_candidates=int((~valid & (counts >= 1) & (counts <= 10)).sum()), statuses={str(int(k)): int(v) for k, v in zip(statuses, frequencies)}, available_K=[row['K'] for row in selected], compute_seconds=compute_seconds, shape_seconds=shape_seconds, total_case_seconds=time.perf_counter() - tick, selected_negative_active_curvature=sum((row['minimum_active_hessian_eigenvalue'] < -1e-10 for row in selected)), test_metrics_evaluated=mode == 'full')
    write_json(out / f'{tag}_diagnostics.json', report)
    return report
