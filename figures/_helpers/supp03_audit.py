"""Check supplementary plots against the preserved current-prior grids.

Read-only with respect to manuscript files, source grids, and original figures.
Re-rendered figures have a new suffix and live inside this audit directory.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib
import itertools
import json
import math
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import logsumexp, xlogy

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'Biowulfmirror/biowulf_vg2bc_upload/scripts'
OLD_FIGURES = ROOT / 'Biowulfmirror/biowulf_vg2bc_upload/figures'
MAIN = ROOT / 'bc261116_current_prior_bc_only_5x6_v01'
EXTRA = ROOT / 'bc261116_current_prior_sign_sweep_v01'
sys.path.insert(0, str(SCRIPTS))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_panels(package):
    manifest = json.loads((package / 'results/toy_current_prior_landscapes_manifest.json').read_text())
    for p in manifest['panels']:
        p['csv_gz'] = str(package / 'results/grids' / Path(p['csv_gz']).name)
    return {(p['gamma'], p['pplus']): p for p in manifest['panels']}


def audit_grid(panel):
    path = Path(panel['csv_gz'])
    df = pd.read_csv(path, float_precision='round_trip')
    g, d = panel['gamma'], panel['delta']
    assert np.all(df['gamma'] == g) and np.all(df['vg_gamma'] == g)
    assert np.all(df['beta'] == 4) and np.all(df['toy_seed'] == 42)
    assert math.isclose(d, .5 * math.log((1-panel['pplus'])/panel['pplus']), abs_tol=1e-14)
    rng = np.random.RandomState(42)
    x1 = rng.normal(0, 1, 30)
    x2 = x1 + rng.normal(0, .1, 30)
    X = np.column_stack([x1, x2])
    y = 1.5*x1 + 1.5*x2 + rng.normal(0, .5, 30)
    w = df[['w1', 'w2']].to_numpy()
    m = df[['bc_m1', 'bc_m2']].to_numpy()
    p = df[['bc_p1', 'bc_p2']].to_numpy()
    q = 2*p-1
    xnorm = (X*X).sum(axis=0)
    norm = 15*math.log(4/(2*math.pi))
    logz = logsumexp([0, -g-d, -g+d])
    logzvg = np.logaddexp(0, -g)

    def ne(u):
        return xlogy(u, u) + xlogy(1-u, 1-u)

    E = .5*(((y-(w*m*q)@X.T)**2).sum(axis=1) + (w*w*xnorm*(m-(m*q)**2)).sum(axis=1))
    bc = 4*E-norm+g*m.sum(axis=1)+d*(m*q).sum(axis=1)+2*logz+(ne(m)+m*ne(p)).sum(axis=1)
    vm = df[['vg_m1', 'vg_m2']].to_numpy()
    vw = w*df[['vg_sign1', 'vg_sign2']].to_numpy()
    vE = .5*(((y-(vw*vm)@X.T)**2).sum(axis=1)+(vw*vw*xnorm*vm*(1-vm)).sum(axis=1))
    vg = 4*vE-norm+g*vm.sum(axis=1)+2*logzvg+ne(vm).sum(axis=1)
    states = np.array(list(itertools.product([-1., 0., 1.], repeat=2)))
    pred = np.einsum('ni,si,mi->nsm', w, states, X)
    energy = .5*((y-pred)**2).sum(axis=2)
    logits = -g*(states**2).sum(axis=1)-d*states.sum(axis=1)-2*logz+norm-4*energy
    exact = -logsumexp(logits, axis=1)
    map_states = states[np.argmax(logits, axis=1)]
    errors = {
        'bc_objective': float(np.max(np.abs(bc-df.bc_mf_value))),
        'vg_objective': float(np.max(np.abs(vg-df.vg_mf_raw_value))),
        'vg_aligned_objective': float(np.max(np.abs(vg+2*(logz-logzvg)-df.vg_mf_aligned_value))),
        'exact_bc_objective': float(np.max(np.abs(exact-df.exact_bc_nll))),
    }
    assert max(errors.values()) < 1e-9, (path, errors)
    assert np.array_equal(map_states, df[['exact_bc_map_s1', 'exact_bc_map_s2']].to_numpy())
    return dict(path=str(path), sha256=sha(path), gamma=g, delta=d, pplus=panel['pplus'], points=len(df), max_abs_errors=errors)


def main():
    input_dir = OUT / 'local_grid_manifest'
    fig_dir = OUT / 'figures'
    input_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)
    # Prefer the actual five-by-six source grids for every shared setting.
    main_panels = resolve_panels(MAIN)
    panels = resolve_panels(EXTRA)
    panels.update(main_panels)
    with (input_dir / 'toy_current_prior_landscapes_manifest.json').open('x') as f:
        json.dump({'panels': list(panels.values()), 'note': 'Local reference manifest for reproduction audit, original grids unchanged.'}, f, indent=2)
    selected = [p for (g, pp), p in panels.items() if pp in (.5, .9) or g == math.log(2)]
    numerical = [audit_grid(p) for p in selected]
    script_paths = [SCRIPTS/'compute_toy_current_prior_landscapes.py', MAIN/'scripts/compute_toy_current_prior_landscapes.py', EXTRA/'scripts/compute_toy_current_prior_landscapes.py']
    hashes = {str(p): sha(p) for p in script_paths}
    assert len(set(hashes.values())) == 1

    import matplotlib.pyplot as plt
    region = importlib.import_module('plot_toy_current_prior_supplemental_mechanism')
    overlay = importlib.import_module('plot_toy_current_prior_slice_overlay')

    def versioned_path(path, allow_overwrite):
        target = path.with_name(path.stem+'_gamma_audit_v01'+path.suffix)
        if target.exists():
            raise FileExistsError(target)
        return target

    region.next_available = overlay.next_available = versioned_path
    args = SimpleNamespace(input_dir=input_dir, output_dir=fig_dir, heatmap_pplus_values='0.50,0.90', dpi=300, allow_overwrite=False, gamma='ln2', w2=.98, window=25.)
    plt.rcdefaults()
    outputs = region.plot_heatmap_figure(args, input_dir, fig_dir)
    plt.rcdefaults()
    outputs += overlay.plot_figure(args)
    comparisons = []
    for p in outputs:
        if p.suffix != '.png':
            continue
        original = OLD_FIGURES / p.name.replace('_gamma_audit_v01', '')
        a = np.asarray(Image.open(original).convert('RGBA'))
        b = np.asarray(Image.open(p).convert('RGBA'))
        rec = dict(original=str(original), reproduction=str(p), original_sha256=sha(original), reproduction_sha256=sha(p), same_dimensions=a.shape == b.shape)
        if a.shape == b.shape:
            rec.update(differing_pixels=int(np.any(a != b, axis=2).sum()), max_channel_difference=int(np.abs(a.astype(int)-b.astype(int)).max()), exact_pixel_match=bool(np.array_equal(a,b)))
        comparisons.append(rec)
    report = dict(prior='exp(-gamma*s^2-delta*s)/(1+2*exp(-gamma)*cosh(delta))', gamma_is_direct_activity_coefficient=True, vg_gamma_equals_bc_gamma=True, original_external_grid_path_available=False, source_script_sha256=hashes, audited_grid_count=len(numerical), audited_points=sum(x['points'] for x in numerical), numerical_checks=numerical, figure_reproduction_checks=comparisons, scope='Parameter convention, objective evaluations at saved states, exact discrete MAP states, and rendered plot reproduction. Not a proof of globally optimal mean-field solutions.')
    with (OUT/'audit_report.json').open('x') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({'audited_grid_count': len(numerical), 'audited_points': report['audited_points'], 'largest_objective_error': max(max(x['max_abs_errors'].values()) for x in numerical), 'figure_reproduction_checks': comparisons}, indent=2))


if __name__ == '__main__':
    main()
