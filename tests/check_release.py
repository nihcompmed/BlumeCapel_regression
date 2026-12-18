"""Check package integrity, objective identities, and portable numerical paths."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import subprocess
import sys

import numpy as np
from blumecapel.paths import ROOT
from blumecapel import nonnegative_lasso, nonnegative_mcp, nonnegative_scad
from experiments.diagnostics.demo import make_inputs, arguments
from experiments.diagnostics.run_path import run


def baseline_checks():
    # For an identity Gram matrix the coordinates separate. These closed-form
    # minimizers independently check the three iterative implementations.
    c = np.array([-.4, .1, .55, .8, 1.5])
    gram = np.eye(len(c))
    lam, shape = .3, 3.7
    initial = np.ones(len(c)) / len(c)
    y2 = float(c @ c + 1)
    expected_lasso = np.maximum(c - lam, 0.)
    expected_mcp = np.where(c > shape * lam, c,
                            np.maximum((c - lam) / (1 - 1 / shape), 0.))
    expected_scad = np.where(c > shape * lam, c,
                            np.where(c > 2 * lam, ((shape - 1) * c - shape * lam) / (shape - 2),
                                     np.maximum(c - lam, 0.)))
    answers = [
        ('lasso', nonnegative_lasso.solve_mu(gram, c, y2, lam, initial), expected_lasso),
        ('mcp', nonnegative_mcp.solve_mu(gram, c, y2, lam, shape, initial), expected_mcp),
        ('scad', nonnegative_scad.solve_mu(gram, c, y2, lam, shape, initial), expected_scad),
    ]
    report = {}
    for name, result, expected in answers:
        coef, status = result[:2]
        assert status == 0, (name, status)
        np.testing.assert_allclose(coef, expected, atol=2e-8, rtol=0)
        report[name] = dict(max_abs_error=float(np.max(abs(coef - expected))), status=int(status))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for path in ROOT.rglob('*.py'):
        if not any(part.startswith('.') for part in path.relative_to(ROOT).parts):
            ast.parse(path.read_text(), filename=str(path))
    manifest = json.loads((ROOT / 'docs/source_map.json').read_text())
    for item in manifest:
        path = ROOT / item['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['path']
    report['source_integrity_files'] = len(manifest)
    for name in ['toy', 'kf49']:
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'experiments' / name / 'check_core.py')],
                                text=True, capture_output=True, check=True)
        (out / (name + '_algebra.log')).write_text(result.stdout + result.stderr)
        report[name + '_algebra'] = json.loads(result.stdout)
    report['nonnegative_closed_forms'] = baseline_checks()
    work = out / 'regression'
    work.mkdir()
    make_inputs(work / 'inputs.npz')
    regression = {}
    for method in ['bc_full', 'bc_no_sign_entropy', 'bc_vg_variance', 'vg']:
        run(arguments(work, method, steps=20))
        count = 0
        with np.load(work / (method + '.npz')) as actual, np.load(ROOT / 'tests/fixtures' / (method + '.npz')) as expected:
            for key in expected.files:
                np.testing.assert_allclose(actual[key], expected[key], rtol=2e-5, atol=2e-6,
                                           equal_nan=True, err_msg=method + '/' + key)
                count += 1
        regression[method] = dict(compared_arrays=count, status='passed')
    report['archived_worker_regression'] = regression
    report['scope'] = 'Package and small numerical checks; not a rerun of the manuscript experiment grids.'
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Release checks passed. Report:', out / 'report.json')


if __name__ == '__main__':
    main()
