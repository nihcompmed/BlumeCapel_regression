"""Run one frozen KF49 case with a nonnegative multiplicative-update baseline.

This portable entry point records the current runtime. It does not certify
equivalence to the historical cluster environment or rerun the full experiment.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import platform
import sys

import numpy as np
from blumecapel.paths import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['lasso', 'mcp', 'scad'], required=True)
    parser.add_argument('--r2-index', type=int, choices=[0, 1], default=0)
    parser.add_argument('--repeat', type=int, choices=range(8), default=0)
    parser.add_argument('--months', type=int, choices=[24, 36], default=24)
    parser.add_argument('--fold', type=int, choices=range(46), default=0)
    parser.add_argument('--mode', choices=['runtime-pilot', 'full'], default='runtime-pilot',
                        help='full also evaluates test metrics after validation selection')
    parser.add_argument('--initial-multiplier', type=float, choices=[0.1, 1., 10.], default=1.,
                        help='MCP starting-magnitude sensitivity; other methods require 1')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.method != 'mcp' and args.initial_multiplier != 1:
        parser.error('Starting-magnitude sensitivity is available for MCP only.')
    datafile = ROOT / 'data/kf49/inputs.npz'
    configfile = ROOT / 'experiments/kf49' / (args.method + '.json')
    config = json.loads(configfile.read_text())
    digest = hashlib.sha256(datafile.read_bytes()).hexdigest()
    assert digest == config['references']['data_sha256']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    module = importlib.import_module('experiments.kf49._' + args.method + '_case')
    core = ROOT / 'blumecapel' / ('nonnegative_' + args.method + '.py')
    manifest = dict(command=[sys.executable, *sys.argv], python=sys.version,
                    platform=platform.platform(), input_sha256=digest,
                    config=config, seed_source='response_seeds in inputs.npz',
                    runtime_scope='portable single case, current environment',
                    packages={k: importlib.metadata.version(k) for k in
                              ['numpy', 'numba', 'pandas', 'threadpoolctl']},
                    source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [Path(__file__), Path(module.__file__), core, configfile]})
    (output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    job = (args.r2_index, args.repeat, args.months, args.fold)
    if args.method == 'mcp':
        report = module.work((*job, args.initial_multiplier, args.mode, str(output)))
    else:
        with np.load(datafile) as data:
            _, report = module.work(data, config, job, args.mode, output)
    (output / 'completion.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
