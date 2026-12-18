"""Small deterministic usage example. These runs are not manuscript evidence."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import numpy as np
from experiments.diagnostics.run_path import run


def make_inputs(path):
    rng = np.random.default_rng(20261218)
    x = rng.normal(size=(60, 12))
    beta = np.zeros(12)
    beta[[0, 4, 8]] = [1.2, -0.9, 0.6]
    y = x @ beta + rng.normal(scale=0.2, size=60)
    x = (x - x[:30].mean(axis=0)) / x[:30].std(axis=0)
    y = (y - y[:30].mean()) / y[:30].std()
    np.savez_compressed(path, X=x[None, :30].astype('float32'), y=y[None, :30].astype('float32'),
                        Xvalid=x[None, 30:45].astype('float32'), yvalid=y[None, 30:45].astype('float32'),
                        Xtest=x[None, 45:].astype('float32'), ytest=y[None, 45:].astype('float32'),
                        beta=beta, active_idx=np.array([0, 4, 8]), block_id=np.arange(12))


def arguments(output, method, steps=50):
    return SimpleNamespace(data_npz=str(output / 'inputs.npz'), dataset='usage_demo',
                           M=30, repeat=0, path_seed=0, direction='forward', method=method,
                           output=str(output / (method + '.npz')),
                           completion=str(output / (method + '_completion.json')),
                           gamma_grid='-2,0,2', steps_per_gamma=steps, eval_every=10,
                           support_k_max=12, delta=0., w_floor=.01, w_floor_tau=.001,
                           batch_size=999999, lr=.03, lr_final=1e-5, base_seed=26093021,
                           device='cpu', restore_best_per_gamma=True, compress=True, overwrite=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    make_inputs(out / 'inputs.npz')
    for method in ['bc_full', 'vg', 'bc_no_sign_entropy', 'bc_vg_variance']:
        run(arguments(out, method))
    record = dict(scope=__doc__, data_seed=20261218, optimizer_seed=26093021,
                  python=sys.version, platform=platform.platform(),
                  packages={k: importlib.metadata.version(k) for k in ['numpy', 'torch']},
                  files={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in out.iterdir() if p.is_file()})
    (out / 'manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Saved demonstration to', out)


if __name__ == '__main__':
    main()
