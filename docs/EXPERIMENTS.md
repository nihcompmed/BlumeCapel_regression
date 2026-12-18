# Experiment guide

Run commands from the repository root. `python run.py list` lists entry points. Each worker exposes its options with `python run.py experiment NAME -- --help`. Outputs belong in a new directory under `results/`, which Git ignores.

## Choose a workflow

| Purpose | Entry points | Inputs |
| --- | --- | --- |
| Learn the BC/VG workflow | `python run.py demo --output results/demo_v01` | Generated automatically |
| Redraw a manuscript figure | `python run.py figure ID --output results/ID_v01` | Included; see [figure map](FIGURES.md) |
| Two-feature analysis | `toy.current_prior`, `toy.run_scan_worker`, `toy.run_fine_slice_chunk`, `toy.run_sign_grid_chunk`, `toy.run_sign_prior` | Generated from explicit parameters |
| A1/A2 comparisons | `synthetic.prepare_a1`, `synthetic.prepare_a2`, `synthetic.fit_bc_a1`, `synthetic.fit_bc_a2`, `synthetic.fit_vg`, `synthetic.fit_lasso_a1`, `synthetic.fit_lasso_a2`, `synthetic.fit_ncvreg_a1`, `synthetic.fit_ncvreg_a2` | Generated A1/A2 split arrays |
| Mechanism diagnostics | `diagnostics.run_path`, `diagnostics.summarize`, `diagnostics.select_exact_k`, `diagnostics.coefficient_spectrum`, `diagnostics.sign_activity` | Split arrays, then path files and their manifest |
| Correlation/noise controls | `diagnostics.prepare_correlation`, `diagnostics.prepare_noise` | Generated correlation design; A1 master for noise |
| Real-data variational fits | `real_data.prepare`, `real_data.run_paths`, `real_data.fit_vg` | Original processed sources and task table; not fully bundled |
| KF49 sign priors | `kf49.fit_bc_vg`, `kf49.summarize` | Included frozen input and recorded configuration |
| KF49 nonnegative baselines | `kf49.fit_nonnegative` | Included frozen input and method configuration |

The shared `blumecapel/` modules retain the archived numerical code. Experiment wrappers adapt imports, paths, and command-line interfaces without replacing the recorded algorithms.

## A1 and A2 inputs

The A1 generator's generic defaults are not the reported unequal-amplitude settings. Recorded metadata is in `experiments/synthetic/a1_recorded_settings.csv`. Generate that setting with

```bash
python run.py experiment synthetic.prepare_a1 -- \
  --outdir results/a1_v01 --R 100 --seed 26061602 \
  --fixed-beta-active=0.9,-0.7,0.6,-0.8 --use-beta-active-directly

python run.py experiment synthetic.prepare_a2 -- \
  --a1-master results/a1_v01/data_inputs/*MASTER*.npz \
  --output results/a2_v01
```

A2 keeps the same feature pools and split indices, with response noise 0.45 and seed 26061645. Each generator writes a manifest identifying the split NPZ files for each training size. Some output basenames retain historical labels; the array shapes and saved metadata are authoritative for reduced test runs.

BC/VG workers accept one split file, repeat, path seed, and direction. LASSO and ncvreg workers accept a repeat range. Synthetic MCP and SCAD use the accompanying R helpers, selected automatically by their Python wrappers. The preserved R environment is in `environment/r-environment.txt`.

## Diagnostic paths

`experiments/diagnostics/ablation.json`, `correlation.json`, and `noise.json` record production settings. `run_path` executes one path. This small example uses the demo input and deliberately reduced iterations

```bash
python run.py experiment diagnostics.run_path -- \
  --data-npz results/demo_v01/inputs.npz --dataset usage_demo \
  --M 30 --repeat 0 --path-seed 0 --direction forward --method bc_full \
  --gamma-grid=-2,0,2 --steps-per-gamma 50 --eval-every 10 \
  --support-k-max 12 --restore-best-per-gamma --compress \
  --output results/path_v01/bc.npz --completion results/path_v01/completion.json
```

This is not the production protocol. Full grids require the recorded gamma grid, iteration budget, repeats, initialization seeds, and both directions. Aggregators consume manifests identifying the resulting path NPZ files. Original full diagnostic trajectories were not recovered, so supplied figure summaries cannot be expanded back into all fitted states.

## KF49

Run one nonnegative case with

```bash
python run.py experiment kf49.fit_nonnegative -- \
  --method mcp --r2-index 0 --repeat 0 --months 24 --fold 0 \
  --mode runtime-pilot --output results/kf49_mcp_case_v01
```

This executes the recorded 601-point grid, with all seven MCP shapes, and may be expensive. Selection uses validation error among converged candidates with each exact K from 1 through 10. `runtime-pilot` omits test evaluation; `full` adds test metrics for this same case after selection. Full reproduction additionally requires both response conditions, all eight response replicates, both training windows, and all 46 folds.

MCP uses the Li–Yang multiplicative update with independent positive starts at 1/49. `--initial-multiplier 0.1` and `10` expose the starting-magnitude sensitivity cases. LASSO and SCAD use their own recorded implementations and settings. See the three method JSON files. The portable wrapper records the current runtime and does not certify historical cluster timing equivalence.

The BC/VG worker defaults to the included input and `bc_production.json`. It requires explicit method, response replicate, path seed, direction, and output paths. `kf49.prepare` accepts the original source NPZ and checks its recorded hash if regeneration from that source is needed.

## Historical toy filenames

| Historical file | Reader location |
| --- | --- |
| `toy_matched_core.py` | `blumecapel/toy_matched_core.py` |
| `run_scan_worker.py` | `experiments/toy/run_scan_worker.py` |
| `task003_core.py` | `experiments/toy/_slice_core.py` |
| `run_fine_slice_chunk.py` | `experiments/toy/run_fine_slice_chunk.py` |
| `run_sign_grid_chunk.py` | `experiments/toy/run_sign_grid_chunk.py` |
| `merge_and_analyze.py` | `experiments/toy/merge_and_analyze.py` |

Legacy toy workers use `--task-dir` to name a new output workspace. Four slice chunks and four grid chunks are required by `toy.merge_and_analyze`. `toy.current_prior` accepts `--output-dir` directly.
