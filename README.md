# Blume–Capel sparse regression

Code, experiment entry points, and figure inputs for the Blume–Capel sparse-regression manuscript. Start with a small example or redraw a figure. The expensive fitting workflows are separate.

## Start here

Use Python 3.13.5 for the checked reader environment. From this folder, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py demo --output results/demo_v01
python run.py figure main01 --output results/main01_v01
python run.py check --output results/check_v01
```

The demo generates its own data and runs BC, VG, and the two objective ablations. It is a usage example, not a manuscript experiment. Figure commands use included inputs and create PDF/PNG outputs plus audit records. Choose a new output directory for each run.

```bash
python run.py list
python run.py figure main08 --output results/main08_v01
python run.py experiment synthetic.prepare_a1 -- --help
```

## Where things are

```text
blumecapel/     Shared numerical implementations
experiments/    Fitting and preparation, grouped by scientific question
  toy/          Two-feature objectives, slices, and sign priors
  synthetic/    A1/A2 generators and BC/VG/LASSO/MCP/SCAD workers
  diagnostics/  Ablations, correlation, noise, and coefficient diagnostics
  real_data/    Available preprocessing and variational workers
  kf49/         Sign-prior fits and nonnegative baselines
figures/        One entry point per included manuscript figure
data/           Figure inputs and the frozen processed KF49 input
tests/          Numerical checks and archived-worker reference fixtures
docs/           Workflow guide, figure map, provenance, and limitations
run.py          Common command entry point
```

[Experiment guide](docs/EXPERIMENTS.md) · [Figure map](docs/FIGURES.md) · [Release status](docs/RELEASE_STATUS.md) · [Validation](docs/VALIDATION.md)

## Reproduction scope

All 21 included figure commands have been executed in the checked reader environment. Numerical objective checks and short regression tests also pass. These checks do **not** rerun the full manuscript experiments.

The real-data prediction figures, amplitude-floor figure, and correlation heatmaps use explicitly identified display reconstructions. Some original datasets, candidate pools, and fitted trajectories remain unavailable. This compact repository therefore does **not** by itself fulfill every data/state availability claim in the manuscript. See [release status](docs/RELEASE_STATUS.md).

Historical fitting versions are recorded in `requirements-historical.txt` and `docs/environment/`. They differ from the portable reader environment. R with `ncvreg` is additionally required for the synthetic MCP/SCAD workers.

No project license has been assigned in this package. Existing source notices are retained. See [license status](docs/LICENSE_STATUS.md). The KF49 nonnegative implementations are project transcriptions of the cited methods, not author-released software.
