# Validation of the reader repository

Checked on December 18, 2026 using Python 3.13.5 and the package versions in `requirements.txt`. The final runtime checks used a relocated copy outside the research project. No original project directory is required by these commands. A fresh environment installation was not performed.

| Check | Result | Scope |
| --- | --- | --- |
| Figure commands | 21 / 21 passed | Each generated PDF/PNG and its audit outputs from included files |
| Experiment command-line help | 30 / 30 passed | Imports and argument parsers; not full fits |
| BC/VG toy algebra | Passed | Finite-difference gradients, endpoint identity, representative variational bounds |
| KF49 variational algebra | Passed | Pinned-sign objective identity, decomposition, initialization |
| Nonnegative solvers | Passed | LASSO, MCP, and SCAD compared with independent closed-form diagonal solutions |
| Portable diagnostic worker | Passed for all four methods | Numerical arrays compared with the archived worker on deterministic 20-step, three-gamma paths |
| A1/A2 generators | Exact match | First repeat at M=10, train/validation/test arrays and split indices compared with original archived arrays |
| Source/copy hashes | Passed | Every record in `source_map.json` checked against its archived origin and packaged copy |

`validation.json` records numerical errors, command results, and the environment. The small worker reference fixtures were generated from archived source code in this current environment. They are regression fixtures, not newly established manuscript results.

Run the portable checks again with

```bash
python run.py check --output results/check_v01
```

The generator checks and original-source hash comparisons require the author's archival inputs and were performed during packaging. Their reports are preserved here; those large archival inputs are not bundled. The bundled check command verifies packaged source hashes and runs the numerical checks and worker regressions.

No full experiment grid, R/ncvreg fit, full KF49 baseline case, or historical cluster timing experiment was rerun in this packaging task. The real-data source-input gaps and display-reconstruction limitations in `RELEASE_STATUS.md` remain.
