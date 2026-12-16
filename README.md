# VeriFront

This repository contains the VeriFront implementation, analysis scripts, figure-generation code,
and data files accompanying the manuscript.

## Repository layout

- `verifront/`: framework implementation and task-level analysis routines.
- `scripts/`: experiment entry points and manuscript consistency checks.
- `figures/analysis/`: analysis routines used by the figure scripts.
- `figures/figures/`: figure-generation scripts.
- `plotting/`: Source Data CSV files supplied with the manuscript.
- `raw_sources/Additional/`: Supplementary Data 1–6.
- `raw_sources/Additional/task/`: the 12 held-out task datasets.
- `raw_sources/core_count_reanalysis_2026_11_06/`: archived core-count analysis files, including `arm_counts.csv`.
- `raw_sources/`: additional archived raw analysis records.
- `archive/legacy_figures_v4/`: inactive plotting scripts retained for provenance.

## Data paths

All repository-managed input paths are resolved relative to the repository root; no machine-specific
absolute paths are required. In particular, task file paths in `raw_sources/Additional/SD1_task_definitions.csv` are
relative to `raw_sources/Additional/`.

## Environment

The tested Python environment is specified in `requirements.txt`. Create and activate a virtual
environment, then install the listed dependencies:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reference estimator specifications

The task-level reference implementation follows the supplied Supplementary Data 6:

- **NT09 (star98):** grouped-binomial GLM with `NABOVE` successes and `NBELOW` failures;
  predictors are `LOWINC`, `PERASIAN`, `PERBLACK`, `PERHISP`, `PERMINTE`, `AVYRSEXP`,
  `PTRATIO`, and `PCTAF`. The reported coefficient standard error uses the HC0 sandwich
  covariance estimator. The Deviance is computed from the grouped-binomial likelihood.
- **NT10 (elnino):** OLS with a linear year trend and month fixed effects. The long-form
  data retain month-major order (all years for January, then all years for February, etc.),
  matching the order used for the SD6 reference estimate. The Newey–West HAC standard error
  uses 12 lags without a finite-sample correction. Because HAC estimates depend on row order,
  this ordering is part of the reproduction specification.

The supplied `SD6_reference_estimates.csv` is retained unchanged. The reference scripts
recompute the estimates from the included task datasets and compare all five reported
quantities for each of the 12 tasks.

## Reproducibility verification

From the repository root, run:

```bash
python figures/checks/verify_task_data.py
python figures/analysis/reference_estimates.py
python scripts/verify_against_manuscript.py
python tests/test_pipeline.py
```

The reference-estimate check writes a comparison table to `outputs/intermediate/`.
The manuscript verification also checks the supplied figure Source Data and the task-level
reference estimates. The pipeline tests use scripted model responses and make no API calls.

## Re-running model experiments

Prospective experiments that call language-model providers require valid API credentials supplied
through the environment variables named in `verifront/config.py`. Credentials are not stored in this
repository. Model API use may incur provider charges.

## Outputs

Generated figures and intermediate tables are written under `outputs/` by default. Set the
`VERIFRONT_OUT` environment variable to use a different output directory. Submitted Source Data
files in `plotting/` are treated as inputs and are not overwritten by figure-generation scripts.

## Execution note

`verifront/agent/sandbox.py` runs generated Python actions in a subprocess with a working
directory and timeout. This is execution management, not an operating-system security sandbox;
do not treat it as an isolation boundary for untrusted code.
