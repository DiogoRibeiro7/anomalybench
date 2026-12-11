# Paired Gaussian sensitivity grid

This is a factorial extension of the
[paired outlier/changepoint experiment](paired_outlier_changepoint_study.md).
It compares changes in changepoint recovery and anomaly alerts as three
data-generating parameters vary.

## Reproducible run

Requires Python 3.12 and ChangePointLab. Install the optional research library
from the verified `v0.1.17` commit if it is not already available:

```bash
poetry install
poetry run pip install git+https://github.com/DiogoRibeiro7/ChangePointLab.git@30e7e79fe59fad5759b47bc8fa748e6064063934
poetry run python scripts/paired_gaussian_sensitivity_grid.py --seed 42 --repetitions 20 --output-prefix paired-sweep
```

This runs a full factorial grid over mean shifts `(1, 2, 4)`, contamination
probabilities `(0.01, 0.05, 0.1)`, and additive outlier scales `(4, 8)`:
18 scenarios, each with 20 independently seeded replicates.

The `paired-sweep.json` output contains all per-replicate observations and
summary statistics, including Monte Carlo standard errors; `paired-sweep.csv`
contains one flattened summary row per scenario. No network resources or
external datasets are needed after dependencies have been installed.

### Experimental design

- Every scenario uses the same base seed and the paired-study generator's
  underlying streams. This gives common random numbers for baseline noise,
  nominal detector training and Bernoulli contamination selection.
- Holding `mean_shift` fixed, changes in outlier rate and scale can be
  compared with less simulation noise than independently generated series.
- Grid-cell summaries are **not independent** because common random numbers
  are shared. Do not apply independent two-sample tests to scenario means.
- `changepoint_f1_delta` is contaminated minus clean F1. Negative values
  mean worse structural recovery under contamination for the fixed detector.
- `outlier_precision` and `outlier_recall` measure injected point detection,
  not structural change detection. A selected impulse may be too small to
  distinguish from regular noise.
- `nominal_alert_rate` and `shifted_alert_rate` use the clean series to
  describe a detector calibrated on nominal data.

The grid requires strictly positive contamination rates below 1 because the
underlying paired-study API currently uses that parameter contract. It does
not represent a zero-contamination scenario; the **clean arm** of each
paired experiment supplies that comparison.

### Limits

The study uses one fixed PELT penalty/cost and one Isolation Forest.
It does not tune either algorithm, provide family-wise statistical inference,
or establish which method is generally superior. Interpret any patterns as
simulation-specific sensitivity evidence. For publication-quality comparisons,
extend to multiple seeds, noise structures, detector settings, and held-out
datasets, and report paired scenario contrasts with appropriate intervals.


## Measured-result reports and CI artifacts

The `Paired Gaussian Research Artifacts` workflow supports a manual
`workflow_dispatch` from **Actions → Paired Gaussian Research Artifacts →
Run workflow**. It also triggers on a `main` push **only if its own workflow
file changes**. This scoped trigger launches the first smoke-scale experiment
after merging the workflow bootstrap PR; it does not run on ordinary source
pushes or pull requests.

The 30-replicate run also succeeded: see the\n[8 December 2026 results audit](research/paired_gaussian_results_2026_12_08.md)\nfor matched estimates, unadjusted intervals, effective sample counts,\nprovenance and scientific limitations. The initial smoke run succeeded on [7 December 2026](https://github.com/DiogoRibeiro7/anomalybench/actions/runs/47947017426)
with 3 repetitions and 40 samples per segment. See the
[first-run scientific audit](research/paired_gaussian_smoke_2026_12_07.md)
for recorded results, provenance and limitations.

Run [#2](https://github.com/DiogoRibeiro7/anomalybench/actions/runs/47949313562)
completed successfully with **30 repetitions**, **100 samples per segment**
and master seed **42**. The detailed, provenance-backed audit and the
predefined independent-seed replication are documented in
[paired Gaussian independent-seed replication](research/paired_gaussian_independent_seed_replication.md).

For the next workflow-file push, absent `workflow_dispatch` inputs use
defaults of **30 repetitions**, **100 samples per segment** and independent
master seed **20261208** across the same 18 scenarios. The master seed is
also a validated manual-dispatch input and appears in `provenance.json`.
The workflow retains its 45-minute timeout, a maximum of 100 repetitions,
a maximum segment length of 1000 and a 32-bit nonnegative seed limit.
This remains exploratory, not publication-ready evidence.

The uploaded artifact includes:

- `paired-sweep.json`: all parameters and replicate-level measurements
- `paired-sweep.csv`: scenario-level means and standard errors
- `paired-scale-contrasts.csv`: matched high-minus-low outlier-scale effects
  with effective sample counts, paired Monte Carlo standard errors and\n  marginal unadjusted 95% Student-t intervals
- `report/report.md`: a generated numerical summary with undefined values as NA
- `report/paired_scale_contrasts.md`: paired comparisons with missing recall
  retained as NA instead of zero
- `report/changepoint_f1_delta.svg`: contamination effect on PELT boundary F1
- `report/outlier_recall.svg`: recall of selected injected impulses
- `provenance.json`: exact commits, package versions and GitHub run identifier

To generate plots from an existing sweep without re-running simulation:

```bash
poetry run python scripts/render_paired_gaussian_report.py paired-sweep.csv --output-dir paired-report
```

The reports are descriptive. Monte Carlo standard errors are not confidence
intervals. Lines share random streams across scenarios, so comparisons
between lines must not be interpreted as statistically independent. Empty
cells are not zero-valued measurements.

Artifacts are attached to a GitHub Actions run and retained for 30 days.
No results are committed into `main` automatically. This avoids
confusing an unreviewed exploratory simulation with a validated research
result.


### Pool independent master seeds

After the second run, download both complete `paired-sweep.json` files.
The pooling script checks master seed distinctness, model configurations,
scenario grids and paired replicate consistency, then combines matched
outlier-scale contrasts using pooled sample sums of squares:

```bash
python -m scripts.pool_paired_gaussian_replications \
  seed42/paired-sweep.json seed20261208/paired-sweep.json \
  --output-prefix replication-contrasts
```

The two outputs, `replication-contrasts.csv` and
`replication-contrasts.md`, report pooled mean differences,
Monte Carlo standard errors, effective sample sizes and the range of
seed-specific means. A missing recall is not assumed to be zero.
**Never** pool the scenario-summary CSVs as independent observations:
the grid cells reuse common random numbers within each master seed.
