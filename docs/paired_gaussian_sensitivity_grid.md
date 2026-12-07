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
