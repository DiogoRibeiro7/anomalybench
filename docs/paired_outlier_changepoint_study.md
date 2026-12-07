# Paired outlier/changepoint Monte Carlo study

This experiment builds on the optional [ChangePointLab bridge](changepointlab_integration.md).
Its goal is *sensitivity analysis*, not an algorithm leaderboard. It keeps
the latent Gaussian series fixed while adding isolated noise impulses, then
compares what the algorithms report.

## Reproduce

Use Python 3.12, AnomalyBench and ChangePointLab. ChangePointLab remains an
optional research dependency and is imported only when the study runs.

```bash
poetry install
poetry run pip install git+https://github.com/DiogoRibeiro7/ChangePointLab.git@30e7e79fe59fad5759b47bc8fa748e6064063934
poetry run python scripts/paired_outlier_changepoint_study.py --repetitions 20 --seed 42 --output paired-study.json
```

The JSON contains the configuration, each paired replicate and macro summaries,
including Monte Carlo standard errors when at least two valid observations
exist. It can be versioned separately as an experiment artifact. No ranking
or numeric performance claim is implied by the presence of the code.

## Design

For each seeded replicate:

1. Generate two Gaussian segments (mean 0, mean shift 3, marginal variance 1)
   with one known right-exclusive changepoint. Preserve the same observations
   in both experimental arms.
2. Select outlier locations independently by a Bernoulli process and add
   zero-mean Gaussian impulses only in the contaminated arm.
3. Fit separate PELT estimators with identical settings to clean and
   contaminated series. Score both against the same changepoint ground truth.
   The paired F1 delta is contaminated minus clean.
4. Train AnomalyBench's Isolation Forest on independently drawn observations
   from the nominal first regime. Calibrate its *lower-is-more-anomalous*
   threshold on a second independent nominal sample (5% lower-tail quantile).
   Training and threshold calibration never reuse evaluation observations.
5. On the *clean* time series, report alert fractions separately for nominal
   and shifted segments. On the contaminated series, report point-level
   precision/recall against selected injected positions and descriptive
   transition-adjacent, isolated, and persistent-alert counts.

All randomness is seeded from independent NumPy child streams. Every detector
is freshly initialized for each replicate. When there are no injected points,
recall is undefined (`null` in JSON); when there are no predicted outliers,
precision is undefined. These cases are excluded from macro means rather
than silently scored zero.

## Interpretation and limitations

- Changepoint F1 measures *structural boundary recovery*. Outlier precision
  and recall measure identification of *selected injected observations*.
  **These are different estimands**. A small injected impulse may be
  statistically undetectable.
- A high anomaly alert rate after the true mean shift says the *nominal*
  detector considers the new regime unusual. It does not mean every
  observation in the shifted regime is a labelled point outlier.
- The threshold is based on nominal data, not a significance test with
  guaranteed false positive error control.
- The study uses one fixed PELT cost, penalty and one Isolation Forest.
  It is not a tuned comparison and does not establish superiority.
- The paired design reduces simulation noise when studying contamination
  effects; it does not eliminate algorithmic bias. Monte Carlo standard
  errors quantify simulation variability, not uncertainty in real-world data.
- Real-world extensions should include AR(1) noise, multiple variance changes,
  outlier scales, seasonal effects, and independently held-out datasets.

The method deliberately keeps AnomalyBench and ChangePointLab as separate
libraries. The experiment coordinates them without adding a mandatory runtime
dependency.
