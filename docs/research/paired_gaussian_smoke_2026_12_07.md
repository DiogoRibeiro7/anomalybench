# First paired Gaussian sensitivity run — 7 December 2026

This is a provenance-backed **smoke-run audit**, not a publication claim.

## Run and provenance

- GitHub Actions: [Paired Gaussian Research Artifacts #1](https://github.com/DiogoRibeiro7/anomalybench/actions/runs/47947017426)
- AnomalyBench merge commit: `d3541f56cf3a5a21794b3dc902dd54ed2f6905a4`
- ChangePointLab source commit: `30e7e79fe59fad5759b47bc8fa748e6064063934`
- Python: 3.12.16; NumPy: 2.2.6; scikit-learn: 1.9.0
- Seed: 42; 18 scenarios; **3 repetitions per scenario**
- Sample length: 40 observations per segment (80 per synthetic series)
- Mean shifts: 1, 2, 4; outlier probabilities: 0.01, 0.05, 0.10;
  additive Gaussian outlier standard deviations: 4, 8
- Outputs: full replicate JSON, summary CSV, two SVG figures, Markdown
  descriptive report and provenance JSON
- GitHub artifact: `paired-gaussian-sensitivity-47947017426`.
  Its published retention deadline is **6 January 2027**; it is not
  a permanent research archive.

## Observations requiring replication

The table shows paired *contaminated minus clean* changepoint F1 for
selected configurations of the fixed PELT benchmark:

| Mean shift | Outlier probability | Outlier scale | Mean Δ F1 | MC SE |
|---:|---:|---:|---:|---:|
| 4 | 0.01 | 8 | 0.000 | 0.000 |
| 4 | 0.05 | 8 | -0.667 | 0.167 |
| 4 | 0.10 | 8 | -0.627 | 0.065 |

These sample estimates **must not** be interpreted as significance tests or
reliable effect sizes. At the 1% contamination probability, **two of three**
seeded replicates had no injected observation. Consequently outlier recall
was defined for only one replicate (`n=1`) in those grid cells. A zero
Monte Carlo SE from three identical F1 values does not imply a precise
population estimate.

The experiment reuses common random numbers across scenarios. Independent
comparisons of scenario means would ignore this correlation. More meaningful
within-replicate comparisons hold mean shift and contamination probability
fixed, then subtract outcomes at different outlier scales. The high-minus-low
scale contrast is therefore the next reporting estimand.

## Follow-up and scientific constraints

The next research run uses **30 repetitions** and **100 observations per
segment** on the same 18-scenario factorial grid, with matched-replicate
scale contrasts, explicit effective sample counts, and Monte Carlo standard
errors of the *paired differences*. At 1% contamination, 200 samples per
series imply an expected two selected impulses and a roughly 13% chance
of zero selected points in an individual replicate. Undefined point-level
recall remains undefined.

This is still a sensitivity experiment with a fixed PELT known-variance
objective and a nominally calibrated Isolation Forest. Additive outliers
change the observation model; they need not represent a new structural
regime. The workflow does not claim robustness, causality, or generalisation
to real-world signals. A publication-grade analysis would also vary PELT
costs/penalties, detector calibration, AR(1) noise, multiple changepoints,
and time-series datasets, with independent validation seeds.

No result or figure from this smoke run is automatically published as a
claim. The full values are recoverable from the linked Actions artifact
during its retention period.
