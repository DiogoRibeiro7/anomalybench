# Paired Gaussian scale-sensitivity results — 8 December 2026

This document audits the larger, successful factorial experiment. It does
not assert real-world detector performance or establish causal effects.

## Reproducible evidence

- [Successful GitHub Actions run #2](https://github.com/DiogoRibeiro7/anomalybench/actions/runs/47949313562)
- AnomalyBench merge commit: `e9049d30ffa7b026cb13a0ee2b4686b885c160c4`
- ChangePointLab source commit: `30e7e79fe59fad5759b47bc8fa748e6064063934`
- Random seed 42, 18 factorial scenarios, 30 replicates per scenario,
  100 samples in each of two Gaussian segments (540 scenario-replicates)
- Python 3.12.16; NumPy 2.2.6; scikit-learn 1.9.0; Matplotlib 3.11.1
- Artifact name: `paired-gaussian-sensitivity-47949313562`
- GitHub artifact ID: `16117534801`, SHA-256:
  `b6e23f714a543126f2f4add0bf0f92510755dcfb05fa28f9e52217a2e89a0dc3`
- GitHub artifact expiry: 6 January 2027; this is **not archival storage**

The linked archive includes `paired-sweep.json`, `paired-sweep.csv`,
`paired-scale-contrasts.csv`, descriptive Markdown reports, figures and
`provenance.json`. All values below come from that recorded artifact.

## Matched change in structural recovery

Each row holds the nominal mean shift and outlier injection probability
fixed. The contrast is **outlier scale 8 minus scale 4**, calculated separately
for every matched replicate, for the change in *contaminated-minus-clean*
changepoint F1. Negative estimates mean greater degradation at scale 8.

The 95% confidence intervals shown are *marginal, unadjusted* Student-t
intervals on 30 paired replicate differences, assuming independent replicate
pairs and approximately Student-t distributed standardized means.

| Shift | Injection probability | Mean paired Δ F1 | MC SE | Unadjusted 95% CI |
|---:|---:|---:|---:|---:|
| 1 | 0.01 | -0.183 | 0.062 | [-0.309, -0.057] |
| 1 | 0.05 | -0.319 | 0.062 | [-0.445, -0.193] |
| 1 | 0.10 | -0.256 | 0.057 | [-0.372, -0.140] |
| 2 | 0.01 | -0.228 | 0.056 | [-0.343, -0.113] |
| 2 | 0.05 | -0.397 | 0.050 | [-0.499, -0.296] |
| 2 | 0.10 | -0.295 | 0.040 | [-0.376, -0.213] |
| 4 | 0.01 | -0.206 | 0.050 | [-0.307, -0.104] |
| 4 | 0.05 | -0.371 | 0.041 | [-0.456, -0.286] |
| 4 | 0.10 | -0.298 | 0.040 | [-0.379, -0.217] |

The pointwise outlier-recall paired differences (scale 8 minus scale 4)
were positive across all nine configurations, ranging from about 0.059
to 0.191. The 1% contamination groups had only **27 effective pairs**
with defined recall out of 30; the other six groups had 30. Undefined
recall reflects a replicate with zero selected injections and was never
replaced by zero. The effective count must be shown alongside any recall
interval.

## Interpretation and limitations

1. **The two tasks have different targets.** Changepoint F1 measures recovery
   of segment boundaries. Outlier recall measures detection of independently
   injected point anomalies; neither is a proxy for the other.
2. **These intervals are not family-wise adjusted.** Nine structural and nine
   outlier-recall comparisons were explored. Intervals excluding zero must
   not be presented as multiplicity-controlled discoveries.
3. **Common random numbers are intentional.** Across different injection
   scales, the same replicate shares its base signal, contamination locations
   and detector calibration seeds. Comparing paired differences is appropriate.
4. **No hyperparameter robustness has been demonstrated.** The experiment
   uses a fixed PELT penalty, known-variance objective and an Isolation Forest
   calibrated to the nominal regime, which may explain sensitivity.
5. **No independent real-world validation has been performed.** This is a
   synthetic sensitivity analysis, not a result about medical, industrial,
   financial or other operational time-series data.

## Next experiments

Vary PELT segment costs and penalties; repeat with AR(1) noise, multiple
changepoints and regime variance changes. Run independent seeds for
confirmation rather than reusing the exploratory seed for headline findings.
If testing 18 hypotheses formally, pre-specify the primary contrast and
multiplicity procedure before looking at the confirmation results.

For scientifically archived reporting, preserve the full JSON and provenance
outside the 30-day GitHub artifact retention window and cite a version DOI.
