# Paired Gaussian sensitivity: independent-seed replication

## Completed first research experiment

The successful [30-replicate run #2](https://github.com/DiogoRibeiro7/anomalybench/actions/runs/47949313562)
executed 18 Gaussian scenarios (mean shifts 1, 2, 4; contamination
probabilities 1%, 5%, 10%; additive outlier standard deviations 4 and 8).
Each scenario used **30 paired replicates** of 200 observations each
(100 per segment), with master seed **42**.

- AnomalyBench source: `e9049d30ffa7b026cb13a0ee2b4686b885c160c4`.
- ChangePointLab source: `30e7e79fe59fad5759b47bc8fa748e6064063934`.
- Python 3.12.16; NumPy 2.2.6; scikit-learn 1.9.0.
- GitHub Actions artifact: `paired-gaussian-sensitivity-47949313562`.
- The artifact contains full replicate JSON, summary CSV, paired scale
  contrasts, SVGs and provenance.

### Observed paired scale contrasts (scale 8 minus scale 4)

The table is calculated from **matched** replicates, holding the underlying
Gaussian draws, selected contamination locations, mean shift and
contamination probability constant within each matched comparison.

| Mean shift | Contamination | Δ changepoint F1 (MC SE) | Δ injected-outlier recall (MC SE) | Recall n |
|---:|---:|---:|---:|---:|
| 1 | 1% | −0.183 (0.062) | +0.108 (0.047) | 27 |
| 1 | 5% | −0.319 (0.062) | +0.180 (0.026) | 30 |
| 1 | 10% | −0.256 (0.057) | +0.191 (0.018) | 30 |
| 2 | 1% | −0.228 (0.056) | +0.112 (0.045) | 27 |
| 2 | 5% | −0.397 (0.050) | +0.174 (0.025) | 30 |
| 2 | 10% | −0.295 (0.040) | +0.155 (0.019) | 30 |
| 4 | 1% | −0.206 (0.050) | +0.141 (0.056) | 27 |
| 4 | 5% | −0.371 (0.041) | +0.059 (0.024) | 30 |
| 4 | 10% | −0.298 (0.040) | +0.073 (0.017) | 30 |

All 9 comparisons have 30 defined paired changepoint F1 differences.
For 1% contamination, 3 of 30 replicates have no injected observation,
so their injected-outlier recall is undefined; the effective paired recall
sample size is **27**, not 30.

**Descriptive pattern:** increasing additive outlier scale in this
particular simulation decreases changepoint F1 while increasing the
point-anomaly recall. It suggests a trade-off worth testing, **not**
a general theorem or causal claim. PELT here retains its known-variance
Gaussian segment cost and a fixed penalty even after contamination alters
the observation distribution. The anomaly model is a nominal-regime
Isolation Forest calibrated at the lower 5% tail. This is intentionally
not a cross-model ranking or a robustness-optimised comparison.

## Independent confirmation protocol

The next workflow-file change triggers another **18 × 30** run with master
seed **20261208**, without changing the model configuration. Each master
seed spawns distinct per-replicate NumPy random streams. This gives
replication across independently generated Gaussian noise, contamination
masks and anomaly model training samples.

After run #3 completes, download the `paired-sweep.json` from both
workflow artifacts and compute independent-seed pooled estimates:

```bash
python scripts/pool_paired_gaussian_replications.py \
  first-run/paired-sweep.json second-run/paired-sweep.json \
  --output-prefix replication-contrasts
```

This produces `replication-contrasts.csv` and
`replication-contrasts.md`. It validates distinct master seeds,
equivalent data-generating parameters, identical scenario grids and
aligned paired comparisons. The pooled MC standard error uses both
within-seed sample variation and between-seed mean differences, with
effective sample counts for undefined recall.

### Interpretation

- **Observations are not independent across grid cells.** Within each seed,
  different scenarios reuse random streams. Only independent
  *replicate-level paired differences* are pooled across seeds.
- MC standard errors describe simulation uncertainty, not real-world
  uncertainty or multiple-testing-adjusted confidence intervals.
- The second master seed is a **replication check** of a pre-existing
  descriptive pattern. Even agreement across two seeds is not enough
  to claim generalisation to non-Gaussian or real-world time series.
- Before a scientific article, test alternative PELT penalties/costs,
  robust segmentation models, AR(1) noise, multiple changepoints,
  different detectors and held-out real data.
- GitHub Actions artifacts expire; retain final, version-pinned data
  and provenance in a permanent research archive before publication.

No numerical values from the independent-seed replication are asserted
in advance; they must be obtained from the successful workflow.
