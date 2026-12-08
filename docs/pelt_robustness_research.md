# PELT robustness under autocorrelated noise and point contamination

This follow-up to the [paired Gaussian sensitivity study](paired_gaussian_sensitivity_grid.md)
tests whether contamination-related changepoint F1 deterioration depends on
PELT's penalty, Gaussian segment cost, and serial dependence. It is an
**exploratory robustness experiment**, not an algorithm benchmark or proof of
external validity.

## Design

The default experiment has 12 cells:

- AR(1) autocorrelation coefficients: **0.0, 0.6**
- PELT penalty values: **6, 12, 24**
- Gaussian cost functions: **mean with known variance** (\`sigma2=1\`) and
  **mean plus variance unknown**
- 20 independent replicates per cell, with 60 samples per segment (120 total)
- One true right-exclusive mean changepoint, from mean 0 to 3
- Bernoulli-selected additive Gaussian impulses at 5% contamination
  probability and standard deviation 8, injected only into the contaminated arm

The generator uses the same marginal variance (1) at both autocorrelations.
AR(1) segments start from their stationary marginal distribution and reset at
the true boundary, so the boundary is known and unchanged by the injection.

For each replicate, the underlying independent innovations, contamination mask
and injected impulses are shared across autocorrelation settings. Both clean
and contaminated observations at a fixed autocorrelation are passed unchanged
to every cost/penalty combination. This provides common random numbers for
controlled comparisons across model configurations.

**Important:** Both fitted PELT Gaussian costs use an independent-observation
likelihood. The AR(1) experiments deliberately evaluate misspecified models,
not a correlation-aware PELT likelihood. Furthermore, the known-variance and
unknown-variance Gaussian costs have different numbers of parameters; using
the same *raw* penalty does not make their complexity penalties equivalent.
Do not interpret cell differences as an adjusted head-to-head ranking.

## Reproduce

Use Python 3.12, AnomalyBench and ChangePointLab. No new required AnomalyBench
dependency is introduced.

\`\`\`bash
poetry install
poetry run pip install git+https://github.com/DiogoRibeiro7/ChangePointLab.git@30e7e79fe59fad5759b47bc8fa748e6064063934
poetry run python scripts/pelt_robustness_study.py --seed 42 --repetitions 20 --segment-length 60 --output-prefix pelt-robustness
\`\`\`

The runner writes:

- \`pelt-robustness.json\` — full parameters, all cell summaries and replicate records
- \`pelt-robustness.csv\` — one summary row per cost, penalty and autocorrelation
- \`pelt-robustness.md\` — a descriptive table of observed paired effects

The \`PELT Robustness Research Artifacts\` GitHub workflow also runs on a
manually selected configuration, with input bounds. It triggers on a \`main\`
push only when its own workflow file changes, allowing one bounded inaugural
run after merging the PR without running on every repository change.
The workflow installs an exact ChangePointLab commit, executes cross-package
contract tests, and uploads outputs and provenance for 30 days.

## Estimands and uncertainty

The primary result is the within-replicate *contaminated minus clean*
changepoint F1, scored against the original boundary with ±5 samples of
matching tolerance. The mean paired difference, Monte Carlo standard error,
and two-sided Student-t 95% interval use the independent replicate-level
differences (not independent-arm or independent-cell SEs). Intervals are
marginal, unadjusted for 12 scenario cells and descriptive.

The experiment additionally records how many changepoints each detector
identifies before and after injection. A change in that count is **not**
necessarily a false positive; the detected boundary count and the ground-truth
boundary recovery have distinct meanings.

Zero contamination is a supported negative control and should produce exactly
zero paired change. A one-replicate run deliberately reports undefined
standard error and interval as \`null\`. No numerical result should be
presented as empirically verified before the GitHub research workflow executes.

## Subsequent research

If results indicate sensitivity to AR(1) noise or PELT cost choice, move to
independent validation seeds, more true changepoints, penalty scales adjusted
for each cost's parameter count, and correlation-aware likelihoods. Compare
against alternative algorithms only with clearly specified operating points,
and report statistical uncertainty for paired detector differences.
