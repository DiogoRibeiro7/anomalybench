"""Pool matched scale contrasts from independently seeded Gaussian sweeps.

Inputs are the complete paired-sweep.json files from distinct GitHub Actions
runs, not the scenario-summary CSVs. Within each seed, common random numbers
are respected by the existing paired contrast estimator. Across independent
seeds, per-contrast means and sample variances can be pooled by replicate
count without treating correlated *grid cells* as independent replicates.

Usage:
    python -m scripts.pool_paired_gaussian_replications first/paired-sweep.json \
        second/paired-sweep.json --output-prefix combined
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from scripts.paired_gaussian_scale_contrasts import (
    ScaleContrast,
    calculate_scale_contrasts,
)

type ContrastKey = tuple[float, float, float, float, str]


@dataclass(frozen=True)
class PooledContrast:
    """One scale contrast pooled across distinct independent master seeds."""

    mean_shift: float
    contamination_probability: float
    lower_scale: float
    higher_scale: float
    metric: str
    runs_total: int
    runs_with_data: int
    n: int
    mean_difference: float | None
    mc_standard_error: float | None
    seed_mean_range: float | None


def _integer(value: object, label: str, *, minimum: int = 0) -> int:
    """Read an integer without accepting booleans or fractional values."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def _record(value: object, label: str) -> Mapping[str, object]:
    """Require a string-keyed JSON object."""
    if not isinstance(value, dict) or any(
        not isinstance(key, str) for key in value
    ):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _contrast_key(item: ScaleContrast) -> ContrastKey:
    """Identify a contrast without relying on list or grid order."""
    return (
        item.mean_shift,
        item.contamination_probability,
        item.lower_scale,
        item.higher_scale,
        item.metric,
    )


def _signature(payload: Mapping[str, object]) -> tuple[object, ...]:
    """Describe the experiment design independently of its master seed."""
    repetitions = _integer(payload.get("repetitions"), "repetitions", minimum=1)
    segment_length = _integer(
        payload.get("segment_length"), "segment_length", minimum=10
    )
    tolerance = _integer(payload.get("tolerance"), "tolerance")
    source = payload.get("scenarios")
    if not isinstance(source, list) or not source:
        raise ValueError("scenarios must be a nonempty array")
    configs: list[tuple[float, float, float, str]] = []
    for value in source:
        scenario = _record(value, "scenario")
        study = _record(scenario.get("study"), "study")
        config = _record(study.get("config"), "study.config")
        # A sorted JSON encoding preserves every measured model parameter,
        # including the common penalty and score calibration quantile.
        serialized = json.dumps(config, sort_keys=True, allow_nan=False)
        coords: list[float] = []
        for field in (
            "mean_shift",
            "contamination_probability",
            "outlier_standard_deviation",
        ):
            item = scenario.get(field)
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"scenario.{field} must be numerical")
            coord = float(item)
            if not math.isfinite(coord):
                raise ValueError(f"scenario.{field} must be finite")
            coords.append(coord)
        configs.append((*coords, serialized))
    return repetitions, segment_length, tolerance, tuple(sorted(configs))


def _pool_one(
    items: Sequence[ScaleContrast], *, runs_total: int
) -> PooledContrast:
    """Combine independent replicate-group estimates using pooled sample SS.

    For each run, the paired-sample standard deviation is SE * sqrt(n).
    Between-group variation is added explicitly, avoiding the incorrect
    combination sqrt(SE_1**2 + SE_2**2) for a pooled estimate.
    """
    template = items[0]
    observed: list[tuple[int, float, float]] = []
    for item in items:
        if _contrast_key(item) != _contrast_key(template):
            raise ValueError("attempted to pool different contrasts")
        n = _integer(item.n, "effective sample count")
        m, se = item.mean_difference, item.mc_standard_error
        if n == 0:
            if m is not None or se is not None:
                raise ValueError("empty contrast cannot have a mean or SE")
            continue
        if m is None or not math.isfinite(m):
            raise ValueError("nonempty contrast requires a finite mean")
        if n == 1:
            if se is not None:
                raise ValueError("one observation must have undefined SE")
            within_ss = 0.0
        else:
            if se is None or not math.isfinite(se) or se < 0:
                raise ValueError("n > 1 requires a finite nonnegative SE")
            within_ss = (n - 1) * n * se * se
        observed.append((n, m, within_ss))

    count = sum(n for n, _, _ in observed)
    combined_mean = (
        sum(n * m for n, m, _ in observed) / count if count else None
    )
    if count > 1 and combined_mean is not None:
        total_ss = sum(
            within_ss + n * (m - combined_mean) ** 2
            for n, m, within_ss in observed
        )
        combined_se = math.sqrt(total_ss / ((count - 1) * count))
    else:
        combined_se = None
    means = [m for _, m, _ in observed]
    spread = max(means) - min(means) if len(means) > 1 else None
    return PooledContrast(
        mean_shift=template.mean_shift,
        contamination_probability=template.contamination_probability,
        lower_scale=template.lower_scale,
        higher_scale=template.higher_scale,
        metric=template.metric,
        runs_total=runs_total,
        runs_with_data=len(observed),
        n=count,
        mean_difference=combined_mean,
        mc_standard_error=combined_se,
        seed_mean_range=spread,
    )


def pool_independent_sweeps(
    payloads: Sequence[Mapping[str, object]],
) -> tuple[PooledContrast, ...]:
    """Pool a matched contrast grid across at least two unique master seeds.

    Values are independent by *replicate*, not by scenario cell. A metric
    undefined for one replicate stays excluded from its effective sample count.
    The method supplies descriptive Monte Carlo uncertainty only, without
    multiple-comparison adjustment or significance claims.
    """
    if len(payloads) < 2:
        raise ValueError("at least two independent sweeps are required")
    seeds = [_integer(payload.get("seed"), "seed") for payload in payloads]
    if len(set(seeds)) != len(seeds):
        raise ValueError("all master seeds must be distinct")
    signature = _signature(payloads[0])
    results: list[dict[ContrastKey, ScaleContrast]] = []
    for payload in payloads:
        if _signature(payload) != signature:
            raise ValueError("sweeps must have identical parameter grids and settings")
        contrasts = calculate_scale_contrasts(payload)
        mapped = {_contrast_key(item): item for item in contrasts}
        if len(mapped) != len(contrasts):
            raise ValueError("duplicate contrast keys")
        results.append(mapped)
    expected = set(results[0])
    if not expected or any(set(run) != expected for run in results[1:]):
        raise ValueError("sweeps contain different or empty contrast grids")
    return tuple(
        _pool_one([run[key] for run in results], runs_total=len(results))
        for key in sorted(expected)
    )


def render_markdown(
    rows: Sequence[PooledContrast], seeds: Sequence[int]
) -> str:
    """Generate an exploratory report with explicit effective sample counts."""
    lines = [
        "# Independent-seed paired Gaussian replication",
        "",
        f"Master seeds: {', '.join(str(seed) for seed in seeds)}.",
        "Mean differences are higher-minus-lower outlier-scale effects",
        "computed within paired replicates, then pooled across independent",
        "master seeds. Monte Carlo SEs are not confidence intervals and",
        "grid cells remain correlated within each master seed.",
        "",
        "| Shift | Rate | Scales | Metric | n | Mean Δ | MC SE | Seed spread |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]

    def fmt(value: float | None) -> str:
        return "NA" if value is None else f"{value:.3f}"

    for item in rows:
        lines.append(
            f"| {item.mean_shift:g} | {item.contamination_probability:g} | "
            f"{item.lower_scale:g} → {item.higher_scale:g} | {item.metric} | "
            f"{item.n} | {fmt(item.mean_difference)} | "
            f"{fmt(item.mc_standard_error)} | {fmt(item.seed_mean_range)} |"
        )
    lines += [
        "",
        "An undefined injected-outlier recall contributes no observations;",
        "it is not replaced by zero. The seed spread is the range of",
        "run-specific means, not an uncertainty interval.",
        "",
        "These results use simulated Gaussian segments and one fixed model",
        "configuration. No generalisation, causal interpretation, or",
        "multiple-testing-corrected significance claim is made.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Load complete sweep JSON files and write pooled CSV and Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", nargs="+", type=Path)
    parser.add_argument(
        "--output-prefix", type=Path, default=Path("replication-contrasts")
    )
    args = parser.parse_args()
    payloads = [
        _record(json.loads(path.read_text(encoding="utf-8")), str(path))
        for path in args.sweeps
    ]
    results = pool_independent_sweeps(payloads)
    prefix: Path = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with prefix.with_suffix(".csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(PooledContrast)]
        )
        writer.writeheader()
        writer.writerows(asdict(item) for item in results)
    prefix.with_suffix(".md").write_text(
        render_markdown(
            results, [_integer(payload.get("seed"), "seed") for payload in payloads]
        ),
        encoding="utf-8",
    )
    print(f"Recorded {len(results)} contrasts from {len(payloads)} master seeds")


if __name__ == "__main__":
    main()
