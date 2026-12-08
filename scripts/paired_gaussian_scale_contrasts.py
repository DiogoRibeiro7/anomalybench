"""Compute matched-replicate contrasts between outlier scales.

Read the full paired Gaussian sweep JSON, not its aggregated CSV. Comparing
group means as independent estimates would discard the common-random-number
pairing across scenarios.

Usage:
    python scripts/paired_gaussian_scale_contrasts.py artifacts/paired-sweep.json \
        --output-csv artifacts/paired-scale-contrasts.csv \
        --output-markdown artifacts/report/paired_scale_contrasts.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t

METRICS = ("changepoint_f1_delta", "outlier_recall")


@dataclass(frozen=True)
class ScaleContrast:
    """Matched difference with unadjusted two-sided Student-t intervals."""

    mean_shift: float
    contamination_probability: float
    lower_scale: float
    higher_scale: float
    metric: str
    n: int
    mean_difference: float | None
    mc_standard_error: float | None
    ci_95_lower: float | None
    ci_95_upper: float | None


def _object(value: object, label: str) -> Mapping[str, object]:
    """Check that the JSON node is a string-keyed object."""
    if not isinstance(value, dict) or any(
        not isinstance(key, str) for key in value
    ):
        raise ValueError(f"{label} must be a JSON object with string keys")
    return value


def _number(value: object, label: str) -> float:
    """Reject missing, boolean, nonnumeric and nonfinite measurements."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _replicate_index(value: object) -> int:
    """Validate a nonnegative integer replicate identifier."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("replicate index must be a nonnegative integer")
    return value


def _scenario_replicates(
    scenario: Mapping[str, object], *, expected_seed: int, repetitions: int
) -> tuple[float, float, float, dict[int, Mapping[str, object]]]:
    """Validate one scenario and index its paired replicates."""
    shift = _number(scenario.get("mean_shift"), "mean_shift")
    probability = _number(
        scenario.get("contamination_probability"), "contamination_probability"
    )
    scale = _number(
        scenario.get("outlier_standard_deviation"), "outlier_standard_deviation"
    )
    if shift <= 0 or not 0 < probability < 1 or scale <= 0:
        raise ValueError("scenario coordinates must be within supported ranges")

    study = _object(scenario.get("study"), "study")
    if _replicate_index(study.get("seed")) != expected_seed:
        raise ValueError("scenario seed differs from the common sweep seed")
    config = _object(study.get("config"), "study.config")
    for key, expected in (
        ("mean_shift", shift),
        ("contamination_probability", probability),
        ("outlier_standard_deviation", scale),
    ):
        if _number(config.get(key), key) != expected:
            raise ValueError(f"{key} does not match the scenario configuration")

    source = study.get("replicates")
    if not isinstance(source, list):
        raise ValueError("study.replicates must be an array")
    result: dict[int, Mapping[str, object]] = {}
    for value in source:
        replicate = _object(value, "replicate")
        index = _replicate_index(replicate.get("replicate"))
        if index in result:
            raise ValueError(f"duplicate replicate index {index}")
        for metric in METRICS:
            measurement = replicate.get(metric)
            if measurement is None and metric == "outlier_recall":
                continue
            _number(measurement, metric)
        result[index] = replicate
    if set(result) != set(range(repetitions)):
        raise ValueError("replicate identifiers must cover 0..repetitions-1")
    return shift, probability, scale, result


def calculate_scale_contrasts(payload: Mapping[str, object]) -> list[ScaleContrast]:
    """Calculate paired high-minus-low contrasts for each scale combination.

    Replicate indices must align, and uncontaminated F1 and injected-point
    counts must agree across scales. Undefined point recall is omitted *in
    matched pairs*, never filled with zero. Monte Carlo standard errors use
    the sample standard deviation of replicate-level differences. Two-sided\n    95% Student-t intervals use replicate-level differences and require n >= 2.\n    Intervals are marginal and unadjusted for the exploratory comparisons.
    """
    seed = _replicate_index(payload.get("seed"))
    repetitions = _replicate_index(payload.get("repetitions"))
    if repetitions == 0:
        raise ValueError("repetitions must be positive")
    scenarios = payload.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("scenarios must be a nonempty array")

    groups: dict[
        tuple[float, float], dict[float, dict[int, Mapping[str, object]]]
    ] = {}
    for item in scenarios:
        shift, probability, scale, replicates = _scenario_replicates(
            _object(item, "scenario"), expected_seed=seed, repetitions=repetitions
        )
        scales = groups.setdefault((shift, probability), {})
        if scale in scales:
            raise ValueError("duplicate scenario coordinates")
        scales[scale] = replicates

    contrasts: list[ScaleContrast] = []
    for (shift, probability), scales in sorted(groups.items()):
        if len(scales) < 2:
            raise ValueError("each mean-shift/rate group requires at least two scales")
        for low, high in combinations(sorted(scales), 2):
            low_reps = scales[low]
            high_reps = scales[high]
            for index in range(repetitions):
                first, second = low_reps[index], high_reps[index]
                for invariant in ("clean_changepoint_f1", "injected_count"):
                    if _number(first.get(invariant), invariant) != _number(
                        second.get(invariant), invariant
                    ):
                        raise ValueError(
                            f"{invariant} differs across matched replicate {index}"
                        )
            for metric in METRICS:
                differences: list[float] = []
                for index in range(repetitions):
                    left = low_reps[index].get(metric)
                    right = high_reps[index].get(metric)
                    if left is None or right is None:
                        if metric != "outlier_recall":
                            raise ValueError(f"missing required metric {metric}")
                        continue
                    differences.append(
                        _number(right, metric) - _number(left, metric)
                    )
                n = len(differences)
                contrasts.append(
                    ScaleContrast(
                        mean_shift=shift,
                        contamination_probability=probability,
                        lower_scale=low,
                        higher_scale=high,
                        metric=metric,
                        n=n,
                        mean_difference=float(mean(differences)) if n else None,
                        mc_standard_error=(
                            float(stdev(differences) / math.sqrt(n))
                            if n > 1
                            else None
                        ),
                        ci_95_lower=(
                            float(
                                mean(differences)
                                - t.ppf(0.975, df=n - 1)
                                * stdev(differences) / math.sqrt(n)
                            )
                            if n > 1
                            else None
                        ),
                        ci_95_upper=(
                            float(
                                mean(differences)
                                + t.ppf(0.975, df=n - 1)
                                * stdev(differences) / math.sqrt(n)
                            )
                            if n > 1
                            else None
                        ),
                    )
                )
    return contrasts


def render_markdown(contrasts: list[ScaleContrast]) -> str:
    """Render a descriptive table of observed paired differences."""
    header = [
        "# Paired outlier-scale contrasts",
        "",
        "Each value is the mean of within-replicate (higher scale - lower scale)",
        "differences at a fixed mean shift and contamination probability.",
        "Monte Carlo standard errors use the paired differences, not",
        "independent scenario means. CI95 is a two-sided Student-t interval",\n        "over paired replicate differences, unadjusted for multiple comparisons.",
        "",
        "| Shift | Rate | Scales | Metric | n | Mean Δ | MC SE | 95% CI |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]

    def fmt(number: float | None) -> str:
        return "NA" if number is None else f"{number:.3f}"

    for item in contrasts:
        header.append(
            f"| {item.mean_shift:g} | {item.contamination_probability:g} | "
            f"{item.lower_scale:g} → {item.higher_scale:g} | "
            f"{item.metric} | {item.n} | {fmt(item.mean_difference)} | "
            f"{fmt(item.mc_standard_error)} | "
            f"[{fmt(item.ci_95_lower)}, {fmt(item.ci_95_upper)}] |"
        )
    header += [
        "",
        "Negative changepoint F1 contrast means the larger outlier scale",
        "reduces boundary recovery in this fixed PELT configuration.",
        "Recall refers to selected injected points, not to regime changes.",
        "Undefined recall is omitted only in matched pairs and never set to zero.",
        "Intervals are marginal, rely on replicate-level normal approximation,",
        "and are not corrected for nine scenario comparisons per metric.",
        "The study is exploratory; no generalisation is claimed."
        "",
    ]
    return "\n".join(header)


def main() -> None:
    """Read the recorded sweep and export paired CSV and Markdown results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_json", type=Path)
    parser.add_argument(
        "--output-csv", type=Path, default=Path("paired-scale-contrasts.csv")
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=Path("paired-scale-contrasts.md"),
    )
    args = parser.parse_args()
    raw: object = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    contrasts = calculate_scale_contrasts(_object(raw, "sweep"))
    for target in (args.output_csv, args.output_markdown):
        target.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[field.name for field in fields(ScaleContrast)]
        )
        writer.writeheader()
        writer.writerows(asdict(item) for item in contrasts)
    args.output_markdown.write_text(
        render_markdown(contrasts), encoding="utf-8"
    )
    print(f"Wrote {len(contrasts)} paired comparisons")


if __name__ == "__main__":
    main()
