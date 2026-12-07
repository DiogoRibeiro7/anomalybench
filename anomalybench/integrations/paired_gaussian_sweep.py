"""Reproducible parameter-grid sensitivity study across paired experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from math import isfinite, prod
from typing import Any

from dataexcept import DataValidationError

from anomalybench.integrations.paired_gaussian_study import (
    PairedStudyResult,
    run_paired_gaussian_study,
)


@dataclass(frozen=True)
class GaussianSweepScenario:
    """One parameter combination and its paired Monte Carlo results."""

    mean_shift: float
    contamination_probability: float
    outlier_standard_deviation: float
    study: PairedStudyResult


@dataclass(frozen=True)
class GaussianSweepResult:
    """Ordered scenario grid, including all underlying replicate records."""

    seed: int
    repetitions: int
    segment_length: int
    tolerance: int
    scenarios: tuple[GaussianSweepScenario, ...]

    def as_dict(self) -> dict[str, Any]:
        """Convert nested immutable records into a JSON-compatible dictionary."""
        return asdict(self)

    def summary_rows(self) -> list[dict[str, int | float | None]]:
        """Flatten scenario-level summaries for tables and CSV export."""
        rows: list[dict[str, int | float | None]] = []
        for scenario in self.scenarios:
            row: dict[str, int | float | None] = {
                "mean_shift": scenario.mean_shift,
                "contamination_probability": scenario.contamination_probability,
                "outlier_standard_deviation": scenario.outlier_standard_deviation,
            }
            for metric, statistics in scenario.study.summary.items():
                row[f"{metric}_mean"] = statistics["mean"]
                row[f"{metric}_mc_se"] = statistics["mc_standard_error"]
                row[f"{metric}_n"] = statistics["n"]
            rows.append(row)
        return rows


def _validate_axis(
    name: str,
    values: tuple[float, ...],
    *,
    upper: float | None = None,
) -> tuple[float, ...]:
    """Validate a positive, finite, duplicate-free parameter axis."""
    if not values:
        raise DataValidationError(
            field=name, value="empty", message=f"{name} cannot be empty"
        )
    converted: list[float] = []
    for value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0.0
            or (upper is not None and value >= upper)
        ):
            raise DataValidationError(
                field=name, value="invalid",
                message=f"{name} must contain finite values greater than zero"
                + (f" and below {upper}" if upper is not None else ""),
            )
        converted.append(float(value))
    if len(set(converted)) != len(converted):
        raise DataValidationError(
            field=name, value="duplicate", message=f"{name} must be unique"
        )
    return tuple(converted)


def run_paired_gaussian_sweep(
    *,
    mean_shifts: tuple[float, ...] = (1.0, 2.0, 4.0),
    contamination_probabilities: tuple[float, ...] = (0.01, 0.05, 0.1),
    outlier_standard_deviations: tuple[float, ...] = (4.0, 8.0),
    repetitions: int = 20,
    seed: int = 42,
    segment_length: int = 100,
    tolerance: int = 5,
    max_scenarios: int = 100,
) -> GaussianSweepResult:
    """Evaluate an explicitly bounded full factorial sensitivity grid.

    The same ``seed`` is used for every parameter combination. Under the
    paired-study implementation, this makes the baseline Gaussian draws,
    training draws and contamination random streams common across scenarios.
    Thus scenario contrasts can use common random numbers, but no claim is
    made that the numerical means are independent across grid cells.

    All results preserve the original study's distinct anomaly-score and
    structural-boundary estimands. The function does not infer optimal detector
    settings or adjust for multiple comparisons.
    """
    shifts = _validate_axis("mean_shifts", tuple(mean_shifts))
    probabilities = _validate_axis(
        "contamination_probabilities",
        tuple(contamination_probabilities),
        upper=1.0,
    )
    scales = _validate_axis(
        "outlier_standard_deviations", tuple(outlier_standard_deviations)
    )
    if (
        isinstance(max_scenarios, bool)
        or not isinstance(max_scenarios, int)
        or max_scenarios < 1
    ):
        raise DataValidationError(
            field="max_scenarios",
            value=max_scenarios,
            message="max_scenarios must be a positive integer",
        )
    count = prod((len(shifts), len(probabilities), len(scales)))
    if count > max_scenarios:
        raise DataValidationError(
            field="grid",
            value=count,
            message=f"grid has {count} scenarios, exceeding max_scenarios",
        )

    # Validate common run controls before executing any expensive scenario.
    for field, value, minimum in (
        ("repetitions", repetitions, 1),
        ("segment_length", segment_length, 10),
        ("max_scenarios", max_scenarios, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise DataValidationError(
                field=field, value=value,
                message=f"{field} must be an integer >= {minimum}",
            )
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
        or isinstance(tolerance, bool)
        or not isinstance(tolerance, int)
        or tolerance < 0
    ):
        raise DataValidationError(
            field="seed_or_tolerance", value="invalid",
            message="seed and tolerance must be nonnegative integers",
        )

    scenarios: list[GaussianSweepScenario] = []
    for shift, probability, scale in product(shifts, probabilities, scales):
        study = run_paired_gaussian_study(
            repetitions=repetitions,
            seed=seed,
            segment_length=segment_length,
            mean_shift=shift,
            contamination_probability=probability,
            outlier_standard_deviation=scale,
            tolerance=tolerance,
        )
        scenarios.append(
            GaussianSweepScenario(
                mean_shift=shift,
                contamination_probability=probability,
                outlier_standard_deviation=scale,
                study=study,
            )
        )
    return GaussianSweepResult(
        seed=seed,
        repetitions=repetitions,
        segment_length=segment_length,
        tolerance=tolerance,
        scenarios=tuple(scenarios),
    )
