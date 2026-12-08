"""Paired PELT robustness under Gaussian AR(1) noise and point contamination.

This optional research integration imports ChangePointLab only on execution.
The two Gaussian costs are evaluated separately; penalty parameters are raw
objective units and must not be interpreted as identically calibrated models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from typing import Any, Literal

import numpy as np
from dataexcept import DataValidationError
from scipy.stats import t

CostModel = Literal["mean_known_var", "mean_var_unknown"]


@dataclass(frozen=True)
class PeltRobustnessReplicate:
    """One clean-versus-contaminated pair at fixed simulation parameters."""

    replicate: int
    clean_f1: float
    contaminated_f1: float
    paired_f1_delta: float
    clean_changepoint_count: int
    contaminated_changepoint_count: int
    injected_outlier_count: int


@dataclass(frozen=True)
class PeltRobustnessCell:
    """One objective, penalty and AR(1) scenario with paired replicates."""

    autocorrelation: float
    cost_model: CostModel
    penalty: float
    replicates: tuple[PeltRobustnessReplicate, ...]
    mean_clean_f1: float
    mean_contaminated_f1: float
    mean_f1_delta: float
    f1_delta_mc_se: float | None
    f1_delta_ci95_low: float | None
    f1_delta_ci95_high: float | None
    mean_injected_outliers: float
    mean_detected_changepoint_count_change: float


@dataclass(frozen=True)
class PeltRobustnessResult:
    """A complete, JSON-serializable factorial experiment."""

    seed: int
    config: dict[str, int | float | list[float] | list[str]]
    cells: tuple[PeltRobustnessCell, ...]

    def as_dict(self) -> dict[str, Any]:
        """Export all replicates and settings without NumPy scalar objects."""
        return asdict(self)

    def summary_rows(self) -> list[dict[str, int | float | str | None]]:
        """Flatten scenario statistics without dropping undefined intervals."""
        rows: list[dict[str, int | float | str | None]] = []
        for cell in self.cells:
            record = asdict(cell)
            record.pop("replicates")
            record["n"] = len(cell.replicates)
            rows.append(record)
        return rows


def _axis(
    name: str,
    values: tuple[float, ...],
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = False,
) -> tuple[float, ...]:
    """Check a finite, nonempty, duplicate-free numeric scenario axis."""
    if not values:
        raise DataValidationError(
            field=name, value="empty", message=f"{name} cannot be empty"
        )
    valid: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise DataValidationError(
                field=name, value="invalid", message=f"{name} must be finite numbers"
            )
        value_float = float(value)
        if (
            not isfinite(value_float)
            or (minimum is not None and value_float < minimum)
            or (
                minimum is not None
                and value_float == minimum
                and not minimum_inclusive
            )
            or (maximum is not None and value_float >= maximum)
        ):
            raise DataValidationError(
                field=name, value="invalid", message=f"{name} has a value out of range"
            )
        valid.append(value_float)
    if len(set(valid)) != len(valid):
        raise DataValidationError(
            field=name, value="duplicate", message=f"{name} must be unique"
        )
    return tuple(valid)


def _integer(name: str, value: int, minimum: int) -> int:
    """Validate an integer without accepting booleans as integers."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise DataValidationError(
            field=name,
            value="invalid",
            message=f"{name} must be an integer >= {minimum}",
        )
    return int(value)


def _cell(
    autocorrelation: float,
    cost_model: CostModel,
    penalty: float,
    replicates: tuple[PeltRobustnessReplicate, ...],
) -> PeltRobustnessCell:
    """Summarize paired F1 changes with unadjusted t intervals."""
    clean = np.asarray([item.clean_f1 for item in replicates], dtype=float)
    contaminated = np.asarray(
        [item.contaminated_f1 for item in replicates], dtype=float
    )
    differences = np.asarray(
        [item.paired_f1_delta for item in replicates], dtype=float
    )
    n = len(replicates)
    se = float(np.std(differences, ddof=1) / sqrt(n)) if n > 1 else None
    avg = float(np.mean(differences))
    margin = float(t.ppf(0.975, df=n - 1) * se) if se is not None else None
    return PeltRobustnessCell(
        autocorrelation=autocorrelation,
        cost_model=cost_model,
        penalty=penalty,
        replicates=replicates,
        mean_clean_f1=float(np.mean(clean)),
        mean_contaminated_f1=float(np.mean(contaminated)),
        mean_f1_delta=avg,
        f1_delta_mc_se=se,
        f1_delta_ci95_low=avg - margin if margin is not None else None,
        f1_delta_ci95_high=avg + margin if margin is not None else None,
        mean_injected_outliers=float(
            np.mean([item.injected_outlier_count for item in replicates])
        ),
        mean_detected_changepoint_count_change=float(
            np.mean(
                [
                    item.contaminated_changepoint_count - item.clean_changepoint_count
                    for item in replicates
                ]
            )
        ),
    )


def run_pelt_robustness_study(
    *,
    repetitions: int = 20,
    seed: int = 42,
    segment_length: int = 60,
    mean_shift: float = 3.0,
    autocorrelations: tuple[float, ...] = (0.0, 0.6),
    penalties: tuple[float, ...] = (6.0, 12.0, 24.0),
    cost_models: tuple[CostModel, ...] = ("mean_known_var", "mean_var_unknown"),
    contamination_probability: float = 0.05,
    outlier_standard_deviation: float = 8.0,
    tolerance: int = 5,
    max_cells: int = 36,
) -> PeltRobustnessResult:
    """Study how penalty, Gaussian cost and autocorrelation affect PELT.

    Independent replicate streams generate the same baseline white-noise
    innovations across AR(1) coefficients and the same outlier selection and
    impulse draws. Within each replicate/coefficient, clean and contaminated
    observations are identical across cost/penalty settings. A two-sided
    95% Student-t interval for paired differences is reported only for n >= 2.
    No multiple-comparison adjustment or model selection is performed.

    The PELT Gaussian costs treat observations as independent even when the
    data have AR(1) serial correlation: phi > 0 tests misspecification, not a
    correctly specified correlated-likelihood model. One true changepoint is
    preserved when independent additive impulses are injected.
    """
    repetitions = _integer("repetitions", repetitions, 1)
    seed = _integer("seed", seed, 0)
    segment_length = _integer("segment_length", segment_length, 10)
    tolerance = _integer("tolerance", tolerance, 0)
    max_cells = _integer("max_cells", max_cells, 1)
    shifts = _axis("mean_shift", (mean_shift,), minimum=0.0)
    rates = _axis(
        "contamination_probability",
        (contamination_probability,),
        minimum=0.0,
        maximum=1.0,
        minimum_inclusive=True,
    )
    scales = _axis(
        "outlier_standard_deviation", (outlier_standard_deviation,),
        minimum=0.0,
    )
    # Reverse the lower-bound convention to permit negative phi while
    # retaining a stationary AR(1) process (abs(phi) < 1).
    coefficients = _axis(
        "autocorrelations", autocorrelations, minimum=-1.0, maximum=1.0
    )
    penalty_axis = _axis("penalties", penalties, minimum=0.0)
    valid_cost_models = {"mean_known_var", "mean_var_unknown"}
    if (
        not cost_models
        or len(set(cost_models)) != len(cost_models)
        or any(model not in valid_cost_models for model in cost_models)
    ):
        raise DataValidationError(
            field="cost_models", value="invalid",
            message="cost_models must be distinct supported Gaussian cost names",
        )
    cells = len(coefficients) * len(penalty_axis) * len(cost_models)
    if cells > max_cells:
        raise DataValidationError(
            field="max_cells", value=cells,
            message=f"study contains {cells} cells, exceeding max_cells",
        )

    try:
        from changepoint_lab import (
            PELT,
            contaminate_gaussian_sample,
            score_changepoints,
            simulate_gaussian_ar1_segments,
        )
        from changepoint_lab.algorithms.optimization.pelt import (
            NormalMeanKnownVar,
            NormalMeanVarUnknown,
        )
    except ImportError as exc:
        raise DataValidationError(
            field="changepoint_lab", value="missing",
            message="Install ChangePointLab to run this research study",
        ) from exc

    def detect(values: np.ndarray, *, model: CostModel, penalty: float) -> Any:
        """Use fresh PELT estimators and costs for each comparison arm."""
        cost = (
            NormalMeanKnownVar(sigma2=1.0)
            if model == "mean_known_var"
            else NormalMeanVarUnknown()
        )
        return PELT(
            cost_fn=cost, penalty=penalty, min_seg_len=5
        ).fit_predict(values)

    grouped: dict[
        tuple[float, CostModel, float], list[PeltRobustnessReplicate]
    ] = {
        (phi, model, penalty): []
        for phi in coefficients
        for model in cost_models
        for penalty in penalty_axis
    }
    streams = np.random.SeedSequence(seed).spawn(repetitions)
    for replicate_index, stream in enumerate(streams):
        simulation_seed, contamination_seed = (
            int(value) for value in stream.generate_state(2, dtype=np.uint32)
        )
        for phi in coefficients:
            clean = simulate_gaussian_ar1_segments(
                (segment_length, segment_length),
                (0.0, shifts[0]),
                (1.0, 1.0),
                autocorrelation=phi,
                seed=simulation_seed,
            )
            noisy = contaminate_gaussian_sample(
                clean, probability=rates[0],
                outlier_standard_deviation=scales[0], seed=contamination_seed,
            )
            for model in cost_models:
                for penalty in penalty_axis:
                    clean_result = detect(
                        clean.values, model=model, penalty=penalty
                    )
                    noisy_result = detect(
                        noisy.values, model=model, penalty=penalty
                    )
                    n_samples = len(clean.values)
                    clean_f1 = float(
                        score_changepoints(
                            clean_result.indices, clean.changepoints,
                            n_samples=n_samples, tolerance=tolerance,
                        ).f1
                    )
                    noisy_f1 = float(
                        score_changepoints(
                            noisy_result.indices, clean.changepoints,
                            n_samples=n_samples, tolerance=tolerance,
                        ).f1
                    )
                    grouped[(phi, model, penalty)].append(
                        PeltRobustnessReplicate(
                            replicate=replicate_index,
                            clean_f1=clean_f1,
                            contaminated_f1=noisy_f1,
                            paired_f1_delta=noisy_f1 - clean_f1,
                            clean_changepoint_count=len(clean_result.indices),
                            contaminated_changepoint_count=len(noisy_result.indices),
                            injected_outlier_count=int(
                                np.count_nonzero(noisy.outlier_mask)
                            ),
                        )
                    )
    return PeltRobustnessResult(
        seed=seed,
        config={
            "repetitions": repetitions,
            "segment_length": segment_length,
            "mean_shift": shifts[0],
            "autocorrelations": list(coefficients),
            "penalties": list(penalty_axis),
            "cost_models": [str(model) for model in cost_models],
            "contamination_probability": rates[0],
            "outlier_standard_deviation": scales[0],
            "tolerance": tolerance,
            "min_seg_len": 5,
            "max_cells": max_cells,
        },
        cells=tuple(
            _cell(phi, model, penalty, tuple(grouped[(phi, model, penalty)]))
            for phi in coefficients
            for model in cost_models
            for penalty in penalty_axis
        ),
    )
