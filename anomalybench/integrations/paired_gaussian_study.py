"""Paired Monte Carlo study of outlier contamination and structural changes.

ChangePointLab is imported only when the experiment runs; this module does not
make it a mandatory dependency of AnomalyBench.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from dataexcept import DataValidationError

from anomalybench.integrations.changepointlab import (
    partition_anomalies_by_changepoints,
)


@dataclass(frozen=True)
class PairedReplicate:
    """One clean/contaminated comparison on identical latent observations."""

    replicate: int
    clean_changepoint_f1: float
    contaminated_changepoint_f1: float
    changepoint_f1_delta: float
    nominal_alert_rate: float
    shifted_alert_rate: float
    outlier_precision: float | None
    outlier_recall: float | None
    injected_count: int
    boundary_adjacent_alerts: int
    isolated_alerts: int
    persistent_alerts: int


@dataclass(frozen=True)
class PairedStudyResult:
    """Independent replicate records and macro Monte Carlo summaries."""

    seed: int
    config: dict[str, int | float]
    replicates: tuple[PairedReplicate, ...]
    summary: dict[str, dict[str, int | float | None]]

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-compatible study results without NumPy objects."""
        return asdict(self)


def _outlier_precision_recall(
    predicted: np.ndarray, injected: np.ndarray
) -> tuple[float | None, float | None]:
    """Compute mask-level precision/recall, marking undefined denominators."""
    if predicted.shape != injected.shape or predicted.ndim != 1:
        raise DataValidationError(
            field="mask",
            value="shape",
            message="predicted and injected masks must be matching 1-D arrays",
        )
    predicted = np.asarray(predicted, dtype=bool)
    injected = np.asarray(injected, dtype=bool)
    true_positives = int(np.count_nonzero(predicted & injected))
    n_predicted = int(np.count_nonzero(predicted))
    n_injected = int(np.count_nonzero(injected))
    precision = true_positives / n_predicted if n_predicted else None
    recall = true_positives / n_injected if n_injected else None
    return precision, recall


def _summarize(
    replicates: tuple[PairedReplicate, ...],
) -> dict[str, dict[str, int | float | None]]:
    """Calculate macro means and Monte Carlo standard errors per metric.

    None values are excluded, never replaced with zero. One available value
    yields undefined standard error (None), rather than unjustified certainty.
    """
    columns = (
        "clean_changepoint_f1",
        "contaminated_changepoint_f1",
        "changepoint_f1_delta",
        "nominal_alert_rate",
        "shifted_alert_rate",
        "outlier_precision",
        "outlier_recall",
        "injected_count",
        "boundary_adjacent_alerts",
        "isolated_alerts",
        "persistent_alerts",
    )
    result: dict[str, dict[str, int | float | None]] = {}
    for key in columns:
        values = [getattr(row, key) for row in replicates]
        array = np.asarray(
            [value for value in values if value is not None], dtype=float
        )
        result[key] = {
            "n": int(len(array)),
            "mean": float(np.mean(array)) if len(array) else None,
            "mc_standard_error": (
                float(np.std(array, ddof=1) / np.sqrt(len(array)))
                if len(array) > 1
                else None
            ),
        }
    return result


def run_paired_gaussian_study(
    *,
    repetitions: int = 20,
    seed: int = 42,
    segment_length: int = 100,
    mean_shift: float = 3.0,
    contamination_probability: float = 0.05,
    outlier_standard_deviation: float = 8.0,
    tolerance: int = 5,
) -> PairedStudyResult:
    """Evaluate two detection tasks with matched clean and contaminated series.

    A nominal Isolation Forest is fitted on independently simulated data from
    the first regime; an independent nominal calibration set fixes its 5th
    percentile score threshold. A separate PELT instance fits each paired
    observation series. Seeds derive from independent spawned streams.

    F1 compares changepoint boundaries to the same known reference. Anomaly
    precision/recall instead evaluate Bernoulli-selected injected positions;
    these are different estimands and must not be ranked against one another.
    Nominal and shifted alert rates are computed on the *clean* time series,
    illustrating whether the nominal anomaly detector responds to a shift.
    """
    if (
        isinstance(repetitions, bool)
        or not isinstance(repetitions, (int, np.integer))
        or repetitions < 1
    ):
        raise DataValidationError(
            field="repetitions", value=repetitions,
            message="repetitions must be a positive integer",
        )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise DataValidationError(
            field="seed", value=seed, message="seed must be a nonnegative integer"
        )
    if (
        isinstance(segment_length, bool)
        or not isinstance(segment_length, (int, np.integer))
        or segment_length < 10
    ):
        raise DataValidationError(
            field="segment_length", value=segment_length,
            message="segment_length must be an integer >= 10",
        )
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, (int, np.integer))
        or tolerance < 0
    ):
        raise DataValidationError(
            field="tolerance", value=tolerance,
            message="tolerance must be a nonnegative integer",
        )
    for field, value, low, high in (
        ("mean_shift", mean_shift, 0.0, None),
        ("contamination_probability", contamination_probability, 0.0, 1.0),
        ("outlier_standard_deviation", outlier_standard_deviation, 0.0, None),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or value <= low
            or (high is not None and value >= high)
        ):
            raise DataValidationError(
                field=field, value="invalid",
                message=f"{field} must be finite and greater than {low}"
                + (f" and less than {high}" if high is not None else ""),
            )

    try:
        from changepoint_lab import (
            PELT,
            contaminate_gaussian_sample,
            score_changepoints,
            simulate_gaussian_segments,
        )
        from changepoint_lab.algorithms.optimization.pelt import NormalMeanKnownVar
    except ImportError as exc:
        raise DataValidationError(
            field="changepoint_lab", value="missing",
            message="Install ChangePointLab to run the paired study",
        ) from exc

    from anomalybench.analytics.detectors.classical import IsolationForestDetector

    records: list[PairedReplicate] = []
    streams = np.random.SeedSequence(int(seed)).spawn(int(repetitions))
    for index, child in enumerate(streams):
        simulation_seed, contamination_seed, anomaly_seed, training_seed = (
            int(v) for v in child.generate_state(4, dtype=np.uint32)
        )
        baseline = simulate_gaussian_segments(
            [int(segment_length), int(segment_length)],
            [0.0, float(mean_shift)],
            [1.0, 1.0],
            seed=simulation_seed,
        )
        contaminated = contaminate_gaussian_sample(
            baseline,
            probability=float(contamination_probability),
            outlier_standard_deviation=float(outlier_standard_deviation),
            seed=contamination_seed,
        )
        def detect(values: np.ndarray) -> Any:
            """Construct a fresh PELT with the same known-variance objective."""
            return PELT(
                cost_fn=NormalMeanKnownVar(sigma2=1.0),
                penalty=10.0,
                min_seg_len=5,
            ).fit_predict(values)

        clean_changes = detect(baseline.values)
        contaminated_changes = detect(contaminated.values)
        clean_f1 = score_changepoints(
            clean_changes.indices,
            baseline.changepoints,
            n_samples=len(baseline.values),
            tolerance=int(tolerance),
        ).f1
        contaminated_f1 = score_changepoints(
            contaminated_changes.indices,
            baseline.changepoints,
            n_samples=len(baseline.values),
            tolerance=int(tolerance),
        ).f1

        # No model or threshold calibration uses any evaluation observations.
        independent_rng = np.random.default_rng(training_seed)
        training = independent_rng.normal(size=(int(segment_length), 1))
        calibration = independent_rng.normal(size=(int(segment_length), 1))
        detector = IsolationForestDetector().fit(
            training, random_state=anomaly_seed
        )
        cutoff = float(np.quantile(detector.score(calibration), 0.05))
        clean_scores = np.asarray(
            detector.score(baseline.values.reshape(-1, 1)), dtype=float
        )
        contaminated_scores = np.asarray(
            detector.score(contaminated.values.reshape(-1, 1)), dtype=float
        )
        clean_alerts = clean_scores <= cutoff
        partition = partition_anomalies_by_changepoints(
            contaminated_scores,
            contaminated_changes,
            threshold=cutoff,
            score_orientation="lower_is_more_anomalous",
            boundary_radius=2,
            min_persistent_run=3,
        )
        precision, recall = _outlier_precision_recall(
            partition.anomalous, contaminated.outlier_mask
        )
        records.append(
            PairedReplicate(
                replicate=index,
                clean_changepoint_f1=float(clean_f1),
                contaminated_changepoint_f1=float(contaminated_f1),
                changepoint_f1_delta=float(contaminated_f1 - clean_f1),
                nominal_alert_rate=float(np.mean(clean_alerts[:segment_length])),
                shifted_alert_rate=float(np.mean(clean_alerts[segment_length:])),
                outlier_precision=precision,
                outlier_recall=recall,
                injected_count=int(np.count_nonzero(contaminated.outlier_mask)),
                boundary_adjacent_alerts=int(
                    np.count_nonzero(partition.boundary_adjacent)
                ),
                isolated_alerts=int(np.count_nonzero(partition.isolated)),
                persistent_alerts=int(np.count_nonzero(partition.persistent)),
            )
        )
    config: dict[str, int | float] = {
        "repetitions": int(repetitions),
        "segment_length": int(segment_length),
        "mean_shift": float(mean_shift),
        "contamination_probability": float(contamination_probability),
        "outlier_standard_deviation": float(outlier_standard_deviation),
        "tolerance": int(tolerance),
        "nominal_score_quantile": 0.05,
        "pelt_penalty": 10.0,
    }
    rows = tuple(records)
    return PairedStudyResult(
        seed=int(seed), config=config, replicates=rows, summary=_summarize(rows)
    )
