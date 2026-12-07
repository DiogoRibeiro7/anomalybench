"""Unit and optional smoke checks for the paired Gaussian experiment."""

from __future__ import annotations

import json

import numpy as np
import pytest
from dataexcept import DataValidationError

from anomalybench.integrations.paired_gaussian_study import (
    PairedReplicate,
    PairedStudyResult,
    _outlier_precision_recall,
    _summarize,
    run_paired_gaussian_study,
)


def test_mask_precision_recall_and_undefined_denominators() -> None:
    predicted = np.array([True, False, True, False])
    injected = np.array([True, True, False, False])
    assert _outlier_precision_recall(predicted, injected) == (0.5, 0.5)
    assert _outlier_precision_recall(
        np.zeros(3, dtype=bool), np.zeros(3, dtype=bool)
    ) == (None, None)
    assert _outlier_precision_recall(
        np.zeros(3, dtype=bool), np.array([True, False, False])
    ) == (None, 0.0)


def test_summary_uses_sample_error_and_excludes_undefined() -> None:
    def row(index: int, delta: float, recall: float | None) -> PairedReplicate:
        return PairedReplicate(
            replicate=index,
            clean_changepoint_f1=1.0,
            contaminated_changepoint_f1=1.0 + delta,
            changepoint_f1_delta=delta,
            nominal_alert_rate=0.1,
            shifted_alert_rate=0.4,
            outlier_precision=None,
            outlier_recall=recall,
            injected_count=2,
            boundary_adjacent_alerts=1,
            isolated_alerts=2,
            persistent_alerts=3,
        )

    summary = _summarize((row(0, -0.5, 0.25), row(1, -0.1, None)))
    assert summary["changepoint_f1_delta"]["mean"] == pytest.approx(-0.3)
    assert summary["changepoint_f1_delta"]["mc_standard_error"] == pytest.approx(
        0.2
    )
    assert summary["outlier_recall"]["n"] == 1
    assert summary["outlier_recall"]["mean"] == 0.25
    assert summary["outlier_recall"]["mc_standard_error"] is None
    assert summary["outlier_precision"]["mean"] is None


def test_output_serializes_without_numpy() -> None:
    result = PairedStudyResult(seed=42, config={}, replicates=(), summary={})
    assert json.loads(json.dumps(result.as_dict()))["seed"] == 42


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repetitions": 0},
        {"repetitions": True},
        {"seed": -2},
        {"seed": True},
        {"segment_length": 9},
        {"mean_shift": 0.0},
        {"mean_shift": float("nan")},
        {"contamination_probability": 0.0},
        {"contamination_probability": 1.0},
        {"contamination_probability": float("nan")},
        {"outlier_standard_deviation": 0},
        {"tolerance": -1},
    ],
)
def test_invalid_config_rejected_before_optional_import(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(DataValidationError):
        run_paired_gaussian_study(**kwargs)  # type: ignore[arg-type]


def test_real_cross_package_smoke_and_replay() -> None:
    pytest.importorskip("changepoint_lab")
    # Keep the optional integration run small enough for routine CI.
    first = run_paired_gaussian_study(repetitions=2, seed=13, segment_length=20)
    second = run_paired_gaussian_study(repetitions=2, seed=13, segment_length=20)
    assert first.as_dict() == second.as_dict()
    assert len(first.replicates) == 2
    for replicate in first.replicates:
        assert 0.0 <= replicate.clean_changepoint_f1 <= 1.0
        assert 0.0 <= replicate.contaminated_changepoint_f1 <= 1.0
        assert 0.0 <= replicate.nominal_alert_rate <= 1.0
        assert 0.0 <= replicate.shifted_alert_rate <= 1.0
