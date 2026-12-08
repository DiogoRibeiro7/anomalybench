"""Contract and reproducibility tests for optional PELT robustness experiments."""

from __future__ import annotations

import json
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from dataexcept import DataValidationError

from anomalybench.integrations.pelt_robustness import (
    PeltRobustnessReplicate,
    _cell,
    run_pelt_robustness_study,
)


def test_paired_mean_standard_error_and_interval() -> None:
    """The interval must use differences, not independent arm variances."""
    records = (
        PeltRobustnessReplicate(0, 0.9, 0.5, -0.4, 1, 3, 5),
        PeltRobustnessReplicate(1, 0.8, 0.6, -0.2, 1, 2, 6),
    )
    cell = _cell(0.0, "mean_known_var", 12.0, records)
    assert cell.mean_clean_f1 == pytest.approx(0.85)
    assert cell.mean_contaminated_f1 == pytest.approx(0.55)
    assert cell.mean_f1_delta == pytest.approx(-0.3)
    assert cell.f1_delta_mc_se == pytest.approx(0.1)
    assert cell.f1_delta_ci95_low == pytest.approx(-1.570620473)
    assert cell.f1_delta_ci95_high == pytest.approx(0.970620473)
    assert cell.mean_injected_outliers == pytest.approx(5.5)
    assert cell.mean_detected_changepoint_count_change == pytest.approx(1.5)


def test_single_replicate_has_no_interval() -> None:
    """One observation cannot provide a sample standard error."""
    cell = _cell(
        0.6, "mean_var_unknown", 6.0,
        (PeltRobustnessReplicate(0, 1.0, 0.5, -0.5, 1, 4, 2),),
    )
    assert cell.f1_delta_mc_se is None
    assert cell.f1_delta_ci95_low is None
    assert cell.f1_delta_ci95_high is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"repetitions": 0},
        {"repetitions": True},
        {"seed": -1},
        {"seed": True},
        {"segment_length": 9},
        {"mean_shift": 0.0},
        {"mean_shift": float("nan")},
        {"autocorrelations": ()},
        {"autocorrelations": (0.0, 0.0)},
        {"autocorrelations": (-1.0,)},
        {"autocorrelations": (1.0,)},
        {"autocorrelations": (float("inf"),)},
        {"penalties": (6.0, 6.0)},
        {"penalties": (0.0,)},
        {"cost_models": ()},
        {"cost_models": ("invalid",)},
        {"cost_models": ("mean_known_var", "mean_known_var")},
        {"contamination_probability": -0.1},
        {"contamination_probability": 1.0},
        {"outlier_standard_deviation": 0},
        {"tolerance": -1},
        {"max_cells": 0},
        {"max_cells": 2},
    ],
)
def test_invalid_parameters_rejected_before_optional_import(
    kwargs: dict[str, Any],
) -> None:
    """Invalid studies fail before importing ChangePointLab or allocating data."""
    with pytest.raises(DataValidationError):
        run_pelt_robustness_study(**kwargs)


def test_real_cross_package_replay_and_common_random_numbers() -> None:
    """The paired design is deterministic and preserves true boundaries."""
    pytest.importorskip("changepoint_lab")
    options: dict[str, Any] = {
        "seed": 13,
        "repetitions": 2,
        "segment_length": 12,
        "autocorrelations": (0.0, 0.6),
        "penalties": (6.0, 12.0),
        "cost_models": ("mean_known_var", "mean_var_unknown"),
        "contamination_probability": 0.05,
    }
    first = run_pelt_robustness_study(**options)
    second = run_pelt_robustness_study(**options)
    assert first.as_dict() == second.as_dict()
    assert len(first.cells) == 8
    assert len(first.summary_rows()) == 8
    assert json.loads(json.dumps(first.as_dict(), allow_nan=False))
    for cell in first.cells:
        assert len(cell.replicates) == 2
        for replicate in cell.replicates:
            assert replicate.paired_f1_delta == pytest.approx(
                replicate.contaminated_f1 - replicate.clean_f1
            )
            assert 0.0 <= replicate.clean_f1 <= 1.0
            assert 0.0 <= replicate.contaminated_f1 <= 1.0

    # Same simulated observations and outlier masks for each cost/penalty.
    for phi in (0.0, 0.6):
        counts = {
            tuple(row.injected_outlier_count for row in cell.replicates)
            for cell in first.cells if cell.autocorrelation == phi
        }
        assert len(counts) == 1
    # Same outlier-selection streams even when AR(1) noise changes.
    counts_by_phi = {
        phi: next(
            tuple(row.injected_outlier_count for row in cell.replicates)
            for cell in first.cells if cell.autocorrelation == phi
        )
        for phi in (0.0, 0.6)
    }
    assert counts_by_phi[0.0] == counts_by_phi[0.6]


def test_zero_contamination_is_a_strict_negative_control() -> None:
    """Identical paired observations must have identical PELT results."""
    pytest.importorskip("changepoint_lab")
    result = run_pelt_robustness_study(
        repetitions=2,
        segment_length=12,
        autocorrelations=(0.0, 0.6),
        penalties=(6.0,),
        contamination_probability=0.0,
    )
    for cell in result.cells:
        assert cell.mean_f1_delta == 0.0
        assert cell.mean_injected_outliers == 0.0
        assert all(rep.paired_f1_delta == 0.0 for rep in cell.replicates)


def test_paired_grid_contract_with_stubbed_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the complete grid in ordinary CI without optional installs."""
    module = ModuleType("changepoint_lab")
    pelt_module = ModuleType("changepoint_lab.algorithms.optimization.pelt")

    module.__spec__ = ModuleSpec("changepoint_lab", loader=None)
    pelt_module.__spec__ = ModuleSpec(
        "changepoint_lab.algorithms.optimization.pelt", loader=None
    )

    class FakeCost:
        def __init__(self, sigma2: float = 1.0) -> None:
            self.sigma2 = sigma2

    class FakePELT:
        def __init__(
            self, *, cost_fn: object, penalty: float, min_seg_len: int
        ) -> None:
            self.penalty = penalty
            assert cost_fn is not None
            assert min_seg_len == 5

        def fit_predict(self, values: np.ndarray) -> Any:
            assert values.ndim == 1
            return SimpleNamespace(indices=np.array([len(values) // 2]))

    calls: list[tuple[int, float]] = []

    def generate(
        lengths: tuple[int, int], means: tuple[float, float],
        standard_deviations: tuple[float, float],
        *, autocorrelation: float, seed: int,
    ) -> Any:
        assert len(lengths) == len(means) == len(standard_deviations) == 2
        calls.append((seed, autocorrelation))
        rng = np.random.default_rng(seed)
        values = np.r_[rng.normal(size=lengths[0]), rng.normal(size=lengths[1])]
        return SimpleNamespace(
            values=values, changepoints=np.array([lengths[0]]),
        )

    def inject(
        sample: Any, *, probability: float,
        outlier_standard_deviation: float, seed: int,
    ) -> Any:
        rng = np.random.default_rng(seed)
        mask = rng.random(len(sample.values)) < probability
        values = sample.values.copy()
        values[mask] += rng.normal(0, outlier_standard_deviation, size=mask.sum())
        return SimpleNamespace(values=values, outlier_mask=mask)

    def score(
        indices: np.ndarray, reference: np.ndarray,
        *, n_samples: int, tolerance: int,
    ) -> Any:
        assert n_samples > 0
        assert tolerance >= 0
        assert len(reference) == 1
        return SimpleNamespace(f1=float(np.array_equal(indices, reference)))

    # ModuleType exposes a mutable symbol dictionary for test doubles.
    # This avoids both dynamic attribute typing warnings and B010 linting.
    module.__dict__.update(
        {
            "PELT": FakePELT,
            "simulate_gaussian_ar1_segments": generate,
            "contaminate_gaussian_sample": inject,
            "score_changepoints": score,
        }
    )
    pelt_module.__dict__.update(
        {
            "NormalMeanKnownVar": FakeCost,
            "NormalMeanVarUnknown": FakeCost,
        }
    )
    monkeypatch.setitem(sys.modules, "changepoint_lab", module)
    monkeypatch.setitem(
        sys.modules, "changepoint_lab.algorithms.optimization.pelt", pelt_module
    )
    result = run_pelt_robustness_study(
        seed=15, repetitions=3, segment_length=12, autocorrelations=(0.0, 0.6),
        penalties=(6.0, 12.0),
    )
    assert len(result.cells) == 8
    assert len(calls) == 6  # simulation done once per replicate and phi
    assert len({seed for seed, _ in calls}) == 3
    assert len(result.summary_rows()) == 8
    assert all(len(cell.replicates) == 3 for cell in result.cells)
    assert all(cell.mean_f1_delta == 0.0 for cell in result.cells)
