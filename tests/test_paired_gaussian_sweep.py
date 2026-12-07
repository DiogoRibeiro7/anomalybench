"""Tests for the reproducible paired Gaussian parameter sweep."""

from __future__ import annotations

import json

import pytest
from dataexcept import DataValidationError

from anomalybench.integrations import paired_gaussian_sweep as sweep
from anomalybench.integrations.paired_gaussian_study import PairedStudyResult


def test_full_factorial_order_and_shared_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, int | float]] = []

    def fake_study(**kwargs: int | float) -> PairedStudyResult:
        calls.append(kwargs)
        return PairedStudyResult(
            seed=int(kwargs["seed"]),
            config=kwargs,
            replicates=(),
            summary={
                "changepoint_f1_delta": {
                    "n": 3,
                    "mean": -0.25,
                    "mc_standard_error": 0.05,
                },
                "outlier_recall": {
                    "n": 0,
                    "mean": None,
                    "mc_standard_error": None,
                },
            },
        )

    monkeypatch.setattr(sweep, "run_paired_gaussian_study", fake_study)
    result = sweep.run_paired_gaussian_sweep(
        mean_shifts=(1.0, 3.0),
        contamination_probabilities=(0.01, 0.1),
        outlier_standard_deviations=(5.0, 10.0),
        repetitions=3,
        seed=17,
        segment_length=20,
    )
    assert len(result.scenarios) == 8
    assert len(calls) == 8
    assert all(call["seed"] == 17 for call in calls)
    assert all(call["repetitions"] == 3 for call in calls)
    assert [
        (s.mean_shift, s.contamination_probability, s.outlier_standard_deviation)
        for s in result.scenarios
    ] == [
        (a, b, c)
        for a in (1.0, 3.0)
        for b in (0.01, 0.1)
        for c in (5.0, 10.0)
    ]
    rows = result.summary_rows()
    assert rows[0]["changepoint_f1_delta_mean"] == -0.25
    assert rows[0]["outlier_recall_mean"] is None
    assert rows[0]["outlier_recall_n"] == 0
    assert json.loads(json.dumps(result.as_dict()))["seed"] == 17


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mean_shifts": ()},
        {"mean_shifts": (1.0, 1.0)},
        {"mean_shifts": (float("nan"),)},
        {"contamination_probabilities": (0.0,)},
        {"contamination_probabilities": (1.0,)},
        {"contamination_probabilities": (0.1, 0.1)},
        {"outlier_standard_deviations": (-2.0,)},
        {"outlier_standard_deviations": (True,)},
        {"repetitions": 0},
        {"seed": -2},
        {"segment_length": 5},
        {"tolerance": -1},
        {"max_scenarios": 0},
        {"max_scenarios": True},
        {"mean_shifts": (1.0, 2.0), "max_scenarios": 1},
    ],
)
def test_invalid_grid_rejected(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(DataValidationError):
        sweep.run_paired_gaussian_sweep(**kwargs)  # type: ignore[arg-type]


def test_optional_real_sweep_replay() -> None:
    pytest.importorskip("changepoint_lab")
    first = sweep.run_paired_gaussian_sweep(
        mean_shifts=(1.0, 2.0),
        contamination_probabilities=(0.05,),
        outlier_standard_deviations=(4.0,),
        repetitions=1,
        segment_length=20,
        seed=7,
    )
    second = sweep.run_paired_gaussian_sweep(
        mean_shifts=(1.0, 2.0),
        contamination_probabilities=(0.05,),
        outlier_standard_deviations=(4.0,),
        repetitions=1,
        segment_length=20,
        seed=7,
    )
    assert first.as_dict() == second.as_dict()
    assert len(first.summary_rows()) == 2
