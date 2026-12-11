"""Scientific and CLI tests for pooling independent Gaussian study seeds."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.paired_gaussian_scale_contrasts import ScaleContrast
from scripts.pool_paired_gaussian_replications import (
    _pool_one,
    main,
    pool_independent_sweeps,
    render_markdown,
)


def _contrast(
    *,
    n: int, average: float | None, se: float | None
) -> ScaleContrast:
    """Construct an observation-group summary for direct pooling tests."""
    return ScaleContrast(
        mean_shift=2.0,
        contamination_probability=0.05,
        lower_scale=4.0,
        higher_scale=8.0,
        metric="changepoint_f1_delta",
        n=n,
        mean_difference=average,
        mc_standard_error=se,
    )


def test_pooled_variance_matches_raw_paired_differences() -> None:
    # Underlying matched differences: -0.1, -0.3, -0.2, -0.4.
    result = _pool_one(
        [
            _contrast(n=2, average=-0.2, se=0.1),
            _contrast(n=2, average=-0.3, se=0.1),
        ],
        runs_total=2,
    )
    assert result.n == 4
    assert result.mean_difference == pytest.approx(-0.25)
    assert result.mc_standard_error == pytest.approx(0.06454972243679027)
    assert result.seed_mean_range == pytest.approx(0.1)


def test_pooled_undefined_groups_and_empty_metric() -> None:
    summary = _pool_one(
        [_contrast(n=0, average=None, se=None), _contrast(n=1, average=-0.5, se=None)],
        runs_total=2,
    )
    assert summary.n == 1
    assert summary.runs_with_data == 1
    assert summary.mean_difference == -0.5
    assert summary.mc_standard_error is None
    no_data = _pool_one(
        [_contrast(n=0, average=None, se=None), _contrast(n=0, average=None, se=None)],
        runs_total=2,
    )
    assert no_data.mean_difference is None
    assert no_data.n == 0


@pytest.mark.parametrize(
    "first,second",
    [
        (_contrast(n=1, average=1.0, se=0.1), _contrast(n=0, average=None, se=None)),
        (_contrast(n=2, average=-0.1, se=None), _contrast(n=0, average=None, se=None)),
        (_contrast(n=0, average=0.0, se=None), _contrast(n=0, average=None, se=None)),
    ],
)
def test_invalid_sufficient_statistics_rejected(
    first: ScaleContrast, second: ScaleContrast
) -> None:
    with pytest.raises(ValueError):
        _pool_one([first, second], runs_total=2)


def _payload(seed: int, *, shift: float = 2.0) -> dict[str, Any]:
    """Build two-scale simulated records with paired replicate IDs."""
    scenarios: list[dict[str, Any]] = []
    for scale, deltas in ((4.0, (-0.1, -0.2)), (8.0, (-0.3, -0.5))):
        scenarios.append(
            {
                "mean_shift": shift,
                "contamination_probability": 0.05,
                "outlier_standard_deviation": scale,
                "study": {
                    "seed": seed,
                    "config": {
                        "repetitions": 2,
                        "segment_length": 100,
                        "mean_shift": shift,
                        "contamination_probability": 0.05,
                        "outlier_standard_deviation": scale,
                        "tolerance": 5,
                        "nominal_score_quantile": 0.05,
                        "pelt_penalty": 10.0,
                    },
                    "replicates": [
                        {
                            "replicate": i,
                            "clean_changepoint_f1": 1.0,
                            "injected_count": 2 + i,
                            "changepoint_f1_delta": deltas[i],
                            "outlier_recall": (0.25 + 0.2 * i)
                            if scale == 4.0
                            else (0.35 + 0.2 * i),
                        }
                        for i in range(2)
                    ],
                },
            }
        )
    return {
        "seed": seed,
        "repetitions": 2,
        "segment_length": 100,
        "tolerance": 5,
        "scenarios": scenarios,
    }


def test_two_independent_runs_pool_and_serialize(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    first = _payload(42)
    second = _payload(20261208)
    values = pool_independent_sweeps([first, second])
    assert len(values) == 2
    f1, recall = values
    assert f1.n == 4
    assert f1.runs_total == 2
    assert f1.mean_difference == pytest.approx(-0.25)
    assert f1.mc_standard_error is not None
    assert recall.metric == "outlier_recall"
    assert recall.n == 4
    assert recall.mean_difference == pytest.approx(0.1)
    assert "not confidence intervals" in render_markdown(values, [42, 20261208])

    inputs = []
    for index, data in enumerate((first, second)):
        path = tmp_path / f"study-{index}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        inputs.append(str(path))
    prefix = tmp_path / "combined" / "contrasts"
    monkeypatch.setattr(
        sys, "argv",
        [
            "pool_paired_gaussian_replications.py",
            *inputs,
            "--output-prefix",
            str(prefix),
        ],
    )
    main()
    with prefix.with_suffix(".csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert float(rows[0]["mean_difference"]) == pytest.approx(-0.25)
    assert "Master seeds: 42, 20261208" in prefix.with_suffix(".md").read_text(
        encoding="utf-8"
    )


def test_duplicate_seeds_and_mismatched_designs_rejected() -> None:
    with pytest.raises(ValueError, match="distinct"):
        pool_independent_sweeps([_payload(42), _payload(42)])
    with pytest.raises(ValueError, match="identical"):
        pool_independent_sweeps([_payload(42), _payload(77, shift=4.0)])
    with pytest.raises(ValueError, match="at least two"):
        pool_independent_sweeps([_payload(42)])


def test_missing_replicate_fails_before_pooling() -> None:
    second = _payload(77)
    second["scenarios"][0]["study"]["replicates"].pop()
    with pytest.raises(ValueError, match="replicate"):
        pool_independent_sweeps([_payload(42), second])
