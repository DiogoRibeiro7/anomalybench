"""Regression tests for paired scale contrasts from recorded sweep JSON."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.paired_gaussian_scale_contrasts import (
    calculate_scale_contrasts,
    main,
    render_markdown,
)


def _scenario(
    scale: float,
    *,
    deltas: tuple[float, float],
    recalls: tuple[float | None, float | None],
    injected: tuple[int, int] = (1, 0),
    clean: tuple[float, float] = (1.0, 0.8),
) -> dict[str, object]:
    """Build matching synthetic scenarios with two independent replicates."""
    return {
        "mean_shift": 2.0,
        "contamination_probability": 0.01,
        "outlier_standard_deviation": scale,
        "study": {
            "seed": 13,
            "config": {
                "mean_shift": 2.0,
                "contamination_probability": 0.01,
                "outlier_standard_deviation": scale,
            },
            "replicates": [
                {
                    "replicate": i,
                    "clean_changepoint_f1": clean[i],
                    "injected_count": injected[i],
                    "changepoint_f1_delta": deltas[i],
                    "outlier_recall": recalls[i],
                }
                for i in range(2)
            ],
        },
    }


def _payload() -> dict[str, object]:
    """Provide deterministic paired data with some undefined recalls."""
    return {
        "seed": 13,
        "repetitions": 2,
        "scenarios": [
            _scenario(4.0, deltas=(-0.1, -0.2), recalls=(0.1, None)),
            _scenario(8.0, deltas=(-0.5, -0.4), recalls=(0.4, None)),
        ],
    }


def test_paired_contrast_uses_replicate_differences() -> None:
    result = calculate_scale_contrasts(_payload())
    assert len(result) == 2
    f1, recall = result
    assert (f1.lower_scale, f1.higher_scale) == (4.0, 8.0)
    assert f1.metric == "changepoint_f1_delta"
    assert f1.n == 2
    assert f1.mean_difference == pytest.approx(-0.3)
    assert f1.mc_standard_error == pytest.approx(0.1)
    assert f1.ci_95_lower == pytest.approx(-1.570620473)
    assert f1.ci_95_upper == pytest.approx(0.970620473)
    assert recall.metric == "outlier_recall"
    assert recall.n == 1
    assert recall.mean_difference == pytest.approx(0.3)
    assert recall.mc_standard_error is None
    assert recall.ci_95_lower is None
    assert recall.ci_95_upper is None
    markdown = render_markdown(result)
    assert "Student-t interval" in markdown
    assert "multiple comparisons" in markdown
    assert "NA" in markdown


def test_recall_undefined_in_both_replicates() -> None:
    payload = _payload()
    scenarios = payload["scenarios"]
    assert isinstance(scenarios, list)
    for scenario in scenarios:
        study = scenario["study"]
        for replicate in study["replicates"]:
            replicate["outlier_recall"] = None
    result = calculate_scale_contrasts(payload)
    assert result[1].n == 0
    assert result[1].mean_difference is None
    assert result[1].ci_95_lower is None
    assert result[1].ci_95_upper is None


@pytest.mark.parametrize(
    "change",
    ["duplicate_scenario", "mismatched_seed", "missing_replicate", "unpaired"],
)
def test_invalid_or_unpaired_inputs_rejected(change: str) -> None:
    payload = _payload()
    scenarios: Any = payload["scenarios"]
    if change == "duplicate_scenario":
        scenarios.append(scenarios[0])
    elif change == "mismatched_seed":
        scenarios[1]["study"]["seed"] = 99
    elif change == "missing_replicate":
        scenarios[1]["study"]["replicates"].pop()
    else:
        scenarios[1]["study"]["replicates"][0]["injected_count"] = 2
    with pytest.raises(ValueError):
        calculate_scale_contrasts(payload)


def test_cli_exports_csv_and_markdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    input_path = tmp_path / "sweep.json"
    csv_path = tmp_path / "results" / "contrasts.csv"
    report_path = tmp_path / "results" / "contrasts.md"
    input_path.write_text(json.dumps(_payload()), encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv",
        [
            "paired_gaussian_scale_contrasts.py",
            str(input_path),
            "--output-csv", str(csv_path),
            "--output-markdown", str(report_path),
        ],
    )
    main()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["metric"] == "changepoint_f1_delta"
    assert float(rows[0]["mean_difference"]) == pytest.approx(-0.3)
    assert float(rows[0]["ci_95_lower"]) == pytest.approx(-1.570620473)
    assert float(rows[0]["ci_95_upper"]) == pytest.approx(0.970620473)
    assert "Paired outlier-scale contrasts" in report_path.read_text(
        encoding="utf-8"
    )
