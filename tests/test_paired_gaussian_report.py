"""Tests for rendering observed paired-sweep results without invented values."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.render_paired_gaussian_report import (
    load_summary_rows,
    render_markdown,
    render_plots,
)


def _write_summary(path: Path, *, repeated: bool = False) -> None:
    """Write a small deterministic synthetic summary fixture."""
    fields = [
        "mean_shift",
        "contamination_probability",
        "outlier_standard_deviation",
        "changepoint_f1_delta_mean",
        "changepoint_f1_delta_mc_se",
        "outlier_recall_mean",
        "outlier_recall_mc_se",
    ]
    rows: list[list[float | str]] = [
        [1.0, 0.01, 4.0, -0.1, 0.02, 0.7, 0.03],
        [1.0, 0.05, 4.0, -0.3, 0.04, "", ""],
    ]
    if repeated:
        rows.append(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def test_load_and_document_observed_results(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    _write_summary(path)
    rows = load_summary_rows(path)
    assert len(rows) == 2
    assert rows[1]["outlier_recall_mean"] is None
    markdown = render_markdown(rows)
    assert "-0.100 (0.020)" in markdown
    assert "NA (NA)" in markdown
    assert "correlated" in markdown
    assert "not confidence intervals" in markdown


def test_plot_exports_nonempty_svg(tmp_path: Path) -> None:
    _write_summary(tmp_path / "summary.csv")
    rows = load_summary_rows(tmp_path / "summary.csv")
    outputs = render_plots(rows, tmp_path)
    for output in outputs:
        assert output.read_text(encoding="utf-8").lstrip().startswith("<?xml")
        assert "<svg" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("repeat", [False, True])
def test_bad_input_rejected(tmp_path: Path, repeat: bool) -> None:
    path = tmp_path / "summary.csv"
    if repeat:
        _write_summary(path, repeated=True)
    else:
        path.write_text("invalid,column\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_summary_rows(path)


def test_rejects_nonfinite_statistic(tmp_path: Path) -> None:
    path = tmp_path / "summary.csv"
    _write_summary(path)
    text = path.read_text(encoding="utf-8").replace("-0.1", "nan")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        load_summary_rows(path)
