"""Run paired PELT robustness under independent and AR(1) Gaussian noise.

Usage:
    poetry run python scripts/pelt_robustness_study.py --repetitions 20 \
        --output-prefix artifacts/pelt-robustness
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from anomalybench.integrations.pelt_robustness import (
    run_pelt_robustness_study,
)



def render_markdown(rows: list[dict[str, int | float | str | None]]) -> str:
    """Summarize measured paired F1 effects, without inferential claims."""
    lines = [
        "# Paired PELT robustness under AR(1) noise",
        "",
        "F1 delta is contaminated minus clean. The 95% Student-t intervals",
        "are paired, marginal and **unadjusted** for the scenario grid.",
        "They do not establish detector superiority or external validity.",
        "",
        "| AR(1) phi | Gaussian cost | Penalty | Mean clean F1 | "
        "Mean contaminated F1 | Paired F1 delta | MC SE | 95% CI |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(value: int | float | str | None) -> str:
        """Render a recorded scalar without treating undefined as zero."""
        return "NA" if value is None else (
            f"{value:.3f}" if isinstance(value, (int, float)) else str(value)
        )

    for row in rows:
        lines.append(
            f"| {fmt(row['autocorrelation'])} | {row['cost_model']} | "
            f"{fmt(row['penalty'])} | {fmt(row['mean_clean_f1'])} | "
            f"{fmt(row['mean_contaminated_f1'])} | "
            f"{fmt(row['mean_f1_delta'])} | "
            f"{fmt(row['f1_delta_mc_se'])} | "
            f"[{fmt(row['f1_delta_ci95_low'])}, "
            f"{fmt(row['f1_delta_ci95_high'])}] |"
        )
    lines += [
        "",
        "The two cost models use different parameter assumptions. A common raw",
        "penalty is not equivalent to equal model complexity adjustment.",
        "For nonzero AR(1) coefficients, both fitted Gaussian costs assume",
        "independent samples and are therefore misspecified.",
        "Replicate streams are shared across settings, so rows are correlated.",
        "Extra detected boundaries are not automatically false positives.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Export JSON replicates and tabular summary from the same experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--segment-length", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mean-shift", type=float, default=3.0)
    parser.add_argument("--autocorrelations", type=float, nargs="+", default=[0.0, 0.6])
    parser.add_argument("--penalties", type=float, nargs="+", default=[6.0, 12.0, 24.0])
    parser.add_argument(
        "--cost-models", nargs="+",
        choices=["mean_known_var", "mean_var_unknown"],
        default=["mean_known_var", "mean_var_unknown"],
    )
    parser.add_argument("--contamination-probability", type=float, default=0.05)
    parser.add_argument("--outlier-standard-deviation", type=float, default=8.0)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--max-cells", type=int, default=36)
    parser.add_argument("--output-prefix", type=Path, default=Path("pelt-robustness"))
    args = parser.parse_args()

    result = run_pelt_robustness_study(
        repetitions=args.repetitions,
        seed=args.seed,
        segment_length=args.segment_length,
        mean_shift=args.mean_shift,
        autocorrelations=tuple(args.autocorrelations),
        penalties=tuple(args.penalties),
        cost_models=tuple(args.cost_models),
        contamination_probability=args.contamination_probability,
        outlier_standard_deviation=args.outlier_standard_deviation,
        tolerance=args.tolerance,
        max_cells=args.max_cells,
    )
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    report_path = prefix.with_suffix(".md")
    json_path.write_text(
        json.dumps(result.as_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = result.summary_rows()
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report_path.write_text(render_markdown(rows), encoding="utf-8")
    print(f"Recorded {len(rows)} PELT configurations in "
          f"{json_path}, {csv_path} and {report_path}")


if __name__ == "__main__":
    main()
