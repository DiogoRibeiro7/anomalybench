"""Execute a reproducible outlier/changepoint sensitivity grid.

Usage:
    poetry run python scripts/paired_gaussian_sensitivity_grid.py \
        --repetitions 20 --seed 42 --output-prefix paired-sweep

Both AnomalyBench and the optional ChangePointLab source package are required.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from anomalybench.integrations.paired_gaussian_sweep import (
    run_paired_gaussian_sweep,
)


def main() -> None:
    """Parse grid axes, evaluate scenarios, and export JSON and CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mean-shifts", nargs="+", type=float, default=[1, 2, 4])
    parser.add_argument(
        "--contamination-probabilities",
        nargs="+",
        type=float,
        default=[0.01, 0.05, 0.1],
    )
    parser.add_argument(
        "--outlier-standard-deviations",
        nargs="+",
        type=float,
        default=[4, 8],
    )
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--segment-length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--max-scenarios", type=int, default=100)
    parser.add_argument("--output-prefix", type=Path, default=Path("paired-sweep"))
    args = parser.parse_args()

    result = run_paired_gaussian_sweep(
        mean_shifts=tuple(args.mean_shifts),
        contamination_probabilities=tuple(args.contamination_probabilities),
        outlier_standard_deviations=tuple(args.outlier_standard_deviations),
        repetitions=args.repetitions,
        segment_length=args.segment_length,
        seed=args.seed,
        tolerance=args.tolerance,
        max_scenarios=args.max_scenarios,
    )

    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")

    json_path.write_text(
        json.dumps(result.as_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = result.summary_rows()
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {len(rows)} scenarios in {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
