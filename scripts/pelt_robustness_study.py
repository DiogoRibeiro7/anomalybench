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
    json_path, csv_path = prefix.with_suffix(".json"), prefix.with_suffix(".csv")
    json_path.write_text(
        json.dumps(result.as_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = result.summary_rows()
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Recorded {len(rows)} PELT configurations in {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
