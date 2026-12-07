"""Execute the optional paired Gaussian study and export reproducible JSON.

Run: poetry run python scripts/paired_outlier_changepoint_study.py --repetitions 20
Both anomalybench and changepoint-lab must be installed in the environment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anomalybench.integrations.paired_gaussian_study import (
    run_paired_gaussian_study,
)


def main() -> None:
    """Parse experiment parameters and persist the full replicate records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segment-length", type=int, default=100)
    parser.add_argument("--mean-shift", type=float, default=3.0)
    parser.add_argument("--contamination-probability", type=float, default=0.05)
    parser.add_argument("--outlier-standard-deviation", type=float, default=8.0)
    parser.add_argument("--tolerance", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("paired-study.json"))
    args = parser.parse_args()
    result = run_paired_gaussian_study(
        repetitions=args.repetitions,
        seed=args.seed,
        segment_length=args.segment_length,
        mean_shift=args.mean_shift,
        contamination_probability=args.contamination_probability,
        outlier_standard_deviation=args.outlier_standard_deviation,
        tolerance=args.tolerance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result.as_dict(), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Recorded {len(result.replicates)} paired replicates in {args.output}")


if __name__ == "__main__":
    main()
