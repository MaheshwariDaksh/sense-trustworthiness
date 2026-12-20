"""Command-line interface for data audit and robustness experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sensor_trust.data import audit_dataset, load_dataset
from sensor_trust.experiment import run_study

DEFAULT_DATA = Path("data/raw/Occupancy_Estimation.csv")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sensor robustness research toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="inspect dataset shape, missingness and time gaps")
    audit_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    audit_parser.add_argument("--output", type=Path, default=Path("results/data_audit.json"))

    run_parser = subparsers.add_parser("run", help="run baseline and sensor-fault experiments")
    run_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run_parser.add_argument("--output-dir", type=Path, default=Path("results"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "audit":
        bundle = load_dataset(args.data)
        audit = audit_dataset(bundle)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit, indent=2))
        print(f"\nSaved audit: {args.output}")
    elif args.command == "run":
        result = run_study(args.data, output_dir=args.output_dir)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
