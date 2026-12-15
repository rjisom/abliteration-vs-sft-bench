"""Command-line interface for benchmark runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from model_bench.benchmark import load_experiment, run_experiment, write_jsonl
from model_bench.providers import FireworksProvider


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible model comparison.")
    parser.add_argument("--config", type=Path, required=True, help="Experiment JSON configuration")
    parser.add_argument("--output", type=Path, default=Path("results/run.jsonl"))
    args = parser.parse_args()

    load_dotenv()
    experiment = load_experiment(args.config)
    provider = FireworksProvider()
    records = run_experiment(experiment, provider)
    write_jsonl(records, args.output)
    print(f"Wrote {len(records)} results to {args.output}")


if __name__ == "__main__":
    main()
