#!/usr/bin/env python3
"""Generate evaluation report from results."""

import argparse
import json
import os
from pathlib import Path
from tabulate import tabulate


def load_results(results_dir: str):
    """Load all result JSON files from directory."""
    results = {}
    for f in Path(results_dir).glob("*_results.json"):
        model_name = f.stem.replace("_results", "")
        with open(f) as fh:
            results[model_name] = json.load(fh)
    return results


def generate_table(results: dict) -> str:
    """Generate markdown comparison table."""
    # collect all tasks and metrics
    all_tasks = set()
    for model_data in results.values():
        all_tasks.update(model_data.keys())
    all_tasks = sorted(all_tasks)

    # build table
    headers = ["Model"] + all_tasks + ["Average"]
    rows = []

    for model_name, model_data in sorted(results.items()):
        row = [model_name]
        scores = []
        for task in all_tasks:
            if task in model_data:
                # use first metric (usually accuracy)
                first_metric = list(model_data[task]["metrics"].values())[0]
                row.append(f"{first_metric:.1%}")
                scores.append(first_metric)
            else:
                row.append("-")

        avg = sum(scores) / len(scores) if scores else 0
        row.append(f"{avg:.1%}")
        rows.append(row)

    return tabulate(rows, headers=headers, tablefmt="github")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="./results")
    parser.add_argument("--output", default=None, help="Output markdown file")
    args = parser.parse_args()

    results = load_results(args.results_dir)
    if not results:
        print(f"No results found in {args.results_dir}")
        return

    print(f"\nFound results for {len(results)} models\n")

    table = generate_table(results)
    print(table)

    if args.output:
        with open(args.output, "w") as f:
            f.write("# OmniVoice-Bench Results\n\n")
            f.write(table)
            f.write("\n")
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
