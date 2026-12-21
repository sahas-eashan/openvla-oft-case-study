"""Summarize the recorded LIBERO runs without loading a model."""

import csv
from pathlib import Path


RESULTS = Path(__file__).resolve().parent / "results"


def rows(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def main():
    spatial = list(rows("libero-spatial.csv"))
    successes = sum(int(row["success"]) for row in spatial)
    print(f"LIBERO Spatial checkpoint: {successes}/{len(spatial)}")

    goal = {}
    for row in rows("libero-goal.csv"):
        successes, trials = goal.get(row["method"], (0, 0))
        goal[row["method"]] = (
            successes + int(row["successes"]),
            trials + int(row["trials"]),
        )

    print("LIBERO Goal fine-tuning:")
    for method, (successes, trials) in goal.items():
        print(f"  {method}: {successes}/{trials}")


if __name__ == "__main__":
    main()
