"""Reproduce the original 3,480-function occupancy-profile example exactly."""

import argparse
import json
from pathlib import Path

from simplicial_tensors.fiber_compression import finite_fiber_tensor

from ..fiber_experiments import RUNS, occupancy_profile_map, summarize


def build_report():
    data = occupancy_profile_map(6, 4)
    report = {
        "m": 6,
        "n": 4,
        "source_order": "lexicographic function tuples",
        "target_order": "lexicographic profiles",
        "source_count": len(data["functions"]),
        "profiles": data["profiles"],
        "fiber_sizes": data["counts"],
        "first_five_functions": data["functions"][:5],
        "first_five_labels": data["labels"][:5],
    }
    for relation in (False, True):
        report["relation" if relation else "incidence"] = summarize(
            finite_fiber_tensor(data["labels"], len(data["profiles"]), relation=relation)
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUNS / "occupancy_6_4_results.json")
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print("Recomputed both full occupancy complexes:", args.output)


if __name__ == "__main__":
    main()
