"""Run finite examples from Arithmetic Tensor Geometry Done Right.

From the checkout root after installing the package, use
python -m experiments.arithmetic_tensor_geometry.run_atg --chapter 2
or omit --chapter for all chapters. All output goes to stdout.
"""

import argparse
import json
from importlib import import_module

# Import and execute only studies containing a requested chapter.
STUDIES = {
    "tensors": (1, 2, 3, 5),
    "plane": (0, 4, 6, 7),
    "errors": (8, 9, 10),
    "places": (11, 12, 13),
    "applications": (14, 15, 16, 17),
}


def collect(chapters=None):
    """Return the requested examples, in book order, with their inputs and results."""
    requested = set(range(18) if chapters is None else chapters)
    if not requested.issubset(range(18)):
        raise ValueError("Choose chapters from 0 through 17")
    records = {}
    for module, available in STUDIES.items():
        if requested.isdisjoint(available):
            continue
        study = import_module(f".{module}", package=__package__)
        entries = study.examples()
        if {e["chapter"] for e in entries.values()} != set(available):
            raise ValueError(f"Chapter index disagrees with {module}")
        for name, item in entries.items():
            if item["chapter"] in requested:
                if name in records:
                    raise ValueError(f"Duplicate example {name}")
                records[name] = item
    return dict(sorted(records.items(), key=lambda pair: pair[1]["chapter"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapter", type=int, action="append", choices=range(18),
                        help="Printed chapter number, 0 for the prologue. Repeat to combine.")
    parser.add_argument("--json", action="store_true", help="Emit one JSON object.")
    args = parser.parse_args(argv)
    records = collect(args.chapter)
    if args.json:
        print(json.dumps(records, indent=2, allow_nan=False))
        return
    for name, item in records.items():
        print(f"\nChapter {item['chapter']}  |  pp. {item['pages']}  |  {name}")
        print(item["description"])
        for field, value in item["result"].items():
            print(f"  {field} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}")


if __name__ == "__main__":
    main()
