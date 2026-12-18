#!/usr/bin/env python3
"""Verify identifying copy weights by direct restricted-growth enumeration.

Uses the defining sum of squared block sums. This checker is independent of
the pair-product recurrence used in the optimized search. Integer arithmetic
only; no third-party packages. It proves feasibility, not minimality.
"""
import argparse
import csv
import json
from pathlib import Path


def bell_number(n):
    row = [1]
    for k in range(n):
        nxt = [row[-1]]
        for value in row:
            nxt.append(nxt[-1] + value)
        row = nxt
    return row[0]


def readings(weights):
    """Yield (restricted growth string, sum of squared block sums)."""
    n = len(weights)
    blocks = []
    labels = []

    def visit(k):
        if k == n:
            yield tuple(labels), sum(b*b for b in blocks)
            return
        x = weights[k]
        for j in range(len(blocks)):
            blocks[j] += x
            labels.append(j)
            yield from visit(k+1)
            labels.pop()
            blocks[j] -= x
        blocks.append(x)
        labels.append(len(blocks)-1)
        yield from visit(k+1)
        labels.pop()
        blocks.pop()

    yield from visit(0)


def verify(weights, csv_path=None):
    if not weights or any(not isinstance(x, int) or x < 1 for x in weights):
        raise ValueError('weights must be nonempty positive integers')
    seen = {}
    collision = None
    rows = []
    count = 0
    for partition, value in readings(weights):
        count += 1
        if value in seen and collision is None:
            collision = [list(seen[value]), list(partition), value]
        else:
            seen[value] = partition
        if csv_path is not None:
            rows.append((value, ' '.join(map(str, partition))))
    assert count == bell_number(len(weights))
    keys = sorted(seen)
    if csv_path is not None:
        with Path(csv_path).open('w', newline='') as out:
            writer = csv.writer(out)
            writer.writerow(['squared_block_sum', 'restricted_growth_string'])
            writer.writerows(sorted(rows))
    total = sum(weights)
    assert min(keys) == sum(x*x for x in weights)
    assert max(keys) == total*total
    assert all(value % 2 == total % 2 for value in keys)
    return {
        'weights': weights,
        'total': total,
        'label_count': len(weights),
        'partition_count': count,
        'distinct_readings': len(seen),
        'identifying': collision is None,
        'first_collision': collision,
        'minimum_reading': min(keys),
        'maximum_reading': max(keys),
        'minimum_reading_gap': min((b-a for a,b in zip(keys,keys[1:])), default=None),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', nargs='+', type=int)
    parser.add_argument('--csv')
    args = parser.parse_args()
    result = verify(args.weights, args.csv)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['identifying'] else 1)
