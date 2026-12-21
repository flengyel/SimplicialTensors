"""Replay filtration and suspension checks on Baer's pinned Adams charts."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha1
from pathlib import Path

CHART_BLOBS = (
    "e14fb9862794945c71242f22db114e81b6cf2840",
    "7569cddf674257fdd9b9416178168b1fba1a2598",
    "bbef9836e79739a0664116dcf99d814048159ce8",
    "4e45a070a3d382450898d21d40081cba9ef5be3a",
    "5c2041c2360353159a937eb8fe9ce83fb4abad0a",
    "2a611295b88519455abbcd97768f2d9e009d923e",
    "dcc02e07eb5a5b6e501a201a9f950832398ae406",
)
SPHERES = (10, 11, 15, 16)


def bidegree(name):
    sphere, stem, filtration, *_ = name.split("_")
    return int(sphere), int(stem), int(filtration)


def read_chart(path, expected_blob):
    data = path.read_bytes()
    prefix = f"blob {len(data)}\0".encode()
    actual_blob = sha1(prefix + data, usedforsecurity=False).hexdigest()
    if actual_blob != expected_blob:
        raise ValueError(f"{path}: expected Git blob {expected_blob}, got {actual_blob}")

    with path.open(newline="", encoding="utf-8") as source:
        return {
            row["name"]: row
            for row in csv.DictReader(source)
            if row["stem"] in {"18", "19", "20", "24", "25", "26", "31", "32", "33", "34", "35"}
            and 10 <= int(row["n"]) <= 37
        }


def targets(row, column):
    return tuple(name for name in row[column].split(";") if name)


def incident_differentials(chart, sphere, stems, column):
    pairs = set()
    for source, row in chart.items():
        n, source_stem, _ = bidegree(source)
        if n != sphere:
            continue
        for target in targets(row, column):
            target_n, target_stem, _ = bidegree(target)
            if target_n == sphere and (source_stem in stems or target_stem in stems):
                pairs.add((source, target))
    return pairs


def suspend(chart, source, target_sphere):
    names = (source,)
    for _ in range(bidegree(source)[0], target_sphere):
        images = Counter(target for name in names for target in targets(chart[name], "E"))
        names = tuple(sorted(target for target, count in images.items() if count % 2))
    return names


def check_tails(charts):
    cases = {(sphere, stem) for sphere in SPHERES for stem in (32, 33, 34)}
    cases.update({(31, 18), (14, 32), (14, 33), (29, 19), (36, 33), (36, 34), (19, 25), (27, 25)})
    for name in charts[2]:
        n, stem, filtration = bidegree(name)
        if (n, stem) in cases:
            assert filtration < stem + 2, name


def check_stem_33(charts, grades):
    last = charts[8]
    possible = {
        10: {(8, "10_33_6", "10_32_14")},
        11: set(),
        15: {(3, "15_33_4_1", "15_32_7")},
        16: {
            (3, "16_33_4_2", "16_32_7"),
            (7, "16_33_3", "16_32_10_0"),
            (7, "16_33_3", "16_32_10_1"),
        },
    }
    for sphere, expected in possible.items():
        actual = {
            (bidegree(target)[2] - bidegree(source)[2], source, target)
            for chart in charts.values()
            for source, target in incident_differentials(chart, sphere, {32, 33}, "nulldif")
        }
        assert actual == expected, (sphere, actual)
        assert not incident_differentials(last, sphere, {32, 33}, "drtarget")

    # The rank-one d4 at filtration 9 is independent of either possible d3
    # from filtration 4 to filtration 7.
    for sphere, source in ((15, "15_32_9"), (16, "16_32_9_1")):
        assert incident_differentials(charts[4], sphere, {32}, "drtarget") == {
            (source, f"{sphere}_31_13_0"),
        }
        assert all(
            bidegree(name)[1:] != (31, 13)
            for left, right in incident_differentials(charts[3], sphere, {31}, "nulldif")
            for name in (left, right)
        )
        assert bidegree(source)[2] == 9
        assert sum(bidegree(x)[:2] == (sphere, 32) for x in charts[3]) == (
            9 if sphere == 15 else 13
        )

    assert [len(grades[n, 32]) for n in SPHERES] == [10, 4, 8, 12]
    assert [len(grades[n, 33]) for n in SPHERES] == [5, 7, 9, 13]
    assert len(grades[36, 33]) == 5
    for chart in charts.values():
        assert not incident_differentials(chart, 36, {33}, "nulldif")

    for sphere in SPHERES:
        later_targets = {
            bidegree(target)[2]
            for source in grades[sphere, 34]
            for target in grades[sphere, 33]
            if bidegree(target)[2] - bidegree(source)[2] >= 9
        }
        assert later_targets == {16, 17}
        for filtration in sorted(later_targets):
            assert suspend(last, f"{sphere}_33_{filtration}", 36) == (f"36_33_{filtration}",)
    # The suspension comparisons use the two indicated grades through S36.
    for chart in charts.values():
        for n in range(10, 37):
            for source, target in incident_differentials(chart, n, {33}, "nulldif"):
                assert all(bidegree(name)[1:] not in {(33, 16), (33, 17)}
                           for name in (source, target))

    assert targets(last["10_33_6"], "h0target") == ("10_33_7_0",)
    assert targets(last["11_33_5"], "h0target") == ("11_33_6",)
    assert targets(last["11_33_6"], "h0target") == ("11_33_7_0",)
    for i in (0, 1):
        assert targets(last[f"10_33_7_{i}"], "E") == (f"11_33_7_{i}",)
    for sphere in (10, 11):
        high = [bidegree(name)[2] for name in grades[sphere, 33] if bidegree(name)[2] >= 8]
        assert sorted(high) == ([16, 17] if sphere == 10 else [9, 16, 17])


def check_stem_34(charts, grades):
    last = charts[8]
    for n, stem, filtrations in (
        (10, 34, [6, 8, 13, 14, 15, 18]),
        (36, 34, [3, 4, 6, 8, 18]),
        (19, 25, [3, 12, 13]),
        (27, 25, [12, 13]),
    ):
        assert sorted(bidegree(name)[2] for name in grades[n, stem]) == filtrations
        assert all(not incident_differentials(chart, n, {stem}, "nulldif")
                   for chart in charts.values())
        assert not incident_differentials(last, n, {stem}, "drtarget")

    assert targets(last["36_34_3"], "h0target") == ("36_34_4",)
    assert targets(last["10_34_13"], "h0target") == ("10_34_14",)
    assert targets(last["10_34_14"], "h0target") == ("10_34_15",)
    assert targets(last["10_34_13"], "H") == ("19_25_12",)
    for filtration in (6, 8, 18):
        assert suspend(last, f"10_34_{filtration}", 36) == (f"36_34_{filtration}",)
    for filtration in (12, 13):
        assert suspend(last, f"19_25_{filtration}", 27) == (f"27_25_{filtration}",)



def check_s15_extension(charts, grades):
    last = charts[8]
    for n, stem, filtrations in (
        (14, 32, [4, 4, 6, 7, 10, 11, 12, 15]),
        (14, 33, [4, 5, 5, 6, 6, 7, 7, 16, 17]),
        (15, 33, [4, 4, 5, 5, 6, 7, 12, 16, 17]),
        (29, 19, [3, 9, 10, 11]),
    ):
        assert sorted(bidegree(name)[2] for name in grades[n, stem]) == filtrations
        if n != 15:
            assert all(not incident_differentials(chart, n, {stem}, "nulldif")
                       for chart in charts.values())
    for source, column, target in (
        ("14_33_4", "E", "15_33_4_0"),
        ("15_33_4_0", "h0target", "15_33_5_0"),
        ("15_33_5_0", "h0target", "15_33_6"),
        ("15_33_4_1", "h0target", "15_33_5_1"),
        ("15_33_4_1", "H", "29_19_3"),
        ("15_33_12", "H", "29_19_11"),
        ("29_19_9", "h0target", "29_19_10"),
        ("29_19_10", "h0target", "29_19_11"),
        ("29_19_10", "P", "14_32_12"),
    ):
        assert targets(last[source], column) == (target,)
    assert not targets(last["15_33_5_1"], "h0target")
    assert suspend(last, "10_33_7_1", 15) == ("15_33_7",)
    assert suspend(last, "15_33_7", 36) == ("36_33_7",)


def check_s16_extension(charts, grades):
    """Check the graded inputs only. The order of a lift requires a separate proof."""
    last = charts[8]
    assert sorted(bidegree(x)[2] for x in grades[31, 18]) == [2, 3, 4, 10]
    assert not incident_differentials(last, 31, {18}, "drtarget")
    assert all(not incident_differentials(chart, 31, {18}, "nulldif")
               for chart in charts.values())
    assert sorted(bidegree(x)[2] for x in grades[36, 33]) == [3, 4, 7, 16, 17]

    # E is injective on every graded layer. The same is then true on the group.
    images = {"4_0": "4_1", "4_1": "4_2", "5_0": "5_1", "5_1": "5_2",
              "6": "6", "7": "7", "12": "12", "16": "16", "17": "17"}
    assert set(grades[15, 33]) == {f"15_33_{key}" for key in images}
    for source, target in images.items():
        assert targets(last[f"15_33_{source}"], "E") == (f"16_33_{target}",)
    for f in (7, 16, 17):
        assert suspend(last, f"15_33_{f}", 36) == (f"36_33_{f}",)
    assert not suspend(last, "15_33_12", 36)
    assert targets(last["15_33_12"], "H") == ("29_19_11",)

    assert targets(last["16_33_3"], "H") == ("31_18_2",)
    assert targets(last["16_33_11"], "H") == ("31_18_10",)
    assert not targets(last["16_33_11"], "h0target")
    assert targets(last["31_18_2"], "h0target") == ("31_18_3",)
    assert targets(last["31_18_3"], "h0target") == ("31_18_4",)

    # The two nonzero contributions in filtration six cancel over F_2.
    # This puts 8x in F^7. No zero in the chart by itself implies 8x = 0.
    assert sorted(targets(last["16_33_3"], "h0target")) == ["16_33_4_0", "16_33_4_1"]
    for i in (0, 1):
        assert targets(last[f"16_33_4_{i}"], "h0target") == (f"16_33_5_{i}",)
        assert targets(last[f"16_33_5_{i}"], "h0target") == ("16_33_6",)


def main():
    if not __debug__:
        raise SystemExit("Chart verification needs assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing E2_76.csv through E8_76.csv")
    args = parser.parse_args()
    charts = {
        r: read_chart(args.directory / f"E{r}_76.csv", digest)
        for r, digest in enumerate(CHART_BLOBS, start=2)
    }
    grades = defaultdict(list)
    for name in charts[8]:
        grades[bidegree(name)[:2]].append(name)

    check_tails(charts)
    check_stem_33(charts, grades)
    check_stem_34(charts, grades)
    check_s15_extension(charts, grades)
    check_s16_extension(charts, grades)
    print("Verified chart inputs for:")
    print("  pi_43(S^10) at 2: Z/4 + (Z/2)^3")
    print("  pi_44(S^11) at 2: Z/8 + (Z/2)^4")
    print("  pi_44(S^10) at 2: Z/8 + (Z/2)^3")
    print("  pi_48(S^15) at 2: Z/8 + Z/4 + (Z/2)^4")
    print("  pi_49(S^16) at 2: Z/8 + Z/8 + Z/4 + (Z/2)^5 (order 2^13)")
    print("The extension proof is in docs/research/unstable_sphere_groups_at_two.md.")


if __name__ == "__main__":
    main()
