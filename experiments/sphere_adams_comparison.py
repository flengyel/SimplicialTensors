"""Replay filtration and suspension checks on Baer's pinned Adams charts."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import csv
from dataclasses import dataclass
from hashlib import sha1
from pathlib import Path

if __package__:
    from .baer_integral_lambda import admissible, d1, reduce_word
else:
    from baer_integral_lambda import admissible, d1, reduce_word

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
LAMBDA_LOW_FILTRATION_BIDEGREES = (
    (29, 19, 3),
    (30, 19, 3),
    (31, 19, 3),
    (27, 21, 3),
    (10, 34, 4),
    (11, 34, 4),
    (14, 34, 4),
    (15, 34, 4),
    (16, 34, 4),
)
STEM_34_LOW_SPHERES = (10, 11, 14, 15, 16)
REP_U = frozenset({(5, 7, 7)})
REP_V = frozenset({(7, 7, 7)})
REP_A = frozenset({(13, 7, 7, 7)})
REP_B = frozenset({(7, 9, 11, 7)})
REP_Z = REP_A ^ REP_B
REP_T = frozenset({(15, 5, 7, 7)})


def _require(condition: bool, message: str = "") -> None:
    if not condition:
        raise AssertionError(message)


@dataclass(frozen=True)
class LambdaE2Data:
    """Exact mod-two lambda-algebra chain dimensions and ranks at one (n, s, f)."""

    n: int
    stem: int
    filtration: int
    source_basis: tuple[tuple[int, ...], ...]
    middle_basis: tuple[tuple[int, ...], ...]
    target_basis: tuple[tuple[int, ...], ...]
    middle_index: dict[tuple[int, ...], int]
    target_index: dict[tuple[int, ...], int]
    incoming_pivots: dict[int, int]
    outgoing_pivots: dict[int, int]

    @property
    def source_dim(self) -> int:
        return len(self.source_basis)

    @property
    def middle_dim(self) -> int:
        return len(self.middle_basis)

    @property
    def target_dim(self) -> int:
        return len(self.target_basis)

    @property
    def rank_in(self) -> int:
        return len(self.incoming_pivots)

    @property
    def rank_out(self) -> int:
        return len(self.outgoing_pivots)

    @property
    def dim_e2(self) -> int:
        return self.middle_dim - self.rank_out - self.rank_in


def lambda_basis(n: int, stem: int, filtration: int) -> tuple[tuple[int, ...], ...]:
    """Full mod-two unstable lambda basis for C_n(stem, filtration), including even/zero endings."""
    if n < 1 or stem < 0 or filtration < 0:
        return ()
    if filtration == 0:
        return ((),) if stem == 0 else ()
    return tuple(admissible(stem, filtration, n - 1))


def xor_terms(words: Iterable[tuple[int, ...]]) -> frozenset[tuple[int, ...]]:
    """Combine equal words modulo 2 by XOR."""
    result: set[tuple[int, ...]] = set()
    for word in words:
        if word in result:
            result.remove(word)
        else:
            result.add(word)
    return frozenset(result)


def encode_chain(
    words: Iterable[tuple[int, ...]], index: dict[tuple[int, ...], int]
) -> int:
    """Combine equal terms by XOR and encode into a bitset over ``index``."""
    reduced = xor_terms(words)
    mask = 0
    for word in reduced:
        if word not in index:
            raise ValueError(f"Word {word} is not in the stated basis.")
        mask |= 1 << index[word]
    return mask


def lambda_differential(
    chain: Iterable[tuple[int, ...]],
) -> frozenset[tuple[int, ...]]:
    """Evaluate the mod-two lambda differential on a chain of admissible words."""
    out: set[tuple[int, ...]] = set()
    for word in xor_terms(chain):
        reduced_word = reduce_word(word)
        for adm in reduced_word:
            out ^= d1(adm)
    return frozenset(out)


def gf2_echelon(
    columns: Iterable[int], *, initial_pivots: dict[int, int] | None = None
) -> dict[int, int]:
    """Exact row/column echelon reduction over F_2 using integer bitmasks."""
    pivots = dict(initial_pivots) if initial_pivots is not None else {}
    for value in columns:
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                value ^= pivots[pivot]
            else:
                pivots[pivot] = value
                break
    return pivots


def gf2_in_span(column: int, pivots: dict[int, int]) -> bool:
    while column:
        pivot = column.bit_length() - 1
        if pivot not in pivots:
            return False
        column ^= pivots[pivot]
    return True


def compute_lambda_e2(n: int, stem: int, filtration: int) -> LambdaE2Data:
    """Compute exact C_n(s+1,f-1) -> C_n(s,f) -> C_n(s-1,f+1) ranks and verify D_+ D_- = 0."""
    source = lambda_basis(n, stem + 1, filtration - 1)
    middle = lambda_basis(n, stem, filtration)
    target = lambda_basis(n, stem - 1, filtration + 1)
    middle_index = {word: i for i, word in enumerate(middle)}
    target_index = {word: i for i, word in enumerate(target)}

    incoming_cols: list[int] = []
    for word in source:
        terms = d1(word)
        _require(
            all(term in middle_index for term in terms),
            f"d1({word}) landed outside C_{n}({stem},{filtration})",
        )
        incoming_cols.append(encode_chain(terms, middle_index))
        twice = lambda_differential(terms)
        _require(
            not twice,
            f"D_+ D_-({word}) != 0 in C_{n}({stem},{filtration}): {twice}",
        )

    outgoing_cols: list[int] = []
    for word in middle:
        terms = d1(word)
        _require(
            all(term in target_index for term in terms),
            f"d1({word}) landed outside C_{n}({stem - 1},{filtration + 1})",
        )
        outgoing_cols.append(encode_chain(terms, target_index))

    incoming_pivots = gf2_echelon(incoming_cols)
    outgoing_pivots = gf2_echelon(outgoing_cols)
    return LambdaE2Data(
        n=n,
        stem=stem,
        filtration=filtration,
        source_basis=source,
        middle_basis=middle,
        target_basis=target,
        middle_index=middle_index,
        target_index=target_index,
        incoming_pivots=incoming_pivots,
        outgoing_pivots=outgoing_pivots,
    )


def suspend_chain(
    chain: Iterable[tuple[int, ...]], target_n: int
) -> frozenset[tuple[int, ...]]:
    """Include admissible words into C_{target_n} by raising the first-index bound."""
    reduced = xor_terms(chain)
    for word in reduced:
        if word and word[0] > target_n - 1:
            raise ValueError(f"Word {word} exceeds first-index bound {target_n - 1}.")
    return reduced


def hopf_map(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Algebraic Hopf map H_n: drop leading (n - 1) and annihilate other admissible words."""
    lead = n - 1
    out: set[tuple[int, ...]] = set()
    for word in xor_terms(chain):
        if word and word[0] == lead:
            tail = word[1:]
            if tail in out:
                out.remove(tail)
            else:
                out.add(tail)
    return frozenset(out)


def check_hopf_chain_map(n: int, stem: int, filtration: int) -> None:
    """Verify H_n d = d H_n on C_n(stem+1, filtration-1) and C_n(stem, filtration)."""
    tgt_n, tgt_s, tgt_f = 2 * n - 1, stem - (n - 1), filtration - 1
    tgt_mid = set(lambda_basis(tgt_n, tgt_s, tgt_f))
    tgt_out = set(lambda_basis(tgt_n, tgt_s - 1, tgt_f + 1))

    for word in lambda_basis(n, stem + 1, filtration - 1):
        lhs = hopf_map(n, d1(word))
        rhs = lambda_differential(hopf_map(n, (word,)))
        _require(lhs == rhs, f"H_{n} failed chain-map check on source word {word}")
        _require(lhs.issubset(tgt_mid), f"H_{n} d({word}) outside C_{tgt_n}({tgt_s},{tgt_f})")

    for word in lambda_basis(n, stem, filtration):
        lhs = hopf_map(n, d1(word))
        rhs = lambda_differential(hopf_map(n, (word,)))
        _require(lhs == rhs, f"H_{n} failed chain-map check on middle word {word}")
        _require(
            lhs.issubset(tgt_out),
            f"H_{n} d({word}) outside C_{tgt_n}({tgt_s - 1},{tgt_f + 1})",
        )


def equal_mod_boundaries(
    data: LambdaE2Data,
    left: Iterable[tuple[int, ...]],
    right: Iterable[tuple[int, ...]],
) -> bool:
    """Return True iff left and right differ by an element of im(D_-)."""
    diff = xor_terms(left) ^ xor_terms(right)
    mask = encode_chain(diff, data.middle_index)
    return gf2_in_span(mask, data.incoming_pivots)


def rank_with_extra_cycles(
    data: LambdaE2Data, cycles: Iterable[Iterable[tuple[int, ...]]]
) -> int:
    """Verify every candidate is a cycle in middle_basis and return rank(im D_- + cycles)."""
    masks: list[int] = []
    for chain in cycles:
        reduced = xor_terms(chain)
        for word in reduced:
            _require(
                word in data.middle_index,
                f"Candidate word {word} not in C_{data.n}({data.stem},{data.filtration})",
            )
        diff = lambda_differential(reduced)
        _require(
            not diff,
            f"Candidate {sorted(reduced)} is not a cycle: d = {sorted(diff)}",
        )
        masks.append(encode_chain(reduced, data.middle_index))
    return len(gf2_echelon(masks, initial_pivots=data.incoming_pivots))


def verify_lambda_low_filtration() -> dict[tuple[int, int, int], LambdaE2Data]:
    """Independently compute and verify the low-filtration mod-two lambda E2 groups and maps."""
    computed: dict[tuple[int, int, int], LambdaE2Data] = {}
    for n, s, f in LAMBDA_LOW_FILTRATION_BIDEGREES:
        computed[(n, s, f)] = compute_lambda_e2(n, s, f)

    # Check stem-34 vanishing in filtrations 1 through 3 on all five spheres.
    for n in STEM_34_LOW_SPHERES:
        for f in (1, 2, 3):
            low = compute_lambda_e2(n, 34, f)
            computed[(n, 34, f)] = low
            _require(
                low.dim_e2 == 0,
                f"Expected E2=0 at S^{n} stem 34 filtration {f}, got {low.dim_e2}",
            )

    # Verify differentials on the explicit representatives u, v, a, b, z, t.
    _require(not lambda_differential(REP_U), "du != 0")
    _require(not lambda_differential(REP_V), "dv != 0")
    _require(not lambda_differential(REP_T), "dt != 0")
    da = lambda_differential(REP_A)
    db = lambda_differential(REP_B)
    expected_da = frozenset({(7, 5, 7, 7, 7)})
    _require(da == expected_da and db == expected_da, (da, db))
    _require(not lambda_differential(REP_Z), "dz != 0")

    # Prove generation modulo incoming boundaries by exact rank increase.
    for n in (29, 30, 31):
        d_u = computed[(n, 19, 3)]
        _require(
            rank_with_extra_cycles(d_u, [REP_U]) == d_u.rank_in + 1,
            f"u failed to generate E2(S^{n}, 19, 3)",
        )
    d_v = computed[(27, 21, 3)]
    _require(
        rank_with_extra_cycles(d_v, [REP_V]) == d_v.rank_in + 1,
        "v failed to generate E2(S^27, 21, 3)",
    )
    for n in (14, 15):
        d_z = computed[(n, 34, 4)]
        _require(
            rank_with_extra_cycles(d_z, [suspend_chain(REP_Z, n)]) == d_z.rank_in + 1,
            f"z failed to generate E2(S^{n}, 34, 4)",
        )
    d_16 = computed[(16, 34, 4)]
    z_16 = suspend_chain(REP_Z, 16)
    _require(
        rank_with_extra_cycles(d_16, [z_16, REP_T]) == d_16.rank_in + 2,
        "z and t failed to raise S^16 incoming rank by 2",
    )

    # Verify algebraic Hopf map chain compatibility and induced images modulo boundaries.
    for n in (14, 15, 16):
        check_hopf_chain_map(n, 34, 4)

    d_29_20 = compute_lambda_e2(29, 20, 3)
    computed[(29, 20, 3)] = d_29_20
    _require(
        equal_mod_boundaries(d_v, hopf_map(14, REP_Z), REP_V),
        "H_14(z) != v mod boundaries",
    )
    _require(
        equal_mod_boundaries(d_29_20, hopf_map(15, suspend_chain(REP_Z, 15)), ()),
        "H_15(Ez) != 0 mod boundaries",
    )
    d_31 = computed[(31, 19, 3)]
    _require(
        equal_mod_boundaries(d_31, hopf_map(16, z_16), ()),
        "H_16(E^2 z) != 0 mod boundaries",
    )
    _require(
        equal_mod_boundaries(d_31, hopf_map(16, REP_T), REP_U),
        "H_16(t) != u mod boundaries",
    )
    _require(
        equal_mod_boundaries(d_31, hopf_map(16, REP_T ^ z_16), REP_U),
        "H_16(t + E^2 z) != u mod boundaries",
    )

    # At S^16 (34, 4), E2 has basis ([E^2 z], [t]): im(E) = <[E^2 z]> = ker(H_16) (dim 1).
    # Nonzero elements of E2 are [z_16], [t], and [t + z_16]; only [z_16] maps to 0 under H_16.
    _require(
        not equal_mod_boundaries(d_31, hopf_map(16, REP_T), ()),
        "H_16(t) unexpectedly vanished",
    )
    _require(
        not equal_mod_boundaries(d_31, hopf_map(16, REP_T ^ z_16), ()),
        "H_16(t + E^2 z) unexpectedly vanished",
    )
    return computed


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
            if row["stem"] in {"18", "19", "20", "21", "24", "25", "26", "31", "32", "33", "34", "35"}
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


def check_low_filtration_charts(charts, grades, lambda_e2):
    """Compare computed mod-two lambda E2 dimensions against E2..E8 chart entries and maps."""
    e2_chart = charts[2]
    e2_counts = Counter(bidegree(name) for name in e2_chart)
    for key in LAMBDA_LOW_FILTRATION_BIDEGREES:
        _require(
            e2_counts[key] == lambda_e2[key].dim_e2,
            f"E2 multiplicity at {key}: chart has {e2_counts[key]}, lambda computed {lambda_e2[key].dim_e2}",
        )
    for n in STEM_34_LOW_SPHERES:
        for f in (1, 2, 3):
            _require(
                e2_counts[(n, 34, f)] == lambda_e2[(n, 34, f)].dim_e2 == 0,
                f"Unexpected E2 class at S^{n} stem 34 filtration {f}",
            )

    for page in range(2, 9):
        chart = charts[page]
        for req_name in ("14_34_4", "15_34_4", "16_34_4_0", "16_34_4_1", "27_21_3", "31_19_3"):
            _require(req_name in chart, f"Missing {req_name} on page E{page}")
        _require(
            targets(chart["14_34_4"], "E") == ("15_34_4",),
            f"Page E{page}: 14_34_4 E != ('15_34_4',)",
        )
        _require(
            targets(chart["15_34_4"], "E") == ("16_34_4_0",),
            f"Page E{page}: 15_34_4 E != ('16_34_4_0',)",
        )
        _require(
            targets(chart["14_34_4"], "H") == ("27_21_3",),
            f"Page E{page}: 14_34_4 H != ('27_21_3',)",
        )
        _require(
            targets(chart["16_34_4_1"], "H") == ("31_19_3",),
            f"Page E{page}: 16_34_4_1 H != ('31_19_3',)",
        )
        _require(
            targets(chart["15_34_4"], "H") == (),
            f"Page E{page}: 15_34_4 H expected empty",
        )
        _require(
            targets(chart["16_34_4_0"], "H") == (),
            f"Page E{page}: 16_34_4_0 H expected empty",
        )

    expected_e8_minima = {10: 6, 11: 6, 15: 4, 16: 4}
    for sphere, expected_min in expected_e8_minima.items():
        filtrations = [bidegree(name)[2] for name in grades[sphere, 34]]
        _require(
            bool(filtrations) and min(filtrations) == expected_min,
            f"E8 stem-34 minimum on S^{sphere}: expected {expected_min}, got {filtrations}",
        )


def main():
    if not __debug__:
        raise SystemExit("Chart verification needs assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing E2_76.csv through E8_76.csv")
    args = parser.parse_args()
    lambda_e2 = verify_lambda_low_filtration()
    charts = {
        r: read_chart(args.directory / f"E{r}_76.csv", digest)
        for r, digest in enumerate(CHART_BLOBS, start=2)
    }
    grades = defaultdict(list)
    for name in charts[8]:
        grades[bidegree(name)[:2]].append(name)

    check_tails(charts)
    check_low_filtration_charts(charts, grades, lambda_e2)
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
