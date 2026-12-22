"""Replay filtration and suspension checks on Baer's pinned Adams charts."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import csv
from dataclasses import dataclass
from functools import cache
from hashlib import sha1
from math import comb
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

STEM_33_FULL_BIDEGREES = (
    (31, 18, 2),
    (31, 18, 3),
    (31, 18, 4),
    (31, 18, 5),
    (14, 33, 4),
    (15, 33, 4),
    (15, 33, 5),
    (16, 33, 3),
    (16, 33, 4),
    (16, 33, 5),
)
STEM_33_INCOMING_ONLY_BIDEGREES = (
    (15, 33, 6),
    (16, 33, 6),
)
REP_ETA = frozenset({(11, 7)})
REP_XI = frozenset({(15, 11, 7)})
REP_X = frozenset({(15, 11, 7, 0)})
REP_S14_A = frozenset({(12, 7, 7, 7), (8, 7, 11, 7)})
REP_S15_B = frozenset({(6, 9, 11, 7), (10, 9, 7, 7), (14, 5, 7, 7)})
WITNESS_Y = frozenset({(15, 1, 1, 2), (15, 2, 2, 0), (15, 4, 0, 0), (19, 0, 0, 0)})


def _require(condition: bool, message: str = "") -> None:
    if not condition:
        raise AssertionError(message)


@dataclass(frozen=True)
class LambdaIncomingData:
    """Exact mod-two lambda-algebra incoming differential D_- : C_n(s+1,f-1) -> C_n(s,f)."""

    n: int
    stem: int
    filtration: int
    source_basis: tuple[tuple[int, ...], ...]
    middle_basis: tuple[tuple[int, ...], ...]
    source_index: dict[tuple[int, ...], int]
    middle_index: dict[tuple[int, ...], int]
    incoming_cols: tuple[int, ...]
    incoming_pivots: dict[int, int]
    incoming_pivots_with_comb: dict[int, tuple[int, int]]

    @property
    def source_dim(self) -> int:
        return len(self.source_basis)

    @property
    def middle_dim(self) -> int:
        return len(self.middle_basis)

    @property
    def rank_in(self) -> int:
        return len(self.incoming_pivots)


@dataclass(frozen=True)
class LambdaE2Data(LambdaIncomingData):
    """Exact mod-two lambda-algebra chain dimensions and ranks at one (n, s, f)."""

    target_basis: tuple[tuple[int, ...], ...]
    target_index: dict[tuple[int, ...], int]
    outgoing_pivots: dict[int, int]

    @property
    def target_dim(self) -> int:
        return len(self.target_basis)

    @property
    def rank_out(self) -> int:
        return len(self.outgoing_pivots)

    @property
    def dim_e2(self) -> int:
        return self.middle_dim - self.rank_out - self.rank_in


@dataclass(frozen=True)
class Stem33DoublingResult:
    """Computed E2 groups, incoming filtration-6 data, primitives, and functional witnesses."""

    full: dict[tuple[int, int, int], LambdaE2Data]
    incoming_f6: dict[tuple[int, int, int], LambdaIncomingData]
    primitive_y: frozenset[tuple[int, ...]]
    primitive_sy: frozenset[tuple[int, ...]]
    primitive_w: frozenset[tuple[int, ...]]
    functionals: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]]
    f6_ranks: dict[tuple[int, int, int], tuple[int, int, int]]


@cache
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


def _validate_words_in_space(
    words: Iterable[tuple[int, ...]],
    index: dict[tuple[int, ...], int],
    label: str = "Word",
) -> frozenset[tuple[int, ...]]:
    """Check membership of every raw word BEFORE XOR cancellation can hide malformed inputs."""
    raw = list(words)
    for word in raw:
        if word not in index:
            raise ValueError(f"{label} {word} is not in the stated basis.")
    return xor_terms(raw)


def encode_chain(
    words: Iterable[tuple[int, ...]], index: dict[tuple[int, ...], int]
) -> int:
    """Validate membership before XOR cancellation and encode into a bitset over ``index``."""
    reduced = _validate_words_in_space(words, index, label="Word")
    mask = 0
    for word in reduced:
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


def gf2_echelon_with_combinations(
    columns: Iterable[int],
) -> dict[int, tuple[int, int]]:
    """Exact column echelon over F_2 tracking source-column combinations for primitives."""
    pivots: dict[int, tuple[int, int]] = {}
    for col_idx, value in enumerate(columns):
        comb = 1 << col_idx
        while value:
            pivot = value.bit_length() - 1
            if pivot in pivots:
                piv_val, piv_comb = pivots[pivot]
                value ^= piv_val
                comb ^= piv_comb
            else:
                pivots[pivot] = (value, comb)
                break
    return pivots


def gf2_rcef(pivots: dict[int, int]) -> dict[int, int]:
    """Back-substitute column echelon pivots to Reduced Column Echelon Form over F_2."""
    rcef = dict(pivots)
    ordered = sorted(rcef)
    for i, pivot in enumerate(ordered):
        pivot_col = rcef[pivot]
        for higher in ordered[i + 1 :]:
            if (rcef[higher] >> pivot) & 1:
                rcef[higher] ^= pivot_col
    return rcef


def gf2_in_span(column: int, pivots: dict[int, int]) -> bool:
    while column:
        pivot = column.bit_length() - 1
        if pivot not in pivots:
            return False
        column ^= pivots[pivot]
    return True


def _indices_from_mask(mask: int) -> list[int]:
    indices: list[int] = []
    while mask:
        low = mask & -mask
        indices.append(low.bit_length() - 1)
        mask ^= low
    return indices


def compute_lambda_incoming(
    n: int, stem: int, filtration: int, *, verify_d_squared: bool = True
) -> LambdaIncomingData:
    """Compute exact incoming differential D_- : C_n(s+1,f-1) -> C_n(s,f) without outgoing matrix."""
    source = lambda_basis(n, stem + 1, filtration - 1)
    middle = lambda_basis(n, stem, filtration)
    source_index = {word: i for i, word in enumerate(source)}
    middle_index = {word: i for i, word in enumerate(middle)}

    incoming_cols: list[int] = []
    for word in source:
        terms = d1(word)
        _require(
            all(term in middle_index for term in terms),
            f"d1({word}) landed outside C_{n}({stem},{filtration})",
        )
        incoming_cols.append(encode_chain(terms, middle_index))
        if verify_d_squared:
            twice = lambda_differential(terms)
            _require(
                not twice,
                f"D_+ D_-({word}) != 0 in C_{n}({stem},{filtration}): {twice}",
            )

    pivots_with_comb = gf2_echelon_with_combinations(incoming_cols)
    incoming_pivots = {p: val for p, (val, _) in pivots_with_comb.items()}
    return LambdaIncomingData(
        n=n,
        stem=stem,
        filtration=filtration,
        source_basis=source,
        middle_basis=middle,
        source_index=source_index,
        middle_index=middle_index,
        incoming_cols=tuple(incoming_cols),
        incoming_pivots=incoming_pivots,
        incoming_pivots_with_comb=pivots_with_comb,
    )


def compute_lambda_e2(n: int, stem: int, filtration: int) -> LambdaE2Data:
    """Compute exact C_n(s+1,f-1) -> C_n(s,f) -> C_n(s-1,f+1) ranks and verify D_+ D_- = 0."""
    incoming = compute_lambda_incoming(n, stem, filtration, verify_d_squared=True)
    target = lambda_basis(n, stem - 1, filtration + 1)
    target_index = {word: i for i, word in enumerate(target)}

    outgoing_cols: list[int] = []
    for word in incoming.middle_basis:
        terms = d1(word)
        _require(
            all(term in target_index for term in terms),
            f"d1({word}) landed outside C_{n}({stem - 1},{filtration + 1})",
        )
        outgoing_cols.append(encode_chain(terms, target_index))

    outgoing_pivots = gf2_echelon(outgoing_cols)
    return LambdaE2Data(
        n=n,
        stem=stem,
        filtration=filtration,
        source_basis=incoming.source_basis,
        middle_basis=incoming.middle_basis,
        source_index=incoming.source_index,
        middle_index=incoming.middle_index,
        incoming_cols=incoming.incoming_cols,
        incoming_pivots=incoming.incoming_pivots,
        incoming_pivots_with_comb=incoming.incoming_pivots_with_comb,
        target_basis=target,
        target_index=target_index,
        outgoing_pivots=outgoing_pivots,
    )


def right_h0(
    chain: Iterable[tuple[int, ...]], power: int = 1
) -> frozenset[tuple[int, ...]]:
    """Right multiplication R^power by lambda_0 (append ``power`` zeros on the right)."""
    if power < 0:
        raise ValueError(f"power must be nonnegative, got {power}")
    if power == 0:
        return xor_terms(chain)
    suffix = (0,) * power
    return xor_terms(word + suffix for word in xor_terms(chain))


def hopf_section(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Linear section S of H_n: prefix m = n - 1 to words in C_{2n-1}."""
    if n < 2:
        raise ValueError(f"hopf_section requires n >= 2, got {n}")
    lead = n - 1
    max_tail_first = 2 * lead
    raw = list(chain)
    for word in raw:
        if word and word[0] > max_tail_first:
            raise ValueError(
                f"Tail word {word} exceeds C_{2 * n - 1} first-index bound {max_tail_first}."
            )
        for a, b in zip(word, word[1:]):
            if b > 2 * a:
                raise ValueError(f"Tail word {word} is not admissible.")
    return xor_terms((lead,) + word for word in xor_terms(raw))


def suspend_chain(
    chain: Iterable[tuple[int, ...]], target_n: int
) -> frozenset[tuple[int, ...]]:
    """Include admissible words into C_{target_n} by raising the first-index bound."""
    raw = list(chain)
    for word in raw:
        if word and word[0] > target_n - 1:
            raise ValueError(f"Word {word} exceeds first-index bound {target_n - 1}.")
    return xor_terms(raw)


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


def verify_hopf_section_criterion(min_n: int = 2, max_n: int = 65) -> None:
    """Verify d(m) = 0 iff n = m + 1 is a power of two for min_n <= n <= max_n."""
    for n in range(min_n, max_n + 1):
        m = n - 1
        empty_basis = lambda_basis(2 * n - 1, 0, 0)
        _require(empty_basis == ((),), f"Expected empty word basis at S^{2*n-1}(0,0)")
        unique_lift_basis = lambda_basis(n, m, 1)
        _require(unique_lift_basis == ((m,),), f"Unexpected lift basis at S^{n}({m},1)")
        _require(lambda_basis(n, m + 1, 0) == (), f"Unexpected incoming basis at S^{n}({m+1},0)")

        lifted = hopf_section(n, empty_basis)
        _require(lifted == frozenset({(m,)}), f"S(()) != ({m},) for n={n}")
        _require(hopf_map(n, lifted) == frozenset({()}), f"H_{n}(S(())) != ()")

        dm = d1((m,))
        is_power_of_two = (n & (n - 1)) == 0
        if is_power_of_two:
            _require(not dm, f"Expected d({m})=0 for power of two n={n}, got {dm}")
        else:
            j = n & -n
            _require(1 <= j <= m // 2, f"Expected j=2^v2({n})={j} <= {m//2}")
            _require(comb(m - j, j) % 2 == 1, f"Expected odd C({m-j},{j}) for n={n}")
            _require((m - j, j - 1) in dm, f"Expected ({m-j},{j-1}) in d({m}) for n={n}")
            c_prev = set(lambda_basis(n - 1, m - 1, 2))
            _require(dm.issubset(c_prev), f"d({m}) not contained in C_{n-1}({m-1},2)")
            _require(
                lambda_differential(lifted) != hopf_section(n, lambda_differential(empty_basis)),
                f"Expected dS(()) != Sd(()) for non-power-of-two n={n}",
            )


def verify_stem33_chain_identities() -> None:
    """Verify E, H_16, S, R chain identities, disjoint split on S^16, H_15 checks, and n=15 failure."""
    # Check disjoint decomposition and E, H_16, S, R identities on stem-33 source and middle bases.
    s16_spaces = (
        (34, 2),
        (33, 3),
        (34, 3),
        (33, 4),
        (34, 4),
        (33, 5),
        (34, 5),
        (33, 6),
    )
    for stem, filt in s16_spaces:
        c16 = lambda_basis(16, stem, filt)
        c15 = lambda_basis(15, stem, filt)
        c31 = lambda_basis(31, stem - 15, filt - 1)

        low_words = [w for w in c16 if w and w[0] < 15]
        high_words = [w for w in c16 if w and w[0] == 15]
        _require(set(low_words) == set(c15), f"Low words mismatch at S^16({stem},{filt})")
        _require(
            set(high_words) == set(hopf_section(16, c31)),
            f"High words mismatch at S^16({stem},{filt})",
        )
        _require(
            len(low_words) + len(high_words) == len(c16)
            and set(low_words).isdisjoint(high_words),
            f"Disjoint split failed at S^16({stem},{filt})",
        )

        # Avoid computing d1 on the 24,091-word filtration-6 middle basis (only incoming used there).
        check_diff = filt < 6 or stem == 34

        for w in c15:
            ew = suspend_chain((w,), 16)
            _require(hopf_map(16, ew) == frozenset(), f"H_16 E({w}) != 0")
            _require(
                right_h0(ew) == suspend_chain(right_h0((w,)), 16),
                f"R E != E R on {w}",
            )
            if check_diff:
                _require(
                    lambda_differential(ew) == suspend_chain(lambda_differential((w,)), 16),
                    f"d E != E d on {w}",
                )

        for w in c31:
            sw = hopf_section(16, (w,))
            _require(hopf_map(16, sw) == frozenset({w}), f"H_16 S({w}) != {w}")
            _require(
                right_h0(sw) == hopf_section(16, right_h0((w,))),
                f"R S != S R on {w}",
            )
            if check_diff:
                _require(
                    lambda_differential(sw) == hopf_section(16, lambda_differential((w,))),
                    f"d S != S d on {w}",
                )

        for w in c16:
            _require(
                right_h0(hopf_map(16, (w,))) == hopf_map(16, right_h0((w,))),
                f"R H_16 != H_16 R on {w}",
            )
            if check_diff:
                _require(
                    hopf_map(16, d1(w)) == lambda_differential(hopf_map(16, (w,))),
                    f"H_16 d != d H_16 on {w}",
                )
                _require(
                    right_h0(d1(w)) == lambda_differential(right_h0((w,))),
                    f"R d != d R on {w}",
                )

    # Check H_15 chain-map identity on the S^15 bases used in section 3.
    for stem, filt in ((34, 3), (33, 4), (34, 4), (33, 5), (34, 5)):
        c15 = lambda_basis(15, stem, filt)
        tgt_out = set(lambda_basis(29, stem - 15, filt))
        for w in c15:
            lhs = hopf_map(15, d1(w))
            rhs = lambda_differential(hopf_map(15, (w,)))
            _require(lhs == rhs, f"H_15 d != d H_15 on {w}")
            _require(lhs.issubset(tgt_out), f"H_15 d({w}) outside C_29({stem - 15},{filt})")

    # Actual failure of d S = S d at n = 15 (both on the empty word and on u = (5, 7, 7)).
    s15_empty = hopf_section(15, ((),))
    _require(s15_empty == frozenset({(14,)}), "S_15(()) != (14,)")
    _require(
        lambda_differential(s15_empty) == frozenset({(13, 0), (11, 2), (7, 6)})
        and hopf_section(15, lambda_differential(((),))) == frozenset(),
        "Expected d S_15(()) != S_15 d(())",
    )
    s15_u = hopf_section(15, REP_U)
    _require(
        lambda_differential(s15_u) != hopf_section(15, lambda_differential(REP_U)),
        "Expected d S_15(u) != S_15 d(u) at n=15",
    )


def verify_primitive_witness(
    data: LambdaIncomingData,
    raw_primitive: Iterable[tuple[int, ...]],
    raw_target: Iterable[tuple[int, ...]],
) -> frozenset[tuple[int, ...]]:
    """Check membership BEFORE cancellation and independently verify d(primitive) == target."""
    primitive = _validate_words_in_space(raw_primitive, data.source_index, label="Primitive word")
    target = _validate_words_in_space(raw_target, data.middle_index, label="Target word")
    actual = lambda_differential(primitive)
    _require(
        actual == target,
        f"Primitive witness failed in C_{data.n}({data.stem},{data.filtration}): "
        f"d(primitive) has {len(actual)} terms, target has {len(target)} terms.",
    )
    return primitive


def find_boundary_primitive(
    data: LambdaIncomingData, raw_target: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]] | None:
    """Find an explicit admissible source primitive W with d(W) == target, or None if not a boundary."""
    target = _validate_words_in_space(raw_target, data.middle_index, label="Target word")
    value = encode_chain(target, data.middle_index)
    comb = 0
    while value:
        pivot = value.bit_length() - 1
        if pivot not in data.incoming_pivots_with_comb:
            return None
        piv_val, piv_comb = data.incoming_pivots_with_comb[pivot]
        value ^= piv_val
        comb ^= piv_comb
    primitive = frozenset(data.source_basis[i] for i in _indices_from_mask(comb))
    return verify_primitive_witness(data, primitive, target)


def verify_functional_witnesses(
    data: LambdaIncomingData,
    raw_functionals: Iterable[Iterable[tuple[int, ...]]],
    raw_cycles: Iterable[Iterable[tuple[int, ...]]],
) -> tuple[frozenset[tuple[int, ...]], ...]:
    """Independently verify l_i D_- = 0 on EVERY original incoming column and l_i(c_j) = delta_{ij}."""
    func_list = [
        _validate_words_in_space(f, data.middle_index, label="Functional word")
        for f in raw_functionals
    ]
    cycle_list = [
        _validate_words_in_space(c, data.middle_index, label="Cycle word")
        for c in raw_cycles
    ]
    _require(
        len(func_list) == len(cycle_list),
        f"Expected {len(cycle_list)} functionals, got {len(func_list)}.",
    )
    cycle_masks: list[int] = []
    for cyc in cycle_list:
        diff = lambda_differential(cyc)
        _require(
            not diff,
            f"Candidate {sorted(cyc)} is not a cycle: d = {sorted(diff)}",
        )
        cycle_masks.append(encode_chain(cyc, data.middle_index))

    func_masks = [encode_chain(f, data.middle_index) for f in func_list]
    for i, fmask in enumerate(func_masks):
        for col_idx, col_mask in enumerate(data.incoming_cols):
            if (fmask & col_mask).bit_count() % 2 != 0:
                raise AssertionError(
                    f"Functional {i} failed l_i D_- = 0 on incoming word "
                    f"{data.source_basis[col_idx]} in C_{data.n}({data.stem},{data.filtration})."
                )
        for j, cmask in enumerate(cycle_masks):
            expected = 1 if i == j else 0
            actual = (fmask & cmask).bit_count() % 2
            if actual != expected:
                raise AssertionError(
                    f"Functional {i} pairing with cycle {j} was {actual}, expected {expected}."
                )
    return tuple(func_list)


def compute_functional_witnesses(
    data: LambdaIncomingData,
    raw_cycles: Iterable[Iterable[tuple[int, ...]]],
    *,
    rcef: dict[int, int] | None = None,
) -> tuple[frozenset[tuple[int, ...]], ...]:
    """Construct and independently verify dual linear functionals l_i with l_i D_- = 0 and l_i(c_j) = delta_{ij}."""
    cycle_list = [
        _validate_words_in_space(c, data.middle_index, label="Cycle word")
        for c in raw_cycles
    ]
    cycle_masks: list[int] = []
    for cyc in cycle_list:
        diff = lambda_differential(cyc)
        _require(
            not diff,
            f"Candidate {sorted(cyc)} is not a cycle: d = {sorted(diff)}",
        )
        cycle_masks.append(encode_chain(cyc, data.middle_index))

    k = len(cycle_masks)
    if k == 0:
        return ()

    rcef_map = rcef if rcef is not None else gf2_rcef(data.incoming_pivots)

    # Reduce each cycle against RCEF so bit q (for non-pivot q) equals v_q(c_j).
    residuals: list[int] = []
    for cmask in cycle_masks:
        res = cmask
        for p, pcol in rcef_map.items():
            if (res >> p) & 1:
                res ^= pcol
        residuals.append(res)

    # Column-echelon the residuals to select k independent non-pivot rows q_0..q_{k-1}.
    res_pivots = gf2_echelon(residuals)
    _require(
        len(res_pivots) == k,
        f"Cycles are dependent modulo im(D_-) in C_{data.n}({data.stem},{data.filtration}): "
        f"independent count {len(res_pivots)} < {k}.",
    )
    qs = sorted(res_pivots)

    # Invert the k x k pairing matrix B[a, b] = v_{q_a}(c_b) over F_2.
    aug: list[list[int]] = []
    for a, q in enumerate(qs):
        row = 0
        for b in range(k):
            if (residuals[b] >> q) & 1:
                row |= 1 << b
        aug.append([row, 1 << a])
    for col in range(k):
        piv_row = next(r for r in range(col, k) if (aug[r][0] >> col) & 1)
        aug[col], aug[piv_row] = aug[piv_row], aug[col]
        for r in range(k):
            if r != col and ((aug[r][0] >> col) & 1):
                aug[r][0] ^= aug[col][0]
                aug[r][1] ^= aug[col][1]

    # Build sparse basis functionals v_q in ker(D_-^T) directly from RCEF bit q.
    vq_masks: dict[int, int] = {}
    for q in qs:
        mask = 1 << q
        for p, pcol in rcef_map.items():
            if (pcol >> q) & 1:
                mask |= 1 << p
        vq_masks[q] = mask

    functionals: list[frozenset[tuple[int, ...]]] = []
    for i in range(k):
        inv_row = aug[i][1]
        fmask = 0
        for a, q in enumerate(qs):
            if (inv_row >> a) & 1:
                fmask ^= vq_masks[q]
        functionals.append(
            frozenset(data.middle_basis[idx] for idx in _indices_from_mask(fmask))
        )

    return verify_functional_witnesses(data, functionals, cycle_list)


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
    data: LambdaIncomingData,
    left: Iterable[tuple[int, ...]],
    right: Iterable[tuple[int, ...]],
) -> bool:
    """Return True iff left and right differ by an element of im(D_-)."""
    left_set = _validate_words_in_space(left, data.middle_index, label="Left chain word")
    right_set = _validate_words_in_space(right, data.middle_index, label="Right chain word")
    diff = left_set ^ right_set
    mask = encode_chain(diff, data.middle_index)
    return gf2_in_span(mask, data.incoming_pivots)


def rank_with_extra_cycles(
    data: LambdaIncomingData, cycles: Iterable[Iterable[tuple[int, ...]]]
) -> int:
    """Validate membership BEFORE cancellation, verify cycle condition, and return rank(im D_- + cycles)."""
    masks: list[int] = []
    for chain in cycles:
        reduced = _validate_words_in_space(
            chain,
            data.middle_index,
            label=f"Candidate word in C_{data.n}({data.stem},{data.filtration})",
        )
        diff = lambda_differential(reduced)
        _require(
            not diff,
            f"Candidate {sorted(reduced)} is not a cycle: d = {sorted(diff)}",
        )
        masks.append(encode_chain(reduced, data.middle_index))
    return len(gf2_echelon(masks, initial_pivots=data.incoming_pivots))


def verify_stem33_doubling() -> Stem33DoublingResult:
    """Compute and certify the stem-33 algebraic Hopf section, doubling products, and witnesses."""
    verify_hopf_section_criterion(2, 65)
    verify_stem33_chain_identities()

    full: dict[tuple[int, int, int], LambdaE2Data] = {}
    for n, s, f in STEM_33_FULL_BIDEGREES:
        full[(n, s, f)] = compute_lambda_e2(n, s, f)

    incoming_f6: dict[tuple[int, int, int], LambdaIncomingData] = {}
    for n, s, f in STEM_33_INCOMING_ONLY_BIDEGREES:
        incoming_f6[(n, s, f)] = compute_lambda_incoming(
            n, s, f, verify_d_squared=False
        )

    # Verify cycle conditions and map values for eta, xi, X, A, B, and R-powers.
    _require(REP_XI == hopf_section(16, REP_ETA), "xi != S(eta)")
    _require(REP_X == right_h0(REP_XI), "X != R(xi)")
    for label, ch in (
        ("eta", REP_ETA),
        ("xi", REP_XI),
        ("A", REP_S14_A),
        ("B", REP_S15_B),
        ("R^2 A", right_h0(REP_S14_A, 2)),
        ("R^2 B", right_h0(REP_S15_B, 2)),
        ("R^3 eta", right_h0(REP_ETA, 3)),
        ("R^3 xi", right_h0(REP_XI, 3)),
    ):
        _require(not lambda_differential(ch), f"d({label}) != 0")

    _require(hopf_map(16, REP_XI) == REP_ETA, "H_16(xi) != eta")
    _require(hopf_map(15, REP_S14_A) == frozenset(), "H_15(A) != 0")
    _require(hopf_map(15, REP_S15_B) == REP_U, "H_15(B) != u")

    # Certify [u] != 0 on S^29(19, 3) with a verified functional witness.
    d29_19_3 = compute_lambda_e2(29, 19, 3)
    functionals: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]] = {}
    functionals[(29, 19, 3)] = compute_functional_witnesses(d29_19_3, [REP_U])

    # 1. S^31 stem 18: eta, R eta, R^2 eta nonzero; dY = R^3 eta; d(SY) = R^3 xi.
    r_eta = right_h0(REP_ETA, 1)
    r2_eta = right_h0(REP_ETA, 2)
    r3_eta = right_h0(REP_ETA, 3)
    r_xi = REP_X
    r2_xi = right_h0(REP_XI, 2)
    r3_xi = right_h0(REP_XI, 3)

    functionals[(31, 18, 2)] = compute_functional_witnesses(full[(31, 18, 2)], [REP_ETA])
    functionals[(31, 18, 3)] = compute_functional_witnesses(full[(31, 18, 3)], [r_eta])
    functionals[(31, 18, 4)] = compute_functional_witnesses(full[(31, 18, 4)], [r2_eta])

    # Verify explicit 4-term Y even if elimination gives another primitive, and also check elimination.
    primitive_y = verify_primitive_witness(full[(31, 18, 5)], WITNESS_Y, r3_eta)
    elim_y = find_boundary_primitive(full[(31, 18, 5)], r3_eta)
    _require(elim_y is not None, "Elimination failed to find primitive for R^3 eta")
    _require(full[(31, 18, 5)].dim_e2 == 1, "Expected dim E_2(S^31, 18, 5) == 1")

    primitive_sy = verify_primitive_witness(
        incoming_f6[(16, 33, 6)], hopf_section(16, WITNESS_Y), r3_xi
    )

    # S^16 filtration 3: xi generates; confirm functional witnesses on xi, R xi, R^2 xi.
    functionals[(16, 33, 3)] = compute_functional_witnesses(full[(16, 33, 3)], [REP_XI])
    # Also verify the small 2-term example functional {(15, 11, 7), (15, 15, 3)} detects xi.
    verify_functional_witnesses(
        full[(16, 33, 3)],
        [frozenset({(15, 11, 7), (15, 15, 3)})],
        [REP_XI],
    )
    compute_functional_witnesses(full[(16, 33, 4)], [r_xi])
    compute_functional_witnesses(full[(16, 33, 5)], [r2_xi])

    # 2. S^14(33,4) generated by [A]; S^15(33,4) basis [A],[B]; S^15(33,5) basis [RA],[RB].
    d14_4 = full[(14, 33, 4)]
    _require(rank_with_extra_cycles(d14_4, [REP_S14_A]) == d14_4.rank_in + 1)
    functionals[(14, 33, 4)] = compute_functional_witnesses(d14_4, [REP_S14_A])

    a15 = suspend_chain(REP_S14_A, 15)
    b15 = REP_S15_B
    d15_4 = full[(15, 33, 4)]
    _require(rank_with_extra_cycles(d15_4, [a15, b15]) == d15_4.rank_in + 2)
    functionals[(15, 33, 4)] = compute_functional_witnesses(d15_4, [a15, b15])

    ra15 = right_h0(a15, 1)
    rb15 = right_h0(b15, 1)
    d15_5 = full[(15, 33, 5)]
    _require(rank_with_extra_cycles(d15_5, [ra15, rb15]) == d15_5.rank_in + 2)
    functionals[(15, 33, 5)] = compute_functional_witnesses(d15_5, [ra15, rb15])

    # S^15(33,6): find W with dW = R^2 B and certify [R^2 A] != 0.
    r2a = right_h0(REP_S14_A, 2)
    r2b = right_h0(REP_S15_B, 2)
    inc15_6 = incoming_f6[(15, 33, 6)]
    r15_a = rank_with_extra_cycles(inc15_6, [r2a])
    r15_ab = rank_with_extra_cycles(inc15_6, [r2a, r2b])
    _require(r15_a == inc15_6.rank_in + 1 and r15_ab == r15_a)
    primitive_w = find_boundary_primitive(inc15_6, r2b)
    _require(primitive_w is not None, "Failed to find primitive W for R^2 B in C_15(34, 5)")
    functionals[(15, 33, 6)] = compute_functional_witnesses(inc15_6, [r2a])
    # Certify the other class over [u], namely [B + A], has nonzero R^2 image equal to [R^2 A].
    verify_functional_witnesses(inc15_6, functionals[(15, 33, 6)], [right_h0(b15 ^ a15, 2)])

    # 3. S^16(33,4): ordered basis [X+A], [A], [B]; S^16(33,5): [R(X+A)], [RA], [RB] (3 of 4).
    a16 = suspend_chain(REP_S14_A, 16)
    b16 = suspend_chain(REP_S15_B, 16)
    x_plus_a = REP_X ^ a16
    _require(REP_X == (x_plus_a ^ a16), "X != (X + A) + A")

    d16_4 = full[(16, 33, 4)]
    _require(rank_with_extra_cycles(d16_4, [x_plus_a, a16, b16]) == d16_4.rank_in + 3)
    functionals[(16, 33, 4)] = compute_functional_witnesses(d16_4, [x_plus_a, a16, b16])

    rx_plus_a = right_h0(x_plus_a, 1)
    ra16 = right_h0(a16, 1)
    rb16 = right_h0(b16, 1)
    d16_5 = full[(16, 33, 5)]
    _require(rank_with_extra_cycles(d16_5, [rx_plus_a, ra16, rb16]) == d16_5.rank_in + 3)
    functionals[(16, 33, 5)] = compute_functional_witnesses(d16_5, [rx_plus_a, ra16, rb16])

    # S^16(33,6): [R^2(X+A)] = [R^2 A] != 0 and [R^2 X] = 0 via d(SY) = R^2 X.
    inc16_6 = incoming_f6[(16, 33, 6)]
    r16_a = rank_with_extra_cycles(inc16_6, [r2a])
    r16_ab = rank_with_extra_cycles(inc16_6, [r2a, r2b])
    _require(r16_a == inc16_6.rank_in + 1 and r16_ab == r16_a)
    r2_x_plus_a = right_h0(x_plus_a, 2)
    _require(r2_x_plus_a ^ r2a == r3_xi, "R^2(X+A) + R^2 A != R^2 X")
    _require(equal_mod_boundaries(inc16_6, r2_x_plus_a, r2a), "[R^2(X+A)] != [R^2 A]")
    _require(equal_mod_boundaries(inc16_6, r3_xi, ()), "[R^2 X] != 0")
    verify_primitive_witness(inc16_6, suspend_chain(primitive_w, 16), r2b)
    functionals[(16, 33, 6)] = compute_functional_witnesses(inc16_6, [r2a])
    verify_functional_witnesses(inc16_6, functionals[(16, 33, 6)], [r2_x_plus_a])

    f6_ranks = {
        (15, 33, 6): (inc15_6.rank_in, r15_a, r15_ab),
        (16, 33, 6): (inc16_6.rank_in, r16_a, r16_ab),
    }
    return Stem33DoublingResult(
        full=full,
        incoming_f6=incoming_f6,
        primitive_y=primitive_y,
        primitive_sy=primitive_sy,
        primitive_w=primitive_w,
        functionals=functionals,
        f6_ranks=f6_ranks,
    )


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


def _require_chart_map(
    chart: dict[str, dict[str, str]],
    page: int,
    source: str,
    column: str,
    expected_targets: tuple[str, ...],
    expected_bidegrees: dict[str, tuple[int, int, int]],
    *,
    mod2_sum: bool = False,
) -> None:
    """Verify source and every named target exist with exact bidegrees and matching map column."""
    _require(source in chart, f"Page E{page}: missing source row {source}")
    actual = targets(chart[source], column)
    if mod2_sum:
        _require(
            sorted(actual) == sorted(expected_targets),
            f"Page E{page}: {source}.{column} = {actual}, expected mod-2 sum {expected_targets}",
        )
    else:
        _require(
            actual == expected_targets,
            f"Page E{page}: {source}.{column} = {actual}, expected {expected_targets}",
        )
    for tgt in expected_targets:
        _require(tgt in chart, f"Page E{page}: missing named target row {tgt}")
        _require(
            bidegree(tgt) == expected_bidegrees[tgt],
            f"Page E{page}: target {tgt} bidegree {bidegree(tgt)} != {expected_bidegrees[tgt]}",
        )


def check_stem33_doubling_charts(charts, stem33: Stem33DoublingResult) -> None:
    """Compare the 10 full stem-33/18 E2 counts and page-by-page E2..E8 graded maps."""
    e2_counts = Counter(bidegree(name) for name in charts[2])
    for key in STEM_33_FULL_BIDEGREES:
        _require(
            e2_counts[key] == stem33.full[key].dim_e2,
            f"E2 multiplicity at {key}: chart has {e2_counts[key]}, lambda computed {stem33.full[key].dim_e2}",
        )

    for page in range(2, 9):
        chart = charts[page]
        t_16_6 = "16_33_6_1" if page == 2 else "16_33_6"
        t_31_4 = "31_18_4_1" if page == 2 else "31_18_4"
        t_15_6 = "15_33_6_0" if page == 2 else "15_33_6"
        t_16_5_susp = "16_33_5_3" if page == 2 else "16_33_5_2"

        bidegs = {
            "31_18_2": (31, 18, 2),
            "31_18_3": (31, 18, 3),
            t_31_4: (31, 18, 4),
            "29_19_3": (29, 19, 3),
            "14_33_4": (14, 33, 4),
            "15_33_4_0": (15, 33, 4),
            "15_33_4_1": (15, 33, 4),
            "15_33_5_0": (15, 33, 5),
            "15_33_5_1": (15, 33, 5),
            t_15_6: (15, 33, 6),
            "16_33_3": (16, 33, 3),
            "16_33_4_0": (16, 33, 4),
            "16_33_4_1": (16, 33, 4),
            "16_33_4_2": (16, 33, 4),
            "16_33_5_0": (16, 33, 5),
            "16_33_5_1": (16, 33, 5),
            t_16_5_susp: (16, 33, 5),
            t_16_6: (16, 33, 6),
        }
        for name, expected_bd in bidegs.items():
            _require(name in chart, f"Page E{page}: missing row {name}")
            _require(bidegree(name) == expected_bd, f"Page E{page}: row {name} bidegree mismatch")

        # Bullet 1: 16_33_3 Hopf target and branching h0 products into filtration 6.
        _require_chart_map(chart, page, "16_33_3", "H", ("31_18_2",), bidegs)
        _require_chart_map(
            chart,
            page,
            "16_33_3",
            "h0target",
            ("16_33_4_0", "16_33_4_1"),
            bidegs,
            mod2_sum=True,
        )
        for i in (0, 1):
            _require_chart_map(chart, page, f"16_33_4_{i}", "h0target", (f"16_33_5_{i}",), bidegs)
            _require_chart_map(chart, page, f"16_33_5_{i}", "h0target", (t_16_6,), bidegs)

        # Bullet 2: S^14 -> S^15 -> S^16 suspensions, H_15, and products (including empty 15_33_5_1).
        _require_chart_map(chart, page, "14_33_4", "E", ("15_33_4_0",), bidegs)
        _require_chart_map(chart, page, "15_33_4_1", "H", ("29_19_3",), bidegs)
        for i in (0, 1):
            _require_chart_map(chart, page, f"15_33_4_{i}", "h0target", (f"15_33_5_{i}",), bidegs)
            _require_chart_map(chart, page, f"15_33_4_{i}", "E", (f"16_33_4_{i + 1}",), bidegs)
        _require_chart_map(chart, page, "15_33_5_0", "h0target", (t_15_6,), bidegs)
        _require_chart_map(chart, page, "15_33_5_1", "h0target", (), bidegs)
        _require_chart_map(chart, page, "15_33_5_1", "E", (t_16_5_susp,), bidegs)
        _require_chart_map(chart, page, "16_33_4_2", "h0target", (t_16_5_susp,), bidegs)

        # Bullet 3: S^31 tower and H_16 images at filtrations 4 and 5.
        _require_chart_map(chart, page, "31_18_2", "h0target", ("31_18_3",), bidegs)
        _require_chart_map(chart, page, "31_18_3", "h0target", (t_31_4,), bidegs)
        _require_chart_map(chart, page, "16_33_5_0", "H", (t_31_4,), bidegs)
        _require_chart_map(chart, page, "16_33_4_0", "H", ("31_18_3",), bidegs)


def format_stem33_witnesses(stem33: Stem33DoublingResult) -> str:
    """Format deterministic primitives and functional witness summary for CLI inspection."""
    lines = [
        "Verified stem-33 mod-two lambda-algebra witnesses:",
        f"  Y in C_31(19,4) with dY = R^3 eta ({len(stem33.primitive_y)} terms): {sorted(stem33.primitive_y)}",
        f"  SY in C_16(34,5) with d(SY) = R^3 xi ({len(stem33.primitive_sy)} terms): {sorted(stem33.primitive_sy)}",
        f"  W in C_15(34,5) with dW = R^2 B ({len(stem33.primitive_w)} terms): {sorted(stem33.primitive_w)}",
        f"  Functional for xi in C_16(33,3) ({len(stem33.functionals[(16, 33, 3)][0])} terms): "
        f"{sorted(stem33.functionals[(16, 33, 3)][0])}",
        "  Verified functional witness counts (all checked against every original incoming column):",
    ]
    for key in sorted(stem33.functionals):
        sizes = [len(f) for f in stem33.functionals[key]]
        lines.append(f"    {key}: {len(sizes)} functional(s), support sizes {sizes}")
    return "\n".join(lines)


def main(argv: list[str] | None = None):
    if not __debug__:
        raise SystemExit("Chart verification needs assertions. Run Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        help="directory containing E2_76.csv through E8_76.csv",
    )
    parser.add_argument(
        "--print-witnesses",
        action="store_true",
        help="deterministically regenerate and print the stem-33 primitives and witness summary",
    )
    args = parser.parse_args(argv)
    if args.directory is None and not args.print_witnesses:
        parser.error("directory is required unless --print-witnesses is given")

    stem33 = verify_stem33_doubling()
    if args.directory is None:
        print(format_stem33_witnesses(stem33))
        return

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
    check_stem33_doubling_charts(charts, stem33)
    check_stem_33(charts, grades)
    check_stem_34(charts, grades)
    check_s15_extension(charts, grades)
    check_s16_extension(charts, grades)
    if args.print_witnesses:
        print(format_stem33_witnesses(stem33))
    print("Verified chart inputs for:")
    print("  pi_43(S^10) at 2: Z/4 + (Z/2)^3")
    print("  pi_44(S^11) at 2: Z/8 + (Z/2)^4")
    print("  pi_44(S^10) at 2: Z/8 + (Z/2)^3")
    print("  pi_48(S^15) at 2: Z/8 + Z/4 + (Z/2)^4")
    print("  pi_49(S^16) at 2: Z/8 + Z/8 + Z/4 + (Z/2)^5 (order 2^13)")
    print("The extension proof is in docs/research/unstable_sphere_groups_at_two.md.")


if __name__ == "__main__":
    main()
