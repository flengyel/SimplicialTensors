"""Replay filtration and suspension checks on Baer's pinned Adams charts."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
import csv
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha1
import io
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

S15_LIFTING_FULL_BIDEGREES = (
    (27, 20, 4),
    (27, 20, 5),
    (29, 19, 3),
    (29, 19, 4),
    (29, 20, 4),
    (14, 33, 5),
)
S15_LIFTING_INCOMING_ONLY_BIDEGREES = (
    (14, 33, 6),
    (15, 33, 6),
)
REP_T29 = frozenset({(5, 8, 7), (5, 7, 8), (6, 7, 7)})
REP_L29 = frozenset({(5, 7, 9), (5, 8, 8), (6, 7, 8), (6, 8, 7)})
REP_G27 = frozenset({(3, 5, 9, 3), (5, 3, 5, 7), (5, 9, 3, 3), (6, 6, 5, 3)})
EXPECTED_Z14 = frozenset(
    {
        (6, 9, 11, 7, 0),
        (7, 6, 5, 7, 8),
        (7, 6, 5, 8, 7),
        (7, 6, 6, 7, 7),
        (10, 9, 7, 7, 0),
        (11, 3, 5, 7, 7),
    }
)
DETECTOR_G = frozenset({(2, 3, 6, 9), (3, 5, 9, 3)})
DETECTOR_H14_P = frozenset(
    {
        (1, 2, 3, 5, 9),
        (2, 3, 5, 7, 3),
        (2, 3, 5, 8, 2),
        (2, 3, 6, 9, 0),
        (3, 4, 7, 3, 3),
        (3, 4, 7, 4, 2),
        (3, 5, 9, 2, 1),
        (3, 5, 9, 3, 0),
    }
)
BATCH10_PRIMITIVE_Q = frozenset(
    {
        (3, 5, 9, 4),
        (3, 5, 10, 3),
        (3, 6, 5, 7),
        (3, 6, 9, 3),
        (4, 5, 9, 3),
        (5, 3, 5, 8),
        (5, 3, 6, 7),
        (5, 4, 5, 7),
        (5, 8, 5, 3),
        (5, 9, 3, 4),
        (5, 9, 4, 3),
        (5, 10, 3, 3),
        (6, 3, 5, 7),
        (6, 6, 5, 4),
        (6, 6, 6, 3),
        (6, 9, 3, 3),
    }
)
S14_PRODUCTS_ACCEPTANCE_BIDEGREES = (
    (27, 21, 4),
    (27, 20, 6),
    (27, 20, 7),
    (14, 33, 6),
    (14, 33, 7),
    (14, 33, 8),
)
_MAX_D1_CACHE = 131_072
_MAX_REDUCE_CACHE = 262_144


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


@dataclass(frozen=True)
class S15LiftingResult:
    """Computed obstruction, desuspension, connecting-map, and second-Hopf witnesses on S^14/S^15."""

    full: dict[tuple[int, int, int], LambdaE2Data]
    incoming_f6: dict[tuple[int, int, int], LambdaIncomingData]
    f6_ranks: dict[tuple[int, int, int], tuple[int, int, int, int]]
    z_chain: frozenset[tuple[int, ...]]
    primitive_z_diff: frozenset[tuple[int, ...]]
    v_chain: frozenset[tuple[int, ...]]
    w_prime: frozenset[tuple[int, ...]]
    p_chain: frozenset[tuple[int, ...]]
    primitive_q: frozenset[tuple[int, ...]]
    pullback_detector_p: frozenset[tuple[int, ...]]
    obstruction_functional_rb: frozenset[tuple[int, ...]]
    functionals: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]]


@dataclass(frozen=True)
class SparseLambdaE2Summary:
    """Exact sparse F_2 dimensions, ranks, and augmented ranks at one (n, s, f)."""

    n: int
    stem: int
    filtration: int
    source_dim: int
    middle_dim: int
    target_dim: int
    rank_in: int
    rank_out: int
    dim_e2: int
    augmented_ranks: tuple[int, ...]


@dataclass(frozen=True)
class S14DirectProductWitnesses:
    """Direct small-space Batch 11 witnesses for D, J_15, R^k G, R^k p, Y, and K."""

    small_rows: dict[tuple[int, int, int], SparseLambdaE2Summary]
    dg_chain: frozenset[tuple[int, ...]]
    dg_plus_q: frozenset[tuple[int, ...]]
    dg_plus_q_primitive: frozenset[tuple[int, ...]]
    dp_chain: frozenset[tuple[int, ...]]
    j15_g_chain: frozenset[tuple[int, ...]]
    l0_p_chain: frozenset[tuple[int, ...]]
    primitive_y_r3g: frozenset[tuple[int, ...]]
    primitive_h14_r2p: frozenset[tuple[int, ...]]
    primitive_k_r3p: frozenset[tuple[int, ...]]
    detector_r2g: frozenset[tuple[int, ...]]
    pullback_detector_rp: frozenset[tuple[int, ...]]


@dataclass(frozen=True)
class S14ProductsResult:
    """Full sparse Batch 11 calculation for [p] in filtrations 6 through 8 on S^14."""

    rows: dict[tuple[int, int, int], SparseLambdaE2Summary]
    direct: S14DirectProductWitnesses
    detector_rp_direct: frozenset[tuple[int, ...]]
    detector_r2p: frozenset[tuple[int, ...]]
    derivation_counts: tuple[int, int, int, int, int]
    homotopy_counts: tuple[int, int]


@dataclass(frozen=True)
class SparseModuleRow:
    """Computed E2 row with ordered basis representatives and independently verified dual basis."""

    summary: SparseLambdaE2Summary
    representatives: tuple[frozenset[tuple[int, ...]], ...]
    dual_functionals: tuple[frozenset[tuple[int, ...]], ...]
    pairing_matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class S14ModuleResult:
    """Full Batch 12 simultaneous F_2[l, r]-module structure and Hopf section obstruction on S^14."""

    rows: dict[tuple[int, int, int], SparseModuleRow]
    basis_labels: tuple[str, ...]
    cycle_c: frozenset[tuple[int, ...]]
    cycle_b: frozenset[tuple[int, ...]]
    primitive_r3a: frozenset[tuple[int, ...]]
    primitive_r2c_r2p: frozenset[tuple[int, ...]]
    primitive_rb: frozenset[tuple[int, ...]]
    primitive_v_rz: frozenset[tuple[int, ...]]
    derivation_primitives: dict[str, frozenset[tuple[int, ...]]]
    left_matrix: tuple[tuple[int, ...], ...]
    right_matrix: tuple[tuple[int, ...], ...]
    perfect_pairing: tuple[tuple[int, ...], ...]
    perfect_pairing_rank: int
    socle_basis: tuple[tuple[int, ...], ...]
    hopf_kernel_basis: tuple[tuple[int, ...], ...]
    right_section_image_rg: tuple[int, ...]
    checked_ungraded_lifts: int
    lr_commutation_count: int
    small_homology_parity_checks: int
    direct_products: S14DirectProductWitnesses
    lift_diagnostics: tuple[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...] = ()
    primitive_w_r2b: frozenset[tuple[int, ...]] = frozenset()


@dataclass(frozen=True)
class LeftLoweringResult:
    """Verified Batch 13 §3 left-lowering, second-Hopf, and homology identity checks."""

    chain_word_count: int
    second_hopf_count: int
    homology_source_count: int
    sharp_l2: frozenset[tuple[int, ...]]
    l_2_4: frozenset[tuple[int, ...]]
    h2_p3_unit: frozenset[tuple[int, ...]]


@dataclass(frozen=True)
class ExtensionInvariants:
    """Intrinsic F_2 matrices for beta: I/rI -> K/rK and gamma: I[r] -> K[r] of an A-extension."""

    k_basis: tuple[tuple[int, ...], ...]
    rk_basis: tuple[tuple[int, ...], ...]
    k_mod_rk_reps: tuple[tuple[int, ...], ...]
    k_r_torsion_basis: tuple[tuple[int, ...], ...]
    i_mod_ri_reps: tuple[tuple[int, ...], ...]
    i_r_torsion_basis: tuple[tuple[int, ...], ...]
    beta_matrix: tuple[tuple[int, ...], ...]
    gamma_matrix: tuple[tuple[int, ...], ...]
    beta_zero: bool
    gamma_zero: bool


@dataclass(frozen=True)
class CyclicOrbitCounts:
    """Exact finite orbit and section counts for K = F[r]/(r^3) (+) F[r]/(r) and I = F[r]/(r^d)."""

    d: int
    total_pairs: int
    compatible_pairs: int
    orbit_count: int
    orbit_sizes: tuple[int, ...]
    right_section_orbits: int
    left_section_orbits: int
    simultaneous_section_orbits: int


@dataclass(frozen=True)
class SmallRealizationWitness:
    """Exact lambda-algebra realization of one of the four 1-dim kernel/quotient extension classes."""

    n: int
    stem: int
    filtration: int
    w_chain: frozenset[tuple[int, ...]]
    c_chain: frozenset[tuple[int, ...]]
    hw_chain: frozenset[tuple[int, ...]]
    lw_coeff: int
    rw_coeff: int
    beta_bit: int
    gamma_bit: int
    dims_f: tuple[int, int, int]
    ranks_f: tuple[int, int]
    dims_f1: tuple[int, int, int]
    ranks_f1: tuple[int, int]
    target_dims_0: tuple[int, int, int]
    target_ranks_0: tuple[int, int]
    target_dims_1: tuple[int, int, int]
    target_ranks_1: tuple[int, int]
    det_w: frozenset[tuple[int, ...]]
    det_c: frozenset[tuple[int, ...]]
    det_v: frozenset[tuple[int, ...]]
    prim_lw: frozenset[tuple[int, ...]]
    prim_rw: frozenset[tuple[int, ...]]
    prim_theta: frozenset[tuple[int, ...]]
    prim_lc: frozenset[tuple[int, ...]]
    prim_rc: frozenset[tuple[int, ...]]
    section_counts_graded: tuple[int, int, int, int, int]
    section_counts_ungraded: tuple[int, int, int, int, int]


@dataclass(frozen=True)
class S15OddSphereExtensionResult:
    """Verified Batch 13 §6 odd-sphere S^15 extension check on <[A], [B]> -> <[u]>."""

    primitive_da_c15: frozenset[tuple[int, ...]]
    primitive_db_s16u_c15: frozenset[tuple[int, ...]]
    primitive_w_r2b: frozenset[tuple[int, ...]]
    ranks_f5: tuple[int, int, int, int]
    ranks_f6_in: tuple[int, int, int]
    beta_zero: bool
    gamma_zero: bool
    section_counts_ungraded: tuple[int, int, int, int, int]
    r3a_checked_c15: bool


@dataclass(frozen=True)
class S14ExtensionsResult:
    """Full Batch 13 extension classification, four realizations, stem-33 counts, and odd-sphere check."""

    lowering: LeftLoweringResult
    orbit_counts: tuple[CyclicOrbitCounts, ...]
    small_realizations: tuple[SmallRealizationWitness, ...]
    module_result: S14ModuleResult
    m_invariants: ExtensionInvariants
    v_invariants: ExtensionInvariants
    u_rv_chain: frozenset[tuple[int, ...]]
    section_table: tuple[tuple[str, bool, int, int, int, int, int], ...]
    s15_odd_check: S15OddSphereExtensionResult


def _bound_lambda_caches(
    max_d1: int = _MAX_D1_CACHE, max_reduce: int = _MAX_REDUCE_CACHE
) -> None:
    """Keep baer_integral_lambda caches bounded during long sparse runs."""
    if d1.cache_info().currsize > max_d1:
        d1.cache_clear()
    if reduce_word.cache_info().currsize > max_reduce:
        reduce_word.cache_clear()


def _iter_lambda_basis(n: int, stem: int, filtration: int) -> Iterator[tuple[int, ...]]:
    """Yield admissible words in C_n(stem, filtration) in increasing lexicographic order."""
    if n < 1 or stem < 0 or filtration < 0:
        return
    if filtration == 0:
        if stem == 0:
            yield ()
        return
    yield from admissible(stem, filtration, n - 1)


@lru_cache(maxsize=64)
def lambda_basis(n: int, stem: int, filtration: int) -> tuple[tuple[int, ...], ...]:
    """Full mod-two unstable lambda basis for C_n(stem, filtration), including even/zero endings."""
    return tuple(_iter_lambda_basis(n, stem, filtration))


def _validate_raw_word(word: object, label: str = "Word") -> tuple[int, ...]:
    """Require a tuple of exact nonnegative Python ints (rejecting bools, floats, negatives)."""
    if not isinstance(word, tuple):
        raise ValueError(f"{label} {word!r} must be a tuple of nonnegative ints.")
    for coord in word:
        if type(coord) is not int or coord < 0:
            raise ValueError(
                f"{label} {word!r} contains invalid coordinate {coord!r}; "
                "expected exact nonnegative int."
            )
    return word


def _validate_admissible_word(
    word: object, *, max_first: int | None = None, label: str = "Word"
) -> tuple[int, ...]:
    """Require raw nonnegative ints, admissibility (i_{k+1} <= 2 i_k), and optional first bound."""
    checked = _validate_raw_word(word, label)
    if max_first is not None and checked and checked[0] > max_first:
        raise ValueError(
            f"{label} {checked} exceeds first-index bound {max_first}."
        )
    for a, b in zip(checked, checked[1:]):
        if b > 2 * a:
            raise ValueError(f"{label} {checked} is not admissible.")
    return checked


def _validate_admissible_chain(
    words: Iterable[tuple[int, ...]],
    *,
    max_first: int | None = None,
    label: str = "Word",
) -> frozenset[tuple[int, ...]]:
    """Validate raw coordinate types, admissibility, and optional first bound BEFORE XOR."""
    raw = [
        _validate_admissible_word(word, max_first=max_first, label=label)
        for word in words
    ]
    return xor_terms(raw)


def _validate_bidegree_params(
    n: object, stem: object, filtration: object
) -> tuple[int, int, int]:
    """Require exact positive int sphere n and exact nonnegative int stem and filtration."""
    if type(n) is not int or n < 1:
        raise ValueError(f"sphere n must be a positive int, got {n!r}")
    if type(stem) is not int or stem < 0:
        raise ValueError(f"stem must be a nonnegative int, got {stem!r}")
    if type(filtration) is not int or filtration < 0:
        raise ValueError(f"filtration must be a nonnegative int, got {filtration!r}")
    return n, stem, filtration


def _validate_bidegree_chain(
    words: Iterable[tuple[int, ...]],
    n: int,
    stem: int,
    filtration: int,
    *,
    label: str = "Word",
) -> frozenset[tuple[int, ...]]:
    """Validate EVERY raw word's letters, admissibility, first bound, length, and sum BEFORE XOR (no full basis allocation)."""
    n_i, s_i, f_i = _validate_bidegree_params(n, stem, filtration)
    max_first = n_i - 1
    out: set[tuple[int, ...]] = set()
    for word in words:
        checked = _validate_admissible_word(word, max_first=max_first, label=label)
        if len(checked) != f_i or sum(checked) != s_i:
            raise ValueError(
                f"{label} {checked} has (stem, filtration)=({sum(checked)}, {len(checked)}), "
                f"expected ({s_i}, {f_i}) in C_{n_i}({s_i},{f_i})."
            )
        if checked in out:
            out.remove(checked)
        else:
            out.add(checked)
    return frozenset(out)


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
    """Validate raw coordinate types and basis membership BEFORE XOR cancellation."""
    raw = [_validate_raw_word(word, label) for word in words]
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
    raw = [_validate_raw_word(word, "Word") for word in chain]
    out: set[tuple[int, ...]] = set()
    for word in xor_terms(raw):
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
    if type(power) is not int or power < 0:
        raise ValueError(f"power must be a nonnegative int, got {power!r}")
    raw = [_validate_raw_word(word, "Word") for word in chain]
    if power == 0:
        return xor_terms(raw)
    suffix = (0,) * power
    return xor_terms(word + suffix for word in xor_terms(raw))


def left_h0(chain: Iterable[tuple[int, ...]]) -> frozenset[tuple[int, ...]]:
    """Left multiplication L_0 by lambda_0 followed by lambda-Adem straightening."""
    raw = [_validate_raw_word(word, "Word") for word in chain]
    out: set[tuple[int, ...]] = set()
    for word in xor_terms(raw):
        out ^= reduce_word((0,) + word)
    return frozenset(out)


def hopf_section(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Linear section S of H_n: prefix m = n - 1 to admissible words in C_{2n-1}."""
    if type(n) is not int or n < 2:
        raise ValueError(f"hopf_section requires int n >= 2, got {n!r}")
    lead = n - 1
    reduced = _validate_admissible_chain(
        chain, max_first=2 * lead, label=f"Tail word in C_{2 * n - 1}"
    )
    return xor_terms((lead,) + word for word in reduced)


def suspend_chain(
    chain: Iterable[tuple[int, ...]], target_n: int
) -> frozenset[tuple[int, ...]]:
    """Include admissible words into C_{target_n} after validating admissibility and first bound."""
    if type(target_n) is not int or target_n < 1:
        raise ValueError(f"suspend_chain requires int target_n >= 1, got {target_n!r}")
    return _validate_admissible_chain(
        chain, max_first=target_n - 1, label=f"Word in C_{target_n}"
    )


def hopf_map(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Algebraic Hopf map H_n on C_n: drop leading (n - 1) and annihilate other admissible words."""
    if type(n) is not int or n < 1:
        raise ValueError(f"hopf_map requires int n >= 1, got {n!r}")
    lead = n - 1
    reduced = _validate_admissible_chain(
        chain, max_first=lead, label=f"Word in C_{n}"
    )
    out: set[tuple[int, ...]] = set()
    for word in reduced:
        if word and word[0] == lead:
            tail = word[1:]
            if tail in out:
                out.remove(tail)
            else:
                out.add(tail)
    return frozenset(out)


def straightening_relation_free(a: int, e: int) -> frozenset[tuple[int, ...]]:
    """Free-algebra straightening relation rho_{a,e} before any reduction."""
    if type(a) is not int or a < 0:
        raise ValueError(f"a must be a nonnegative int, got {a!r}")
    if type(e) is not int or e < 0:
        raise ValueError(f"e must be a nonnegative int, got {e!r}")
    terms: set[tuple[int, ...]] = {(a, 2 * a + 1 + e)}
    for j in range((e + 1) // 2):
        if comb(e - 1 - j, j) % 2:
            word = (a + e - j, 2 * a + 1 + j)
            if word in terms:
                terms.remove(word)
            else:
                terms.add(word)
    return frozenset(terms)


def derivation_D_free(
    chain: Iterable[tuple[int, ...]],
) -> frozenset[tuple[int, ...]]:
    """Free associative F_2-derivation D(1)=0, D(lambda_i)=lambda_{i+1} before straightening."""
    raw = [_validate_raw_word(word, "Free word") for word in chain]
    out: set[tuple[int, ...]] = set()
    for word in xor_terms(raw):
        for k in range(len(word)):
            bumped = word[:k] + (word[k] + 1,) + word[k + 1 :]
            if bumped in out:
                out.remove(bumped)
            else:
                out.add(bumped)
    return frozenset(out)


def derivation_D(
    chain: Iterable[tuple[int, ...]], *, sphere: int | None = None
) -> frozenset[tuple[int, ...]]:
    """Induced derivation D on the lambda algebra, optionally validating domain C_sphere before XOR."""
    if sphere is not None:
        if type(sphere) is not int or sphere < 1:
            raise ValueError(f"sphere must be an int >= 1, got {sphere!r}")
        reduced = _validate_admissible_chain(
            chain, max_first=sphere - 1, label=f"Word in C_{sphere}"
        )
    else:
        raw = [_validate_raw_word(word, "Word") for word in chain]
        reduced = xor_terms(raw)
    out: set[tuple[int, ...]] = set()
    for word in derivation_D_free(reduced):
        out ^= reduce_word(word)
    return frozenset(out)


def theta_map(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Chain map Theta_n = (d S_n + S_n d) E^2 : C_{2n-3}(s,f) -> C_{n-1}(s+n-2,f+2) for n >= 3."""
    if type(n) is not int or n < 3:
        raise ValueError(f"theta_map requires int n >= 3, got {n!r}")
    reduced = _validate_admissible_chain(
        chain, max_first=2 * n - 4, label=f"Word in C_{2 * n - 3}"
    )
    e2 = suspend_chain(reduced, 2 * n - 1)
    return lambda_differential(hopf_section(n, e2)) ^ hopf_section(
        n, lambda_differential(e2)
    )


def operator_A(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Linear map A_n = S_n E^2 : C_{2n-3}(s,f) -> C_n(s+n-1,f+1) for n >= 3."""
    if type(n) is not int or n < 3:
        raise ValueError(f"operator_A requires int n >= 3, got {n!r}")
    reduced = _validate_admissible_chain(
        chain, max_first=2 * n - 4, label=f"Word in C_{2 * n - 3}"
    )
    return hopf_section(n, suspend_chain(reduced, 2 * n - 1))


def operator_B(
    n: int, chain: Iterable[tuple[int, ...]]
) -> frozenset[tuple[int, ...]]:
    """Linear map B_n = S_n E D : C_{2n-3}(s,f) -> C_n(s+n,f+1) for n >= 3."""
    if type(n) is not int or n < 3:
        raise ValueError(f"operator_B requires int n >= 3, got {n!r}")
    reduced = _validate_admissible_chain(
        chain, max_first=2 * n - 4, label=f"Word in C_{2 * n - 3}"
    )
    dg = derivation_D(reduced, sphere=2 * n - 3)
    return hopf_section(n, suspend_chain(dg, 2 * n - 1))


def homotopy_J(
    n: int, chain: Iterable[tuple[int, ...]], *, include_bd: bool = True
) -> frozenset[tuple[int, ...]]:
    """Homotopy J_n = D Theta_n + eps (R A_n + d B_n + B_n d) on C_{2n-3} for n >= 3."""
    if type(n) is not int or n < 3:
        raise ValueError(f"homotopy_J requires int n >= 3, got {n!r}")
    reduced = _validate_admissible_chain(
        chain, max_first=2 * n - 4, label=f"Word in C_{2 * n - 3}"
    )
    eps = (n - 2) % 2
    th = theta_map(n, reduced)
    res = set(derivation_D(th, sphere=n - 1))
    if eps:
        res ^= right_h0(operator_A(n, reduced), 1)
        res ^= lambda_differential(operator_B(n, reduced))
        if include_bd:
            res ^= operator_B(n, lambda_differential(reduced))
    return frozenset(res)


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


def verify_hopf_left_h0_identity() -> tuple[int, int]:
    """Verify H_{n-1}((d S_n + S_n d) E^2 g) = ((n - 2) mod 2) L_0 g on 1,355 + 362 words."""
    small_count = 0
    for n in range(3, 17):
        m = n - 1
        coeff = (m - 1) % 2
        for stem in range(0, 9):
            for filt in range(0, 4):
                c_src = lambda_basis(2 * n - 3, stem, filt)
                c_prev = set(lambda_basis(n - 1, stem + m - 1, filt + 2))
                for word in c_src:
                    small_count += 1
                    e2w = suspend_chain((word,), 2 * n - 1)
                    comm = lambda_differential(hopf_section(n, e2w)) ^ hopf_section(
                        n, lambda_differential(e2w)
                    )
                    _require(
                        comm.issubset(c_prev),
                        f"(d S_{n} + S_{n} d) E^2({word}) landed outside C_{n - 1}({stem + m - 1},{filt + 2})",
                    )
                    lhs = hopf_map(n - 1, comm)
                    rhs = left_h0((word,)) if coeff else frozenset()
                    _require(lhs == rhs, f"Chain identity failed at n={n}, word={word}")

    _require(small_count == 1355, f"Expected 1355 small words, got {small_count}")

    c27_20_4 = lambda_basis(27, 20, 4)
    _require(len(c27_20_4) == 362, f"Expected 362 words in C_27(20,4), got {len(c27_20_4)}")
    c14_33_6 = set(lambda_basis(14, 33, 6))
    for word in c27_20_4:
        e2w = suspend_chain((word,), 29)
        comm = lambda_differential(hopf_section(15, e2w)) ^ hopf_section(
            15, lambda_differential(e2w)
        )
        _require(comm.issubset(c14_33_6), f"(d S_15 + S_15 d) E^2({word}) outside C_14(33,6)")
        _require(hopf_map(14, comm) == left_h0((word,)), f"Chain identity failed on C_27(20,4) word {word}")

    return small_count, len(c27_20_4)


def verify_s15_lifting_obstruction(
    stem33: Stem33DoublingResult | None = None,
) -> S15LiftingResult:
    """Certify the h_0-torsion lifting obstruction on S^15, desuspension to S^14, and connecting map P."""
    verify_hopf_left_h0_identity()
    s33 = stem33 if stem33 is not None else verify_stem33_doubling()

    # Compute the 6 full bidegrees (reusing S^29(19,3) or computing fresh) and S^14(33,6) incoming.
    full: dict[tuple[int, int, int], LambdaE2Data] = {}
    for n, s, f in S15_LIFTING_FULL_BIDEGREES:
        full[(n, s, f)] = compute_lambda_e2(n, s, f)

    inc14_6 = compute_lambda_incoming(14, 33, 6, verify_d_squared=False)
    inc15_6 = s33.incoming_f6[(15, 33, 6)]
    incoming_f6 = {(14, 33, 6): inc14_6, (15, 33, 6): inc15_6}

    # Section 2: cyclic obstruction partial_1([u]) != 0 vs partial_2([u]) = 0.
    a15 = suspend_chain(REP_S14_A, 15)
    b15 = REP_S15_B
    _require(hopf_map(15, a15) == frozenset(), "H_15(A) != 0")
    _require(hopf_map(15, b15) == REP_U, "H_15(B) != u")

    d29_19_3 = full[(29, 19, 3)]
    d29_19_4 = full[(29, 19, 4)]
    _require(rank_with_extra_cycles(d29_19_3, [REP_U]) == d29_19_3.rank_in + 1)
    ru = right_h0(REP_U, 1)
    _require(rank_with_extra_cycles(d29_19_4, [ru]) == d29_19_4.rank_in)
    verify_primitive_witness(d29_19_4, REP_T29, ru)

    # Functional on C_15(33,5) killing all incoming boundaries and RA, taking value 1 on RB and R(B+A).
    d15_5 = s33.full[(15, 33, 5)]
    ra15 = right_h0(a15, 1)
    rb15 = right_h0(b15, 1)
    f15_5_ra, f15_5_rb = s33.functionals[(15, 33, 5)]
    verify_functional_witnesses(d15_5, [f15_5_ra, f15_5_rb], [ra15, rb15])
    # Both homogeneous lifts [B] and [B+A] have nonzero R-product modulo <[RA]>:
    verify_functional_witnesses(d15_5, [f15_5_rb], [rb15])
    verify_functional_witnesses(d15_5, [f15_5_rb], [right_h0(b15 ^ a15, 1)])

    # Check partial_2([u]) = 0 via exact 69-term W with dW = R^2 B and [R^2 A] != 0.
    w69 = s33.primitive_w
    _require(len(w69) == 69, f"Expected 69-term W, got {len(w69)}")
    r2a = right_h0(REP_S14_A, 2)
    r2b = right_h0(REP_S15_B, 2)
    verify_primitive_witness(inc15_6, w69, r2b)
    verify_functional_witnesses(inc15_6, s33.functionals[(15, 33, 6)], [r2a])

    # Section 3.1: Z = RB + d(ST) in C_14(33,5), basis [RA], [Z], and independence of T.
    z_chain = rb15 ^ lambda_differential(hopf_section(15, REP_T29))
    _require(hopf_map(15, z_chain) == frozenset(), "H_15(Z) != 0")
    _require(z_chain == EXPECTED_Z14 and len(z_chain) == 6, f"Unexpected Z: {sorted(z_chain)}")
    _require(not lambda_differential(z_chain), "dZ != 0")

    d14_5 = full[(14, 33, 5)]
    ra14 = right_h0(REP_S14_A, 1)
    _require(rank_with_extra_cycles(d14_5, [ra14]) == d14_5.rank_in + 1)
    _require(rank_with_extra_cycles(d14_5, [ra14, z_chain]) == d14_5.rank_in + 2)
    _require(d14_5.dim_e2 == 2 and d15_5.dim_e2 == 2)
    _require(equal_mod_boundaries(d15_5, suspend_chain(z_chain, 15), rb15), "E[Z] != [RB]")
    f14_5_pair = compute_functional_witnesses(d14_5, [ra14, z_chain])

    # Changing T -> T' = T + d(15, 6) changes Z by a boundary in C_14(33, 5).
    t_prime = REP_T29 ^ lambda_differential({(15, 6)})
    verify_primitive_witness(d29_19_4, t_prime, ru)
    z_prime = rb15 ^ lambda_differential(hopf_section(15, t_prime))
    _require(hopf_map(15, z_prime) == frozenset(), "H_15(Z') != 0")
    primitive_z_diff = find_boundary_primitive(d14_5, z_prime ^ z_chain)
    _require(primitive_z_diff is not None, "Z' + Z failed to be a boundary on S^14")

    # Replacing B by B + A shifts Z by RA in C_14(33, 5).
    z_alt = right_h0(b15 ^ a15, 1) ^ lambda_differential(hopf_section(15, REP_T29))
    _require(z_alt == (z_chain ^ ra14), "Replacing B by B+A did not shift Z by RA")

    # Section 3.2: dL = HW + RT, 59-term V in C_14(34,5) with dV = RZ, and 62-term W' = W + d(SL).
    d29_20_4 = full[(29, 20, 4)]
    hw_plus_rt = hopf_map(15, w69) ^ right_h0(REP_T29, 1)
    _require(not lambda_differential(hw_plus_rt), "HW + RT is not a cycle")
    verify_primitive_witness(d29_20_4, REP_L29, hw_plus_rt)
    _require(rank_with_extra_cycles(d29_20_4, [hw_plus_rt]) == d29_20_4.rank_in)

    d_sl = lambda_differential(hopf_section(15, REP_L29))
    v_chain = w69 ^ hopf_section(15, right_h0(REP_T29, 1)) ^ d_sl
    _require(hopf_map(15, v_chain) == frozenset(), "H_15(V) != 0")
    _require(len(v_chain) == 59, f"Expected 59-term V, got {len(v_chain)}")
    rz = right_h0(z_chain, 1)
    _require(not lambda_differential(rz), "d(RZ) != 0")
    verify_primitive_witness(inc14_6, v_chain, rz)

    w_prime = w69 ^ d_sl
    _require(len(w_prime) == 62, f"Expected 62-term W', got {len(w_prime)}")
    _require(
        (hopf_map(15, w_prime) ^ right_h0(REP_T29, 1)) == frozenset(),
        "H_15(W') + RT != 0 as a chain",
    )
    verify_primitive_witness(inc15_6, w_prime, r2b)

    # Batch 11 §2.1 regression: for both W (69 terms) and W' (62 terms), U = W + S(RT)
    # satisfies dU = RZ with H_15(dU) = 0, while the erroneous extra dW inside the bracket
    # produces H_15(dU + dW) = R^2 u = (5, 7, 7, 0, 0) != 0 as a chain.
    r2u = right_h0(REP_U, 2)
    s15_rt = hopf_section(15, right_h0(REP_T29, 1))
    for w_label, w_cand in (("W", w69), ("W'", w_prime)):
        u_lift = w_cand ^ s15_rt
        du_chain = lambda_differential(u_lift)
        dw_chain = lambda_differential(w_cand)
        _require(du_chain == rz, f"{w_label}: expected d(W + S(RT)) == RZ")
        _require(
            hopf_map(15, du_chain) == frozenset(),
            f"{w_label}: expected H_15(dU) == 0 as a chain",
        )
        _require(
            hopf_map(15, du_chain ^ dw_chain) == r2u and r2u != frozenset(),
            f"{w_label}: expected H_15(dU + dW) == R^2 u != 0 as a chain",
        )

    # Section 3.3: G in C_27(20,4) -> C_29(20,4), p = d(S_15 E^2 G) (13 terms), ker E = <[p]>.
    _require(not lambda_differential(REP_G27), "dG != 0")
    d27_20_4 = full[(27, 20, 4)]
    d27_20_5 = full[(27, 20, 5)]
    _require(rank_with_extra_cycles(d27_20_4, [REP_G27]) == d27_20_4.rank_in + 1)
    g29 = suspend_chain(REP_G27, 29)
    _require(rank_with_extra_cycles(d29_20_4, [hw_plus_rt, g29]) == d29_20_4.rank_in + 1)

    # Verify DETECTOR_G detects G in both S^27(20,4) and S^29(20,4), each term hit only by d((4,6,11)).
    for space_data, g_rep in ((d27_20_4, REP_G27), (d29_20_4, g29)):
        verify_functional_witnesses(space_data, [DETECTOR_G], [g_rep])
        for coord in DETECTOR_G:
            hits = [w for w in space_data.source_basis if coord in d1(w)]
            _require(hits == [(4, 6, 11)], f"Expected sole hit (4,6,11) for {coord}, got {hits}")

    p_chain = lambda_differential(hopf_section(15, g29))
    _require(len(p_chain) == 13, f"Expected 13-term p, got {len(p_chain)}")
    _require(p_chain.issubset(inc14_6.middle_index), "p landed outside C_14(33,6)")
    _require(not lambda_differential(p_chain), "dp != 0")

    # Ep is a boundary on S^15 with explicit primitive S_15(E^2 G).
    p15 = suspend_chain(p_chain, 15)
    verify_primitive_witness(inc15_6, hopf_section(15, g29), p15)

    # Second Hopf map H_14 detects [p]: H_14(p) = L_0 G != RG, [H_14(p)] = [RG] != 0.
    h14_p = hopf_map(14, p_chain)
    l0_g = left_h0(REP_G27)
    rg = right_h0(REP_G27, 1)
    _require(h14_p == l0_g, "H_14(p) != L_0 G")
    _require(h14_p != rg, "Expected L_0 G != RG as chains")
    _require(rank_with_extra_cycles(d27_20_5, [rg]) == d27_20_5.rank_in + 1)
    _require(rank_with_extra_cycles(d27_20_5, [rg, h14_p]) == d27_20_5.rank_in + 1)

    primitive_q = find_boundary_primitive(d27_20_5, l0_g ^ rg)
    _require(primitive_q is not None, "Failed to find primitive Q for L_0 G + RG in C_27(21,4)")

    # Verify explicit 8-coordinate detector kills all 414 incoming columns and detects both L_0 G and RG.
    verify_functional_witnesses(d27_20_5, [DETECTOR_H14_P], [l0_g])
    verify_functional_witnesses(d27_20_5, [DETECTOR_H14_P], [rg])

    # Pull back DETECTOR_H14_P along H_14 to separate p from R^2 A on S^14(33,6).
    pullback_detector_p = hopf_section(14, DETECTOR_H14_P)
    _require(hopf_map(14, r2a) == frozenset(), "H_14(R^2 A) != 0")
    verify_functional_witnesses(inc14_6, [pullback_detector_p], [p_chain])
    pb_mask = encode_chain(pullback_detector_p, inc14_6.middle_index)
    _require((pb_mask & encode_chain(r2a, inc14_6.middle_index)).bit_count() % 2 == 0)

    # Check successive filtration-6 incoming ranks on S^14 and S^15.
    r14_p = rank_with_extra_cycles(inc14_6, [p_chain])
    r14_pa = rank_with_extra_cycles(inc14_6, [p_chain, r2a])
    r14_paz = rank_with_extra_cycles(inc14_6, [p_chain, r2a, rz])
    _require((r14_p, r14_pa, r14_paz) == (inc14_6.rank_in + 1, inc14_6.rank_in + 2, inc14_6.rank_in + 2))

    r15_p = rank_with_extra_cycles(inc15_6, [p15])
    r15_pa = rank_with_extra_cycles(inc15_6, [p15, r2a])
    r15_paz = rank_with_extra_cycles(inc15_6, [p15, r2a, rz])
    _require((r15_p, r15_pa, r15_paz) == (inc15_6.rank_in, inc15_6.rank_in + 1, inc15_6.rank_in + 1))

    # Build verified dual functional pair for (p, R^2 A) on S^14(33, 6).
    f14_6_pair = compute_functional_witnesses(inc14_6, [p_chain, r2a])

    functionals: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]] = {
        (29, 19, 3): s33.functionals[(29, 19, 3)],
        (27, 20, 4): (DETECTOR_G,),
        (29, 20, 4): (DETECTOR_G,),
        (27, 20, 5): (DETECTOR_H14_P,),
        (14, 33, 5): f14_5_pair,
        (14, 33, 6): f14_6_pair,
        (15, 33, 4): s33.functionals[(15, 33, 4)],
        (15, 33, 5): s33.functionals[(15, 33, 5)],
        (15, 33, 6): s33.functionals[(15, 33, 6)],
    }
    f6_ranks = {
        (14, 33, 6): (inc14_6.rank_in, r14_p, r14_pa, r14_paz),
        (15, 33, 6): (inc15_6.rank_in, r15_p, r15_pa, r15_paz),
    }
    return S15LiftingResult(
        full=full,
        incoming_f6=incoming_f6,
        f6_ranks=f6_ranks,
        z_chain=z_chain,
        primitive_z_diff=primitive_z_diff,
        v_chain=v_chain,
        w_prime=w_prime,
        p_chain=p_chain,
        primitive_q=primitive_q,
        pullback_detector_p=pullback_detector_p,
        obstruction_functional_rb=f15_5_rb,
        functionals=functionals,
    )


def verify_derivation_identities(
    *, include_c14_33_6: bool = False
) -> tuple[int, int, int, int, int]:
    """Verify free descent, generator commutator, unstable domains, and suspension necessity for D."""
    # 1. Free descent before any reduction: 0 <= a <= 20, 0 <= e <= 40 (861 pairs).
    pair_count = 0
    _require(derivation_D_free([()]) == frozenset(), "D(1) != 0")
    _require(derivation_D([()], sphere=1) == frozenset(), "D(1) != 0 on S^1")
    for a in range(21):
        _require(reduce_word((a, 2 * a + 1)) == frozenset(), f"Zero relation ({a},{2*a+1}) != 0")
        for e in range(41):
            pair_count += 1
            lhs = derivation_D_free(straightening_relation_free(a, e))
            rhs = straightening_relation_free(a, e + 1)
            if e >= 2:
                rhs = rhs ^ straightening_relation_free(a + 1, e - 2)
            _require(lhs == rhs, f"Free descent failed at a={a}, e={e}")
    _require(pair_count == 861, f"Expected 861 pairs, got {pair_count}")

    # 2. Generator commutator dD + Dd = L_0 + R through i = 100 (including i = 0 separately).
    _require(
        lambda_differential(derivation_D([(0,)]))
        ^ derivation_D(lambda_differential([(0,)]))
        == frozenset(),
        "Commutator failed at i=0",
    )
    _require(
        (left_h0([(0,)]) ^ right_h0([(0,)], 1)) == frozenset(),
        "L_0(0) + R(0) != 0 at i=0",
    )
    gen_count = 1
    for i in range(1, 101):
        gen_count += 1
        comm = lambda_differential(derivation_D([(i,)])) ^ derivation_D(
            lambda_differential([(i,)])
        )
        expected_l0_r = left_h0([(i,)]) ^ right_h0([(i,)], 1)
        _require(comm == expected_l0_r, f"Generator commutator failed at i={i}")
        _require((i, 0) in comm, f"Expected ({i}, 0) in (dD+Dd)({i})")
        residual = comm ^ frozenset({(i, 0)})
        expected_residual: set[tuple[int, ...]] = set()
        for k in range(1, i + 1):
            top = i - 1 - k
            bot = k - 1
            if top >= bot >= 0 and (comb(top, bot) % 2 == 1):
                expected_residual.add((i - k, k))
        _require(
            residual == frozenset(expected_residual) == reduce_word((0, i)),
            f"Generator residual binomial match failed at i={i}",
        )
    _require(gen_count == 101, f"Expected 101 generators, got {gen_count}")

    def _check_unstable_space(sphere: int, words: Iterable[tuple[int, ...]]) -> int:
        count = 0
        for step, word in enumerate(words):
            if (step & 8191) == 0:
                _bound_lambda_caches()
            count += 1
            dw = derivation_D((word,), sphere=sphere)
            # D: C_N(s, f) -> C_{N+1}(s+1, f)
            for term in dw:
                _validate_admissible_word(term, max_first=sphere, label="D(word)")
            # H_{N+1} D = E^2 H_N for N >= 2
            lhs_h = hopf_map(sphere + 1, dw)
            rhs_h = suspend_chain(hopf_map(sphere, (word,)), 2 * sphere + 1)
            _require(lhs_h == rhs_h, f"H_{sphere + 1} D != E^2 H_{sphere} on {word}")
            # L_0 preserves the sphere bound C_N
            l0w = left_h0((word,))
            for term in l0w:
                _validate_admissible_word(term, max_first=sphere - 1, label="L_0(word)")
            # dD + Dd = E(L_0 + R) in C_{N+1}
            comm = lambda_differential(dw) ^ derivation_D(d1(word), sphere=sphere)
            rhs_comm = suspend_chain(l0w ^ right_h0((word,), 1), sphere + 1)
            _require(comm == rhs_comm, f"dD + Dd != E(L_0 + R) on C_{sphere} word {word}")
        return count

    # 3. Unstable domains on 2 <= N <= 15, 0 <= s <= 8, 0 <= f <= 3 (1,205 words),
    #    C_27(20, 4) (362 words), and optionally C_14(33, 6) (22,378 words).
    small_unstable = 0
    for sphere in range(2, 16):
        for stem in range(0, 9):
            for filt in range(0, 4):
                small_unstable += _check_unstable_space(
                    sphere, _iter_lambda_basis(sphere, stem, filt)
                )
    _require(small_unstable == 1205, f"Expected 1205 unstable small words, got {small_unstable}")

    c27_count = _check_unstable_space(27, _iter_lambda_basis(27, 20, 4))
    _require(c27_count == 362, f"Expected 362 words in C_27(20, 4), got {c27_count}")

    c14_count = 0
    if include_c14_33_6:
        c14_count = _check_unstable_space(14, _iter_lambda_basis(14, 33, 6))
        _require(c14_count == 22378, f"Expected 22378 words in C_14(33, 6), got {c14_count}")
        _bound_lambda_caches(0, 0)

    # 4. Necessity of one suspension at x = (1) on S^2:
    x = frozenset({(1,)})
    _require(lambda_differential(x) == frozenset(), "d(1) != 0")
    _require(left_h0(x) == frozenset(), "L_0(1) != 0")
    rx = right_h0(x, 1)
    _require(rx == frozenset({(1, 0)}), "R(1) != (1, 0)")
    _require(lambda_basis(2, 2, 1) == (), "Expected empty incoming basis C_2(2, 1)")
    dx = derivation_D(x, sphere=2)
    _require(dx == frozenset({(2,)}), "D(1) != (2,)")
    _require(lambda_differential(dx) == suspend_chain(rx, 3), "d(2) != E(R(1)) on S^3")

    return pair_count, gen_count, small_unstable, c27_count, c14_count


def verify_homotopy_J_identities() -> tuple[int, int]:
    """Verify H_n J_n = 0 and d J_n + J_n d = L_0 Theta_n + (1 + eps) R Theta_n on 1,355 + 362 words."""
    def _check_word(n: int, word: tuple[int, ...]) -> None:
        eps = (n - 2) % 2
        jg = homotopy_J(n, (word,))
        _require(hopf_map(n, jg) == frozenset(), f"H_{n}(J_{n}({word})) != 0")
        for term in jg:
            _validate_admissible_word(term, max_first=n - 2, label=f"J_{n}({word})")
        lhs = lambda_differential(jg) ^ homotopy_J(n, d1(word))
        th = theta_map(n, (word,))
        rhs = left_h0(th)
        if not eps:
            rhs = rhs ^ right_h0(th, 1)
        _require(lhs == rhs, f"Homotopy identity failed at n={n}, word={word}")

    small_count = 0
    for n in range(3, 17):
        for stem in range(0, 9):
            for filt in range(0, 4):
                for word in _iter_lambda_basis(2 * n - 3, stem, filt):
                    small_count += 1
                    _check_word(n, word)
    _require(small_count == 1355, f"Expected 1355 small words, got {small_count}")

    c27_count = 0
    for word in _iter_lambda_basis(27, 20, 4):
        c27_count += 1
        _check_word(15, word)
    _require(c27_count == 362, f"Expected 362 words in C_27(20, 4), got {c27_count}")

    # Negative check from §4: omitting B_n d fails H_3(J_3(2)) = 0 since D d(2) = (1,1)+(2,0).
    d2 = lambda_differential({(2,)})
    _require(d2 == frozenset({(1, 0)}), f"Expected d(2) == (1, 0), got {d2}")
    dd2 = derivation_D(d2, sphere=3)
    _require(dd2 == frozenset({(1, 1), (2, 0)}), f"Expected Dd(2) == (1,1)+(2,0), got {dd2}")
    j3_no_bd = homotopy_J(3, [(2,)], include_bd=False)
    _require(
        hopf_map(3, j3_no_bd) == dd2 and dd2 != frozenset(),
        "Expected omitting B_3 d to fail H_3(J_3(2)) == 0",
    )

    return small_count, c27_count


def sparse_gf2_echelon(
    columns: Iterable[set[int]],
    *,
    initial_pivots: dict[int, set[int]] | None = None,
) -> dict[int, set[int]]:
    """Sparse column echelon over F_2 keyed by largest row index, retaining one set per pivot."""
    pivots = dict(initial_pivots) if initial_pivots is not None else {}
    for col in columns:
        work = set(col)
        while work:
            pivot = max(work)
            existing = pivots.get(pivot)
            if existing is None:
                pivots[pivot] = work
                break
            work ^= existing
    return pivots


def verify_sparse_detector(
    n: int,
    stem: int,
    filtration: int,
    raw_detector: Iterable[tuple[int, ...]],
    raw_cycle: Iterable[tuple[int, ...]],
    *,
    expected_value: int = 1,
) -> frozenset[tuple[int, ...]]:
    """Validate domain and every raw word before XOR, then verify pairing and all unreduced incoming columns."""
    n_i, s_i, f_i = _validate_bidegree_params(n, stem, filtration)
    if type(expected_value) is not int or expected_value not in (0, 1):
        raise ValueError(
            f"expected_value must be exact int 0 or 1, got {expected_value!r}"
        )
    detector = _validate_bidegree_chain(
        raw_detector,
        n_i,
        s_i,
        f_i,
        label=f"Detector word in C_{n_i}({s_i},{f_i})",
    )
    cycle = _validate_bidegree_chain(
        raw_cycle,
        n_i,
        s_i,
        f_i,
        label=f"Cycle word in C_{n_i}({s_i},{f_i})",
    )
    diff = lambda_differential(cycle)
    _require(not diff, f"Candidate {sorted(cycle)} is not a cycle: d = {sorted(diff)}")
    actual_value = len(detector & cycle) % 2
    _require(
        actual_value == expected_value,
        f"Sparse detector pairing with cycle was {actual_value}, expected {expected_value}.",
    )
    for step, word in enumerate(_iter_lambda_basis(n_i, s_i + 1, f_i - 1)):
        if (step & 16383) == 0:
            _bound_lambda_caches()
        terms = d1(word)
        if len(detector & terms) % 2 != 0:
            raise AssertionError(
                f"Sparse detector failed l D_- = 0 on incoming word {word} "
                f"in C_{n_i}({s_i},{f_i})."
            )
    return detector


def construct_sparse_detector(
    pivots: dict[int, set[int]],
    middle_basis: list[tuple[int, ...]],
    middle_index: dict[tuple[int, ...], int],
    raw_cycle: Iterable[tuple[int, ...]],
    n: int,
    stem: int,
    filtration: int,
) -> frozenset[tuple[int, ...]]:
    """Construct a detector by setting the largest free coordinate of the remainder to 1 and solving pivots."""
    cycle = _validate_words_in_space(raw_cycle, middle_index, label="Cycle word")
    diff = lambda_differential(cycle)
    _require(not diff, f"Candidate {sorted(cycle)} is not a cycle: d = {sorted(diff)}")
    rem = {middle_index[w] for w in cycle}
    while rem:
        pivot = max(rem)
        existing = pivots.get(pivot)
        if existing is None:
            break
        rem ^= existing
    _require(
        bool(rem),
        f"Cycle is in im(D_-) in C_{n}({stem},{filtration}); no detector exists.",
    )
    free_q = max(rem)
    support: set[int] = {free_q}
    for pivot in sorted(pivots):
        if pivot < free_q:
            continue
        piv_col = pivots[pivot]
        parity = 0
        for idx in piv_col:
            if idx in support:
                parity ^= 1
        if parity:
            support.add(pivot)
    detector = frozenset(middle_basis[idx] for idx in support)
    return verify_sparse_detector(n, stem, filtration, detector, cycle, expected_value=1)


def compute_lambda_e2_sparse(
    n: int,
    stem: int,
    filtration: int,
    *,
    extra_cycles: Iterable[Iterable[tuple[int, ...]]] = (),
    build_detector_for: Iterable[tuple[int, ...]] | None = None,
    find_primitive_for: Iterable[tuple[int, ...]] | None = None,
    verify_d_squared: bool = True,
) -> tuple[
    SparseLambdaE2Summary,
    frozenset[tuple[int, ...]] | None,
    frozenset[tuple[int, ...]] | None,
]:
    """Compute exact C_n(s+1,f-1) -> C_n(s,f) -> C_n(s-1,f+1) sparsely, discarding pivots after each map."""
    source = list(_iter_lambda_basis(n, stem + 1, filtration - 1))
    middle = list(_iter_lambda_basis(n, stem, filtration))
    source_dim = len(source)
    middle_dim = len(middle)
    middle_index = {word: i for i, word in enumerate(middle)}

    pivots_in: dict[int, set[int]] = {}
    pivots_comb: dict[int, set[int]] | None = {} if find_primitive_for is not None else None
    for col_idx, word in enumerate(source):
        if (col_idx & 16383) == 0:
            _bound_lambda_caches()
        terms = d1(word)
        col: set[int] = set()
        for term in terms:
            idx = middle_index.get(term)
            if idx is None:
                raise AssertionError(
                    f"d1({word}) landed outside C_{n}({stem},{filtration}): {term}"
                )
            col.add(idx)
        if verify_d_squared:
            twice: set[tuple[int, ...]] = set()
            for term in terms:
                twice ^= d1(term)
            _require(
                not twice,
                f"D_+ D_-({word}) != 0 in C_{n}({stem},{filtration}): {twice}",
            )
        comb_col = {col_idx} if pivots_comb is not None else None
        while col:
            pivot = max(col)
            existing = pivots_in.get(pivot)
            if existing is None:
                pivots_in[pivot] = col
                if pivots_comb is not None and comb_col is not None:
                    pivots_comb[pivot] = comb_col
                break
            col ^= existing
            if pivots_comb is not None and comb_col is not None:
                comb_col ^= pivots_comb[pivot]

    rank_in = len(pivots_in)

    # Compute successive augmented ranks for extra_cycles (validating membership BEFORE XOR).
    aug_pivots = dict(pivots_in)
    augmented_ranks: list[int] = []
    for raw_cyc in extra_cycles:
        cyc = _validate_words_in_space(
            raw_cyc,
            middle_index,
            label=f"Candidate word in C_{n}({stem},{filtration})",
        )
        diff = lambda_differential(cyc)
        _require(not diff, f"Candidate {sorted(cyc)} is not a cycle: d = {sorted(diff)}")
        work = {middle_index[w] for w in cyc}
        while work:
            pivot = max(work)
            existing = aug_pivots.get(pivot)
            if existing is None:
                aug_pivots[pivot] = work
                break
            work ^= existing
        augmented_ranks.append(len(aug_pivots))
    del aug_pivots

    detector: frozenset[tuple[int, ...]] | None = None
    if build_detector_for is not None:
        detector = construct_sparse_detector(
            pivots_in, middle, middle_index, build_detector_for, n, stem, filtration
        )

    primitive: frozenset[tuple[int, ...]] | None = None
    if find_primitive_for is not None:
        assert pivots_comb is not None
        target_chain = _validate_words_in_space(
            find_primitive_for, middle_index, label="Target word"
        )
        work = {middle_index[w] for w in target_chain}
        used: set[int] = set()
        in_image = True
        while work:
            pivot = max(work)
            existing = pivots_in.get(pivot)
            if existing is None:
                in_image = False
                break
            work ^= existing
            used ^= pivots_comb[pivot]
        if in_image:
            cand = frozenset(source[i] for i in used)
            _require(
                lambda_differential(cand) == target_chain,
                f"Sparse primitive check failed in C_{n}({stem},{filtration})",
            )
            primitive = cand

    # Discard incoming pivots, source basis, and middle_index before the outgoing map.
    del pivots_in, pivots_comb, source, middle_index
    _bound_lambda_caches(0, 0)

    target = list(_iter_lambda_basis(n, stem - 1, filtration + 1))
    target_dim = len(target)
    target_index = {word: i for i, word in enumerate(target)}
    pivots_out: dict[int, set[int]] = {}
    for step, word in enumerate(middle):
        if (step & 16383) == 0:
            _bound_lambda_caches()
        terms = d1(word)
        col = set()
        for term in terms:
            idx = target_index.get(term)
            if idx is None:
                raise AssertionError(
                    f"d1({word}) landed outside C_{n}({stem - 1},{filtration + 1}): {term}"
                )
            col.add(idx)
        while col:
            pivot = max(col)
            existing = pivots_out.get(pivot)
            if existing is None:
                pivots_out[pivot] = col
                break
            col ^= existing
    rank_out = len(pivots_out)
    del pivots_out, target, target_index, middle
    _bound_lambda_caches(0, 0)

    dim_e2 = middle_dim - rank_out - rank_in
    summary = SparseLambdaE2Summary(
        n=n,
        stem=stem,
        filtration=filtration,
        source_dim=source_dim,
        middle_dim=middle_dim,
        target_dim=target_dim,
        rank_in=rank_in,
        rank_out=rank_out,
        dim_e2=dim_e2,
        augmented_ranks=tuple(augmented_ranks),
    )
    return summary, detector, primitive


def verify_s14_direct_product_identities() -> S14DirectProductWitnesses:
    """Verify fast direct Batch 11 identities on G, p, D, J_15, R^k G, R^k p, Y, K, and S^27 rows."""
    g = REP_G27
    p = theta_map(15, g)
    _require(len(p) == 13 and not lambda_differential(p), "Unexpected p = Theta_15(G)")

    # 1. DG (16 terms on S^27), d(DG) = L_0 G + RG, and DG + Q = d((6,9,7) + (14,5,3)) (4 terms).
    dg = derivation_D(g, sphere=27)
    _require(len(dg) == 16, f"Expected 16-term DG, got {len(dg)}")
    for term in dg:
        _validate_admissible_word(term, max_first=26, label="DG term")
    l0_g = left_h0(g)
    rg = right_h0(g, 1)
    _require(lambda_differential(dg) == (l0_g ^ rg), "d(DG) != L_0 G + RG")
    _require(lambda_differential(BATCH10_PRIMITIVE_Q) == (l0_g ^ rg), "d(Q) != L_0 G + RG")
    _require(dg != BATCH10_PRIMITIVE_Q, "DG and Batch 10 Q must differ as chains")
    dg_plus_q = dg ^ BATCH10_PRIMITIVE_Q
    dg_plus_q_prim = frozenset({(6, 9, 7), (14, 5, 3)})
    _require(len(dg_plus_q) == 4, f"Expected 4 terms in DG + Q, got {len(dg_plus_q)}")
    _require(
        lambda_differential(dg_plus_q_prim) == dg_plus_q,
        "DG + Q != d((6,9,7) + (14,5,3))",
    )

    # 2. Dp (71 terms on S^15), J_15 G (18 terms on S^14), d(J_15 G) = L_0 p (29 terms), and L_0 R^k p = R^k L_0 p.
    dp = derivation_D(p, sphere=14)
    _require(len(dp) == 71, f"Expected 71-term Dp, got {len(dp)}")
    for term in dp:
        _validate_admissible_word(term, max_first=14, label="Dp term")
    j15_g = homotopy_J(15, g)
    _require(len(j15_g) == 18, f"Expected 18-term J_15 G, got {len(j15_g)}")
    _require(hopf_map(15, j15_g) == frozenset(), "H_15(J_15 G) != 0")
    for term in j15_g:
        _validate_admissible_word(term, max_first=13, label="J_15 G term")
    l0_p = left_h0(p)
    _require(len(l0_p) == 29, f"Expected 29-term L_0 p, got {len(l0_p)}")
    _require(lambda_differential(j15_g) == l0_p, "d(J_15 G) != L_0 p")

    rp = right_h0(p, 1)
    r2p = right_h0(p, 2)
    r3p = right_h0(p, 3)
    _require(left_h0(rp) == right_h0(l0_p, 1), "L_0(Rp) != R(L_0 p)")
    _require(left_h0(r2p) == right_h0(l0_p, 2), "L_0(R^2 p) != R^2(L_0 p)")
    _require(
        lambda_differential(right_h0(j15_g, 1)) == left_h0(rp),
        "d(R J_15 G) != L_0(Rp)",
    )
    _require(
        lambda_differential(right_h0(j15_g, 2)) == left_h0(r2p),
        "d(R^2 J_15 G) != L_0(R^2 p)",
    )

    # 3. Three small S^27 rows sparsely: (27,21,4), (27,20,6) with R^2 G detector, (27,20,7) with Y for R^3 G.
    r2g = right_h0(g, 2)
    r3g = right_h0(g, 3)
    row_27_21_4, _, _ = compute_lambda_e2_sparse(
        27, 21, 4, extra_cycles=[dg_plus_q]
    )
    _require(
        (
            row_27_21_4.source_dim,
            row_27_21_4.middle_dim,
            row_27_21_4.target_dim,
            row_27_21_4.rank_in,
            row_27_21_4.rank_out,
            row_27_21_4.dim_e2,
            row_27_21_4.augmented_ranks,
        )
        == (105, 414, 1124, 90, 324, 0, (90,)),
        f"Unexpected (27,21,4) summary: {row_27_21_4}",
    )

    row_27_20_6, det_r2g, _ = compute_lambda_e2_sparse(
        27, 20, 6, extra_cycles=[r2g], build_detector_for=r2g
    )
    _require(det_r2g is not None, "Failed to construct detector for R^2 G")
    _require(
        (
            row_27_20_6.source_dim,
            row_27_20_6.middle_dim,
            row_27_20_6.target_dim,
            row_27_20_6.rank_in,
            row_27_20_6.rank_out,
            row_27_20_6.dim_e2,
            row_27_20_6.augmented_ranks,
        )
        == (1338, 2879, 4885, 968, 1910, 1, (969,)),
        f"Unexpected (27,20,6) summary: {row_27_20_6}",
    )

    # H_14(Rp) = R L_0 G, d(R DG) = R L_0 G + R^2 G, and detector pullback detects Rp.
    h14_rp = hopf_map(14, rp)
    r_l0g = right_h0(l0_g, 1)
    _require(h14_rp == r_l0g, "H_14(Rp) != R L_0 G")
    _require(lambda_differential(right_h0(dg, 1)) == (r_l0g ^ r2g), "d(R DG) != R L_0 G + R^2 G")
    verify_sparse_detector(27, 20, 6, det_r2g, r_l0g, expected_value=1)
    pullback_det_rp = hopf_section(14, det_r2g)
    _require(len(pullback_det_rp & rp) % 2 == 1, "Pullback detector failed on Rp")

    row_27_20_7, _, prim_y = compute_lambda_e2_sparse(
        27, 20, 7, extra_cycles=[r3g], find_primitive_for=r3g
    )
    _require(prim_y is not None, "Failed to find primitive Y in C_27(21,6) for R^3 G")
    _require(
        (
            row_27_20_7.source_dim,
            row_27_20_7.middle_dim,
            row_27_20_7.target_dim,
            row_27_20_7.rank_in,
            row_27_20_7.rank_out,
            row_27_20_7.dim_e2,
            row_27_20_7.augmented_ranks,
        )
        == (3557, 6337, 9097, 2400, 3937, 0, (2400,)),
        f"Unexpected (27,20,7) summary: {row_27_20_7}",
    )
    for term in prim_y:
        _validate_admissible_word(term, max_first=26, label="Y term")
        _require(len(term) == 6 and sum(term) == 21, f"Y term {term} outside C_27(21,6)")
    _require(lambda_differential(prim_y) == r3g, "dY != R^3 G")

    # H_14(R^2 p) = R^2 L_0 G is a boundary with primitive R^2 DG + Y (does NOT decide [R^2 p]).
    h14_r2p = hopf_map(14, r2p)
    _require(h14_r2p == right_h0(l0_g, 2), "H_14(R^2 p) != R^2 L_0 G")
    prim_h14_r2p = right_h0(dg, 2) ^ prim_y
    _require(lambda_differential(prim_h14_r2p) == h14_r2p, "d(R^2 DG + Y) != H_14(R^2 p)")

    # K = A_15(R^3 G) + d(A_15 Y) in C_14(34, 8): H_15(K) = 0 and dK = R^3 p.
    prim_k = operator_A(15, r3g) ^ lambda_differential(operator_A(15, prim_y))
    _require(hopf_map(15, prim_k) == frozenset(), "H_15(K) != 0")
    for term in prim_k:
        _validate_admissible_word(term, max_first=13, label="K term")
        _require(len(term) == 8 and sum(term) == 34, f"K term {term} outside C_14(34,8)")
    _require(lambda_differential(prim_k) == r3p, "dK != R^3 p")

    small_rows = {
        (27, 21, 4): row_27_21_4,
        (27, 20, 6): row_27_20_6,
        (27, 20, 7): row_27_20_7,
    }
    return S14DirectProductWitnesses(
        small_rows=small_rows,
        dg_chain=dg,
        dg_plus_q=dg_plus_q,
        dg_plus_q_primitive=dg_plus_q_prim,
        dp_chain=dp,
        j15_g_chain=j15_g,
        l0_p_chain=l0_p,
        primitive_y_r3g=prim_y,
        primitive_h14_r2p=prim_h14_r2p,
        primitive_k_r3p=prim_k,
        detector_r2g=det_r2g,
        pullback_detector_rp=pullback_det_rp,
    )


def verify_s14_products_full(
    *,
    shared_row8: SparseModuleRow | None = None,
    shared_direct: S14DirectProductWitnesses | None = None,
) -> S14ProductsResult:
    """Run the full offline Batch 11 computation including C_14(33, 6..8) and detectors."""
    deriv_counts = verify_derivation_identities(include_c14_33_6=True)
    homotopy_counts = verify_homotopy_J_identities()
    direct = (
        shared_direct
        if shared_direct is not None
        else verify_s14_direct_product_identities()
    )

    p = theta_map(15, REP_G27)
    r2a = right_h0(REP_S14_A, 2)
    rp = right_h0(p, 1)
    r2p = right_h0(p, 2)

    row_14_33_6, _, _ = compute_lambda_e2_sparse(
        14, 33, 6, extra_cycles=[p, r2a]
    )
    _require(
        (
            row_14_33_6.source_dim,
            row_14_33_6.middle_dim,
            row_14_33_6.target_dim,
            row_14_33_6.rank_in,
            row_14_33_6.rank_out,
            row_14_33_6.dim_e2,
            row_14_33_6.augmented_ranks,
        )
        == (5590, 22378, 67513, 4727, 17648, 3, (4728, 4729)),
        f"Unexpected (14,33,6) summary: {row_14_33_6}",
    )

    row_14_33_7, det_rp_direct, _ = compute_lambda_e2_sparse(
        14, 33, 7, extra_cycles=[rp], build_detector_for=rp
    )
    _require(det_rp_direct is not None, "Failed to construct sparse detector for Rp")
    _require(
        (
            row_14_33_7.source_dim,
            row_14_33_7.middle_dim,
            row_14_33_7.target_dim,
            row_14_33_7.rank_in,
            row_14_33_7.rank_out,
            row_14_33_7.dim_e2,
            row_14_33_7.augmented_ranks,
        )
        == (25193, 78774, 197074, 20031, 58740, 3, (20032,)),
        f"Unexpected (14,33,7) summary: {row_14_33_7}",
    )
    # Also verify the pulled-back detector S_14(det_r2g) directly against all 25,193 incoming columns.
    verify_sparse_detector(
        14, 33, 7, direct.pullback_detector_rp, rp, expected_value=1
    )
    verify_sparse_detector(
        14, 33, 7, direct.pullback_detector_rp, left_h0(p), expected_value=0
    )

    if shared_row8 is not None:
        _require(
            shared_row8.representatives == (r2p,)
            and shared_row8.pairing_matrix == ((1,),)
            and len(shared_row8.dual_functionals) == 1,
            "shared_row8 must be a verified filtration-8 module row for R^2 p",
        )
        row_14_33_8 = shared_row8.summary
        det_r2p = shared_row8.dual_functionals[0]
    else:
        row_14_33_8, det_r2p_opt, _ = compute_lambda_e2_sparse(
            14, 33, 8, extra_cycles=[r2p], build_detector_for=r2p
        )
        _require(det_r2p_opt is not None, "Failed to construct sparse detector for R^2 p")
        det_r2p = det_r2p_opt
    _require(
        (
            row_14_33_8.source_dim,
            row_14_33_8.middle_dim,
            row_14_33_8.target_dim,
            row_14_33_8.rank_in,
            row_14_33_8.rank_out,
            row_14_33_8.dim_e2,
            row_14_33_8.augmented_ranks,
        )
        == (91441, 236584, 507692, 68798, 167785, 1, (68799,)),
        f"Unexpected (14,33,8) summary: {row_14_33_8}",
    )

    rows = dict(direct.small_rows)
    rows[(14, 33, 6)] = row_14_33_6
    rows[(14, 33, 7)] = row_14_33_7
    rows[(14, 33, 8)] = row_14_33_8
    return S14ProductsResult(
        rows=rows,
        direct=direct,
        detector_rp_direct=det_rp_direct,
        detector_r2p=det_r2p,
        derivation_counts=deriv_counts,
        homotopy_counts=homotopy_counts,
    )


def _gf2_mat_mul(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
    *,
    cols: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Matrix product over F_2 for small dense matrices (explicit cols handles 0-row intermediate spaces)."""
    rows = len(left)
    inner = len(right)
    if inner:
        out_cols = len(right[0])
    else:
        out_cols = 0 if cols is None else cols
    return tuple(
        tuple(
            sum(left[i][k] * right[k][j] for k in range(inner)) % 2
            for j in range(out_cols)
        )
        for i in range(rows)
    )


def _gf2_mat_add(
    left: tuple[tuple[int, ...], ...], right: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Matrix sum over F_2."""
    return tuple(
        tuple((left[i][j] ^ right[i][j]) for j in range(len(left[i])))
        for i in range(len(left))
    )


def _gf2_mat_vec(
    mat: tuple[tuple[int, ...], ...], vec: tuple[int, ...]
) -> tuple[int, ...]:
    """Matrix-vector product over F_2."""
    return tuple(
        sum(row[j] * vec[j] for j in range(len(vec))) % 2 for row in mat
    )


def _gf2_dense_rank(mat: tuple[tuple[int, ...], ...]) -> int:
    """Exact rank over F_2 of a small dense matrix."""
    pivots: dict[int, int] = {}
    for row in mat:
        mask = 0
        for j, bit in enumerate(row):
            if bit & 1:
                mask |= 1 << j
        while mask:
            p = mask.bit_length() - 1
            if p in pivots:
                mask ^= pivots[p]
            else:
                pivots[p] = mask
                break
    return len(pivots)


def _expand_sparse_trace(
    initial_creators: Iterable[int], trace_log: list[tuple[int, ...]]
) -> list[int]:
    """Expand a sparse reduction dependency in decreasing source-index order with parity cancellation."""
    pending: set[int] = set()
    for creator in initial_creators:
        if creator in pending:
            pending.remove(creator)
        else:
            pending.add(creator)
    result: list[int] = []
    while pending:
        idx = max(pending)
        pending.remove(idx)
        result.append(idx)
        for prev in trace_log[idx]:
            if prev in pending:
                pending.remove(prev)
            else:
                pending.add(prev)
    return result


def _sparse_elim_traced(
    columns: Iterable[set[int]],
) -> tuple[dict[int, tuple[set[int], int]], list[tuple[int, ...]], list[tuple[int, tuple[int, ...]]]]:
    """Largest-pivot sparse F_2 elimination recording immediate pivot-creator traces only."""
    pivots: dict[int, tuple[set[int], int]] = {}
    trace_log: list[tuple[int, ...]] = []
    dependencies: list[tuple[int, tuple[int, ...]]] = []
    for col_idx, col in enumerate(columns):
        work = set(col)
        used: list[int] = []
        while work:
            pivot = max(work)
            entry = pivots.get(pivot)
            if entry is None:
                pivots[pivot] = (work, col_idx)
                trace_log.append(tuple(used))
                break
            piv_col, creator = entry
            work ^= piv_col
            used.append(creator)
        else:
            trace_log.append(tuple(used))
            dependencies.append((col_idx, tuple(used)))
    return pivots, trace_log, dependencies


def _find_primitive_traced(
    n: int,
    stem: int,
    filtration: int,
    raw_target: Iterable[tuple[int, ...]],
    source: list[tuple[int, ...]],
    middle_index: dict[tuple[int, ...], int],
    pivots_in: dict[int, tuple[set[int], int]],
    trace_log: list[tuple[int, ...]],
) -> frozenset[tuple[int, ...]] | None:
    """Trace a single requested boundary dependency back to a homogeneous source primitive and redifferentiate."""
    target = _validate_bidegree_chain(
        raw_target, n, stem, filtration, label=f"Target word in C_{n}({stem},{filtration})"
    )
    work = {middle_index[w] for w in target}
    used: list[int] = []
    while work:
        pivot = max(work)
        entry = pivots_in.get(pivot)
        if entry is None:
            return None
        piv_col, creator = entry
        work ^= piv_col
        used.append(creator)
    src_indices = _expand_sparse_trace(used, trace_log)
    primitive = _validate_bidegree_chain(
        (source[i] for i in src_indices),
        n,
        stem + 1,
        filtration - 1,
        label=f"Primitive word in C_{n}({stem + 1},{filtration - 1})",
    )
    actual = lambda_differential(primitive)
    _require(
        actual == target,
        f"Traced primitive failed redifferentiation in C_{n}({stem},{filtration}): "
        f"d(prim) has {len(actual)} terms, target has {len(target)} terms.",
    )
    return primitive


def verify_sparse_dual_basis(
    n: int,
    stem: int,
    filtration: int,
    raw_functionals: Iterable[Iterable[tuple[int, ...]]],
    raw_cycles: Iterable[Iterable[tuple[int, ...]]],
) -> tuple[tuple[frozenset[tuple[int, ...]], ...], tuple[tuple[int, ...], ...]]:
    """Validate raw supports, full identity pairing matrix, and annihilation of ALL original incoming columns."""
    n_i, s_i, f_i = _validate_bidegree_params(n, stem, filtration)
    funcs = tuple(
        _validate_bidegree_chain(
            f, n_i, s_i, f_i, label=f"Dual functional word in C_{n_i}({s_i},{f_i})"
        )
        for f in raw_functionals
    )
    cycles = tuple(
        _validate_bidegree_chain(
            c, n_i, s_i, f_i, label=f"Basis cycle word in C_{n_i}({s_i},{f_i})"
        )
        for c in raw_cycles
    )
    _require(
        len(funcs) == len(cycles),
        f"Expected {len(cycles)} dual functionals, got {len(funcs)}.",
    )
    for cyc in cycles:
        diff = lambda_differential(cyc)
        _require(not diff, f"Basis representative {sorted(cyc)} is not a cycle: d = {sorted(diff)}")

    pairing = tuple(
        tuple(len(func & cyc) % 2 for cyc in cycles) for func in funcs
    )
    for i in range(len(funcs)):
        for j in range(len(cycles)):
            expected = 1 if i == j else 0
            _require(
                pairing[i][j] == expected,
                f"Dual basis pairing[{i}][{j}] = {pairing[i][j]}, expected {expected} "
                f"in C_{n_i}({s_i},{f_i}).",
            )

    # Check annihilation of EVERY original incoming column (including zero-reduced ones) in one streaming pass.
    for step, word in enumerate(_iter_lambda_basis(n_i, s_i + 1, f_i - 1)):
        if (step & 16383) == 0:
            _bound_lambda_caches()
        terms = d1(word)
        for i, func in enumerate(funcs):
            if len(func & terms) % 2 != 0:
                raise AssertionError(
                    f"Dual functional {i} failed l_i D_- = 0 on incoming word {word} "
                    f"in C_{n_i}({s_i},{f_i})."
                )
    return funcs, pairing


def _construct_sparse_dual_basis(
    pivots_in: dict[int, set[int]],
    middle: list[tuple[int, ...]],
    middle_index: dict[tuple[int, ...], int],
    raw_cycles: Iterable[Iterable[tuple[int, ...]]],
    n: int,
    stem: int,
    filtration: int,
) -> tuple[tuple[frozenset[tuple[int, ...]], ...], tuple[tuple[int, ...], ...]]:
    """Build dual functionals by adjoining the other basis columns before solving for each detector."""
    cycles = tuple(
        _validate_bidegree_chain(
            c, n, stem, filtration, label=f"Basis cycle word in C_{n}({stem},{filtration})"
        )
        for c in raw_cycles
    )
    for cyc in cycles:
        diff = lambda_differential(cyc)
        _require(not diff, f"Basis representative {sorted(cyc)} is not a cycle: d = {sorted(diff)}")
    cyc_sets = tuple({middle_index[w] for w in cyc} for cyc in cycles)

    functionals: list[frozenset[tuple[int, ...]]] = []
    for i, target_col in enumerate(cyc_sets):
        aug = dict(pivots_in)
        for j, other_col in enumerate(cyc_sets):
            if j == i:
                continue
            work = set(other_col)
            while work:
                pivot = max(work)
                existing = aug.get(pivot)
                if existing is None:
                    aug[pivot] = work
                    break
                work ^= existing
        rem = set(target_col)
        while rem:
            pivot = max(rem)
            existing = aug.get(pivot)
            if existing is None:
                break
            rem ^= existing
        _require(
            bool(rem),
            f"Basis cycle {i} is dependent modulo im(D_-) and other basis cycles "
            f"in C_{n}({stem},{filtration}).",
        )
        free_q = max(rem)
        support: set[int] = {free_q}
        for pivot in sorted(aug):
            if pivot < free_q:
                continue
            parity = 0
            for idx in aug[pivot]:
                if idx in support:
                    parity ^= 1
            if parity:
                support.add(pivot)
        functionals.append(frozenset(middle[idx] for idx in support))

    return verify_sparse_dual_basis(n, stem, filtration, functionals, cycles)


def recover_quotient_cycles_sparse(
    n: int,
    stem: int,
    filtration: int,
    *,
    verify_d_squared: bool = True,
) -> tuple[SparseLambdaE2Summary, tuple[frozenset[tuple[int, ...]], ...]]:
    """Recover an ordered cycle basis of E_2(S^n, stem, filtration) by nonpivot outgoing elimination."""
    n_i, s_i, f_i = _validate_bidegree_params(n, stem, filtration)
    source = list(_iter_lambda_basis(n_i, s_i + 1, f_i - 1))
    middle = list(_iter_lambda_basis(n_i, s_i, f_i))
    middle_index = {w: i for i, w in enumerate(middle)}

    def _in_cols(
        src_words: list[tuple[int, ...]], mid_idx: dict[tuple[int, ...], int]
    ) -> Iterator[set[int]]:
        for step, word in enumerate(src_words):
            if (step & 16383) == 0:
                _bound_lambda_caches()
            terms = d1(word)
            col: set[int] = set()
            for term in terms:
                idx = mid_idx.get(term)
                if idx is None:
                    raise AssertionError(
                        f"d1({word}) landed outside C_{n_i}({s_i},{f_i}): {term}"
                    )
                col.add(idx)
            if verify_d_squared:
                twice: set[tuple[int, ...]] = set()
                for term in terms:
                    twice ^= d1(term)
                _require(
                    not twice,
                    f"D_+ D_-({word}) != 0 in C_{n_i}({s_i},{f_i}): {twice}",
                )
            yield col

    pivots_in, _, _ = _sparse_elim_traced(_in_cols(source, middle_index))
    rank_in = len(pivots_in)
    nonpivot_words = [middle[i] for i in range(len(middle)) if i not in pivots_in]
    del pivots_in, source, middle_index
    _bound_lambda_caches(0, 0)

    target = list(_iter_lambda_basis(n_i, s_i - 1, f_i + 1))
    target_dim = len(target)
    target_index = {w: i for i, w in enumerate(target)}

    def _out_cols(
        words_iter: list[tuple[int, ...]], tgt_idx: dict[tuple[int, ...], int]
    ) -> Iterator[set[int]]:
        for step, word in enumerate(words_iter):
            if (step & 16383) == 0:
                _bound_lambda_caches()
            terms = d1(word)
            col: set[int] = set()
            for term in terms:
                idx = tgt_idx.get(term)
                if idx is None:
                    raise AssertionError(
                        f"d1({word}) landed outside C_{n_i}({s_i - 1},{f_i + 1}): {term}"
                    )
                col.add(idx)
            yield col

    pivots_out, out_log, out_deps = _sparse_elim_traced(_out_cols(nonpivot_words, target_index))
    rank_out = len(pivots_out)
    cycles: list[frozenset[tuple[int, ...]]] = []
    for dep_idx, used in out_deps:
        src_indices = [dep_idx] + _expand_sparse_trace(used, out_log)
        cyc = _validate_bidegree_chain(
            (nonpivot_words[k] for k in src_indices),
            n_i,
            s_i,
            f_i,
            label=f"Recovered cycle word in C_{n_i}({s_i},{f_i})",
        )
        diff = lambda_differential(cyc)
        _require(
            not diff,
            f"Recovered quotient dependency {dep_idx} is not a cycle in C_{n_i}({s_i},{f_i}): {diff}",
        )
        cycles.append(cyc)

    source_dim = sum(1 for _ in _iter_lambda_basis(n_i, s_i + 1, f_i - 1))
    middle_dim = len(middle)
    dim_e2 = middle_dim - rank_out - rank_in
    _require(
        len(cycles) == dim_e2,
        f"Recovered {len(cycles)} cycles, expected dim_E2 = {dim_e2}.",
    )
    del pivots_out, out_log, target, target_index, nonpivot_words, middle
    _bound_lambda_caches(0, 0)

    summary = SparseLambdaE2Summary(
        n=n_i,
        stem=s_i,
        filtration=f_i,
        source_dim=source_dim,
        middle_dim=middle_dim,
        target_dim=target_dim,
        rank_in=rank_in,
        rank_out=rank_out,
        dim_e2=dim_e2,
        augmented_ranks=(),
    )
    return summary, tuple(cycles)


def verify_lr_general_relations() -> tuple[int, int]:
    """Verify LR = RL on 1,205 words, even/odd parity relations on small homology groups (incl. T != 0 at N=2)."""
    comm_count = 0
    for sphere in range(2, 16):
        for stem in range(0, 9):
            for filt in range(0, 4):
                for word in _iter_lambda_basis(sphere, stem, filt):
                    comm_count += 1
                    lhs = left_h0(right_h0((word,), 1))
                    rhs = right_h0(left_h0((word,)), 1)
                    _require(lhs == rhs, f"LR != RL on C_{sphere}({stem},{filt}) word {word}")
    _require(comm_count == 1205, f"Expected 1205 commutation checks, got {comm_count}")

    # Verify both parities on small computed homology groups: N = 2, 3, 4, 5, stems 0..6, filtrations 0..2.
    def _homology_basis_and_duals(
        sphere: int, stem: int, filt: int
    ) -> tuple[
        LambdaE2Data,
        tuple[frozenset[tuple[int, ...]], ...],
        tuple[frozenset[tuple[int, ...]], ...],
    ]:
        data = compute_lambda_e2(sphere, stem, filt)
        if data.dim_e2 == 0:
            return data, (), ()
        _, cycles = recover_quotient_cycles_sparse(sphere, stem, filt)
        duals = compute_functional_witnesses(data, cycles)
        return data, cycles, duals

    def _action_matrix(
        src_cycles: tuple[frozenset[tuple[int, ...]], ...],
        tgt_duals: tuple[frozenset[tuple[int, ...]], ...],
        op,
    ) -> tuple[tuple[int, ...], ...]:
        rows = len(tgt_duals)
        cols = len(src_cycles)
        mat = [[0] * cols for _ in range(rows)]
        for j, cyc in enumerate(src_cycles):
            img = op(cyc)
            for i, func in enumerate(tgt_duals):
                mat[i][j] = len(func & img) % 2
        return tuple(tuple(r) for r in mat)

    parity_checks = 0
    saw_nonzero_t_n2 = False
    saw_nonzero_odd_l2 = False
    for sphere in (2, 3, 4, 5):
        for stem in range(0, 7):
            # Cache bases for f = 0..4 at fixed (sphere, stem).
            groups = {f: _homology_basis_and_duals(sphere, stem, f) for f in range(0, 5)}
            for f in range(0, 3):
                _, cyc0, _ = groups[f]
                _, cyc1, dual1 = groups[f + 1]
                _, _, dual2 = groups[f + 2]
                if not cyc0:
                    continue
                parity_checks += 1
                l0 = _action_matrix(cyc0, dual1, left_h0)
                r0 = _action_matrix(cyc0, dual1, lambda ch: right_h0(ch, 1))
                l1 = _action_matrix(cyc1, dual2, left_h0)
                r1 = _action_matrix(cyc1, dual2, lambda ch: right_h0(ch, 1))
                n_src = len(cyc0)
                t0 = _gf2_mat_add(l0, r0)
                t1 = _gf2_mat_add(l1, r1)
                lt = _gf2_mat_mul(l1, t0, cols=n_src)
                rt = _gf2_mat_mul(r1, t0, cols=n_src)
                l2 = _gf2_mat_mul(l1, l0, cols=n_src)
                lr = _gf2_mat_mul(l1, r0, cols=n_src)
                rl = _gf2_mat_mul(r1, l0, cols=n_src)
                r2 = _gf2_mat_mul(r1, r0, cols=n_src)
                t2 = _gf2_mat_mul(t1, t0, cols=n_src)
                zero_mat = tuple(tuple(0 for _ in range(n_src)) for _ in range(len(dual2)))
                _require(lr == rl, f"Homology lr != rl at S^{sphere}({stem},{f})")
                if sphere % 2 == 0:
                    _require(lt == zero_mat, f"Even N={sphere}: lT != 0 at ({stem},{f})")
                    _require(l2 == lr, f"Even N={sphere}: l^2 != lr at ({stem},{f})")
                    _require(t2 == rt, f"Even N={sphere}: T^2 != rT at ({stem},{f})")
                    if sphere == 2 and any(bit for row in t0 for bit in row):
                        saw_nonzero_t_n2 = True
                else:
                    _require(lt == rt, f"Odd N={sphere}: lT != rT at ({stem},{f})")
                    _require(l2 == r2, f"Odd N={sphere}: l^2 != r^2 at ({stem},{f})")
                    _require(t2 == zero_mat, f"Odd N={sphere}: T^2 != 0 at ({stem},{f})")
                    if any(bit for row in l2 for bit in row):
                        saw_nonzero_odd_l2 = True
                # Verify that any cycle v lying in C_{N-1} has Dv in C_N with d(Dv) = Lv + Rv.
                for cyc in cyc0:
                    if all((not w) or (w[0] < sphere - 1) for w in cyc):
                        dv = derivation_D(cyc, sphere=sphere - 1)
                        for term in dv:
                            _validate_admissible_word(term, max_first=sphere - 1)
                        _require(
                            lambda_differential(dv) == (left_h0(cyc) ^ right_h0(cyc, 1)),
                            f"d(Dv) != Lv + Rv for C_{sphere - 1} cycle {sorted(cyc)}",
                        )

    _require(saw_nonzero_t_n2, "Expected a nonzero T = l + r witness at N = 2")
    _require(saw_nonzero_odd_l2, "Expected a nonzero l^2 = r^2 witness at odd N")
    return comm_count, parity_checks


def check_simultaneous_section_candidate(
    section_rg_coords: tuple[int, int, int, int, int],
    *,
    left_m: tuple[tuple[int, ...], ...],
    right_m: tuple[tuple[int, ...], ...],
) -> None:
    """Test whether a candidate image w = s([RG]) in M = <x, y, rx, ry, t> defines a simultaneous section.

    Raises AssertionError for the specific violated condition (Hopf lift, induced left-linearity, or r^2=0).
    """
    if len(section_rg_coords) != 5 or any(
        type(bit) is not int or bit not in (0, 1) for bit in section_rg_coords
    ):
        raise ValueError(
            f"section_rg_coords must be a 5-tuple of exact bits 0/1, got {section_rg_coords!r}"
        )
    # In basis (x, y, rx, ry, t): H_14(x) = [RG], H_14(rx) = [R^2 G], H_14(y) = H_14(ry) = H_14(t) = 0.
    # For H_14(w) = [RG], we must have coeff_x == 1 and coeff_rx == 0.
    _require(
        section_rg_coords[0] == 1 and section_rg_coords[2] == 0,
        f"Candidate {section_rg_coords} does not lift [RG] under H_14|_M (needs coeff_x=1, coeff_rx=0).",
    )
    lw = _gf2_mat_vec(left_m, section_rg_coords)
    _require(
        lw == (0, 0, 0, 0, 0),
        f"Candidate {section_rg_coords} violates induced left-linearity: l(w) = {lw} != 0.",
    )
    r2w = _gf2_mat_vec(right_m, _gf2_mat_vec(right_m, section_rg_coords))
    _require(
        r2w == (0, 0, 0, 0, 0),
        f"Candidate {section_rg_coords} violates r^2 = 0 on [RG]: r^2(w) = {r2w} != 0.",
    )


def _compute_module_row_sparse(
    n: int,
    stem: int,
    filtration: int,
    *,
    ordered_cycles_fn,
    recover_cycles: bool = False,
    primitive_targets: dict[str, frozenset[tuple[int, ...]]] | None = None,
    verify_d_squared: bool = True,
) -> tuple[
    SparseModuleRow,
    tuple[frozenset[tuple[int, ...]], ...],
    dict[str, frozenset[tuple[int, ...]]],
]:
    """Single-pass sparse computation for one row: incoming (traced), optional nonpivot cycles, dual basis, outgoing."""
    source = list(_iter_lambda_basis(n, stem + 1, filtration - 1))
    middle = list(_iter_lambda_basis(n, stem, filtration))
    source_dim = len(source)
    middle_dim = len(middle)
    middle_index = {w: i for i, w in enumerate(middle)}

    def _in_cols(
        src_words: list[tuple[int, ...]], mid_idx: dict[tuple[int, ...], int]
    ) -> Iterator[set[int]]:
        for step, word in enumerate(src_words):
            if (step & 16383) == 0:
                _bound_lambda_caches()
            terms = d1(word)
            col: set[int] = set()
            for term in terms:
                idx = mid_idx.get(term)
                if idx is None:
                    raise AssertionError(
                        f"d1({word}) landed outside C_{n}({stem},{filtration}): {term}"
                    )
                col.add(idx)
            if verify_d_squared:
                twice: set[tuple[int, ...]] = set()
                for term in terms:
                    twice ^= d1(term)
                _require(
                    not twice,
                    f"D_+ D_-({word}) != 0 in C_{n}({stem},{filtration}): {twice}",
                )
            yield col

    pivots_in_traced, in_log, _ = _sparse_elim_traced(_in_cols(source, middle_index))
    rank_in = len(pivots_in_traced)
    pivots_in = {p: col for p, (col, _) in pivots_in_traced.items()}
    nonpivot_words = [middle[i] for i in range(middle_dim) if i not in pivots_in]

    recovered_primitives: dict[str, frozenset[tuple[int, ...]]] = {}
    if primitive_targets:
        for label, tgt_chain in primitive_targets.items():
            prim = _find_primitive_traced(
                n, stem, filtration, tgt_chain, source, middle_index, pivots_in_traced, in_log
            )
            _require(
                prim is not None,
                f"Target {label} failed to lie in im(D_-) of C_{n}({stem},{filtration}).",
            )
            recovered_primitives[label] = prim
    del pivots_in_traced, in_log, source
    _bound_lambda_caches(0, 0)

    # Outgoing elimination on nonpivot middle words (computes exact outgoing rank AND optionally recovers cycles).
    target = list(_iter_lambda_basis(n, stem - 1, filtration + 1))
    target_dim = len(target)
    target_index = {w: i for i, w in enumerate(target)}

    def _out_cols(
        words_iter: list[tuple[int, ...]], tgt_idx: dict[tuple[int, ...], int]
    ) -> Iterator[set[int]]:
        for step, word in enumerate(words_iter):
            if (step & 16383) == 0:
                _bound_lambda_caches()
            terms = d1(word)
            col: set[int] = set()
            for term in terms:
                idx = tgt_idx.get(term)
                if idx is None:
                    raise AssertionError(
                        f"d1({word}) landed outside C_{n}({stem - 1},{filtration + 1}): {term}"
                    )
                col.add(idx)
            yield col

    if recover_cycles:
        pivots_out_traced, out_log, out_deps = _sparse_elim_traced(
            _out_cols(nonpivot_words, target_index)
        )
        rank_out = len(pivots_out_traced)
        recovered_cycles: list[frozenset[tuple[int, ...]]] = []
        for dep_idx, used in out_deps:
            src_indices = [dep_idx] + _expand_sparse_trace(used, out_log)
            cyc = _validate_bidegree_chain(
                (nonpivot_words[k] for k in src_indices),
                n,
                stem,
                filtration,
                label=f"Recovered cycle word in C_{n}({stem},{filtration})",
            )
            diff = lambda_differential(cyc)
            _require(not diff, f"Recovered dependency {dep_idx} is not a cycle: {diff}")
            recovered_cycles.append(cyc)
        del pivots_out_traced, out_log
    else:
        pivots_out = sparse_gf2_echelon(_out_cols(nonpivot_words, target_index))
        rank_out = len(pivots_out)
        recovered_cycles = []
        del pivots_out
    del target, target_index, nonpivot_words
    _bound_lambda_caches(0, 0)

    dim_e2 = middle_dim - rank_out - rank_in
    if recover_cycles:
        _require(len(recovered_cycles) == dim_e2, f"Recovered {len(recovered_cycles)} != {dim_e2}")

    ordered_reps = tuple(ordered_cycles_fn(tuple(recovered_cycles)))
    _require(len(ordered_reps) == dim_e2, f"Expected {dim_e2} basis reps, got {len(ordered_reps)}")

    # Compute successive augmented ranks by adjoining ordered_reps to pivots_in.
    aug_piv = dict(pivots_in)
    aug_ranks: list[int] = []
    for rep in ordered_reps:
        checked = _validate_bidegree_chain(
            rep, n, stem, filtration, label=f"Basis rep in C_{n}({stem},{filtration})"
        )
        _require(not lambda_differential(checked), "Basis representative is not a cycle")
        work = {middle_index[w] for w in checked}
        while work:
            pivot = max(work)
            existing = aug_piv.get(pivot)
            if existing is None:
                aug_piv[pivot] = work
                break
            work ^= existing
        aug_ranks.append(len(aug_piv))
    del aug_piv

    dual_funcs, pairing = _construct_sparse_dual_basis(
        pivots_in, middle, middle_index, ordered_reps, n, stem, filtration
    )
    del pivots_in, middle, middle_index
    _bound_lambda_caches(0, 0)

    summary = SparseLambdaE2Summary(
        n=n,
        stem=stem,
        filtration=filtration,
        source_dim=source_dim,
        middle_dim=middle_dim,
        target_dim=target_dim,
        rank_in=rank_in,
        rank_out=rank_out,
        dim_e2=dim_e2,
        augmented_ranks=tuple(aug_ranks),
    )
    row = SparseModuleRow(
        summary=summary,
        representatives=ordered_reps,
        dual_functionals=dual_funcs,
        pairing_matrix=pairing,
    )
    return row, tuple(recovered_cycles), recovered_primitives


def verify_s14_module_full() -> S14ModuleResult:
    """Compute the full Batch 12 simultaneous F_2[l, r]-module, bases, certificates, and Hopf section obstruction."""
    comm_count, parity_checks = verify_lr_general_relations()
    direct = verify_s14_direct_product_identities()

    # Recheck V with dV = RZ (from W with dW = R^2 B, dL = HW + RT).
    inc15_6 = compute_lambda_incoming(15, 33, 6, verify_d_squared=False)
    w69 = find_boundary_primitive(inc15_6, right_h0(REP_S15_B, 2))
    _require(w69 is not None and len(w69) == 69, "Failed to recover 69-term W")
    rz = right_h0(EXPECTED_Z14, 1)
    v_chain = (
        w69
        ^ hopf_section(15, right_h0(REP_T29, 1))
        ^ lambda_differential(hopf_section(15, REP_L29))
    )
    _require(hopf_map(15, v_chain) == frozenset() and len(v_chain) == 59, "Unexpected V")
    _require(lambda_differential(v_chain) == rz, "dV != RZ")

    a_cyc = REP_S14_A
    ra = right_h0(a_cyc, 1)
    r2a = right_h0(a_cyc, 2)
    r3a = right_h0(a_cyc, 3)
    z_cyc = EXPECTED_Z14
    p_cyc = theta_map(15, REP_G27)
    rp = right_h0(p_cyc, 1)
    r2p = right_h0(p_cyc, 2)
    r3p = right_h0(p_cyc, 3)

    # Row f = 4: [A]
    row4, _, _ = _compute_module_row_sparse(
        14, 33, 4, ordered_cycles_fn=lambda _: (a_cyc,)
    )
    _require(
        (
            row4.summary.source_dim,
            row4.summary.middle_dim,
            row4.summary.target_dim,
            row4.summary.rank_in,
            row4.summary.rank_out,
            row4.summary.dim_e2,
            row4.summary.augmented_ranks,
        )
        == (86, 865, 4700, 84, 780, 1, (85,)),
        f"Unexpected (14,33,4) row: {row4.summary}",
    )

    # Row f = 5: [RA, Z]
    row5, _, _ = _compute_module_row_sparse(
        14, 33, 5, ordered_cycles_fn=lambda _: (ra, z_cyc)
    )
    _require(
        (
            row5.summary.source_dim,
            row5.summary.middle_dim,
            row5.summary.target_dim,
            row5.summary.rank_in,
            row5.summary.rank_out,
            row5.summary.dim_e2,
            row5.summary.augmented_ranks,
        )
        == (902, 5138, 19788, 818, 4318, 2, (819, 820)),
        f"Unexpected (14,33,5) row: {row5.summary}",
    )

    # Row f = 6: recover 3 nonpivot quotient dependencies, select c = second dependency, basis [p, c, R^2 A].
    c_holder: list[frozenset[tuple[int, ...]]] = []

    def _select_f6(deps: tuple[frozenset[tuple[int, ...]], ...]) -> tuple[frozenset[tuple[int, ...]], ...]:
        _require(len(deps) == 3, f"Expected 3 dependencies in f=6, got {len(deps)}")
        c_cand = deps[1]
        _require(len(c_cand) == 45, f"Expected 45-term c, got {len(c_cand)}")
        _require(max(c_cand) == (12, 3, 5, 7, 3, 3), f"Unexpected max word in c: {max(c_cand)}")
        for w in c_cand:
            _validate_admissible_word(w, max_first=12, label="c word in C_13")
        c_holder.append(c_cand)
        return (p_cyc, c_cand, r2a)

    row6, _, _ = _compute_module_row_sparse(
        14, 33, 6, ordered_cycles_fn=_select_f6, recover_cycles=True
    )
    cycle_c = c_holder[0]
    rc = right_h0(cycle_c, 1)
    r2c = right_h0(cycle_c, 2)
    _require(
        (
            row6.summary.source_dim,
            row6.summary.middle_dim,
            row6.summary.target_dim,
            row6.summary.rank_in,
            row6.summary.rank_out,
            row6.summary.dim_e2,
            row6.summary.augmented_ranks,
        )
        == (5590, 22378, 67513, 4727, 17648, 3, (4728, 4729, 4730)),
        f"Unexpected (14,33,6) row: {row6.summary}",
    )

    # Row f = 7: recover 3 nonpivot quotient dependencies, select b = first dependency,
    # trace primitive for R^3 A in C_14(34, 6), basis [Rp, Rc, b].
    b_holder: list[frozenset[tuple[int, ...]]] = []

    def _select_f7(deps: tuple[frozenset[tuple[int, ...]], ...]) -> tuple[frozenset[tuple[int, ...]], ...]:
        _require(len(deps) == 3, f"Expected 3 dependencies in f=7, got {len(deps)}")
        b_cand = deps[0]
        _require(len(b_cand) == 44, f"Expected 44-term b, got {len(b_cand)}")
        _require(max(b_cand) == (5, 5, 3, 6, 6, 5, 3), f"Unexpected max word in b: {max(b_cand)}")
        for w in b_cand:
            _validate_admissible_word(w, max_first=12, label="b word in C_13")
        b_holder.append(b_cand)
        return (rp, rc, b_cand)

    row7, _, prims7 = _compute_module_row_sparse(
        14,
        33,
        7,
        ordered_cycles_fn=_select_f7,
        recover_cycles=True,
        primitive_targets={"R^3 A": r3a},
    )
    cycle_b = b_holder[0]
    rb = right_h0(cycle_b, 1)
    prim_r3a = prims7["R^3 A"]
    _require(
        (
            row7.summary.source_dim,
            row7.summary.middle_dim,
            row7.summary.target_dim,
            row7.summary.rank_in,
            row7.summary.rank_out,
            row7.summary.dim_e2,
            row7.summary.augmented_ranks,
        )
        == (25193, 78774, 197074, 20031, 58740, 3, (20032, 20033, 20034)),
        f"Unexpected (14,33,7) row: {row7.summary}",
    )

    # Row f = 8 (computed ONCE): trace primitives for R^2 c + R^2 p and Rb in C_14(34, 7),
    # build verified dual functional for R^2 p, and compute exact outgoing rank.
    row8, _, prims8 = _compute_module_row_sparse(
        14,
        33,
        8,
        ordered_cycles_fn=lambda _: (r2p,),
        recover_cycles=False,
        primitive_targets={"R^2 c + R^2 p": r2c ^ r2p, "Rb": rb},
    )
    prim_r2c_r2p = prims8["R^2 c + R^2 p"]
    prim_rb = prims8["Rb"]
    _require(
        (
            row8.summary.source_dim,
            row8.summary.middle_dim,
            row8.summary.target_dim,
            row8.summary.rank_in,
            row8.summary.rank_out,
            row8.summary.dim_e2,
            row8.summary.augmented_ranks,
        )
        == (91441, 236584, 507692, 68798, 167785, 1, (68799,)),
        f"Unexpected (14,33,8) row: {row8.summary}",
    )

    # Verify v in C_13, Dv in C_14, d(Dv) = Lv + Rv for v = A, Z, c, b and translates via commutation.
    derivation_primitives: dict[str, frozenset[tuple[int, ...]]] = {}
    for label, v_cyc, expected_dv_len in (
        ("A", a_cyc, 8),
        ("Z", z_cyc, 24),
        ("c", cycle_c, 220),
        ("b", cycle_b, 237),
    ):
        for w in v_cyc:
            _validate_admissible_word(w, max_first=12, label=f"{label} in C_13")
        dv = derivation_D(v_cyc, sphere=13)
        _require(len(dv) == expected_dv_len, f"Expected {expected_dv_len}-term D({label}), got {len(dv)}")
        for w in dv:
            _validate_admissible_word(w, max_first=13, label=f"D({label}) in C_14")
        _require(
            lambda_differential(dv) == (left_h0(v_cyc) ^ right_h0(v_cyc, 1)),
            f"d(D({label})) != L({label}) + R({label})",
        )
        derivation_primitives[label] = dv

    # Verify all 10 supplementary inventory primitives (sphere, bidegree, and exact boundary).
    _validate_bidegree_chain(w69, 15, 34, 5, label="W in C_15(34,5)")
    _require(lambda_differential(w69) == right_h0(REP_S15_B, 2), "dW != R^2 B")
    _validate_bidegree_chain(BATCH10_PRIMITIVE_Q, 27, 21, 4, label="Q in C_27(21,4)")
    _require(
        lambda_differential(BATCH10_PRIMITIVE_Q) == (left_h0(REP_G27) ^ right_h0(REP_G27, 1)),
        "dQ != L_0 G + RG",
    )
    _validate_bidegree_chain(direct.dg_plus_q_primitive, 27, 22, 3, label="prim(DG+Q) in C_27(22,3)")
    _require(lambda_differential(direct.dg_plus_q_primitive) == direct.dg_plus_q, "d(prim(DG+Q)) != DG + Q")
    r_dg = right_h0(direct.dg_chain, 1)
    _validate_bidegree_chain(r_dg, 27, 21, 5, label="R DG in C_27(21,5)")
    _require(
        lambda_differential(r_dg) == (right_h0(left_h0(REP_G27), 1) ^ right_h0(REP_G27, 2)),
        "d(R DG) != R L_0 G + R^2 G",
    )

    # Check translates via commutation and both L, R on the last class R^2 p (no truncation assumption at f=9!).
    r_da = right_h0(derivation_primitives["A"], 1)
    _validate_bidegree_chain(r_da, 14, 34, 5, label="R DA in C_14(34,5)")
    _require(
        lambda_differential(r_da) == (left_h0(ra) ^ r2a),
        "d(R DA) != L(RA) + R^2 A",
    )
    r2_da = right_h0(derivation_primitives["A"], 2)
    _validate_bidegree_chain(r2_da, 14, 34, 6, label="R^2 DA in C_14(34,6)")
    _require(
        lambda_differential(r2_da) == (left_h0(r2a) ^ r3a),
        "d(R^2 DA) != L(R^2 A) + R^3 A",
    )
    r_dc = right_h0(derivation_primitives["c"], 1)
    _validate_bidegree_chain(r_dc, 14, 34, 7, label="R Dc in C_14(34,7)")
    _require(
        lambda_differential(r_dc) == (left_h0(rc) ^ r2c),
        "d(R Dc) != L(Rc) + R^2 c",
    )
    _require(
        lambda_differential(direct.primitive_k_r3p) == r3p,
        "dK != R^3 p",
    )
    _require(
        lambda_differential(right_h0(direct.j15_g_chain, 2)) == left_h0(r2p),
        "d(R^2 J_15 G) != L(R^2 p)",
    )
    db_plus_prim_rb = derivation_primitives["b"] ^ prim_rb
    _validate_bidegree_chain(db_plus_prim_rb, 14, 34, 7, label="Db + prim_rb in C_14(34,7)")
    _require(
        lambda_differential(db_plus_prim_rb) == left_h0(cycle_b),
        "d(Db + prim_rb) != L(b)",
    )
    dz_plus_v = derivation_primitives["Z"] ^ v_chain
    _validate_bidegree_chain(dz_plus_v, 14, 34, 5, label="DZ + V in C_14(34,5)")
    _require(
        lambda_differential(dz_plus_v) == left_h0(z_cyc),
        "d(DZ + V) != L(Z)",
    )
    r2da_plus_prim_r3a = r2_da ^ prim_r3a
    _validate_bidegree_chain(r2da_plus_prim_r3a, 14, 34, 6, label="R^2 DA + prim_r3a in C_14(34,6)")
    _require(
        lambda_differential(r2da_plus_prim_r3a) == left_h0(r2a),
        "d(R^2 DA + prim_r3a) != L(R^2 A)",
    )

    # Assemble the 10-dimensional simultaneous F_2[l, r]-module on filtrations 4..8:
    # Ordered basis: (a, ra, z, x, y, r2a, rx, ry, u, t)
    rows_map = {
        (14, 33, 4): row4,
        (14, 33, 5): row5,
        (14, 33, 6): row6,
        (14, 33, 7): row7,
        (14, 33, 8): row8,
    }
    basis_labels = ("a", "ra", "z", "x", "y", "r2a", "rx", "ry", "u", "t")
    basis_info = (
        (4, a_cyc),
        (5, ra),
        (5, z_cyc),
        (6, p_cyc),
        (6, cycle_c),
        (6, r2a),
        (7, rp),
        (7, rc),
        (7, cycle_b),
        (8, r2p),
    )
    filt_offsets = {4: 0, 5: 1, 6: 3, 7: 6, 8: 9}

    left_mat_list = [[0] * 10 for _ in range(10)]
    right_mat_list = [[0] * 10 for _ in range(10)]
    for col_j, (filt, rep) in enumerate(basis_info):
        if filt == 8:
            # Both L(R^2 p) and R(R^2 p) already certified as boundaries in C_14(33, 9) above.
            continue
        tgt_row = rows_map[(14, 33, filt + 1)]
        offset = filt_offsets[filt + 1]
        l_img = left_h0(rep)
        r_img = right_h0(rep, 1)
        for local_i, dual_f in enumerate(tgt_row.dual_functionals):
            left_mat_list[offset + local_i][col_j] = len(dual_f & l_img) % 2
            right_mat_list[offset + local_i][col_j] = len(dual_f & r_img) % 2

    left_matrix = tuple(tuple(r) for r in left_mat_list)
    right_matrix = tuple(tuple(r) for r in right_mat_list)

    # Verify exact expected action images on all 10 basis vectors.
    expected_r = {
        0: 1,  # r(a) = ra
        1: 5,  # r(ra) = r2a
        2: None,  # r(z) = 0
        3: 6,  # r(x) = rx
        4: 7,  # r(y) = ry
        5: None,  # r(r2a) = 0
        6: 9,  # r(rx) = t
        7: 9,  # r(ry) = t
        8: None,  # r(u) = 0
        9: None,  # r(t) = 0
    }
    expected_l = {
        0: 1,  # l(a) = ra
        1: 5,  # l(ra) = r2a
        2: None,  # l(z) = 0
        3: None,  # l(x) = 0
        4: 7,  # l(y) = ry
        5: None,  # l(r2a) = 0
        6: None,  # l(rx) = 0
        7: 9,  # l(ry) = t
        8: None,  # l(u) = 0
        9: None,  # l(t) = 0
    }
    for j in range(10):
        for i in range(10):
            _require(
                right_matrix[i][j] == (1 if expected_r[j] == i else 0),
                f"right_matrix[{i}][{j}] = {right_matrix[i][j]}, expected {1 if expected_r[j] == i else 0}",
            )
            _require(
                left_matrix[i][j] == (1 if expected_l[j] == i else 0),
                f"left_matrix[{i}][{j}] = {left_matrix[i][j]}, expected {1 if expected_l[j] == i else 0}",
            )

    # Verify commutation and even-sphere relations on the full 10x10 module.
    lr_mat = _gf2_mat_mul(left_matrix, right_matrix)
    rl_mat = _gf2_mat_mul(right_matrix, left_matrix)
    _require(lr_mat == rl_mat, "10x10 matrices fail LR = RL")
    t_mat = _gf2_mat_add(left_matrix, right_matrix)
    zero10 = tuple(tuple(0 for _ in range(10)) for _ in range(10))
    _require(_gf2_mat_mul(left_matrix, t_mat) == zero10, "10x10 fails lT = 0")
    _require(_gf2_mat_mul(left_matrix, left_matrix) == lr_mat, "10x10 fails l^2 = lr")
    _require(_gf2_mat_mul(t_mat, t_mat) == _gf2_mat_mul(right_matrix, t_mat), "10x10 fails T^2 = rT")

    # Restrict to the 5-dimensional summand M = <x, y, rx, ry, t> (indices 3, 4, 6, 7, 9).
    m_idx = (3, 4, 6, 7, 9)
    left_m = tuple(tuple(left_matrix[i][j] for j in m_idx) for i in m_idx)
    right_m = tuple(tuple(right_matrix[i][j] for j in m_idx) for i in m_idx)
    t_vec = (0, 0, 0, 0, 1)

    # 5.2: Right splitting M = <x, rx, t> (+) <x+y, rx+ry>, socle ker(l) cap ker(r) = F t,
    # and every nonzero v in M hits t by maximal nonvanishing r-power then l-power -> indecomposable.
    r_split_basis = (
        (1, 0, 0, 0, 0),  # x
        (0, 0, 1, 0, 0),  # rx
        (0, 0, 0, 0, 1),  # t
        (1, 1, 0, 0, 0),  # x + y
        (0, 0, 1, 1, 0),  # rx + ry
    )
    _require(_gf2_dense_rank(r_split_basis) == 5, "Right-splitting basis does not have rank 5")
    _require(_gf2_mat_vec(right_m, (1, 1, 0, 0, 0)) == (0, 0, 1, 1, 0), "r(x+y) != rx+ry")
    _require(_gf2_mat_vec(right_m, (0, 0, 1, 1, 0)) == (0, 0, 0, 0, 0), "r^2(x+y) != 0")

    socle_vectors: list[tuple[int, ...]] = []
    for bits in range(1, 32):
        vec = tuple((bits >> k) & 1 for k in range(5))
        lv = _gf2_mat_vec(left_m, vec)
        rv = _gf2_mat_vec(right_m, vec)
        if lv == (0, 0, 0, 0, 0) and rv == (0, 0, 0, 0, 0):
            socle_vectors.append(vec)
        # Apply maximal nonvanishing power of r, then maximal nonvanishing power of l -> must hit t!
        cur = vec
        while True:
            nxt = _gf2_mat_vec(right_m, cur)
            if nxt == (0, 0, 0, 0, 0):
                break
            cur = nxt
        while True:
            nxt = _gf2_mat_vec(left_m, cur)
            if nxt == (0, 0, 0, 0, 0):
                break
            cur = nxt
        _require(
            cur == t_vec,
            f"Nonzero vector {vec} in M failed to reach socle t under maximal r then l: got {cur}",
        )
    _require(socle_vectors == [t_vec], f"Expected socle = [t], got {socle_vectors}")

    # 5.3: Perfect pairing with B = F[l, r] / (l^2 + l r, r^3, l r^2), basis (1, l, r, l r, r^2).
    id5 = tuple(tuple(1 if i == j else 0 for j in range(5)) for i in range(5))
    b_ops = (
        id5,
        left_m,
        right_m,
        _gf2_mat_mul(left_m, right_m),
        _gf2_mat_mul(right_m, right_m),
    )
    # Check annihilator generators kill all of M: l^2 + lr, r^3, lr^2.
    zero5 = tuple(tuple(0 for _ in range(5)) for _ in range(5))
    _require(
        _gf2_mat_add(_gf2_mat_mul(left_m, left_m), _gf2_mat_mul(left_m, right_m)) == zero5,
        "l^2 + lr != 0 on M",
    )
    _require(
        _gf2_mat_mul(right_m, _gf2_mat_mul(right_m, right_m)) == zero5,
        "r^3 != 0 on M",
    )
    _require(
        _gf2_mat_mul(left_m, _gf2_mat_mul(right_m, right_m)) == zero5,
        "lr^2 != 0 on M",
    )
    # Pairing P[i][j] = coeff_t(b_i * m_j) = row 4 of b_ops[i] at col j.
    perfect_pairing = tuple(tuple(op[4][j] for j in range(5)) for op in b_ops)
    perfect_rank = _gf2_dense_rank(perfect_pairing)
    _require(perfect_rank == 5, f"Expected rank-5 perfect pairing, got {perfect_rank}")

    # Verify action compatibility (b * phi_m)(b') = phi_{b*m}(b') = phi_m(b * b') on B's multiplication table.
    # Multiplication on basis (0:1, 1:l, 2:r, 3:lr, 4:r^2) of B:
    # l*(1, l, r, lr, r^2) = (l, lr, lr, 0, 0)
    # r*(1, l, r, lr, r^2) = (r, lr, r^2, 0, 0)
    b_left_idx = (1, 3, 3, None, None)
    b_right_idx = (2, 3, 4, None, None)
    for b_idx in range(5):
        for m_col in range(5):
            e_m = tuple(1 if k == m_col else 0 for k in range(5))
            # Left action: coeff_t(b_idx * (l * m)) == coeff_t((l * b_idx) * m)
            lm = _gf2_mat_vec(left_m, e_m)
            lhs_l = _gf2_mat_vec(b_ops[b_idx], lm)[4]
            rhs_l = 0 if b_left_idx[b_idx] is None else perfect_pairing[b_left_idx[b_idx]][m_col]
            _require(lhs_l == rhs_l, f"Left pairing compatibility failed at b={b_idx}, m={m_col}")
            # Right action: coeff_t(b_idx * (r * m)) == coeff_t((r * b_idx) * m)
            rm = _gf2_mat_vec(right_m, e_m)
            lhs_r = _gf2_mat_vec(b_ops[b_idx], rm)[4]
            rhs_r = 0 if b_right_idx[b_idx] is None else perfect_pairing[b_right_idx[b_idx]][m_col]
            _require(lhs_r == rhs_r, f"Right pairing compatibility failed at b={b_idx}, m={m_col}")

    # 5.4: Hopf restriction H_14|_M -> I, right section x + y, usual target l[RG] = [R^2 G] != 0,
    # and exhaustive ungraded nonexistence of a simultaneous section for the induced zero left action.
    _require(hopf_map(14, p_cyc) == left_h0(REP_G27), "H_14(p) != L_0 G")
    verify_sparse_detector(27, 20, 5, DETECTOR_H14_P, hopf_map(14, p_cyc), expected_value=1)
    verify_sparse_detector(27, 20, 5, DETECTOR_H14_P, right_h0(REP_G27, 1), expected_value=1)
    _require(hopf_map(14, rp) == right_h0(left_h0(REP_G27), 1), "H_14(Rp) != R L_0 G")
    verify_sparse_detector(27, 20, 6, direct.detector_r2g, hopf_map(14, rp), expected_value=1)
    # Usual target left action: l[RG] = [L_0(RG)] = [R L_0 G] = [R^2 G] != 0!
    l_rg = left_h0(right_h0(REP_G27, 1))
    _require(l_rg == right_h0(left_h0(REP_G27), 1), "L_0(RG) != R(L_0 G)")
    verify_sparse_detector(27, 20, 6, direct.detector_r2g, l_rg, expected_value=1)
    # H_14(t) = d(R^2 DG + Y) is a boundary, and H_14(c) = H_14(Rc) = 0 already as chains.
    _require(
        lambda_differential(direct.primitive_h14_r2p) == hopf_map(14, r2p),
        "H_14(R^2 p) != d(R^2 DG + Y)",
    )
    _require(hopf_map(14, cycle_c) == frozenset(), "H_14(c) != 0")
    _require(hopf_map(14, rc) == frozenset(), "H_14(Rc) != 0")

    hopf_kernel_basis = (
        (0, 1, 0, 0, 0),  # y
        (0, 0, 0, 1, 0),  # ry
        (0, 0, 0, 0, 1),  # t
    )
    right_section_rg = (1, 1, 0, 0, 0)  # x + y
    _require(
        _gf2_mat_vec(right_m, _gf2_mat_vec(right_m, right_section_rg)) == (0, 0, 0, 0, 0),
        "Right section x + y is not killed by r^2",
    )

    # Verify exact filtration-6 basis order (p, c, R^2 A) explicitly.
    _require(
        row6.representatives == (p_cyc, cycle_c, r2a),
        "Filtration-6 basis order must be (p, c, R^2 A)",
    )

    # Check ALL 32 ungraded elements of M directly (including all 8 lifts in x + ker H_14|_M):
    # compute l(w) and r^2(w) directly without relying on an arbitrary caught AssertionError.
    zero5_vec = (0, 0, 0, 0, 0)
    lift_diagnostics: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []
    for bits in range(32):
        cand = tuple((bits >> k) & 1 for k in range(5))
        is_lift = cand[0] == 1 and cand[2] == 0
        if not is_lift:
            continue
        lw = _gf2_mat_vec(left_m, cand)
        r2w = _gf2_mat_vec(right_m, _gf2_mat_vec(right_m, cand))
        _require(
            lw != zero5_vec or r2w != zero5_vec,
            f"Unexpectedly found simultaneous section at lift {cand}: l(w)={lw}, r^2(w)={r2w}",
        )
        lift_diagnostics.append((cand, lw, r2w))
    checked_lifts = len(lift_diagnostics)
    _require(checked_lifts == 8, f"Expected 8 lifts in coset x + ker(H_14|_M), got {checked_lifts}")
    _require(
        sum(1 for _, lw, _ in lift_diagnostics if lw == zero5_vec) == 2,
        "Expected exactly 2 lifts in M killed by l",
    )
    _require(
        sum(1 for _, _, r2w in lift_diagnostics if r2w == zero5_vec) == 4,
        "Expected exactly 4 lifts in M killed by r^2",
    )

    return S14ModuleResult(
        rows=rows_map,
        basis_labels=basis_labels,
        cycle_c=cycle_c,
        cycle_b=cycle_b,
        primitive_r3a=prim_r3a,
        primitive_r2c_r2p=prim_r2c_r2p,
        primitive_rb=prim_rb,
        primitive_v_rz=v_chain,
        derivation_primitives=derivation_primitives,
        left_matrix=left_matrix,
        right_matrix=right_matrix,
        perfect_pairing=perfect_pairing,
        perfect_pairing_rank=perfect_rank,
        socle_basis=(t_vec,),
        hopf_kernel_basis=hopf_kernel_basis,
        right_section_image_rg=right_section_rg,
        checked_ungraded_lifts=checked_lifts,
        lr_commutation_count=comm_count,
        small_homology_parity_checks=parity_checks,
        direct_products=direct,
        lift_diagnostics=tuple(lift_diagnostics),
        primitive_w_r2b=w69,
    )


def bidegree(name):
    parts = name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Malformed chart row name {name!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _row_bidegree(
    row: dict[str, str], expected_name: str | None = None
) -> tuple[int, int, int]:
    """Parse numeric (n, stem, Adams filtration) columns and verify consistency with row name."""
    name = row.get("name", "")
    if not isinstance(name, str) or not name:
        raise ValueError(f"Chart row is missing a valid name: {row!r}")
    if expected_name is not None and name != expected_name:
        raise ValueError(f"Chart row key {expected_name!r} disagrees with row['name'] {name!r}")
    try:
        numeric = (int(row["n"]), int(row["stem"]), int(row["Adams filtration"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Chart row {name!r} has invalid numeric degree columns: {row!r}") from exc
    if bidegree(name) != numeric:
        raise ValueError(
            f"Chart row {name!r} name bidegree {bidegree(name)} disagrees with numeric columns {numeric}"
        )
    return numeric


def read_chart_with_counts(
    path: Path, expected_blob: str
) -> tuple[dict[str, dict[str, str]], int]:
    """Hash raw CSV bytes, validate every parsed row's unique name and numeric degree, and return (kept, parsed_count)."""
    data = path.read_bytes()
    prefix = f"blob {len(data)}\0".encode()
    actual_blob = sha1(prefix + data, usedforsecurity=False).hexdigest()
    if actual_blob != expected_blob:
        raise ValueError(f"{path}: expected Git blob {expected_blob}, got {actual_blob}")

    kept: dict[str, dict[str, str]] = {}
    seen_names: set[str] = set()
    kept_stems = {18, 19, 20, 21, 24, 25, 26, 31, 32, 33, 34, 35}
    text = data.decode("utf-8")
    for row in csv.DictReader(io.StringIO(text, newline="")):
        name = row.get("name", "")
        if not name:
            raise ValueError(f"{path}: encountered row with empty name")
        if name in seen_names:
            raise ValueError(f"{path}: duplicate row name {name!r}")
        seen_names.add(name)
        n_val, stem_val, _ = _row_bidegree(row, expected_name=name)
        if stem_val in kept_stems and 10 <= n_val <= 37:
            kept[name] = row
    return kept, len(seen_names)


def read_chart(path, expected_blob):
    kept, _ = read_chart_with_counts(path, expected_blob)
    return kept


def validate_retained_charts(
    charts: dict[int, dict[str, dict[str, str]]],
) -> dict[int, int]:
    """Revalidate EVERY retained row on every page against its key and three numeric columns."""
    counts: dict[int, int] = {}
    for page, chart in charts.items():
        seen_keys: set[str] = set()
        for key, row in chart.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"Page E{page}: invalid chart key {key!r}")
            _row_bidegree(row, expected_name=key)
            seen_keys.add(key)
        counts[page] = len(seen_keys)
    return counts


def targets(row, column):
    raw = row[column]
    if not isinstance(raw, str):
        raise ValueError(f"Column {column!r} must be a string, got {raw!r}")
    if raw == "":
        return ()
    parts = raw.split(";")
    if any(part == "" for part in parts):
        raise ValueError(
            f"Column {column!r} contains an empty target component in {raw!r}"
        )
    return tuple(parts)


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
    validate_retained_charts(charts)
    e2_chart = charts[2]
    e2_counts = Counter(_row_bidegree(row, expected_name=name) for name, row in e2_chart.items())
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
            _row_bidegree(chart[req_name], expected_name=req_name)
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
        filtrations = [
            _row_bidegree(charts[8][name], expected_name=name)[2]
            for name in grades[sphere, 34]
        ]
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
    """Verify source and every named target exist with exact numeric bidegrees and matching map column."""
    _require(source in chart, f"Page E{page}: missing source row {source}")
    _require(
        _row_bidegree(chart[source], expected_name=source) == expected_bidegrees[source],
        f"Page E{page}: source {source} numeric bidegree mismatch",
    )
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
            _row_bidegree(chart[tgt], expected_name=tgt) == expected_bidegrees[tgt],
            f"Page E{page}: target {tgt} numeric bidegree mismatch",
        )


def check_stem33_doubling_charts(charts, stem33: Stem33DoublingResult) -> None:
    """Compare the 10 full stem-33/18 E2 counts and page-by-page E2..E8 graded maps."""
    validate_retained_charts(charts)
    e2_counts = Counter(_row_bidegree(row, expected_name=name) for name, row in charts[2].items())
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
            _require(
                _row_bidegree(chart[name], expected_name=name) == expected_bd,
                f"Page E{page}: row {name} numeric bidegree mismatch",
            )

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


def check_s15_lifting_charts(charts, lifting: S15LiftingResult) -> None:
    """Compare the 6 full Batch 10 E2 counts (from numeric columns) and all 13 E2..E8 map rows."""
    validate_retained_charts(charts)
    e2_counts = Counter(_row_bidegree(row, expected_name=name) for name, row in charts[2].items())
    for key in S15_LIFTING_FULL_BIDEGREES:
        _require(
            e2_counts[key] == lifting.full[key].dim_e2,
            f"E2 numeric multiplicity at {key}: chart has {e2_counts[key]}, lambda computed {lifting.full[key].dim_e2}",
        )

    for page in range(2, 9):
        chart = charts[page]
        t_15_6 = "15_33_6_0" if page == 2 else "15_33_6"
        bidegs = {
            "27_20_4": (27, 20, 4),
            "28_20_4": (28, 20, 4),
            "29_20_4": (29, 20, 4),
            "27_20_5": (27, 20, 5),
            "29_19_3": (29, 19, 3),
            "14_33_4": (14, 33, 4),
            "14_33_5_0": (14, 33, 5),
            "14_33_5_1": (14, 33, 5),
            "14_33_6_0": (14, 33, 6),
            "14_33_6_1": (14, 33, 6),
            "15_33_5_0": (15, 33, 5),
            "15_33_5_1": (15, 33, 5),
            t_15_6: (15, 33, 6),
        }
        for name, expected_bd in bidegs.items():
            _require(name in chart, f"Page E{page}: missing row {name}")
            _require(
                _row_bidegree(chart[name], expected_name=name) == expected_bd,
                f"Page E{page}: row {name} numeric bidegree mismatch",
            )

        _require_chart_map(chart, page, "27_20_4", "E", ("28_20_4",), bidegs)
        _require_chart_map(chart, page, "28_20_4", "E", ("29_20_4",), bidegs)
        _require_chart_map(chart, page, "27_20_4", "h0target", ("27_20_5",), bidegs)
        _require_chart_map(chart, page, "14_33_6_0", "H", ("27_20_5",), bidegs)
        _require_chart_map(chart, page, "29_19_3", "h0target", (), bidegs)
        _require_chart_map(chart, page, "14_33_4", "h0target", ("14_33_5_0",), bidegs)
        _require_chart_map(chart, page, "14_33_5_0", "h0target", ("14_33_6_1",), bidegs)
        _require_chart_map(chart, page, "14_33_5_1", "h0target", (), bidegs)
        _require_chart_map(chart, page, "14_33_5_0", "E", ("15_33_5_0",), bidegs)
        _require_chart_map(chart, page, "14_33_5_1", "E", ("15_33_5_1",), bidegs)
        _require_chart_map(chart, page, "29_20_4", "P", ("14_33_6_0",), bidegs)
        _require_chart_map(chart, page, "14_33_6_0", "E", (), bidegs)
        _require_chart_map(chart, page, "14_33_6_1", "E", (t_15_6,), bidegs)


def check_s14_products_charts(
    charts: dict[int, dict[str, dict[str, str]]],
    products: S14ProductsResult | None = None,
) -> None:
    """Check the 11 Batch 11 E2..E8 map/differential entries, page 3..8 absences, and optional E2 counts."""
    validate_retained_charts(charts)
    if products is not None:
        e2_counts = Counter(
            _row_bidegree(row, expected_name=name) for name, row in charts[2].items()
        )
        for key in S14_PRODUCTS_ACCEPTANCE_BIDEGREES:
            _require(
                e2_counts[key] == products.rows[key].dim_e2,
                f"E2 numeric multiplicity at {key}: chart has {e2_counts[key]}, "
                f"lambda computed {products.rows[key].dim_e2}",
            )

    for page in range(2, 9):
        chart = charts[page]
        bidegs = {
            "27_20_5": (27, 20, 5),
            "27_20_6": (27, 20, 6),
            "28_20_5": (28, 20, 5),
            "28_20_6": (28, 20, 6),
            "29_20_5": (29, 20, 5),
            "29_20_6": (29, 20, 6),
            "14_33_6_0": (14, 33, 6),
            "14_33_7_0": (14, 33, 7),
        }
        if page == 2:
            bidegs["14_33_8"] = (14, 33, 8)
            bidegs["14_34_6_0"] = (14, 34, 6)
        for name, expected_bd in bidegs.items():
            _require(name in chart, f"Page E{page}: missing row {name}")
            _require(
                _row_bidegree(chart[name], expected_name=name) == expected_bd,
                f"Page E{page}: row {name} numeric bidegree mismatch",
            )

        _require_chart_map(chart, page, "27_20_5", "h0target", ("27_20_6",), bidegs)
        _require_chart_map(chart, page, "27_20_6", "h0target", (), bidegs)
        _require_chart_map(chart, page, "27_20_5", "E", ("28_20_5",), bidegs)
        _require_chart_map(chart, page, "27_20_6", "E", ("28_20_6",), bidegs)
        _require_chart_map(chart, page, "28_20_5", "E", ("29_20_5",), bidegs)
        _require_chart_map(chart, page, "28_20_6", "E", ("29_20_6",), bidegs)
        _require_chart_map(chart, page, "29_20_5", "P", ("14_33_7_0",), bidegs)
        _require_chart_map(chart, page, "14_33_6_0", "h0target", ("14_33_7_0",), bidegs)
        _require_chart_map(chart, page, "14_33_7_0", "H", ("27_20_6",), bidegs)
        _require_chart_map(chart, page, "14_33_7_0", "E", (), bidegs)

        if page == 2:
            _require_chart_map(chart, page, "14_33_7_0", "h0target", ("14_33_8",), bidegs)
            _require_chart_map(chart, page, "29_20_6", "P", ("14_33_8",), bidegs)
            _require(
                chart["14_34_6_0"]["drinfo"] == "2",
                f"Page E2: expected 14_34_6_0.drinfo == '2', got {chart['14_34_6_0']['drinfo']!r}",
            )
            _require_chart_map(chart, page, "14_34_6_0", "drtarget", ("14_33_8",), bidegs)
        else:
            _require_chart_map(chart, page, "14_33_7_0", "h0target", (), bidegs)
            _require_chart_map(chart, page, "29_20_6", "P", (), bidegs)
            _require(
                "14_34_6_0" not in chart,
                f"Page E{page}: expected 14_34_6_0 to be absent after d2",
            )
            _require(
                "14_33_8" not in chart,
                f"Page E{page}: expected 14_33_8 to be absent after d2",
            )


def check_s14_module_charts(
    charts: dict[int, dict[str, dict[str, str]]],
    module_result: S14ModuleResult | None = None,
) -> None:
    """Check Batch 12 E2 multiplicities (optional) and literal E2..E8 rows, labels, maps, and absences."""
    validate_retained_charts(charts)
    if module_result is not None:
        e2_counts = Counter(
            _row_bidegree(row, expected_name=name) for name, row in charts[2].items()
        )
        for filt in range(4, 9):
            key = (14, 33, filt)
            _require(
                e2_counts[key] == module_result.rows[key].summary.dim_e2,
                f"E2 numeric multiplicity at {key}: chart has {e2_counts[key]}, "
                f"module computed {module_result.rows[key].summary.dim_e2}",
            )

    for page in range(2, 9):
        chart = charts[page]
        _require("14_33_6_1" in chart, f"Page E{page}: missing row 14_33_6_1")
        _require(
            _row_bidegree(chart["14_33_6_1"], expected_name="14_33_6_1") == (14, 33, 6),
            f"Page E{page}: 14_33_6_1 numeric bidegree mismatch",
        )
        _require(
            targets(chart["14_33_6_1"], "h0target") == (),
            f"Page E{page}: expected blank 14_33_6_1.h0target",
        )
        _require(
            targets(chart["14_33_6_1"], "H") == (),
            f"Page E{page}: expected blank 14_33_6_1.H",
        )

        if page == 2:
            bidegs2 = {
                "14_33_6_2": (14, 33, 6),
                "14_33_7_1": (14, 33, 7),
                "14_33_7_2": (14, 33, 7),
                "14_33_8": (14, 33, 8),
                "15_33_6_1": (15, 33, 6),
                "15_33_7_0": (15, 33, 7),
                "15_33_7_1": (15, 33, 7),
                "14_32_8_0": (14, 32, 8),
                "14_32_9_0": (14, 32, 9),
            }
            for name, bd in bidegs2.items():
                _require(name in chart, f"Page E2: missing row {name}")
                _require(
                    _row_bidegree(chart[name], expected_name=name) == bd,
                    f"Page E2: row {name} numeric bidegree mismatch",
                )

            _require(chart["14_33_6_2"]["label"] == "12 3 5 7 3 3", "Page E2: unexpected 14_33_6_2.label")
            _require_chart_map(chart, 2, "14_33_6_2", "h0target", ("14_33_7_1",), bidegs2)
            _require_chart_map(chart, 2, "14_33_6_2", "H", (), bidegs2)
            _require_chart_map(chart, 2, "14_33_6_2", "E", ("15_33_6_1",), bidegs2)
            _require(chart["14_33_6_2"]["drinfo"] == "2", "Page E2: expected 14_33_6_2.drinfo == '2'")
            _require_chart_map(chart, 2, "14_33_6_2", "drtarget", ("14_32_8_0",), bidegs2)

            _require(chart["14_33_7_1"]["label"] == "10 2 3 5 7 3 3", "Page E2: unexpected 14_33_7_1.label")
            _require_chart_map(chart, 2, "14_33_7_1", "h0target", ("14_33_8",), bidegs2)
            _require_chart_map(chart, 2, "14_33_7_1", "H", (), bidegs2)
            _require_chart_map(chart, 2, "14_33_7_1", "E", ("15_33_7_0",), bidegs2)
            _require(chart["14_33_7_1"]["drinfo"] == "2", "Page E2: expected 14_33_7_1.drinfo == '2'")
            _require_chart_map(chart, 2, "14_33_7_1", "drtarget", ("14_32_9_0",), bidegs2)

            _require(chart["14_33_7_2"]["label"] == "5 5 3 6 6 5 3", "Page E2: unexpected 14_33_7_2.label")
            _require_chart_map(chart, 2, "14_33_7_2", "h0target", (), bidegs2)
            _require_chart_map(chart, 2, "14_33_7_2", "H", (), bidegs2)
            _require_chart_map(chart, 2, "14_33_7_2", "E", ("15_33_7_1",), bidegs2)
            _require(chart["14_33_7_2"]["drinfo"] == "", "Page E2: expected blank 14_33_7_2.drinfo")
            _require_chart_map(chart, 2, "14_33_7_2", "drtarget", (), bidegs2)
        else:
            bidegs_later = {
                "14_33_7_1": (14, 33, 7),
                "15_33_7": (15, 33, 7),
            }
            for name, bd in bidegs_later.items():
                _require(name in chart, f"Page E{page}: missing row {name}")
                _require(
                    _row_bidegree(chart[name], expected_name=name) == bd,
                    f"Page E{page}: row {name} numeric bidegree mismatch",
                )
            _require(
                chart["14_33_7_1"]["label"] == "5 5 3 6 6 5 3",
                f"Page E{page}: unexpected 14_33_7_1.label",
            )
            _require_chart_map(chart, page, "14_33_7_1", "h0target", (), bidegs_later)
            _require_chart_map(chart, page, "14_33_7_1", "H", (), bidegs_later)
            _require_chart_map(chart, page, "14_33_7_1", "E", ("15_33_7",), bidegs_later)
            _require(
                chart["14_33_7_1"]["drinfo"] == "",
                f"Page E{page}: expected blank 14_33_7_1.drinfo",
            )
            _require_chart_map(chart, page, "14_33_7_1", "drtarget", (), bidegs_later)
            _require(
                "14_33_6_2" not in chart,
                f"Page E{page}: expected 14_33_6_2 to be absent after d2",
            )
            _require(
                "14_33_7_2" not in chart,
                f"Page E{page}: expected 14_33_7_2 to be absent after d2",
            )


def verify_all_charts(
    charts: dict[int, dict[str, dict[str, str]]],
    lambda_e2: dict[tuple[int, int, int], LambdaE2Data],
    stem33: Stem33DoublingResult,
    lifting: S15LiftingResult,
    *,
    products: S14ProductsResult | None = None,
    module_result: S14ModuleResult | None = None,
) -> dict[int, int]:
    """Revalidate all retained chart rows at entry and execute every E2..E8 chart comparison."""
    retained_counts = validate_retained_charts(charts)
    grades = defaultdict(list)
    for name, row in charts[8].items():
        grades[_row_bidegree(row, expected_name=name)[:2]].append(name)

    check_tails(charts)
    check_low_filtration_charts(charts, grades, lambda_e2)
    check_stem33_doubling_charts(charts, stem33)
    check_s15_lifting_charts(charts, lifting)
    check_s14_products_charts(charts, products=products)
    check_s14_module_charts(charts, module_result=module_result)
    check_stem_33(charts, grades)
    check_stem_34(charts, grades)
    check_s15_extension(charts, grades)
    check_s16_extension(charts, grades)
    return retained_counts


def format_s14_module_report(mod: S14ModuleResult) -> str:
    """Format the deterministic Batch 12 simultaneous module, all 10 bases, all primitives, duals, pairing, and lifts."""
    d = mod.direct_products
    lines = [
        "Verified Batch 12 simultaneous F_2[l, r]-module in stem 33 on S^14 (filtrations 4 through 8):",
        f"  General relations: LR = RL on {mod.lr_commutation_count} words; "
        f"even/odd parity checks on {mod.small_homology_parity_checks} small homology groups (incl. T != 0 at N=2)",
        "  Sparse E_2 rank and dual-basis table (verified D_+ D_- = 0 on every source word):",
    ]
    for filt in range(4, 9):
        row = mod.rows[(14, 33, filt)]
        s = row.summary
        lines.append(
            f"    (14, 33, {filt}): dims=({s.source_dim}, {s.middle_dim}, {s.target_dim}) "
            f"ranks=({s.rank_in}, {s.rank_out}) dim_E2={s.dim_e2} "
            f"augmented={list(s.augmented_ranks)} pairing={list(row.pairing_matrix)} "
            f"dual_sizes={[len(f) for f in row.dual_functionals]}"
        )
    lines.append("  Ordered basis representative supports from computed rows (filtration 6 order: p, c, R^2 A):")
    rep_names = {
        4: ("a [A]",),
        5: ("ra [RA]", "z [Z]"),
        6: ("x [p]", "y [c]", "r2a [R^2 A]"),
        7: ("rx [Rp]", "ry [Rc]", "u [b]"),
        8: ("t [R^2 p]",),
    }
    for filt in range(4, 9):
        row = mod.rows[(14, 33, filt)]
        for idx, (rname, rep) in enumerate(zip(rep_names[filt], row.representatives)):
            lines.append(
                f"    (14, 33, {filt})[{idx}] {rname} ({len(rep)} terms): {sorted(rep)}"
            )
    lines.extend(
        [
            f"  Recovered c in C_13(33,6) ({len(mod.cycle_c)} terms, max={max(mod.cycle_c)}): {sorted(mod.cycle_c)}",
            f"  Recovered b in C_13(33,7) ({len(mod.cycle_b)} terms, max={max(mod.cycle_b)}): {sorted(mod.cycle_b)}",
            f"  Primitive for R^3 A in C_14(34,6) ({len(mod.primitive_r3a)} terms): {sorted(mod.primitive_r3a)}",
            f"  Primitive for R^2 c + R^2 p in C_14(34,7) ({len(mod.primitive_r2c_r2p)} terms): {sorted(mod.primitive_r2c_r2p)}",
            f"  Primitive for Rb in C_14(34,7) ({len(mod.primitive_rb)} terms): {sorted(mod.primitive_rb)}",
            f"  Rechecked V in C_14(34,5) with dV = RZ ({len(mod.primitive_v_rz)} terms): {sorted(mod.primitive_v_rz)}",
            f"  DG in C_27(21,4) with d(DG) = L_0 G + RG ({len(d.dg_chain)} terms): {sorted(d.dg_chain)}",
            f"  Y in C_27(21,6) with dY = R^3 G ({len(d.primitive_y_r3g)} terms): {sorted(d.primitive_y_r3g)}",
            f"  R^2 DG + Y in C_27(21,6) with d(R^2 DG + Y) = H_14(R^2 p) ({len(d.primitive_h14_r2p)} terms): {sorted(d.primitive_h14_r2p)}",
        ]
    )
    for power in (0, 1, 2):
        r_j15 = right_h0(d.j15_g_chain, power) if d.j15_g_chain else frozenset()
        lines.append(
            f"  R^{power} J_15 G in C_14(34,{6 + power}) with d(R^{power} J_15 G) = L_0(R^{power} p) "
            f"({len(r_j15)} terms): {sorted(r_j15)}"
        )
    lines.append(
        f"  K = A_15(R^3 G) + d(A_15 Y) in C_14(34,8) with dK = R^3 p ({len(d.primitive_k_r3p)} terms): {sorted(d.primitive_k_r3p)}"
    )
    lines.append("  Derivation primitives Dv in C_14 with d(Dv) = Lv + Rv:")
    for label in ("A", "Z", "c", "b"):
        dv = mod.derivation_primitives[label]
        lines.append(f"    D({label}) ({len(dv)} terms): {sorted(dv)}")
    lines.append("  Dual functional supports (each verified against all original incoming columns):")
    for filt in range(4, 9):
        row = mod.rows[(14, 33, filt)]
        for idx, func in enumerate(row.dual_functionals):
            lines.append(f"    (14, 33, {filt})[{idx}] ({len(func)} terms): {sorted(func)}")
    lines.append(f"  Ordered 10-vector basis: {list(mod.basis_labels)}")
    lines.append("  Left action matrix l (10x10 over F_2):")
    for lbl, mrow in zip(mod.basis_labels, mod.left_matrix):
        lines.append(f"    {lbl:>3}: {list(mrow)}")
    lines.append("  Right action matrix r (10x10 over F_2):")
    for lbl, mrow in zip(mod.basis_labels, mod.right_matrix):
        lines.append(f"    {lbl:>3}: {list(mrow)}")
    lines.append(
        f"  Indecomposable summand M = <x, y, rx, ry, t>: socle={list(mod.socle_basis)}, "
        f"perfect pairing with B = F[l,r]/(l^2+lr, r^3, lr^2) rank={mod.perfect_pairing_rank}:"
    )
    for b_lbl, prow in zip(("1", "l", "r", "lr", "r^2"), mod.perfect_pairing):
        lines.append(f"    {b_lbl:>3}: {list(prow)}")
    lines.append(
        f"  Hopf restriction H_14|_M: ker={list(mod.hopf_kernel_basis)} = F[r]y, "
        f"right section s_R([RG])={list(mod.right_section_image_rg)} (x+y), "
        f"induced left action=0 (usual target l[RG]=[R^2 G] != 0), "
        f"simultaneous ungraded lifts checked={mod.checked_ungraded_lifts} (0 valid sections):"
    )
    for cand, lw, r2w in mod.lift_diagnostics:
        lines.append(f"    w={list(cand)}: l(w)={list(lw)}, r^2(w)={list(r2w)}")
    # Complete supplementary primitive inventory (Batch 14 §2.5), keeping all prior lines intact.
    w69 = mod.primitive_w_r2b
    r_dg = right_h0(d.dg_chain, 1) if d.dg_chain else frozenset()
    da = mod.derivation_primitives.get("A", frozenset())
    dz = mod.derivation_primitives.get("Z", frozenset())
    dc = mod.derivation_primitives.get("c", frozenset())
    db = mod.derivation_primitives.get("b", frozenset())
    r_da = right_h0(da, 1) if da else frozenset()
    r2_da = right_h0(da, 2) if da else frozenset()
    r_dc = right_h0(dc, 1) if dc else frozenset()
    db_plus_prim_rb = db ^ mod.primitive_rb
    dz_plus_v = dz ^ mod.primitive_v_rz
    r2da_plus_prim_r3a = r2_da ^ mod.primitive_r3a
    lines.extend(
        [
            "  Supplementary verified primitive inventory (sphere, bidegree, boundary, sorted support):",
            f"    W in C_15(34,5) with dW = R^2 B ({len(w69)} terms): {sorted(w69)}",
            f"    Q in C_27(21,4) with dQ = L_0 G + RG ({len(BATCH10_PRIMITIVE_Q)} terms): {sorted(BATCH10_PRIMITIVE_Q)}",
            f"    Primitive for DG + Q in C_27(22,3) with d(prim) = DG + Q ({len(d.dg_plus_q_primitive)} terms): {sorted(d.dg_plus_q_primitive)}",
            f"    R DG in C_27(21,5) with d(R DG) = R L_0 G + R^2 G ({len(r_dg)} terms): {sorted(r_dg)}",
            f"    R DA in C_14(34,5) with d(R DA) = L_0(RA) + R^2 A ({len(r_da)} terms): {sorted(r_da)}",
            f"    R^2 DA in C_14(34,6) with d(R^2 DA) = L_0(R^2 A) + R^3 A ({len(r2_da)} terms): {sorted(r2_da)}",
            f"    R Dc in C_14(34,7) with d(R Dc) = L_0(Rc) + R^2 c ({len(r_dc)} terms): {sorted(r_dc)}",
            f"    Db + prim_Rb in C_14(34,7) with d(Db + prim_Rb) = L_0 b ({len(db_plus_prim_rb)} terms): {sorted(db_plus_prim_rb)}",
            f"    DZ + V in C_14(34,5) with d(DZ + V) = L_0 Z ({len(dz_plus_v)} terms): {sorted(dz_plus_v)}",
            f"    R^2 DA + prim_R3A in C_14(34,6) with d(R^2 DA + prim_R3A) = L_0(R^2 A) ({len(r2da_plus_prim_r3a)} terms): {sorted(r2da_plus_prim_r3a)}",
        ]
    )
    return "\n".join(lines)


def format_s14_products_report(products: S14ProductsResult) -> str:
    """Format the full offline Batch 11 sparse rank table, witnesses, and detector supports."""
    d = products.direct
    p_chain = theta_map(15, REP_G27)
    lines = [
        "Verified Batch 11 left and right h_0 products on [p] in E_2^{33,*}(S^14):",
        f"  Derivation D checks: free pairs={products.derivation_counts[0]}, "
        f"generators={products.derivation_counts[1]}, small unstable={products.derivation_counts[2]}, "
        f"C_27(20,4)={products.derivation_counts[3]}, C_14(33,6)={products.derivation_counts[4]}",
        f"  Homotopy J_n checks: small={products.homotopy_counts[0]}, C_27(20,4)={products.homotopy_counts[1]}",
        "  Sparse E_2 rank table (verified D_+ D_- = 0 on every source word):",
    ]
    for key in S14_PRODUCTS_ACCEPTANCE_BIDEGREES:
        row = products.rows[key]
        lines.append(
            f"    {key}: dims=({row.source_dim}, {row.middle_dim}, {row.target_dim}) "
            f"ranks=({row.rank_in}, {row.rank_out}) dim_E2={row.dim_e2} "
            f"augmented={list(row.augmented_ranks)}"
        )
    lines.extend(
        [
            f"  p = Theta_15(G) in C_14(33,6) ({len(p_chain)} terms): {sorted(p_chain)}",
            f"  DG in C_27(21,4) with d(DG) = L_0 G + RG ({len(d.dg_chain)} terms): {sorted(d.dg_chain)}",
            f"  DG + Q in C_27(21,4) ({len(d.dg_plus_q)} terms): {sorted(d.dg_plus_q)}",
            f"  Primitive for DG + Q in C_27(22,3) ({len(d.dg_plus_q_primitive)} terms): {sorted(d.dg_plus_q_primitive)}",
            f"  Dp in C_15(34,6) ({len(d.dp_chain)} terms): {sorted(d.dp_chain)}",
            f"  J_15 G in C_14(34,6) with d(J_15 G) = L_0 p ({len(d.j15_g_chain)} terms): {sorted(d.j15_g_chain)}",
            f"  L_0 p in C_14(33,7) ({len(d.l0_p_chain)} terms): {sorted(d.l0_p_chain)}",
            f"  Y in C_27(21,6) with dY = R^3 G ({len(d.primitive_y_r3g)} terms): {sorted(d.primitive_y_r3g)}",
            f"  R^2 DG + Y in C_27(21,6) with d(R^2 DG + Y) = H_14(R^2 p) ({len(d.primitive_h14_r2p)} terms): {sorted(d.primitive_h14_r2p)}",
            f"  K = A_15(R^3 G) + d(A_15 Y) in C_14(34,8) with dK = R^3 p ({len(d.primitive_k_r3p)} terms): {sorted(d.primitive_k_r3p)}",
            f"  Detector for R^2 G (and R L_0 G) in C_27(20,6) ({len(d.detector_r2g)} terms): {sorted(d.detector_r2g)}",
            f"  Pullback detector S_14(det_R2G) for Rp in C_14(33,7) ({len(d.pullback_detector_rp)} terms): {sorted(d.pullback_detector_rp)}",
            f"  Direct sparse detector for Rp in C_14(33,7) ({len(products.detector_rp_direct)} terms): {sorted(products.detector_rp_direct)}",
            f"  Direct sparse detector for R^2 p in C_14(33,8) ({len(products.detector_r2p)} terms): {sorted(products.detector_r2p)}",
            "  Right module generated by [p]: F_2[r]/(r^3) in filtrations 6, 7, 8; left action L_0[p] = 0.",
        ]
    )
    return "\n".join(lines)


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


def format_s15_lifting_witnesses(lifting: S15LiftingResult) -> str:
    """Format deterministic Batch 10 primitives and requested functional supports."""
    lines = [
        "Verified S^15 h_0-lifting obstruction and connecting-map witnesses:",
        f"  T in C_29(20,3) with dT = Ru ({len(REP_T29)} terms): {sorted(REP_T29)}",
        f"  Z = RB + d(ST) in C_14(33,5) ({len(lifting.z_chain)} terms): {sorted(lifting.z_chain)}",
        f"  Primitive for Z'+Z (T'=T+d(15,6)) in C_14(34,4) ({len(lifting.primitive_z_diff)} terms): {sorted(lifting.primitive_z_diff)}",
        f"  L in C_29(21,3) with dL = HW + RT ({len(REP_L29)} terms): {sorted(REP_L29)}",
        f"  V = W + S(RT) + d(SL) in C_14(34,5) with dV = RZ ({len(lifting.v_chain)} terms): {sorted(lifting.v_chain)}",
        f"  W' = W + d(SL) in C_15(34,5) with HW'+RT = 0 ({len(lifting.w_prime)} terms): {sorted(lifting.w_prime)}",
        f"  p = d(S_15 E^2 G) in C_14(33,6) ({len(lifting.p_chain)} terms): {sorted(lifting.p_chain)}",
        f"  Q in C_27(21,4) with dQ = L_0 G + RG ({len(lifting.primitive_q)} terms): {sorted(lifting.primitive_q)}",
        f"  Detector for G in C_27(20,4) and C_29(20,4) ({len(DETECTOR_G)} terms): {sorted(DETECTOR_G)}",
        f"  Detector for H_14(p) and RG in C_27(20,5) ({len(DETECTOR_H14_P)} terms): {sorted(DETECTOR_H14_P)}",
        f"  Pullback detector S_14(DETECTOR_H14_P) in C_14(33,6) ({len(lifting.pullback_detector_p)} terms): {sorted(lifting.pullback_detector_p)}",
        "  Verified functional supports (all checked against every original incoming column):",
    ]
    for key in sorted(lifting.functionals):
        funcs = lifting.functionals[key]
        lines.append(f"    {key}: {len(funcs)} functional(s), support sizes {[len(f) for f in funcs]}")
        for idx, func in enumerate(funcs):
            lines.append(f"      [{idx}] ({len(func)} terms): {sorted(func)}")
    return "\n".join(lines)


def _gf2_mat_pow(
    mat: tuple[tuple[int, ...], ...], power: int
) -> tuple[tuple[int, ...], ...]:
    """Nonnegative integer power of a square F_2 matrix."""
    n = len(mat)
    result = tuple(tuple(1 if i == j else 0 for j in range(n)) for i in range(n))
    base = mat
    exp = power
    while exp > 0:
        if exp & 1:
            result = _gf2_mat_mul(result, base)
        exp >>= 1
        if exp > 0:
            base = _gf2_mat_mul(base, base)
    return result


def _gf2_validate_bit_vec(vec: Iterable[int], expected_len: int, label: str = "vector") -> tuple[int, ...]:
    items = tuple(vec)
    if len(items) != expected_len:
        raise ValueError(f"{label} must have length {expected_len}, got {len(items)}")
    for bit in items:
        if type(bit) is not int or bit not in (0, 1):
            raise ValueError(f"{label} entries must be exact bits 0/1, got {bit!r}")
    return items


def _gf2_validate_bit_mat(
    mat: Iterable[Iterable[int]], rows: int, cols: int, label: str = "matrix"
) -> tuple[tuple[int, ...], ...]:
    out = tuple(_gf2_validate_bit_vec(row, cols, label=f"{label} row") for row in mat)
    if len(out) != rows:
        raise ValueError(f"{label} must have {rows} rows, got {len(out)}")
    return out


def _gf2_nullspace_basis(mat: tuple[tuple[int, ...], ...], cols: int) -> tuple[tuple[int, ...], ...]:
    """Exact basis of ker(mat) in F_2^cols via RREF."""
    rref_rows: list[int] = []
    pivots: list[int] = []
    for row in mat:
        mask = 0
        for j, bit in enumerate(row):
            if bit & 1:
                mask |= 1 << j
        for piv, rmask in zip(pivots, rref_rows):
            if (mask >> piv) & 1:
                mask ^= rmask
        if mask == 0:
            continue
        piv = (mask & -mask).bit_length() - 1
        for k in range(len(rref_rows)):
            if (rref_rows[k] >> piv) & 1:
                rref_rows[k] ^= mask
        rref_rows.append(mask)
        pivots.append(piv)
    piv_map = {p: m for p, m in zip(pivots, rref_rows)}
    piv_set = set(pivots)
    free_cols = [j for j in range(cols) if j not in piv_set]
    basis: list[tuple[int, ...]] = []
    for free_j in free_cols:
        vec = [0] * cols
        vec[free_j] = 1
        for piv, rmask in piv_map.items():
            if (rmask >> free_j) & 1:
                vec[piv] = 1
        basis.append(tuple(vec))
    return tuple(basis)


def _gf2_colspace_basis(
    vectors: Iterable[tuple[int, ...]], dim: int
) -> tuple[tuple[int, ...], ...]:
    """Extract an independent basis of the span of vectors in F_2^dim."""
    pivots: dict[int, int] = {}
    basis: list[tuple[int, ...]] = []
    for vec in vectors:
        mask = 0
        for i, bit in enumerate(vec):
            if bit & 1:
                mask |= 1 << i
        work = mask
        while work:
            p = work.bit_length() - 1
            if p in pivots:
                work ^= pivots[p]
            else:
                pivots[p] = work
                basis.append(vec)
                break
    return tuple(basis)


def _gf2_solve_coords(
    basis: tuple[tuple[int, ...], ...], target: tuple[int, ...], dim: int
) -> tuple[int, ...] | None:
    """Express target as a unique F_2 linear combination of independent basis vectors, or None if not in span."""
    k = len(basis)
    pivots: dict[int, tuple[int, int]] = {}
    for idx, vec in enumerate(basis):
        mask = 0
        for i, bit in enumerate(vec):
            if bit & 1:
                mask |= 1 << i
        comb = 1 << idx
        while mask:
            p = mask.bit_length() - 1
            entry = pivots.get(p)
            if entry is None:
                pivots[p] = (mask, comb)
                break
            pm, pc = entry
            mask ^= pm
            comb ^= pc
    tmask = 0
    for i, bit in enumerate(target):
        if bit & 1:
            tmask |= 1 << i
    tcomb = 0
    while tmask:
        p = tmask.bit_length() - 1
        entry = pivots.get(p)
        if entry is None:
            return None
        pm, pc = entry
        tmask ^= pm
        tcomb ^= pc
    return tuple((tcomb >> j) & 1 for j in range(k))


def _gf2_quotient_basis(
    ambient_basis: tuple[tuple[int, ...], ...],
    subspace_basis: tuple[tuple[int, ...], ...],
    dim: int,
) -> tuple[tuple[int, ...], ...]:
    """Select representatives from ambient_basis forming a basis modulo subspace_basis."""
    pivots: dict[int, int] = {}
    for vec in subspace_basis:
        mask = 0
        for i, bit in enumerate(vec):
            if bit & 1:
                mask |= 1 << i
        while mask:
            p = mask.bit_length() - 1
            if p in pivots:
                mask ^= pivots[p]
            else:
                pivots[p] = mask
                break
    reps: list[tuple[int, ...]] = []
    for vec in ambient_basis:
        mask = 0
        for i, bit in enumerate(vec):
            if bit & 1:
                mask |= 1 << i
        work = mask
        while work:
            p = work.bit_length() - 1
            if p in pivots:
                work ^= pivots[p]
            else:
                pivots[p] = work
                reps.append(vec)
                break
    return tuple(reps)


def verify_left_lowering_and_hopf_identities() -> LeftLoweringResult:
    """Verify Batch 13 §3 left-lowering L C_N <= C_{N-1}, H_N Theta_{N+1}, and homology identities."""
    # 1. Chain-level lowering, H_N L = 0, H_N R = R H_N, and LR = RL on all 1,205 words (2<=N<=15, 0<=s<=8, 0<=f<=3).
    chain_count = 0
    for sphere in range(2, 16):
        for stem in range(0, 9):
            for filt in range(0, 4):
                for word in _iter_lambda_basis(sphere, stem, filt):
                    chain_count += 1
                    lw = left_h0((word,))
                    for term in lw:
                        _validate_admissible_word(
                            term, max_first=sphere - 2, label=f"L({word}) in C_{sphere - 1}"
                        )
                    _require(
                        hopf_map(sphere, lw) == frozenset(),
                        f"H_{sphere}(L({word})) != 0",
                    )
                    rw = right_h0((word,), 1)
                    _require(
                        hopf_map(sphere, rw) == right_h0(hopf_map(sphere, (word,)), 1),
                        f"H_{sphere} R != R H_{sphere} on {word}",
                    )
                    _require(
                        left_h0(rw) == right_h0(lw, 1),
                        f"LR != RL on C_{sphere}({stem},{filt}) word {word}",
                    )
    _require(chain_count == 1205, f"Expected 1205 chain-lowering words, got {chain_count}")

    # Sharpness witness: L(2) = (1, 1) on S^3 (starts at 1 = 3 - 2, leaves C_1).
    sharp_l2 = left_h0([(2,)])
    _require(sharp_l2 == frozenset({(1, 1)}), f"Expected L(2) = (1, 1), got {sorted(sharp_l2)}")
    _require(max(w[0] for w in sharp_l2) == 1, "Sharpness bound failed at L(2)")

    # Required explicit small witnesses: [(0, 0)] != 0, L(2, 4) = (1, 2, 3) on S^3, H_2 P_3 E^2[()] = [(0)] != 0.
    e2_00 = compute_lambda_e2(2, 0, 2)
    _require(
        e2_00.dim_e2 == 1 and e2_00.rank_in == 0 and lambda_differential([(0, 0)]) == frozenset(),
        "Expected [(0, 0)] != 0 in E_2^{0,2}(S^2)",
    )
    _require(
        rank_with_extra_cycles(e2_00, [frozenset({(0, 0)})]) == e2_00.rank_in + 1,
        "[(0, 0)] failed to raise incoming rank",
    )
    l_2_4 = left_h0([(2, 4)])
    _require(l_2_4 == frozenset({(1, 2, 3)}), f"Expected L(2, 4) = (1, 2, 3), got {sorted(l_2_4)}")
    for term in l_2_4:
        _validate_admissible_word(term, max_first=1, label="L(2, 4) in C_2")

    p3_unit = theta_map(3, [()])
    _require(p3_unit == frozenset({(1, 0)}), f"Expected Theta_3(()) = (1, 0), got {sorted(p3_unit)}")
    h2_p3_unit = hopf_map(2, p3_unit)
    _require(h2_p3_unit == frozenset({(0,)}), f"Expected H_2(Theta_3(())) = (0,), got {sorted(h2_p3_unit)}")
    e2_s3_01 = compute_lambda_e2(3, 0, 1)
    _require(
        e2_s3_01.dim_e2 == 1 and rank_with_extra_cycles(e2_s3_01, [h2_p3_unit]) == e2_s3_01.rank_in + 1,
        "Expected H_2 P_3 E^2[()] = [(0)] != 0 in E_2^{0,1}(S^3)",
    )

    # 2. Separately test H_N Theta_{N+1} = ((N-1) mod 2) L on all 1,355 words in C_{2N-1} (2<=N<=15, 0<=s<=8, 0<=f<=3).
    second_hopf_count = 0
    for sphere in range(2, 16):
        parity = (sphere - 1) % 2
        for stem in range(0, 9):
            for filt in range(0, 4):
                for word in _iter_lambda_basis(2 * sphere - 1, stem, filt):
                    second_hopf_count += 1
                    lhs = hopf_map(sphere, theta_map(sphere + 1, (word,)))
                    rhs = left_h0((word,)) if parity else frozenset()
                    _require(
                        lhs == rhs,
                        f"H_{sphere} Theta_{sphere + 1}({word}) = {sorted(lhs)}, expected {sorted(rhs)}",
                    )
    _require(second_hopf_count == 1355, f"Expected 1355 H_N Theta_(N+1) checks, got {second_hopf_count}")

    # 3. Homology statements on the 30 nonzero sources for 2<=N<=5, 0<=s<=6, 0<=f<=2.
    def _basis_and_duals(
        sphere: int, stem: int, filt: int
    ) -> tuple[
        LambdaE2Data,
        tuple[frozenset[tuple[int, ...]], ...],
        tuple[frozenset[tuple[int, ...]], ...],
    ]:
        data = compute_lambda_e2(sphere, stem, filt)
        if data.dim_e2 == 0:
            return data, (), ()
        _, cycles = recover_quotient_cycles_sparse(sphere, stem, filt)
        duals = compute_functional_witnesses(data, cycles)
        return data, cycles, duals

    def _op_mat(
        src_cycles: tuple[frozenset[tuple[int, ...]], ...],
        tgt_duals: tuple[frozenset[tuple[int, ...]], ...],
        op,
    ) -> tuple[tuple[int, ...], ...]:
        return tuple(
            tuple(len(func & op(cyc)) % 2 for cyc in src_cycles) for func in tgt_duals
        )

    homology_sources = 0
    saw_n2_t = False
    for sphere in (2, 3, 4, 5):
        for stem in range(0, 7):
            groups = {f: _basis_and_duals(sphere, stem, f) for f in range(0, 5)}
            tgt_stem = stem - (sphere - 1)
            tgt_groups = (
                {f: _basis_and_duals(2 * sphere - 1, tgt_stem, f) for f in range(0, 4)}
                if tgt_stem >= 0
                else {}
            )
            for f in range(0, 3):
                _, cyc0, _ = groups[f]
                if not cyc0:
                    continue
                homology_sources += 1
                _, cyc1, dual1 = groups[f + 1]
                _, _, dual2 = groups[f + 2]
                l0 = _op_mat(cyc0, dual1, left_h0)
                r0 = _op_mat(cyc0, dual1, lambda ch: right_h0(ch, 1))
                l1 = _op_mat(cyc1, dual2, left_h0)
                r1 = _op_mat(cyc1, dual2, lambda ch: right_h0(ch, 1))
                n_src = len(cyc0)
                t0 = _gf2_mat_add(l0, r0)
                t1 = _gf2_mat_add(l1, r1)
                lt = _gf2_mat_mul(l1, t0, cols=n_src)
                tl = _gf2_mat_mul(t1, l0, cols=n_src)
                rt = _gf2_mat_mul(r1, t0, cols=n_src)
                l2 = _gf2_mat_mul(l1, l0, cols=n_src)
                lr = _gf2_mat_mul(l1, r0, cols=n_src)
                rl = _gf2_mat_mul(r1, l0, cols=n_src)
                r2 = _gf2_mat_mul(r1, r0, cols=n_src)
                t2 = _gf2_mat_mul(t1, t0, cols=n_src)
                zero2 = tuple(tuple(0 for _ in range(n_src)) for _ in range(len(dual2)))
                # Universal relations for BOTH parities (N >= 2):
                _require(lr == rl, f"Homology lr != rl at S^{sphere}({stem},{f})")
                _require(lt == zero2 and tl == zero2, f"Homology lT or Tl != 0 at S^{sphere}({stem},{f})")
                _require(l2 == lr, f"Homology l^2 != lr at S^{sphere}({stem},{f})")
                _require(t2 == rt, f"Homology T^2 != rT at S^{sphere}({stem},{f})")
                if sphere == 2 and any(bit for row in t0 for bit in row):
                    saw_n2_t = True
                if sphere % 2 == 1:
                    _require(rt == zero2, f"Odd N={sphere}: rT != 0 at ({stem},{f})")
                    _require(l2 == r2, f"Odd N={sphere}: l^2 != r^2 at ({stem},{f})")
                    _require(t2 == zero2, f"Odd N={sphere}: T^2 != 0 at ({stem},{f})")

                # Hopf homology relations when target bidegree exists (s >= N-1 and f >= 1).
                if tgt_stem >= 0 and f >= 1:
                    _, h_cyc0, h_dual0 = tgt_groups[f - 1]
                    _, _, h_dual1 = tgt_groups[f]
                    h_mat0 = _op_mat(cyc0, h_dual0, lambda ch, n=sphere: hopf_map(n, ch))
                    h_mat1 = _op_mat(cyc1, h_dual1, lambda ch, n=sphere: hopf_map(n, ch))
                    r_tgt = _op_mat(h_cyc0, h_dual1, lambda ch: right_h0(ch, 1))
                    l_tgt = _op_mat(h_cyc0, h_dual1, left_h0)
                    zero_h1 = tuple(tuple(0 for _ in range(n_src)) for _ in range(len(h_dual1)))
                    _require(_gf2_mat_mul(h_mat1, l0, cols=n_src) == zero_h1, f"H_{sphere} l != 0 at ({stem},{f})")
                    rh_mat = _gf2_mat_mul(r_tgt, h_mat0, cols=n_src)
                    _require(_gf2_mat_mul(h_mat1, r0, cols=n_src) == rh_mat, f"H_{sphere} r != r H_{sphere} at ({stem},{f})")
                    if sphere % 2 == 1:
                        _require(rh_mat == zero_h1, f"Odd N={sphere}: r H_{sphere} != 0 at ({stem},{f})")
                    else:
                        lh_mat = _gf2_mat_mul(l_tgt, h_mat0, cols=n_src)
                        _require(
                            lh_mat == rh_mat,
                            f"Even N={sphere}: l_(2N-1) H_{sphere} != r H_{sphere} at ({stem},{f})",
                        )
    _require(homology_sources == 30, f"Expected 30 nonzero homology sources, got {homology_sources}")
    _require(saw_n2_t, "Expected nonzero T witness on S^2")
    return LeftLoweringResult(
        chain_word_count=chain_count,
        second_hopf_count=second_hopf_count,
        homology_source_count=homology_sources,
        sharp_l2=sharp_l2,
        l_2_4=l_2_4,
        h2_p3_unit=h2_p3_unit,
    )


def build_cyclic_extension_matrices(
    r_k: tuple[tuple[int, ...], ...],
    d: int,
    a_vec: tuple[int, ...],
    b_vec: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Construct (left_v, right_v, q_mat, r_i) for an A-extension of I = F[r]/(r^d) by K."""
    if type(d) is not int or d < 1:
        raise ValueError(f"Cyclic quotient length d must be an exact int >= 1, got {d!r}")
    k = len(r_k)
    r_k_val = _gf2_validate_bit_mat(r_k, k, k, label="r_k")
    a = _gf2_validate_bit_vec(a_vec, k, label="a_vec")
    b = _gf2_validate_bit_vec(b_vec, k, label="b_vec")

    # Compatibility condition: r_k * a == r_k^d * b.
    r_k_d = _gf2_mat_pow(r_k_val, d)
    lhs = _gf2_mat_vec(r_k_val, a)
    rhs = _gf2_mat_vec(r_k_d, b)
    if lhs != rhs:
        raise ValueError(
            f"Incompatible extension pair (a, b) for d={d}: r*a = {lhs} != r^{d}*b = {rhs}"
        )

    dim_v = k + d
    left_v = [[0] * dim_v for _ in range(dim_v)]
    right_v = [[0] * dim_v for _ in range(dim_v)]
    for i in range(k):
        for j in range(k):
            left_v[i][j] = r_k_val[i][j]
            right_v[i][j] = r_k_val[i][j]

    # Basis of quotient lifts: indices k, k+1, ..., k+d-1 representing w_0, ..., w_{d-1}.
    for j in range(d):
        col = k + j
        if j < d - 1:
            right_v[col + 1][col] = 1
        else:
            for i in range(k):
                right_v[i][col] = a[i]
        r_j_b = _gf2_mat_vec(_gf2_mat_pow(r_k_val, j), b)
        for i in range(k):
            left_v[i][col] = r_j_b[i]

    q_mat = tuple(
        tuple(1 if j == k + i else 0 for j in range(dim_v)) for i in range(d)
    )
    r_i = tuple(
        tuple(1 if i == j + 1 else 0 for j in range(d)) for i in range(d)
    )
    left_t = tuple(tuple(row) for row in left_v)
    right_t = tuple(tuple(row) for row in right_v)
    # Verify A = F[l,r]/(l^2 + lr) axioms, q l = 0, and q r_V = r_I q.
    _require(_gf2_mat_mul(left_t, right_t) == _gf2_mat_mul(right_t, left_t), "Extension fails lr = rl")
    _require(
        _gf2_mat_mul(left_t, left_t) == _gf2_mat_mul(left_t, right_t),
        "Extension fails l^2 = lr",
    )
    zero_iv = tuple(tuple(0 for _ in range(dim_v)) for _ in range(d))
    _require(_gf2_mat_mul(q_mat, left_t) == zero_iv, "Extension fails q l = 0")
    _require(_gf2_mat_mul(q_mat, right_t) == _gf2_mat_mul(r_i, q_mat), "Extension fails q r_V = r_I q")
    return left_t, right_t, q_mat, r_i


def validate_extension_matrices(
    left_v: Iterable[Iterable[int]],
    right_v: Iterable[Iterable[int]],
    q_mat: Iterable[Iterable[int]],
    r_i: Iterable[Iterable[int]],
    *,
    degrees_v: Iterable[int] | None = None,
    degrees_i: Iterable[int] | None = None,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...] | None,
    tuple[int, ...] | None,
]:
    """Validate matrices, A-extension relations (including zero spaces), and optional gradings before use."""
    left_rows = tuple(tuple(row) for row in left_v)
    right_rows = tuple(tuple(row) for row in right_v)
    q_rows = tuple(tuple(row) for row in q_mat)
    ri_rows = tuple(tuple(row) for row in r_i)

    dim_v = len(left_rows)
    dim_i = len(ri_rows)
    if len(right_rows) != dim_v:
        raise ValueError(f"right_v must have {dim_v} rows matching left_v, got {len(right_rows)}")
    if len(q_rows) != dim_i:
        raise ValueError(f"q_mat must have {dim_i} rows matching r_i, got {len(q_rows)}")

    l_v = _gf2_validate_bit_mat(left_rows, dim_v, dim_v, label="left_v")
    r_v = _gf2_validate_bit_mat(right_rows, dim_v, dim_v, label="right_v")
    q = _gf2_validate_bit_mat(q_rows, dim_i, dim_v, label="q_mat")
    ri = _gf2_validate_bit_mat(ri_rows, dim_i, dim_i, label="r_i")

    if _gf2_dense_rank(q) != dim_i:
        raise ValueError(
            f"Quotient map q is not surjective: rank(q)={_gf2_dense_rank(q)} != dim(I)={dim_i}"
        )

    deg_v_out: tuple[int, ...] | None = None
    deg_i_out: tuple[int, ...] | None = None
    if degrees_v is not None or degrees_i is not None:
        if degrees_v is None or degrees_i is None:
            raise ValueError("degrees_v and degrees_i must both be provided when grading is specified")
        deg_v_out = tuple(degrees_v)
        deg_i_out = tuple(degrees_i)
        if len(deg_v_out) != dim_v or len(deg_i_out) != dim_i:
            raise ValueError(
                f"degrees_v (len {len(deg_v_out)}) and degrees_i (len {len(deg_i_out)}) "
                f"must match dim_v={dim_v} and dim_i={dim_i}"
            )
        for idx, deg in enumerate(deg_v_out):
            if type(deg) is not int:
                raise ValueError(f"degrees_v[{idx}] must be an exact int, got {deg!r}")
        for idx, deg in enumerate(deg_i_out):
            if type(deg) is not int:
                raise ValueError(f"degrees_i[{idx}] must be an exact int, got {deg!r}")
        for row in range(dim_i):
            for col in range(dim_v):
                if q[row][col] and deg_i_out[row] != deg_v_out[col]:
                    raise ValueError(
                        f"Quotient map q is not degree 0 at ({row}, {col}): "
                        f"deg_I={deg_i_out[row]} != deg_V={deg_v_out[col]}"
                    )
        for row in range(dim_v):
            for col in range(dim_v):
                if l_v[row][col] and deg_v_out[row] != deg_v_out[col] + 1:
                    raise ValueError(
                        f"Left action l_V is not degree 1 at ({row}, {col}): "
                        f"deg_out={deg_v_out[row]} != deg_in+1={deg_v_out[col] + 1}"
                    )
                if r_v[row][col] and deg_v_out[row] != deg_v_out[col] + 1:
                    raise ValueError(
                        f"Right action r_V is not degree 1 at ({row}, {col}): "
                        f"deg_out={deg_v_out[row]} != deg_in+1={deg_v_out[col] + 1}"
                    )
        for row in range(dim_i):
            for col in range(dim_i):
                if ri[row][col] and deg_i_out[row] != deg_i_out[col] + 1:
                    raise ValueError(
                        f"Quotient action r_I is not degree 1 at ({row}, {col}): "
                        f"deg_out={deg_i_out[row]} != deg_in+1={deg_i_out[col] + 1}"
                    )

    if _gf2_mat_mul(l_v, r_v, cols=dim_v) != _gf2_mat_mul(r_v, l_v, cols=dim_v):
        raise ValueError("Extension V violates commutation l_V r_V = r_V l_V")
    if _gf2_mat_mul(l_v, l_v, cols=dim_v) != _gf2_mat_mul(l_v, r_v, cols=dim_v):
        raise ValueError("Extension V violates algebra relation l_V^2 = l_V r_V")
    zero_iv = tuple(tuple(0 for _ in range(dim_v)) for _ in range(dim_i))
    if _gf2_mat_mul(q, l_v, cols=dim_v) != zero_iv:
        raise ValueError("Induced left action on I is not zero (q l_V != 0)")
    if _gf2_mat_mul(q, r_v, cols=dim_v) != _gf2_mat_mul(ri, q, cols=dim_v):
        raise ValueError("Quotient map q is not right-linear (q r_V != r_I q)")

    k_basis = _gf2_nullspace_basis(q, dim_v)
    if len(k_basis) + dim_i != dim_v:
        raise ValueError("Rank-nullity mismatch for q")
    for kv in k_basis:
        if _gf2_mat_vec(l_v, kv) != _gf2_mat_vec(r_v, kv):
            raise ValueError("Left and right actions disagree on kernel K = ker(q)")
    return l_v, r_v, q, ri, k_basis, deg_v_out, deg_i_out


def compute_extension_invariants_matrix(
    left_v: tuple[tuple[int, ...], ...],
    right_v: tuple[tuple[int, ...], ...],
    q_mat: tuple[tuple[int, ...], ...],
    r_i: tuple[tuple[int, ...], ...],
    *,
    degrees_v: tuple[int, ...] | None = None,
    degrees_i: tuple[int, ...] | None = None,
) -> ExtensionInvariants:
    """Compute exact matrices of beta: I/rI -> K/rK and gamma: I[r] -> K[r] from extension matrices."""
    l_v, r_v, q, ri, k_basis, _, _ = validate_extension_matrices(
        left_v, right_v, q_mat, r_i, degrees_v=degrees_v, degrees_i=degrees_i
    )
    dim_v = len(l_v)
    dim_i = len(ri)
    dim_k = len(k_basis)

    rk_basis = _gf2_colspace_basis((_gf2_mat_vec(r_v, kv) for kv in k_basis), dim_v)
    k_mod_rk_reps = _gf2_quotient_basis(k_basis, rk_basis, dim_v)

    # K[r] = ker(r|_K) in ambient coordinates of V.
    rk_in_k = tuple(
        tuple(
            coord
            for coord in (_gf2_solve_coords(k_basis, _gf2_mat_vec(r_v, kv), dim_v) or ())
        )
        for kv in k_basis
    )
    rk_in_k_mat = tuple(tuple(rk_in_k[col][row] for col in range(dim_k)) for row in range(dim_k))
    kr_coords = _gf2_nullspace_basis(rk_in_k_mat, dim_k)
    k_r_torsion = tuple(
        tuple(
            sum(c * k_basis[idx][coord] for idx, c in enumerate(vec)) % 2
            for coord in range(dim_v)
        )
        for vec in kr_coords
    )

    # I/rI and I[r].
    i_std = tuple(tuple(1 if a == b else 0 for b in range(dim_i)) for a in range(dim_i))
    ri_basis = _gf2_colspace_basis((_gf2_mat_vec(ri, iv) for iv in i_std), dim_i)
    i_mod_ri_reps = _gf2_quotient_basis(i_std, ri_basis, dim_i)
    i_r_torsion = _gf2_nullspace_basis(ri, dim_i)

    # Helper: find any lift w in V with q(w) = v.
    q_cols = tuple(tuple(q[row][col] for row in range(dim_i)) for col in range(dim_v))
    piv_q: dict[int, tuple[int, int]] = {}
    for col_idx, col_vec in enumerate(q_cols):
        mask = 0
        for row_idx, bit in enumerate(col_vec):
            if bit & 1:
                mask |= 1 << row_idx
        comb = 1 << col_idx
        while mask:
            p = mask.bit_length() - 1
            entry = piv_q.get(p)
            if entry is None:
                piv_q[p] = (mask, comb)
                break
            pm, pc = entry
            mask ^= pm
            comb ^= pc

    def _lift(v_vec: tuple[int, ...]) -> tuple[int, ...]:
        tmask = 0
        for row_idx, bit in enumerate(v_vec):
            if bit & 1:
                tmask |= 1 << row_idx
        tcomb = 0
        while tmask:
            p = tmask.bit_length() - 1
            entry = piv_q.get(p)
            _require(entry is not None, f"Vector {v_vec} is not in im(q)")
            pm, pc = entry
            tmask ^= pm
            tcomb ^= pc
        w = tuple((tcomb >> j) & 1 for j in range(dim_v))
        _require(_gf2_mat_vec(q, w) == v_vec, "Computed lift failed q(w) = v")
        return w

    # Compute beta: I/rI -> K/rK (in basis k_mod_rk_reps, reducing modulo rk_basis).
    k_quot_full = k_mod_rk_reps + rk_basis
    beta_cols: list[tuple[int, ...]] = []
    for iv in i_mod_ri_reps:
        w = _lift(iv)
        lw = _gf2_mat_vec(l_v, w)
        coords = _gf2_solve_coords(k_quot_full, lw, dim_v)
        _require(coords is not None, "l(w) did not land in K")
        col = coords[: len(k_mod_rk_reps)]
        for kv in k_basis:
            w2 = tuple(w[idx] ^ kv[idx] for idx in range(dim_v))
            lw2 = _gf2_mat_vec(l_v, w2)
            coords2 = _gf2_solve_coords(k_quot_full, lw2, dim_v)
            _require(coords2 is not None and coords2[: len(k_mod_rk_reps)] == col, "beta not lift-independent")
        beta_cols.append(col)
    beta_matrix = tuple(
        tuple(beta_cols[col][row] for col in range(len(i_mod_ri_reps)))
        for row in range(len(k_mod_rk_reps))
    )

    # Compute gamma: I[r] -> K[r] via (l + r)w.
    t_v = _gf2_mat_add(l_v, r_v)
    gamma_cols: list[tuple[int, ...]] = []
    for iv in i_r_torsion:
        w = _lift(iv)
        tw = _gf2_mat_vec(t_v, w)
        coords = _gf2_solve_coords(k_r_torsion, tw, dim_v)
        _require(coords is not None, "(l+r)w did not land in K[r] for v in I[r]")
        for kv in k_basis:
            w2 = tuple(w[idx] ^ kv[idx] for idx in range(dim_v))
            _require(_gf2_mat_vec(t_v, w2) == tw, "gamma not lift-independent")
        gamma_cols.append(coords)
    gamma_matrix = tuple(
        tuple(gamma_cols[col][row] for col in range(len(i_r_torsion)))
        for row in range(len(k_r_torsion))
    )

    beta_zero = all(bit == 0 for row in beta_matrix for bit in row)
    gamma_zero = all(bit == 0 for row in gamma_matrix for bit in row)
    return ExtensionInvariants(
        k_basis=k_basis,
        rk_basis=rk_basis,
        k_mod_rk_reps=k_mod_rk_reps,
        k_r_torsion_basis=k_r_torsion,
        i_mod_ri_reps=i_mod_ri_reps,
        i_r_torsion_basis=i_r_torsion,
        beta_matrix=beta_matrix,
        gamma_matrix=gamma_matrix,
        beta_zero=beta_zero,
        gamma_zero=gamma_zero,
    )


def enumerate_all_section_maps(
    left_v: tuple[tuple[int, ...], ...],
    right_v: tuple[tuple[int, ...], ...],
    q_mat: tuple[tuple[int, ...], ...],
    r_i: tuple[tuple[int, ...], ...],
    *,
    degrees_v: tuple[int, ...] | None = None,
    degrees_i: tuple[int, ...] | None = None,
) -> tuple[int, int, int, int, int]:
    """Enumerate ALL linear maps s: I -> V with q o s = id_I (independent of beta, gamma formulas).

    Validates all matrices, extension axioms, and optional gradings BEFORE counting.
    Returns (possible_first_images, total_maps, left_linear_maps, right_linear_maps, simultaneous_maps).
    """
    l_v, r_v, q, ri, k_basis, deg_v, deg_i = validate_extension_matrices(
        left_v, right_v, q_mat, r_i, degrees_v=degrees_v, degrees_i=degrees_i
    )
    dim_v = len(l_v)
    dim_i = len(ri)
    dim_k = len(k_basis)
    graded = deg_v is not None
    if dim_i == 0:
        return 1, 1, 1, 1, 1
    zero_v = (0,) * dim_v

    # Particular lifts for each basis vector of I.
    q_cols = tuple(tuple(q[row][col] for row in range(dim_i)) for col in range(dim_v))
    piv_q: dict[int, tuple[int, int]] = {}
    for col_idx, col_vec in enumerate(q_cols):
        mask = 0
        for row_idx, bit in enumerate(col_vec):
            if bit & 1:
                mask |= 1 << row_idx
        comb = 1 << col_idx
        while mask:
            p = mask.bit_length() - 1
            entry = piv_q.get(p)
            if entry is None:
                piv_q[p] = (mask, comb)
                break
            pm, pc = entry
            mask ^= pm
            comb ^= pc

    lift_lists: list[list[tuple[int, ...]]] = []
    for j in range(dim_i):
        tmask = 1 << j
        tcomb = 0
        while tmask:
            p = tmask.bit_length() - 1
            pm, pc = piv_q[p]
            tmask ^= pm
            tcomb ^= pc
        part = tuple((tcomb >> idx) & 1 for idx in range(dim_v))
        if graded:
            assert deg_v is not None and deg_i is not None
            deg = deg_i[j]
            opts: list[tuple[int, ...]] = []
            for mask in range(1 << dim_k):
                cand = list(part)
                for bit_idx in range(dim_k):
                    if (mask >> bit_idx) & 1:
                        kv = k_basis[bit_idx]
                        for c_idx in range(dim_v):
                            cand[c_idx] ^= kv[c_idx]
                if all(cand[c_idx] == 0 or deg_v[c_idx] == deg for c_idx in range(dim_v)):
                    opts.append(tuple(cand))
            lift_lists.append(opts)
        else:
            opts = []
            for mask in range(1 << dim_k):
                cand = list(part)
                for bit_idx in range(dim_k):
                    if (mask >> bit_idx) & 1:
                        kv = k_basis[bit_idx]
                        for c_idx in range(dim_v):
                            cand[c_idx] ^= kv[c_idx]
                opts.append(tuple(cand))
            lift_lists.append(opts)

    first_count = len(lift_lists[0]) if dim_i > 0 else 1
    total_maps = 1
    for opts in lift_lists:
        total_maps *= len(opts)

    # Precompute l_v(w) == 0 and r_v(w) for every candidate in each slot.
    l_zero_flags = [[_gf2_mat_vec(l_v, w) == zero_v for w in opts] for opts in lift_lists]
    r_images = [[_gf2_mat_vec(r_v, w) for w in opts] for opts in lift_lists]

    # Precompute r_I(e_j) as indices of basis vectors of I.
    ri_targets = tuple(
        tuple(row for row in range(dim_i) if ri[row][col] == 1) for col in range(dim_i)
    )

    left_ok = 0
    right_ok = 0
    both_ok = 0

    def _recurse(slot: int, chosen: list[tuple[int, ...]], chosen_r: list[tuple[int, ...]], all_l_zero: bool) -> None:
        nonlocal left_ok, right_ok, both_ok
        if slot == dim_i:
            r_ok = True
            for j in range(dim_i):
                expected = [0] * dim_v
                for t_idx in ri_targets[j]:
                    w_t = chosen[t_idx]
                    for c_idx in range(dim_v):
                        expected[c_idx] ^= w_t[c_idx]
                if chosen_r[j] != tuple(expected):
                    r_ok = False
                    break
            if all_l_zero:
                left_ok += 1
            if r_ok:
                right_ok += 1
            if all_l_zero and r_ok:
                both_ok += 1
            return
        opts = lift_lists[slot]
        l_flags = l_zero_flags[slot]
        r_imgs = r_images[slot]
        for idx, w in enumerate(opts):
            chosen.append(w)
            chosen_r.append(r_imgs[idx])
            _recurse(slot + 1, chosen, chosen_r, all_l_zero and l_flags[idx])
            chosen.pop()
            chosen_r.pop()

    _recurse(0, [], [], True)
    return first_count, total_maps, left_ok, right_ok, both_ok


def verify_finite_extension_orbits() -> tuple[CyclicOrbitCounts, ...]:
    """Verify Batch 13 §4 finite orbit test on K = F[r]/(r^3) (+) F[r]/(r) and I = F[r]/(r^d) for d=1..4."""
    # Basis of K: e_0 (0), e_1 (1), e_2 (2), f_0 (3); r(e_0)=e_1, r(e_1)=e_2, r(e_2)=0, r(f_0)=0.
    r_k = (
        (0, 0, 0, 0),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 0, 0),
    )
    all_k = tuple(tuple((mask >> i) & 1 for i in range(4)) for mask in range(16))

    # Negative control 1: incompatible pair (a=e_0, b=0) at d=1 rejected.
    incompatible_rejected = False
    try:
        build_cyclic_extension_matrices(r_k, 1, (1, 0, 0, 0), (0, 0, 0, 0))
    except ValueError:
        incompatible_rejected = True
    _require(incompatible_rejected, "Incompatible pair (e_0, 0) at d=1 was not rejected")

    # Negative control 2: nonminimal exponent at d=1 misses obstruction:
    # (a=f_0, b=0) has r*a = 0 (compatible), a not in rK (no right section at d=1),
    # yet r^2 w = r*a = 0 vanishes at nonminimal exponent k'=2!
    lv_nm, rv_nm, q_nm, ri_nm = build_cyclic_extension_matrices(r_k, 1, (0, 0, 0, 1), (0, 0, 0, 0))
    inv_nm = compute_extension_invariants_matrix(lv_nm, rv_nm, q_nm, ri_nm)
    _require(inv_nm.beta_zero and not inv_nm.gamma_zero, "Expected beta=0, gamma!=0 for (f_0, 0) at d=1")
    _, _, l_nm, r_nm, b_nm = enumerate_all_section_maps(lv_nm, rv_nm, q_nm, ri_nm)
    _require(r_nm == 0 and b_nm == 0 and l_nm > 0, "Expected no right/simultaneous section for (f_0, 0) at d=1")
    w0_nm = (0, 0, 0, 0, 1)
    _require(
        _gf2_mat_vec(rv_nm, _gf2_mat_vec(rv_nm, w0_nm)) == (0, 0, 0, 0, 0),
        "Nonminimal exponent r^2(w_0) should vanish on (f_0, 0)",
    )

    # Basis of K/rK: e_0 (coord 0), f_0 (coord 3); rK = <e_1, e_2> (coords 1, 2).
    # Basis of K[r]: e_2 (coord 2), f_0 (coord 3).
    results: list[CyclicOrbitCounts] = []
    for d in (1, 2, 3, 4):
        r_k_d = _gf2_mat_pow(r_k, d)
        r_k_dm1 = _gf2_mat_pow(r_k, d - 1)
        compatible: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        for a in all_k:
            ra = _gf2_mat_vec(r_k, a)
            for b in all_k:
                if ra == _gf2_mat_vec(r_k_d, b):
                    compatible.append((a, b))
        _require(len(compatible) == 64, f"d={d}: expected 64 compatible pairs, got {len(compatible)}")

        # Partition into orbits under lift changes (a, b) -> (a + r^d h, b + r h).
        remaining = set(compatible)
        orbits: list[frozenset[tuple[tuple[int, ...], tuple[int, ...]]]] = []
        while remaining:
            seed = min(remaining)
            orb = frozenset(
                (
                    tuple(seed[0][i] ^ _gf2_mat_vec(r_k_d, h)[i] for i in range(4)),
                    tuple(seed[1][i] ^ _gf2_mat_vec(r_k, h)[i] for i in range(4)),
                )
                for h in all_k
            )
            _require(orb.issubset(remaining), f"d={d}: orbit escaped compatible set")
            remaining -= orb
            orbits.append(orb)
        _require(len(orbits) == 16, f"d={d}: expected 16 orbits, got {len(orbits)}")
        _require(all(len(o) == 4 for o in orbits), f"d={d}: expected every orbit to have size 4")

        # Group compatible pairs by invariant (b mod rK, a + r^{d-1} b) and verify fibers == orbits.
        fibers: dict[tuple[tuple[int, int], tuple[int, ...]], set[tuple[tuple[int, ...], tuple[int, ...]]]] = defaultdict(set)
        for a, b in compatible:
            b_mod_rk = (b[0], b[3])
            r_dm1_b = _gf2_mat_vec(r_k_dm1, b)
            gamma_val = tuple(a[i] ^ r_dm1_b[i] for i in range(4))
            _require(gamma_val[0] == 0 and gamma_val[1] == 0, f"d={d}: gamma not in K[r]: {gamma_val}")
            fibers[(b_mod_rk, gamma_val)].add((a, b))
        _require(len(fibers) == 16, f"d={d}: expected 16 invariant fibers")
        _require(
            {frozenset(f) for f in fibers.values()} == set(orbits),
            f"d={d}: invariant fibers do not equal lift-change orbits",
        )

        # Nonzero lift change control on h = e_0 = (1, 0, 0, 0).
        h_nz = (1, 0, 0, 0)
        a_sh = _gf2_mat_vec(r_k_d, h_nz)
        b_sh = _gf2_mat_vec(r_k, h_nz)
        _require(b_sh == (0, 1, 0, 0), "Expected r*e_0 = e_1")
        _require(
            (a_sh, b_sh) != ((0, 0, 0, 0), (0, 0, 0, 0)),
            "Expected nonzero shift from h = e_0",
        )

        # Build actual extension matrices for each of the 16 orbit reps and run independent direct section search.
        right_orbits = 0
        left_orbits = 0
        simul_orbits = 0
        rk_d_image = {_gf2_mat_vec(r_k_d, h) for h in all_k}
        for orb in orbits:
            a_rep, b_rep = min(orb)
            lv, rv, qm, ri = build_cyclic_extension_matrices(r_k, d, a_rep, b_rep)
            inv = compute_extension_invariants_matrix(lv, rv, qm, ri)
            # Independent direct search over cyclic lifts w_0 = (h, 1, 0, ..., 0):
            # Left section exists iff there is a lift (w_0, ..., w_{d-1}) with l(w_j)=0 (all j).
            # Right section exists iff there is w_0 with q(w_0)=v_0 and r^d(w_0) = 0 (sets w_j = r^j w_0).
            # Simultaneous section exists iff there is w_0 with q(w_0)=v_0, l(w_0)=0, r^d(w_0)=0.
            zero_v = (0,) * (4 + d)
            rv_d = _gf2_mat_pow(rv, d)
            has_right = False
            has_simul = False
            simul_w0s: list[tuple[int, ...]] = []
            for h in all_k:
                w0 = h + (1,) + (0,) * (d - 1)
                r_ok = _gf2_mat_vec(rv_d, w0) == zero_v
                l_ok = _gf2_mat_vec(lv, w0) == zero_v
                if r_ok:
                    has_right = True
                if r_ok and l_ok:
                    has_simul = True
                    simul_w0s.append(w0)
            # Independent direct left-only section check: for each j in 0..d-1, exists h_j with l(h_j + e_{4+j}) = 0.
            has_left = True
            for j in range(d):
                slot_ok = False
                for h in all_k:
                    wj = h + tuple(1 if idx == j else 0 for idx in range(d))
                    if _gf2_mat_vec(lv, wj) == zero_v:
                        slot_ok = True
                        break
                if not slot_ok:
                    has_left = False
                    break
            # Cross-check direct search against §4 theorem formulas!
            _require(has_right == (a_rep in rk_d_image), f"d={d}: right-section formula mismatch")
            _require(has_left == inv.beta_zero, f"d={d}: left-section formula mismatch")
            _require(has_simul == (inv.beta_zero and inv.gamma_zero), f"d={d}: simultaneous-section mismatch")
            if has_simul:
                # Differences of simultaneous sections equal Hom(I/rI, K[r]), size |K[r]| = 4.
                _require(len(simul_w0s) == 4, f"d={d}: expected 4 simultaneous sections, got {len(simul_w0s)}")
            if has_right:
                right_orbits += 1
            if has_left:
                left_orbits += 1
            if has_simul:
                simul_orbits += 1
        _require(
            (right_orbits, left_orbits, simul_orbits) == (4, 4, 1),
            f"d={d}: expected (4, 4, 1) split orbits, got {(right_orbits, left_orbits, simul_orbits)}",
        )
        results.append(
            CyclicOrbitCounts(
                d=d,
                total_pairs=256,
                compatible_pairs=len(compatible),
                orbit_count=len(orbits),
                orbit_sizes=tuple(len(o) for o in orbits),
                right_section_orbits=right_orbits,
                left_section_orbits=left_orbits,
                simultaneous_section_orbits=simul_orbits,
            )
        )
    return tuple(results)


SMALL_REALIZATION_SPECS = (
    (
        4,
        9,
        3,
        ((3, 3, 3),),
        ((1, 2, 3, 3),),
        ((3, 3),),
        (0, 0),
        (0, 0),
        ((0, 7, 21), (0, 6)),
        ((6, 24, 39), (5, 18)),
    ),
    (
        6,
        7,
        3,
        ((2, 2, 3), (4, 2, 1), (5, 1, 1)),
        ((1, 1, 2, 3), (2, 2, 2, 1), (4, 1, 1, 1)),
        ((1, 1),),
        (1, 1),
        (1, 0),
        ((3, 12, 17), (2, 9)),
        ((13, 23, 22), (8, 14)),
    ),
    (
        6,
        11,
        3,
        ((5, 3, 3),),
        ((3, 2, 3, 3),),
        ((3, 3),),
        (0, 1),
        (0, 1),
        ((2, 16, 44), (2, 13)),
        ((16, 53, 94), (14, 38)),
    ),
    (
        4,
        4,
        2,
        ((3, 1),),
        ((2, 1, 1),),
        ((1,),),
        (1, 0),
        (1, 1),
        ((0, 2, 4), (0, 1)),
        ((2, 5, 4), (2, 2)),
    ),
)


def verify_small_realization_spec(spec) -> SmallRealizationWitness:
    """Verify one small realization: derive action/obstruction bits from detectors BEFORE checking expectations."""
    (
        n,
        s,
        f,
        w_raw,
        c_raw,
        hw_raw,
        (li_exp, rj_exp),
        (beta_exp, gamma_exp),
        (exp_dims_f, exp_ranks_f),
        (exp_dims_f1, exp_ranks_f1),
    ) = spec
    for label, val in (
        ("expected_lw", li_exp),
        ("expected_rw", rj_exp),
        ("expected_beta", beta_exp),
        ("expected_gamma", gamma_exp),
    ):
        if type(val) is not int or val not in (0, 1):
            raise ValueError(f"{label} must be an exact int bit 0/1, got {val!r}")

    w_chain = _validate_bidegree_chain(w_raw, n, s, f, label=f"W in C_{n}({s},{f})")
    c_chain = _validate_bidegree_chain(c_raw, n, s, f + 1, label=f"C in C_{n}({s},{f + 1})")
    hw_chain = _validate_bidegree_chain(
        hw_raw, 2 * n - 1, s - (n - 1), f - 1, label=f"H_{n}(W) in C_{2 * n - 1}({s - (n - 1)},{f - 1})"
    )
    _require(lambda_differential(w_chain) == frozenset(), f"W not a cycle at ({n},{s},{f})")
    _require(lambda_differential(c_chain) == frozenset(), f"C not a cycle at ({n},{s},{f})")
    _require(hopf_map(n, w_chain) == hw_chain, f"H_{n}(W) mismatch at ({n},{s},{f})")
    _require(hopf_map(n, c_chain) == frozenset(), f"H_{n}(C) != 0 at ({n},{s},{f})")

    d0 = compute_lambda_e2(n, s, f)
    d1_data = compute_lambda_e2(n, s, f + 1)
    dims_f = (d0.source_dim, d0.middle_dim, d0.target_dim)
    ranks_f = (d0.rank_in, d0.rank_out)
    dims_f1 = (d1_data.source_dim, d1_data.middle_dim, d1_data.target_dim)
    ranks_f1 = (d1_data.rank_in, d1_data.rank_out)
    _require((dims_f, ranks_f) == (exp_dims_f, exp_ranks_f), f"Unexpected ({n},{s},{f}) dims/ranks")
    _require((dims_f1, ranks_f1) == (exp_dims_f1, exp_ranks_f1), f"Unexpected ({n},{s},{f + 1}) dims/ranks")
    _require(d0.dim_e2 == 1 and d1_data.dim_e2 == 1, f"Expected 1-dim groups at ({n},{s},{f}..{f + 1})")
    _require(rank_with_extra_cycles(d0, [w_chain]) == d0.rank_in + 1, f"W failed aug rank at ({n},{s},{f})")
    _require(rank_with_extra_cycles(d1_data, [c_chain]) == d1_data.rank_in + 1, f"C failed aug rank at ({n},{s},{f + 1})")

    # Target S^{2n-1} groups containing v and rv: dimensions 1 and 0 respectively.
    tv0 = compute_lambda_e2(2 * n - 1, s - (n - 1), f - 1)
    tv1 = compute_lambda_e2(2 * n - 1, s - (n - 1), f)
    _require(tv0.dim_e2 == 1 and tv1.dim_e2 == 0, f"Unexpected target dims at ({n},{s},{f})")
    _require(rank_with_extra_cycles(tv0, [hw_chain]) == tv0.rank_in + 1, f"H_{n}(W) failed target aug rank")

    # Detectors verified independently against ALL original incoming columns.
    det_w = compute_functional_witnesses(d0, [w_chain])[0]
    det_c = compute_functional_witnesses(d1_data, [c_chain])[0]
    det_v = compute_functional_witnesses(tv0, [hw_chain])[0]
    verify_sparse_detector(n, s, f, det_w, w_chain, expected_value=1)
    verify_sparse_detector(n, s, f + 1, det_c, c_chain, expected_value=1)
    verify_sparse_detector(2 * n - 1, s - (n - 1), f - 1, det_v, hw_chain, expected_value=1)

    # Closure in f + 2 (primitives lie in C_N(s+1, f+1), differentials in C_N(s, f+2)).
    d2_data = compute_lambda_e2(n, s, f + 2)
    prim_lc = find_boundary_primitive(d2_data, left_h0(c_chain))
    prim_rc = find_boundary_primitive(d2_data, right_h0(c_chain, 1))
    _require(prim_lc is not None and lambda_differential(prim_lc) == left_h0(c_chain), f"LC primitive failed at ({n},{s},{f})")
    _require(prim_rc is not None and lambda_differential(prim_rc) == right_h0(c_chain, 1), f"RC primitive failed at ({n},{s},{f})")

    # Derive action coefficients and Theta obstruction DIRECTLY by verified detector evaluation!
    measured_lw = len(det_c & left_h0(w_chain)) % 2
    measured_rw = len(det_c & right_h0(w_chain, 1)) % 2
    th_hw = theta_map(n + 1, hw_chain)
    measured_gamma = len(det_c & th_hw) % 2

    # Build and redifferentiate primitives from MEASURED values.
    tgt_l = left_h0(w_chain) ^ (c_chain if measured_lw else frozenset())
    tgt_r = right_h0(w_chain, 1) ^ (c_chain if measured_rw else frozenset())
    prim_lw = frozenset() if not tgt_l else find_boundary_primitive(d1_data, tgt_l)
    prim_rw = frozenset() if not tgt_r else find_boundary_primitive(d1_data, tgt_r)
    _require(prim_lw is not None and lambda_differential(prim_lw) == tgt_l, f"LW primitive failed at ({n},{s},{f})")
    _require(prim_rw is not None and lambda_differential(prim_rw) == tgt_r, f"RW primitive failed at ({n},{s},{f})")

    tgt_th = th_hw ^ (c_chain if measured_gamma else frozenset())
    prim_theta = frozenset() if not tgt_th else find_boundary_primitive(d1_data, tgt_th)
    _require(prim_theta is not None and lambda_differential(prim_theta) == tgt_th, f"Theta boundary failed at ({n},{s},{f})")

    # Build 2-dim A-module matrices from MEASURED action coefficients and compute invariants.
    left_2 = ((0, measured_lw), (0, 0))
    right_2 = ((0, measured_rw), (0, 0))
    q_2 = ((0, 1),)
    r_i_1 = ((0,),)
    inv = compute_extension_invariants_matrix(
        left_2, right_2, q_2, r_i_1, degrees_v=(f + 1, f), degrees_i=(f,)
    )
    measured_beta = inv.beta_matrix[0][0]
    measured_gamma_mat = inv.gamma_matrix[0][0]
    _require(
        measured_gamma_mat == measured_gamma,
        f"Matrix gamma={measured_gamma_mat} disagrees with Theta detector gamma={measured_gamma} at ({n},{s},{f})",
    )

    # Compare measured values against expectations separately with specific diagnostics!
    _require(
        (measured_lw, measured_rw) == (li_exp, rj_exp),
        f"Measured action (lw, rw) = {(measured_lw, measured_rw)} != expected {(li_exp, rj_exp)} at ({n},{s},{f})",
    )
    _require(
        measured_beta == beta_exp,
        f"Measured beta = {measured_beta} != expected {beta_exp} at ({n},{s},{f})",
    )
    _require(
        measured_gamma == gamma_exp,
        f"Measured gamma = {measured_gamma} != expected {gamma_exp} at ({n},{s},{f})",
    )

    counts_g = enumerate_all_section_maps(
        left_2, right_2, q_2, r_i_1, degrees_v=(f + 1, f), degrees_i=(f,)
    )
    counts_u = enumerate_all_section_maps(left_2, right_2, q_2, r_i_1)
    _require(counts_g[0] == 1 and counts_g[1] == 1, f"Unexpected graded lift count at ({n},{s},{f})")
    _require(counts_u[0] == 2 and counts_u[1] == 2, f"Unexpected ungraded lift count at ({n},{s},{f})")
    _require((counts_g[2] > 0) == (measured_beta == 0) == (counts_u[2] > 0), f"Left section mismatch at ({n},{s},{f})")
    _require((counts_g[3] > 0) == (measured_rw == 0) == (counts_u[3] > 0), f"Right section mismatch at ({n},{s},{f})")
    _require(
        (counts_g[4] > 0) == (measured_beta == 0 and measured_gamma == 0) == (counts_u[4] > 0),
        f"Simultaneous section mismatch at ({n},{s},{f})",
    )
    return SmallRealizationWitness(
        n=n,
        stem=s,
        filtration=f,
        w_chain=w_chain,
        c_chain=c_chain,
        hw_chain=hw_chain,
        lw_coeff=measured_lw,
        rw_coeff=measured_rw,
        beta_bit=measured_beta,
        gamma_bit=measured_gamma,
        dims_f=dims_f,
        ranks_f=ranks_f,
        dims_f1=dims_f1,
        ranks_f1=ranks_f1,
        target_dims_0=(tv0.source_dim, tv0.middle_dim, tv0.target_dim),
        target_ranks_0=(tv0.rank_in, tv0.rank_out),
        target_dims_1=(tv1.source_dim, tv1.middle_dim, tv1.target_dim),
        target_ranks_1=(tv1.rank_in, tv1.rank_out),
        det_w=det_w,
        det_c=det_c,
        det_v=det_v,
        prim_lw=prim_lw,
        prim_rw=prim_rw,
        prim_theta=prim_theta,
        prim_lc=prim_lc,
        prim_rc=prim_rc,
        section_counts_graded=counts_g,
        section_counts_ungraded=counts_u,
    )


def verify_four_small_realizations() -> tuple[SmallRealizationWitness, ...]:
    """Verify Batch 13 §5 four small realizations of all four 1-dim kernel/quotient extension classes."""
    witnesses = tuple(verify_small_realization_spec(spec) for spec in SMALL_REALIZATION_SPECS)
    seen_classes = {(w.beta_bit, w.gamma_bit) for w in witnesses}
    _require(seen_classes == {(0, 0), (1, 0), (0, 1), (1, 1)}, f"Did not realize all 4 classes: {seen_classes}")
    return witnesses


def verify_s15_odd_sphere_extension(
    *, prim_r3a_c14: frozenset[tuple[int, ...]] | None = None
) -> S15OddSphereExtensionResult:
    """Verify Batch 13 §6 odd-sphere S^15 check on <[A], [B]> -> <[(5, 7, 7)]> under H_15."""
    a15 = suspend_chain(REP_S14_A, 15)
    b15 = REP_S15_B
    u29 = REP_U

    # Chain section S_16 splits H_16 (16 = 2^4), so P_16 = 0 and l = r on E_2(S^15).
    # Exhibit explicit C_15 primitives for LA + RA and LB + RB using D and S_16!
    _require(lambda_differential(hopf_section(16, u29)) == frozenset(), "d(S_16(u)) != 0")
    _require(hopf_map(16, hopf_section(16, u29)) == u29, "H_16(S_16(u)) != u")
    da_c15 = derivation_D(a15, sphere=15)
    _require(hopf_map(16, da_c15) == frozenset(), "D(A) did not land in C_15")
    _require(lambda_differential(da_c15) == (left_h0(a15) ^ right_h0(a15, 1)), "d(D(A)) != LA + RA")
    db_c16 = derivation_D(b15, sphere=15)
    _require(hopf_map(16, db_c16) == u29, "H_16(D(B)) != u")
    db_s16u_c15 = db_c16 ^ hopf_section(16, u29)
    _require(hopf_map(16, db_s16u_c15) == frozenset(), "D(B) + S_16(u) did not land in C_15")
    _require(
        lambda_differential(db_s16u_c15) == (left_h0(b15) ^ right_h0(b15, 1)),
        "d(D(B) + S_16(u)) != LB + RB",
    )

    # Verify independent RA, RB in E_2^{33,5}(S^15), boundary R^2 B = dW, and nonzero R^2 A in C_15(33, 6).
    ra15 = right_h0(a15, 1)
    rb15 = right_h0(b15, 1)
    r2a15 = right_h0(a15, 2)
    r2b15 = right_h0(b15, 2)
    e15_5 = compute_lambda_e2(15, 33, 5)
    _require(e15_5.dim_e2 == 2 and (e15_5.rank_in, e15_5.rank_out) == (892, 4557), "Unexpected E_2(15,33,5)")
    aug_ra = rank_with_extra_cycles(e15_5, [ra15])
    aug_rab = rank_with_extra_cycles(e15_5, [ra15, rb15])
    _require((aug_ra, aug_rab) == (893, 894), f"Expected RA, RB independent (893, 894), got {(aug_ra, aug_rab)}")

    inc15_6 = compute_lambda_incoming(15, 33, 6, verify_d_squared=False)
    w69 = find_boundary_primitive(inc15_6, r2b15)
    _require(w69 is not None and len(w69) == 69 and lambda_differential(w69) == r2b15, "R^2 B not bounded by 69-term W")
    aug_r2a = rank_with_extra_cycles(inc15_6, [r2a15])
    aug_r2ab = rank_with_extra_cycles(inc15_6, [r2a15, r2b15])
    _require(
        (inc15_6.rank_in, aug_r2a, aug_r2ab) == (5007, 5008, 5008),
        f"Unexpected S^15 f=6 ranks: {(inc15_6.rank_in, aug_r2a, aug_r2ab)}",
    )
    _require(hopf_map(15, b15) == u29 and hopf_map(15, a15) == frozenset(), "Unexpected H_15 on A, B")
    _require(lambda_differential(REP_T29) == right_h0(u29, 1), "dT != Ru")

    r3a_checked = False
    if prim_r3a_c14 is not None:
        prim_r3a_15 = suspend_chain(prim_r3a_c14, 15)
        _require(lambda_differential(prim_r3a_15) == right_h0(a15, 3), "d(E(prim_r3a)) != R^3 A on S^15")
        r3a_checked = True

    # 5-dim submodule V_15 = <[A], [RA], [R^2 A], [RB], [B]> with l = r, H_15([B]) = v_29, H_15 = 0 on others.
    # Basis indices: 0:[A], 1:[RA], 2:[R^2 A], 3:[RB], 4:[B].
    r15_mat = (
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, 0, 0, 1),
        (0, 0, 0, 0, 0),
    )
    l15_mat = r15_mat
    q15_mat = ((0, 0, 0, 0, 1),)
    ri_1 = ((0,),)
    inv15 = compute_extension_invariants_matrix(l15_mat, r15_mat, q15_mat, ri_1)
    _require(not inv15.beta_zero and inv15.gamma_zero, "Expected S^15 odd-sphere check to have beta != 0, gamma = 0")
    counts15 = enumerate_all_section_maps(l15_mat, r15_mat, q15_mat, ri_1)
    _require(counts15 == (16, 16, 0, 0, 0), f"Unexpected S^15 section counts: {counts15}")
    return S15OddSphereExtensionResult(
        primitive_da_c15=da_c15,
        primitive_db_s16u_c15=db_s16u_c15,
        primitive_w_r2b=w69,
        ranks_f5=(e15_5.rank_in, e15_5.rank_out, aug_ra, aug_rab),
        ranks_f6_in=(inc15_6.rank_in, aug_r2a, aug_r2ab),
        beta_zero=inv15.beta_zero,
        gamma_zero=inv15.gamma_zero,
        section_counts_ungraded=counts15,
        r3a_checked_c15=r3a_checked,
    )


def verify_s14_extensions_full(
    *, module_result: S14ModuleResult | None = None
) -> S14ExtensionsResult:
    """Run all Batch 13 §§3–6 proofs, finite orbits, four realizations, stem-33 extensions, and S^15 check."""
    lowering = verify_left_lowering_and_hopf_identities()
    orbit_counts = verify_finite_extension_orbits()
    small_realizations = verify_four_small_realizations()
    mod = verify_s14_module_full() if module_result is None else module_result
    s15_odd = verify_s15_odd_sphere_extension(prim_r3a_c14=mod.primitive_r3a)

    # Check H_14 explicitly on ALL 10 basis representatives of V = E_2^{33,4..8}(S^14).
    # Basis order: (a, ra, z, x, y, r2a, rx, ry, u, t).
    direct = mod.direct_products
    reps_10 = (
        mod.rows[(14, 33, 4)].representatives[0],  # a = A
        mod.rows[(14, 33, 5)].representatives[0],  # ra = RA
        mod.rows[(14, 33, 5)].representatives[1],  # z = Z
        mod.rows[(14, 33, 6)].representatives[0],  # x = p
        mod.rows[(14, 33, 6)].representatives[1],  # y = c
        mod.rows[(14, 33, 6)].representatives[2],  # r2a = R^2 A
        mod.rows[(14, 33, 7)].representatives[0],  # rx = Rp
        mod.rows[(14, 33, 7)].representatives[1],  # ry = Rc
        mod.rows[(14, 33, 7)].representatives[2],  # u = b
        mod.rows[(14, 33, 8)].representatives[0],  # t = R^2 p
    )
    for idx in (0, 1, 2, 4, 5, 7, 8):
        _require(
            hopf_map(14, reps_10[idx]) == frozenset(),
            f"Expected H_14({mod.basis_labels[idx]}) == 0 on chains",
        )
    # x -> [RG] via H_14(p) = L_0 G = RG + d(DG), rx -> [R^2 G], t -> d(R^2 DG + Y) = 0.
    _require(hopf_map(14, reps_10[3]) == left_h0(REP_G27), "H_14(p) != L_0 G")
    _require(lambda_differential(direct.dg_chain) == (left_h0(REP_G27) ^ right_h0(REP_G27, 1)), "d(DG) != LG + RG")
    verify_sparse_detector(27, 20, 5, DETECTOR_H14_P, hopf_map(14, reps_10[3]), expected_value=1)
    _require(hopf_map(14, reps_10[6]) == right_h0(left_h0(REP_G27), 1), "H_14(Rp) != R L_0 G")
    verify_sparse_detector(27, 20, 6, direct.detector_r2g, hopf_map(14, reps_10[6]), expected_value=1)
    _require(lambda_differential(direct.primitive_h14_r2p) == hopf_map(14, reps_10[9]), "H_14(R^2 p) != d(R^2 DG + Y)")

    # Certify U(rv) = [Theta_15(R^2 G)] = [R^2 p] = t directly on chains and via the verified f=8 detector.
    u_rv_chain = theta_map(15, right_h0(REP_G27, 2))
    _require(u_rv_chain == reps_10[9], "Theta_15(R^2 G) != R^2 p")
    _require(len(mod.rows[(14, 33, 8)].dual_functionals[0] & u_rv_chain) % 2 == 1, "f=8 dual failed on U(rv)")

    # Ordinary target action: l v = rv != 0 while H_14 l = 0 on every basis element.
    l_rg = left_h0(right_h0(REP_G27, 1))
    verify_sparse_detector(27, 20, 6, direct.detector_r2g, l_rg, expected_value=1)
    for rep in reps_10:
        _require(hopf_map(14, left_h0(rep)) == frozenset(), "H_14 L != 0 on basis rep")

    # Build M (5-dim) and V (10-dim) extension matrices onto I = <v, rv> (degrees 6, 7).
    m_idx = (3, 4, 6, 7, 9)
    l_m = tuple(tuple(mod.left_matrix[i][j] for j in m_idx) for i in m_idx)
    r_m = tuple(tuple(mod.right_matrix[i][j] for j in m_idx) for i in m_idx)
    q_m = (
        (1, 0, 0, 0, 0),
        (0, 0, 1, 0, 0),
    )
    q_v = (
        (0, 0, 0, 1, 0, 0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0, 0, 1, 0, 0, 0),
    )
    ri_2 = ((0, 0), (1, 0))

    m_inv = compute_extension_invariants_matrix(l_m, r_m, q_m, ri_2)
    v_inv = compute_extension_invariants_matrix(mod.left_matrix, mod.right_matrix, q_v, ri_2)
    _require(m_inv.beta_zero and not m_inv.gamma_zero, "Expected beta=0, gamma!=0 on M")
    _require(v_inv.beta_zero and not v_inv.gamma_zero, "Expected beta=0, gamma!=0 on V")

    # Check beta = 0 and gamma(rv) = t from x, x+y, and EVERY ungraded lift in M (8) and V (256).
    t_m_vec = (0, 0, 0, 0, 1)
    t_v_vec = (0, 0, 0, 0, 0, 0, 0, 0, 0, 1)
    t_mat_m = _gf2_mat_add(l_m, r_m)
    t_mat_v = _gf2_mat_add(mod.left_matrix, mod.right_matrix)
    m_ker = (1, 3, 4)
    for mask in range(1 << len(m_ker)):
        w0 = [1, 0, 0, 0, 0]
        for b_i, idx in enumerate(m_ker):
            if (mask >> b_i) & 1:
                w0[idx] ^= 1
        w0_t = tuple(w0)
        rw0_t = _gf2_mat_vec(r_m, w0_t)
        _require(_gf2_mat_vec(t_mat_m, rw0_t) == t_m_vec, f"gamma(rv) != t from lift {w0_t} in M")
    v_ker = (0, 1, 2, 4, 5, 7, 8, 9)
    for mask in range(1 << len(v_ker)):
        w0 = [0] * 10
        w0[3] = 1
        for b_i, idx in enumerate(v_ker):
            if (mask >> b_i) & 1:
                w0[idx] ^= 1
        w0_t = tuple(w0)
        rw0_t = _gf2_mat_vec(mod.right_matrix, w0_t)
        _require(_gf2_mat_vec(t_mat_v, rw0_t) == t_v_vec, f"gamma(rv) != t from lift {w0_t} in V")

    # Exhibit explicit right section on x+y and left-only section (x, rx) for induced zero left action.
    s_r0 = (1, 1, 0, 0, 0)
    s_r1 = (0, 0, 1, 1, 0)
    _require(_gf2_mat_vec(r_m, s_r0) == s_r1 and _gf2_mat_vec(r_m, s_r1) == (0, 0, 0, 0, 0), "Right section failed")
    s_l0 = (1, 0, 0, 0, 0)
    s_l1 = (0, 0, 1, 0, 0)
    _require(_gf2_mat_vec(l_m, s_l0) == (0, 0, 0, 0, 0) and _gf2_mat_vec(l_m, s_l1) == (0, 0, 0, 0, 0), "Left section failed")

    # Direct exhaustive map enumeration across all 4 rows of §6 table.
    deg_m = (6, 6, 7, 7, 8)
    deg_v = (4, 5, 5, 6, 6, 6, 7, 7, 7, 8)
    deg_i = (6, 7)
    c_mg = enumerate_all_section_maps(l_m, r_m, q_m, ri_2, degrees_v=deg_m, degrees_i=deg_i)
    c_mu = enumerate_all_section_maps(l_m, r_m, q_m, ri_2)
    c_vg = enumerate_all_section_maps(mod.left_matrix, mod.right_matrix, q_v, ri_2, degrees_v=deg_v, degrees_i=deg_i)
    c_vu = enumerate_all_section_maps(mod.left_matrix, mod.right_matrix, q_v, ri_2)
    _require(c_mg == (2, 4, 1, 1, 0), f"Unexpected M graded counts: {c_mg}")
    _require(c_mu == (8, 64, 4, 4, 0), f"Unexpected M ungraded counts: {c_mu}")
    _require(c_vg == (4, 16, 4, 2, 0), f"Unexpected V graded counts: {c_vg}")
    _require(c_vu == (256, 65536, 256, 64, 0), f"Unexpected V ungraded counts: {c_vu}")

    section_table = (
        ("M", True, *c_mg),
        ("M", False, *c_mu),
        ("V", True, *c_vg),
        ("V", False, *c_vu),
    )
    return S14ExtensionsResult(
        lowering=lowering,
        orbit_counts=orbit_counts,
        small_realizations=small_realizations,
        module_result=mod,
        m_invariants=m_inv,
        v_invariants=v_inv,
        u_rv_chain=u_rv_chain,
        section_table=section_table,
        s15_odd_check=s15_odd,
    )


def format_s14_extensions_report(ext: S14ExtensionsResult) -> str:
    """Format the deterministic Batch 13 §§3–6 extension classification, realizations, and stem-33 counts."""
    low = ext.lowering
    lines = [
        "Verified Batch 13 Hopf-quotient extension obstructions and four small realizations:",
        f"  Section 3 left lowering: L C_N <= C_(N-1), H_N L = 0, H_N R = R H_N on {low.chain_word_count} words; "
        f"H_N Theta_(N+1) = ((N-1) mod 2) L on {low.second_hopf_count} words; "
        f"homology relations on {low.homology_source_count} nonzero sources (2<=N<=5, 0<=s<=6, 0<=f<=2)",
        f"    Sharpness L(2) = {sorted(low.sharp_l2)}; L(2,4) = {sorted(low.l_2_4)}; H_2 P_3 E^2[()] = {sorted(low.h2_p3_unit)} != 0",
        "  Section 4 finite orbit verification on K = F[r]/(r^3) (+) F[r]/(r) and I = F[r]/(r^d):",
    ]
    for oc in ext.orbit_counts:
        lines.append(
            f"    d={oc.d}: pairs={oc.total_pairs} compatible={oc.compatible_pairs} "
            f"orbits={oc.orbit_count} (all size 4) right={oc.right_section_orbits} "
            f"left={oc.left_section_orbits} simultaneous={oc.simultaneous_section_orbits}"
        )
    lines.append("  Section 5 four small realizations on S^4 and S^6:")
    for w in ext.small_realizations:
        lines.extend(
            [
                f"    (N={w.n}, s={w.stem}, f={w.filtration}): (lw,rw)=({w.lw_coeff},{w.rw_coeff}) "
                f"(beta,gamma)=({w.beta_bit},{w.gamma_bit}) "
                f"f={w.dims_f}/{w.ranks_f} f+1={w.dims_f1}/{w.ranks_f1} "
                f"target={w.target_dims_0}/{w.target_ranks_0} -> {w.target_dims_1}/{w.target_ranks_1}",
                f"      W={sorted(w.w_chain)} C={sorted(w.c_chain)} H_NW={sorted(w.hw_chain)}",
                f"      det_W={sorted(w.det_w)} det_C={sorted(w.det_c)} det_v={sorted(w.det_v)}",
                f"      prim(LW+iC)={sorted(w.prim_lw)} prim(RW+jC)={sorted(w.prim_rw)} "
                f"prim(Theta(HW)+gamma C)={sorted(w.prim_theta)}",
                f"      closure prim(LC)={sorted(w.prim_lc)} prim(RC)={sorted(w.prim_rc)}",
                f"      sections graded={w.section_counts_graded} ungraded={w.section_counts_ungraded}",
            ]
        )
    lines.extend(
        [
            "  Section 6 stem 33 on S^14 (M and full 10-dim V, I = <[RG], [R^2 G]> shifted to degrees 6,7):",
            f"    M invariants: beta_zero={ext.m_invariants.beta_zero}, gamma_zero={ext.m_invariants.gamma_zero}, "
            f"beta={list(ext.m_invariants.beta_matrix)}, gamma={list(ext.m_invariants.gamma_matrix)}",
            f"    V invariants: beta_zero={ext.v_invariants.beta_zero}, gamma_zero={ext.v_invariants.gamma_zero}, "
            f"beta={list(ext.v_invariants.beta_matrix)}, gamma={list(ext.v_invariants.gamma_matrix)}",
            f"    Certified U(rv) = Theta_15(R^2 G) = R^2 p ({len(ext.u_rv_chain)} terms): {sorted(ext.u_rv_chain)}",
            "    Direct section-map enumeration (first_images, total_maps, left_linear, right_linear, both):",
        ]
    )
    for src_name, graded, n1, tot, l_c, r_c, b_c in ext.section_table:
        lines.append(
            f"      {src_name} ({'graded' if graded else 'ungraded'}): "
            f"first={n1}, pairs={tot}, left={l_c}, right={r_c}, both={b_c}"
        )
    s15 = ext.s15_odd_check
    lines.extend(
        [
            "  Section 6 odd-sphere S^15 check on <[A], [B]> -> <[(5, 7, 7)]> (P_16 = 0, l = r on source):",
            f"    C_15 primitives: D(A) ({len(s15.primitive_da_c15)} terms)={sorted(s15.primitive_da_c15)}; "
            f"D(B)+S_16(u) ({len(s15.primitive_db_s16u_c15)} terms)={sorted(s15.primitive_db_s16u_c15)}",
            f"    S^15 f=5 ranks={s15.ranks_f5}; f=6 incoming/aug(R^2A)/aug(R^2A,R^2B)={s15.ranks_f6_in}; "
            f"R^3A bounded on S^15={s15.r3a_checked_c15}",
            f"    Invariants: beta_zero={s15.beta_zero} (beta(v)=[RB] mod rK != 0), gamma_zero={s15.gamma_zero}, "
            f"ungraded_sections={s15.section_counts_ungraded}",
        ]
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class RModuleFlags:
    dim: int
    max_length: int
    r_mat: tuple[tuple[int, ...], ...]
    degrees: tuple[int, ...] | None
    top_reps: tuple[tuple[int, ...], ...]
    r_image_basis: tuple[tuple[int, ...], ...]
    socle_basis: tuple[tuple[int, ...], ...]
    p_flags: dict[int, tuple[tuple[int, ...], ...]]
    s_flags: dict[int, tuple[tuple[int, ...], ...]]
    p_quot_reps: dict[int, tuple[tuple[int, ...], ...]]
    s_quot_reps: dict[int, tuple[tuple[int, ...], ...]]
    delta_matrices: dict[int, tuple[tuple[int, ...], ...]]
    string_generators: tuple[tuple[tuple[int, ...], int], ...]


@dataclass(frozen=True)
class RightSectionFlagResult:
    invariants: ExtensionInvariants
    flags_i: RModuleFlags
    flags_k: RModuleFlags
    beta_in_flags: tuple[tuple[int, ...], ...]
    gamma_in_flags: tuple[tuple[int, ...], ...]
    beta_preserves_p: bool
    gamma_preserves_s: bool
    deltas_agree: bool
    strict_gamma_flag: bool
    right_section_exists: bool
    left_section_exists: bool
    common_section_exists: bool
    right_section_matrix: tuple[tuple[int, ...], ...] | None
    b_map_matrix: tuple[tuple[int, ...], ...] | None
    per_d_checks: tuple[tuple[int, bool, bool, bool], ...]


@dataclass(frozen=True)
class LeftSplitNormalFormResult:
    source_lengths: tuple[int, ...]
    target_lengths: tuple[int, ...]
    source_socle_degrees: tuple[int, ...] | None
    target_socle_degrees: tuple[int, ...] | None
    ranks_rho: tuple[tuple[int, int, int], ...]
    multiplicities: tuple[tuple[int, int, int], ...]
    per_degree_multiplicities: tuple[tuple[int, tuple[tuple[int, int, int], ...]], ...] | None
    matched_pairs: tuple[tuple[int, int, int | None], ...]
    p_mat: tuple[tuple[int, ...], ...]
    p_inv: tuple[tuple[int, ...], ...]
    q_mat: tuple[tuple[int, ...], ...]
    q_inv: tuple[tuple[int, ...], ...]
    reduced_gamma: tuple[tuple[int, ...], ...]
    strict_right_split: bool
    unmatched_i_lengths: tuple[int, ...]
    unmatched_k_lengths: tuple[int, ...]


@dataclass(frozen=True)
class MatchedBlockResult:
    d: int
    e: int
    top_degree: int | None
    left_v: tuple[tuple[int, ...], ...]
    right_v: tuple[tuple[int, ...], ...]
    q_mat: tuple[tuple[int, ...], ...]
    r_i: tuple[tuple[int, ...], ...]
    degrees_v: tuple[int, ...] | None
    degrees_i: tuple[int, ...] | None
    dual_basis_labels: tuple[str, ...]
    dual_left_matches: bool
    dual_right_matches: bool
    common_socle_dim: int
    right_section_exists: bool
    right_lift_vec: tuple[int, ...] | None
    common_section_exists: bool


@dataclass(frozen=True)
class J1J2ExhaustiveResult:
    total_pairs: int
    sections_per_pair: int
    histogram: tuple[tuple[tuple[int, int, int], int], ...]


@dataclass(frozen=True)
class J1J2J3SocleOrbitsResult:
    total_matrices: int
    automorphism_group_size: int
    orbit_count: int
    orbit_size_histogram: tuple[tuple[int, int], ...]
    strict_matrix_count: int
    strict_orbit_count: int
    matched_blocks_checked: tuple[tuple[int, int, bool, bool], ...]


@dataclass(frozen=True)
class SphereTailWitness:
    n: int
    j: int
    d: int
    e: int
    left_v: tuple[tuple[int, ...], ...]
    right_v: tuple[tuple[int, ...], ...]
    q_mat: tuple[tuple[int, ...], ...]
    r_i: tuple[tuple[int, ...], ...]
    degrees_v: tuple[int, ...]
    degrees_i: tuple[int, ...]
    left_lift_vec: tuple[int, ...]
    right_lift_vec: tuple[int, ...]
    invariants: ExtensionInvariants
    flag_result: RightSectionFlagResult
    normal_form: LeftSplitNormalFormResult
    sections_graded: tuple[int, int, int, int, int]
    sections_ungraded: tuple[int, int, int, int, int]


@dataclass(frozen=True)
class SphereHopfSubmoduleWitness:
    n: int
    m: int
    stem: int
    length_d: int
    a_chain: frozenset[tuple[int, ...]]
    y_chain: frozenset[tuple[int, ...]]
    v_chain: frozenset[tuple[int, ...]]
    source_rows: dict[tuple[int, int, int], SparseLambdaE2Summary]
    target_rows: dict[tuple[int, int, int], SparseLambdaE2Summary]
    selected_cycles: dict[tuple[int, int, int], tuple[tuple[str, frozenset[tuple[int, ...]]], ...]]
    separating_detectors: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]]
    primitive_z: frozenset[tuple[int, ...]]
    primitive_sn_z: frozenset[tuple[int, ...]]
    primitive_lsn_z: frozenset[tuple[int, ...]]
    primitive_ly_plus_ry: frozenset[tuple[int, ...]]
    primitive_theta_plus_ry: frozenset[tuple[int, ...]]
    full_left_v: tuple[tuple[int, ...], ...]
    full_right_v: tuple[tuple[int, ...], ...]
    full_q_mat: tuple[tuple[int, ...], ...]
    full_r_i: tuple[tuple[int, ...], ...]
    full_degrees_v: tuple[int, ...]
    full_degrees_i: tuple[int, ...]
    full_invariants: ExtensionInvariants
    full_flag_result: RightSectionFlagResult
    full_sections_graded: tuple[int, int, int, int, int]
    full_sections_ungraded: tuple[int, int, int, int, int]
    tails: tuple[SphereTailWitness, ...]


@dataclass(frozen=True)
class S14FlagsResult:
    j1_j2_exhaustive: J1J2ExhaustiveResult
    j1_j2_j3_orbits: J1J2J3SocleOrbitsResult
    sphere_witnesses: tuple[SphereHopfSubmoduleWitness, ...]
    s8_control_ly_ry: frozenset[tuple[int, ...]]
    s15_control_r3_v8: frozenset[tuple[int, ...]]
    m23_to_s14_iso_shift: int
    m23_dual_algebra_iso_checked: bool
    compared_to_computed_module: bool


STEM33_M_LEFT_FIXTURE: tuple[tuple[int, ...], ...] = (
    (0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 0, 1, 0),
)
STEM33_M_RIGHT_FIXTURE: tuple[tuple[int, ...], ...] = (
    (0, 0, 0, 0, 0),
    (0, 0, 0, 0, 0),
    (1, 0, 0, 0, 0),
    (0, 1, 0, 0, 0),
    (0, 0, 1, 1, 0),
)
STEM33_M_Q_FIXTURE: tuple[tuple[int, ...], ...] = (
    (1, 0, 0, 0, 0),
    (0, 0, 1, 0, 0),
)
STEM33_M_RI_FIXTURE: tuple[tuple[int, ...], ...] = (
    (0, 0),
    (1, 0),
)
STEM33_M_DEGREES_V: tuple[int, ...] = (6, 6, 7, 7, 8)
STEM33_M_DEGREES_I: tuple[int, ...] = (6, 7)


def _gf2_solve_linear_system(
    rows_a: list[int], rhs_b: list[int], num_vars: int
) -> tuple[int, ...] | None:
    """Solve A x = b over F_2 (rows_a[i] is bitmask over 0..num_vars-1), returning one solution or None."""
    pivots: dict[int, tuple[int, int]] = {}
    for mask, bit in zip(rows_a, rhs_b):
        m = mask
        b = bit & 1
        while m:
            p = m.bit_length() - 1
            entry = pivots.get(p)
            if entry is None:
                pivots[p] = (m, b)
                break
            pm, pb = entry
            m ^= pm
            b ^= pb
        else:
            if b:
                return None
    sol = [0] * num_vars
    for p in sorted(pivots):
        pm, pb = pivots[p]
        val = pb
        rest = pm ^ (1 << p)
        while rest:
            lsb = rest & -rest
            j = lsb.bit_length() - 1
            val ^= sol[j]
            rest ^= lsb
        sol[p] = val
    return tuple(sol)


def _gf2_invert_square(mat: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...] | None:
    """Exact inverse of an n x n F_2 matrix, or None if singular."""
    n = len(mat)
    if n == 0:
        return ()
    aug = [
        (
            sum((mat[i][j] & 1) << j for j in range(n)),
            1 << i,
        )
        for i in range(n)
    ]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if (aug[r][0] >> col) & 1:
                piv = r
                break
        if piv is None:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pm, pi = aug[col]
        for r in range(n):
            if r != col and ((aug[r][0] >> col) & 1):
                aug[r] = (aug[r][0] ^ pm, aug[r][1] ^ pi)
    return tuple(
        tuple((aug[i][1] >> j) & 1 for j in range(n)) for i in range(n)
    )


def _gf2_subspace_contains(
    subspace_basis: tuple[tuple[int, ...], ...], vec: tuple[int, ...], dim: int
) -> bool:
    """Return True iff vec lies in the F_2-span of subspace_basis."""
    return _gf2_solve_coords(subspace_basis, vec, dim) is not None


def _gf2_subspace_intersection(
    basis_a: tuple[tuple[int, ...], ...],
    basis_b: tuple[tuple[int, ...], ...],
    dim: int,
) -> tuple[tuple[int, ...], ...]:
    """Compute an exact basis of span(basis_a) intersect span(basis_b) in F_2^dim."""
    ka = len(basis_a)
    kb = len(basis_b)
    if ka == 0 or kb == 0:
        return ()
    # Solve sum_i x_i a_i + sum_j y_j b_j = 0.
    mat = tuple(
        tuple(basis_a[i][row] for i in range(ka)) + tuple(basis_b[j][row] for j in range(kb))
        for row in range(dim)
    )
    ns = _gf2_nullspace_basis(mat, ka + kb)
    vecs = []
    for sol in ns:
        v = tuple(
            sum(sol[i] * basis_a[i][row] for i in range(ka)) % 2 for row in range(dim)
        )
        if any(v):
            vecs.append(v)
    return _gf2_colspace_basis(vecs, dim)


def _gf2_homogeneous_check(vec: tuple[int, ...], degrees: tuple[int, ...]) -> int | None:
    """Return the unique degree of nonzero coordinates of vec, None if zero, or raise ValueError if inhomogeneous."""
    deg: int | None = None
    for idx, bit in enumerate(vec):
        if bit:
            if deg is None:
                deg = degrees[idx]
            elif degrees[idx] != deg:
                raise ValueError(f"Vector {vec} is not homogeneous under degrees {degrees}")
    return deg


def _gf2_homogeneous_basis(
    vectors: Iterable[tuple[int, ...]], dim: int, degrees: tuple[int, ...] | None
) -> tuple[tuple[int, ...], ...]:
    """Extract an F_2 basis preserving homogeneity when degrees are provided."""
    vec_list = list(vectors)
    if degrees is None:
        return _gf2_colspace_basis(vec_list, dim)
    by_deg: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for v in vec_list:
        d = _gf2_homogeneous_check(v, degrees)
        if d is not None:
            by_deg[d].append(v)
    out: list[tuple[int, ...]] = []
    for d in sorted(by_deg):
        out.extend(_gf2_colspace_basis(by_deg[d], dim))
    return tuple(out)


def _gf2_homogeneous_nullspace(
    mat: tuple[tuple[int, ...], ...], cols: int, degrees: tuple[int, ...] | None
) -> tuple[tuple[int, ...], ...]:
    """Extract an F_2 nullspace basis that is guaranteed homogeneous when mat is homogeneous."""
    if degrees is None:
        return _gf2_nullspace_basis(mat, cols)
    by_deg: dict[int, list[int]] = defaultdict(list)
    for j, d in enumerate(degrees):
        by_deg[d].append(j)
    out: list[tuple[int, ...]] = []
    for d in sorted(by_deg):
        idxs = by_deg[d]
        sub_mat = tuple(tuple(row[j] for j in idxs) for row in mat)
        for sub_v in _gf2_nullspace_basis(sub_mat, len(idxs)):
            full = [0] * cols
            for pos, bit in zip(idxs, sub_v):
                full[pos] = bit
            out.append(tuple(full))
    return tuple(out)


def compute_r_flags_and_deltas(
    r_mat: Iterable[Iterable[int]],
    *,
    degrees: Iterable[int] | None = None,
) -> RModuleFlags:
    """Compute top/socle flags P_d(J), S_d(J), canonical isomorphisms delta_d^J, and string basis."""
    rows = tuple(tuple(row) for row in r_mat)
    dim = len(rows)
    r = _gf2_validate_bit_mat(rows, dim, dim, label="r_mat")
    deg_t: tuple[int, ...] | None = None
    if degrees is not None:
        deg_t = tuple(degrees)
        if len(deg_t) != dim:
            raise ValueError(f"degrees length {len(deg_t)} != dim {dim}")
        for idx, d in enumerate(deg_t):
            if type(d) is not int:
                raise ValueError(f"degrees[{idx}] must be exact int, got {d!r}")
        for row in range(dim):
            for col in range(dim):
                if r[row][col] and deg_t[row] != deg_t[col] + 1:
                    raise ValueError(
                        f"r_mat is not degree 1 at ({row}, {col}): deg_out={deg_t[row]} != deg_in+1={deg_t[col] + 1}"
                    )

    # Check nilpotency and find exact maximum string length D.
    zero_mat = tuple(tuple(0 for _ in range(dim)) for _ in range(dim))
    if dim == 0:
        return RModuleFlags(
            dim=0,
            max_length=0,
            r_mat=(),
            degrees=deg_t,
            top_reps=(),
            r_image_basis=(),
            socle_basis=(),
            p_flags={0: ()},
            s_flags={1: ()},
            p_quot_reps={},
            s_quot_reps={},
            delta_matrices={},
            string_generators=(),
        )

    r_pows: list[tuple[tuple[int, ...], ...]] = [_gf2_mat_pow(r, 0)]
    max_len = 0
    for k in range(1, dim + 1):
        pk = _gf2_mat_mul(r_pows[-1], r, cols=dim)
        r_pows.append(pk)
        if pk == zero_mat:
            max_len = k
            break
    else:
        raise ValueError("Operator r_mat is not nilpotent")

    std = tuple(tuple(1 if i == j else 0 for j in range(dim)) for i in range(dim))
    r_img_basis = _gf2_homogeneous_basis(
        (_gf2_mat_vec(r, e) for e in std), dim, deg_t
    )
    top_reps = _gf2_quotient_basis(std, r_img_basis, dim)
    if deg_t is not None:
        for v in top_reps:
            _gf2_homogeneous_check(v, deg_t)
    socle_basis = _gf2_homogeneous_nullspace(r, dim, deg_t)

    top_dim = len(top_reps)
    soc_dim = len(socle_basis)
    top_full = top_reps + r_img_basis

    def _to_top_coords(vec: tuple[int, ...]) -> tuple[int, ...]:
        coords = _gf2_solve_coords(top_full, vec, dim)
        _require(coords is not None, "Vector not expressible in top_reps + rJ")
        return coords[:top_dim]

    def _to_soc_coords(vec: tuple[int, ...]) -> tuple[int, ...]:
        coords = _gf2_solve_coords(socle_basis, vec, dim)
        _require(coords is not None, "Vector not in socle J[r]")
        return coords

    # P_d(J) = (J[r^d] + rJ) / rJ in top_reps coordinates; S_d(J) = J[r] intersect r^{d-1} J in socle coords.
    ker_r_pows: dict[int, tuple[tuple[int, ...], ...]] = {0: ()}
    p_flags: dict[int, tuple[tuple[int, ...], ...]] = {0: ()}
    for d in range(1, max_len + 1):
        kd = _gf2_homogeneous_nullspace(r_pows[d], dim, deg_t)
        ker_r_pows[d] = kd
        p_vecs = [_to_top_coords(v) for v in kd]
        p_flags[d] = _gf2_colspace_basis(p_vecs, top_dim)

    s_ambient: dict[int, tuple[tuple[int, ...], ...]] = {}
    s_flags: dict[int, tuple[tuple[int, ...], ...]] = {}
    for d in range(1, max_len + 2):
        if d > max_len:
            s_ambient[d] = ()
            s_flags[d] = ()
        else:
            img_d = _gf2_homogeneous_basis(
                (_gf2_mat_vec(r_pows[d - 1], e) for e in std), dim, deg_t
            )
            inter = _gf2_subspace_intersection(socle_basis, img_d, dim)
            if deg_t is not None:
                # Re-extract homogeneous intersection basis.
                inter = _gf2_homogeneous_basis(
                    _gf2_subspace_intersection(socle_basis, img_d, dim), dim, deg_t
                ) if all(_gf2_homogeneous_check(v, deg_t) is not None for v in inter) else inter
                # Solve intersection degree by degree to guarantee homogeneity!
                hom_inter: list[tuple[int, ...]] = []
                for deg_val in sorted(set(deg_t)):
                    soc_d = tuple(v for v in socle_basis if _gf2_homogeneous_check(v, deg_t) == deg_val)
                    img_dg = tuple(v for v in img_d if _gf2_homogeneous_check(v, deg_t) == deg_val)
                    hom_inter.extend(_gf2_subspace_intersection(soc_d, img_dg, dim))
                inter = tuple(hom_inter)
            s_ambient[d] = inter
            s_flags[d] = _gf2_colspace_basis([_to_soc_coords(v) for v in inter], soc_dim)

    # Compute quotient bases P_d/P_{d-1} (via reps in J[r^d]), S_d/S_{d+1} (via reps in S_d), and delta_d^J.
    p_quot_reps: dict[int, tuple[tuple[int, ...], ...]] = {}
    s_quot_reps: dict[int, tuple[tuple[int, ...], ...]] = {}
    delta_matrices: dict[int, tuple[tuple[int, ...], ...]] = {}
    string_gens: list[tuple[tuple[int, ...], int]] = []

    for d in range(1, max_len + 1):
        # Choose reps x in J[r^d] whose projections span P_d(J) modulo P_{d-1}(J).
        prev_p = p_flags[d - 1]
        chosen_p_ambient: list[tuple[int, ...]] = []
        running_p: list[tuple[int, ...]] = list(prev_p)
        for cand in ker_r_pows[d]:
            tc = _to_top_coords(cand)
            if not _gf2_subspace_contains(tuple(running_p), tc, top_dim):
                chosen_p_ambient.append(cand)
                running_p.append(tc)
        p_quot_reps[d] = tuple(chosen_p_ambient)

        # Choose reps z in S_d(J) forming a basis modulo S_{d+1}(J).
        next_s = s_flags[d + 1]
        chosen_s_ambient: list[tuple[int, ...]] = []
        running_s: list[tuple[int, ...]] = list(next_s)
        for cand in s_ambient[d]:
            sc = _to_soc_coords(cand)
            if not _gf2_subspace_contains(tuple(running_s), sc, soc_dim):
                chosen_s_ambient.append(cand)
                running_s.append(sc)
        s_quot_reps[d] = tuple(chosen_s_ambient)

        _require(
            len(chosen_p_ambient) == len(chosen_s_ambient),
            f"dim(P_{d}/P_{d-1})={len(chosen_p_ambient)} != dim(S_{d}/S_{d+1})={len(chosen_s_ambient)}",
        )
        m_d = len(chosen_p_ambient)
        s_quot_soc = tuple(_to_soc_coords(z) for z in chosen_s_ambient)
        s_full_basis = s_quot_soc + next_s

        # Verify ambiguity of representative differing by an element of rJ intersect J[r^d]!
        r_img_in_kd = _gf2_subspace_intersection(r_img_basis, ker_r_pows[d], dim)
        for ry in r_img_in_kd:
            im_ry = _gf2_mat_vec(r_pows[d - 1], ry)
            sc_ry = _to_soc_coords(im_ry)
            _require(
                _gf2_subspace_contains(next_s, sc_ry, soc_dim),
                f"Representative ambiguity check failed at d={d}: r^{d-1}(ry) not in S_{d+1}",
            )

        delta_cols: list[tuple[int, ...]] = []
        for x in chosen_p_ambient:
            rx = _gf2_mat_vec(r_pows[d - 1], x)
            sc = _to_soc_coords(rx)
            coords = _gf2_solve_coords(s_full_basis, sc, soc_dim)
            _require(coords is not None, f"r^{d-1} x did not land in S_{d}")
            col = coords[:m_d]
            if deg_t is not None:
                dx = _gf2_homogeneous_check(x, deg_t)
                assert dx is not None
                for row_idx, bit in enumerate(col):
                    if bit:
                        dz = _gf2_homogeneous_check(chosen_s_ambient[row_idx], deg_t)
                        _require(
                            dz == dx + d - 1,
                            f"delta_{d} degree mismatch: {dz} != {dx} + {d - 1}",
                        )
            delta_cols.append(col)
        delta_mat = tuple(
            tuple(delta_cols[col][row] for col in range(m_d)) for row in range(m_d)
        )
        _require(
            _gf2_dense_rank(delta_mat) == m_d,
            f"delta_{d} is not an isomorphism (rank={_gf2_dense_rank(delta_mat)} != {m_d})",
        )
        delta_matrices[d] = delta_mat

        # Build homogeneous string generators of exact length d by lifting chosen_s_ambient along r^{d-1}.
        for z in chosen_s_ambient:
            rows_eq: list[int] = []
            rhs_eq: list[int] = []
            for row_idx in range(dim):
                mask = sum((r_pows[d - 1][row_idx][j] & 1) << j for j in range(dim))
                rows_eq.append(mask)
                rhs_eq.append(z[row_idx])
            if deg_t is not None:
                dz = _gf2_homogeneous_check(z, deg_t)
                assert dz is not None
                target_deg = dz - (d - 1)
                for j in range(dim):
                    if deg_t[j] != target_deg:
                        rows_eq.append(1 << j)
                        rhs_eq.append(0)
            gen = _gf2_solve_linear_system(rows_eq, rhs_eq, dim)
            _require(gen is not None, f"Failed to lift depth-{d-1} socle vector along r^{d-1}")
            _require(_gf2_mat_vec(r_pows[d - 1], gen) == z, "String lift failed r^{d-1} g = z")
            _require(_gf2_mat_vec(r_pows[d], gen) == (0,) * dim, "String lift failed r^d g = 0")
            string_gens.append((gen, d))

    # Verify the translates of string_gens form a full basis of J!
    all_translates: list[tuple[int, ...]] = []
    for gen, length in string_gens:
        cur = gen
        for _ in range(length):
            all_translates.append(cur)
            cur = _gf2_mat_vec(r, cur)
    _require(
        len(all_translates) == dim and len(_gf2_colspace_basis(all_translates, dim)) == dim,
        "Constructed string translates failed to form a basis of J",
    )

    return RModuleFlags(
        dim=dim,
        max_length=max_len,
        r_mat=r,
        degrees=deg_t,
        top_reps=top_reps,
        r_image_basis=r_img_basis,
        socle_basis=socle_basis,
        p_flags=p_flags,
        s_flags=s_flags,
        p_quot_reps=p_quot_reps,
        s_quot_reps=s_quot_reps,
        delta_matrices=delta_matrices,
        string_generators=tuple(string_gens),
    )


def solve_right_section_linear(
    left_v: Iterable[Iterable[int]],
    right_v: Iterable[Iterable[int]],
    q_mat: Iterable[Iterable[int]],
    r_i: Iterable[Iterable[int]],
    *,
    degrees_v: Iterable[int] | None = None,
    degrees_i: Iterable[int] | None = None,
) -> tuple[tuple[int, ...], ...] | None:
    """Solve the exact F_2 linear system for a right section s: I -> V (q s = id, r_V s = s r_I, deg 0 if graded)."""
    _, r_v, q, ri, _, deg_v, deg_i = validate_extension_matrices(
        left_v, right_v, q_mat, r_i, degrees_v=degrees_v, degrees_i=degrees_i
    )
    dim_v = len(r_v)
    dim_i = len(ri)
    if dim_i == 0:
        return tuple(() for _ in range(dim_v))
    num_vars = dim_v * dim_i

    def _var(v_idx: int, i_idx: int) -> int:
        return v_idx * dim_i + i_idx

    rows_eq: list[int] = []
    rhs_eq: list[int] = []

    # 1. q s = I_{dim_i}: sum_v q[a, v] s[v, b] = delta_{a, b}.
    for a in range(dim_i):
        for b in range(dim_i):
            mask = 0
            for v in range(dim_v):
                if q[a][v]:
                    mask |= 1 << _var(v, b)
            rows_eq.append(mask)
            rhs_eq.append(1 if a == b else 0)

    # 2. r_V s + s r_I = 0: sum_u r_V[v, u] s[u, b] + sum_c s[v, c] r_I[c, b] = 0.
    for v in range(dim_v):
        for b in range(dim_i):
            mask = 0
            for u in range(dim_v):
                if r_v[v][u]:
                    mask ^= 1 << _var(u, b)
            for c in range(dim_i):
                if ri[c][b]:
                    mask ^= 1 << _var(v, c)
            if mask:
                rows_eq.append(mask)
                rhs_eq.append(0)

    # 3. Degree 0 if graded: s[v, b] = 0 whenever deg_v[v] != deg_i[b].
    if deg_v is not None and deg_i is not None:
        for v in range(dim_v):
            for b in range(dim_i):
                if deg_v[v] != deg_i[b]:
                    rows_eq.append(1 << _var(v, b))
                    rhs_eq.append(0)

    sol = _gf2_solve_linear_system(rows_eq, rhs_eq, num_vars)
    if sol is None:
        return None
    s_mat = tuple(
        tuple(sol[_var(v, b)] for b in range(dim_i)) for v in range(dim_v)
    )
    # Independently verify every section equation!
    id_i = tuple(tuple(1 if a == b else 0 for b in range(dim_i)) for a in range(dim_i))
    _require(_gf2_mat_mul(q, s_mat, cols=dim_i) == id_i, "Solved right section failed q s = id")
    _require(
        _gf2_mat_mul(r_v, s_mat, cols=dim_i) == _gf2_mat_mul(s_mat, ri, cols=dim_i),
        "Solved right section failed r_V s = s r_I",
    )
    if deg_v is not None and deg_i is not None:
        for v in range(dim_v):
            for b in range(dim_i):
                if s_mat[v][b]:
                    _require(deg_v[v] == deg_i[b], "Solved right section failed degree 0")
    return s_mat


def check_right_section_flag_criterion(
    left_v: Iterable[Iterable[int]],
    right_v: Iterable[Iterable[int]],
    q_mat: Iterable[Iterable[int]],
    r_i: Iterable[Iterable[int]],
    *,
    degrees_v: Iterable[int] | None = None,
    degrees_i: Iterable[int] | None = None,
) -> RightSectionFlagResult:
    """Verify Batch 14 §3 right-section flag criterion on actual subspaces/quotients and construct b and s."""
    l_v, r_v, q, ri, k_basis, deg_v, deg_i = validate_extension_matrices(
        left_v, right_v, q_mat, r_i, degrees_v=degrees_v, degrees_i=degrees_i
    )
    dim_v = len(l_v)
    dim_i = len(ri)
    if deg_v is not None:
        k_basis = _gf2_homogeneous_nullspace(q, dim_v, deg_v)
    dim_k = len(k_basis)
    deg_k: tuple[int, ...] | None = None
    if deg_v is not None:
        dk_list: list[int] = []
        for kv in k_basis:
            dk = _gf2_homogeneous_check(kv, deg_v)
            assert dk is not None
            dk_list.append(dk)
        deg_k = tuple(dk_list)

    # Express r|_K in k_basis coordinates.
    rk_cols: list[tuple[int, ...]] = []
    for kv in k_basis:
        rv_k = _gf2_mat_vec(r_v, kv)
        coords = _gf2_solve_coords(k_basis, rv_k, dim_v)
        _require(coords is not None, "r_V(K) did not land in K")
        rk_cols.append(coords)
    r_k = tuple(
        tuple(rk_cols[col][row] for col in range(dim_k)) for row in range(dim_k)
    )

    flags_i = compute_r_flags_and_deltas(ri, degrees=deg_i)
    flags_k = compute_r_flags_and_deltas(r_k, degrees=deg_k)
    inv = compute_extension_invariants_matrix(
        l_v, r_v, q, ri, degrees_v=deg_v, degrees_i=deg_i
    )

    # Helper: lift v in I to w in V with q w = v.
    def _lift_v(v_vec: tuple[int, ...]) -> tuple[int, ...]:
        rows_eq = [
            sum((q[a][j] & 1) << j for j in range(dim_v)) for a in range(dim_i)
        ]
        rhs_eq = list(v_vec)
        sol = _gf2_solve_linear_system(rows_eq, rhs_eq, dim_v)
        _require(sol is not None and _gf2_mat_vec(q, sol) == v_vec, "Failed to lift v along q")
        return sol

    def _to_k_coords(v_in_k: tuple[int, ...]) -> tuple[int, ...]:
        coords = _gf2_solve_coords(k_basis, v_in_k, dim_v)
        _require(coords is not None, "Vector did not land in K")
        return coords

    # Express beta: I/rI -> K/rK and gamma: I[r] -> K[r] in flags_i / flags_k coordinates!
    k_top_full = flags_k.top_reps + flags_k.r_image_basis
    top_dim_k = len(flags_k.top_reps)
    top_dim_i = len(flags_i.top_reps)
    soc_dim_k = len(flags_k.socle_basis)
    soc_dim_i = len(flags_i.socle_basis)

    beta_cols: list[tuple[int, ...]] = []
    for iv in flags_i.top_reps:
        w = _lift_v(iv)
        lw_k = _to_k_coords(_gf2_mat_vec(l_v, w))
        coords = _gf2_solve_coords(k_top_full, lw_k, dim_k)
        _require(coords is not None, "l(w) not expressible in K")
        beta_cols.append(coords[:top_dim_k])
    beta_mat = tuple(
        tuple(beta_cols[col][row] for col in range(top_dim_i)) for row in range(top_dim_k)
    )

    t_v = _gf2_mat_add(l_v, r_v)
    gamma_cols: list[tuple[int, ...]] = []
    for iv in flags_i.socle_basis:
        w = _lift_v(iv)
        tw_k = _to_k_coords(_gf2_mat_vec(t_v, w))
        coords = _gf2_solve_coords(flags_k.socle_basis, tw_k, dim_k)
        _require(coords is not None, "(l+r)w did not land in K[r]")
        gamma_cols.append(coords)
    gamma_mat = tuple(
        tuple(gamma_cols[col][row] for col in range(soc_dim_i)) for row in range(soc_dim_k)
    )

    beta_zero = all(bit == 0 for row in beta_mat for bit in row)
    gamma_zero = all(bit == 0 for row in gamma_mat for bit in row)
    _require(beta_zero == inv.beta_zero and gamma_zero == inv.gamma_zero, "Invariant zero check mismatch")

    max_d = max(flags_i.max_length, flags_k.max_length)
    beta_preserves_p = True
    gamma_preserves_s = True
    deltas_agree = True
    strict_gamma_flag = True
    per_d_checks: list[tuple[int, bool, bool, bool]] = []

    def _p_flag(fl: RModuleFlags, d_val: int) -> tuple[tuple[int, ...], ...]:
        if d_val <= 0:
            return ()
        if d_val >= fl.max_length:
            return fl.p_flags[fl.max_length]
        return fl.p_flags[d_val]

    def _s_flag(fl: RModuleFlags, d_val: int) -> tuple[tuple[int, ...], ...]:
        if d_val > fl.max_length:
            return ()
        return fl.s_flags[d_val]

    i_top_full = flags_i.top_reps + flags_i.r_image_basis

    for d in range(1, max_d + 1):
        p_i_d = _p_flag(flags_i, d)
        p_k_d = _p_flag(flags_k, d)
        s_i_d = _s_flag(flags_i, d)
        s_k_d = _s_flag(flags_k, d)
        s_k_next = _s_flag(flags_k, d + 1)

        # Actual subspace test: beta(P_d(I)) <= P_d(K).
        bp_ok = all(
            _gf2_subspace_contains(p_k_d, _gf2_mat_vec(beta_mat, v), top_dim_k)
            for v in p_i_d
        )
        # Actual subspace test: gamma(S_d(I)) <= S_d(K).
        gs_ok = all(
            _gf2_subspace_contains(s_k_d, _gf2_mat_vec(gamma_mat, v), soc_dim_k)
            for v in s_i_d
        )
        # Strict test: gamma(S_d(I)) <= S_{d+1}(K).
        if not all(
            _gf2_subspace_contains(s_k_next, _gf2_mat_vec(gamma_mat, v), soc_dim_k)
            for v in s_i_d
        ):
            strict_gamma_flag = False

        if not bp_ok:
            beta_preserves_p = False
        if not gs_ok:
            gamma_preserves_s = False

        # Actual quotient map agreement test: delta_d^K beta_d == gamma_d delta_d^I.
        d_ok = False
        if bp_ok and gs_ok:
            p_i_qreps = flags_i.p_quot_reps.get(d, ())
            p_k_qreps = flags_k.p_quot_reps.get(d, ())
            s_i_qreps = flags_i.s_quot_reps.get(d, ())
            s_k_qreps = flags_k.s_quot_reps.get(d, ())
            dim_pi_d = len(p_i_qreps)
            dim_pk_d = len(p_k_qreps)
            dim_si_d = len(s_i_qreps)
            dim_sk_d = len(s_k_qreps)
            _require(dim_pi_d == dim_si_d and dim_pk_d == dim_sk_d, "Quotient dim mismatch")

            p_k_prev = _p_flag(flags_k, d - 1)
            p_k_qbasis = tuple(
                (_gf2_solve_coords(k_top_full, x, dim_k) or ())[:top_dim_k]
                for x in p_k_qreps
            )
            p_k_quot_full = p_k_qbasis + p_k_prev

            beta_d_cols: list[tuple[int, ...]] = []
            for x in p_i_qreps:
                x_top = (_gf2_solve_coords(i_top_full, x, dim_i) or ())[:top_dim_i]
                bx = _gf2_mat_vec(beta_mat, x_top)
                coords = _gf2_solve_coords(p_k_quot_full, bx, top_dim_k)
                _require(coords is not None, f"beta(P_{d}(I)) failed containment in P_{d}(K)")
                beta_d_cols.append(coords[:dim_pk_d])
            beta_d = tuple(
                tuple(beta_d_cols[c][r] for c in range(dim_pi_d)) for r in range(dim_pk_d)
            )

            s_k_qbasis = tuple(
                _gf2_solve_coords(flags_k.socle_basis, z, dim_k) or ()
                for z in s_k_qreps
            )
            s_k_quot_full = s_k_qbasis + s_k_next

            gamma_d_cols: list[tuple[int, ...]] = []
            for z in s_i_qreps:
                z_soc = _gf2_solve_coords(flags_i.socle_basis, z, dim_i) or ()
                gz = _gf2_mat_vec(gamma_mat, z_soc)
                coords = _gf2_solve_coords(s_k_quot_full, gz, soc_dim_k)
                _require(coords is not None, f"gamma(S_{d}(I)) failed containment in S_{d}(K)")
                gamma_d_cols.append(coords[:dim_sk_d])
            gamma_d = tuple(
                tuple(gamma_d_cols[c][r] for c in range(dim_si_d)) for r in range(dim_sk_d)
            )

            delta_i_d = flags_i.delta_matrices.get(d, ())
            delta_k_d = flags_k.delta_matrices.get(d, ())
            lhs = _gf2_mat_mul(delta_k_d, beta_d, cols=dim_pi_d)
            rhs = _gf2_mat_mul(gamma_d, delta_i_d, cols=dim_pi_d)
            d_ok = lhs == rhs
            if not d_ok:
                deltas_agree = False
        else:
            deltas_agree = False
        per_d_checks.append((d, bp_ok, gs_ok, d_ok))

    criterion_holds = beta_preserves_p and gamma_preserves_s and deltas_agree
    if beta_zero:
        _require(
            criterion_holds == strict_gamma_flag,
            f"When beta=0, flag criterion ({criterion_holds}) disagreed with strict condition ({strict_gamma_flag})",
        )

    # Construct the explicit r-linear map b: I -> K when the criterion holds, and solve for right section s!
    b_map_matrix: tuple[tuple[int, ...], ...] | None = None
    if criterion_holds:
        # Express string bases of I and K.
        k_str_gens = flags_k.string_generators
        k_top_from_str = tuple(
            (_gf2_solve_coords(k_top_full, gen, dim_k) or ())[:top_dim_k]
            for gen, _ in k_str_gens
        )
        k_soc_from_str = tuple(
            _gf2_solve_coords(flags_k.socle_basis, _gf2_mat_vec(_gf2_mat_pow(r_k, ln - 1), gen), dim_k) or ()
            for gen, ln in k_str_gens
        )
        i_trans_vecs: list[tuple[int, ...]] = []
        b_trans_imgs: list[tuple[int, ...]] = []
        for v_gen, d_len in flags_i.string_generators:
            v_top = (_gf2_solve_coords(i_top_full, v_gen, dim_i) or ())[:top_dim_i]
            bv_top = _gf2_mat_vec(beta_mat, v_top)
            beta_str_coords = _gf2_solve_coords(k_top_from_str, bv_top, top_dim_k)
            _require(beta_str_coords is not None, "String top basis failed to span K/rK")

            v_soc = _gf2_solve_coords(
                flags_i.socle_basis, _gf2_mat_vec(_gf2_mat_pow(ri, d_len - 1), v_gen), dim_i
            ) or ()
            gv_soc = _gf2_mat_vec(gamma_mat, v_soc)
            gamma_str_coords = _gf2_solve_coords(k_soc_from_str, gv_soc, soc_dim_k)
            _require(gamma_str_coords is not None, "String socle basis failed to span K[r]")

            img = [0] * dim_k
            for idx_k, (k_gen, e_len) in enumerate(k_str_gens):
                if e_len <= d_len:
                    if beta_str_coords[idx_k]:
                        for c in range(dim_k):
                            img[c] ^= k_gen[c]
                    if e_len == d_len:
                        _require(
                            beta_str_coords[idx_k] == gamma_str_coords[idx_k],
                            "Equal-length coefficients disagreed despite delta_d^K beta_d = gamma_d delta_d^I",
                        )
                else:
                    if gamma_str_coords[idx_k]:
                        shifted = _gf2_mat_vec(_gf2_mat_pow(r_k, e_len - d_len), k_gen)
                        for c in range(dim_k):
                            img[c] ^= shifted[c]
            img_t = tuple(img)
            _require(
                _gf2_mat_vec(_gf2_mat_pow(r_k, d_len), img_t) == (0,) * dim_k,
                "Constructed b(v_gen) failed r^d b(v_gen) = 0",
            )
            cur_v = v_gen
            cur_b = img_t
            for _ in range(d_len):
                i_trans_vecs.append(cur_v)
                b_trans_imgs.append(cur_b)
                cur_v = _gf2_mat_vec(ri, cur_v)
                cur_b = _gf2_mat_vec(r_k, cur_b)

        # Convert b to standard basis of I -> K.
        b_cols: list[tuple[int, ...]] = []
        for j in range(dim_i):
            ej = tuple(1 if a == j else 0 for a in range(dim_i))
            coords = _gf2_solve_coords(tuple(i_trans_vecs), ej, dim_i)
            _require(coords is not None, "I string translates failed to span I")
            col = [0] * dim_k
            for idx_t, bit in enumerate(coords):
                if bit:
                    for c in range(dim_k):
                        col[c] ^= b_trans_imgs[idx_t][c]
            b_cols.append(tuple(col))
        b_map_matrix = tuple(
            tuple(b_cols[c][r] for c in range(dim_i)) for r in range(dim_k)
        )
        # Verify r-linearity and degree 1 of b!
        _require(
            _gf2_mat_mul(b_map_matrix, ri, cols=dim_i) == _gf2_mat_mul(r_k, b_map_matrix, cols=dim_i),
            "Constructed b failed r-linearity b r_I = r_K b",
        )
        if deg_k is not None and deg_i is not None:
            for r_idx in range(dim_k):
                for c_idx in range(dim_i):
                    if b_map_matrix[r_idx][c_idx]:
                        _require(
                            deg_k[r_idx] == deg_i[c_idx] + 1,
                            "Constructed b failed degree 1",
                        )

    s_mat = solve_right_section_linear(
        l_v, r_v, q, ri, degrees_v=deg_v, degrees_i=deg_i
    )
    _require(
        (s_mat is not None) == criterion_holds,
        f"Flag criterion ({criterion_holds}) disagreed with linear right-section solver ({s_mat is not None})",
    )

    return RightSectionFlagResult(
        invariants=inv,
        flags_i=flags_i,
        flags_k=flags_k,
        beta_in_flags=beta_mat,
        gamma_in_flags=gamma_mat,
        beta_preserves_p=beta_preserves_p,
        gamma_preserves_s=gamma_preserves_s,
        deltas_agree=deltas_agree,
        strict_gamma_flag=strict_gamma_flag,
        right_section_exists=criterion_holds,
        left_section_exists=beta_zero,
        common_section_exists=beta_zero and gamma_zero,
        right_section_matrix=s_mat,
        b_map_matrix=b_map_matrix,
        per_d_checks=tuple(per_d_checks),
    )


def validate_socle_flag_automorphism(
    mat: Iterable[Iterable[int]],
    lengths: Iterable[int],
    *,
    degrees: Iterable[int] | None = None,
    label: str = "socle flag automorphism",
) -> tuple[tuple[int, ...], ...]:
    """Validate an invertible F_2 matrix preserving the descending socle flag S_d (and degree 0 if graded)."""
    lens = tuple(lengths)
    n = len(lens)
    for idx, ln in enumerate(lens):
        if type(ln) is not int or ln < 1:
            raise ValueError(f"{label} lengths[{idx}] must be exact int >= 1, got {ln!r}")
    m = _gf2_validate_bit_mat(tuple(tuple(r) for r in mat), n, n, label=label)
    if _gf2_dense_rank(m) != n:
        raise ValueError(f"{label} is not invertible (rank={_gf2_dense_rank(m)} != {n})")
    deg_t: tuple[int, ...] | None = None
    if degrees is not None:
        deg_t = tuple(degrees)
        if len(deg_t) != n:
            raise ValueError(f"{label} degrees length {len(deg_t)} != {n}")
        for idx, d in enumerate(deg_t):
            if type(d) is not int:
                raise ValueError(f"{label} degrees[{idx}] must be exact int, got {d!r}")
    for row in range(n):
        for col in range(n):
            if m[row][col]:
                if lens[row] < lens[col]:
                    raise ValueError(
                        f"{label} violates descending socle flag at ({row}, {col}): "
                        f"target length {lens[row]} < source length {lens[col]}"
                    )
                if deg_t is not None and deg_t[row] != deg_t[col]:
                    raise ValueError(
                        f"{label} is not degree 0 at ({row}, {col}): "
                        f"deg_out={deg_t[row]} != deg_in={deg_t[col]}"
                    )
    return m


def lift_socle_flag_automorphism(
    mat: Iterable[Iterable[int]],
    lengths: Iterable[int],
    *,
    degrees: Iterable[int] | None = None,
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    """Lift a flag-preserving socle automorphism on bigoplus J_{d_i} to an r-automorphism (returns (lift, r_mat))."""
    lens = tuple(lengths)
    deg_t = None if degrees is None else tuple(degrees)
    phi = validate_socle_flag_automorphism(mat, lens, degrees=deg_t, label="socle map to lift")
    n = len(lens)
    dim = sum(lens)
    offsets: list[int] = []
    cur = 0
    for ln in lens:
        offsets.append(cur)
        cur += ln
    r_mat = [[0] * dim for _ in range(dim)]
    for i, ln in enumerate(lens):
        off = offsets[i]
        for k in range(ln - 1):
            r_mat[off + k + 1][off + k] = 1
    r_t = tuple(tuple(row) for row in r_mat)

    # Lift: phi_tilde(x_i) = sum_{j: d_j >= d_i} phi[j][i] r^{d_j - d_i} x_j, extended r-linearly.
    lift = [[0] * dim for _ in range(dim)]
    for i, d_i in enumerate(lens):
        off_i = offsets[i]
        for step in range(d_i):
            col = off_i + step
            for j, d_j in enumerate(lens):
                if phi[j][i]:
                    row = offsets[j] + (d_j - d_i) + step
                    lift[row][col] ^= 1
    lift_t = tuple(tuple(row) for row in lift)
    _require(_gf2_dense_rank(lift_t) == dim, "Lifted r-automorphism is not invertible")
    _require(
        _gf2_mat_mul(lift_t, r_t, cols=dim) == _gf2_mat_mul(r_t, lift_t, cols=dim),
        "Lifted r-automorphism failed r-linearity",
    )
    # Check restriction to socle (indices offsets[i] + lens[i] - 1).
    for i in range(n):
        sc_col = offsets[i] + lens[i] - 1
        for j in range(n):
            sc_row = offsets[j] + lens[j] - 1
            _require(lift_t[sc_row][sc_col] == phi[j][i], "Lift disagreed on socle")
    if deg_t is not None:
        full_degs = [
            deg_t[i] - (lens[i] - 1) + step
            for i in range(n)
            for step in range(lens[i])
        ]
        for row in range(dim):
            for col in range(dim):
                if lift_t[row][col]:
                    _require(full_degs[row] == full_degs[col], "Lifted r-automorphism failed degree 0")
    return lift_t, r_t


def compute_left_split_normal_form(
    gamma_mat: Iterable[Iterable[int]],
    source_lengths: Iterable[int],
    target_lengths: Iterable[int],
    *,
    source_socle_degrees: Iterable[int] | None = None,
    target_socle_degrees: Iterable[int] | None = None,
) -> LeftSplitNormalFormResult:
    """Reduce gamma: I[r] -> K[r] (beta = 0) under flag-preserving basis changes to a partial matching."""
    src_lens = tuple(source_lengths)
    tgt_lens = tuple(target_lengths)
    p_cols = len(src_lens)
    q_rows = len(tgt_lens)
    for idx, ln in enumerate(src_lens):
        if type(ln) is not int or ln < 1:
            raise ValueError(f"source_lengths[{idx}] must be exact int >= 1, got {ln!r}")
    for idx, ln in enumerate(tgt_lens):
        if type(ln) is not int or ln < 1:
            raise ValueError(f"target_lengths[{idx}] must be exact int >= 1, got {ln!r}")
    g = _gf2_validate_bit_mat(tuple(tuple(r) for r in gamma_mat), q_rows, p_cols, label="gamma_mat")

    src_degs: tuple[int, ...] | None = None
    tgt_degs: tuple[int, ...] | None = None
    if source_socle_degrees is not None or target_socle_degrees is not None:
        if source_socle_degrees is None or target_socle_degrees is None:
            raise ValueError("source_socle_degrees and target_socle_degrees must both be provided")
        src_degs = tuple(source_socle_degrees)
        tgt_degs = tuple(target_socle_degrees)
        if len(src_degs) != p_cols or len(tgt_degs) != q_rows:
            raise ValueError("Socle degree list lengths must match source/target length lists")
        for idx, d in enumerate(src_degs):
            if type(d) is not int:
                raise ValueError(f"source_socle_degrees[{idx}] must be exact int, got {d!r}")
        for idx, d in enumerate(tgt_degs):
            if type(d) is not int:
                raise ValueError(f"target_socle_degrees[{idx}] must be exact int, got {d!r}")
        for row in range(q_rows):
            for col in range(p_cols):
                if g[row][col] and tgt_degs[row] != src_degs[col] + 1:
                    raise ValueError(
                        f"gamma_mat is not degree 1 at ({row}, {col}): "
                        f"target deg {tgt_degs[row]} != source deg + 1 = {src_degs[col] + 1}"
                    )

    max_d = max(src_lens, default=0)
    max_e = max(tgt_lens, default=0)

    def _compute_rho_and_mults(
        col_filter: set[int] | None, row_filter: set[int] | None
    ) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], int]]:
        rho: dict[tuple[int, int], int] = {}
        for d in range(1, max_d + 2):
            rho[(d, 0)] = 0
            cols_d = [
                j for j in range(p_cols)
                if src_lens[j] >= d and (col_filter is None or j in col_filter)
            ]
            for e in range(1, max_e + 1):
                rows_e = [
                    a for a in range(q_rows)
                    if tgt_lens[a] <= e and (row_filter is None or a in row_filter)
                ]
                sub = tuple(tuple(g[a][j] for j in cols_d) for a in rows_e)
                rho[(d, e)] = _gf2_dense_rank(sub) if sub else 0
        mults: dict[tuple[int, int], int] = {}
        for d in range(1, max_d + 1):
            for e in range(1, max_e + 1):
                m_de = rho[(d, e)] - rho[(d + 1, e)] - rho[(d, e - 1)] + rho[(d + 1, e - 1)]
                _require(m_de >= 0, f"Negative multiplicity {m_de} at (d={d}, e={e})")
                if m_de > 0:
                    mults[(d, e)] = m_de
        return rho, mults

    rho_all, mults_all = _compute_rho_and_mults(None, None)
    per_deg_mults: list[tuple[int, tuple[tuple[int, int, int], ...]]] | None = None
    if src_degs is not None and tgt_degs is not None:
        per_deg_mults = []
        for h in sorted(set(src_degs)):
            c_f = {j for j, dh in enumerate(src_degs) if dh == h}
            r_f = {a for a, eh in enumerate(tgt_degs) if eh == h + 1}
            _, m_h = _compute_rho_and_mults(c_f, r_f)
            if m_h:
                per_deg_mults.append(
                    (h, tuple((d, e, cnt) for (d, e), cnt in sorted(m_h.items())))
                )

    # Effective row/column reduction tracking P, P^{-1}, Q, Q^{-1}!
    work = [list(row) for row in g]
    p_mat = [[1 if a == b else 0 for b in range(q_rows)] for a in range(q_rows)]
    q_mat = [[1 if a == b else 0 for b in range(p_cols)] for a in range(p_cols)]
    row_ops: list[tuple[int, int]] = []  # (target_row, source_row): add source_row into target_row
    col_ops: list[tuple[int, int]] = []  # (target_col, source_col): add source_col into target_col

    rem_cols = set(range(p_cols))
    rem_rows = set(range(q_rows))
    matched_pairs: list[tuple[int, int, int | None]] = []

    while True:
        # Choose a longest remaining source column j* with nonzero image (tie-break deterministically).
        nonzero_cols = [
            j for j in rem_cols if any(work[a][j] for a in range(q_rows))
        ]
        if not nonzero_cols:
            break
        j_star = max(nonzero_cols, key=lambda j: (src_lens[j], -j))
        # Choose a shortest target row a* in the support of column j*.
        supp_rows = [a for a in range(q_rows) if work[a][j_star]]
        _require(all(a in rem_rows for a in supp_rows), "Previously matched row became nonzero")
        a_star = min(supp_rows, key=lambda a: (tgt_lens[a], a))

        # Clear all other nonzero entries in column j*: requires tgt_lens[b] >= tgt_lens[a_star].
        for b in supp_rows:
            if b == a_star:
                continue
            _require(tgt_lens[b] >= tgt_lens[a_star], "Forbidden row op direction")
            if tgt_degs is not None:
                _require(tgt_degs[b] == tgt_degs[a_star], "Forbidden cross-degree row op")
            for c in range(p_cols):
                work[b][c] ^= work[a_star][c]
            for c in range(q_rows):
                p_mat[b][c] ^= p_mat[a_star][c]
            row_ops.append((b, a_star))

        # Clear all other nonzero entries in row a*: requires src_lens[j_star] >= src_lens[i].
        supp_cols = [i for i in range(p_cols) if work[a_star][i] and i != j_star]
        for i in supp_cols:
            _require(i in rem_cols, "Previously matched column became nonzero")
            _require(src_lens[j_star] >= src_lens[i], "Forbidden col op direction")
            if src_degs is not None:
                _require(src_degs[j_star] == src_degs[i], "Forbidden cross-degree col op")
            for r_idx in range(q_rows):
                work[r_idx][i] ^= work[r_idx][j_star]
            for r_idx in range(p_cols):
                q_mat[r_idx][i] ^= q_mat[r_idx][j_star]
            col_ops.append((i, j_star))

        rem_cols.remove(j_star)
        rem_rows.remove(a_star)
        matched_pairs.append(
            (src_lens[j_star], tgt_lens[a_star], None if src_degs is None else src_degs[j_star])
        )

    # Reconstruct P^{-1} and Q^{-1} by applying the inverse elementary ops in reverse order.
    p_inv_l = [[1 if a == b else 0 for b in range(q_rows)] for a in range(q_rows)]
    for b, a_s in reversed(row_ops):
        for c in range(q_rows):
            p_inv_l[b][c] ^= p_inv_l[a_s][c]
    q_inv_l = [[1 if a == b else 0 for b in range(p_cols)] for a in range(p_cols)]
    for i, j_s in reversed(col_ops):
        for r_idx in range(p_cols):
            q_inv_l[r_idx][i] ^= q_inv_l[r_idx][j_s]

    p_t = validate_socle_flag_automorphism(p_mat, tgt_lens, degrees=tgt_degs, label="P")
    p_inv_t = validate_socle_flag_automorphism(p_inv_l, tgt_lens, degrees=tgt_degs, label="P^{-1}")
    q_t = validate_socle_flag_automorphism(q_mat, src_lens, degrees=src_degs, label="Q")
    q_inv_t = validate_socle_flag_automorphism(q_inv_l, src_lens, degrees=src_degs, label="Q^{-1}")
    red_t = tuple(tuple(row) for row in work)

    id_q = tuple(tuple(1 if a == b else 0 for b in range(q_rows)) for a in range(q_rows))
    id_p = tuple(tuple(1 if a == b else 0 for b in range(p_cols)) for a in range(p_cols))
    _require(_gf2_mat_mul(p_t, p_inv_t, cols=q_rows) == id_q, "P P^{-1} != I")
    _require(_gf2_mat_mul(p_inv_t, p_t, cols=q_rows) == id_q, "P^{-1} P != I")
    _require(_gf2_mat_mul(q_t, q_inv_t, cols=p_cols) == id_p, "Q Q^{-1} != I")
    _require(_gf2_mat_mul(q_inv_t, q_t, cols=p_cols) == id_p, "Q^{-1} Q != I")

    # Verify P G Q = reduced_gamma and recovery P^{-1} reduced_gamma Q^{-1} = G!
    pg = _gf2_mat_mul(p_t, g, cols=p_cols)
    pgq = _gf2_mat_mul(pg, q_t, cols=p_cols)
    _require(pgq == red_t, "P gamma Q != reduced_gamma")
    rec_g = _gf2_mat_mul(_gf2_mat_mul(p_inv_t, red_t, cols=p_cols), q_inv_t, cols=p_cols)
    _require(rec_g == g, "P^{-1} reduced_gamma Q^{-1} != gamma")

    # Verify reduced_gamma is a partial permutation matrix and matches the inclusion-exclusion multiplicities!
    for r_idx in range(q_rows):
        _require(sum(red_t[r_idx]) <= 1, "reduced_gamma row has > 1 nonzero entry")
    for c_idx in range(p_cols):
        _require(sum(red_t[r_idx][c_idx] for r_idx in range(q_rows)) <= 1, "reduced_gamma col has > 1 nonzero entry")

    counted_pairs = Counter((d, e) for d, e, _ in matched_pairs)
    _require(
        dict(counted_pairs) == mults_all,
        f"Reduced matching {dict(counted_pairs)} != inclusion-exclusion multiplicities {mults_all}",
    )
    if per_deg_mults is not None:
        by_h: dict[int, Counter[tuple[int, int]]] = defaultdict(Counter)
        for d, e, h in matched_pairs:
            assert h is not None
            by_h[h][(d, e)] += 1
        actual_per_deg = tuple(
            (h, tuple((d, e, cnt) for (d, e), cnt in sorted(cnts.items())))
            for h, cnts in sorted(by_h.items())
        )
        _require(actual_per_deg == tuple(per_deg_mults), "Graded per-degree multiplicities mismatch")

    strict_ok = all(e > d for d, e, _ in matched_pairs)
    # Cross-check strict condition directly on original g: g[a][j] == 1 => tgt_lens[a] > src_lens[j]?
    # Equivalently, rho_{d, d} == 0 for all d >= 1!
    _require(
        strict_ok == all(rho_all.get((d, min(d, max_e)), 0) == 0 for d in range(1, max_d + 1)),
        "Strict right-split check disagreed with rho_{d, d} == 0",
    )

    return LeftSplitNormalFormResult(
        source_lengths=src_lens,
        target_lengths=tgt_lens,
        source_socle_degrees=src_degs,
        target_socle_degrees=tgt_degs,
        ranks_rho=tuple((d, e, rho_all[(d, e)]) for d in range(1, max_d + 1) for e in range(1, max_e + 1)),
        multiplicities=tuple((d, e, cnt) for (d, e), cnt in sorted(mults_all.items())),
        per_degree_multiplicities=None if per_deg_mults is None else tuple(per_deg_mults),
        matched_pairs=tuple(sorted(matched_pairs)),
        p_mat=p_t,
        p_inv=p_inv_t,
        q_mat=q_t,
        q_inv=q_inv_t,
        reduced_gamma=red_t,
        strict_right_split=strict_ok,
        unmatched_i_lengths=tuple(sorted(src_lens[j] for j in rem_cols)),
        unmatched_k_lengths=tuple(sorted(tgt_lens[a] for a in rem_rows)),
    )


def build_matched_block_m_de(
    d: int, e: int, *, top_degree: int | None = None
) -> MatchedBlockResult:
    """Construct M_{d,e} (l y = r y, l w = 0, r^d w = r^{e-1} y), verify duality with B_{d,e}^*, indecomposability, and sections."""
    if type(d) is not int or d < 1 or type(e) is not int or e < 1:
        raise ValueError(f"Matched block lengths d, e must be exact ints >= 1, got ({d!r}, {e!r})")
    if top_degree is not None and type(top_degree) is not int:
        raise ValueError(f"top_degree must be exact int or None, got {top_degree!r}")

    dim_v = d + e
    # Basis of M_{d,e}: [w, rw, ..., r^{d-1}w, y, ry, ..., r^{e-1}y].
    # Indices 0..d-1 are translates of w; indices d..d+e-1 are translates of y (kernel K).
    # Common socle is r^{e-1}y = r^d w at index d + e - 1.
    l_v = [[0] * dim_v for _ in range(dim_v)]
    r_v = [[0] * dim_v for _ in range(dim_v)]
    for i in range(d - 1):
        r_v[i + 1][i] = 1
    r_v[d + e - 1][d - 1] = 1  # r^d w = r^{e-1} y
    for j in range(e - 1):
        r_v[d + j + 1][d + j] = 1
        l_v[d + j + 1][d + j] = 1
    q_mat = tuple(
        tuple(1 if col == row else 0 for col in range(dim_v)) for row in range(d)
    )
    r_i = tuple(
        tuple(1 if row == col + 1 else 0 for col in range(d)) for row in range(d)
    )
    l_t = tuple(tuple(row) for row in l_v)
    r_t = tuple(tuple(row) for row in r_v)

    deg_v: tuple[int, ...] | None = None
    deg_i: tuple[int, ...] | None = None
    if top_degree is not None:
        # |w| + d = |y| + e - 1 = top_degree
        w_deg = top_degree - d
        y_deg = top_degree - (e - 1)
        deg_v = tuple(w_deg + i for i in range(d)) + tuple(y_deg + j for j in range(e))
        deg_i = tuple(w_deg + i for i in range(d))

    validate_extension_matrices(l_t, r_t, q_mat, r_i, degrees_v=deg_v, degrees_i=deg_i)

    # Verify linear duality with B_{d,e} = F[l, T] / (l T, l^e, T^{d+1})!
    # Basis of B_{d,e} aligned to dual basis (w = (T^d)^*, ..., r^{d-1}w = T^*, y = (l^{e-1})^*, ..., r^{e-1}y = 1^*):
    # i = 0..d-1 -> T^{d - i}; j = 0..e-1 -> l^{e - 1 - j} (with l^0 = 1 at index d + e - 1!).
    dual_labels: list[str] = []
    for i in range(d):
        pow_t = d - i
        dual_labels.append("T" if pow_t == 1 else f"T^{pow_t}")
    for j in range(e):
        pow_l = e - 1 - j
        if pow_l == 0:
            dual_labels.append("1")
        elif pow_l == 1:
            dual_labels.append("l")
        else:
            dual_labels.append(f"l^{pow_l}")

    # Multiplication matrices M_l and M_T on B_{d,e} in this basis:
    # (a . phi)(b) = phi(a b) => dual action matrix of a is the TRANSPOSE of M_a!
    m_l = [[0] * dim_v for _ in range(dim_v)]
    m_t = [[0] * dim_v for _ in range(dim_v)]
    # T * 1 = T (index d+e-1 -> index d-1); T * T^k = T^{k+1} (index d-k -> d-k-1 for 1<=k<d); T * l^k = 0 (k>=1).
    m_t[d - 1][d + e - 1] = 1
    for i in range(1, d):
        m_t[i - 1][i] = 1
    # l * 1 = l (if e>=2: index d+e-1 -> d+e-2); l * l^j = l^{j+1} (index d+e-1-j -> d+e-2-j for 1<=j<e-1); l * T^k = 0.
    for j in range(1, e):
        m_l[d + j - 1][d + j] = 1

    # Transpose of M_l is l_V, transpose of M_l + M_T is r_V (since r = l + T)!
    m_l_tr = tuple(tuple(m_l[col][row] for col in range(dim_v)) for row in range(dim_v))
    m_r_tr = tuple(tuple((m_l[col][row] ^ m_t[col][row]) for col in range(dim_v)) for row in range(dim_v))
    dual_left_ok = m_l_tr == l_t
    dual_right_ok = m_r_tr == r_t
    _require(dual_left_ok and dual_right_ok, f"Duality M_{{{d},{e}}} ~= B_{{{d},{e}}}^* failed")

    # Verify common socle ker(l) intersect ker(r) is 1-dimensional (indecomposability even ungraded!).
    stacked = l_t + r_t
    common_socle = _gf2_nullspace_basis(stacked, dim_v)
    _require(len(common_socle) == 1, f"Common socle of M_{{{d},{e}}} has dim {len(common_socle)} != 1")
    expected_soc = tuple(1 if idx == dim_v - 1 else 0 for idx in range(dim_v))
    _require(common_socle[0] == expected_soc, "Common socle is not spanned by r^{e-1}y")

    # Verify flag criterion & section existence: right section iff e > d (with lift w + r^{e-1-d}y), never common!
    flag_res = check_right_section_flag_criterion(
        l_t, r_t, q_mat, r_i, degrees_v=deg_v, degrees_i=deg_i
    )
    _require(flag_res.left_section_exists, f"M_{{{d},{e}}} must have a left section")
    _require(not flag_res.common_section_exists, f"M_{{{d},{e}}} must NOT have a common section")
    _require(
        flag_res.right_section_exists == (e > d),
        f"M_{{{d},{e}}} right section existence {flag_res.right_section_exists} != (e > d = {e > d})",
    )
    right_lift: tuple[int, ...] | None = None
    if e > d:
        lift_list = [0] * dim_v
        lift_list[0] = 1
        lift_list[d + (e - 1 - d)] = 1  # w + r^{e-1-d} y
        right_lift = tuple(lift_list)
        _require(_gf2_mat_vec(q_mat, right_lift) == tuple(1 if i == 0 else 0 for i in range(d)), "Right lift q mismatch")
        _require(_gf2_mat_vec(_gf2_mat_pow(r_t, d), right_lift) == (0,) * dim_v, "Right lift failed r^d = 0")
        if deg_v is not None:
            _gf2_homogeneous_check(right_lift, deg_v)

    return MatchedBlockResult(
        d=d,
        e=e,
        top_degree=top_degree,
        left_v=l_t,
        right_v=r_t,
        q_mat=q_mat,
        r_i=r_i,
        degrees_v=deg_v,
        degrees_i=deg_i,
        dual_basis_labels=tuple(dual_labels),
        dual_left_matches=dual_left_ok,
        dual_right_matches=dual_right_ok,
        common_socle_dim=len(common_socle),
        right_section_exists=flag_res.right_section_exists,
        right_lift_vec=right_lift,
        common_section_exists=flag_res.common_section_exists,
    )


def verify_j1_j2_exhaustive_extensions() -> J1J2ExhaustiveResult:
    """Batch 14 §4.1: Build all 256 (beta, gamma) extensions for I = K = J_1 (+) J_2 and test all 512 sections each."""
    # Basis of J_1 (+) J_2 (dim 3): [g1 (len 1), g2 (len 2), r g2].
    # Top reps: [g1, g2]; socle reps: [g1, r g2].
    r_j = (
        (0, 0, 0),
        (0, 0, 0),
        (0, 1, 0),
    )
    # Basis of V = K (+) I (dim 6): [k1, k2, r k2, w1, w2, r w2].
    q_mat = (
        (0, 0, 0, 1, 0, 0),
        (0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 1),
    )
    hist: Counter[tuple[int, int, int]] = Counter()
    total_pairs = 0
    for b_mask in range(16):
        b00 = (b_mask >> 0) & 1
        b01 = (b_mask >> 1) & 1
        b10 = (b_mask >> 2) & 1
        b11 = (b_mask >> 3) & 1
        beta_exp = ((b00, b01), (b10, b11))
        for g_mask in range(16):
            g00 = (g_mask >> 0) & 1
            g01 = (g_mask >> 1) & 1
            g10 = (g_mask >> 2) & 1
            g11 = (g_mask >> 3) & 1
            gamma_exp = ((g00, g01), (g10, g11))
            total_pairs += 1

            # Build actual 6x6 matrices using §2 string construction with one copy of K!
            # w1 (len 1): l w1 = b1 = (b00, b10, 0); r w1 = a1 = gamma(g1) + b1 = (g00^b00, b10, g10).
            # w2 (len 2): l w2 = b2 = (b01, b11, 0), l(r w2) = r b2 = (0, 0, b11);
            #             r w2 = r w2, r(r w2) = a2 = gamma(r g2) + r b2 = (g01, 0, g11^b11).
            l_v = (
                (0, 0, 0, b00, b01, 0),
                (0, 0, 0, b10, b11, 0),
                (0, 1, 0, 0, 0, b11),
                (0, 0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0, 0),
            )
            r_v = (
                (0, 0, 0, g00 ^ b00, 0, g01),
                (0, 0, 0, b10, 0, 0),
                (0, 1, 0, g10, 0, g11 ^ b11),
                (0, 0, 0, 0, 0, 0),
                (0, 0, 0, 0, 0, 0),
                (0, 0, 0, 0, 1, 0),
            )

            # Recover invariants from the sequence and verify exact flag criterion!
            flag_res = check_right_section_flag_criterion(l_v, r_v, q_mat, r_j)
            _require(flag_res.beta_in_flags == beta_exp, f"Recovered beta mismatch for masks {(b_mask, g_mask)}")
            _require(flag_res.gamma_in_flags == gamma_exp, f"Recovered gamma mismatch for masks {(b_mask, g_mask)}")

            # Independently test all 512 linear sections!
            first_c, tot_c, l_c, r_c, both_c = enumerate_all_section_maps(l_v, r_v, q_mat, r_j)
            _require(first_c == 8 and tot_c == 512, f"Expected 512 sections, got {(first_c, tot_c)}")
            _require((l_c > 0) == flag_res.left_section_exists, "Left section mismatch on J1+J2")
            _require((r_c > 0) == flag_res.right_section_exists, "Right section mismatch on J1+J2")
            _require((both_c > 0) == flag_res.common_section_exists, "Common section mismatch on J1+J2")
            hist[(l_c, r_c, both_c)] += 1

    expected_hist = {
        (0, 0, 0): 226,
        (64, 0, 0): 14,
        (0, 32, 0): 14,
        (64, 32, 0): 1,
        (64, 32, 16): 1,
    }
    _require(total_pairs == 256, f"Expected 256 pairs, got {total_pairs}")
    _require(dict(hist) == expected_hist, f"J1+J2 histogram {dict(hist)} != expected {expected_hist}")
    return J1J2ExhaustiveResult(
        total_pairs=total_pairs,
        sections_per_pair=512,
        histogram=tuple(sorted(hist.items())),
    )


def verify_j1_j2_j3_socle_orbits() -> J1J2J3SocleOrbitsResult:
    """Batch 14 §4.2: Enumerate all 512 socle matrices for J_1 (+) J_2 (+) J_3, orbits, rank fibers, and matched blocks."""
    lengths = (1, 2, 3)
    # Generate all 8 invertible flag-preserving automorphisms on the 3-dim socle (lengths 1, 2, 3).
    auts: list[tuple[tuple[int, ...], ...]] = []
    for mask in range(1 << 9):
        mat = tuple(
            tuple((mask >> (3 * r + c)) & 1 for c in range(3)) for r in range(3)
        )
        if _gf2_dense_rank(mat) != 3:
            continue
        if all(lengths[r] >= lengths[c] for r in range(3) for c in range(3) if mat[r][c]):
            validate_socle_flag_automorphism(mat, lengths, label="J1+J2+J3 aut")
            auts.append(mat)
    _require(len(auts) == 8, f"Expected 8 flag automorphisms on J1+J2+J3, got {len(auts)}")
    # Also verify each automorphism lifts to an r-automorphism of J1 (+) J2 (+) J3.
    for aut in auts:
        lift_socle_flag_automorphism(aut, lengths)

    # Enumerate all 512 socle matrices and group by rank data and independently by (P, Q)-orbits.
    all_mats = [
        tuple(tuple((mask >> (3 * r + c)) & 1 for c in range(3)) for r in range(3))
        for mask in range(1 << 9)
    ]
    rank_fibers: dict[tuple[tuple[int, int, int], ...], set[tuple[tuple[int, ...], ...]]] = defaultdict(set)
    strict_mats: set[tuple[tuple[int, ...], ...]] = set()
    partial_perms: set[tuple[tuple[int, ...], ...]] = set()

    for m in all_mats:
        nf = compute_left_split_normal_form(m, lengths, lengths)
        rank_fibers[nf.ranks_rho].add(m)
        if nf.strict_right_split:
            strict_mats.add(m)
        if all(sum(row) <= 1 for row in m) and all(sum(m[r][c] for r in range(3)) <= 1 for c in range(3)):
            partial_perms.add(m)

    # Compute actual orbits under (P, Q) -> P G Q independently!
    unvisited = set(all_mats)
    orbits: list[set[tuple[tuple[int, ...], ...]]] = []
    while unvisited:
        seed = next(iter(unvisited))
        orb: set[tuple[tuple[int, ...], ...]] = set()
        for p in auts:
            pg = _gf2_mat_mul(p, seed, cols=3)
            for q in auts:
                orb.add(_gf2_mat_mul(pg, q, cols=3))
        _require(orb.issubset(unvisited), "Orbits overlapped unexpectedly")
        unvisited -= orb
        orbits.append(orb)

    # Compare actual orbit sets against rank-data fibers as sets!
    fiber_sets = [frozenset(f) for f in rank_fibers.values()]
    orbit_sets = [frozenset(o) for o in orbits]
    _require(set(orbit_sets) == set(fiber_sets), "Orbit partition != rank-data fiber partition")
    _require(len(orbits) == 34, f"Expected 34 orbits, got {len(orbits)}")

    # Verify exactly ONE partial permutation matrix per orbit!
    strict_orbit_count = 0
    size_hist: Counter[int] = Counter()
    for orb in orbits:
        size_hist[len(orb)] += 1
        pp_in_orb = orb & partial_perms
        _require(len(pp_in_orb) == 1, f"Orbit of size {len(orb)} has {len(pp_in_orb)} partial perm matrices")
        strict_in_orb = orb & strict_mats
        if strict_in_orb:
            _require(strict_in_orb == orb, "Strict condition was not constant on an orbit")
            strict_orbit_count += 1

    expected_sizes = {1: 2, 2: 3, 4: 6, 8: 8, 16: 8, 32: 5, 64: 2}
    _require(dict(size_hist) == expected_sizes, f"Orbit size histogram {dict(size_hist)} != {expected_sizes}")
    _require(len(strict_mats) == 8, f"Expected 8 strict matrices, got {len(strict_mats)}")
    _require(strict_orbit_count == 5, f"Expected 5 strict orbits, got {strict_orbit_count}")

    # Check dual actions and section tests on every individual matched block M_{d, e} (1 <= d, e <= 3).
    blocks_checked: list[tuple[int, int, bool, bool]] = []
    for d in (1, 2, 3):
        for e in (1, 2, 3):
            blk = build_matched_block_m_de(d, e, top_degree=d + e)
            blocks_checked.append((d, e, blk.right_section_exists, blk.common_section_exists))

    return J1J2J3SocleOrbitsResult(
        total_matrices=512,
        automorphism_group_size=8,
        orbit_count=len(orbits),
        orbit_size_histogram=tuple(sorted(size_hist.items())),
        strict_matrix_count=len(strict_mats),
        strict_orbit_count=strict_orbit_count,
        matched_blocks_checked=tuple(blocks_checked),
    )


THREE_SPHERE_EXPECTED_ROWS: dict[tuple[int, int, int], tuple[int, int, int, int, int, int]] = {
    (4, 4, 2): (0, 2, 4, 0, 1, 1),
    (4, 4, 3): (2, 5, 4, 2, 2, 1),
    (4, 4, 4): (6, 6, 4, 4, 2, 0),
    (7, 1, 1): (0, 1, 1, 0, 0, 1),
    (7, 1, 2): (1, 1, 1, 1, 0, 0),
    (8, 10, 2): (0, 4, 19, 0, 3, 1),
    (8, 10, 3): (4, 21, 44, 4, 15, 2),
    (8, 10, 4): (23, 54, 77, 18, 34, 2),
    (8, 10, 5): (67, 105, 108, 45, 59, 1),
    (8, 10, 6): (139, 162, 130, 81, 80, 1),
    (15, 3, 1): (0, 1, 2, 0, 0, 1),
    (15, 3, 2): (1, 3, 2, 1, 1, 1),
    (15, 3, 3): (3, 4, 2, 2, 1, 1),
    (15, 3, 4): (6, 4, 2, 3, 1, 0),
    (16, 22, 2): (0, 8, 83, 0, 7, 1),
    (16, 22, 3): (8, 86, 392, 8, 76, 2),
    (16, 22, 4): (90, 435, 1311, 80, 351, 4),
    (16, 22, 5): (484, 1534, 3529, 394, 1138, 2),
    (16, 22, 6): (1784, 4305, 8105, 1340, 2964, 1),
    (16, 22, 7): (5215, 10277, 16354, 3646, 6631, 0),
    (31, 7, 1): (0, 1, 5, 0, 0, 1),
    (31, 7, 2): (1, 5, 11, 1, 3, 1),
    (31, 7, 3): (6, 14, 18, 4, 9, 1),
    (31, 7, 4): (17, 25, 23, 10, 14, 1),
    (31, 7, 5): (35, 36, 24, 21, 15, 0),
}
S8_CONTROL_PRIM_LY_RY: frozenset[tuple[int, ...]] = frozenset({(4, 3, 4), (4, 4, 3)})
S15_CONTROL_PRIM_R3_V8: frozenset[tuple[int, ...]] = frozenset({(1, 1, 2), (2, 2, 0), (4, 0, 0)})


def _compute_hopf_row_with_detectors_and_prim(
    n: int,
    stem: int,
    filtration: int,
    selected: tuple[tuple[str, frozenset[tuple[int, ...]]], ...],
    *,
    extra_vanishing: tuple[frozenset[tuple[int, ...]], ...] = (),
    primitive_target: frozenset[tuple[int, ...]] | None = None,
) -> tuple[
    SparseLambdaE2Summary,
    tuple[frozenset[tuple[int, ...]], ...],
    frozenset[tuple[int, ...]] | None,
]:
    """Compute exact row (checking D_+ D_- = 0 on every incoming column), verified detectors, and optional primitive."""
    cycles = tuple(cyc for _, cyc in selected)
    # Use sparse path for the two largest rows (16, 22, 6) and (16, 22, 7), dense path for small rows.
    if n == 16 and filtration >= 6:
        if primitive_target is None and not cycles:
            summary, _, _ = compute_lambda_e2_sparse(
                n, stem, filtration, extra_cycles=extra_vanishing, verify_d_squared=True
            )
            for ar in summary.augmented_ranks:
                _require(ar == summary.rank_in, f"Vanishing cycle raised rank at {(n, stem, filtration)}")
            summary_clean = SparseLambdaE2Summary(
                n=summary.n,
                stem=summary.stem,
                filtration=summary.filtration,
                source_dim=summary.source_dim,
                middle_dim=summary.middle_dim,
                target_dim=summary.target_dim,
                rank_in=summary.rank_in,
                rank_out=summary.rank_out,
                dim_e2=summary.dim_e2,
                augmented_ranks=(),
            )
            return summary_clean, (), None
        # Need traced pivots + detectors + exact outgoing rank with D_+ D_- = 0 check on every incoming column.
        source = list(_iter_lambda_basis(n, stem + 1, filtration - 1))
        middle = list(_iter_lambda_basis(n, stem, filtration))
        target = list(_iter_lambda_basis(n, stem - 1, filtration + 1))
        middle_index = {w: i for i, w in enumerate(middle)}
        target_index = {w: i for i, w in enumerate(target)}

        def _in_cols() -> Iterator[set[int]]:
            for step, w in enumerate(source):
                if (step & 16383) == 0:
                    _bound_lambda_caches()
                terms = d1(w)
                col: set[int] = set()
                for t in terms:
                    idx = middle_index.get(t)
                    if idx is None:
                        raise AssertionError(f"d1({w}) landed outside C_{n}({stem},{filtration}): {t}")
                    col.add(idx)
                twice: set[tuple[int, ...]] = set()
                for t in terms:
                    twice ^= d1(t)
                _require(not twice, f"D_+ D_- != 0 on {w} in C_{n}({stem},{filtration})")
                yield col

        pivs_traced, trace_log, _ = _sparse_elim_traced(_in_cols())
        rank_in = len(pivs_traced)
        pivs_in = {p: col for p, (col, _) in pivs_traced.items()}

        # Augmented ranks for selected cycles and vanishing checks.
        aug_pivs = dict(pivs_in)
        aug_ranks: list[int] = []
        for cyc in cycles:
            _require(not lambda_differential(cyc), "Selected representative is not a cycle")
            work = {middle_index[w] for w in cyc}
            while work:
                p = max(work)
                ex = aug_pivs.get(p)
                if ex is None:
                    aug_pivs[p] = work
                    break
                work ^= ex
            aug_ranks.append(len(aug_pivs))
        for vcyc in extra_vanishing:
            _require(not lambda_differential(vcyc), "Vanishing representative is not a cycle")
            work = {middle_index[w] for w in vcyc}
            while work:
                p = max(work)
                ex = pivs_in.get(p)
                _require(ex is not None, f"Vanishing cycle did not reduce to 0 at {(n, stem, filtration)}")
                work ^= ex

        detectors: tuple[frozenset[tuple[int, ...]], ...] = ()
        if cycles:
            detectors, _ = _construct_sparse_dual_basis(
                pivs_in, middle, middle_index, cycles, n, stem, filtration
            )
        prim: frozenset[tuple[int, ...]] | None = None
        if primitive_target is not None:
            prim = _find_primitive_traced(
                n, stem, filtration, primitive_target, source, middle_index, pivs_traced, trace_log
            )
            _require(prim is not None, f"Failed to find traced primitive at {(n, stem, filtration)}")

        # Outgoing rank.
        pivs_out: dict[int, set[int]] = {}
        for step, w in enumerate(middle):
            if (step & 16383) == 0:
                _bound_lambda_caches()
            col_out = {target_index[t] for t in d1(w)}
            while col_out:
                p = max(col_out)
                ex = pivs_out.get(p)
                if ex is None:
                    pivs_out[p] = col_out
                    break
                col_out ^= ex
        rank_out = len(pivs_out)
        summary = SparseLambdaE2Summary(
            n=n,
            stem=stem,
            filtration=filtration,
            source_dim=len(source),
            middle_dim=len(middle),
            target_dim=len(target),
            rank_in=rank_in,
            rank_out=rank_out,
            dim_e2=len(middle) - rank_in - rank_out,
            augmented_ranks=tuple(aug_ranks),
        )
        return summary, detectors, prim

    # Dense small-row path (compute_lambda_e2 checks D_+ D_- = 0 on EVERY original incoming column!).
    data = compute_lambda_e2(n, stem, filtration)
    aug_ranks_d: list[int] = []
    for k in range(1, len(cycles) + 1):
        aug_ranks_d.append(rank_with_extra_cycles(data, cycles[:k]))
    for vcyc in extra_vanishing:
        _require(
            rank_with_extra_cycles(data, [vcyc]) == data.rank_in,
            f"Vanishing cycle raised rank at {(n, stem, filtration)}",
        )
    detectors_d: tuple[frozenset[tuple[int, ...]], ...] = ()
    if cycles:
        raw_dets = compute_functional_witnesses(data, cycles)
        detectors_d, _ = verify_sparse_dual_basis(n, stem, filtration, raw_dets, cycles)
    prim_d: frozenset[tuple[int, ...]] | None = None
    if primitive_target is not None:
        prim_d = find_boundary_primitive(data, primitive_target)
        _require(prim_d is not None, f"Failed to find primitive at {(n, stem, filtration)}")
        verify_primitive_witness(data, prim_d, primitive_target)
    summary_d = SparseLambdaE2Summary(
        n=n,
        stem=stem,
        filtration=filtration,
        source_dim=data.source_dim,
        middle_dim=data.middle_dim,
        target_dim=data.target_dim,
        rank_in=data.rank_in,
        rank_out=data.rank_out,
        dim_e2=data.dim_e2,
        augmented_ranks=tuple(aug_ranks_d),
    )
    return summary_d, detectors_d, prim_d


def verify_three_sphere_hopf_submodules(
    *, module_result: S14ModuleResult | None = None
) -> tuple[
    tuple[SphereHopfSubmoduleWitness, ...],
    frozenset[tuple[int, ...]],
    frozenset[tuple[int, ...]],
    int,
    bool,
    bool,
]:
    """Verify Batch 14 §5 Hopf submodules on S^4, S^8, S^16, all 25 rows, 5 proper tails, and M_{2,3} ~= M(+3)."""
    specs = (
        (4, 1, frozenset({(2, 1, 1)})),
        (8, 3, frozenset({(4, 3, 3)})),
        (16, 4, frozenset({(8, 7, 7), (14, 5, 3)})),
    )
    witnesses: list[SphereHopfSubmoduleWitness] = []
    tail_m23: SphereTailWitness | None = None

    for n, d_len, exp_y in specs:
        m = n // 2 - 1
        s = n - 1 + m
        a_chain = _validate_bidegree_chain([(n - 1, m)], n, s, 2, label=f"A_{n}")
        y_chain = left_h0(a_chain)
        _require(y_chain == exp_y, f"Straightened Y_{n} = {sorted(y_chain)} != expected {sorted(exp_y)}")
        # Y_N = L A_N lies in C_{N-1} by sphere lowering!
        _validate_bidegree_chain(y_chain, n - 1, s, 3, label=f"Y_{n} in C_{n - 1}")
        v_chain = _validate_bidegree_chain([(m,)], 2 * n - 1, m, 1, label=f"v_{n}")
        _require(lambda_differential(a_chain) == frozenset(), f"A_{n} not a cycle")
        _require(lambda_differential(y_chain) == frozenset(), f"Y_{n} not a cycle")
        _require(lambda_differential(v_chain) == frozenset(), f"v_{n} not a cycle")
        _require(hopf_map(n, a_chain) == v_chain, f"H_{n}(A_{n}) != v_{n}")
        _require(hopf_map(n, y_chain) == frozenset(), f"H_{n}(Y_{n}) != 0")

        # 1. Target rows (2N-1, m, f) for f = 1..D+1, and primitive Z with dZ = R^D v_N.
        target_rows: dict[tuple[int, int, int], SparseLambdaE2Summary] = {}
        selected_cycles: dict[tuple[int, int, int], tuple[tuple[str, frozenset[tuple[int, ...]]], ...]] = {}
        separating_detectors: dict[tuple[int, int, int], tuple[frozenset[tuple[int, ...]], ...]] = {}
        prim_z: frozenset[tuple[int, ...]] | None = None

        for f in range(1, d_len + 2):
            key = (2 * n - 1, m, f)
            if f <= d_len:
                cyc = right_h0(v_chain, f - 1)
                sel = ((f"R^{f - 1} v_{n}", cyc),)
                summary, dets, _ = _compute_hopf_row_with_detectors_and_prim(2 * n - 1, m, f, sel)
                _require(summary.augmented_ranks == (summary.rank_in + 1,), f"v_{n} translate vanished at {key}")
                selected_cycles[key] = sel
                separating_detectors[key] = dets
            else:
                rd_v = right_h0(v_chain, d_len)
                summary, _, prim_z = _compute_hopf_row_with_detectors_and_prim(
                    2 * n - 1, m, f, (), extra_vanishing=(rd_v,), primitive_target=rd_v
                )
            exp = THREE_SPHERE_EXPECTED_ROWS[key]
            _require(
                (summary.source_dim, summary.middle_dim, summary.target_dim, summary.rank_in, summary.rank_out, summary.dim_e2) == exp,
                f"Row mismatch at {key}: got {summary}, expected {exp}",
            )
            target_rows[key] = summary

        assert prim_z is not None
        _validate_bidegree_chain(prim_z, 2 * n - 1, m + 1, d_len, label=f"Z_{n}")
        _require(lambda_differential(prim_z) == right_h0(v_chain, d_len), f"dZ != R^{d_len} v_{n}")

        # 2. Power-of-two chain section S_N: d(S_N Z) = R^D A_N and d(L S_N Z) = R^D Y_N!
        prim_sn_z = hopf_section(n, prim_z)
        _validate_bidegree_chain(prim_sn_z, n, s + 1, d_len + 1, label=f"S_{n} Z")
        _require(lambda_differential(prim_sn_z) == right_h0(a_chain, d_len), f"d(S_{n} Z) != R^{d_len} A_{n}")
        prim_lsn_z = left_h0(prim_sn_z)
        _validate_bidegree_chain(prim_lsn_z, n - 1, s + 1, d_len + 2, label=f"L S_{n} Z")
        _require(lambda_differential(prim_lsn_z) == right_h0(y_chain, d_len), f"d(L S_{n} Z) != R^{d_len} Y_{n}")

        # Primitive for L Y_N + R Y_N via derivation D(Y_N) in C_N(s+1, 3) (since Y_N in C_{N-1})!
        prim_ly_ry = derivation_D(y_chain, sphere=n - 1)
        _validate_bidegree_chain(prim_ly_ry, n, s + 1, 3, label=f"D(Y_{n})")
        _require(
            lambda_differential(prim_ly_ry) == (left_h0(y_chain) ^ right_h0(y_chain, 1)),
            f"d(D(Y_{n})) != L Y_{n} + R Y_{n}",
        )
        # Check every translate R^k D(Y_N) via LR = RL!
        for k in range(d_len):
            rk_y = right_h0(y_chain, k)
            _require(
                lambda_differential(right_h0(prim_ly_ry, k)) == (left_h0(rk_y) ^ right_h0(y_chain, k + 1)),
                f"d(R^{k} D(Y_{n})) != L(R^{k} Y_{n}) + R^{k+1} Y_{n}",
            )

        # Target for Theta_{N+1}(R^{D-1} v_N) + R^{D-1} Y_N in C_N(s, D + 2):
        th_top = theta_map(n + 1, right_h0(v_chain, d_len - 1))
        r_dm1_y = right_h0(y_chain, d_len - 1)
        theta_plus_ry_tgt = th_top ^ r_dm1_y
        _validate_bidegree_chain(theta_plus_ry_tgt, n, s, d_len + 2, label=f"Theta_{n+1}(R^{d_len-1} v_{n}) + R^{d_len-1} Y_{n}")

        # 3. Source rows (N, s, f) for f = 2..D+3.
        source_rows: dict[tuple[int, int, int], SparseLambdaE2Summary] = {}
        prim_theta_ry: frozenset[tuple[int, ...]] | None = None
        for f in range(2, d_len + 4):
            key = (n, s, f)
            sel_list: list[tuple[str, frozenset[tuple[int, ...]]]] = []
            van_list: list[frozenset[tuple[int, ...]]] = []
            if 2 <= f <= d_len + 1:
                sel_list.append((f"R^{f - 2} A_{n}", right_h0(a_chain, f - 2)))
            elif f == d_len + 2:
                van_list.append(right_h0(a_chain, d_len))
            if 3 <= f <= d_len + 2:
                sel_list.append((f"R^{f - 3} Y_{n}", right_h0(y_chain, f - 3)))
            elif f == d_len + 3:
                van_list.append(right_h0(y_chain, d_len))
            sel_t = tuple(sel_list)
            ptgt = theta_plus_ry_tgt if f == d_len + 2 else None
            summary, dets, prim_found = _compute_hopf_row_with_detectors_and_prim(
                n, s, f, sel_t, extra_vanishing=tuple(van_list), primitive_target=ptgt
            )
            exp = THREE_SPHERE_EXPECTED_ROWS[key]
            _require(
                (summary.source_dim, summary.middle_dim, summary.target_dim, summary.rank_in, summary.rank_out, summary.dim_e2) == exp,
                f"Row mismatch at {key}: got {summary}, expected {exp}",
            )
            expected_aug = tuple(summary.rank_in + idx + 1 for idx in range(len(sel_t)))
            _require(summary.augmented_ranks == expected_aug, f"Augmented rank mismatch at {key}")
            source_rows[key] = summary
            if sel_t:
                selected_cycles[key] = sel_t
                separating_detectors[key] = dets
            if f == d_len + 2:
                assert prim_found is not None
                prim_theta_ry = prim_found
                # Also verify det_{R^{D-1} Y_N} pairs 1 with Theta_{N+1}(R^{D-1} v_N)!
                _require(
                    len(dets[0] & th_top) % 2 == 1,
                    f"Detector failed to evaluate 1 on Theta_{n+1}(R^{d_len-1} v_{n})",
                )
        assert prim_theta_ry is not None
        _validate_bidegree_chain(prim_theta_ry, n, s + 1, d_len + 1, label=f"prim_theta_{n}")
        _require(lambda_differential(prim_theta_ry) == theta_plus_ry_tgt, "Theta primitive failed redifferentiation")

        # 4. Derive action matrices on W = F[r]a (+) F[r]y from verified cycles/detectors/primitives!
        # Basis of W (dim 2D): [y, ry, ..., r^{D-1}y, a, ra, ..., r^{D-1}a].
        # Degrees of W: y_k in deg 3+k, a_k in deg 2+k.
        # Basis of I = F[r]v (dim D): [v, rv, ..., r^{D-1}v] in degrees 2..D+1.
        dim_w = 2 * d_len
        w_cycles = tuple(right_h0(y_chain, k) for k in range(d_len)) + tuple(
            right_h0(a_chain, k) for k in range(d_len)
        )
        w_degs = tuple(3 + k for k in range(d_len)) + tuple(2 + k for k in range(d_len))
        i_degs = tuple(2 + k for k in range(d_len))

        l_w = [[0] * dim_w for _ in range(dim_w)]
        r_w = [[0] * dim_w for _ in range(dim_w)]
        q_w = [[0] * dim_w for _ in range(d_len)]
        r_i = [[0] * d_len for _ in range(d_len)]

        # Measure q_w = H_N|_W and r_i from verified target detectors!
        for col, cyc in enumerate(w_cycles):
            h_img = hopf_map(n, cyc)
            col_deg = w_degs[col]
            if col_deg - 1 <= d_len:
                t_key = (2 * n - 1, m, col_deg - 1)
                det_v = separating_detectors[t_key][0]
                q_w[col_deg - 2][col] = len(det_v & h_img) % 2
        for k in range(d_len - 1):
            t_key = (2 * n - 1, m, k + 2)
            det_v = separating_detectors[t_key][0]
            r_i[k + 1][k] = len(det_v & right_h0(v_chain, k + 1)) % 2

        # Measure l_w and r_w from verified separating detectors on W!
        for col, cyc in enumerate(w_cycles):
            next_f = w_degs[col] + 1
            if next_f <= d_len + 2:
                row_key = (n, s, next_f)
                dets = separating_detectors[row_key]
                sel_names = [nm for nm, _ in selected_cycles[row_key]]
                l_img = left_h0(cyc)
                r_img = right_h0(cyc, 1)
                for det, nm in zip(dets, sel_names):
                    # Map basis name back to W basis index:
                    if nm.endswith(f"A_{n}"):
                        k_pow = int(nm.split("^")[1].split()[0])
                        row_idx = d_len + k_pow
                    else:
                        k_pow = int(nm.split("^")[1].split()[0])
                        row_idx = k_pow
                    l_w[row_idx][col] = len(det & l_img) % 2
                    r_w[row_idx][col] = len(det & r_img) % 2

        l_wt = tuple(tuple(row) for row in l_w)
        r_wt = tuple(tuple(row) for row in r_w)
        q_wt = tuple(tuple(row) for row in q_w)
        r_it = tuple(tuple(row) for row in r_i)

        full_flag = check_right_section_flag_criterion(
            l_wt, r_wt, q_wt, r_it, degrees_v=w_degs, degrees_i=i_degs
        )
        _require(not full_flag.left_section_exists, f"Full W on S^{n} should have beta != 0")
        _require(full_flag.right_section_exists, f"Full W on S^{n} must have right section via a")
        _require(not full_flag.common_section_exists, f"Full W on S^{n} must have no common section")
        _require(full_flag.invariants.beta_matrix == ((1,),) and full_flag.invariants.gamma_matrix == ((1,),), f"Expected beta=1, gamma=1 on S^{n}")

        # Enumerate actual section maps on full W (graded & ungraded) and compare against formulas!
        full_sec_g = enumerate_all_section_maps(l_wt, r_wt, q_wt, r_it, degrees_v=w_degs, degrees_i=i_degs)
        full_sec_u = enumerate_all_section_maps(l_wt, r_wt, q_wt, r_it)
        _require(
            full_sec_g == (1, 1 << (d_len - 1), 0, 1, 0),
            f"Full W graded section counts {full_sec_g} != (1, 2^(D-1), 0, 1, 0) on S^{n}",
        )
        _require(
            full_sec_u == (1 << d_len, 1 << (d_len * d_len), 0, 1 << d_len, 0),
            f"Full W ungraded section counts {full_sec_u} != (2^D, 2^(D^2), 0, 2^D, 0) on S^{n}",
        )

        # 5. Proper tails 1 <= j < D: inverse image of r^j I inside W!
        tails: list[SphereTailWitness] = []
        for j in range(1, d_len):
            d_tail = d_len - j
            # Subspace indices inside W: all of K (0..D-1) plus r^j a .. r^{D-1} a (D+j..2D-1).
            sub_idx = tuple(range(d_len)) + tuple(range(d_len + j, 2 * d_len))
            dim_sub = len(sub_idx)  # D + d_tail
            l_sub = tuple(tuple(l_wt[r_idx][c_idx] for c_idx in sub_idx) for r_idx in sub_idx)
            r_sub = tuple(tuple(r_wt[r_idx][c_idx] for c_idx in sub_idx) for r_idx in sub_idx)
            q_sub = tuple(tuple(q_wt[r_idx][c_idx] for c_idx in sub_idx) for r_idx in range(j, d_len))
            ri_sub = tuple(tuple(r_it[r_idx][c_idx] for c_idx in range(j, d_len)) for r_idx in range(j, d_len))
            deg_sub = tuple(w_degs[idx] for idx in sub_idx)
            deg_isub = tuple(i_degs[idx] for idx in range(j, d_len))

            # Explicit left lift w = r^j a + r^{j-1} y and right lift r^j a in sub_idx coordinates!
            left_lift = tuple(1 if idx in (j - 1, d_len) else 0 for idx in range(dim_sub))
            right_lift = tuple(1 if idx == d_len else 0 for idx in range(dim_sub))
            # Check both lifts on EVERY translate 0 <= t < d_tail (and right relation at last translate)!
            cur_l = left_lift
            cur_r = right_lift
            for step in range(d_tail):
                e_step = tuple(1 if i == step else 0 for i in range(d_tail))
                _require(_gf2_mat_vec(q_sub, cur_l) == e_step, "Tail left lift q mismatch")
                _require(_gf2_mat_vec(q_sub, cur_r) == e_step, "Tail right lift q mismatch")
                _require(_gf2_mat_vec(l_sub, cur_l) == (0,) * dim_sub, "Tail left lift failed l=0")
                cur_l = _gf2_mat_vec(r_sub, cur_l)
                cur_r = _gf2_mat_vec(r_sub, cur_r)
            # At last translate: r^d(left_lift) = r^{D-1} y (index d_len - 1), r^d(right_lift) = 0!
            soc_y = tuple(1 if idx == d_len - 1 else 0 for idx in range(dim_sub))
            _require(cur_l == soc_y, "Tail left lift failed r^d w = r^{D-1} y")
            _require(cur_r == (0,) * dim_sub, "Tail right lift failed r^d(r^j a) = 0")

            # Verify isomorphism of this tail with M_{d_tail, D} via basis [w, rw, ..., r^{d-1}w, y, ..., r^{D-1}y]!
            blk = build_matched_block_m_de(d_tail, d_len, top_degree=d_len + 2)
            # Build change-of-basis matrix P_tail from M_{d_tail, D} basis -> sub_idx basis!
            p_cols_tail: list[tuple[int, ...]] = []
            cur_w = left_lift
            for _ in range(d_tail):
                p_cols_tail.append(cur_w)
                cur_w = _gf2_mat_vec(r_sub, cur_w)
            for k in range(d_len):
                p_cols_tail.append(tuple(1 if idx == k else 0 for idx in range(dim_sub)))
            p_tail = tuple(tuple(p_cols_tail[c][r] for c in range(dim_sub)) for r in range(dim_sub))
            _require(_gf2_dense_rank(p_tail) == dim_sub, "Tail basis change to M_{d,e} not invertible")
            _require(
                _gf2_mat_mul(l_sub, p_tail, cols=dim_sub) == _gf2_mat_mul(p_tail, blk.left_v, cols=dim_sub),
                f"Tail ({n}, j={j}) left action != M_{{{d_tail},{d_len}}}",
            )
            _require(
                _gf2_mat_mul(r_sub, p_tail, cols=dim_sub) == _gf2_mat_mul(p_tail, blk.right_v, cols=dim_sub),
                f"Tail ({n}, j={j}) right action != M_{{{d_tail},{d_len}}}",
            )
            _require(
                _gf2_mat_mul(q_sub, p_tail, cols=dim_sub) == blk.q_mat,
                f"Tail ({n}, j={j}) quotient map != M_{{{d_tail},{d_len}}}",
            )
            assert blk.degrees_v is not None and blk.degrees_i is not None
            for col in range(dim_sub):
                for row in range(dim_sub):
                    if p_tail[row][col]:
                        _require(deg_sub[row] == blk.degrees_v[col], "Tail isomorphism degree mismatch")

            tail_flag = check_right_section_flag_criterion(
                l_sub, r_sub, q_sub, ri_sub, degrees_v=deg_sub, degrees_i=deg_isub
            )
            _require(
                tail_flag.left_section_exists
                and tail_flag.right_section_exists
                and tail_flag.strict_gamma_flag
                and not tail_flag.common_section_exists,
                f"Unexpected tail flag result at S^{n} j={j}",
            )
            _require(
                tail_flag.invariants.beta_zero and tail_flag.invariants.gamma_matrix == ((1,),),
                f"Expected beta=0, gamma=1 on tail S^{n} j={j}",
            )
            tail_nf = compute_left_split_normal_form(
                tail_flag.gamma_in_flags,
                (d_tail,),
                (d_len,),
                source_socle_degrees=(d_len + 1,),
                target_socle_degrees=(d_len + 2,),
            )
            _require(tail_nf.matched_pairs == ((d_tail, d_len, d_len + 1),), "Tail normal form mismatch")

            t_sec_g = enumerate_all_section_maps(l_sub, r_sub, q_sub, ri_sub, degrees_v=deg_sub, degrees_i=deg_isub)
            t_sec_u = enumerate_all_section_maps(l_sub, r_sub, q_sub, ri_sub)
            _require(
                t_sec_g == (2, 1 << d_tail, 1, 1, 0),
                f"Tail S^{n} j={j} graded counts {t_sec_g} != (2, 2^d, 1, 1, 0)",
            )
            _require(
                t_sec_u == (1 << d_len, 1 << (d_len * d_tail), 1 << d_tail, 1 << d_tail, 0),
                f"Tail S^{n} j={j} ungraded counts {t_sec_u} != (2^D, 2^(Dd), 2^d, 2^d, 0)",
            )
            tw = SphereTailWitness(
                n=n,
                j=j,
                d=d_tail,
                e=d_len,
                left_v=l_sub,
                right_v=r_sub,
                q_mat=q_sub,
                r_i=ri_sub,
                degrees_v=deg_sub,
                degrees_i=deg_isub,
                left_lift_vec=left_lift,
                right_lift_vec=right_lift,
                invariants=tail_flag.invariants,
                flag_result=tail_flag,
                normal_form=tail_nf,
                sections_graded=t_sec_g,
                sections_ungraded=t_sec_u,
            )
            tails.append(tw)
            if n == 8 and j == 1:
                tail_m23 = tw

        witnesses.append(
            SphereHopfSubmoduleWitness(
                n=n,
                m=m,
                stem=s,
                length_d=d_len,
                a_chain=a_chain,
                y_chain=y_chain,
                v_chain=v_chain,
                source_rows=source_rows,
                target_rows=target_rows,
                selected_cycles=selected_cycles,
                separating_detectors=separating_detectors,
                primitive_z=prim_z,
                primitive_sn_z=prim_sn_z,
                primitive_lsn_z=prim_lsn_z,
                primitive_ly_plus_ry=prim_ly_ry,
                primitive_theta_plus_ry=prim_theta_ry,
                full_left_v=l_wt,
                full_right_v=r_wt,
                full_q_mat=q_wt,
                full_r_i=r_it,
                full_degrees_v=w_degs,
                full_degrees_i=i_degs,
                full_invariants=full_flag.invariants,
                full_flag_result=full_flag,
                full_sections_graded=full_sec_g,
                full_sections_ungraded=full_sec_u,
                tails=tuple(tails),
            )
        )

    # Independent S^8 and S^15 controls from Batch 14 §5.2!
    y8 = witnesses[1].y_chain
    _validate_bidegree_chain(S8_CONTROL_PRIM_LY_RY, 8, 11, 3, label="S^8 control prim(LY_8 + RY_8)")
    _require(
        lambda_differential(S8_CONTROL_PRIM_LY_RY) == (left_h0(y8) ^ right_h0(y8, 1)),
        "S^8 independent control d((4,3,4)+(4,4,3)) != LY_8 + RY_8",
    )
    _validate_bidegree_chain(S15_CONTROL_PRIM_R3_V8, 15, 4, 3, label="S^15 control prim(R^3(3))")
    _require(
        lambda_differential(S15_CONTROL_PRIM_R3_V8) == right_h0([(3,)], 3),
        "S^15 independent control d((1,1,2)+(2,2,0)+(4,0,0)) != R^3(3)",
    )

    # Batch 14 §5.5: Explicit isomorphism of N=8, j=1 tail M_{2,3} (shifted +3) with stem-33 summand M on S^14!
    assert tail_m23 is not None
    compared_to_mod = module_result is not None
    if module_result is not None:
        m_idx = (3, 4, 6, 7, 9)
        s14_l = tuple(tuple(module_result.left_matrix[i][j] for j in m_idx) for i in m_idx)
        s14_r = tuple(tuple(module_result.right_matrix[i][j] for j in m_idx) for i in m_idx)
        _require(s14_l == STEM33_M_LEFT_FIXTURE and s14_r == STEM33_M_RIGHT_FIXTURE, "Computed S^14 M disagreed with fixture")
    else:
        s14_l = STEM33_M_LEFT_FIXTURE
        s14_r = STEM33_M_RIGHT_FIXTURE

    # Map basis of tail_m23 ([y, ry, r^2 y, ra, r^2 a] with w = ra + y, rw = r^2 a + ry) -> M ([x, c, rx, rc, t]):
    # y -> c (1), ry -> rc (3), r^2 y -> t (4), w -> x (0) => ra = w + y -> x + c (0,1),
    # rw -> rx (2) => r^2 a = rw + ry -> rx + rc (2,3)!
    iso_mat = (
        (0, 0, 0, 1, 0),  # x
        (1, 0, 0, 1, 0),  # c = [c]
        (0, 0, 0, 0, 1),  # rx
        (0, 1, 0, 0, 1),  # rc
        (0, 0, 1, 0, 0),  # t
    )
    _require(_gf2_dense_rank(iso_mat) == 5, "M_{2,3} -> M isomorphism matrix not invertible")
    _require(
        _gf2_mat_mul(iso_mat, tail_m23.left_v, cols=5) == _gf2_mat_mul(s14_l, iso_mat, cols=5),
        "M_{2,3} -> M isomorphism failed left action",
    )
    _require(
        _gf2_mat_mul(iso_mat, tail_m23.right_v, cols=5) == _gf2_mat_mul(s14_r, iso_mat, cols=5),
        "M_{2,3} -> M isomorphism failed right action",
    )
    _require(
        _gf2_mat_mul(STEM33_M_Q_FIXTURE, iso_mat, cols=5) == tail_m23.q_mat,
        "M_{2,3} -> M isomorphism failed quotient compatibility",
    )
    # Check left lift w -> x, y -> [c], r^2 y -> t, and exact degree shift +3 on every basis vector!
    _require(_gf2_mat_vec(iso_mat, tail_m23.left_lift_vec) == (1, 0, 0, 0, 0), "w did not map to x=[p]")
    _require(_gf2_mat_vec(iso_mat, (1, 0, 0, 0, 0)) == (0, 1, 0, 0, 0), "y did not map to [c]")
    _require(_gf2_mat_vec(iso_mat, (0, 0, 1, 0, 0)) == (0, 0, 0, 0, 1), "r^2 y did not map to t")
    shift = 3
    for row in range(5):
        for col in range(5):
            if iso_mat[row][col]:
                _require(
                    STEM33_M_DEGREES_V[row] == tail_m23.degrees_v[col] + shift,
                    f"Isomorphism degree shift mismatch at ({row}, {col})",
                )
    _require(
        tuple(d + shift for d in tail_m23.degrees_i) == STEM33_M_DEGREES_I,
        "Quotient degree shift mismatch",
    )

    # Identify M_{2,3}^* ~= F[l, T]/(l T, l^3, T^3) with B = F[l, r]/(l^2 + lr, r^3, l r^2) via T = l + r!
    # Basis of B: [1, l, r, lr, r^2]; basis of A_23 = F[l, T]/(l T, l^3, T^3): [1, l, T, l^2, T^2].
    # Under T = l + r in B: 1->1, l->l, T->l+r, l^2=lr->lr, T^2=(l+r)^2=l^2+r^2=lr+r^2!
    # Change-of-variables matrix Phi: A_23 -> B (columns are images of [1, l, T, l^2, T^2] in [1, l, r, lr, r^2]).
    phi_alg = (
        (1, 0, 0, 0, 0),  # 1
        (0, 1, 1, 0, 0),  # l
        (0, 0, 1, 0, 0),  # r
        (0, 0, 0, 1, 1),  # lr
        (0, 0, 0, 0, 1),  # r^2
    )
    _require(_gf2_dense_rank(phi_alg) == 5, "Algebra change-of-variables Phi not invertible")
    # Multiplication by l and r=l+T on A_23 in basis [1, l, T, l^2, T^2]:
    a23_mul_l = (
        (0, 0, 0, 0, 0),  # 1
        (1, 0, 0, 0, 0),  # l*1 = l
        (0, 0, 0, 0, 0),  # T
        (0, 1, 0, 0, 0),  # l*l = l^2
        (0, 0, 0, 0, 0),  # T^2
    )
    a23_mul_t = (
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),  # T*1 = T
        (0, 0, 0, 0, 0),
        (0, 0, 1, 0, 0),  # T*T = T^2
    )
    a23_mul_r = _gf2_mat_add(a23_mul_l, a23_mul_t)
    # Multiplication by l and r on B in basis [1, l, r, lr, r^2] (using l^2=lr, l^3=lr^2=0, r^3=0):
    b_mul_l = (
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),  # l*1 = l
        (0, 0, 0, 0, 0),
        (0, 1, 1, 0, 0),  # l*l = lr, l*r = lr
        (0, 0, 0, 0, 0),
    )
    b_mul_r = (
        (0, 0, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (1, 0, 0, 0, 0),  # r*1 = r
        (0, 1, 0, 0, 0),  # r*l = lr
        (0, 0, 1, 0, 0),  # r*r = r^2
    )
    _require(
        _gf2_mat_mul(phi_alg, a23_mul_l, cols=5) == _gf2_mat_mul(b_mul_l, phi_alg, cols=5)
        and _gf2_mat_mul(phi_alg, a23_mul_r, cols=5) == _gf2_mat_mul(b_mul_r, phi_alg, cols=5),
        "Algebra isomorphism F[l,T]/(lT, l^3, T^3) ~= F[l,r]/(l^2+lr, r^3, lr^2) failed",
    )

    return (
        tuple(witnesses),
        S8_CONTROL_PRIM_LY_RY,
        S15_CONTROL_PRIM_R3_V8,
        shift,
        True,
        compared_to_mod,
    )


def verify_s14_flags_full(*, module_result: S14ModuleResult | None = None) -> S14FlagsResult:
    """Run all Batch 14 §§3–5 finite algebraic flag/normal-form checks and three-sphere Hopf submodules."""
    j12 = verify_j1_j2_exhaustive_extensions()
    j123 = verify_j1_j2_j3_socle_orbits()
    spheres, s8_ctrl, s15_ctrl, shift, dual_iso_ok, compared_mod = verify_three_sphere_hopf_submodules(
        module_result=module_result
    )
    return S14FlagsResult(
        j1_j2_exhaustive=j12,
        j1_j2_j3_orbits=j123,
        sphere_witnesses=spheres,
        s8_control_ly_ry=s8_ctrl,
        s15_control_r3_v8=s15_ctrl,
        m23_to_s14_iso_shift=shift,
        m23_dual_algebra_iso_checked=dual_iso_ok,
        compared_to_computed_module=compared_mod,
    )


def format_s14_flags_report(flags: S14FlagsResult) -> str:
    """Format deterministic Batch 14 §§3–5 flag criterion, normal form, three-sphere witnesses, and M_{2,3} ~= M(+3)."""
    j12 = flags.j1_j2_exhaustive
    j123 = flags.j1_j2_j3_orbits
    lines = [
        "Verified Batch 14 right-section flag criterion, left-split normal form, and three-sphere Hopf submodules:",
        f"  Section 4.1 J_1 (+) J_2 exhaustive check: {j12.total_pairs} (beta, gamma) pairs, "
        f"{j12.sections_per_pair} linear sections each, histogram (left, right, common): {dict(j12.histogram)}",
        f"  Section 4.2 J_1 (+) J_2 (+) J_3 socle orbits (beta = 0): {j123.total_matrices} matrices, "
        f"{j123.automorphism_group_size}x{j123.automorphism_group_size} flag auts, {j123.orbit_count} orbits "
        f"(1 partial perm each, sizes={dict(j123.orbit_size_histogram)}), "
        f"strict right-split={j123.strict_matrix_count} matrices in {j123.strict_orbit_count} orbits",
        "    Matched blocks M_{d,e} (1<=d,e<=3) dual/socle/section checks (d, e, right_split, common_split): "
        f"{list(j123.matched_blocks_checked)}",
        "  Section 5 Hopf submodules on S^4, S^8, S^16 (25 rows, D_+ D_- = 0 checked on every incoming column):",
    ]
    for sw in flags.sphere_witnesses:
        lines.extend(
            [
                f"    S^{sw.n} (m={sw.m}, s={sw.stem}, D={sw.length_d}): "
                f"A_{sw.n}={sorted(sw.a_chain)}, Y_{sw.n}={sorted(sw.y_chain)}, v_{sw.n}={sorted(sw.v_chain)}",
                "      Homology rows (dims, ranks, dim_E2, augmented):",
            ]
        )
        for key in sorted(sw.source_rows) + sorted(sw.target_rows):
            row = sw.source_rows[key] if key in sw.source_rows else sw.target_rows[key]
            lines.append(
                f"        {key}: dims=({row.source_dim}, {row.middle_dim}, {row.target_dim}) "
                f"ranks=({row.rank_in}, {row.rank_out}) dim_E2={row.dim_e2} "
                f"augmented={list(row.augmented_ranks)}"
            )
            if key in sw.selected_cycles:
                for (lbl, cyc), det in zip(sw.selected_cycles[key], sw.separating_detectors[key]):
                    lines.append(
                        f"          cycle {lbl} ({len(cyc)} terms): {sorted(cyc)} | "
                        f"detector ({len(det)} terms): {sorted(det)}"
                    )
        lines.extend(
            [
                f"      Z in C_{2 * sw.n - 1}({sw.m + 1},{sw.length_d}) with dZ = R^{sw.length_d} v_{sw.n} "
                f"({len(sw.primitive_z)} terms): {sorted(sw.primitive_z)}",
                f"      S_{sw.n} Z in C_{sw.n}({sw.stem + 1},{sw.length_d + 1}) with d(S_{sw.n} Z) = R^{sw.length_d} A_{sw.n} "
                f"({len(sw.primitive_sn_z)} terms): {sorted(sw.primitive_sn_z)}",
                f"      L S_{sw.n} Z in C_{sw.n - 1}({sw.stem + 1},{sw.length_d + 2}) with d(L S_{sw.n} Z) = R^{sw.length_d} Y_{sw.n} "
                f"({len(sw.primitive_lsn_z)} terms): {sorted(sw.primitive_lsn_z)}",
                f"      D(Y_{sw.n}) in C_{sw.n}({sw.stem + 1},3) with d(D(Y_{sw.n})) = L Y_{sw.n} + R Y_{sw.n} "
                f"({len(sw.primitive_ly_plus_ry)} terms): {sorted(sw.primitive_ly_plus_ry)}",
                f"      Primitive for Theta_{sw.n + 1}(R^{sw.length_d - 1} v_{sw.n}) + R^{sw.length_d - 1} Y_{sw.n} "
                f"in C_{sw.n}({sw.stem + 1},{sw.length_d + 1}) ({len(sw.primitive_theta_plus_ry)} terms): "
                f"{sorted(sw.primitive_theta_plus_ry)}",
                f"      Full W (dim {len(sw.full_degrees_v)}, degs={list(sw.full_degrees_v)}, "
                f"I degs={list(sw.full_degrees_i)}): beta={list(sw.full_invariants.beta_matrix)}, "
                f"gamma={list(sw.full_invariants.gamma_matrix)}, "
                f"flag_checks={list(sw.full_flag_result.per_d_checks)}, "
                f"right_section={sw.full_flag_result.right_section_exists}, "
                f"graded={sw.full_sections_graded}, ungraded={sw.full_sections_ungraded}",
                f"      Full W matrices: l_W={[list(r) for r in sw.full_left_v]}, "
                f"r_W={[list(r) for r in sw.full_right_v]}, q_W={[list(r) for r in sw.full_q_mat]}",
            ]
        )
        if sw.tails:
            lines.append(f"      Proper tails ({len(sw.tails)}):")
            for tw in sw.tails:
                lines.extend(
                    [
                        f"        Tail j={tw.j} -> M_{{{tw.d},{tw.e}}} (degs={list(tw.degrees_v)}, "
                        f"I degs={list(tw.degrees_i)}): left_lift={list(tw.left_lift_vec)}, "
                        f"right_lift={list(tw.right_lift_vec)}, "
                        f"beta={list(tw.invariants.beta_matrix)}, gamma={list(tw.invariants.gamma_matrix)}, "
                        f"strict={tw.flag_result.strict_gamma_flag}, "
                        f"matching={list(tw.normal_form.matched_pairs)}, "
                        f"rho={list(tw.normal_form.ranks_rho)}, "
                        f"P={[list(r) for r in tw.normal_form.p_mat]}, Q={[list(r) for r in tw.normal_form.q_mat]}, "
                        f"graded={tw.sections_graded}, ungraded={tw.sections_ungraded}",
                    ]
                )
        else:
            lines.append("      Proper tails (0): none for D=1")

    lines.extend(
        [
            f"  Section 5.2 independent controls: S^8 d({sorted(flags.s8_control_ly_ry)}) = LY_8 + RY_8; "
            f"S^15 d({sorted(flags.s15_control_r3_v8)}) = R^3(3)",
            f"  Section 5.5 explicit algebraic isomorphism: S^8 tail j=1 (M_{{2,3}}) shifted by +{flags.m23_to_s14_iso_shift} "
            f"is isomorphic to stem-33 summand M on S^14 (w->x=[p], y->[c], r^2 y->t); "
            f"M_{{2,3}}^* ~= F[l,T]/(lT, l^3, T^3) ~= F[l,r]/(l^2+lr, r^3, lr^2) via T=l+r "
            f"(checked={flags.m23_dual_algebra_iso_checked})",
        ]
    )
    return "\n".join(lines)


def run_s14_expensive_modes(
    *,
    verify_products: bool = False,
    verify_module: bool = False,
    verify_extensions: bool = False,
    verify_flags: bool = False,
    products_fn=None,
    module_fn=None,
    extensions_fn=None,
    flags_fn=None,
) -> tuple[
    S14ProductsResult | None,
    S14ModuleResult | None,
    S14ExtensionsResult | None,
    S14FlagsResult | None,
]:
    """Coordinate expensive filtration-8 runs so C_14(33, 8) is solved at most once; standalone --verify-flags skips it."""
    mod_runner = verify_s14_module_full if module_fn is None else module_fn
    prod_runner = verify_s14_products_full if products_fn is None else products_fn
    ext_runner = verify_s14_extensions_full if extensions_fn is None else extensions_fn
    flg_runner = verify_s14_flags_full if flags_fn is None else flags_fn

    module_result: S14ModuleResult | None = None
    if verify_module or verify_extensions:
        module_result = mod_runner()

    products: S14ProductsResult | None = None
    if verify_products:
        if module_result is not None:
            products = prod_runner(
                shared_row8=module_result.rows[(14, 33, 8)],
                shared_direct=module_result.direct_products,
            )
        else:
            products = prod_runner()

    extensions: S14ExtensionsResult | None = None
    if verify_extensions:
        extensions = ext_runner(module_result=module_result)

    flags: S14FlagsResult | None = None
    if verify_flags:
        flags = flg_runner(module_result=module_result)

    return products, module_result, extensions, flags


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
    parser.add_argument(
        "--print-lifting-witnesses",
        action="store_true",
        help="deterministically regenerate and print the S^15 h_0-lifting obstruction primitives and functional supports",
    )
    parser.add_argument(
        "--verify-products",
        action="store_true",
        help="compute full sparse filtration 6..8 groups, derivation/homotopy checks, and product witnesses for [p]",
    )
    parser.add_argument(
        "--verify-module",
        action="store_true",
        help="recover full filtration 4..8 bases and duals on S^14, simultaneous F_2[l,r]-module, and Hopf section obstruction",
    )
    parser.add_argument(
        "--verify-extensions",
        action="store_true",
        help="verify Batch 13 left-lowering proofs, extension classification, four realizations, stem-33 section counts, and S^15 check",
    )
    parser.add_argument(
        "--verify-flags",
        action="store_true",
        help="verify Batch 14 right-section flag criterion, left-split normal form, three-sphere Hopf submodules, and M_{2,3} ~= M(+3)",
    )
    args = parser.parse_args(argv)
    if (
        args.directory is None
        and not args.print_witnesses
        and not args.print_lifting_witnesses
        and not args.verify_products
        and not args.verify_module
        and not args.verify_extensions
        and not args.verify_flags
    ):
        parser.error(
            "directory is required unless --print-witnesses, "
            "--print-lifting-witnesses, --verify-products, --verify-module, "
            "--verify-extensions, or --verify-flags is given"
        )

    products, module_result, extensions, flags = run_s14_expensive_modes(
        verify_products=args.verify_products,
        verify_module=args.verify_module,
        verify_extensions=args.verify_extensions,
        verify_flags=args.verify_flags,
    )

    if args.directory is None:
        if args.print_witnesses or args.print_lifting_witnesses:
            stem33 = verify_stem33_doubling()
            if args.print_witnesses:
                print(format_stem33_witnesses(stem33))
            if args.print_lifting_witnesses:
                lifting = verify_s15_lifting_obstruction(stem33=stem33)
                print(format_s15_lifting_witnesses(lifting))
        if products is not None:
            print(format_s14_products_report(products))
        if args.verify_module and module_result is not None:
            print(format_s14_module_report(module_result))
        if extensions is not None:
            print(format_s14_extensions_report(extensions))
        if flags is not None:
            print(format_s14_flags_report(flags))
        return

    if products is None and module_result is None and extensions is None and flags is None:
        verify_derivation_identities(include_c14_33_6=False)
        verify_homotopy_J_identities()
        verify_lr_general_relations()
        verify_s14_direct_product_identities()

    stem33 = verify_stem33_doubling()
    lifting = verify_s15_lifting_obstruction(stem33=stem33)
    lambda_e2 = verify_lambda_low_filtration()
    charts = {
        r: read_chart(args.directory / f"E{r}_76.csv", digest)
        for r, digest in enumerate(CHART_BLOBS, start=2)
    }
    verify_all_charts(
        charts,
        lambda_e2,
        stem33,
        lifting,
        products=products,
        module_result=module_result,
    )
    if args.print_witnesses:
        print(format_stem33_witnesses(stem33))
    if args.print_lifting_witnesses:
        print(format_s15_lifting_witnesses(lifting))
    if products is not None:
        print(format_s14_products_report(products))
    if args.verify_module and module_result is not None:
        print(format_s14_module_report(module_result))
    if extensions is not None:
        print(format_s14_extensions_report(extensions))
    if flags is not None:
        print(format_s14_flags_report(flags))
    print("Verified chart inputs for:")
    print("  pi_43(S^10) at 2: Z/4 + (Z/2)^3")
    print("  pi_44(S^11) at 2: Z/8 + (Z/2)^4")
    print("  pi_44(S^10) at 2: Z/8 + (Z/2)^3")
    print("  pi_48(S^15) at 2: Z/8 + Z/4 + (Z/2)^4")
    print("  pi_49(S^16) at 2: Z/8 + Z/8 + Z/4 + (Z/2)^5 (order 2^13)")
    print("The extension proof is in docs/research/unstable_sphere_groups_at_two.md.")


if __name__ == "__main__":
    main()
