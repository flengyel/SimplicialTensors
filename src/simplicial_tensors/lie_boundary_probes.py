"""Evaluate Lie-boundary polynomials on factored ordered cut probes."""

from collections.abc import Iterable, Sequence

import numpy as np

from .sphere_cuts import (
    CutSet,
    CutWord,
    _exact_int,
    _ordered_iterable,
    _validate_cuts,
    cut_face_preimages,
)

__all__ = ["LieBoundaryProbes"]

FactoredProbe = tuple[tuple[CutSet, ...], ...]


def _reduce_assignment_row(raw_row: object, expected_length: int, modulus: int) -> np.ndarray:
    if np.ma.isMaskedArray(raw_row):
        if np.ma.is_masked(raw_row):
            raise ValueError("assignment rows must not contain masked or missing values")
        raw_row = np.asarray(raw_row)
    if isinstance(raw_row, np.ndarray):
        if raw_row.shape != (expected_length,):
            raise ValueError("each assignment must match the source alphabet")
        if raw_row.dtype.kind == "b" or raw_row.dtype.kind not in "iuO":
            raise TypeError("assignment values must be integers")
        if raw_row.dtype.kind == "i":
            return (raw_row.astype(np.int64, copy=False) % modulus).astype(np.int16)
        if raw_row.dtype.kind == "u":
            return (raw_row.astype(np.uint64, copy=False) % np.uint64(modulus)).astype(np.int16)
        entries = raw_row.tolist()
    else:
        entries = list(_ordered_iterable(raw_row, "assignment row"))
    if any(isinstance(item, (list, tuple, np.ndarray)) for item in entries):
        raise ValueError("each assignment must be a one-dimensional row matching the source alphabet")
    if len(entries) != expected_length:
        raise ValueError("each assignment must match the source alphabet")
    reduced = [_exact_int(item, "assignment value") % modulus for item in entries]
    return np.array(reduced, dtype=np.int16)


class LieBoundaryProbes:
    """Pack ordered products of sums of coordinate functionals.

    An evaluation gives one value per factored probe. In its polynomial,
    the coefficient of a source word is the probe's value on the
    alternating face of the word's left-nested bracket. Variables are
    indexed by both source cut set and word position. A normalized
    functional must vanish on degenerate words, possibly after taking
    a linear combination of the supplied products.
    """

    def __init__(self, probes: Sequence[FactoredProbe], degree: int):
        q = _exact_int(degree, "degree")
        raw_probes = tuple(_ordered_iterable(probes, "probes"))
        if q < 0 or not raw_probes:
            raise ValueError("supply nonempty probes in a nonnegative degree")
        structured_probes = tuple(
            tuple(
                tuple(_ordered_iterable(choices, "probe choices"))
                for choices in _ordered_iterable(probe, "probe")
            )
            for probe in raw_probes
        )
        if not structured_probes[0]:
            raise ValueError("supply nonempty probes in a nonnegative degree")
        self.weight = len(structured_probes[0])
        if any(len(probe) != self.weight or not all(probe) for probe in structured_probes):
            raise ValueError("probes must have equal positive weight and nonempty factors")
        validated_probes = tuple(
            tuple(
                tuple(_validate_cuts(cuts, q) for cuts in choices)
                for choices in probe
            )
            for probe in structured_probes
        )
        self.source_degree = q + 1

        alphabet: dict[CutSet, int] = {}
        max_terms = 2 * max(len(choices) for probe in validated_probes for choices in probe)
        indices = np.zeros(
            (max_terms, len(validated_probes), self.source_degree + 1, self.weight), dtype=np.int32,
        )
        for i, probe in enumerate(validated_probes):
            for face in range(self.source_degree + 1):
                for j, choices in enumerate(probe):
                    sources = (source for cuts in choices
                               for source in cut_face_preimages(cuts, self.source_degree, face))
                    for k, source in enumerate(sources):
                        indices[k, i, face, j] = alphabet.setdefault(source, len(alphabet) + 1)
        # Omit unused preimage slots. Index 0 represents an absent term.
        self._indices = tuple(slot for slot in indices if np.any(slot))
        self.alphabet = tuple(alphabet)
        self._signs = np.array([(-1)**face for face in range(self.source_degree + 1)])

    @classmethod
    def from_words(cls, words: Sequence[CutWord], degree: int) -> "LieBoundaryProbes":
        """Use a single ordered monomial as each probe."""
        _ordered_iterable(words, "words")
        factored: list[FactoredProbe] = []
        for word in words:
            _ordered_iterable(word, "word")
            factored.append(tuple((cuts,) for cuts in word))
        return cls(factored, degree)

    def evaluate(self, assignments: Iterable, modulus: int) -> tuple[int, ...]:
        """Use one assignment per word position, in position order.

        The entries of each assignment follow alphabet order. The interval
        recurrence retains one diagonal of the left-commutator expansion.
        """
        modulus = _exact_int(modulus, "modulus")
        if not 2 <= modulus <= 128:
            raise ValueError("modulus must lie in 2, ..., 128")
        iterator = iter(_ordered_iterable(assignments, "assignments"))
        previous: np.ndarray | None = None
        for length in range(1, self.weight + 1):
            try:
                raw_row = next(iterator)
            except StopIteration as exc:
                raise ValueError(
                    f"expected {self.weight} assignment rows, received {length - 1}"
                ) from exc
            reduced = _reduce_assignment_row(raw_row, len(self.alphabet), modulus)
            labelled = np.concatenate((np.zeros(1, dtype=np.int16), reduced))
            totals = labelled[self._indices[0]]
            for slot in self._indices[1:]:
                totals += labelled[slot]
                totals %= modulus

            if previous is None:
                previous = totals
                continue
            count = self.weight - length + 1
            end = totals[:, :, length - 1:]
            start = totals[:, :, :count]
            previous = (end * previous[:, :, :-1] - start * previous[:, :, 1:]) % modulus
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise ValueError(f"expected exactly {self.weight} assignment rows, received extra input")
        if previous is None:
            raise RuntimeError("probes must have positive weight")
        return tuple(map(int, (previous[:, :, 0] @ self._signs) % modulus))

    def random_row(self, rng: np.random.Generator, modulus: int) -> tuple[int, ...]:
        """Generate one valid linear constraint by random evaluation."""
        modulus = _exact_int(modulus, "modulus")
        if not 2 <= modulus <= 128:
            raise ValueError("modulus must lie in 2, ..., 128")
        assignments = (
            rng.integers(modulus, size=len(self.alphabet), dtype=np.int16)
            for _ in range(self.weight)
        )
        return self.evaluate(assignments, modulus)
