"""Evaluate Lie-boundary polynomials on factored ordered cut probes."""

from collections.abc import Iterator, Sequence
from operator import index

import numpy as np

from .sphere_cuts import CutSet, CutWord, cut_face_preimages

__all__ = ["LieBoundaryProbes"]

FactoredProbe = tuple[tuple[CutSet, ...], ...]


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
        degree = index(degree)
        if not probes or not probes[0] or degree < 0:
            raise ValueError("supply nonempty probes in a nonnegative degree")
        self.weight = len(probes[0])
        if any(len(probe) != self.weight or not all(probe) for probe in probes):
            raise ValueError("probes must have equal positive weight and nonempty factors")
        target_cuts = {cuts for probe in probes for choices in probe for cuts in choices}
        if any(cuts != tuple(sorted(set(cuts))) or any(c < 1 or c > degree for c in cuts)
               for cuts in target_cuts):
            raise ValueError("cut sets must be increasing with entries in 1, ..., degree")
        self.source_degree = degree + 1

        alphabet: dict[CutSet, int] = {}
        max_terms = 2 * max(len(choices) for probe in probes for choices in probe)
        indices = np.zeros(
            (max_terms, len(probes), self.source_degree + 1, self.weight), dtype=np.int32,
        )
        for i, probe in enumerate(probes):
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
        return cls([tuple((cuts,) for cuts in word) for word in words], degree)

    def evaluate(self, assignments: Iterator, modulus: int) -> tuple[int, ...]:
        """Use one assignment per word position, in position order.

        The entries of each assignment follow alphabet order. The interval
        recurrence retains one diagonal of the left-commutator expansion.
        """
        modulus = index(modulus)
        if not 2 <= modulus <= 128:
            raise ValueError("modulus must lie in 2, ..., 128")
        previous = None
        for length in range(1, self.weight + 1):
            values = np.asarray(next(assignments))
            if values.shape != (len(self.alphabet),):
                raise ValueError("each assignment must match the source alphabet")
            if not np.issubdtype(values.dtype, np.integer):
                raise TypeError("assignment values must be integers")
            labelled = np.concatenate((np.zeros(1, dtype=np.int16),
                                       (values % modulus).astype(np.int16)))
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
        return tuple(map(int, (previous[:, :, 0] @ self._signs) % modulus))

    def random_row(self, rng: np.random.Generator, modulus: int) -> tuple[int, ...]:
        """Generate one valid linear constraint by random evaluation."""
        assignments = (
            rng.integers(modulus, size=len(self.alphabet), dtype=np.int16)
            for _ in range(self.weight)
        )
        return self.evaluate(assignments, modulus)
