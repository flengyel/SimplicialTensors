"""Read a weight-125 face coefficient using the native interval tensors.

Run from the repository root with PYTHONPATH=src. Each sphere generator is
a pure tensor of nine interval indicators. Its 125-fold ordered tensor
therefore has 1,125 axes. Simultaneous face restriction and pairing against
a pure covector can both be performed one axis at a time.
"""

from itertools import combinations, pairwise
from math import prod

import numpy as np

from curtis_weight125_reduced_unit import marked_reduced_word
from simplicial_tensors.tensor_ops import face


def interval_axes(cuts, degree):
    """Nine coordinate vectors for eight cuts, or k+1 vectors for k cuts."""
    vertices = np.arange(degree + 1)
    return tuple(
        ((start <= vertices) & (vertices < stop)).astype(np.int8)
        for start, stop in pairwise((0, *cuts, degree + 1))
    )


def basis_coefficient(cuts, axes):
    """Contract ev_0 and ev_c - ev_(c-1) along the successive axes."""
    return int(axes[0][0]) * prod(
        int(axis[c]) - int(axis[c - 1])
        for c, axis in zip(cuts, axes[1:], strict=True)
    )


def check_cut_duals():
    # The last interval has a jump +1 at its start. Moving backwards, each
    # preceding interval's negative jump is at the already identified next
    # cut. Strict increase excludes it, so the contraction reads one basis
    # coordinate. Also check every diagonal and off-diagonal value below.
    for degree in range(10):
        for cut_count in range(degree + 1):
            names = list(combinations(range(1, degree + 1), cut_count))
            for name in names:
                axes = interval_axes(name, degree)
                for probe in names:
                    assert basis_coefficient(probe, axes) == int(probe == name)


def lift_through_face_one(cuts):
    # Reinsert vertex 1 into the source for the recorded degree-47 lift.
    # Only a cut at 1 admits two lifts, at 1 or 2.
    later = 2 in cuts or 3 in cuts
    return tuple(1 if c == 1 and not later else c + 1 for c in cuts)


def nondegenerate_product(factors):
    """Check that the interval product survives normalization on cut words."""
    if any(not axis.any() for factor in factors for axis in factor):
        return False
    # A common repeated adjacent pair in every axis gives a degeneracy.
    changes = np.zeros(len(factors[0][0]) - 1, dtype=bool)
    for factor in factors:
        for axis in factor:
            changes |= axis[:-1] != axis[1:]
    return bool(changes.all())


def verify():
    check_cut_duals()
    target = marked_reduced_word()
    names = tuple(dict.fromkeys(target))
    assert len(target) == 125 and len(names) == 35
    slots = tuple(names.index(cuts) for cuts in target)
    lifted = [interval_axes(lift_through_face_one(cuts), 47) for cuts in names]

    measured = []
    nondegenerate_faces = []
    for i in range(48):
        restricted = [tuple(face(axis, i) for axis in factor) for factor in lifted]
        if nondegenerate_product(restricted):
            nondegenerate_faces.append(i)
        local = [basis_coefficient(cuts, axes)
                 for cuts, axes in zip(names, restricted, strict=True)]
        if i == 1:
            # Also distinguish all 35 names from every other at the decisive face.
            for name, axes in zip(names, restricted, strict=True):
                assert all(basis_coefficient(cuts, axes) == int(cuts == name)
                           for cuts in names)
        value = (-1)**i * prod(local[slot] for slot in slots)
        if value:
            measured.append((i, value))

    assert nondegenerate_faces == [1, 3, 4, 6, 8, 10, 11, 23, 31, 34, 38]
    assert measured == [(1, -1)]
    print("Native tensor faces surviving normalization:", nondegenerate_faces)
    print("Signed faces pairing nontrivially with the 125-slot word:", measured)


if __name__ == "__main__":
    verify()
