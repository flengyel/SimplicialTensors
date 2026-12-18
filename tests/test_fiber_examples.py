"""Regression tests for torsion and occupancy-profile tensor homology."""

import sympy as sp

from experiments.integral_tensor_homology.fiber_experiments import (
    counting_table,
    occupancy_profile_map,
    summarize,
)
from simplicial_tensors.fiber_compression import finite_fiber_tensor
from simplicial_tensors.integral_tensor_complex import integral_generated_complex


def invariants(t):
    c = integral_generated_complex(t)
    h = c.homology()
    assert c.verify() and all(x.verify() for x in h)
    return c, tuple((x.free_rank, x.torsion) for x in h)


def test_reverse_permutation_has_incidence_torsion_but_relation_free_class():
    p, hp = invariants(finite_fiber_tensor((2, 1, 0), 3))
    t, ht = invariants(finite_fiber_tensor((2, 1, 0), 3, relation=True))
    assert hp == ((0, ()), (0, (2,)), (0, ()))
    assert ht == ((0, ()), (1, ()), (0, ()))
    c = p.base_change(2)
    assert c.verify()
    assert c.abstract_homology == (0, 1, 1)
    assert c.fresh_homology == (0, 1, 0)


def test_four_cycle_relation_has_integral_first_homology_torsion():
    c, h = invariants(finite_fiber_tensor((1, 2, 3, 0), 4, relation=True))
    assert c.dimensions == (0, 2, 3, 1)
    assert h == ((0, ()), (0, (2,)), (0, ()), (0, ()))
    assert c.differentials[2] == sp.Matrix([[2, 0, 1], [0, 0, 1]])
    assert c.differentials[3] == sp.Matrix([[0], [1], [0]])


def test_occupancy_profile_relation_has_second_homology_class():
    f = occupancy_profile_map(4, 3)
    assert f["profiles"] == ((0, 2, 1, 0), (1, 0, 2, 0), (1, 1, 0, 1))
    assert f["counts"] == (36, 18, 24)
    assert len(f["functions"]) == 78
    c, h = invariants(finite_fiber_tensor(f["labels"], 3, relation=True))
    assert c.dimensions == (3, 2, 1)
    assert h == ((1, ()), (0, ()), (1, ()))
    top = {i: int(c.lifts[2][j, 0]) for j, i in enumerate(c.ambient_labels[2]) if c.lifts[2][j, 0]}
    assert top == {(2, 0, 1): 1, (2, 1, 0): 1}
    report = summarize(finite_fiber_tensor(f["labels"], 3, relation=True))
    assert report["independent_normal_forms_agree"]


def test_nonnegative_counting_tables_realize_selected_cyclic_groups():
    for m in (1, 2, 3, 4, 5, 7, 11, 23):
        c, h = invariants(counting_table(m))
        assert c.dimensions == (1, 2, 1)
        assert c.differentials[1] == sp.Matrix([[0, 1]])
        assert c.differentials[2] == sp.Matrix([[m], [0]])
        assert h == ((0, ()), (0, () if m == 1 else (m,)), (0, ()))
        z = sp.Matrix([[1], [0]])
        relations, bounds = c.homology()[1].boundary_witness(m * z)
        assert c.relations[1] * relations + c.differentials[2] * bounds == m * z
