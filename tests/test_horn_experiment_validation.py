"""Invalid inputs must not count as successful horn checks."""

import builtins
import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.notebooks import horn_map_reduce as pkg_horn


def _experiment(name):
    path = Path(__file__).resolve().parents[1] / "experiments" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _oracle_missing_indices(shape, horn_j):
    if not shape:
        return set()
    dim_n = min(shape) - 1
    required = [k for k in range(dim_n + 1) if k != horn_j]
    return {
        coord
        for coord in itertools.product(*(range(s) for s in shape))
        if all(label in coord for label in required)
    }


@pytest.mark.parametrize("index", [-1, 10, True, False, np.bool_(True), 1.0, "0"])
def test_dimension_bound_does_not_hide_invalid_horn(index):
    for module in (pkg_horn, _experiment("horn_map_reduce")):
        with pytest.raises(ValueError, match="horn_j"):
            module.compute_missing_indices_dask((10, 10), index)
        with pytest.raises(ValueError, match="horn_j"):
            module.count_missing_indices((10, 10), index)


@pytest.mark.parametrize(
    "shape",
    [
        (0, 2),
        (-1, 3),
        (2.5, 3),
        (1.0, 2),
        (True, 2),
        (np.bool_(True), 2),
        ("2", 3),
        {2: "a", 3: "b"},
        {2, 3},
    ],
)
def test_horn_coordinates_reject_invalid_shapes(shape):
    for module in (pkg_horn, _experiment("horn_map_reduce")):
        with pytest.raises(ValueError, match="shape"):
            module.compute_missing_indices_dask(shape, 0)
        with pytest.raises(ValueError, match="shape"):
            module.count_missing_indices(shape, 0)


def test_horn_empty_trivial_and_large_count_cases_without_dask():
    for module in (pkg_horn, _experiment("horn_map_reduce")):
        assert module.compute_missing_indices_dask((), 0) == set()
        assert module.count_missing_indices((), 0) == 0
        assert module.compute_missing_indices_dask((1, 3), 0) == {(0, 0), (0, 1), (0, 2)}
        assert module.count_missing_indices((1, 3), 0) == 3
        assert module.compute_missing_indices_dask((10, 10), 0) == set()
        assert module.count_missing_indices((10, 10), 0) == 0
        assert module.count_missing_indices((2, 2**100 + 3), 1) == 2**100 + 4
        # Exact NumPy and SymPy integer index types are accepted.
        assert module.count_missing_indices((np.int64(2), sp.Integer(2)), np.int32(1)) == 3
        assert module.compute_missing_indices_dask((np.int64(1), sp.Integer(3)), sp.Integer(0)) == {
            (0, 0), (0, 1), (0, 2)
        }


def test_count_missing_indices_matches_independent_enumeration_1274_cases():
    cases = 0
    for k in range(1, 5):
        for shape in itertools.product(range(1, 6), repeat=k):
            dim_n = min(shape) - 1
            for horn_j in range(dim_n + 1):
                expected = len(_oracle_missing_indices(shape, horn_j))
                assert pkg_horn.count_missing_indices(shape, horn_j) == expected
                cases += 1
    assert cases == 1274


def test_missing_dask_message_and_unrelated_import_error_preservation(monkeypatch):
    real_import = builtins.__import__

    def missing_dask(name, *args, **kwargs):
        if name == "dask.bag" or name == "dask":
            raise ModuleNotFoundError("No module named 'dask'", name="dask")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_dask)
    with pytest.raises(ModuleNotFoundError, match=r"pip install.*dask\[bag\]"):
        pkg_horn.compute_missing_indices_dask((2, 2), 1)

    def unrelated_error(name, *args, **kwargs):
        if name == "dask.bag" or name == "dask":
            raise ModuleNotFoundError("No module named 'cloudpickle'", name="cloudpickle")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unrelated_error)
    with pytest.raises(ModuleNotFoundError, match="cloudpickle"):
        pkg_horn.compute_missing_indices_dask((2, 2), 1)


def test_horn_coordinate_examples():
    dask = pytest.importorskip("dask")
    exp_mod = _experiment("horn_map_reduce")
    with dask.config.set(scheduler="synchronous"):
        for module in (pkg_horn, exp_mod):
            assert module.compute_missing_indices_dask((2, 2), 1) == {
                (0, 0), (0, 1), (1, 0)
            }
            assert module.compute_missing_indices_dask((2, 2), 0) == {
                (1, 1), (0, 1), (1, 0)
            }
            assert module.compute_missing_indices_dask((4, 4, 4), 0) == {
                (1, 2, 3), (1, 3, 2), (2, 1, 3),
                (2, 3, 1), (3, 1, 2), (3, 2, 1)
            }
            # Nonsquare shape and its axis permutation preserve original axis order.
            rect = module.compute_missing_indices_dask((2, 4), 1)
            perm = module.compute_missing_indices_dask((4, 2), 1)
            assert rect == _oracle_missing_indices((2, 4), 1)
            assert perm == _oracle_missing_indices((4, 2), 1)
            assert perm == {(b, a) for a, b in rect}


@pytest.mark.parametrize("degeneracy,horn", [(-1, 0), (2, 0), (0, -1), (0, 3)])
def test_degenerate_recovery_does_not_skip_invalid_indices(degeneracy, horn):
    module = _experiment("verify_degenerate_preference")
    with pytest.raises((IndexError, ValueError)):
        module.verify_degenerate_preference(np.array([[0, 1], [0, 0]]), degeneracy, horn)
