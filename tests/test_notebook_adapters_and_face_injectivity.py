"""Tests for CoCalc/homology notebook adapters and verify_injective_face_map."""

from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import sympy as sp

from simplicial_tensors.notebooks import (
    cocalc_compatible_tensor_ops as cocalc,
    homology_basis_dask as hbd,
    homology_basis_with_degeneracy_check_dask as hbd_degen,
)
from simplicial_tensors.tensor_ops import face

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_FACE_SCRIPT = REPO_ROOT / "experiments" / "verify_injective_face_map.py"


def _load_verify_face_module():
    spec = importlib.util.spec_from_file_location("verify_injective_face_map", VERIFY_FACE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cocalc_symbolic_tensor_uses_shared_strict_validation():
    empty_axis = cocalc.SymbolicTensor((0, 3))
    assert empty_axis.shape == (0, 3)

    idx_typed = cocalc.SymbolicTensor((np.int64(2), sp.Integer(3)), init_type="zeros")
    assert idx_typed.shape == (2, 3)

    source = np.array([[1, 2], [3, 4]], dtype=object)
    wrapped = cocalc.SymbolicTensor((2, 2), tensor_data=source)
    source[0, 0] = 99
    assert wrapped.tensor[0, 0] == 1

    alt = cocalc.SymbolicTensor((2, 2), tensor=[[1, 2], [3, 4]])
    assert alt.tensor[1, 1] == 4

    with pytest.raises(TypeError, match="either tensor_data or tensor"):
        cocalc.SymbolicTensor((2, 2), tensor_data=source, tensor=source)
    with pytest.raises(ValueError, match="match the stated shape"):
        cocalc.SymbolicTensor((2, 3), tensor_data=source)

    for bad_shape in ((True, 2), (np.bool_(True), 2), (2.4, 3), ("2", 3)):
        with pytest.raises(TypeError):
            cocalc.SymbolicTensor(bad_shape)


def test_homology_adapters_standard_basis_tensor_and_cube_betti():
    expected = np.array([[0, 1], [0, 0]], dtype=object)
    for mod in (hbd, hbd_degen):
        from_list = mod.standard_basis_tensor([0, 1], (2, 2))
        from_tuple = mod.standard_basis_tensor((0, 1), (2, 2))
        assert from_list.dtype == object and from_tuple.dtype == object
        np.testing.assert_array_equal(from_list, expected)
        np.testing.assert_array_equal(from_tuple, expected)
        np.testing.assert_array_equal(
            mod.standard_basis_tensor((np.int64(0), sp.Integer(1)), (np.int64(2), sp.Integer(2))),
            expected,
        )

        # Out-of-range and negative coordinates.
        for bad_idx in ((-1, 0), (0, -1), (2, 0), (0, 2)):
            with pytest.raises(IndexError):
                mod.standard_basis_tensor(bad_idx, (2, 2))

        # Wrong length and nested coordinates.
        for bad_idx in ((0,), (0, 1, 0), [[0], [1]], np.zeros((1, 2), dtype=int)):
            with pytest.raises(ValueError):
                mod.standard_basis_tensor(bad_idx, (2, 2))

        # Boolean, floating, string, and unordered coordinates.
        for bad_idx in ((True, 0), (np.bool_(False), 1), (0.0, 1), ("0", 1), {0, 1}, {0: 0, 1: 1}):
            with pytest.raises(TypeError):
                mod.standard_basis_tensor(bad_idx, (2, 2))

    cube = np.arange(8, dtype=object).reshape(2, 2, 2)
    assert hbd.full_homology_verification(cube.shape, 0, tensor=cube) == 0
    assert hbd.full_homology_verification(cube.shape, 1, tensor=cube) == 1
    assert hbd_degen.compute_homology_dimension(cube.shape, 0, tensor=cube) == 0
    assert hbd_degen.compute_homology_dimension(cube.shape, 1, tensor=cube) == 1


@pytest.mark.parametrize("with_sentinel", [False, True])
def test_verify_injective_face_map_import_is_clean_in_fresh_process(tmp_path, with_sentinel):
    code = f"""
import importlib.util, logging, os
root = logging.getLogger()
if {with_sentinel!r}:
    sentinel = logging.NullHandler()
    sentinel.setLevel(logging.WARNING)
    fmt = logging.Formatter("SENTINEL:%(message)s")
    sentinel.setFormatter(fmt)
    root.setLevel(logging.ERROR)
    root.addHandler(sentinel)
    before = (root.level, list(root.handlers), sentinel.level, sentinel.formatter)
else:
    before = (root.level, list(root.handlers))

spec = importlib.util.spec_from_file_location(
    "verify_injective_face_map", {str(VERIFY_FACE_SCRIPT)!r}
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

if {with_sentinel!r}:
    after = (root.level, list(root.handlers), sentinel.level, sentinel.formatter)
else:
    after = (root.level, list(root.handlers))
assert before == after, f"root logger mutated: {{before}} != {{after}}"
assert os.listdir(".") == [], f"unexpected files created: {{os.listdir('.')}}"
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.stdout == ""
    assert proc.stderr == ""
    assert list(tmp_path.iterdir()) == []


def test_verify_injective_face_map_bijection_and_failure_modes(tmp_path):
    mod = _load_verify_face_module()

    # Exact verification on shape (3, 4, 5) deleting label 1.
    shape = (3, 4, 5)
    killed = 0
    survivor_images = {}
    for m in itertools.product(*(range(s) for s in shape)):
        unit = mod.standard_basis_tensor(m, shape)
        img = face(unit, 1)
        if 1 in m:
            assert not np.any(img)
            killed += 1
        else:
            expected_coord = tuple(c - 1 if c > 1 else c for c in m)
            expected_unit = mod.standard_basis_tensor(expected_coord, (2, 3, 4))
            np.testing.assert_array_equal(img, expected_unit)
            survivor_images[m] = expected_coord

    assert killed == 36
    assert len(survivor_images) == 24
    assert set(survivor_images.values()) == set(itertools.product(range(2), range(3), range(4)))
    assert mod.verify_face_map_injectivity(shape, 1) is True

    # All-zero substitute on nonempty surviving domain must fail (not vacuous True).
    assert (
        mod.verify_face_map_injectivity(
            shape, 1, face_fn=lambda t, i: np.zeros((2, 3, 4), dtype=int)
        )
        is False
    )

    # Missing single survivor must fail.
    def drop_one(t, i):
        if t[0, 0, 0] == 1:
            return np.zeros((2, 3, 4), dtype=int)
        return face(t, i)

    assert mod.verify_face_map_injectivity(shape, 1, face_fn=drop_one) is False

    # Duplicate image must fail.
    constant_unit = mod.standard_basis_tensor((0, 0, 0), (2, 3, 4))
    assert (
        mod.verify_face_map_injectivity(shape, 1, face_fn=lambda t, i: constant_unit)
        is False
    )

    # Genuinely empty surviving domain returns True vacuously.
    assert mod.verify_face_map_injectivity((1, 3), 0) is True

    # Bounded executable CLI run writes default log under runs/.
    proc = subprocess.run(
        [sys.executable, "-B", str(VERIFY_FACE_SCRIPT)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    default_log = (
        tmp_path
        / "experiments"
        / "results"
        / "verify_injective_face_map"
        / "runs"
        / "injectivity_verification.log"
    )
    assert default_log.exists()
    text = default_log.read_text(encoding="utf-8")
    assert "OVERALL RESULT: PASSED." in text
    assert "24 surviving coordinate units" in text
    assert proc.returncode == 0
