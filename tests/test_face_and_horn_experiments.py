"""Tests for face basis bijection and horn constraint verification experiments."""

from __future__ import annotations

import importlib
import itertools
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from simplicial_tensors.tensor_ops import face

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_MODULES = (
    "experiments.verify_injective_face_map",
    "experiments.homotopy_constraint_verification",
    "experiments.homotopy_constraint_verification_with_independence_test",
)


@pytest.mark.parametrize("module_name", EXPERIMENT_MODULES)
def test_face_and_horn_experiments_import_silently_without_dask(tmp_path, module_name):
    code = f"""
import importlib, logging, os
root = logging.getLogger()
before = (root.level, list(root.handlers))
mod = importlib.import_module({module_name!r})
after = (root.level, list(root.handlers))
assert before == after
assert os.listdir(".") == []
assert callable(mod.main)
"""
    env = {"PYTHONPATH": str(REPO_ROOT)}
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.stdout == ""
    assert proc.stderr == ""
    assert list(tmp_path.iterdir()) == []


def test_face_bijection_validation_and_negative_controls():
    mod = importlib.import_module("experiments.verify_injective_face_map")
    indep = importlib.import_module(
        "experiments.homotopy_constraint_verification_with_independence_test"
    )

    for bad_shape in ((), (0, 3), (3, 0), (-1, 3), (True, 2), (2.5, 3), ("2", 3), {2, 3}, {0: 2}):
        with pytest.raises(ValueError):
            mod.verify_face_map_coordinate_bijection(bad_shape, 0)
        with pytest.raises(ValueError):
            indep.verify_face_map_coordinate_bijection(bad_shape, 0)

    for bad_idx in (-1, 2, True, False, 1.0, "0"):
        with pytest.raises(ValueError):
            mod.verify_face_map_coordinate_bijection((2, 3), bad_idx)
        with pytest.raises(ValueError):
            indep.test_face_map_linear_independence((2, 3), bad_idx)

    # Positive controls: (3, 4, 5) with i=1 (36 killed, 24 survivors) and empty (1, 3) with i=0.
    assert mod.verify_face_map_coordinate_bijection((3, 4, 5), 1) is True
    assert mod.verify_face_map_injectivity((3, 4, 5), 1) is True
    assert mod.verify_face_map_coordinate_bijection((1, 3), 0) is True
    assert indep.test_face_map_linear_independence((3, 4, 5), 1) is True
    assert indep.test_face_map_linear_independence((1, 3), 0) is True

    # 1. Dropped survivor.
    def drop_survivor(unit, i):
        if unit[1, 1] == 1:
            return np.zeros((1, 2), dtype=int)
        return face(unit, i)

    # 2. Collision.
    const_unit = np.array([[1, 0]], dtype=int)

    def collide(unit, i):
        if unit[1, 1] == 1 or unit[1, 2] == 1:
            return const_unit.copy()
        return np.zeros((1, 2), dtype=int)

    # 3. All-zero substitute on nonempty surviving domain.
    def zero_sub(unit, i):
        return np.zeros((1, 2), dtype=int)

    # 4. Wrong permutation of target units (swaps the two survivors on (2, 3), i=0).
    def swap_targets(unit, i):
        img = face(unit, i)
        return img[:, ::-1]

    # 5. Review witness: distinct nonzero but linearly dependent images (1, 0) and (2, 0).
    def dependent_pair(unit, i):
        return np.array([[unit[1, 1] + 2 * unit[1, 2], 0]], dtype=int)

    for bad_op in (drop_survivor, collide, zero_sub, swap_targets, dependent_pair):
        assert mod.verify_face_map_coordinate_bijection((2, 3), 0, face_fn=bad_op) is False
        assert mod.verify_face_map_injectivity((2, 3), 0, face_fn=bad_op) is False
        assert indep.test_face_map_linear_independence((2, 3), 0, face_fn=bad_op) is False

    # Forced negative control via CLI main() returns nonzero exit code 1.
    assert mod.main(["--log-file", "/tmp/simplicial-neg-vf.log"], face_fn=lambda t, i: np.zeros(tuple(s - 1 for s in t.shape), dtype=int)) == 1
    Path("/tmp/simplicial-neg-vf.log").unlink(missing_ok=True)


def test_constraint_scripts_validation_core_cases_and_negative_cli():
    c1 = importlib.import_module("experiments.homotopy_constraint_verification")
    c2 = importlib.import_module(
        "experiments.homotopy_constraint_verification_with_independence_test"
    )

    for mod in (c1, c2):
        # Required review/Batch 3 rejection: verify_constraints((2, 3), 2).
        with pytest.raises(ValueError, match="horn_j"):
            mod.verify_constraints((2, 3), 2)
        for bad_j in (-1, 3, True, False, 0.0, "0"):
            with pytest.raises(ValueError):
                mod.verify_constraints((2, 3), bad_j)
        for bad_shape in ((), (0, 3), (-2, 3), (True, 2), (2.5, 3), ("2", 3), {2, 3}):
            with pytest.raises(ValueError):
                mod.verify_constraints(bad_shape, 0)

        # Degree-zero (empty included-face family) and k < n run without Dask.
        assert mod.verify_constraints((1, 3), 0) is True
        for h in range(4):
            assert mod.verify_constraints((4, 4), h) is True

        # Forced negative control fails CLI with nonzero exit status 1.
        rc = mod.main(
            [],
            shapes=[(1, 3)],
            missing_indices_fn=lambda shape, horn_j: set(),
        )
        assert rc == 1


def test_verify_injective_face_map_file_and_module_cli_from_root(tmp_path):
    log1 = tmp_path / "file_run.log"
    log2 = tmp_path / "mod_run.log"
    for cmd, log_path in (
        ([sys.executable, "experiments/verify_injective_face_map.py", "--log-file", str(log1)], log1),
        ([sys.executable, "-m", "experiments.verify_injective_face_map", "--log-file", str(log2)], log2),
    ):
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0
        assert "OVERALL RESULT: PASSED." in (proc.stdout + proc.stderr)
        assert log_path.exists()
        assert "OVERALL RESULT: PASSED." in log_path.read_text(encoding="utf-8")


def test_horn_constraint_scripts_exact_sets_and_cli_with_dask():
    dask = pytest.importorskip("dask")
    c1 = importlib.import_module("experiments.homotopy_constraint_verification")
    c2 = importlib.import_module(
        "experiments.homotopy_constraint_verification_with_independence_test"
    )
    from simplicial_tensors.notebooks.horn_map_reduce import compute_missing_indices_dask

    with dask.config.set(scheduler="synchronous"):
        # The two (2, 2) horns miss different 3-element coordinate sets.
        h0 = compute_missing_indices_dask((2, 2), 0)
        h1 = compute_missing_indices_dask((2, 2), 1)
        assert len(h0) == 3 and len(h1) == 3 and h0 != h1
        assert h0 == {(0, 1), (1, 0), (1, 1)}
        assert h1 == {(0, 0), (0, 1), (1, 0)}

        for shape in ((2, 2), (3, 4, 5), (4, 4, 4), (4, 4), (1, 3)):
            degree = min(shape) - 1
            for horn_j in range(degree + 1):
                # Independent combinatorial expectation without production code.
                required = {r for r in range(degree + 1) if r != horn_j}
                expected = {
                    u
                    for u in itertools.product(*(range(a) for a in shape))
                    if required.issubset(u)
                }
                assert compute_missing_indices_dask(shape, horn_j) == expected
                assert c1.direct_annihilated_coordinates(shape, horn_j) == expected
                assert c1.verify_constraints(shape, horn_j) is True
                assert c2.verify_constraints(shape, horn_j) is True

    # Documented file and module invocations from the checkout root.
    for cmd in (
        [sys.executable, "experiments/homotopy_constraint_verification.py"],
        [sys.executable, "-m", "experiments.homotopy_constraint_verification"],
        [sys.executable, "experiments/homotopy_constraint_verification_with_independence_test.py"],
        [sys.executable, "-m", "experiments.homotopy_constraint_verification_with_independence_test"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0
