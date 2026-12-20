"""Check an ordinary wheel installation from an isolated Python interpreter."""

import argparse
from dataclasses import replace
from fractions import Fraction
from importlib import import_module, metadata, util
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


NOTEBOOK_MODULES = (
    "cocalc_compatible_tensor_ops",
    "finite_difference_analysis",
    "finite_difference_analysis_horn_invariance",
    "homology_basis_dask",
    "homology_basis_with_degeneracy_check_dask",
    "horn_map_reduce",
)
RUNNABLE_MODULES = (
    "cocalc_compatible_tensor_ops",
    "finite_difference_analysis",
    "finite_difference_analysis_horn_invariance",
    "homology_basis_dask",
    "homology_basis_with_degeneracy_check_dask",
)
EXPECTED_PACKAGE_FILES = (
    "simplicial_tensors/__init__.py",
    "simplicial_tensors/_symbolic_validation.py",
    "simplicial_tensors/adjoint_ops.py",
    "simplicial_tensors/architecture_ops.py",
    "simplicial_tensors/chain_complex.py",
    "simplicial_tensors/chain_maps.py",
    "simplicial_tensors/cyclic_tensor_ops.py",
    "simplicial_tensors/fiber_compression.py",
    "simplicial_tensors/graph_ops.py",
    "simplicial_tensors/homology.py",
    "simplicial_tensors/hypergraph_homology.py",
    "simplicial_tensors/integer_linalg.py",
    "simplicial_tensors/integral_tensor_complex.py",
    "simplicial_tensors/introspection_ops.py",
    "simplicial_tensors/kernel_sequences.py",
    "simplicial_tensors/lie_boundary_probes.py",
    "simplicial_tensors/notebooks/__init__.py",
    "simplicial_tensors/notebooks/cocalc_compatible_tensor_ops.py",
    "simplicial_tensors/notebooks/finite_difference_analysis.py",
    "simplicial_tensors/notebooks/finite_difference_analysis_horn_invariance.py",
    "simplicial_tensors/notebooks/homology_basis_dask.py",
    "simplicial_tensors/notebooks/homology_basis_with_degeneracy_check_dask.py",
    "simplicial_tensors/notebooks/horn_map_reduce.py",
    "simplicial_tensors/rank_shifted.py",
    "simplicial_tensors/sagemath_compatible_tensor_ops.py",
    "simplicial_tensors/sphere_cuts.py",
    "simplicial_tensors/symbolic_tensor_ops.py",
    "simplicial_tensors/tensor_chain_complex.py",
    "simplicial_tensors/tensor_geometry.py",
    "simplicial_tensors/tensor_ops.py",
)
EXPECTED_CORE_DEPS = frozenset({"numpy", "sympy", "scipy"})
EXPECTED_DEV_DEPS = frozenset({"pytest", "ruff", "mypy", "bandit"})


def _req_name(requirement: str) -> str:
    head = requirement.split(";", 1)[0].strip()
    match = re.match(r"^[A-Za-z0-9_.-]+", head)
    return match.group(0).lower() if match else head.lower()


def verify_distribution_manifest(
    installed_files: set[str],
    expected_files: set[str],
) -> list[str]:
    """Verify installed package Python files match the independent expected manifest."""
    if any(name.endswith(".ipynb") for name in installed_files):
        raise RuntimeError("Notebook artifacts are present in the installed wheel.")
    installed_py = {
        name
        for name in installed_files
        if name.startswith("simplicial_tensors/") and name.endswith(".py")
    }
    missing = expected_files - installed_py
    if missing:
        raise RuntimeError(f"Wheel is missing expected modules: {sorted(missing)}")
    unexpected = installed_py - expected_files
    if unexpected:
        raise RuntimeError(f"Wheel contains unexpected modules: {sorted(unexpected)}")
    return sorted(installed_py)


def verify_distribution_metadata(distribution: metadata.Distribution) -> None:
    """Verify package name, version, Python floor, core deps, and dev extra."""
    meta = distribution.metadata
    if meta["Name"] != "SimplicialTensors":
        raise RuntimeError(f"Unexpected distribution name: {meta['Name']!r}")
    if distribution.version != "0.1.0":
        raise RuntimeError(f"Unexpected distribution version: {distribution.version!r}")
    if meta["Requires-Python"] != ">=3.10":
        raise RuntimeError(f"Unexpected Requires-Python: {meta['Requires-Python']!r}")
    requires = distribution.requires or []
    core_reqs = {_req_name(req) for req in requires if "extra ==" not in req}
    dev_reqs = {
        _req_name(req)
        for req in requires
        if 'extra == "dev"' in req or "extra == 'dev'" in req
    }
    if core_reqs != EXPECTED_CORE_DEPS:
        raise RuntimeError(f"Unexpected core dependencies: {sorted(core_reqs)}")
    if dev_reqs != EXPECTED_DEV_DEPS:
        raise RuntimeError(f"Unexpected dev extra dependencies: {sorted(dev_reqs)}")


def direct_missing_index_count(shape: tuple[int, ...], horn_j: int = 0) -> int:
    """Directly count coordinate tuples containing every retained horn label."""
    retained = set(range(min(shape))) - {horn_j}
    return sum(
        1
        for coord in itertools.product(*(range(axis) for axis in shape))
        if retained.issubset(coord)
    )


def verify_greedy_path(
    path: list[tuple[int, ...]],
    target: tuple[int, ...],
    *,
    horn_j: int = 0,
    require_lex_tie: bool = False,
) -> list[int]:
    """Certify that every step of ``path`` minimizes direct missing-index count."""
    sorted_target = tuple(sorted(target))
    start = (sorted_target[0],) * len(sorted_target)
    if not path or path[0] != start or path[-1] != sorted_target:
        raise RuntimeError(f"Path endpoints mismatch: expected {start}..{sorted_target}, got {path}")

    counts = [direct_missing_index_count(start, horn_j)]
    for current, nxt in zip(path, path[1:]):
        feasible = [
            current[:idx] + (current[idx] + 1,) + current[idx + 1 :]
            for idx in range(len(sorted_target))
            if current[idx] < sorted_target[idx]
        ]
        if nxt not in feasible:
            raise RuntimeError(
                f"Step {current} -> {nxt} is not a feasible single-coordinate increment toward {sorted_target}."
            )
        candidate_counts = {
            cand: direct_missing_index_count(cand, horn_j) for cand in feasible
        }
        min_count = min(candidate_counts.values())
        if candidate_counts[nxt] != min_count:
            best = [cand for cand, val in candidate_counts.items() if val == min_count]
            raise RuntimeError(
                f"Step {current} -> {nxt} is not greedy: count {candidate_counts[nxt]} "
                f"exceeds minimum {min_count} attainable at {best}."
            )
        if require_lex_tie:
            lex_best = min(feasible, key=lambda cand: (candidate_counts[cand], cand))
            if nxt != lex_best:
                raise RuntimeError(
                    f"Step {current} -> {nxt} violates lexicographic tie rule; expected {lex_best}."
                )
        counts.append(candidate_counts[nxt])
    return counts


def _check_lazy_exports_in_fresh_interpreter(
    prefix: Path, checkout: Path, directory: str, env: dict[str, str]
) -> None:
    """Verify the 19 lazy exports do not preload before attribute access."""
    probe = r"""
from pathlib import Path
import sys
import simplicial_tensors as pkg

prefix = Path(sys.argv[1]).resolve()
checkout = Path(sys.argv[2]).resolve()
pkg_file = Path(pkg.__file__).resolve()
assert pkg_file.is_relative_to(prefix) and not pkg_file.is_relative_to(checkout), pkg_file
assert len(pkg.__all__) == 19, len(pkg.__all__)
preloaded = [name for name in pkg.__all__ if f"simplicial_tensors.{name}" in sys.modules]
assert not preloaded, f"Lazy exports were preloaded on package import: {preloaded}"

for name in pkg.__all__:
    resolved = getattr(pkg, name)
    assert resolved.__name__ == f"simplicial_tensors.{name}"
    assert f"simplicial_tensors.{name}" in sys.modules
    resolved_path = Path(resolved.__file__).resolve()
    assert resolved_path.is_relative_to(prefix) and not resolved_path.is_relative_to(checkout), resolved_path

try:
    getattr(pkg, "nonexistent_simplicial_export")
except AttributeError:
    pass
else:
    raise RuntimeError("Unknown attribute on simplicial_tensors did not raise AttributeError.")
"""
    subprocess.run(
        [sys.executable, "-I", "-c", probe, str(prefix), str(checkout)],
        check=True,
        cwd=directory,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _expected_manifest_from_checkout(checkout: Path) -> set[str]:
    src_pkg = checkout / "src" / "simplicial_tensors"
    if not src_pkg.is_dir():
        return set(EXPECTED_PACKAGE_FILES)
    discovered = {
        str(path.relative_to(checkout / "src")).replace("\\", "/")
        for path in src_pkg.rglob("*.py")
    }
    if discovered != set(EXPECTED_PACKAGE_FILES):
        raise RuntimeError(
            "Expected wheel manifest out of sync with src/simplicial_tensors: "
            f"missing={sorted(discovered - set(EXPECTED_PACKAGE_FILES))}, "
            f"extra={sorted(set(EXPECTED_PACKAGE_FILES) - discovered)}"
        )
    return discovered


def _module_name_from_relpath(relpath: str) -> str:
    qualified = relpath[:-3].replace("/", ".")
    if qualified.endswith(".__init__"):
        return qualified[:-9]
    return qualified


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("core", "optional"),
        default="core",
        help="Requested environment mode: 'core' lacks dask & networkx; 'optional' requires both.",
    )
    args = parser.parse_args(argv)

    if not sys.flags.isolated:
        raise RuntimeError("Run this check with a fresh virtual environment's python -I.")
    checkout = Path(__file__).resolve().parents[1]
    prefix = Path(sys.prefix).resolve()

    # Check requested optional-dependency presence explicitly before importing package code.
    has_dask = util.find_spec("dask") is not None
    has_networkx = util.find_spec("networkx") is not None
    if args.mode == "core":
        if has_dask or has_networkx:
            raise RuntimeError(
                f"Core wheel environment must lack dask and networkx "
                f"(found dask={has_dask}, networkx={has_networkx})."
            )
    else:
        if not (has_dask and has_networkx):
            raise RuntimeError(
                f"Optional wheel environment must include both dask and networkx "
                f"(found dask={has_dask}, networkx={has_networkx})."
            )

    distribution = metadata.distribution("SimplicialTensors")
    verify_distribution_metadata(distribution)

    files = {str(path).replace("\\", "/") for path in distribution.files or ()}
    expected_manifest = _expected_manifest_from_checkout(checkout)
    package_sources = verify_distribution_manifest(files, expected_manifest)

    # Negative control: omitting any expected file must be detected.
    sample_removed = next(iter(sorted(expected_manifest)))
    try:
        verify_distribution_manifest(files - {sample_removed}, expected_manifest)
    except RuntimeError as exc:
        if sample_removed not in str(exc):
            raise RuntimeError(
                f"Negative control missed omitted path {sample_removed}: {exc}"
            ) from exc
    else:
        raise RuntimeError("Negative control failed to detect missing expected file.")

    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)

    # Check laziness of the 19 exports in a fresh isolated interpreter BEFORE importing all 30 modules.
    with tempfile.TemporaryDirectory(prefix="simplicial-wheel-lazy-") as lazy_dir:
        _check_lazy_exports_in_fresh_interpreter(prefix, checkout, lazy_dir, environment)

    # Import EVERY installed module and verify both spec origin and loaded __file__.
    for relpath in package_sources:
        qualified = _module_name_from_relpath(relpath)
        spec = util.find_spec(qualified)
        if spec is None or spec.origin is None:
            raise RuntimeError(f"Installed module cannot be found: {qualified}")
        origin = Path(spec.origin).resolve()
        if not origin.is_relative_to(prefix) or origin.is_relative_to(checkout):
            raise RuntimeError(f"Module spec resolved outside the wheel environment: {origin}")
        imported = import_module(qualified)
        loaded_file = getattr(imported, "__file__", None)
        if loaded_file is None:
            raise RuntimeError(f"Imported module has no __file__: {qualified}")
        loaded_path = Path(loaded_file).resolve()
        if not loaded_path.is_relative_to(prefix) or loaded_path.is_relative_to(checkout):
            raise RuntimeError(
                f"Imported module resolved outside the wheel environment: {loaded_path}"
            )

    # Exercise core algebraic and numerical APIs.
    import numpy as np
    from simplicial_tensors.adjoint_ops import bdry_adjoint, boundary_pseudoinverse
    from simplicial_tensors.chain_complex import ChainComplex
    from simplicial_tensors.chain_maps import chain_isomorphism, lift_quotient_isomorphism
    from simplicial_tensors.fiber_compression import FiberTailCompression, finite_fiber_tensor
    from simplicial_tensors.graph_ops import graph_chain_homology
    from simplicial_tensors.hypergraph_homology import embedded_chain_complex
    from simplicial_tensors.integer_linalg import column_hnf
    from simplicial_tensors.integral_tensor_complex import integral_generated_complex
    from simplicial_tensors.introspection_ops import boundary_analyze, boundary_synthesize
    from simplicial_tensors.kernel_sequences import kernel_sequence, realize_kernel
    from simplicial_tensors.rank_shifted import circle_generator, graph_embedding
    from simplicial_tensors.tensor_chain_complex import generated_chain_complex

    integral = integral_generated_complex([1, 3])
    assert integral.verify() and integral.homology()[0].torsion == (2,)
    reduction = integral.base_change(2)
    assert reduction.abstract_homology == (1, 1) and reduction.fresh_homology == (1, 0)
    assert column_hnf([[2, 4]]).verify()
    compression = FiberTailCompression((1, 1, 0, 1, 1), 2)
    tensor = finite_fiber_tensor(compression.labels, 2, relation=True)
    assert compression.expand(compression.compress(tensor)) == tensor
    tensor_model = generated_chain_complex(circle_generator())
    assert isinstance(tensor_model, ChainComplex)
    assert tensor_model.homology().homology_dimensions == (0, 1)
    presentation = kernel_sequence(circle_generator())
    assert presentation.kernel.dimensions == (2, 0)
    reconstructed = realize_kernel(presentation.inclusion, (0, 0))
    assert kernel_sequence(reconstructed).quotient.homology().homology_dimensions == (0, 1)
    phi = chain_isomorphism(presentation.quotient, presentation.quotient)
    lifted = lift_quotient_isomorphism(presentation.projection, presentation.projection, phi)
    assert lifted.is_isomorphism()
    hypergraph_model = embedded_chain_complex([(0,), (1,), (0, 1)])
    assert hypergraph_model.homology().homology_dimensions == (1, 0)
    assert hypergraph_model.homology_representatives(0).cols == 1
    assert np.allclose(boundary_pseudoinverse(np.array([1], dtype=np.uint8), (2,)), [-0.5, 0.5])
    signal = np.random.default_rng(20261112).normal(size=(3, 4))
    visible = bdry_adjoint(signal, (4, 5))
    assert np.allclose(boundary_synthesize(*boundary_analyze(visible)), visible)
    graph = graph_embedding(2, [(1, 2)])
    graph = replace(graph, edge_tensors=(Fraction(1, 2) * graph.edge_tensors[0],))
    assert graph_chain_homology(graph, modulus=3).homology_dimensions == (1, 0)

    # Exercise both genuine greedy paths from (3,3,3,3) to (3,3,4,5) with step-minimality checks.
    from simplicial_tensors.notebooks import (
        finite_difference_analysis as fda,
        finite_difference_analysis_horn_invariance as fda_hi,
        horn_map_reduce,
    )

    target = (5, 4, 3, 3)
    canon_path = fda.generate_greedy_path(target)
    expected_canon = [(3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 3, 5), (3, 3, 4, 5)]
    assert canon_path == expected_canon
    assert fda_hi.generate_greedy_path(target, horn_j=1) == expected_canon
    canon_direct = verify_greedy_path(canon_path, target, horn_j=0, require_lex_tie=True)
    canon_vals = [fda.calculate_missing_indices_wrapper(shape) for shape in canon_path]
    assert canon_direct == canon_vals == [50, 62, 74, 90]
    assert fda.compute_finite_differences(canon_vals)[2] == [4]

    alt_path = [(3, 3, 3, 3), (3, 3, 4, 3), (3, 3, 4, 4), (3, 3, 4, 5)]
    alt_direct = verify_greedy_path(alt_path, target, horn_j=0, require_lex_tie=False)
    alt_vals = [fda.calculate_missing_indices_wrapper(shape) for shape in alt_path]
    assert alt_direct == alt_vals == [50, 62, 76, 90]
    assert fda.compute_finite_differences(alt_vals)[2] == [-2]

    # Negative control: reject the non-greedy step (3,3,3,4) -> (3,3,4,4) (cost 76 vs attainable 74).
    non_greedy_path = [(3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 4, 4), (3, 3, 4, 5)]
    try:
        verify_greedy_path(non_greedy_path, target, horn_j=0, require_lex_tie=False)
    except RuntimeError as exc:
        if "76" not in str(exc) or "74" not in str(exc):
            raise RuntimeError(f"Non-greedy negative control had unexpected message: {exc}") from exc
    else:
        raise RuntimeError("Negative control failed to reject non-greedy step (3,3,3,4) -> (3,3,4,4).")

    # Exercise requested optional Dask path vs core missing-Dask diagnostic.
    if args.mode == "core":
        try:
            horn_map_reduce.compute_missing_indices_dask((2, 2), 1)
        except ModuleNotFoundError as exc:
            msg = str(exc)
            if "dask" not in msg or "count_missing_indices" not in msg:
                raise RuntimeError(
                    f"Missing-Dask error must name 'dask' and 'count_missing_indices'; got: {msg}"
                ) from exc
        else:
            raise RuntimeError("Expected ModuleNotFoundError without optional dask.")
    else:
        for shape, k, expected_len in (((2, 2), 1, 3), ((4, 4, 4), 0, 6)):
            got = set(horn_map_reduce.compute_missing_indices_dask(shape, k))
            retained = set(range(min(shape))) - {k}
            direct = {
                idx
                for idx in itertools.product(*(range(axis) for axis in shape))
                if retained.issubset(idx)
            }
            assert got == direct and len(got) == expected_len

    with tempfile.TemporaryDirectory(prefix="simplicial-wheel-run-") as directory:
        for name in RUNNABLE_MODULES:
            qualified = f"simplicial_tensors.notebooks.{name}"
            result = subprocess.run(
                [sys.executable, "-I", "-m", qualified],
                check=True,
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            print(f"{qualified}: completed")
            print(result.stdout, end="")
    print(
        f"SimplicialTensors {distribution.version} ({args.mode}): "
        f"{len(package_sources)} Python source files"
    )
    for name in package_sources:
        print(name)
    print("Wheel smoke check passed.")


if __name__ == "__main__":
    main()
