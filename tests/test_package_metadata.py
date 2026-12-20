"""Smoke tests for package metadata and documentation coverage."""

import importlib
import pathlib
import re
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_package_importable() -> None:
    pkg = importlib.import_module("simplicial_tensors")
    expected = {
        "adjoint_ops",
        "architecture_ops",
        "graph_ops",
        "homology",
        "chain_complex",
        "chain_maps",
        "kernel_sequences",
        "hypergraph_homology",
        "tensor_chain_complex",
        "integer_linalg",
        "integral_tensor_complex",
        "fiber_compression",
        "introspection_ops",
        "rank_shifted",
        "sphere_cuts",
        "lie_boundary_probes",
        "tensor_ops",
        "tensor_geometry",
        "symbolic_tensor_ops",
    }
    assert set(pkg.__all__) == expected
    assert len(pkg.__all__) == 19
    for name in pkg.__all__:
        resolved = getattr(pkg, name)
        assert resolved.__name__ == f"simplicial_tensors.{name}"
    with pytest.raises(AttributeError, match="no attribute"):
        getattr(pkg, "nonexistent_simplicial_submodule")


def test_init_type_checking_declares_all_lazy_exports() -> None:
    init_src = (REPO_ROOT / "src" / "simplicial_tensors" / "__init__.py").read_text(encoding="utf-8")
    pkg = importlib.import_module("simplicial_tensors")
    declared = set(re.findall(r"^\s+from \. import (\w+) as \1\b", init_src, flags=re.MULTILINE))
    assert declared == set(pkg.__all__)


def test_sagemath_module_importable() -> None:
    mod = importlib.import_module("simplicial_tensors.sagemath_compatible_tensor_ops")
    assert hasattr(mod, "SymbolicTensor")


def test_readme_reflects_no_examples_directory() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Operations-Tensorielles-Simpliciales" not in readme
    assert "examples/" not in readme
    assert "python examples/" not in readme


def _git_ls_files(prefix: str) -> list[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files", prefix],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("git is required to validate documentation coverage")
    if result.returncode != 0:
        pytest.skip("git is required to validate documentation coverage")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _tracked_experiment_files_by_ext(*extensions: str) -> set[str]:
    tracked = _git_ls_files("experiments")
    if not extensions:
        return set(tracked)
    return {p for p in tracked if any(p.endswith(ext) for ext in extensions)}


def _catalog_documented_experiment_files() -> set[str]:
    catalog_path = REPO_ROOT / "docs" / "experiments_catalog.md"
    assert catalog_path.is_file(), "Missing docs/experiments_catalog.md"
    text = catalog_path.read_text(encoding="utf-8")
    return set(re.findall(r"^- `([^`]+)`", text, flags=re.MULTILINE))


def _doc_basenames() -> set[str]:
    return {p.stem.lower() for p in (REPO_ROOT / "docs").rglob("*.md")}


def test_experiments_catalog_covers_tracked_files() -> None:
    tracked = _tracked_experiment_files_by_ext()
    documented = _catalog_documented_experiment_files()

    missing = sorted(tracked - documented)
    extra = sorted(documented - tracked)

    assert not missing, f"Experiments missing from docs/experiments_catalog.md: {missing}"
    assert not extra, f"Catalog entries not present in experiments/: {extra}"


def test_each_experiment_script_has_dedicated_doc_page() -> None:
    scripts = _tracked_experiment_files_by_ext(".py", ".sage")
    expected_doc_stems = {pathlib.Path(script).stem.lower() for script in scripts}
    docs = _doc_basenames()

    missing_docs = sorted(stem for stem in expected_doc_stems if stem not in docs)
    assert not missing_docs, f"Missing documentation pages for experiment scripts: {missing_docs}"

    # Verify full relative script paths in docs/experiments_catalog.md map to existing docs.
    catalog_text = (REPO_ROOT / "docs" / "experiments_catalog.md").read_text(encoding="utf-8")
    catalog_links = dict(
        re.findall(r"^- `([^`]+)`[^\n]*?\[[^\]]+\]\(([^)]+)\)", catalog_text, flags=re.MULTILINE)
    )
    missing_full_path_docs = sorted(s for s in scripts if s not in catalog_links)
    assert not missing_full_path_docs, (
        f"Experiment scripts missing full-path doc links in catalog: {missing_full_path_docs}"
    )
    unreferenced = []
    for script in sorted(scripts):
        doc_rel = catalog_links[script].split("#")[0]
        doc_path = (REPO_ROOT / "docs" / doc_rel).resolve()
        assert doc_path.is_file(), f"Catalog links {script} to missing doc {doc_rel}"
        doc_text = doc_path.read_text(encoding="utf-8")
        if script not in doc_text and pathlib.Path(script).name not in doc_text:
            unreferenced.append((script, doc_rel))
    assert not unreferenced, f"Linked docs do not reference their script: {unreferenced}"


def test_notebook_artifacts_are_outside_installed_sources() -> None:
    assert not list((REPO_ROOT / "src").rglob("*.ipynb"))
    assert list((REPO_ROOT / "experiments" / "notebooks").glob("*.ipynb"))


def test_wheel_smoke_manifest_and_metadata_match_tracked_sources() -> None:
    from importlib import metadata
    from tests import wheel_smoke

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        assert 'name = "SimplicialTensors"' in pyproject_text
        assert 'version = "0.1.0"' in pyproject_text
        assert 'requires-python = ">=3.10"' in pyproject_text
        for dep in ("numpy", "sympy", "scipy", "pytest", "ruff", "mypy", "bandit"):
            assert f'"{dep}"' in pyproject_text
    else:
        pyproject = tomllib.loads(pyproject_text)
        project = pyproject["project"]
        assert project["name"] == "SimplicialTensors"
        assert project["version"] == "0.1.0"
        assert project["requires-python"] == ">=3.10"
        assert set(project["dependencies"]) == {"numpy", "sympy", "scipy"}
        assert set(project["optional-dependencies"]["dev"]) == {"pytest", "ruff", "mypy", "bandit"}

    dist = metadata.distribution("SimplicialTensors")
    wheel_smoke.verify_distribution_metadata(dist)

    tracked_src = {
        path.removeprefix("src/")
        for path in _git_ls_files("src/simplicial_tensors")
        if path.endswith(".py")
    }
    assert tracked_src == set(wheel_smoke.EXPECTED_PACKAGE_FILES)
    assert len(tracked_src) == 30

    # Positive control and negative controls for missing or unexpected files.
    assert wheel_smoke.verify_distribution_manifest(tracked_src, tracked_src) == sorted(tracked_src)
    omitted = "simplicial_tensors/_symbolic_validation.py"
    with pytest.raises(RuntimeError, match=re.escape(omitted)):
        wheel_smoke.verify_distribution_manifest(tracked_src - {omitted}, tracked_src)
    with pytest.raises(RuntimeError, match="unexpected"):
        wheel_smoke.verify_distribution_manifest(
            tracked_src | {"simplicial_tensors/extra_unlisted.py"}, tracked_src
        )
    with pytest.raises(RuntimeError, match="Notebook artifacts"):
        wheel_smoke.verify_distribution_manifest(
            tracked_src | {"simplicial_tensors/notebooks/bad.ipynb"}, tracked_src
        )


def test_wheel_smoke_greedy_path_verifier_and_negative_control() -> None:
    from tests import wheel_smoke

    target = (5, 4, 3, 3)
    canon = [(3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 3, 5), (3, 3, 4, 5)]
    alt = [(3, 3, 3, 3), (3, 3, 4, 3), (3, 3, 4, 4), (3, 3, 4, 5)]
    bad = [(3, 3, 3, 3), (3, 3, 3, 4), (3, 3, 4, 4), (3, 3, 4, 5)]

    assert wheel_smoke.verify_greedy_path(canon, target, horn_j=0, require_lex_tie=True) == [
        50,
        62,
        74,
        90,
    ]
    assert wheel_smoke.verify_greedy_path(alt, target, horn_j=0, require_lex_tie=False) == [
        50,
        62,
        76,
        90,
    ]
    with pytest.raises(RuntimeError, match="lexicographic"):
        wheel_smoke.verify_greedy_path(alt, target, horn_j=0, require_lex_tie=True)
    with pytest.raises(RuntimeError, match="not greedy"):
        wheel_smoke.verify_greedy_path(bad, target, horn_j=0, require_lex_tie=False)
