# WSL2 Development and Verification Guide

Use this procedure to create a reproducible virtual environment in WSL2,
verify that tools resolve inside that environment, run the CI checks, and
test an isolated wheel installation outside the checkout.

## Environment setup

Run from the repository root in a WSL2 Bash shell. Python 3.10 or later is
required (CI tests 3.10, 3.11, and 3.12). Do not install project packages into
system Python.

```bash
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
unset PYTHONPATH PYTHONHOME
git check-ignore -v .venv/bin/python

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pip check
```

## Interpreter and installation verification

Pytest adds `src` and the repository root to `sys.path`, so a passing test run
alone does not confirm that editable installation succeeded. Verify the
interpreter, prefix, tool launchers, and package import with isolated Python:

```bash
python -VV
command -v python pytest ruff mypy bandit
python -I - <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import numpy, scipy, sympy, pytest, simplicial_tensors

root = Path.cwd().resolve()
assert sys.version_info >= (3, 10) and sys.prefix != sys.base_prefix
assert Path(sys.prefix).resolve() == (root / ".venv").resolve()
assert Path(simplicial_tensors.__file__).resolve().is_relative_to(root / "src")
for name in ("numpy", "scipy", "sympy", "pytest", "ruff", "mypy", "bandit", "SimplicialTensors"):
    print(name, version(name))
PY
```

## Test suite and CI commands

Run the same test and quality checks configured in
[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml):

```bash
python -m pytest -q
ruff check src tests --select E9,F821,F822,F823
mypy --ignore-missing-imports --follow-imports=skip \
  src/simplicial_tensors/__init__.py \
  src/simplicial_tensors/tensor_ops.py \
  src/simplicial_tensors/cyclic_tensor_ops.py \
  src/simplicial_tensors/chain_complex.py \
  src/simplicial_tensors/hypergraph_homology.py \
  src/simplicial_tensors/tensor_chain_complex.py \
  src/simplicial_tensors/chain_maps.py \
  src/simplicial_tensors/kernel_sequences.py
bandit -q -r src/simplicial_tensors -lll
```

Use `python -m pytest -o addopts='' -q -ra` to inspect full pass/skip counts and
skip reasons. SageMath and optional Dask tests are skipped when those packages
are absent.

## Isolated wheel test

Build a wheel in a fresh temporary directory and verify installation in an
empty environment containing only core runtime dependencies. `tests/wheel_smoke.py`
imports all six `simplicial_tensors.notebooks` adapters from the installed
wheel, verifies that every loaded module resolves outside the checkout, and
runs the core runnable modules (including both finite-difference analyses
without Dask):

```bash
W=$(mktemp -d /tmp/simplicial-wheel.XXXXXXXX)
python -m pip wheel --no-deps --wheel-dir "$W/dist" .
sha256sum "$W"/dist/*.whl
python3 -m venv "$W/env"
P="$W/env/bin/python"
"$P" -m pip install "$W"/dist/*.whl
"$P" -m pip check
(
  cd "$W"
  "$P" -I "$ROOT/tests/wheel_smoke.py"
)
```

To also exercise explicit nontrivial horn coordinate-set enumeration in
`simplicial_tensors.notebooks.horn_map_reduce`, install the same wheel with
optional `dask[bag]` in a separate virtual environment:

```bash
python3 -m venv "$W/optional"
D="$W/optional/bin/python"
"$D" -m pip install "$W"/dist/*.whl 'dask[bag]'
"$D" -m pip check
(
  cd "$W"
  "$D" -I "$ROOT/tests/wheel_smoke.py"
  "$D" -I -m simplicial_tensors.notebooks.horn_map_reduce
)
```

Keep `.venv`, wheel build directories, and temporary environments out of Git.

## Recovery steps

- **Missing `venv` or `pip` on Debian/Ubuntu:** install the matching system
  package (`sudo apt-get install -y python3-venv` or `python3.12-venv`), remove
  any partial `.venv`, and recreate it.
- **Contaminated or stale `.venv`:** check `.venv/pyvenv.cfg` and
  `python -I -c "import simplicial_tensors; print(simplicial_tensors.__file__)"`.
  If the environment points to another checkout or interpreter, recreate `.venv`
  with `rm -rf .venv && python3 -m venv .venv` (or test in a fresh `git worktree`
  to preserve existing work).
- **Network or proxy failures during install:** check DNS/network connectivity
  in WSL2 before retrying `pip install`.
