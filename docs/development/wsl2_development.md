# WSL2 Development and Verification Guide

Use this procedure to create a reproducible virtual environment in WSL2,
verify that tools resolve inside that environment, run the CI checks, and
test an isolated wheel installation outside the checkout.

## Environment setup

Run from the repository root in a WSL2 Bash shell. Python 3.10 or later is
required (CI tests 3.10, 3.11, 3.12, and 3.13). Do not install project packages
into system Python.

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
ruff check src tests --select F,E9
mypy --ignore-missing-imports src/simplicial_tensors
bandit -q -r src/simplicial_tensors -ll
```

Use `python -m pytest -o addopts='' -q -ra` to inspect full pass/skip counts and
skip reasons. SageMath, Dask, and NetworkX tests are skipped in the core `.venv`
when those optional packages are absent. To run the bounded optional Dask and
NetworkX suite without contaminating `.venv`, use a separate virtual environment
installed with `python -m pip install -e '.[dev]' 'dask[bag]' networkx`:

```bash
python -m pytest -o addopts='' -q -ra \
  tests/test_horn_experiment_validation.py tests/test_face_and_horn_experiments.py \
  tests/test_graph_boundary_experiments.py tests/test_experiment_entrypoints.py \
  -k 'not test_weight_256'
```

## Isolated wheel test

Build a wheel in a fresh temporary directory and verify installation in an
empty environment containing only core runtime dependencies. `tests/wheel_smoke.py`
compares installed files against the independent 30-file package manifest
(with a negative control for omitted files), verifies package metadata and core/`dev`
dependencies, imports all 30 modules under isolated Python verifying that every
spec and loaded path resolves inside the fresh environment and outside the
checkout, exercises all 19 lazy exports and core/optional paths, and runs the
core runnable modules (including both finite-difference analyses without Dask):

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
  "$P" -I "$ROOT/tests/wheel_smoke.py" --mode core
)
```

To also exercise explicit nontrivial horn coordinate-set enumeration in
`simplicial_tensors.notebooks.horn_map_reduce` and verify optional dependencies,
install the same wheel with optional `'dask[bag]' networkx` in a separate
virtual environment:

```bash
python3 -m venv "$W/optional"
D="$W/optional/bin/python"
"$D" -m pip install "$W"/dist/*.whl 'dask[bag]' networkx
"$D" -m pip check
(
  cd "$W"
  "$D" -I "$ROOT/tests/wheel_smoke.py" --mode optional
  "$D" -I -m simplicial_tensors.notebooks.horn_map_reduce
)
```

Keep `.venv`, wheel build directories, and temporary environments out of Git.

## Optional SageMath replay with SagePod

SageMath is optional and should not be installed into `.venv`. On WSL2, if you
have a running [`flengyel/sagepod`](https://github.com/flengyel/sagepod)
container (default name `sagepod`), you can replay the nine SageMath-related
test files against any committed revision by streaming a clean `git archive`
into an ephemeral directory inside the container. This requires no checkout
mount, no installation into the container, and no edits to the separate SagePod
repository.

Run from the repository root with `pipefail` enabled after confirming the
container name (`CONTAINER_NAME`, default `sagepod`) and target commit (`REV`):

```bash
set -euo pipefail
REV=$(git rev-parse HEAD)  # Or a pinned historical commit such as 4acba59617173a6a623e67377ef854f0469fb4c5
test -n "$REV"
git rev-parse --verify "$REV^{commit}"
git archive --format=tar "$REV" |
  podman exec -i "${CONTAINER_NAME:-sagepod}" bash -euc '
    work=$(mktemp -d /tmp/simplicial-sage.XXXXXXXX)
    trap "rm -rf -- \"$work\"" EXIT
    tar -xf - -C "$work"
    cd "$work"
    unset PYTHONFAULTHANDLER
    export PYTHONPATH="$work/src:$work"
    /sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra \
      tests/test_sage_graph_reference.py \
      tests/test_sage_homology_reference.py \
      tests/test_sage_kernel_reference.py \
      tests/test_sage_petersen_cosets.py \
      tests/test_sagemath_compatible_tensor_ops.py \
      tests/test_chain_maps.py \
      tests/test_dendroidal_reference.py \
      tests/test_homology.py \
      tests/test_kernel_sequences.py
  '
```

- **Why `/sage/sage -python` and `-p no:faulthandler` are required here:**
  Never invoke Sage's internal virtual-environment Python directly for this
  replay; on WSL2 the `/sage/sage` wrapper supplies the GAP environment
  (including `GAP_ROOT_PATHS`), whereas the direct interpreter produced a
  `lib/oper1.g` CRC mismatch followed by a crash in `GAP_Initialize`. Passing
  `-p no:faulthandler` and unsetting `PYTHONFAULTHANDLER` (without `-X
  faulthandler`) avoids a separate signal-handler conflict with `cysignals`
  during `import sage.all`. Keep these settings scoped to this Sage recipe only
  and do not disable diagnostics globally. Exporting `PYTHONPATH="$work/src:$work"`
  ensures child subprocesses spawned by `tests/test_homology.py` also import
  `simplicial_tensors` from the streamed archive.
- **Recorded reference run and count reconciliation:** At commit
  `4acba59617173a6a623e67377ef854f0469fb4c5`, this nine-file replay in SagePod
  (`SageMath 10.10`, `Python 3.13.5`, `NumPy 2.4.4`, `SciPy 1.17.1`,
  `SymPy 1.14.0`, `pytest 9.0.2`) yielded **250 passed, 0 skipped, 0 failed in
  55.93 s** (with the eight non-GAP files giving 247 passes and
  `tests/test_sage_petersen_cosets.py` adding all three `libgap`/Petersen
  tests). Those 250 passes overlap with the core `.venv` suite (where the same
  nine files give 131 passed and 18 skipped, and five of the 18 missing-Sage
  skips occur at module collection, including the three-test Petersen module).
  Keep core, optional, and SagePod totals separate—do not add them together.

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
