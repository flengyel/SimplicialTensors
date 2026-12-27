# SimplicialTensors

SimplicialTensors implements simplicial operations on matrices and
hypermatrices using NumPy and SymPy. It computes horn fillers,
normalized homology of generated submodules, and embedded homology of finite
hypergraphs. Its graph homology routines use sparse tensor representations,
and its exact chain models expose differential matrices and representatives.
The [integral interface](docs/api/integral_tensor_complex.md) computes
torsion, integral cycles and bounding chains for tensor-generated lattices
and relative horn quotients.
Research scripts also compute boundary ranks of ordered adjacency matrices.
The [tensor geometry studies](docs/api/tensor_geometry.md) compute finite-fiber
moments, Hermitian Gram operators, arithmetic multiplicities, and the geometric
cost of applying a diagonal boundary.
The [arithmetic tensor geometry exercises](docs/experiments/arithmetic_tensor_geometry/run_atg.md)
include an exhaustive comparison of simplicial boundaries for two tensors with equal cut ranks.
The [partition-weight experiment](docs/experiments/partition_weight_minima.md)
computes the least total positive integer weight that distinguishes every set
partition by its sum of squared block weights. Its first seven minima are
1, 2, 6, 16, 39, 103, and 337.

For a hypermatrix of shape $(n_1,\ldots,n_k)$, the numeric module defines
its order as $k$ and its simplicial degree as $\min_a n_a-1$.
The face `face(t, i)` deletes index `i` on every axis. The degeneracy
`degen(t, i)` duplicates that index on every axis. For a matrix these
operations delete or duplicate the same row and column.

See the [documentation index](docs/README.md) for API references, experiment
guides, research notes, and development instructions.

## Installation

Python 3.10 or later is required. The package dependencies are NumPy,
SymPy, and SciPy.

```sh
git clone https://github.com/flengyel/SimplicialTensors.git
cd SimplicialTensors
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For testing and static quality checks, install the developer extras:

```sh
python -m pip install -e '.[dev]'
```

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1` and install with `python -m pip install -e ".[dev]"`.
See the [WSL2 development guide](docs/development/wsl2_development.md) for
interpreter verification, CI commands, isolated wheel checks, and recovery steps.

Additional dependencies belong to individual experiments. Graph scripts
use NetworkX. Plotting and statistical scripts may require Matplotlib,
pandas, or seaborn. Distributed computations use Dask, and the tensor
reconstruction experiment can use tqdm. The Sage notebook and scripts require SageMath.
Each experiment page lists its dependencies and entry point.

## Numeric operations

Run the following after installation.

```python
import numpy as np
from simplicial_tensors.tensor_ops import bdry, degen, face, filler, horn, kan_condition

t = np.arange(9).reshape(3, 3)
print(face(t, 1))
print(degen(t, 1).shape)
print(bdry(t).shape)

h = horn(t, 0)
assert kan_condition(h, 0)
u = filler(h, 0)
print(all(np.array_equal(face(u, i), h[i]) for i in (1, 2)))
```

The face is `[[0, 2], [6, 8]]`, the degeneracy has shape `(4, 4)`,
the boundary has shape `(2, 2)`, and the final comparison is `True`.
The horn array contains a zero placeholder at the omitted face and
preserves the input dtype.
`filler` constructs one filler and checks the omitted-face index.
Call `kan_condition(h, k)` to check compatibility before filling.

The boundary is the alternating sum of faces. `face` and `bdry` support
one-axis arrays. By default, arithmetic uses the input dtype. For
integer arrays, `bdry(t, exact=True)` uses Python integers to avoid
overflow. Boolean arrays use arithmetic over $\mathbb F_2$.
`random_tensor` samples signed 64-bit integers. At degree zero, the raw
boundary has each axis shortened by one and therefore has no entries.
The homology routines use the unaugmented convention $\partial_0=0$.

`split_normalized(t)` returns the Moore projection and the components
of a degeneracy decomposition. `is_degen` tests whether that projection
vanishes. `decompose_degen` uses exact rational arithmetic for integer
and rational inputs, interprets finite real floats (including extended-precision
`numpy.longdouble`) at their native precision via `as_integer_ratio()`,
decomposes finite complex inputs (including `numpy.clongdouble`) via their real
and imaginary parts at native precision, and uses $\mathbb F_2$ for Boolean
inputs (raising on masked, nonfinite, or unsupported entries). The zero tensor
in degree zero is the empty sum of degeneracies.
`decompose_degen_numpy` supplies a separate least-squares calculation with
a numerical reconstruction check.

The function `n_hypergroupoid_conjecture(shape)` evaluates
`len(shape) < min(shape) - 1`, the horn-uniqueness threshold in the
current degree. `n_hypergroupoid_comparison` compares an
input with selected horn fillers and checks the full-module horn kernel.
Its default precondition rejects degenerate boundaries. The empty
family of inner horns in degree at most one is a vacuous comparison.
See [the comparison experiment](docs/experiments/n_hypergroupoid_conjecture.md).

## Library modules

| Module | Implemented operations |
|---|---|
| `tensor_ops` | Tensor constructors, diagonal faces and degeneracies, boundaries, horns and fillers, degeneracy decomposition, and axis permutations. |
| `symbolic_tensor_ops` | SymPy-backed `SymbolicTensor` with face, degeneracy, boundary, horn, and filler methods. |
| `sagemath_compatible_tensor_ops` | A symbolic variant using SageMath when available and SymPy otherwise. |
| `cyclic_tensor_ops` | Face, degeneracy, and cyclic operations on a specified axis. |
| `adjoint_ops` | Frobenius adjoints, boundary energy gradients, cycle and range projections, a boundary pseudoinverse, and spectral filters. |
| `tensor_geometry` | Fiber relation tensors and moments, boundary operator tensors, Hermitian metrics and local prices, exact ranks, and Smith invariants. |
| `introspection_ops` | Boundary analysis, target projection, synthesis, and controller or projector feedback. |
| `architecture_ops` | Hidden-node balance diagnostics, ReLU equi-normalization, path products, and path-diamond energy. |
| `chain_complex` | Based exact field complexes, cycles, boundaries, homology representatives, and ambient lifts. |
| `chain_maps` | Exact chain maps, embeddings, isomorphisms, and automorphism lifts of specified quotient maps. |
| `kernel_sequences` | Full universal realization matrices, normalized kernel sequences, quotient presentations, and sparse tensor realization from a kernel. |
| `hypergraph_homology` | Embedded homology of finite hypergraphs through joint missing-face constraints. |
| `integer_linalg` | Hermite and Smith forms with unimodular transformations, lattice quotients, kernels and saturation. |
| `integral_tensor_complex` | Integral tensor-generated and relative homology, reduction modulo primes and free cone models. |
| `fiber_compression` | Sparse finite-map tensors and simplicial compression of repeated tail coordinates. |
| `tensor_chain_complex` | Normalized tensor complexes and relative horn quotients, with explicit sparse degree and shifts. |
| `homology` | Exact normalized chain dimensions, boundary ranks, and homology dimensions of tensor-generated submodules and relative horn quotients over $\mathbb Q$ or a prime field. |
| `rank_shifted` | Sparse rational tensors in a declared simplicial degree, graph representations, and a circle generator. |
| `graph_ops` | Graph incidence homology from tensor faces, packed binary row operations and mod-2 boundary ranks, deletion-chain homology over $\mathbb F_2$, and ordered boundary-rank distributions. |
| `sphere_cuts` | Cut-word faces, degeneracies, normalized boundaries, and contraction preimages for simplicial sphere-cut complexes. |
| `lie_boundary_probes` | Exact finite-field evaluation of Lie boundary probes built from sphere-cut words. |

Import these modules through `simplicial_tensors`, for example
`from simplicial_tensors.adjoint_ops import face_adjoint`.
The package root lazily exports the 19 modules listed in `simplicial_tensors.__all__`:
`tensor_ops`, `symbolic_tensor_ops`, `adjoint_ops`, `architecture_ops`,
`introspection_ops`, `tensor_geometry`, `chain_complex`, `chain_maps`,
`kernel_sequences`, `hypergraph_homology`, `tensor_chain_complex`,
`integer_linalg`, `integral_tensor_complex`, `fiber_compression`, `homology`,
`rank_shifted`, `graph_ops`, `sphere_cuts`, and `lie_boundary_probes`.
The remaining library modules (`sagemath_compatible_tensor_ops` and
`cyclic_tensor_ops`) are imported via their full submodule paths (e.g.,
`from simplicial_tensors import cyclic_tensor_ops`).
The `simplicial_tensors.notebooks` namespace ships the CoCalc, homology,
finite-difference analysis, and horn coordinate adapters. Notebook documents
live in `experiments/notebooks/`. All six notebook adapters import with the
core package dependencies; exact missing-index counts and canonical paths run
without Dask, while explicit nontrivial horn coordinate-set enumeration in
`horn_map_reduce.compute_missing_indices_dask` lazily imports optional
`dask[bag]`.

`tensor_ops` has a private generator initialized with seed 123.
After NumPy and SymPy initialization, importing it leaves Python's and
NumPy's global random states unchanged.
Supplying `seed` to
`random_tensor` or `random_real_tensor` creates a generator for that
call. Calls with `seed=None` advance the shared generator.

The [kernel-sequence API](docs/api/kernel_sequences.md) retains the universal
presentation and constructs tensors from admissible kernels. The
[example program](docs/experiments/kernel_sequences.md) computes a parameter
family with a homology jump, higher-degree sparse classes, and explicit
quotient-isomorphism lifts.

## Manuscript and computations

The current manuscript is *Computations with diagonal simplicial tensor modules*.
Its driver is [tex/dstm_short.tex](tex/dstm_short.tex).
The compiled [manuscript](tex/dstm_short.pdf) accompanies the source.
The [guide to the calculations](tex/README.md) gives the command for each example and table, including both boundary rank distributions. It also describes the manuscript build and arXiv source package.

[Simplicial face observations of the amplituhedron](tex/Amplituhedra/Amplituhedra.pdf)
applies Corollary A.2 to reconstruct external lines from projected faces.
The [illustrated examples](tex/Amplituhedra/#illustrated-examples)
include a triangular prism in the seven-label amplituhedron and
[exact checks](tex/Amplituhedra/check.py) of the three tiles it meets in its interior.

The full simplicial module specified by a shape is contractible.
A submodule generated by a single hypermatrix can have nonzero homology.
For example, the off-diagonal matrix unit $E_{01}$ generates a submodule
with one-dimensional first homology, although it is a boundary in the
full square-matrix complex.

```python
from simplicial_tensors.homology import generated_homology
from simplicial_tensors.graph_ops import graph_chain_homology
from simplicial_tensors.rank_shifted import graph_embedding

circle = np.array([[0, 1], [0, 0]])
assert generated_homology(circle).homology_dimensions == (0, 1)

triangle = graph_embedding(3, [(1, 2), (2, 3), (3, 1)])
assert graph_chain_homology(triangle).homology_dimensions == (1, 1)
```

Graph vertices have labels $1,\ldots,v$. The graph representation gives
each edge an independent normalized tensor generator whose boundary is
target minus source. This realizes the incidence complex of the graph.
Deleting matching rows and columns of its adjacency matrix gives a
different complex.

`generated_homology` and `relative_horn_homology` return dimension and rank
summaries over $\mathbb Q$ by default. A prime `modulus=p` selects
$\mathbb F_p$. They retain linear relations among tensor entries and subtract
both incoming and outgoing boundary ranks. The [chain-complex interface](docs/api/chain_complex.md)
also supplies differential matrices, cycle bases, and homology representatives.
These computations use fields and do not compute integral torsion.
See [the homology examples](docs/experiments/homology_basis.md) and
[sparse tensor representations](docs/api/rank_shifted.md).

For a fixed integral lattice, the normalized edge of `[1, 3]` is
`[0, 2]`. Its boundary is twice the vertex generator.

```python
from simplicial_tensors.integral_tensor_complex import integral_generated_complex

c = integral_generated_complex([1, 3])
assert c.verify() and c.homology()[0].torsion == (2,)
mod2 = c.base_change(2)
assert mod2.abstract_homology == (1, 1)
assert mod2.fresh_homology == (1, 0)
```

The [integral homology note](docs/research/integral_tensor_generated_homology.md)
explains why reducing the lattice and generating from the reduced tensor
can differ. The [finite-fiber experiment](docs/experiments/fiber_experiments.md)
compares incidence matrices, relation tensors and occupancy counts.

The scripts in [tex/anc](tex/anc) reproduce the field calculations for
matrix units, a matrix horn, and the Petersen graph incidence example. Their
[instructions](tex/anc/README.txt) give the commands for an installed
checkout.

## Experiments

[The experiment catalog](docs/experiments_catalog.md) links every
tracked script and result artifact. Experiment pages give the source,
dependencies, command, output, and interpretation.

Useful starting points include the
[range-tensor examples](docs/experiments/examples_range_tensors.md),
[matrix-horn computation](docs/experiments/filler_combinatorics.md),
[Petersen rank distribution](docs/experiments/petersen_brd_right_cosets.md), and
[boundary adjoints](docs/api/boundary_homeostasis.md).

Numerical adjoint, introspection, and architecture operations promote numerical
array dtypes to at least `float64` or `complex128` before signed arithmetic and
products. The spectral formulas use floating-point arithmetic. Synthesis checks
cycle residuals relative to the cycle and decoded boundary signal. See the
[numerical API](docs/api/boundary_homeostasis.md) for coefficient and tolerance
conventions.

## Tests and development

```sh
python -m pip install -e '.[dev]'
python -m pytest -q
```

The tests cover the maintained numeric, symbolic, adjoint, architecture,
feedback, exact homology, and sparse graph APIs, along with experiment
entry points and documentation coverage. Sage-specific and optional
experiment tests are skipped when their dependencies are unavailable.

For SageMath verification in SagePod, follow the
[Codex handoff](docs/development/CODEX_SAGEPOD_HANDOFF_2026-11-12.md).

GitHub Actions runs Ruff, selected Mypy checks, Bandit, and a pytest
matrix for Python 3.10, 3.11, and 3.12. A separate job installs a built wheel
in a fresh environment and runs `tests/wheel_smoke.py` with isolated Python.
The exact commands are in
[.github/workflows/ci.yml](.github/workflows/ci.yml).
Repository conventions are in [GUIDELINES.md](GUIDELINES.md).

## Repository layout

| Directory | Purpose |
|---|---|
| `src/simplicial_tensors/` | Importable library and notebook adapters. |
| `tests/` | Unit, integration, documentation, and wheel-install checks. |
| `experiments/` | Runnable studies and `notebooks/` documents. |
| `experiments/results/<study>/` | Study data, figures, and logs; new runs use `runs/`. |
| `docs/api/` | Public interfaces and coefficient conventions. |
| `docs/experiments/` | Commands, inputs, outputs, and interpretation for individual studies. |
| `docs/research/` | Mathematical and empirical research notes. |
| `docs/development/` | Test reports, handoffs, and repository workflows. |
| `tex/` | Manuscript drivers, inputs, bibliographies, PDFs, and `anc/` computations. |
| `tex/submissions/` | Submission source packages and submission PDFs. |
| `scripts/maintenance/` | Repository maintenance utilities. |

Run shell commands from the repository root unless a guide specifies
another working directory. The [experiment catalog](docs/experiments_catalog.md)
links scripts and stored results; the [manuscript guide](tex/README.md)
gives build and submission-package commands.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
