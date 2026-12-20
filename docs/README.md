# Documentation

Use the API references for library behavior and coefficient domains, and the
experiment guides for reproducible commands and their interpretation. Shell
commands run from the repository root unless a page specifies another directory.

## API references

- [Euclidean, Hermitian, and arithmetic tensor geometry](api/tensor_geometry.md)
- [Integral tensor-generated complexes and integer witnesses](api/integral_tensor_complex.md)
- [Kernel sequences and exact chain maps](api/kernel_sequences.md)
- [Exact chain complexes and tensor representatives](api/chain_complex.md)
- [Embedded hypergraph homology](api/hypergraph_homology.md)
- [Degeneracy membership and Moore projection](api/is_degen.md)
- [Exact generated and relative homology](api/homology.md)
- [Sparse shifted tensors and graph chains](api/rank_shifted.md)
- [Boundary adjoints, regularization, synthesis, and network diagnostics](api/boundary_homeostasis.md)
- [SageMath-compatible operations and the CoCalc adapter](api/sagemath_compatible_tensor_ops.md)

Additional core library modules documented in [the root README](../README.md#library-modules)
and their source docstrings include `sphere_cuts` (sphere-cut words and
contractions), `lie_boundary_probes` (finite-field Lie boundary probe
evaluation), `cyclic_tensor_ops` (per-axis faces, degeneracies, and cyclic
shifts), and `architecture_ops` (feed-forward network balance and path-diamond
diagnostics).

## Experiments and notebooks

[The experiment catalog](experiments_catalog.md) lists scripts, notebook documents,
and stored results. Each linked guide describes inputs, dependencies, commands,
outputs, and interpretation. Useful starting points are the
[arithmetic tensor geometry exercises](experiments/arithmetic_tensor_geometry/run_atg.md),
[integral finite-fiber experiments](experiments/fiber_experiments.md),
[occupancy compression](experiments/occupancy_compression.md),
[homology examples](experiments/homology_basis.md),
[kernel and lifting calculations](experiments/kernel_sequences.md),
[embedded hypergraph calculations](experiments/hypergraph_homology.md),
[finite dendroidal chains](experiments/dendroidal_representable_chains.md),
[partition-weight minima](experiments/partition_weight_minima.md),
[Petersen calculation](experiments/petersen_coset_enumeration.md), and
[tensor-boundary notebooks](experiments/tensor_boundary_notebooks.md).

## Research notes

- [Integral homology of tensor-generated simplicial lattices](research/integral_tensor_generated_homology.md)
- [Minimum total weight distinguishing set partitions](research/partition_weight_minima.md)
- [Tensor geometry and diagonal boundaries](research/tensor_geometry_and_boundaries.md)
- [Degree words on cospectral graphs](research/cospectral_degree_fibers.md)
- [Joint boundary-rank distributions under a common group action](research/paired_boundary_ranks.md)
- [Comparisons with induced paths and cycles](research/cospectral_comparison.md)
- [Dendroidal homology and the array presheaf](research/dendroidal_homology.md)
- [Spectrum of the diagonal tensor boundary](research/exact_boundary_spectrum.md)
- [Lie homology at composite weights](research/composite_weight_tensor_lie_homology.md)
- [Lifting a weight-25 Curtis source at five](research/curtis_moore_lifts_at_five.md)
- [The weight-125 Curtis boundary in the one-cut quotient](research/curtis_one_cut_at_five.md)
- [Prime-weight tensor Lie homology from a permutation module](research/prime_weight_tensor_lie_homology.md)
- [Four unstable sphere groups and one order at the prime two](research/unstable_sphere_groups_at_two.md)

The [manuscript guide](../tex/README.md) identifies the drivers, build commands,
ancillary computations, and submission packages.

## Development

- [WSL2 development and verification guide](development/wsl2_development.md)
- [Partition-weight computation and OEIS preparation review](development/partition_weight_minima/README.md)
- [Tensor geometry review and validation, 2026-12-17](development/tensor_geometry_review/README.md)
- [Shell setup and repository commands](development/no_terminal_troubleshooting.md)
- [Publishing repository changes](development/pushing_from_codex_workspace.md)
- [Symbolic backend tests](development/test_symbolic_tensor_ops.md)
- [Adjoint implementation notes](development/CODEX_ADJOINT_BOUNDARY_TASK.md)
- [Adjoint implementation task specification](development/Codex_issue.txt)
- [SagePod verification handoff, 2026-11-12](development/CODEX_SAGEPOD_HANDOFF_2026-11-12.md)
- [SagePod validation, 2026-11-12](development/SAGEPOD_VALIDATION_2026-11-12.md)
- [Repository layout validation, 2026-11-12](development/LAYOUT_VALIDATION_2026-11-12.md)
- [Exact homology improvements and validation, 2026-11-12](development/HOMOLOGY_VALIDATION_2026-11-12.md)
- [Kernel sequences and lifting validation, 2026-11-12](development/KERNEL_LIFTING_VALIDATION_2026-11-12.md)
- [Code repairs and validation, 2026-11-12](development/REVIEW_FIXES_2026-11-12.md)
