# Experiment catalog

Run scripts from an installed checkout unless the linked page gives a
different entry point. Each page describes the code on the default branch,
its dependencies, output, and known execution or interpretation limits.

## Scripts and notebooks

- `experiments/arithmetic_tensor_geometry/run_atg.py` — [Run the arithmetic tensor geometry examples by chapter](experiments/arithmetic_tensor_geometry/run_atg.md).
- `experiments/arithmetic_tensor_geometry/tensors.py` — [Local maps, ranks, interpolation and simplicial boundaries](experiments/arithmetic_tensor_geometry/tensors.md).
- `experiments/arithmetic_tensor_geometry/plane.py` — [Planar costs and optimal placement](experiments/arithmetic_tensor_geometry/plane.md).
- `experiments/arithmetic_tensor_geometry/errors.py` — [Norm errors and divisibility](experiments/arithmetic_tensor_geometry/errors.md).
- `experiments/arithmetic_tensor_geometry/places.py` — [Traces, heights and local prices](experiments/arithmetic_tensor_geometry/places.md).
- `experiments/arithmetic_tensor_geometry/applications.py` — [Finite calculations from the applications chapters](experiments/arithmetic_tensor_geometry/applications.md).
- `experiments/integral_tensor_homology/fiber_experiments.py` — [Integral finite-fiber homology and the exhaustive surjection study](experiments/fiber_experiments.md).
- `experiments/integral_tensor_homology/occupancy/occupancy_compression.py` — [Occupancy homology from counts and a lexicographic prefix](experiments/occupancy_compression.md).
- `experiments/integral_tensor_homology/occupancy/occupancy_6_4.py` — [Full 3,480-function comparison](experiments/occupancy_6_4.md).
- `experiments/partition_weight_minima/README.md` — [Partition-weight search programs](../experiments/partition_weight_minima/README.md).
- `experiments/partition_weight_minima/reference.py` — Arbitrary-precision exhaustive computation of the minimum total positive integer weight distinguishing all set partitions. See [reference search](experiments/partition_weight_minima/reference.md).
- `experiments/partition_weight_minima/verify_witnesses.py` — Independent direct enumeration of squared block sums for a supplied weight tuple. See [witness verification](experiments/partition_weight_minima/verify_witnesses.md).
- `experiments/partition_weight_minima/search.cpp` — C++ exact search with a bitset test for distinct subset sums on proper prefixes. See [partition_weight_minima](experiments/partition_weight_minima.md).
- `experiments/partition_weight_minima/search_sorted_subsets.cpp` — C++ exact search with sorted subset sums; reproduces the seventh minimum. See [partition_weight_minima](experiments/partition_weight_minima.md).
- `experiments/partition_weight_minima/enumerate.cpp` — Independent C++ search using squared block sums directly. See [partition_weight_minima](experiments/partition_weight_minima.md).
- `experiments/fiber_enumeration_geometry.py` — Exact A289587 fiber counts, Euclidean moments, Hermitian masses, and prime-power multiplicities. See [fiber_enumeration_geometry](experiments/fiber_enumeration_geometry.md).
- `experiments/tensor_boundary_geometry.py` — Boundary operator tensors, exact shared-label costs, Hermitian norms, and integral counterexamples. See [tensor_boundary_geometry](experiments/tensor_boundary_geometry.md).
- `experiments/Gemini_hallicination.py` — Tensor-product examples comparing selected Moore fillers with their input tensors. See [Gemini_hallicination](experiments/Gemini_hallicination.md).
- `experiments/affine_boundary_ranks.py` — Counts adjacency boundary ranks over all 1,536 affine orders for the rook and Shrikhande graphs. See [affine_boundary_ranks](experiments/affine_boundary_ranks.md).
- `experiments/atlas_cospectral_scan.py` — Graph-atlas spectral grouping and mod-two deletion-boundary rank enumeration. See [atlas_cospectral_scan](experiments/atlas_cospectral_scan.md).
- `experiments/consolidated_experiment.py` — Random-matrix comparisons of boundaries, degeneracy, and distribution summaries. See [consolidated_experiment](experiments/consolidated_experiment.md).
- `experiments/consolidated_experiment_with_n01.py` — The random-matrix study with an additional Gaussian input family. See [consolidated_experiment_with_n01](experiments/consolidated_experiment_with_n01.md).
- `experiments/convex_boundary_study.py` — Validation-tuned matrix regression with boundary and matched penalty controls. See [convex_boundary_study](experiments/convex_boundary_study.md).
- `experiments/cospectral_proof.py` — Exhaustive mod-two boundary ranks for an atlas pair and a zero-boundary test for Petersen labelings. See [cospectral_proof](experiments/cospectral_proof.md).
- `experiments/count_standard_basis_tensors.py` — Enumeration of coordinate tensors accepted by the degeneracy test. See [count_standard_basis_tensors](experiments/count_standard_basis_tensors.md).
- `experiments/curtis_capped_commutator.py` — [An integral commutator with bounded multiplicities](experiments/curtis_capped_commutator.md).
- `experiments/curtis_colored_primitive.py` — [Lie primitives by coloring and folding](experiments/curtis_colored_primitive.md).
- `experiments/curtis_cyclic_cut_probe.py` — [Cyclic homology of circle cut words](experiments/curtis_cyclic_cut_probe.md).
- `experiments/curtis_drinfeld_at_five.py` — [Solving Lie boundary equations with Drinfeld isogenies](experiments/curtis_drinfeld_at_five.md).
- `experiments/curtis_first_cut_reduction.py` — [Transferring a marked coefficient to one-cut words](experiments/curtis_first_cut_reduction.md).
- `experiments/curtis_lambda_at_five.py` — [Five-primary Curtis second-page groups](experiments/curtis_lambda_at_five.md).
- `experiments/curtis_moore_weight_steps.py` — [Raising the weight of a Moore last face](experiments/curtis_moore_weight_steps.md).
- `experiments/curtis_moore_word_rule.py` — [A word reduction from a weight-six Moore boundary](experiments/curtis_moore_word_rule.md).
- `experiments/curtis_one_cut_kernel.py` — [Contracting the marked part of the one-cut kernel](experiments/curtis_one_cut_kernel.md).
- `experiments/curtis_stem38_group_probes.py` — [Last-face coefficients of the stem-39 sources](experiments/curtis_stem38_group_probes.md).
- `experiments/curtis_stem38_source_fibers.py` — [Ordered coefficients of the graded stem-39 sources](experiments/curtis_stem38_source_fibers.md).
- `experiments/curtis_support_prism.py` — [Reducing the number of distinct cut sets](experiments/curtis_support_prism.md).
- `experiments/curtis_tensor_difference_wedges.py` — [A weight-six bracket in tensor coordinates](experiments/curtis_tensor_difference_wedges.md).
- `experiments/curtis_weight125.py` — [The weight-125 obstruction and an order-five control](experiments/curtis_weight125.md).
- `experiments/curtis_weight125_alternating_cuts.py` — [Alternating over the last 37 cuts](experiments/curtis_weight125_alternating_cuts.md).
- `experiments/curtis_weight125_block_normal_form.py` — [Testing a Lie normal form on five ordered blocks](experiments/curtis_weight125_block_normal_form.md).
- `experiments/curtis_weight125_early_orbits.py` — [Cancelling early faces of a candidate filling](experiments/curtis_weight125_early_orbits.md).
- `experiments/curtis_weight125_horn.py` — [The missing face of a Moore horn filler](experiments/curtis_weight125_horn.md).
- `experiments/curtis_weight125_one_cut_pivot.py` — [Correcting a nonzero coordinate in the one-cut quotient](experiments/curtis_weight125_one_cut_pivot.md).
- `experiments/curtis_weight125_one_cut_projection.py` — [Projecting weight-125 multidegrees onto the one-cut complex](experiments/curtis_weight125_one_cut_projection.md).
- `experiments/curtis_weight125_outer_masks.py` — [Curtis coefficients for words with a common tail of cuts](experiments/curtis_weight125_outer_masks.md).
- `experiments/curtis_weight125_prism_transfer.py` — [Moving a multidegree through the support prism](experiments/curtis_weight125_prism_transfer.md).
- `experiments/curtis_weight125_reduced_unit.py` — [A unit coefficient after the support reduction](experiments/curtis_weight125_reduced_unit.md).
- `experiments/curtis_weight125_repeated_probe.py` — [A weight-125 word on 36 generators](experiments/curtis_weight125_repeated_probe.md).
- `experiments/curtis_weight125_six_block_lift.py` — [A partial Lie filling on six blocks](experiments/curtis_weight125_six_block_lift.md).
- `experiments/curtis_weight125_squarefree.py` — [A squarefree coefficient of the calibrated last face](experiments/curtis_weight125_squarefree.md).
- `experiments/curtis_weight125_support_families.py` — [Counting coefficients by the final two cuts](experiments/curtis_weight125_support_families.md).
- `experiments/curtis_weight125_support_reduction.py` — [Individual coefficients after support reduction](experiments/curtis_weight125_support_reduction.md).
- `experiments/curtis_weight125_tensor_readout.py` — [Face coefficients from interval tensors](experiments/curtis_weight125_tensor_readout.md).
- `experiments/curtis_weight125_terminal_faces.py` — [Coefficients on words with one terminal cut](experiments/curtis_weight125_terminal_faces.md).
- `experiments/curtis_weight125_tree_grafts.py` — [Bracket trees on the marked five-letter blocks](experiments/curtis_weight125_tree_grafts.md).
- `experiments/curtis_weight125_unit_probe.py` — [A unit coefficient in weight 125](experiments/curtis_weight125_unit_probe.md).
- `experiments/curtis_weight45_control.py` — [A weight-45 correction in degrees 47 and 46](experiments/curtis_weight45_control.md).
- `experiments/sphere_fiber_filtration.py` — [The filtration by pairs in each cut fiber](experiments/sphere_fiber_filtration.md).
- `experiments/hopf_fiber_quotients.py` — [Cut quotients detecting Hopf and Serre classes](experiments/hopf_fiber_quotients.md).
- `experiments/cut_pair_lie_benchmark.py` — [Detecting an order-two image from the 3-sphere by cut pairs](experiments/cut_pair_lie_benchmark.md).
- `experiments/baer_higher_coefficients.py` — [Higher cut coefficients and bounds modulo 2, 4 and 8](experiments/baer_higher_coefficients.md).
- [Species and stuff types on tensor fibers in three 2-primary examples](experiments/baer_fiber_species.md), with signed boundary calculations and Hopf controls.
- `experiments/baer_species_coordinates.py` — [Triples at common cuts and sharp bounds at weights eight and sixteen](experiments/baer_species_coordinates.md).
- `experiments/baer_ordinal_fibers.py` — [Separating two signed faces by their cut ordinals](experiments/baer_ordinal_fibers.md).
- `experiments/baer_fiber_controls.py` — [Hopf cycles and local colorings](experiments/baer_fiber_controls.md).
- `experiments/baer_stuff_types.py` — [Colorings of tensor labels up to palette permutation](experiments/baer_stuff_types.md).
- `experiments/cut_ordinal_order_two.py` — [Four rows detecting an order-two sphere image](experiments/cut_ordinal_order_two.md).
- `experiments/baer_species_hopf_benchmarks.py` — [Counting adjacent omissions for every suspended Hopf map](experiments/baer_species_hopf_benchmarks.md).
- `experiments/baer_species_higher_targets.py` — [Exact support at weights 128 and 256 in Baer’s examples](experiments/baer_species_higher_targets.md).
- `experiments/baer_full_bockstein.py` — [The full weight-256 Lie cycle has order two and a nonzero first sphere differential](experiments/baer_full_bockstein.md).
- `experiments/baer_shared_cut_boundary.py` — [Shared cuts and the four lower pair counts in the weight-256 boundary test](experiments/baer_shared_cut_boundary.md).
- `experiments/baer_shared_cut_orientations.py` — [An integral boundary on 36 ordered coordinates and a residual coefficient](experiments/baer_shared_cut_orientations.md).
- `experiments/baer_stirling_fibers.py` — [Two cycles or two blocks on a tensor fiber](experiments/baer_stirling_fibers.md).
- `experiments/stirling_lie_boundaries.py` — [Two-block partitions of the factors in the quartic calculation](experiments/stirling_lie_boundaries.md).
- `experiments/baer_mixed_filling.py` — [Integral fillings and paired faces at weight sixteen](experiments/baer_mixed_filling.md).
- `experiments/baer_integral_lambda.py` — [The ordinary lower central series and the first lambda-algebra differential](experiments/baer_integral_lambda.md).
- `experiments/baer_double_cut_probe.py` — [An integral Bockstein coefficient for the 33-stem of the 10-sphere](experiments/baer_double_cut_probe.md).
- `experiments/two_primary_cut_bounds.py` — [Iterated Hopf maps and the order-four summand in the 33-stem of the 10-sphere](experiments/two_primary_cut_bounds.md).
- `experiments/odd_cubic_cutoffs.py` — [Cubic order-three cycles and verification by inverse cut fibers](experiments/odd_cubic_cutoffs.md).
- `experiments/cut_gaussian_boundaries.py` — [Gaussian inverse-face counts and explicit cubic cycles](experiments/cut_gaussian_boundaries.md).
- `experiments/cubic_enumeration_weights.py` — [Which cut count records a filling?](experiments/cubic_enumeration_weights.md).
- `experiments/cubic_adjoint_enumeration.py` — [Counting signed inverse faces in the Lie cube](experiments/cubic_adjoint_enumeration.md).
- `experiments/prime_shuffle_bockstein.py` — [Detecting the first odd-primary sphere class by its cut fibers](experiments/prime_shuffle_bockstein.md).
- `experiments/odd_prime_cut_species.py` — [Which first- and last-cut pairs detect the odd-primary class](experiments/odd_prime_cut_species.md).
- `experiments/odd_prime_stirling_shuffles.py` — [A two-block shuffle detects the first odd-primary sphere class](experiments/odd_prime_stirling_shuffles.md).
- `experiments/shuffle_fiber_support.py` — [Counting the cut multisets supporting the signed shuffle](experiments/shuffle_fiber_support.md).
- `experiments/cubic_obstruction_cutoffs.py` — [Bounds on lifting the cubic class in the cut quotients of the five-sphere model](experiments/cubic_obstruction_cutoffs.md).
- `experiments/suspended_cubic_obstruction.py` — [Double suspension and the lift through cut quotient 86](experiments/suspended_cubic_obstruction.md).
- `experiments/composed_cubic_cut.py` — [An explicit weight-nine obstruction and the lift through cut quotient 94](experiments/composed_cubic_cut.md).
- `experiments/cubic_signed_profiles.py` — [What signed fiber profiles detect](experiments/cubic_signed_profiles.md).
- `experiments/whitehead_cut_squares.py` — [Whitehead squares from complementary cuts](experiments/whitehead_cut_squares.md).
- `experiments/degenerate_counterexample.py` — A matrix example separating selected filler recovery from filler uniqueness. See [degenerate_counterexample](experiments/degenerate_counterexample.md).
- `experiments/dendroidal_representable_chains.py` — Signed chain matrices for two finite dendroidal representables, their boundaries, and relative boundary quotients. See [dendroidal_representable_chains](experiments/dendroidal_representable_chains.md).
- `experiments/discrepancy_test.py` — Sampled reconstruction comparisons with tabular and plot outputs. See [discrepancy_test](experiments/discrepancy_test.md).
- `experiments/examples_range_tensors.py` — Fixed range-tensor horn, degeneracy, and filler comparisons. See [examples_range_tensors](experiments/examples_range_tensors.md).
- `experiments/filler_combinatorics.py` — Symbolic comparison of uncovered horn coordinates and Moore filler corrections. See [filler_combinatorics](experiments/filler_combinatorics.md).
- `experiments/filtered_sphere_fibers.py` — Enumerates ordered Magnus coefficients after free simplicial group faces and computes a weight-two Curtis differential. See [the filtered fiber experiment](experiments/filtered_sphere_fibers.md).
- `experiments/fixed_index_face_independence.py` — Floating-point rank checks on surviving coordinate images of each face. See [fixed_index_face_independence](experiments/fixed_index_face_independence.md).
- `experiments/g115_g117_full_enumeration.py` — Exact mod-two boundary-rank histograms for all 720 labelings of each graph. See [g115_g117_full_enumeration](experiments/g115_g117_full_enumeration.md).
- `experiments/homology_basis.py` — Exact normalized homology of tensor-generated submodules and sparse graph representations. See [homology_basis](experiments/homology_basis.md).
- `experiments/homotopy_constraint_verification.py` — Comparison of horn-support tuples with the common kernel of included faces. See [homotopy_constraint_verification](experiments/homotopy_constraint_verification.md).
- `experiments/homotopy_constraint_verification_with_independence_test.py` — The horn-support diagnostic with separate face-image independence tests. See [homotopy_constraint_verification_with_independence_test](experiments/homotopy_constraint_verification_with_independence_test.md).
- `experiments/horn_map_reduce.py` — Dask enumeration of coordinates absent from the included horn faces. See [horn_map_reduce](experiments/horn_map_reduce.md).
- `experiments/hypergraph_homology.py` — Exact embedded and closure homology of fixed hypergraphs, with optional lifted representatives. See [hypergraph_homology](experiments/hypergraph_homology.md).
- `experiments/integer_linalg_benchmarks.py` — Reproducible coefficient-growth and uninstrumented timing benchmarks for column HNF, Smith normal form, and integral kernels. See [integer_linalg_benchmarks](experiments/integer_linalg_benchmarks.md).
- `experiments/interleaved_graph_paths.py` — Counts vertex orders giving an interleaved adjacency boundary of full rank for the Petersen, rook, and Shrikhande graphs. See [interleaved_graph_paths](experiments/interleaved_graph_paths.md).
- `experiments/interleaved_rank_distributions.py` — Counts all vertex orders by the mod-two adjacency boundary rank after insertion of isolated vertices for the Petersen, rook, and Shrikhande graphs. See [interleaved_rank_distributions](experiments/interleaved_rank_distributions.md).
- `experiments/kernel_sequences.py` — Universal kernel matrices, sparse kernel realization, quotient-isomorphism lifts, and capacity obstructions. See [kernel_sequences](experiments/kernel_sequences.md).
- `experiments/loss_experiment.py` — Reconstruction-loss distributions over 10,000 random-matrix trials. See [loss_experiment](experiments/loss_experiment.md).
- `experiments/matrix_boundary_homotopy_identity.py` — Signed and mod-two boundary checks under induced vertex permutations. See [matrix_boundary_homotopy_identity](experiments/matrix_boundary_homotopy_identity.md).
- `experiments/n_cycle_conjugation.py` — Cyclic relabeling and signed or mod-two boundary comparisons. See [n_cycle_conjugation](experiments/n_cycle_conjugation.md).
- `experiments/n_hypergroupoid_conjecture.py` — Checked Moore fillers and the full-module horn-kernel criterion on seeded tensor samples. See [n_hypergroupoid_conjecture](experiments/n_hypergroupoid_conjecture.md).
- `experiments/normalized_moore_complex_homology.py` — Exact homology of normalized quotients by the included horn faces. See [normalized_moore_complex_homology](experiments/normalized_moore_complex_homology.md).
- `experiments/notebooks/Homology_calculation.ipynb` — Symbolic matrix boundary, preimage equations, and kernel comparisons. See [the notebook guide](experiments/tensor_boundary_notebooks.md).
- `experiments/notebooks/cocalc_compatible_tensor_ops.ipynb` — Shared symbolic horn, rank, and degeneracy examples. See [the notebook guide](api/sagemath_compatible_tensor_ops.md).
- `experiments/notebooks/homology_syzygy.ipynb` — Symbolic equations for a matrix preimage. See [the notebook guide](experiments/tensor_boundary_notebooks.md).
- `experiments/notebooks/homology_syzygy_fixed.ipynb` — Polynomial-ring setup and symbolic preimage equations. See [the notebook guide](experiments/tensor_boundary_notebooks.md).
- `experiments/notebooks/section_6_2_eta_delta_boundary_check.ipynb` — Integer column-space membership for a word-deletion boundary. See [the notebook guide](experiments/tensor_boundary_notebooks.md).
- `experiments/notebooks/petersen_coset_enumeration.ipynb` — SageMath notebook and script for Petersen permutation cosets. See [petersen_coset_enumeration](experiments/petersen_coset_enumeration.md).
- `experiments/notebooks/petersen_coset_enumeration.sage` — SageMath notebook and script for Petersen permutation cosets. See [petersen_coset_enumeration](experiments/petersen_coset_enumeration.md).
- `experiments/permutation_statistics.py` — Command-line cycle statistics and plots with bounded power tests. See [permutation_statistics](experiments/permutation_statistics.md).
- `experiments/petersen_brd_right_cosets.py` — Exact Petersen deletion-boundary ranks from 30,240 distinct adjacency matrices. See [petersen_brd_right_cosets](experiments/petersen_brd_right_cosets.md).
- `experiments/prime_weight_tensor_lie.py` — [Weight-five Lie homology at five](experiments/prime_weight_tensor_lie.md).
- `experiments/random_zero_one_mask_cocycle_test.py` — Seeded checks of boundary linearity and cycles after masking and relabeling. See [random_zero_one_mask_cocycle_test](experiments/random_zero_one_mask_cocycle_test.md).
- `experiments/sagemath_compatible_tensor_ops.py` — Demonstration of the package's SageMath or SymPy symbolic backend. See [sagemath_compatible_tensor_ops](api/sagemath_compatible_tensor_ops.md).
- `experiments/sagemath_normalized_tensor_homology.py` — Exact tensor and relative horn homology over rational or prime fields using SymPy. See [sagemath_normalized_tensor_homology](experiments/sagemath_normalized_tensor_homology.md).
- `experiments/shape_generator.py` — Bounded shape enumeration ordered by degree, axis count, and offset sum. See [shape_generator](experiments/shape_generator.md).
- `experiments/simplicial_permutation_group.py` — Finite checks of cycle deletion under vertex removal. See [simplicial_permutation_group](experiments/simplicial_permutation_group.md).
- `experiments/sphere_adams_comparison.py` — Verifies the chart inputs for four unstable sphere groups and a fifth group order at two. See [the comparison guide](experiments/sphere_adams_comparison.md).
- `experiments/sphere_tensor_fibers.py` — Counts normalized tensor words by fibers, checks signed marked-face coefficients, and verifies two torsion cycles in Lie powers. See [the fiber experiment](experiments/sphere_tensor_fibers.md).
- `experiments/tensor_lie_comparisons.py` — [First cohomology with Lie coefficients](experiments/tensor_lie_comparisons.md).
- `experiments/three_by_three_kernels.py` — Enumerates all 512 binary three-by-three matrices and counts the degree-zero kernel planes on the maximal-rank locus. See [three_by_three_kernels](experiments/three_by_three_kernels.md).
- `experiments/three_vertex_tensor_horn.py` — Computes the rank and cokernel of an inner horn restriction on a three-vertex tree. See [three_vertex_tensor_horn](experiments/three_vertex_tensor_horn.md).
- `experiments/two_vertex_tensor_horn.py` — Computes the two-axis tensor horn on a two-vertex tree and the kernel and cokernel of restriction to the omitted face. See [two_vertex_tensor_horn](experiments/two_vertex_tensor_horn.md).
- `experiments/verify_degenerate_preference.py` — Finite checks of the algorithm's degenerate filler selection. See [verify_degenerate_preference](experiments/verify_degenerate_preference.md).
- `experiments/verify_injective_face_map.py` — Injectivity checks on coordinate tensors surviving a fixed face. See [verify_injective_face_map](experiments/verify_injective_face_map.md).

## Stored studies

- `experiments/results/integral_tensor_homology/fiber_results.json` — [Normalized lattices, example witnesses and homology histograms](experiments/fiber_experiments.md).
- `experiments/results/integral_tensor_homology/occupancy_6_4_results.json` — [Full occupancy complexes](experiments/occupancy_6_4.md).
- `experiments/results/integral_tensor_homology/occupancy_13_5_results.json` — [Two-profile example with 96,096,000 source functions](experiments/occupancy_compression.md).
- `experiments/results/fiber_enumeration_geometry/reference_n8.json` — Exact fiber enumeration through length eight, including independent raw mesh checks. See [fiber_enumeration_geometry](experiments/fiber_enumeration_geometry.md).
- `experiments/results/tensor_boundary_geometry/reference.json` — Exact boundary, operator-tensor, Smith-form, and seeded Hermitian checks. See [tensor_boundary_geometry](experiments/tensor_boundary_geometry.md).
- `experiments/results/convex_boundary_study/signal1.csv` — Per-run results for the indicated signal level. See [convex_boundary_study](experiments/convex_boundary_study.md).
- `experiments/results/convex_boundary_study/signal1.json` — Protocol, diagnostics, and summaries for the indicated signal level. See [convex_boundary_study](experiments/convex_boundary_study.md).
- `experiments/results/convex_boundary_study/signal2.csv` — Per-run results for the indicated signal level. See [convex_boundary_study](experiments/convex_boundary_study.md).
- `experiments/results/convex_boundary_study/signal2.json` — Protocol, diagnostics, and summaries for the indicated signal level. See [convex_boundary_study](experiments/convex_boundary_study.md).

## Other artifacts

- `experiments/results/loss_experiment/experiment_results.csv` — Shape, reconstruction-loss, and test statistics using one fixed comparison array per shape.
- `experiments/results/sagemath_compatible_tensor_ops/output.txt` — Stored symbolic horn and filler comparisons beginning with shape (3,3).
- `experiments/results/permutation_statistics/figures/diagonal_vs_properties.png` — Summary figure. See [permutation_statistics](experiments/permutation_statistics.md).
- `experiments/results/discrepancy_test/figures/discrepancy_analysis.png` — Summary figure. See [discrepancy_test](experiments/discrepancy_test.md).
- `experiments/results/permutation_statistics/figures/properties_by_size.png` — Summary figure. See [permutation_statistics](experiments/permutation_statistics.md).
- `experiments/results/permutation_statistics/figures/properties_vs_similarity.png` — Summary figure. See [permutation_statistics](experiments/permutation_statistics.md).
- `experiments/results/permutation_statistics/figures/similarity_distribution.png` — Summary figure. See [permutation_statistics](experiments/permutation_statistics.md).

## Diagnostic logs

- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_21-18-47.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_21-34-07.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_21-41-12.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_21-55-05.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_22-06-50.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_23-02-26.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-24_23-04-28.txt` — Finite-difference analysis output dated 2025-06-24. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-28_13-24-12.txt` — Finite-difference analysis output dated 2025-06-28. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-28_13-45-56.txt` — Finite-difference analysis output dated 2025-06-28. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-28_13-47-00.txt` — Finite-difference analysis output dated 2025-06-28. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-28_13-48-00.txt` — Finite-difference analysis output dated 2025-06-28. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/finite_difference_analysis/logs/analysis_log_2025-06-28_19-36-46.txt` — Finite-difference analysis output dated 2025-06-28. See [the analysis helpers](experiments/finite_difference_analysis.md).
- `experiments/results/verify_injective_face_map/logs/injective_out.txt` — Coordinate-face injectivity output. See [the face-map guide](experiments/verify_injective_face_map.md).

## Cospectral graph studies

The [degree-word guide](experiments/cospectral_degree_fibers.md) and the [paired boundary-rank guide](experiments/paired_boundary_ranks.md) give reproduction commands and identify which orders enter each count.

### Degree words and occupations

- `experiments/cospectral_degree_fibers/degree_occupations.cpp` — Evaluates the signed Hamiltonian sums giving occupation counts modulo 13.
- `experiments/cospectral_degree_fibers/hamilton.cpp` — Counts ordered Hamiltonian paths and undirected Hamiltonian cycles.
- `experiments/cospectral_degree_fibers/trees17.py` — Enumerates matchings and degree-constrained walks on two 17-vertex trees. [Guide](experiments/trees17.md).
- `experiments/cospectral_degree_fibers/verify.py` — Recomputes the fifteen-graph degree-word census and checks the four-step boundary counts. [Guide](experiments/verify.md).

### Degree-word results

- `experiments/results/cospectral_degree_fibers/census.csv` — Degree-word, clique, and four-step boundary counts for the fifteen graphs.
- `experiments/results/cospectral_degree_fibers/hamilton.txt` — Hamiltonian paths and cycles for both Latin square graphs.
- `experiments/results/cospectral_degree_fibers/occupations.txt` — Exact signed sums and residues for walks visiting each vertex twelve times.
- `experiments/results/cospectral_degree_fibers/sr251256.g6` — McKay's fifteen strongly regular graphs with parameters (25,12,5,6), in graph6 format.
- `experiments/results/cospectral_degree_fibers/trees.txt` — Matching counts and degree-constrained walk counts for the 17-vertex trees.

### Paired boundary-rank experiments

- `experiments/paired_boundary_ranks/affine25.cpp` — Computes ranks on the 12,000 affine images of the row-major order.
- `experiments/paired_boundary_ranks/census/induced.cpp` — Checks rank-zero counts on closed six-step walks by counting induced subgraphs.
- `experiments/paired_boundary_ranks/census/induced_profiles.cpp` — Enumerates induced subgraphs on three through six vertices as a benchmark for separation.
- `experiments/paired_boundary_ranks/census/local_boundary.py` — Enumerates the 120 orders of the five common neighbors of each edge. [Guide](experiments/local_boundary.md).
- `experiments/paired_boundary_ranks/census/six_orders.cpp` — Computes ordinary and inserted ranks for all ordered six-tuples of distinct vertices.
- `experiments/paired_boundary_ranks/census/walk.cpp` — Counts ordinary ranks on closed walks of a prescribed length, allowing repeated vertices.
- `experiments/paired_boundary_ranks/check_results.py` — Checks the retained distributions, marginals, orbit sizes, and census totals. [Guide](experiments/check_results.md).
- `experiments/paired_boundary_ranks/common_actions.py` — Enumerates the common automorphisms under two identifications of the Latin squares. [Guide](experiments/common_actions.md).
- `experiments/paired_boundary_ranks/common_walks.cpp` — Counts joint ranks for closed walks admissible in both graphs.
- `experiments/paired_boundary_ranks/comparison/README.md` — Catalog inputs and reproduction commands for the cross-family comparison.
- `experiments/paired_boundary_ranks/comparison/compare.cpp` — Compares six-vertex and seven-vertex rank counts with induced cycle counts.
- `experiments/paired_boundary_ranks/comparison/paired_alignments.cpp` — Tests joint ranks for two alignments of a cospectral graph pair on six vertices.
- `experiments/paired_boundary_ranks/cyclic_orders.cpp` — Enumerates full orders assembled from the orbits of the common cyclic group.
- `experiments/paired_boundary_ranks/lines/audit.py` — Checks elimination within clique blocks against direct boundary evaluation. [Guide](experiments/audit.md).
- `experiments/paired_boundary_ranks/lines/check_joint_max.py` — Counts orders giving full rank in either or both Latin square graphs. [Guide](experiments/check_joint_max.md).
- `experiments/paired_boundary_ranks/lines/joint.cpp` — Enumerates the joint distribution after insertion for consecutive row or column blocks.
- `experiments/paired_boundary_ranks/supplement/sample.cpp` — Samples the ranks in both graphs using four million common shuffled orders by default.
- `experiments/paired_boundary_ranks/trees/tree_rank.cpp` — Counts all inserted ranks on orders of four trees using orientations and their linear extensions.

### Paired boundary-rank results

- `experiments/results/paired_boundary_ranks/affine_ranks.txt` — Marginal and joint rank counts over affine orders.
- `experiments/results/paired_boundary_ranks/census/induced.csv` — Induced subgraph counts determining the rank-zero frequencies of closed six-step walks.
- `experiments/results/paired_boundary_ranks/census/induced_profiles25.csv` — Multiplicity of each induced three- through six-vertex graph in the 25-vertex census.
- `experiments/results/paired_boundary_ranks/census/local_boundary.csv` — Rank frequencies on orders of the common neighbors of an edge.
- `experiments/results/paired_boundary_ranks/census/n6.csv` — Rank frequencies of rooted and oriented closed six-step walks.
- `experiments/results/paired_boundary_ranks/census/six_order_ordinary.csv` — Ordinary rank frequencies of ordered six-tuples in each graph.
- `experiments/results/paired_boundary_ranks/census/six_order_pair.csv` — Joint rank frequencies after insertion for six-tuples in the two Latin square graphs.
- `experiments/results/paired_boundary_ranks/census/six_order_pair_ordinary.csv` — Joint ordinary rank frequencies of the same six-tuples.
- `experiments/results/paired_boundary_ranks/census/six_order_ranks.csv` — Rank frequencies after insertion for ordered six-tuples in each graph.
- `experiments/results/paired_boundary_ranks/common_walks.txt` — Joint frequencies for common closed walks, both labeled and modulo the common group.
- `experiments/results/paired_boundary_ranks/comparison/25.csv` — Six- and seven-vertex rank and induced-cycle counts for the 25-vertex census.
- `experiments/results/paired_boundary_ranks/comparison/26.csv` — Six- and seven-vertex rank and induced-cycle counts for the 26-vertex census.
- `experiments/results/paired_boundary_ranks/comparison/28.csv` — Six- and seven-vertex rank and induced-cycle counts for the 28-vertex census.
- `experiments/results/paired_boundary_ranks/comparison/29.csv` — Six- and seven-vertex rank and induced-cycle counts for the 29-vertex census.
- `experiments/results/paired_boundary_ranks/comparison/sr261034.g6` — McKay's ten graphs with parameters (26,10,3,4).
- `experiments/results/paired_boundary_ranks/comparison/sr281264.g6` — McKay's four graphs with parameters (28,12,6,4).
- `experiments/results/paired_boundary_ranks/comparison/sr291467.g6` — McKay's 41 graphs with parameters (29,14,6,7).
- `experiments/results/paired_boundary_ranks/cyclic_orders.csv` — Joint ordinary and inserted rank frequencies for orders made from cyclic orbits.
- `experiments/results/paired_boundary_ranks/lines/joint.csv` — Joint binary ranks after insertion, tabulated by rank in each graph.
- `experiments/results/paired_boundary_ranks/lines/joint.txt` — Output of the clique-block elimination program for the joint rank table.
- `experiments/results/paired_boundary_ranks/supplement/sample.csv` — Sample frequencies for the four binary ranks from common shuffled orders.
- `experiments/results/paired_boundary_ranks/trees/all_orders.txt` — Exact rank frequencies on all vertex orders of the 17-vertex trees.

## Partition-weight results and review archive

The [result guide](../experiments/results/partition_weight_minima/README.md) distinguishes exact minima, witnesses, lower bounds, and historical review files.

- `experiments/results/partition_weight_minima/OEIS_Partition_Weights_2026-12-17.zip` — [Open file](../experiments/results/partition_weight_minima/OEIS_Partition_Weights_2026-12-17.zip).
- `experiments/results/partition_weight_minima/independent/exact_n3.json` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n3.json).
- `experiments/results/partition_weight_minima/independent/exact_n4.json` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n4.json).
- `experiments/results/partition_weight_minima/independent/exact_n5.json` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n5.json).
- `experiments/results/partition_weight_minima/independent/exact_n6.json` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n6.json).
- `experiments/results/partition_weight_minima/independent/exact_n7_cap355.json` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n7_cap355.json).
- `experiments/results/partition_weight_minima/independent/exact_n7_cap355.log` — [Open file](../experiments/results/partition_weight_minima/independent/exact_n7_cap355.log).
- `experiments/results/partition_weight_minima/primary/compiler.txt` — [Open file](../experiments/results/partition_weight_minima/primary/compiler.txt).
- `experiments/results/partition_weight_minima/primary/recorded_commands.txt` — [Open file](../experiments/results/partition_weight_minima/primary/recorded_commands.txt).
- `experiments/results/partition_weight_minima/primary/s1_bitset.json` — [Open file](../experiments/results/partition_weight_minima/primary/s1_bitset.json).
- `experiments/results/partition_weight_minima/primary/s2_bitset.json` — [Open file](../experiments/results/partition_weight_minima/primary/s2_bitset.json).
- `experiments/results/partition_weight_minima/primary/s3_bitset.json` — [Open file](../experiments/results/partition_weight_minima/primary/s3_bitset.json).
- `experiments/results/partition_weight_minima/primary/s4_bitset.json` — [Open file](../experiments/results/partition_weight_minima/primary/s4_bitset.json).
- `experiments/results/partition_weight_minima/primary/s5_bitset.json` — [Open file](../experiments/results/partition_weight_minima/primary/s5_bitset.json).
- `experiments/results/partition_weight_minima/primary/s6.json` — [Open file](../experiments/results/partition_weight_minima/primary/s6.json).
- `experiments/results/partition_weight_minima/primary/s7.json` — [Open file](../experiments/results/partition_weight_minima/primary/s7.json).
- `experiments/results/partition_weight_minima/primary/s7.log` — [Open file](../experiments/results/partition_weight_minima/primary/s7.log).
- `experiments/results/partition_weight_minima/primary/s8_cap500.json` — [Open file](../experiments/results/partition_weight_minima/primary/s8_cap500.json).
- `experiments/results/partition_weight_minima/primary/s8_cap500.log` — [Open file](../experiments/results/partition_weight_minima/primary/s8_cap500.log).
- `experiments/results/partition_weight_minima/results.json` — [Open file](../experiments/results/partition_weight_minima/results.json).
- `experiments/results/partition_weight_minima/terms.txt` — [Open file](../experiments/results/partition_weight_minima/terms.txt).
- `experiments/results/partition_weight_minima/theory/random8.json` — [Open file](../experiments/results/partition_weight_minima/theory/random8.json).
- `experiments/results/partition_weight_minima/theory/random8.log` — [Open file](../experiments/results/partition_weight_minima/theory/random8.log).
- `experiments/results/partition_weight_minima/values/readings_n1_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n1_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n2_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n2_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n3_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n3_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n4_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n4_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n4_witness2.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n4_witness2.csv).
- `experiments/results/partition_weight_minima/values/readings_n4_witness3.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n4_witness3.csv).
- `experiments/results/partition_weight_minima/values/readings_n5_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n5_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n6_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n6_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n6_witness2.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n6_witness2.csv).
- `experiments/results/partition_weight_minima/values/readings_n7_witness1.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n7_witness1.csv).
- `experiments/results/partition_weight_minima/values/readings_n8_upper_bound.csv` — [Open file](../experiments/results/partition_weight_minima/values/readings_n8_upper_bound.csv).
- `experiments/results/partition_weight_minima/witness_checks.json` — [Open file](../experiments/results/partition_weight_minima/witness_checks.json).
- `experiments/results/partition_weight_minima/README.md` — [Open file](../experiments/results/partition_weight_minima/README.md).

### Repository integration run, 17 December 2026

- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_bitset.json` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_bitset.json).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_bitset.json.stderr.txt` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_bitset.json.stderr.txt).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_direct.json` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_direct.json).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_direct.json.stderr.txt` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_direct.json.stderr.txt).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_sorted.json` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_sorted.json).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_sorted.json.stderr.txt` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/n6_sorted.json.stderr.txt).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/reference_n6.txt` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/reference_n6.txt).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/witness_n7.json` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/witness_n7.json).
- `experiments/results/partition_weight_minima/runs/2026-12-17-integration/witness_n8.json` — [Open file](../experiments/results/partition_weight_minima/runs/2026-12-17-integration/witness_n8.json).
