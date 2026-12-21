# Batch 7 coordinator review

**Accept the fixes for the reported worker failures and the SagePod procedure.** The [report](Gemini4-Neon-Batch7-Report.md) needs two corrections to the revision record. One additional consistency check remains open. A worker can report fewer bits than its input already contains. [Batch 8](Gemini4-Nano-Batch8.md) covers that case and a separate check of the sphere calculations.

## Which revisions passed

I followed the first parents from [the report commit](https://github.com/flengyel/SimplicialTensors/commit/97471ec9a7e3a0b41a4d14528e37cedf921f6008). The [implementation diff](https://github.com/flengyel/SimplicialTensors/compare/85f3f3e60b0378e7b081b7c030a707ed28f22646...1a655592fb59c3bdc8c91f12938c0df4cd79734b) covers four files, with 924 insertions and 88 deletions. The report commit adds only the report. All four implementation files match at the two tips.

| Role | Git revision |
| --- | --- |
| Assignment | `85f3f3e60b0378e7b081b7c030a707ed28f22646` |
| Driver and tests | `d885ff74392f3637e34ff93253274ebf62666194` |
| Benchmark guide | [d6985f8f106f280b8d558c54564921ed1e7fc464](https://github.com/flengyel/SimplicialTensors/commit/d6985f8f106f280b8d558c54564921ed1e7fc464) |
| WSL2 guide and final implementation | `1a655592fb59c3bdc8c91f12938c0df4cd79734b` |
| Report | `97471ec9a7e3a0b41a4d14528e37cedf921f6008` |

1. The report's second topic commit has the correct seven-character prefix and an erroneous suffix. The table gives the actual parent of `1a65559`.
2. Section 4 attributes the 292.06-second core run to `0959a62`. GitHub could not resolve that ID. Count the 284.33-second detached replay as the reported WSL2 run at `1a65559`. Its result was 1,025 passes, 25 skips and 186 passing subtests. No second WSL2 core run at that exact revision is established.

The retrieved report's SHA-256 is `863214535bfd6266527038af59c685dc353d2067c638d2271e7b94528f703c58`. [Actions run 50726381673](https://github.com/flengyel/SimplicialTensors/actions/runs/50726381673) passed all seven jobs at `97471ec`, including Python 3.10 through 3.13, quality, optional tests and wheel checks. I found no separate push run at `1a65559`.

## Independent checks

I used CPython 3.12.16 on Linux with a partial source snapshot assembled from GitHub files. The 60 benchmark tests and ten sphere comparison tests passed. I also ran the chart comparison against all seven pinned files. The full WSL2 suite, separate optional suite, wheel installations and SagePod run are Gemini's evidence. I did not repeat those environments.

- The original growth and timing replies for the matrix $(3)$ passed. All eight [single-field mutations](Gemini4-Neon-Batch6-Review.md#remaining-worker-failures) gave exit 1, `worker_error`, no positive verification and the validation stage. Invalid UTF-8 and malformed JSON gave the parse stage. The CLI tests also cover the two surrounding valid records and saved output. In the [guide](../experiments/integer_linalg_benchmarks.md), distinguish the 401-digit decimal integer $10^{400}$ in a timing list from invalid JSON. Here decoding succeeds and validation rejects the conversion to a finite float.
- Without an installed package or `PYTHONPATH`, all three entry-point subprocesses in `test_homology.py` failed to import `simplicial_tensors`. With the [documented archive path](wsl2_development.md#optional-sagemath-replay-with-sagepod), the same nine files gave 131 passes and 18 Sage skips in my core environment. The reported 250 passes under SageMath 10.10 include overlapping tests and additional tests from modules skipped at collection. Keep these totals separate.
- I reran the [benchmark driver](../../experiments/integer_linalg_benchmarks.py) from `1a65559` with both historical modules. I checked the driver and module bytes against GitHub by SHA-256. The historical copies were source snapshots, so this run does not attest to their Git worktrees. All 120 growth records, 120 timing records with 360 individual verifications, and two bounded Hermite probes passed. Only provenance, elapsed times, medians and RSS differed from my Batch 6 replay. I checked the nine dense rows and both probe rows against the deterministic measurements, and recomputed all 18 displayed medians from the printed samples.

The three dense Hermite working peaks fell from 4,824, 11,879 and 17,217 bits to 354, 356 and 380 bits. This gives no uniform timing improvement. For seed 20261219 the report's Hermite median rose from 31.74 to 88.37 ms. The tests of the full integral kernel, including rejection of an index-two sublattice, remain in place. No change to the normal-form algorithms is warranted by this review.

## One remaining issue with the reported peaks

I generated the growth record for `build_dense_cases((3,), (1,))[0]` and `integral_kernel` with the observer enabled. The input is $(3)$, the initial right transform is $(1)$ and the returned kernel has shape $1\times0$. The initial bit lengths are 2 and 1. The kernel's final bit length is 0.

With a temporary worker, changing only `peaks.working` to 0 or only `peaks.right` to 0 still produced exit 0 and `completed`. The validator also accepted `peaks.working = 1`. For Hermite and Smith separately, changing only `finals.form` to 99 passed validation against a two-bit working peak. These are impossible reports. I checked the proposed inequalities on all 122 growth and probe records from my replay and found no violations.

The returned kernel basis needs a different comparison. It consists of columns of the right transform. For the zero $3\times4$ matrix the working peak is 0 and the identity kernel basis needs 1 bit. Compare that basis with the peak of the right transform. A blanket bound by the working peak would reject a valid result.
