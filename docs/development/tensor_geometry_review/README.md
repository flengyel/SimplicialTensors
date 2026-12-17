# Tensor geometry review and validation — 17 December 2026

The two mathematical referees checked the five central claim groups independently. A third referee reviewed the mathematical prose. The record preserves their initial findings, peer challenges, dispositions, and replies; the coordinator's [synthesis](synthesis.md) records the final decisions and repairs.

## Versions and identity

The base was commit `1764010f99ca554dd2fc0e5fe1d578c29d052d33`. The fourteen reviewed inputs were frozen before the assignments, with manifest digest

```text
3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4
```

All fourteen files in [SHA256SUMS](SHA256SUMS) occur byte-for-byte at the immutable [initial implementation commit](https://github.com/flengyel/SimplicialTensors/commit/4689da4eff836b98cd767546ed172218c6e13e57). This supplies the reviewed version without duplicating source files in the record. The subsequent documentation corrections were made separately and reviewed by their four file hashes, recorded in [validation.json](validation.json) and the final replies. The initial reports remain unchanged.

To reconstruct the frozen files from a checkout containing the initial commit:

```python
from pathlib import Path
import hashlib
import subprocess

commit = "4689da4eff836b98cd767546ed172218c6e13e57"
record = Path("docs/development/tensor_geometry_review")
destination = Path("/tmp/simplicial-tensor-geometry-review")
for line in (record / "SHA256SUMS").read_text().splitlines():
    digest, path = line.split("  ", 1)
    data = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    assert hashlib.sha256(data).hexdigest() == digest
    target = destination / "snapshot" / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
```

## Assignments and filings

All three seats used separate initial contexts under the same inherited model. No model diversity is claimed. Each personally read the relevant sections of Knuth, Larrabee, and Roberts, *Mathematical Writing*; the mathematical readers also checked the applicable primary-source statements. Peer reports were withheld until the respective initial reports were filed.

| Seat | Agent | Assignment | Initial report | Challenges | Dispositions and replies |
|---|---|---|---|---|---|
| Mathematical 1 | `/root/geometry_referee` | C1–C5, with emphasis on operator tensors and boundary geometry | [mathematical-1.md](mathematical-1.md) | [mathematical-1-challenges.md](mathematical-1-challenges.md) | [mathematical-1-replies.md](mathematical-1-replies.md) |
| Mathematical 2 | `/root/arithmetic_referee` | C1–C5, with emphasis on arithmetic, source hypotheses, and integral lattices | [mathematical-2.md](mathematical-2.md) | [mathematical-2-challenges.md](mathematical-2-challenges.md) | [mathematical-2-replies.md](mathematical-2-replies.md) |
| Writing 1 | `/root/geometry_prose_review` | Complete research note, API guide, and both experiment guides | [writing-1.md](writing-1.md) | [writing-1-challenges.md](writing-1-challenges.md) | [writing-1-replies.md](writing-1-replies.md) |

The central assignments were:

| Claim | Dependency checked by both mathematical seats |
|---|---|
| C1 | Integral splitting of deletion matrices; operator tensor equivalent to a shared label; exact uniform geometric increase with auxiliary factors. |
| C2 | Exact Hodge spectrum and Hermitian norm; finite-place norm one; hypotheses and application of Adelic Theorem A.1(4). |
| C3 | Diagonal lift commutes with faces, unnormalized boundaries, and the Moore differential, but need not commute with degeneracies or the Moore projection. |
| C4 | Integral ambient contraction and unit boundary Smith factors; distinction between Gram torsion, modular Hodge kernels, and homology; subspace and quotient metrics. |
| C5 | A289587 component bijections and fibers; compression fibers; prime-layer series, first occurrence, and exponent formula. |

The initial deadline was 20:32 UTC. All initial filings arrived before it, and that stage closed at 20:29:24 UTC. The peer-challenge deadline was 20:35 UTC. The disposition/reply deadline was 20:38 UTC, with at least three minutes allowed after receipt of a disposition. A stage could close early once all required filings arrived. Participation began at zero; an unanswered required stage without timely notice would deduct one point, with no effect on mathematical weight. Final participation and any missing items are recorded in the synthesis.

## Factual check

[questions.json](questions.json) fixes six determinate factual questions and one random draw, set before the initial filings. After that stage closed, `secrets.SystemRandom().sample` selected Q1, the integral deletion-matrix splitting for shape `(3,4)`. A direct exact construction, without importing repository implementations, gave the identity matrix as the left-inverse composite on each axis. The method, complete matrices, comparison with the filings, and one corrected Python scalar-conversion error are preserved in [spot-check.json](spot-check.json). The full source calculation and the two filed general proofs agree.

## Validation

The installed checkout passed the complete repository suite: **693 passed, 19 skipped** in 29.41 seconds. Eighteen skips concern unavailable SageMath, including five collection skips; one concerns unavailable Dask. A third-party AnyIO plugin emitted a pytest deprecation warning. The new focused suites contributed 57 passing tests. Exact commands, versions, hashes, and the unchanged-code scope are in [validation.json](validation.json).

The retained [fiber report](../../../experiments/results/fiber_enumeration_geometry/reference_n8.json) enumerates through length eight, checks the raw mesh conditions independently through length eight, and performs dense exact Gram/Smith/projector checks through length five. The [boundary report at the reviewed revision](https://github.com/flengyel/SimplicialTensors/blob/55df892e7cfcd3df76745c28af96b222136ba86a/experiments/results/tensor_boundary_geometry/reference.json) covers seven shapes, exact integer and prime-field identities, and seeded complex Hermitian examples. Both mathematical reviewers independently ran additional checks; mathematical referee 2 reproduced both retained reports as parsed JSON.

The reviews verify the stated applications of the external Euclidean and adelic theorems. They do not claim a complete independent audit of those external existence proofs or a general algorithm for evaluating tensor spectral points.
