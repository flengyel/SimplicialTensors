# Partition-weight computation results

The [experiment guide](../../../docs/experiments/partition_weight_minima.md)
gives portable commands. The [mathematical note](../../../docs/research/partition_weight_minima.md)
defines the sequence and proves the search reductions.

The exact terms for `n=1,...,7` are `1,2,6,16,39,103,337`.
The eighth value is unknown; the verified bounds are `501 <= a(8) <= 2425`.

## Stored evidence

- [results.json](results.json) records the definition, all sorted minimizing tuples through seven elements, and links to the completed searches.
- [terms.txt](terms.txt) contains the seven exact terms with their indices.
- [witness_checks.json](witness_checks.json) records direct checks of the listed tuples.
- [primary](primary) contains completed searches using the equivalent pair-product statistic.
- [independent](independent) contains completed searches evaluating squared block sums directly.
- [values](values) contains all eleven value tables checked during review.
- [theory](theory) records the eight-element witness found before the independent feasibility check.
- New runs belong under `runs/`; they must not overwrite these reference results.

The recorded command log includes the original temporary working directory.
It is historical provenance. Use the repository-relative commands in the
experiment guide for a new run. Likewise, the private manuscript URL in
`results.json` identifies the origin of the question; access to that source
is unnecessary because the public mathematical note states the complete
definition and tensor construction.

## Original reviewed package

[OEIS_Partition_Weights_2026-12-17.zip](OEIS_Partition_Weights_2026-12-17.zip)
is the unchanged package saved after the mathematical, computational, and
writing reviews. Its SHA-256 is
`e3bf224f432e46030648212a621c7e2c4809c2af596f99cf8ddf55c0f512ffbb`.
It contains the complete review history, frozen drafts, programs, results,
and a manifest covering 212 files. Earlier drafts inside that archive are
historical versions, not the current OEIS worksheet.

The [integration manifest](../../../docs/development/partition_weight_minima/integration_manifest.json)
maps the final reviewed files to their repository locations and records the
small documentation and metadata changes required by the repository layout.
The executable sources, mathematical note, author worksheet, final referee
reports, and numerical outputs retain their reviewed bytes. Only the result
summary's provenance and document paths have been adapted.
