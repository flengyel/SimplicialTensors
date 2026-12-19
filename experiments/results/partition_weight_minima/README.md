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
experiment guide for a new run. The source link in `results.json` points to
the public definition and tensor construction.

## Public review archive

[OEIS_Partition_Weights_2026-12-17.zip](OEIS_Partition_Weights_2026-12-17.zip)
contains the programs, computations, drafts and referee reports. The public
copy redacts source identifiers in 16 files. Its SHA-256 is
`0ccd92e310e6a475962619055b21acf91aabf56964dd762fa93633ce93fe8b94`.
Use the top-level MANIFEST_SHA256.json for this copy. PUBLIC_COPY.md identifies
the edited files and lists their original hashes. The review records refer to
the versions seen by the reviewers.

The [integration manifest](../../../docs/development/partition_weight_minima/integration_manifest.json)
gives the reviewed and installed hashes, together with the public archive
hashes for entries that differ. The numerical data, programs, mathematical
note, worksheet and final referee reports retain their reviewed contents.
