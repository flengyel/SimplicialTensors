# OEIS search record

Date: 17 December 2026 (America/New_York).

## Exact sequence being sought

For n >= 1, let a(n) be the least sum of n positive integer weights such that
the sums of squared block sums are different for every two distinct set
partitions of the n labeled positions. The verified initial terms are

    1, 2, 6, 16, 39, 103, 337

The original tensor formulation assumes n >= 2; including a(1)=1 supplies
the natural one-label extension. The empty convention would give a(0)=0.

## Direct OEIS searches

The following queries were performed in the live OEIS search interface. Each
returned: "Sorry, but the terms do not match anything in the table."

- [1,2,6,16,39,103](https://oeis.org/search?q=1%2C2%2C6%2C16%2C39%2C103)
- [2,6,16,39,103](https://oeis.org/search?q=2%2C6%2C16%2C39%2C103&go=Search)
- [6,16,39,103,337](https://oeis.org/search?q=6%2C16%2C39%2C103%2C337&go=Search)

The first two live pages displayed the database update time 17 December 2026,
21:43 EST, and 402,919 sequences. These observations concern the live search
results on this date; they do not establish that an equivalent construction
has never appeared under a different formulation or with fewer terms.

## Partial matches rejected

| OEIS entry | Matching substring with next term | Reason for rejection |
|---|---|---|
| [A273348](https://oeis.org/A273348) | 2,6,16,39,92 | The next minimum is 103. |
| [A198951](https://oeis.org/A198951) | 1,2,6,16,39,99 | The next minimum is 103. |
| [A159341](https://oeis.org/A159341), [A159342](https://oeis.org/A159342), [A159343](https://oeis.org/A159343) | 6,16,39,89 | The next minimum is 103; the preceding term also differs. |
| [A188442](https://oeis.org/A188442) | 6,16,39,103,269 | The next minimum is 337; the preceding aligned term is 3 rather than 2. |
| [A168317](https://oeis.org/A168317) | 6,16,39,103,263 | The next minimum is 337; the preceding aligned term is 3 rather than 2. |

Additional searches used "set partitions", "sum of squares", "distinct
weights", "partition distinguishing", "separating weights", "quadratic",
and "dissociated". No entry for the defining extremal problem was located.

Conclusion: no matching OEIS entry located. No OEIS submission was made.

## Source of the definition

Florian Lengyel, *Tensor Geometry, Hypergeometric Summation, and Reflexive
Mathematics*, version 2 (17 December 2026), subsection "One experiment with
repetitions" and proposition "One Euclidean price after replication".

[Private manuscript provenance](https://github.com/flengyel/ReflexiveMathematics/blob/1674cc803cb072aad3b8f1bec5398aefa3ee50d5c9e95b604b21201b884c198d/manuscript/supplements/Tensor-Geometry-and-Hypergeometric-Summation-v2.tex).

The repository above is private. This URL records provenance, not a required public reference. The [self-contained mathematical note](../../research/partition_weight_minima.md) supplies the definition and tensor construction.
