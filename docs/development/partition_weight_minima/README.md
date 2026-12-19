# Partition-weight review and OEIS preparation

This directory records the review and OEIS preparation for the minimum total
positive integer weight distinguishing all set partitions by squared block
sums. The [research note](../../research/partition_weight_minima.md) supplies
the complete definition and proofs; the [experiment guide](../../experiments/partition_weight_minima.md)
supplies executable commands and their interpretation.

The exact terms through seven elements are `1,2,6,16,39,103,337`.
For eight elements, only `501 <= a(8) <= 2425` is established.

## Reviewed materials

- [OEIS author worksheet](OEIS_Author_Worksheet.txt): proposed fields, seven exact terms, examples, literature references, and a self-contained Python program.
- [OEIS search record](OEIS_Search_Record.md): dated searches and rejected partial matches; no claim of novelty.
- [Source record](Source_Record.md): literature, the definition of the sequence and OEIS policy checks.
- [Review overview](Review_Record.md): the independent assignments, computations, corrections, and scope of acceptance.
- [Mathematical referee's final report](final_reviews/mathematical-1-final.md).
- [Computation referee's final report](final_reviews/computation-1-final.md).
- [Mathematical writing referee's final report](final_reviews/writing-1-final.md).
- [Original review closure](review_closure.json): the accepted files and their hashes.

All three reviewers accepted the corrected final version, with no maintained
objection. Their review establishes the stated finite computations and checks
the tensor interpretation as an application of the cited theorem. It does not
claim to audit the external preprint's full proof, certify novelty, or provide
OEIS editorial acceptance.

The copied reviews, review overview, and closure retain their original bytes.
Paths and hashes in those records refer to the reviewed package.
The [public ZIP](../../../experiments/results/partition_weight_minima/OEIS_Partition_Weights_2026-12-17.zip)
redacts source identifiers in 16 files. Its PUBLIC_COPY.md lists the edits,
and its top-level MANIFEST_SHA256.json covers the public files.
The [integration manifest](integration_manifest.json) maps the reviewed
files to the public copies and the installed versions.

## OEIS status and requirements

No OEIS submission has been made and no A-number has been assigned.
The worksheet is preparation for human review. Its COMMENTS field is empty.

The official [Style Sheet](https://oeis.org/wiki/Style_Sheet),
[submission page](https://oeis.org/Submit.html), and
[AI policy](https://oeis.org/wiki/Use_of_AI_for_OEIS_Submissions) were checked
on 17 December 2026. The approved AI-policy revision was dated 5 December 2026;
its [permanent revision](https://oeis.org/w/index.php?title=Use_of_AI_for_OEIS_Submissions&oldid=1678219)
is recorded for provenance. The live policies govern any later submission.

The worksheet states the positive-integer domain and all quantifiers, uses
ASCII notation, supplies seven exact terms and worked examples, and includes
a self-contained standard-library program. Its offset is `1,2`: the sequence
starts at index 1, and its second displayed term is the first greater than 1.
The bounds for the eighth term are not sequence data. Literature references
support the background and tensor interpretation, not a claim that these
extremal values were previously published.

The AI policy prohibits AI-generated full COMMENTS text and AI-generated
editorial replies. It leaves the human submitter responsible for correctness
and understanding any submitted program. The separate mathematical note is
explanatory material, not a prepared COMMENTS field. Actual OEIS submission,
account actions, and agreement to its contributor license remain outside
this repository commit.

## Repository integration

The code is under `experiments/partition_weight_minima/`, numerical records
and the public review archive under
`experiments/results/partition_weight_minima/`, and the research note under
`docs/research/`. This follows the repository's AGENTS.md and GUIDELINES.md.
The executable sources and mathematical results are unchanged from the
accepted package. Repository-relative document paths and explanations of
historical provenance were adapted for publication.

The original [integration validation](integration_validation.json) records checks of
source identity, the archive manifest, relative links and metadata paths,
the portable commands, and fresh checks of the seven- and eight-element
witnesses. The earlier complete searches are retained as reviewed evidence;
their timing figures are not claimed as new integration runs.
