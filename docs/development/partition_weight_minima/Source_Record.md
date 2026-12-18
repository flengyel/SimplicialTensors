# Source record

The source checks below were made on 17 December 2026 in America/New_York time. This file records access and provenance; it is not OEIS entry text.

## Combinatorial background

Donald E. Knuth, *The Art of Computer Programming*, Volume 4A: *Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011. Section 7.2.1.5 is “Generating all set partitions,” beginning on printed page 415. The title, year, and section were checked from the author's bibliography and Pearson's official front-matter PDF; the source supplement in the writing review gives the access record. The next section begins on p. 440. No claim is made that this book contains the present extremal sequence or its computed values.

- https://www-cs-faculty.stanford.edu/~knuth/taocp.html
- https://ptgmedia.pearsoncmg.com/imprint_downloads/informit/bookreg/9780201038040/9780201038040_v4A_pages_i-16.pdf

The Bell-number cross-reference A000110 was checked against the OEIS's indexed current entry and set-partition index. Its role is the number of partitions to be distinguished.

- https://oeis.org/A000110
- https://oeis.org/wiki/Set_partitions

## Tensor sources

Volker Strassen, “The asymptotic spectrum of tensors,” *Journal für die reine und angewandte Mathematik* **384** (1988), 102–152, DOI 10.1515/crll.1988.384.102. Bibliographic details were checked on the publisher's article page. The publisher also displays a 2009 online release date; that is not the year of the original article. The full article was not available through that page in this session. Its role is historical and conceptual background. The exact laws applied in the explanatory note were checked in the accessible Euclidean source below.

- https://www.degruyterbrill.com/document/doi/10.1515/crll.1988.384.102/html

OpenAI, *Euclidean geometry in the asymptotic spectrum of tensors*, OpenAI Math Release preprint, edition 24 November 2026. The read source is in the public `openai/math` repository, at commit `0a7d702ba75db81ba09de7600adeefcd637588c1`, in `preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex`. The Git blob SHA is `badaa033ae1b8c48848922d57a6ac5d4e6aaebac`. Theorem 1.1, its spectral-point definition, the shared-diagonal normalization, and the graph-tensor discussion were read. The root and two independent reviewers checked their application to the displayed matrix multiplication tensors. This review did not audit the full proof of the external theorem.

- https://github.com/openai/math/blob/0a7d702ba75db81ba09de7600adeefcd637588c1/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex
- https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/README.md

The originating companion in Florian Lengyel's private ReflexiveMathematics repository was read at commit `1674cc803cb072aad3b8f1bec5398aefa3ee50d5c9e95b604b21201b884c198d`, path `manuscript/supplements/Tensor-Geometry-and-Hypergeometric-Summation-v2.tex`, blob SHA `42d042d675876eda0f8ffc3a6709763df5fe7e0cf4fd34e9424af79490498e1a`. Repository metadata confirmed private visibility. It is recorded as provenance rather than offered as a public OEIS reference. The supplied mathematical note defines the construction without requiring access to that repository.

## OEIS instructions

The approved live Style Sheet was dated 11 October 2026, with two pending changes displayed separately. The approved live AI policy was dated 5 December 2026. The root read their complete relevant text in the browser after successful search retrieval did not provide all needed details; the writing referee independently retrieved the policy and style rules. The page `OEIS_sequence_entries` redirected to the Style Sheet. No pending draft policy was substituted for the approved version.

- https://oeis.org/wiki/Style_Sheet
- https://oeis.org/Submit.html
- https://oeis.org/wiki/Use_of_AI_for_OEIS_Submissions
- https://oeis.org/w/index.php?title=Use_of_AI_for_OEIS_Submissions&oldid=1678219
- https://oeis.org/wiki/Overview_of_the_contribution_process

The requirements affecting this preparation are summarized in README.md. The live policies, rather than this dated record, govern any later submission.

## Expository review source

Donald E. Knuth, Tracy Larrabee, and Paul M. Roberts, *Mathematical Writing*, Stanford technical report STAN-CS-88-1193, based on the 1987 course; published by the Mathematical Association of America in 1989. In their initial reviews, all three reviewers personally read relevant parts of Section 1 and Sections 15–17. The writing and computation reviewers also read Section 10; the writing and mathematical reviewers also read Section 4. The mathematical reviewer additionally read Section 10 during the review of revision 2. The scan of the referee handout was inspected where text extraction was poor. The complete work is not redistributed in this package. It guides the review process and is not background literature for the definition of the sequence.

- https://www-cs-faculty.stanford.edu/~knuth/papers/cs1193.pdf
- https://www-cs-faculty.stanford.edu/~knuth/klr.html
