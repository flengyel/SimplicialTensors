# Mathematical referee 1: peer-challenge stage

**C1–C5 remain accepted.** Reading `mathematical-2.md` and `writing-1.md` after the independent stage closed produced no challenge to their substantive assessment of the frozen mathematics. One small proposed-repair qualification and one correction to my own computational provenance are recorded below. The proposed-repair qualification has been accepted by referee 2.

This record concerns manifest SHA-256 `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4`. The initial report remains unchanged, SHA-256 `e4c1d9c9aa2b5d0fd6be8986770e799c5cb6dd1c334bc2724df9e2e3ee85e4c7`. Both peer reports were read only after the coordinator closed independent filing at 20:29:24 UTC. The subsequently published commit does not change the snapshot identity or this assessment.

## Stable index for the initial minor revisions

The following identifiers refer to the three numbered requests already present in the initial report; they do not add or rewrite findings.

| Stable identifier | Initial request | Scope |
|---|---|---|
| mathematical-1/F1 | Harmonize binary `G` and natural-log `H=(ln 2)G` across the note and linked guides. | Documentation consistency; no numerical formula changes. |
| mathematical-1/F2 | Identify the geometric functional supplied by Adelic A.1 when invoking its operation bound. | Source-choice and quantifier clarity; the existing inequality follows from the shared-label restriction proof. |
| mathematical-1/F3 | Name Petar Kozomora and the title of the December 2026 A289587 proof in the guide. | Bibliographic identification; the cited source supports the claims. |

## Review of mathematical-2.md

**Attributed no-challenge:** referee 2's conclusions and proofs for C1–C5 agree with my independently filed arguments. In particular, the positive-characteristic split maps, arbitrary idle legs in the geometric bound, the minimum-offset role in the Hodge calculation, the every-supported-functional scope of A.1(4), and the distinction between quotient lifts and quotient metrics are justified. Referee 2's R1 and R3 are valid minor clarifications. The example using the same lift `e_1` with two different relation subspaces correctly demonstrates that lifts alone do not determine a quotient metric.

### mathematical-1/CH1 — scope of mathematical-2/R2's proposed basis condition

The proposed equation

`rank[R_p L_p] = rank(R_p) + number_of_columns(L_p)`

ensures that the columns of `L_p` are independent modulo the relation space. It does not alone ensure that they span the entire quotient. For example, in `V=C^3`, take `R=e_1` and `L=e_2`. The displayed rank equation holds, but `V/im(R)` is two-dimensional and the `e_3` direction is missing. Formula (19) still gives the metric on the represented subspace; the equation alone is therefore not a complete standalone quotient-basis condition.

The original note already speaks of representatives of quotient coordinates, so this is a qualification of the proposed clarification, not a counterexample to the note. The precise short repair is:

> Let the columns of `L_p` project to a basis of `V_p/im(R_p)`.

Alternatively require both `im[R_p L_p]=V_p` and the displayed rank condition. Referee 2 accepted this refinement in the peer exchange and will record it under the existing identifier mathematical-2/R2. **Disposition: resolved; minor wording refinement.**

### Correction to my own initial computational description

Referee 2's CH1 correctly observed that the retained `reference_n8.json` already records `max_n=8, mesh_max=8`. I independently reread its parameter block. My initial phrase “extending the retained default raw mesh scan by one length” should read **“extending the documented default raw mesh scan by one length.”** The documented default is seven; both the retained JSON and my independent run check eight. This correction changes neither a numerical result nor any claim of independent execution. The initial filing remains preserved. **Disposition: accepted correction.**

## Review of writing-1.md

**Attributed no-challenge:** the writing referee's F1–F4 and their proposed replacement wording preserve the mathematical hypotheses and conclusions.

- F1 correctly identifies a conflict among the linked project documents, while acknowledging that the external Euclidean source itself uses `H` in binary units. Replacing the geometric functional in the guides by `G`, including every occurrence inside the exponential in the sum bound, fixes the issue without changing any price.
- F2 correctly names the set of distinct sites, retaining coincident-site grouping rather than silently assuming distinct axes occupy distinct sites.
- F3 defines the previously inferable counting coefficients without changing the classes or series. The empty and low-degree conventions remain consistent.
- F4 correctly states a pointwise bound for each supported local functional, including arbitrary idle legs and inputs over the completion. It must be combined with mathematical-1/F2 or mathematical-2/R1's identification of the source geometric functional; no expectation belongs in (11).

The recommendation to retain the present organization is supported by the actual dependency order: shared-label restrictions give the geometric increase, the norm calculation supplies the remaining local term, and the integral contraction independently supplies exactness. The examples separating Moore kernels from projection, Gram cokernels from homology, and separate norm sharpness from joint price sharpness each prevent a specific invalid inference. No challenge to their retention is warranted.

## Coordinator's categorical wording issue

**The proposed repair is mathematically precise:** “have zero Hom spaces between objects in different fibers.” In the intended `F`-linear additive category, a zero morphism always exists between two objects, so “have no morphisms” is literally inaccurate. A zero Hom space means that this zero morphism is the only morphism.

With objects `A_x`, the exact hypothesis is

`Hom(A_x,A_x')=0` whenever `f(x) != f(x')`,

together with `End(A_x) ≅ F` and mutual isomorphism within each fiber. Choosing isomorphisms to one representative in each fiber identifies its endomorphism block with `Mat_(r_y)(F)`. The zero cross-fiber Hom spaces make the total endomorphism algebra the product of these blocks. Thus the repair expresses the intended proof rather than adding a substantive new condition.

If a fully typed sentence is preferred, use:

> In an `F`-linear additive category, the same algebra occurs as the endomorphism algebra of a direct sum of objects that are mutually isomorphic within each fiber, have endomorphism algebra `F`, and have zero Hom spaces between objects in different fibers.

No repository or snapshot source was edited in this stage. The initial recommendation and its stated limitations remain unchanged. Ready for the assigned factual spot-check and owner-response stage.
