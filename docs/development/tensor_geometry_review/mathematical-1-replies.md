# Mathematical referee 1: dispositions, reply, and repair check

**Accept the four documentation repairs.** C1–C5 remain mathematically supported, conditional on the cited tensor-price existence theorems as stated in the initial report. No mathematical blocker remains from my initial findings or the peer exchange. Confidence: High.

The initial report and challenge report are preserved unchanged. This reply concerns the same frozen manifest, SHA-256 `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4`, and the four working-copy documentation diffs inspected against the initial publication commit. No source was edited by this referee.

## Disposition of mathematical-2/CH1

**Sustain the correction.** My initial phrase “extending the retained default raw mesh scan by one length” is inaccurate. The correct phrase is **“extending the documented default raw mesh scan by one length.”**

The frozen fiber guide documents a default `mesh_max=7`; the retained `reference_n8.json` explicitly has `max_n=8, mesh_max=8`. My independently executed run also used those latter parameters. I reread the retained parameter block to confirm referee 2's observation. The correction concerns the description of provenance, not whether that run was performed or whether its results passed. It is recorded here and in the challenge addendum without rewriting the initial report.

## Reply to referee 2's disposition of mathematical-1/CH1

**Accept the disposition; the challenge is resolved.** Referee 2 accepted that the proposed rank equality supplies independence modulo the relation space, while a full quotient-basis condition must also supply spanning. Referee 2's revised wording—“the columns of `L_p` project to a basis of `V_p/im(R_p)`”—states both requirements.

The working-copy repair implements this distinction: it first says that the columns represent a basis of the quotient, then identifies the displayed rank equality as their independence modulo the relations. The example `R=e_1, L=e_2` in `C^3` no longer satisfies the stated basis hypothesis. Consequently the repair covers the omitted spanning condition without changing equation (19), adding a new metric assumption, or suggesting that the original formula was false.

## Final check of the four documentation repairs

I read the complete four-file diff, checked the supplied source conventions against the revised arithmetic wording, and inspected both retained JSON parameter blocks where the new prose describes the recorded runs.

| File | Disposition and reason |
|---|---|
| `docs/api/tensor_geometry.md` | Accepted. It explicitly defines `G` in base-two units and changes the fiber display accordingly. The numerical formula, admissible geometric parameters, and natural-log local-price formulas are unchanged. This resolves mathematical-1/F1 and the corresponding part of writing-1/F1. |
| `docs/experiments/tensor_boundary_geometry.md` | Accepted. All geometric functional occurrences in the changed displays now use `G`, including the direct-sum exponential; the set of distinct sites is named before the Choi price. The retained-run statement matches its seed `20261217`, seven default shapes, and primes `2,3,5`. Hypotheses about coincident sites, degree zero, and auxiliary factors remain intact. |
| `docs/experiments/fiber_enumeration_geometry.md` | Accepted. The proof is attributed to Petar Kozomora with the correct title, date, sections, and lemmas; counting coefficients are explicitly defined; negative coefficient indices and the trivial group `C_0` are clarified. The distinction between documented default `mesh_max=7` and retained `mesh_max=8` is now explicit and accurate. This resolves mathematical-1/F3 and the relevant peer requests. |
| `docs/research/tensor_geometry_and_boundaries.md` | Accepted. The arithmetic subsection chooses `H` from Adelic A.1, defines its binary version, applies the shared-label restriction argument to that choice, and quantifies over supported local functionals and nonzero inputs over the completion with arbitrary idle factors. It retains a pointwise inequality, the exact norms, and the qualification concerning separate sharpness. The quotient paragraph has the complete basis hypothesis discussed above. The category paragraph now specifies an `F`-linear additive setting and zero cross-fiber Hom spaces, making the intended matrix-block argument precise. |

The categorical repair is substantive precision in wording: zero morphisms exist in the additive category, whereas a zero Hom space means there are no nonzero cross-fiber maps. The within-fiber isomorphisms and scalar endomorphisms still give the same full matrix blocks. No algebraic conclusion changes.

## Identity of the checked repaired documents

These hashes identify the working-copy versions read at 2026-12-17 20:32:46 UTC; they do not replace the frozen manifest.

| Document | SHA-256 |
|---|---|
| Research note | `569d5fa2d3d313c5ab78532715ca3ae0a3c4cdffe976a6e29a747fa29ecf9e54` |
| API guide | `8f37423458f1a0442df2b058af409cf02bd15e606d7a49b87a159963324a6cd0` |
| Boundary experiment guide | `09fa6452bf650a45279d9e3b92f84f81fd1df5f31d3e44472d1db7c2446d80b3` |
| Fiber experiment guide | `82ccbd7bc1712c34fda6821f971d3cf24b8b8169202bb61d17d03399c87a544d` |

Final recommendation for this referee's scope: **accept the revised documentation with no further mathematical revision requested.** This is an assessment of C1–C5 and the inspected repairs, not a new claim of originality or an independent proof audit of the complete external existence theorems.
