# Computation-1: final reply on revision 3

I accept the dispositions of computation-1/F5, F6, and F7. All findings from this computational review are resolved in the identified revision, and no computational objection remains.

**Version:** `review_v3/snapshot`, manifest SHA-256 `947664883b7a5e9c0a9d152bf381b31aa66dc8cc61d4f043ba8a6d76b85005a2`.  
**Filed:** 18 December 2026, before 03:35:31 UTC.

I read `review_v2/coordinator-dispositions.md` and every change from revision 2. I verified the manifest digest, all 45 file hashes, and the complete file list. Only the mathematical note, source record, and combined-data metadata changed. All program bytes, value tables, recorded numerical results, and the author worksheet remain unchanged.

| Finding | Reply and decisive evidence |
|---|---|
| computation-1/F5 — Comparative size of the upper bounds | **Accept.** The note now says “Another finite upper bound.” It no longer asserts a uniform comparison contradicted by the n=2 bounds 6 and 8. Both valid inequalities and the program's stopping bound are retained. |
| computation-1/F6 — Relocated search-record path | **Accept.** `data/results.json` now gives `../OEIS_Search_Record.md`, which resolves to the existing package-root file. A structural JSON comparison confirms that this path is the only change in the combined results. |
| computation-1/F7 — Coloring recovery hypothesis | **Accept.** The note now begins the assertion with “For weights satisfying (1).” The tuple `(1,1,1)` fails that injectivity condition, so the earlier counterexample no longer falls under the claim. The intended equivalence between partition recovery and recovery of color equality is preserved. |

The source-record change accurately describes my own initial consultation of §§1, 10, and 15–17 of the supplied Knuth–Larrabee–Roberts report. The additional explanatory changes to coefficient tensors and spectral points introduce no alteration to the integer statistic or its computational interpretation.

The acceptance of computation-1/F1–F4 in my revision-2 report remains in force. In particular, the seven exact terms and all listed minimizers are retained; the eight-label conclusion remains `501 <= a(8) <= 2425`; the reference program has a proved finite endpoint; and the bounded C++ implementations retain the reviewed guards and arithmetic ranges. Their bytes are unchanged, so no new exhaustive run is warranted.

`computation_final_check.json` records the final identity and metadata checks. My earlier limitations concerning external tensor-theorem proofs, novelty, and OEIS policy remain unchanged; this is acceptance within the assigned computational scope.
