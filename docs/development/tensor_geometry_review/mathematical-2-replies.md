# Mathematical referee 2 — dispositions and replies

Both incoming challenges to the standalone quotient-basis wording are accepted, and the correction to referee 1's experiment description resolves my outgoing challenge. The inspected four-file documentation repair is mathematically acceptable. No change to C1–C5 or to formula (19) is required.

This reply concerns frozen manifest SHA256 `3294d86b87f18c79d4bb37d966be0bc0dbcfe3d3a6635d2510c5a9638e47bed4` and the separate documentation diff against commit `4689da4eff836b98cd767546ed172218c6e13e57`. Both initial peer reports and both challenge reports were personally read. The initial reports remain preserved.

## Disposition of mathematical-1/CH1

**ACCEPT; narrow mathematical-2/R2.** The proposed equality

\[
\operatorname{rank}[R_p\ L_p]
=\operatorname{rank}R_p+\operatorname{cols}L_p
\]

asserts independence of the columns of `L_p` modulo `im(R_p)`. A quotient basis also spans. The referee's example `R=e_1`, `L=e_2` in `V=C^3` satisfies the equality but omits the `e_3` quotient direction, so it decisively refutes calling that equality alone a complete basis condition.

The correct standalone hypothesis is that the columns of `L_p` project to a basis of `V_p/im(R_p)`. A matrix formulation must include `im[R_p L_p]=V_p` as well as the rank equality. In the initial note, “quotient coordinates” already supplied the ordinary basis interpretation. The challenge concerns my proposed clarification, not the note's quotient metric.

The inspected working-copy sentence now explicitly assumes a quotient basis and describes the equality as independence modulo relations. The challenge is resolved under stable finding `mathematical-2/R2`. My earlier optional observation that a future quotient-metric API would need the relation subspace remains valid and is not a new requirement on the existing APIs.

## Disposition of writing-1/C1

**ACCEPT; narrow mathematical-2/R2 for the same reason.** The writing referee independently identifies the same missing spanning implication, with the same valid `C^3` witness. Its preferred replacement—columns of `L_p` represent a basis of the quotient—is sufficient and is used in the working diff. Formula (19) still computes the pullback of the orthogonal quotient metric.

One terminology qualification applies to any optional expanded matrix test: `V_p` is the chain space before taking the quotient. It need not be the whole ambient tensor-coordinate space. For example, `V=span(e_1,e_2)` inside `C^3`, `R=e_1`, and `L=e_2` give a complete basis of `V/im(R)`, although `[R L]` does not span `C^3`. The selected phrase “basis of the quotient” avoids that ambiguity, so no further manuscript change is requested.

This explicit disposition was forwarded to the writing referee. The shared mathematical resolution does not erase either incoming identifier: both `mathematical-1/CH1` and `writing-1/C1` are accepted and resolved.

## Reply to referee 1's disposition of my CH1

**ACCEPT the correction; maintain the verified distinction.** Referee 1 agrees that its initial phrase “retained default raw mesh scan” should read “documented default raw mesh scan.” The guide's default is `mesh_max=7`, while the retained `reference_n8.json` and the independent run both use `max_n=8, mesh_max=8`.

I independently read that parameter block and reproduced the retained parsed report during initial review. Referee 1's correction therefore answers the challenge exactly. It changes neither the counts nor the fact of independent execution. Stable challenge `mathematical-2-challenges/CH1` is resolved; no retraction of the underlying observation is needed.

## Check of the four documentation repairs

I inspected the actual Git diff for these four documents:

1. **Research note:** it now names the `F`-linear additive category and zero cross-fiber Hom spaces; chooses `H` from Adelic A.1 and sets `G=H/ln 2` locally; states the supported-local-functional quantifier, allowed inputs and ancillary factors, positive degree, and archimedean-place convention; and assumes a quotient basis before stating independence modulo relations. These are precise repairs. The pointwise local inequalities remain unchanged, and no expectation has been inserted into them.
2. **API guide:** its binary fiber price is now consistently denoted `G`. The formula, logarithm base, parameters, and implementation conventions are unchanged.
3. **Boundary experiment guide:** the binary price notation is consistently `G`, including inside the direct-sum exponent; the site set counts coincident sites once; and the retained default reference report is linked. The ancillary-factor, degree-zero, and normalization qualifications are preserved.
4. **Fiber experiment guide:** it names Kozomora's proof and the checked lemmas, defines the coefficient symbols, states negative-index and `C_0=0` conventions, and distinguishes the documented default from the retained length-eight mesh check. The bijections and arithmetic formulas are unchanged.

The categorical wording repair is justified because additive categories always have zero morphisms. Zero Hom spaces make the intended vanishing condition literal and yield zero off-block entries in the endomorphism algebra. It does not assert that a particular RSHEC category has been independently constructed or verified.

## Final disposition

The mathematical findings remain conditional acceptance of C1–C5, with the stated external-theorem dependence. Stable repairs `mathematical-2/R1`–`R4` are resolved in the inspected documentation diff, and the peer challenges are resolved as recorded above. No additional source-code change, experiment rerun, or mathematical revision is requested by this seat.
