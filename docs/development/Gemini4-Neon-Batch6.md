# Gemini 4 Neon · Batch 6 · Verify every benchmark result

20 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · `main`

**Complete the benchmark audit.** A successful record must identify the requested input, routine and loaded implementation, and certify every measured return. Keep the accepted library, wheel and CI changes. Read the [Batch 5 review](Gemini4-Neon-Batch5-Review.md), [report](Gemini4-Neon-Batch5-Report.md), [AGENTS.md](../../AGENTS.md), [GUIDELINES.md](../../GUIDELINES.md) and [WSL2 guide](wsl2_development.md).

Edit only [the driver](../../experiments/integer_linalg_benchmarks.py), [its tests](../../tests/test_integer_linalg_benchmarks.py), [its guide](../experiments/integer_linalg_benchmarks.md) and the new report in §6. No algorithm changes, dependency changes, CI expansion, archived output edits or changes to earlier reports. If a genuine library defect appears, preserve the smallest witness for the coordinator and continue independent work.

## 1. Establish the baseline before edits

Use a clean WSL2 Bash session in this checkout. Confirm the remote belongs to `flengyel/SimplicialTensors`. Preserve uncommitted work. Stop the Git sequence on any failed check.

```bash
set -euo pipefail
git status --short --branch
git remote get-url origin
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
git fetch origin main
git pull --ff-only origin main
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
PREV=3a54fff775db192b5f54fc9306dbc3b3cd7bf450
git merge-base --is-ancestor "$PREV" "$BASE"
git diff --stat "$PREV" "$BASE"
unset PYTHONPATH PYTHONHOME
```

Record `BASE` and inspect any intervening changes. Verify or create the ignored core `.venv` as in the guide. Activate it, install `python -m pip install -e '.[dev]'`, verify the prefix, launchers and `python -I` import origins, run `python -m pip check` and record versions. Keep Dask and NetworkX in a separate optional environment. Run §5 at `BASE`, including the isolated wheel tests, before corrective edits. Reproduce §§2–4 in disposable fixtures. Capture expected nonzero exits explicitly.

## 2. Certify every timed return

Fix `_run_timing_in_process`. For each case and routine use a fresh worker. Assemble the input first. Time each uninstrumented call separately. Keep the results of **those calls** and verify each outside the measured intervals. A new call cannot certify a discarded output. A simple implementation retains the immutable results through the RSS sample, then checks them in order. Ensure that successive calls cannot overwrite earlier evidence. Label the memory cost of retaining results. Linux `ru_maxrss` is a process high-water mark including startup, imports, warm-up and retained outputs. Sample it before validation. Keep probe elapsed time and probe RSS separate.

For $A\in\mathbb Z^{m\times n}$ compute $r=\operatorname{rank}_{\mathbb Q}A$ independently and put $z=n-r$. Each returned kernel must have exact integer entries, shape $n\times z$, $AK=0$ and an integral left inverse. For $z>0$ keep the independent test $\operatorname{HNF}(K^t)=I_z$. For $z=0$ require exactly $n\times0$. Each Hermite or Smith certificate must verify, match $A$ exactly and have rank $r$. Keep mathematical verification and observer equality separate.

- Report ordered per-repetition verification outcomes, one per elapsed time. Use one-based indices for failures. Record warm-ups separately from the requested sample count. A completed timing requires exactly `repeats` valid measured results. Retain individual diagnostic times on failure and withhold a successful median. A failure at any position must fail the record, aggregate and CLI.
- For $A=(1,0)$ inject $g=(0,1)^t$ and $b=(0,2)^t$ into the timed calls. With zero warm-ups, $(b,g)$ currently passes and $(g,b)$ fails. Both must fail. Test $(g,b,g)$, multiple failures, a malformed object, all good, one repeat and a distinct warm-up. Repeat the wrong-position checks for Hermite and Smith using valid certificates for $(0,1)$. Verify the exact call count and which objects were checked. Use an event log or fake clock to check sequencing. No elapsed-time thresholds.
- Exercise the parent CLI on these failures using temporary fixtures. Preserve the valid $(2,1,1)$ kernel under unimodular basis changes, rejection of the index-two sublattice, $(2,3,5)$, empty shapes, full rank and large integers. Keep the distinction between an empty kernel and the unreturned full right transform.

## 3. Check worker evidence and source identity

Use one small shared path for worker handling where practical. Test growth, timing and bounded probes. The driver should detect incomplete or inconsistent replies from local workers. This is a reproducibility check, with no claim of authentication.

1. **Completion requires evidence.** A temporary executable that reads stdin and prints only `{"status":"completed"}` currently makes a dense run with `--sizes 1 --seeds 3 --routines integral_kernel` pass. Reject it. Check requested case, family, routine, shape and row digest, rank and nullity consistency, verification flags, expected observer status, provenance and mode-specific fields. Check timing counts, finite nonnegative samples, median and every verdict. Reject a swapped input, contradictory flags, a missing repetition and a spurious skip. Check the required observer comparison for growth and for probes with `--probe-check-observer`. Allow the documented skips.
2. **Preserve diagnostics.** Test a nonexistent `--impl-python`, a nonzero worker, empty or invalid JSON, a non-object reply and a wrong revision. Preserve the requested identity, stage and concise error details. These are worker errors. A check that never ran has status `skipped` or `unknown`, with no positive verdict. Reserve a failed mathematical check for a rejected result. Keep valid sibling records. Test both stdout with `--no-write` and a saved report. Do not expose a production switch to inject errors.
3. **Bind the revision to the module.** When `--expected-impl-rev` is given, require a matching Git commit and the resolved tracked `src/simplicial_tensors/integer_linalg.py` of that worktree, with bytes equal to the blob at that commit. Record actual paths, revision, digest and dirty state for driver and implementation separately. Allow different driver and implementation commits. Without an expected revision, support installed wheels, reporting unverified source identity honestly. Never ascribe an enclosing checkout's SHA to an ignored module.
4. **Regression for the enclosing checkout.** In a temporary Git repository track the expected source, ignore `.venv/` and place a different module under that directory. Even a clean `git status` and an exact matching enclosing SHA must fail the requested-source check. Include a changed tracked module, a missing revision and a clean tracked positive control. Use local fixtures without network access in pytest. Exercise the real separate editable environments in §5.

## 4. Make the controls and outcomes agree

- Keep probes Hermite-only. With `--suite probe` default to `column_hnf` and reject explicit alternatives, including `--probe-sizes 1 --routines smith_normal_form`. For `--suite all` distinguish regular routines from the fixed probe routine in the parameters and help. Reject explicit routine sets that exclude Hermite when probes are enabled. Report the actual regular worker timeout separately from the probe timeout. Reject negative RNG seeds before generation. Preserve valid zero sizes and seed zero.
- A timeout before the worker replies establishes the parent timeout only. Mark worker-side bit and memory controls unknown without confirmation. Simulate this deterministically in tests. On a normal probe report the actual address-space limit or its installation failure. Keep the bit stop at initialization (step 0) distinct from a later excess. Record the first observed excess and the number of completed operations. Preserve the distinction between unknown and zero.
- Check actual exits. Invalid arguments exit 2 before work starts. Worker, certificate and observer failures exit 1 with diagnostic JSON. Verified runs exit 0. Intentional censoring may exit 0 only with `completed_with_censoring`, explicit reason and no claim of successful completion for the censored case. Failure dominates censoring in a mixed report. Test the summary counts and both output modes.

## 5. Verify the changes and repeat the matched comparison

At `BASE` and the final implementation, run the following in the verified core environment.

```bash
python -VV
python -m pip check
python -m pytest -o addopts='' -q -ra
ruff check src tests --select F,E9
bandit -q -r src/simplicial_tensors -ll
mypy --ignore-missing-imports src/simplicial_tensors
```

At both revisions run the bounded optional selection and the [wheel procedure](wsl2_development.md). Build one fresh wheel per revision, record its size and SHA-256, and install the same file outside the checkout in fresh core and optional environments. Run `pip check`, isolated `python -I` smoke tests with the appropriate explicit mode and optional `horn_map_reduce`. Reconcile counts with 965 core passes, 25 skips, 186 passing subtests and 60 optional passes with two deselected. Report local Python and SageMath availability.

Update the guide with the exact verification, revision, timing, RSS, limit, failure and exit semantics. Verify its runnable examples. Commit tests, driver and guide by topic. Record `TESTED=$(git rev-parse HEAD)`. Replay the full core suite and quality checks in a clean detached worktree at `TESTED` with a fresh editable dev environment. Check prefix, origin, `pip check` and cleanliness before and after.

Use the clean `TESTED` driver for both historical implementations. Run the following in the original checkout after recording `TESTED`. Give each worktree its own environment. Keep raw outputs in the ignored runs directory.

```bash
test "$(git rev-parse HEAD)" = "$TESTED"
test -z "$(git status --porcelain)"
CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f
ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728
TMP6=$(mktemp -d /tmp/simplicial-b6.XXXXXXXX)
DRIVER="$ROOT/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for role in control adopted
do
  REV=$CONTROL
  if test "$role" = adopted
  then
    REV=$ADOPTED
  fi
  TREE="$TMP6/$role"
  git worktree add --detach "$TREE" "$REV"
  "$DRIVER" -m venv "$TMP6/env-$role"
  PY="$TMP6/env-$role/bin/python"
  "$PY" -m pip install -e "$TREE"
  "$PY" -m pip check
  test "$(git -C "$TREE" rev-parse HEAD)" = "$REV"
  test -z "$(git -C "$TREE" status --porcelain)"
  "$PY" -I - "$TREE" <<'PY'
from pathlib import Path
import sys
from simplicial_tensors import integer_linalg
p = Path(integer_linalg.__file__).resolve()
assert p == Path(sys.argv[1]).resolve() / "src/simplicial_tensors/integer_linalg.py"
print(sys.executable, p)
PY
  args=(--impl-python "$PY" --expected-impl-rev "$REV" --warmup 1 --repeats 3)
  for suite in smoke nullity dense
  do
    "$DRIVER" -m experiments.integer_linalg_benchmarks --suite "$suite" \
      --seeds 20261219,20261220,20261221 --sizes 20 "${args[@]}" \
      --tag "b6_${role}_${suite}"
  done
  test -z "$(git -C "$TREE" status --porcelain)"
done
"$DRIVER" -m experiments.integer_linalg_benchmarks --suite probe \
  --impl-python "$TMP6/env-adopted/bin/python" --expected-impl-rev "$ADOPTED" \
  --probe-seed 20261219 --probe-sizes 25,30 --max-bits 32768 \
  --timeout 30 --mem-mb 2048 --probe-check-observer --tag b6_adopted_probe
```

Check the JSON, including worker origins and hashes. With all cases complete, expect $2(12+5+3)3=120$ growth records, 120 timing records with 360 successful measured verifications and two adopted probes. Match by suite, case, shape, digest and routine. Compare the working and witness peaks, final sizes, operation counts and regressions with the review and report. Keep unavailable inverse peaks unknown. Do not run large unrestricted controls. Keep the normal-form algorithms fixed.

## 6. Report, push and stop

Write `docs/development/Gemini4-Neon-Batch6-Report.md`. Include full `BASE`, `CONTROL`, `ADOPTED` and `TESTED` SHAs, commits by topic, exact commands, environments, shortest witnesses, observations before and after, named tests, documentation changes, skips and remaining questions. Distinguish local checks from hosted CI. Record any deviations from §5. If implementation files change, refresh `TESTED` and its evidence.

Generate comparison rows from the JSON. Include coverage totals for all suites, all dense and nonzero-nullity pairs, the large-entry regression and the bounded probes. Give individual times and medians with units, RSS scope, ranks, coefficient peaks and observed limits. Correct the three degree-one rows in the new report. Verify the repeated row, shape $3\times3$, rank 2, nullity 1 and primitive kernel generator $(1,1,1)^t$ up to sign in both suites. Retain favorable and unfavorable observations. No universal performance or isolated optimization claim follows from the two endpoints.

Check links and metadata with the report present. Inspect the staged file, commit the report alone and verify the full diff. Preserve other work. If upstream advances, integrate safely, retest and refresh the evidence. Never force-push.

```bash
python -m pytest -q tests/test_documentation_links.py tests/test_package_metadata.py
test "$(git rev-parse HEAD)" = "$TESTED"
git add -- docs/development/Gemini4-Neon-Batch6-Report.md
test "$(git diff --cached --name-only)" = docs/development/Gemini4-Neon-Batch6-Report.md
git diff --cached --check
git commit -m "Report Batch 6 benchmark verification and matched replay"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
git fetch origin main
test "$(git rev-parse origin/main)" = "$BASE"
git log --oneline "$BASE"..HEAD
git diff --stat "$BASE" HEAD
git diff --check "$BASE" HEAD
test -z "$(git status --porcelain)"
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse origin/main
git ls-remote origin refs/heads/main
git status --short --branch
```

Read back the report from the remote revision. Remove only clean temporary worktrees and environments created for this batch. Relay the full SHAs, GitHub links, verified remote head, actual Actions status by revision, failures and open questions to Florian. **Stop for coordinator review before any Batch 7.**
