# Gemini 4 Neon · Batch 7 · Worker diagnostics and the SagePod replay

20 December 2026 · WSL2 · [flengyel/SimplicialTensors](https://github.com/flengyel/SimplicialTensors) · remote `main`

**Finish the validation of benchmark replies and document the successful SageMath run.** Read the [Batch 6 review](Gemini4-Neon-Batch6-Review.md), [report](Gemini4-Neon-Batch6-Report.md), [project instructions](../../AGENTS.md), [guidelines](../../GUIDELINES.md) and [WSL2 guide](wsl2_development.md). Carry the work through verification, ordinary push and remote readback. Florian relays the report to the coordinator.

Edit only [the driver](../../experiments/integer_linalg_benchmarks.py), [its tests](../../tests/test_integer_linalg_benchmarks.py), [the benchmark guide](../experiments/integer_linalg_benchmarks.md), the WSL2 guide and the new report in §5. Keep `src/`, packaging, workflows, research notes, notebooks, archives, prior reports and the separate SagePod repository unchanged. No changes to the normal-form algorithms, no timing targets and no new dependencies.

## 1. Establish the baseline

Use a clean WSL2 Bash session. Confirm the origin URL identifies `flengyel/SimplicialTensors`. Preserve uncommitted work. Fetch and fast-forward on clean `main`. The assignment follows the [sphere calculation](https://github.com/flengyel/SimplicialTensors/commit/0b6c10ad21e729c688eefc8e34536d17305d77a3). Record the actual head as `BASE`.

```bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git remote get-url origin
git status --short --branch
test "$(git branch --show-current)" = main
test -z "$(git status --porcelain)"
git fetch origin main
git pull --ff-only origin main
ROOT=$(git rev-parse --show-toplevel)
BASE=$(git rev-parse HEAD)
test "$BASE" = "$(git rev-parse origin/main)"
B6=4acba59617173a6a623e67377ef854f0469fb4c5
git merge-base --is-ancestor "$B6" "$BASE"
git merge-base --is-ancestor 0b6c10ad21e729c688eefc8e34536d17305d77a3 "$BASE"
git diff --stat "$B6" "$BASE"
unset PYTHONPATH PYTHONHOME
```

Before corrective edits, verify or create the ignored `.venv` per the WSL2 guide, activate it, run `python -m pip install -e '.[dev]'` and check isolated import origins, prefix, tool launchers, versions and `pip check`. Keep Dask and NetworkX separate. Run the core, optional and isolated wheel procedures in §4 at `BASE`. Account for the ten new [offline chart tests](../../tests/test_sphere_adams_comparison.py) since the 975-pass Batch 6 run. Explain differences in collected counts. Reproduce the §3 witnesses in disposable fixtures before fixing them.

## 2. Document the SagePod replay

Add a separate optional section to the WSL2 guide. Link [flengyel/sagepod](https://github.com/flengyel/sagepod). Record the successful `4acba59` run, its versions and counts from the review. The **250 passes** overlap with core. Five of the 18 missing-Sage skips were entire modules. Do not add these totals. Preserve the original core and optional guidance.

Use the existing running container if available. This Bash recipe streams tracked files from the selected commit to a fresh directory inside the container. It needs no checkout mount, installation or change to the image. Run from the Git root with `REV=$B6` for the historical run or `REV=$TESTED` for the new one. Confirm the intended container name. Keep `pipefail` enabled.

```bash
REV=$TESTED  # For the historical replay use REV=$B6 instead.
test -n "$REV"
git rev-parse --verify "$REV^{commit}"
git archive --format=tar "$REV" |
  podman exec -i "${CONTAINER_NAME:-sagepod}" bash -euc '
    work=$(mktemp -d /tmp/simplicial-sage.XXXXXXXX)
    trap "rm -rf -- \"$work\"" EXIT
    tar -xf - -C "$work"
    cd "$work"
    unset PYTHONFAULTHANDLER
    /sage/sage -python -m pytest -p no:faulthandler -o addopts="" -q -ra \
      tests/test_sage_graph_reference.py \
      tests/test_sage_homology_reference.py \
      tests/test_sage_kernel_reference.py \
      tests/test_sage_petersen_cosets.py \
      tests/test_sagemath_compatible_tensor_ops.py \
      tests/test_chain_maps.py \
      tests/test_dendroidal_reference.py \
      tests/test_homology.py \
      tests/test_kernel_sequences.py
  '
```

Run the recipe on `TESTED` if the configured SagePod is available. Check the actual file selection, versions, interpreter, imports from the archive and full pytest summary. Record any absence or failure separately. Never use Sage's internal venv interpreter directly. On this WSL2 installation the wrapper supplies the GAP setup including `GAP_ROOT_PATHS`. The direct interpreter produced a CRC mismatch for `lib/oper1.g` followed by a crash in `GAP_Initialize`. The pytest switch avoids a separate conflict with `cysignals`. Omit `-X faulthandler` and ensure Python's fault handler is not enabled via the environment for this command. Do not disable diagnostics globally or reproduce the crash deliberately. Do not install Sage into the project venv, change mounts, start or replace services, or edit another repository.

## 3. Keep malformed worker replies from passing or aborting the run

Start with the [eight single-field mutations](Gemini4-Neon-Batch6-Review.md#remaining-worker-failures). Build genuine valid records for the $1\times1$ matrix $(3)$ with `build_dense_cases((3,), (1,))[0]`, `measure_growth` with the observer comparison, and `_run_timing_in_process` with `warmup=0, repeats=1`. The routine is `integral_kernel`. Deep-copy one record at a time and mutate only the specified field. Serialize the large integer to decimal JSON. Verify the unchanged replies pass. Use temporary local workers for real CLI checks. No production failure switches.

1. **Parsing and validation.** Treat malformed output as a per-worker error. Handle wrong JSON types before membership, arithmetic or conversion. Reject lists and objects as statuses, booleans or floats as integer dimensions, counts or indices (including nested `input_id`, repetition numbers and failed indices), and nonfinite or unrepresentable timing and RSS values. Cover the two observed exceptions, a nonnumeric field, invalid bytes and an ordinary malformed JSON reply. Preserve diagnostic stage, requested identity and available process information. Keep the exception handling local to decoding or validation. Do not catch unrelated implementation failures as successful or censored runs.
2. **Evidence.** Check the values of the declared peak and final bit lengths, including the reported peaks at a bit stop. A measured bit count is an exact nonnegative integer. Zero, an inapplicable `null` and an unobserved `"unknown"` have distinct meanings. Respect the control's unavailable inverse peaks, the two kernel implementations' different observed transforms, and an empty kernel. Check agreement of peak RSS in KiB and MiB using the producer's rounding. Require the documented timing scope, uninstrumented calls, retained outputs and the before-verification RSS sample. Exclude import, generation, assembly, warm-up, verification and observer comparison from the measured interval. Keep input validation included. Check the flags themselves without relying on free-text descriptions.
3. **Outcomes.** Reject inconsistent replies with `worker_error`, an actionable stage and no positive mathematical or observer verdict. Preserve valid sibling records, including one before and one after a bad record. A failed report must exit 1 with correct counts in both `--no-write` and saved-file modes. Exercise growth, timing and bounded probes. Preserve intentional censoring, truthful limits, and exits 0 for valid runs and 2 for invalid CLI arguments. Use parameterized unit tests and a small number of end-to-end tests. No network or wall-clock assertions in pytest.
4. **Mathematical invariants.** Preserve one certificate per measured call and the independent rational rank $r$. For $z=n-r$ require an exact integer $n\times z$ matrix $K$ with $AK=0$ and, when $z>0$, $\operatorname{HNF}(K^t)=I_z$. Require exactly $n\times0$ when $z=0$. For $A=(1,0)$ reject $(0,2)^t$ even when a later call returns $(0,1)^t$. Hermite and Smith witnesses must verify for the supplied input. Preserve the corrected $3\times3$ example, rank two, kernel $\mathbb Z(1,1,1)^t$. Keep arithmetic failure, observer disagreement and missing worker evidence distinct.

Document the checks and their limits. They detect inconsistent replies from local workers. They do not establish authenticity or re-prove an unobserved computation. If a library issue appears, preserve a small reproducer and report it separately.

## 4. Verify the revisions

At `BASE` and `TESTED` run the following with the verified core environment.

```bash
python -VV
python -m pip check
python -m pytest -o addopts='' -q -ra
ruff check src tests --select F,E9
ruff check experiments/integer_linalg_benchmarks.py --select F,E9
mypy --ignore-missing-imports src/simplicial_tensors
bandit -q -r src/simplicial_tensors -ll
```

At each revision run the guide's bounded optional selection and build one fresh wheel. Record its size and SHA-256. Install that same wheel into clean core and optional environments. Run `pip check`, isolated `python -I` wheel smoke tests in the matching modes outside the checkout, the opposite-mode negative controls and optional `horn_map_reduce`. Use a second clean detached worktree and fresh editable dev environment for the final core replay. Check import origins and clean status before and after.

Commit changes by topic. Record `TESTED=$(git rev-parse HEAD)` before final verification. Run §2 on the committed archive. Use the clean `TESTED` driver for both historical implementations. Follow [Batch 6 §5](Gemini4-Neon-Batch6.md#5-verify-the-changes-and-repeat-the-matched-comparison) for the detached environments, source checks and commands, using fresh temporary directories and `b7_` tags. Use `CONTROL=b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f` and `ADOPTED=ac293d5b2cfb453e8af587beee4f6e9b45a76728`. Check all 120 growth records, 120 timing records, 360 measured verdicts and two bounded adopted Hermite probes. Match deterministic fields with the Batch 6 tables and report discrepancies. Keep raw files under the ignored runs directory. No large control probes, performance claims or requirement to reproduce elapsed times.

## 5. Report, push, verify and stop

Write `docs/development/Gemini4-Neon-Batch7-Report.md` with full revision IDs, topic commits, exact commands, versions, named tests, before/after outcomes for every witness, isolated wheel evidence, replay totals, Sage revision and results, skips, deviations and unresolved questions. Distinguish prior evidence from new runs and hosted results. If an implementation file changes, refresh `TESTED` and rerun the affected verification. No edits to prior reports.

```bash
python -m pytest -q tests/test_documentation_links.py tests/test_package_metadata.py
test "$(git rev-parse HEAD)" = "$TESTED"
report=docs/development/Gemini4-Neon-Batch7-Report.md
git add -- "$report"
test "$(git diff --cached --name-only)" = "$report"
git diff --cached --check
git commit -m "Report Batch 7 worker diagnostics and SagePod verification"
REPORT=$(git rev-parse HEAD)
test "$(git rev-parse HEAD^)" = "$TESTED"
git diff --check "$BASE" "$REPORT"
git diff --stat "$BASE" "$REPORT"
test -z "$(git status --porcelain)"
git fetch origin main
test "$(git rev-parse origin/main)" = "$BASE"
git push origin HEAD:main
git fetch origin main
git merge-base --is-ancestor "$REPORT" origin/main
git rev-parse origin/main
git ls-remote origin refs/heads/main
git show "origin/main:$report" | cmp - "$report"
git status --short --branch
```

If upstream advances, inspect the changes, integrate safely and refresh affected tests and evidence before pushing. Never force-push. Remove only clean temporary worktrees and environments created for this batch. Relay the commit and comparison links, actual remote SHA, Actions status per revision, results and open questions to Florian. Stop for coordinator review before Batch 8.
