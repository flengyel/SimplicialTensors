# Gemini 4 Nano · Batch 8 Evidence Report

21 December 2026 · WSL2 · `flengyel/SimplicialTensors` · `main`

- **Assignment:** [Gemini4-Nano-Batch8.md](Gemini4-Nano-Batch8.md)
- **Prior review:** [Gemini4-Neon-Batch7-Review.md](Gemini4-Neon-Batch7-Review.md)
- **Prior reports (preserved untouched):** [Gemini4-Neon-Batch7-Report.md](Gemini4-Neon-Batch7-Report.md), [Gemini4-Neon-Batch6-Report.md](Gemini4-Neon-Batch6-Report.md)
- **Baseline (`BASE`):** `ca5dbe90549d81456b4c90d2a35a0b1e719c4635`
- **Prior Batch 7 report:** `97471ec9a7e3a0b41a4d14528e37cedf921f6008`
- **Benchmark control implementation (`CONTROL`):** `b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`
- **Adopted library implementation (`ADOPTED`):** `ac293d5b2cfb453e8af587beee4f6e9b45a76728`
- **Final tested implementation (`TESTED`):** `a91667c6a87106e1c62c2ffa5e9c38de9481e70c`
- **Report commit (`REPORT`):** committed alone directly on top of `TESTED` (see `origin/main` and handoff relay).

---

## 1. Environment, baseline reconciliation, and topic commits

### Host and tool versions (WSL2)

| Component | Version / details |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie), `Linux 6.6.87.2-microsoft-standard-WSL2 x86_64` |
| Core `.venv` Python & packages | `Python 3.13.5`, `numpy 2.5.5`, `scipy 1.18.1`, `sympy 1.14.0`, `SimplicialTensors 0.1.0` (editable from `src/`; free of `dask`, `networkx`, and `sage`) |
| Core `.venv` dev tools | `pytest 9.2.0`, `ruff 0.17.8`, `mypy 2.5.0`, `bandit 1.9.4` |
| Optional isolated env packages | `dask 2026.11.0` (`dask[bag]`), `networkx 3.7` |
| Separate SagePod container (`sagepod`) | `SageMath 10.10` (`2026-09-28`), `Python 3.13.5` (`/sage/local/var/lib/sage/venv-python3.13/bin/python3` via `/sage/sage -python`), `numpy 2.4.4`, `scipy 1.17.1`, `sympy 1.14.0`, `pytest 9.0.2` |

### Intervening changes from `97471ec` to `BASE` (`ca5dbe90549d81456b4c90d2a35a0b1e719c4635`)

`git merge-base --is-ancestor 97471ec9a7e3a0b41a4d14528e37cedf921f6008 "$BASE"` succeeded. The single intervening commit `ca5dbe90549d81456b4c90d2a35a0b1e719c4635` added `docs/development/Gemini4-Neon-Batch7-Review.md` and `docs/development/Gemini4-Nano-Batch8.md`.

### Batch 8 topic commits (`git log --reverse --format='%H %s' "$BASE..$TESTED"`, 4 commits, 6 files, `+1129/-23`, **0 changes to `src/`, packaging, CI, research notes, notebooks, or earlier reports**)

| # | Full Git SHA | Subject | Changed files |
| --- | --- | --- | --- |
| 1 | `b2122e39807a5aab7b8603dbf1fcc7d74755c525` | Enforce peak and final bit-length dominance in benchmark validator | `experiments/integer_linalg_benchmarks.py`, `tests/test_integer_linalg_benchmarks.py` |
| 2 | `2c9d316170cff3ced80f645e2787e4b9273f475a` | Document peak dominance inequalities and JSON vs validation errors | `docs/experiments/integer_linalg_benchmarks.md` |
| 3 | `3d689428afe9f36c57f5ac45acd397f6689bb115` | Add independent mod-two lambda-algebra E2 and map checks to sphere comparison | `experiments/sphere_adams_comparison.py`, `tests/test_sphere_adams_comparison.py` |
| 4 | `a91667c6a87106e1c62c2ffa5e9c38de9481e70c` | Document lambda-algebra E2 computation, representatives, and map checks | `docs/experiments/sphere_adams_comparison.md` |

---

## 2. Benchmark peak and final dominance witnesses (§2)

All nine single-field contradictions on `build_dense_cases((3,), (1,))[0]` ($A = (3)$, $b(A) = 2$, initial identity bit length $1$) were reproduced on `BASE` (`ca5dbe9`) using temporary local worker executables via `--impl-python`, and re-verified on `TESTED` (`a91667c`).

| Routine | Single-field mutation | Observed on `BASE` (`ca5dbe9`) | Observed on `TESTED` (`a91667c`) | Named tests |
| --- | --- | --- | --- | --- |
| `integral_kernel` | `peaks.working = 0` or `peaks.working = 1` | Exited `0`, `overall_status="passed"`, `status="completed"` | Exit `1`, `status="worker_error"`, `error_stage="worker_reply_validation"`, `verified=None`, `verification_status="unknown"`, `observer_comparison_status="unknown"` | `test_validate_peak_and_final_dominance_rejects_contradictions`, `test_cli_peak_dominance_contradictions_siblings_and_probe` |
| `integral_kernel` | `peaks.right = 0` (also `peaks.right_inverse = 0`) | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`) | `test_validate_peak_and_final_dominance_rejects_contradictions`, `test_cli_peak_dominance_contradictions_siblings_and_probe` |
| `column_hnf`, `smith_normal_form` | `finals.form = 99` or `finals.right_transform = 99` | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`) | `test_validate_peak_and_final_dominance_rejects_contradictions`, `test_cli_peak_dominance_contradictions_siblings_and_probe` |
| `column_hnf`, `smith_normal_form` | `finals.right_inverse = 99` or `finals.left_inverse = 99` above observed peak | Exited `0`, `overall_status="passed"` | Exit `1`, `worker_error` (`worker_reply_validation`); unobservable `"unknown"` inverse peaks on historical control are not compared against finals | `test_validate_peak_and_final_dominance_rejects_contradictions`, `test_validate_peak_dominance_edge_shapes_control_and_max_bits`, CLI test |
| Edge shapes, siblings, probe | $0_{3\times 4}$, $0\times 3$, $3\times 0$, $0\times 0$, full-rank $5\times 3$, wide $3\times 5$; mixed siblings; mutated probe (`finals.form = 99`); completed peak $> \text{max\_bits}$ | Contradictory probe & peak mutations passed | $0_{3\times 4}$ and $0\times 3$ pass with `peaks.working = 0` and `finals.kernel = 1 <= peaks.right = 1`; $3\times 0$ and $0\times 0$ require dim-0 transform peaks `0`; mixed runs preserve valid siblings before and after bad middle worker in both `--no-write` and saved JSON; contradictory probe exits `1` with `worker_reply_validation` | `test_validate_peak_dominance_edge_shapes_control_and_max_bits`, `test_cli_peak_dominance_contradictions_siblings_and_probe` |

In [integer_linalg_benchmarks.md](../experiments/integer_linalg_benchmarks.md), we also clarified the distinction between UTF-8/JSON parse failures (`worker_reply_parse`) and valid decimal JSON containing `10**400` rejected during timing/RSS float conversion (`worker_reply_validation`), and documented the exact peak/final inequalities and their limits.

---

## 3. Mod-two lambda-algebra $E_2$ computation and sphere chart checks (§3)

### Independently computed mod-two lambda-algebra ranks (`experiments/sphere_adams_comparison.py`)

Computed offline using the full unstable mod-two lambda basis (`admissible`, `reduce_word`, and `d1` from `experiments/baer_integral_lambda.py`, including even and zero endings, with empty word only at $(0, 0)$), verifying basis membership and $D_+ D_- = 0$ on every incoming basis word and exact $\mathbb F_2$ Gaussian elimination after XOR combination:

| $n$ | $s$ | $f$ | Source | Middle | Target | $\operatorname{rank} D_-$ | $\operatorname{rank} D_+$ | $\dim E_2$ | `E2_76.csv` multiplicity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 29, 30, 31 each | 19 | 3 | 14 | 80 | 272 | 13 | 66 | 1 | 1 (`29_19_3`, `30_19_3`, `31_19_3`) |
| 27 | 21 | 3 | 15 | 97 | 362 | 14 | 82 | 1 | 1 (`27_21_3`) |
| 10 | 34 | 4 | 27 | 470 | 3367 | 27 | 443 | 0 | 0 |
| 11 | 34 | 4 | 39 | 587 | 3894 | 39 | 548 | 0 | 0 |
| 14 | 34 | 4 | 85 | 902 | 5138 | 83 | 818 | 1 | 1 (`14_34_4`) |
| 15 | 34 | 4 | 100 | 990 | 5451 | 97 | 892 | 1 | 1 (`15_34_4`) |
| 16 | 34 | 4 | 114 | 1070 | 5723 | 110 | 958 | 2 | 2 (`16_34_4_0`, `16_34_4_1`) |

- **Stem-34 low-filtration vanishing:** $\dim E_2(S^n, 34, f) = 0$ computed and matched against `E2_76.csv` for all $f \in \{1, 2, 3\}$ and $n \in \{10, 11, 14, 15, 16\}$.
- **Representatives & maps verified locally:** With $u = (5,7,7)$, $v = (7,7,7)$, $a = (13,7,7,7)$, $b = (7,9,11,7)$, $z = a + b$, $t = (15,5,7,7)$:
  - $du = dv = dt = 0$; $da = db = (7,5,7,7,7) \ne 0$; $dz = 0$ (negative control confirms single word $a$ fails the cycle check even though `E2_76.csv` prints label `'13 7 7 7'`).
  - Rank increases modulo incoming boundaries: $u$ raises $13 \to 14$ ($S^{29}, S^{30}, S^{31}$), $v$ raises $14 \to 15$ ($S^{27}$), $z$ raises $83 \to 84$ ($S^{14}$) and $97 \to 98$ ($S^{15}$), and $(z, t)$ together raise $110 \to 112$ ($S^{16}$); negative controls verify a genuine boundary raises rank by $0$ and repeated $(z, z)$ raises rank by $1$.
  - $H_n d = d H_n$ verified on all source and middle basis words for $n = 14$ (`85`, `902`), $n = 15$ (`100`, `990`), and $n = 16$ (`114`, `1070`). Modulo boundaries: $H_{14}(z) = v$, $H_{15}(Ez) = 0$, $H_{16}(E^2 z) = 0$, $H_{16}(t) = u$, and $H_{16}(t + E^2 z) = u$, establishing $\operatorname{im}(E) = \langle [E^2 z] \rangle = \ker(H_{16})$ (1-dimensional) at $S^{16}(34, 4)$.

### Pinned Adams chart verification (`jfbaer/adams-ehp@765bf2f13b8022a7e3c016ba419d778b9a8901df`)

All 7 CSV files (`E2_76.csv` through `E8_76.csv`) were fetched into a temporary directory and verified against their exact Git blob SHA-1 hashes (`e14fb9862794945c71242f22db114e81b6cf2840`, `7569cddf674257fdd9b9416178168b1fba1a2598`, `bbef9836e79739a0664116dcf99d814048159ce8`, `4e45a070a3d382450898d21d40081cba9ef5be3a`, `5c2041c2360353159a937eb8fe9ce83fb4abad0a`, `2a611295b88519455abbcd97768f2d9e009d923e`, `dcc02e07eb5a5b6e501a201a9f950832398ae406`), with stem `21` added to `read_chart` for `27_21_3`. Both `python experiments/sphere_adams_comparison.py "$charts"` and `python -m experiments.sphere_adams_comparison "$charts"` passed on `TESTED` (including inside the clean detached worktree), and `python -O` exited nonzero without printing any success message.

**Offline regression tests in `tests/test_sphere_adams_comparison.py` (+6 new tests, 16 total):** `test_lambda_basis_edge_cases_xor_and_straightening`, `test_lambda_low_filtration_ranks_and_stem34_vanishing`, `test_lambda_representatives_negative_controls_and_hopf_kernel`, `test_synthetic_low_filtration_charts_and_regressions`, `test_read_chart_includes_stem_21_and_rejects_mismatched_blob_hash`, and `test_python_optimize_flag_refuses_success_for_file_and_module`.

**Distinction between local computation and literature/topological inputs:** Locally verified facts are the mod-two lambda $E_2$ dimensions, representatives, chain-map identities, and the finite `E2_76.csv`–`E8_76.csv` chart tables. Homotopy group orders and the topological extension proof for $\pi_{49}(S^{16})_{(2)}$ remain separate mathematical arguments in [unstable_sphere_groups_at_two.md](../research/unstable_sphere_groups_at_two.md) and the cited literature (Baer, Bousfield–Curtis, Mikhailov).

---

## 4. Full verification matrix (`BASE` vs `TESTED`) and matched replay (§4)

### Revision verification (`BASE` `ca5dbe9` vs `TESTED` `a91667c`)

| Check | `BASE` (`ca5dbe9`) | `TESTED` (`a91667c`) |
| --- | --- | --- |
| Core `.venv` `python -m pip check` | Exit `0` | Exit `0` |
| Core `.venv` `python -m pytest -o addopts='' -q -ra` | Exit `0`: `1025 passed, 25 skipped, 186 subtests passed` (`765.53s`) | Exit `0`: **`1049 passed, 25 skipped, 186 subtests passed`** (`477.44s`; +24 new tests: +18 in `test_integer_linalg_benchmarks.py`, +6 in `test_sphere_adams_comparison.py`; exact same 25 skips: 18 `sage.all`, 2 `dask`, 5 `networkx`; `BEFORE_HEAD=AFTER_HEAD=a91667c`, clean before & after) |
| `ruff check src tests --select F,E9` | Exit `0` | Exit `0` |
| `ruff check experiments/integer_linalg_benchmarks.py experiments/sphere_adams_comparison.py --select F,E9` | Exit `0` | Exit `0` |
| `mypy --ignore-missing-imports src/simplicial_tensors` | Exit `0` (`30 source files`) | Exit `0` (`30 source files`) |
| `bandit -q -r src/simplicial_tensors -ll` | Exit `0` (0 findings) | Exit `0` (0 findings) |
| Optional dev env (`-e '.[dev]' 'dask[bag]' networkx`) bounded pytest | Exit `0`: `60 passed, 2 deselected` (0 skips, `232.16s`) | Exit `0`: **`60 passed, 2 deselected`** (0 skips, `296.49s`) |
| Fresh wheel (`pip wheel --no-deps`) | `116,461` bytes, SHA-256 `d35223364e2a02ea69363721089f8fa0db574aee81320d958d4256a820358754` | `116,461` bytes, SHA-256 `cf664b7f8f641799833e64ad0e7d952856022e8bb55e1b7a62a96cda7459cb92` (`src/` & `pyproject.toml` unchanged) |
| Isolated core wheel (`pip check`, `wheel_smoke.py --mode core` + negative `--mode optional`) | Exit `0`; rejected `--mode optional` | Exit `0`; rejected `--mode optional` |
| Isolated optional wheel (`pip check`, `wheel_smoke.py --mode optional` + negative `--mode core`, `horn_map_reduce`) | Exit `0` (`144` missing indices); rejected `--mode core` | Exit `0` (`144` missing indices); rejected `--mode core` |
| Clean detached worktree replay at `TESTED` (`a91667c`, fresh `-e '.[dev]'`) | N/A | `WT_CLEAN_BEFORE=true`, `WT_CLEAN_AFTER=true`, `WORKTREE_PREFIX_AND_ORIGIN_OK`, `pip check` OK, **`1049 passed, 25 skipped, 186 subtests passed`** (`326.65s`), both `ruff` checks, `mypy`, and `bandit -ll` exit `0`, both real-data chart commands (`file` and `-m`) passed, `python -O` rejected |
| Separate SagePod 9-file archive replay (`REV=a91667c`, `export PYTHONPATH="$work/src:$work"`, `/sage/sage -python`, `-p no:faulthandler`) | N/A | **`250 passed, 0 skipped, 0 failed`** (`180.68s`, importing from ephemeral archive; kept separate from core & optional counts) |

*Operational notes:* (1) An initial parallel `TESTED` core run under simultaneous 5-venv `pip` installs and SagePod hit a 30 s subprocess timeout on `test_zero_size_and_seed_zero_and_timeout_parameter_reporting`; re-running uncontended in `.venv` (`477.44s`) and in the clean detached worktree (`326.65s`) passed all `1,049` tests cleanly. (2) A WSL2 disconnect interrupted the first detached worktree run and cleared `/tmp`; stale worktree entries were pruned and fresh detached worktrees were created at `a91667c`, `b6b3bb2`, and `ac293d5` to complete the detached replay and Batch 8 matched replay cleanly.

### Batch 8 matched growth and probe replay (`CONTROL` `b6b3bb2` vs `ADOPTED` `ac293d5`, `--skip-timing`, `b8_` tags)

Executed with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` using the clean `TESTED` driver (`a91667c`, `integer_linalg_benchmarks.py` SHA-256 `253cecc3f61c578612f7856a846b1805fd83bfa60db464a2d25f9ede8241cd40`) against clean detached worktrees and separate editable environments:

- **`CONTROL` (`b6b3bb2ad93ae8e8d7921828f23765fa1a6a261f`):** SHA-256 `48d8c695715f85d213c0ddb3b453df7a13cf65e685cf23d5d22a64e84322bb58`, `verified_tracked_git_blob` on every worker.
- **`ADOPTED` (`ac293d5b2cfb453e8af587beee4f6e9b45a76728`):** SHA-256 `df9e53b3061b8f0b6f471bc0610d857e56405923e51d71553243231cd6af9319`, `verified_tracked_git_blob` on every worker.
- **Totals & deterministic cross-check vs Batch 7:** **`120` growth records (`smoke` 72, `nullity` 30, `dense` $n=20$ 18; `timings=[]`) and `2` adopted bounded HNF probes (`probe_s20261219_n25` ops 1637, peaks `547/543/473`, finals `82/79/5`, `1.381 s`, `73.223 MiB`; `probe_s20261219_n30` ops 2739, peaks `824/820/729`, finals `99/95/5`, `1.5056 s`, `73.621 MiB`; both `ver=passed`, `obs=passed`, `RLIMIT_AS=2048 MiB` applied `True`) — `0` deterministic discrepancies vs Batch 7** across all 122 records under the new §2 dominance inequalities. Ordinary timing paths were verified via the 78 tests in `tests/test_integer_linalg_benchmarks.py`. Raw JSON runs remain untracked under `experiments/results/integer_linalg_benchmarks/runs/`.

---

## 5. Hosted CI status, scope limits, and open questions

- **Prior vs new hosted CI:** Batch 7 report `97471ec` passed all 7 jobs in Actions run `50726381673` (per Batch 7 review). Hosted Actions status for Batch 8 (`a91667c` / `REPORT`) is **queued/unchecked** until pushed and observed on GitHub.
- **Local scope:** Local WSL2 runs cover Python `3.13.5` (core, optional, and separate SagePod `SageMath 10.10`); Python `3.10–3.12` are covered by hosted GitHub Actions CI.
- **Open questions before any Batch 9:** None blocking. Both §2 benchmark peak/final dominance bounds and §3 independent lambda-algebra $E_2$ / chart checks are complete, verified, and documented with zero changes to `src/`, packaging, or CI.
