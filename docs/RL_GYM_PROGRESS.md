# RL Gym — implementation progress log

Append-only. Earlier entries are never edited or deleted.
Protocol: `docs/SDPDP_GYM_SPEC_v2.md` §0.

---

## P1.1 — STARTED 2026-09-12 11:54
Files I will touch: dev/__init__.py, dev/misc/__init__.py, dev/misc/init_modules.py,
docs/RL_GYM_PROGRESS.md

## P1.1 — DONE 2026-09-12 11:59 — awaiting Ritun's verification

Files changed (all new; no existing file modified — `git diff --stat -- run_examples.py src/`
is empty):
- `dev/__init__.py` — empty, makes `dev` a regular package
- `dev/misc/__init__.py` — empty
- `dev/misc/init_modules.py` — the ten `add_*` functions. Import-free by design.
  `add_dev_simulation_environments` -> `{"RLImmediateDecisionsSimulation":
  ("src.rl_gym.sim_env_rl", "RLImmediateDecisionsSimulation")}`;
  `add_fleet_control_modules` -> `{"RLPoolingIRSOnly": ("src.rl_gym.fleetctrl_rl",
  "RLPoolingIRSOnly")}`; the other eight return `{}`.
- `docs/RL_GYM_PROGRESS.md` — this file, created (§0 requires it, did not exist)

Verification — all checks passed, nothing failed:

1. Registration, fresh process (18 assertions, all PASS):
   - `dev_content is not None`
   - all ten `add_*` reachable as attributes on `dev_content`
   - all ten `get_src_*()` getters called and returned without error
   - entry counts vs. the pre-P1.1 baseline, with exactly the two intended deltas:
     sim envs 5 -> 6, fleet control 9 -> 10; routing 8, request 12, repositioning 4,
     charging 1, pricing 2, fleet sizing 2, reservation 1, batch optimizers 2 all unchanged
   - `PoolingIRSOnly` still `("src.fleetctrl.PoolingIRSOnly", "PoolingInsertionHeuristicOnly")`
   - `ImmediateDecisionsSimulation` still
     `("src.ImmediateDecisionsSimulation", "ImmediateDecisionsSimulation")`
   - both RL entries present with the specified tuples
   - `load_fleet_control_module("PoolingIRSOnly")` still resolves to the real class
   - `load_fleet_control_module("RLPoolingIRSOnly")` raises `ModuleNotFoundError:
     No module named 'src.rl_gym'` — confirms the entries are lazy, as intended until P1.3/P1.4

2. Full greedy scenario (`run_examples.py`, `constant_config_depot_cali_sc_1.csv` +
   `example_depot_cali_sc_1.csv`, `random_seed = 42`), ~42 s:
   - `1_user-stats.csv` vs `docs/baseline_user_stats.csv`: **byte for byte identical**
     (`cmp` reports no differing byte; md5 `53879ea79cf211d700f670dee1173dd5` both; 117,056 bytes)
   - ran a second time to separate my change from run-to-run noise: user-stats identical
     across run 1, run 2 and the baseline
   - `docs/baseline_user_stats.csv` not written (mtime still Sep 5 15:26)

Two non-findings, checked rather than assumed:
- `3-0_op-dyn_atts.csv` differs between run 1 and run 2 with no code change in between,
  in exactly the two CPU-time columns (`user_requests` = `G_FCTRL_CT_RQU`, and
  `dyn_fleetsizing_strategy`); `sim_time` and `reservation_time_trigger` are identical.
  The file is wall-clock-nondeterministic by construction, unrelated to P1.1.
- `run_examples.py` line 214 asserts `"number users": 88`; the run reports 288. Pre-existing
  and stale — 88 is the upstream figure for `example_ir_only.csv` (commented out at line 209),
  left behind when the scenario was swapped to the cali pair. `run_examples.py` is untracked-clean
  and the user-stats output matches a baseline generated before `dev/` existed, so the
  simulation is unchanged.

VERIFY findings (§2.7, the only VERIFY items in P1.1):
- The ten `add_*` function names: **matched the spec** — exact names, all ten present, in the
  same order §2.7 lists them (src/misc/init_modules.py lines 35, 52, 73, 91, 104, 115, 126,
  137, 147, 158; `grep -c "dev_content\."` = 10)
- `dev.misc.init_modules` imported inside `try/except ModuleNotFoundError`: **matched the
  spec** — lines 4-8
- `add_*` calls sit inside the `get_src_*()` getters, not at import: **matched the spec** —
  each getter carries its own `if dev_content is not None:` block, so a bare import surfaces
  no problem
- The `add_dev_*` vs `add_*` naming inconsistency §2.7 flags: **matched the spec** — exactly
  two carry the `dev` infix (`add_dev_simulation_environments`, `add_dev_routing_engines`),
  the other eight do not
- Ten `get_src_*()` getters exist for P1.1's verification: **matched the spec** — with their
  own asymmetric naming (`_modules` for request / fleet control / batch optimizer,
  `_strategies` for repositioning / charging / pricing / fleet sizing / reservation)

No correction to §2 is needed; §2.7 is accurate as written.

Five facts found that §2.7 does not state (none contradict it):
1. `src/FleetSimulationBase.py:413` already imports `dev.fleetctrl.LinebasedFleetControl`,
   but only in the `else` branch of `if not operator_module_name == "LinebasedFleetControl"`
   (line 392). Creating `dev/` without `dev/fleetctrl/` leaves that path failing exactly as
   it did before. No scenario changes behaviour.
2. `src/misc/` has no `__init__.py` (implicit namespace package) while `src/__init__.py`
   exists. Created both `dev/__init__.py` and `dev/misc/__init__.py` as the spec specifies;
   `import_module` works either way and explicit packages are less fragile.
3. The `except ModuleNotFoundError` swallows a `ModuleNotFoundError` raised *inside*
   `dev/misc/init_modules.py` too — the symptom would arrive much later as
   `IOError: Fleet control module RLPoolingIRSOnly is invalid!`. Hence the import-free file,
   and a docstring recording the constraint.
4. `src/misc/init_modules.py:6` now prints "Loading modules from development content." on
   every import, in every process, including future `SubprocVecEnv` workers. Verified it goes
   to stdout only — it does not appear in `00_simulation.log` — and touches no output file.
5. `.gitignore` holds only `studies/example_study/results/`, so `dev/` is committable.
   Note that 83 `__pycache__` files are already tracked in this repo, so a bare `git add dev/`
   will pick up `dev/**/__pycache__/*.pyc`; consistent with existing repo convention, but
   Ritun may prefer `git add dev/**/*.py`.

Decisions:
- Asked: May I create the four files (`dev/__init__.py`, `dev/misc/__init__.py`,
  `dev/misc/init_modules.py`, `docs/RL_GYM_PROGRESS.md`)? Flagged that the P1.1 verification
  run re-runs `create_or_empty_dir` over
  `studies/example_study/results/example_depot_time_pool_irsonly_rs_42/`, which is gitignored
  and whose contents were already byte-identical to the docs baseline.
  Ritun: "Yes, go ahead."

---

## P1.2 — STARTED 2026-09-12 12:24
Files I will touch: src/misc/globals.py, src/FleetSimulationBase.py, src/demand/demand.py,
src/fleetctrl/FleetControlBase.py, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.2 — DONE 2026-09-12 12:46 — awaiting Ritun's verification

Files changed:
- `src/misc/globals.py` — added `G_SKIP_OUTPUT = "skip_output"` and `G_RL_MODE = "rl_mode"`
- `src/FleetSimulationBase.py` — cached `self.skip_output` / `self.rl_mode` in `__init__`;
  guarded `create_or_empty_dir`, `save_scenario_inputs()`, the `2_vehicle_types.csv` write,
  the op-stats write inside `record_stats` (clear kept outside the guard), and in `run()`
  `save_final_state()` and `evaluate()`; RL-mode-only once-per-process logging guard with a
  `NullHandler` and forced warning level under `skip_output`
- `src/demand/demand.py` — `self.skip_output` in `Demand.__init__`; guarded the `to_csv` in
  `save_user_stats`, keeping `self.user_stat_buffer = []` outside the guard
- `src/fleetctrl/FleetControlBase.py` — `self.skip_output` in `__init__`; guarded the `to_csv`
  in `record_dynamic_fleetcontrol_output`, keeping `self.dyn_output_dict = {}` outside the
  guard; guarded `self.repo.record_repo_stats()`
- `docs/SDPDP_GYM_SPEC_v2.md` — folded in the four corrections agreed this turn (below)
- `docs/RL_GYM_PROGRESS.md` — this entry

`record_remaining_assignments()` and `demand.record_remaining_users()` left unguarded, per
decision A.

Verification — everything passed; one probe of mine was wrong and was corrected, and one
pre-existing simulator behaviour was found (both below):

1. Default config (no `skip_output`), full run: `1_user-stats.csv` **byte for byte identical**
   to `docs/baseline_user_stats.csv` (`cmp` clean, md5 `53879ea79cf211d700f670dee1173dd5`), and
   all nine usual output files produced.
2. `skip_output = 1`, full run pointed at the populated results directory: no file deleted, no
   file added, no file modified (md5 + size snapshot before/after).
3. All four buffers empty after that run: `user_stat_buffer`, `op_output[0]`,
   `operators[0].dyn_output_dict`, and `repo` confirmed `None` so the fourth guarded write site
   is unreached in this scenario. Also asserted `operators[0].sim_vehicles[0].op_output is
   sim.op_output[0]` — the in-place `.clear()` does reach the vehicles' shared list.
4. Callback survival with output off: `record_user` fired 445 times and appended 445 rows,
   reconciling exactly with the 445 rows in `baseline_user_stats.csv`. `record_boarding` fired
   for 288 distinct rids, reconciling exactly with the 288 baseline rows carrying a
   `pickup_time`; the set difference is empty in both directions.
5. Logging. RL mode: a second construction in the same process adds no handler (1 -> 1) and the
   only handler is a `NullHandler`, so no log file is opened. Non-RL: two constructions in one
   process still rebuild the handler onto each scenario's own `00_simulation.log` (verified both
   files exist on disk), handler count stays at 1, and `FleetSimulationBase._logging_configured`
   is never set. Non-RL behaviour is unchanged.
6. All four edited modules byte-compile; grep for `to_csv` / `.write(` / `open(` across them
   shows every remaining write site sitting inside a guard.

A probe of mine that was wrong, not the code: I first asserted that `demand.rq_db` would still
be populated at the end of a run and that pickups could be counted off it. Both are false by
design — `rq_db` entries are deleted as each rider terminates (`demand.py` lines 255 and 276),
so an empty `rq_db` at the end is the expected state and `record_remaining_users` correctly
finds nothing left to sweep. Replaced with the direct invocation counting in check 4.

Pre-existing behaviour found, unrelated to P1.2 but material to P1.7: **`record_boarding` fires
twice for rid 50** — 289 calls for 288 distinct rids. Both calls are for vid 4 at the same
`pu_pos` (node 1391) and arrive through the same path
(`update_sim_state_fleets` -> `demand.record_boarding`), at `sim_time = 33032.898...` and then
at `sim_time = 33230`. The baseline CSV records `pickup_time = 33230.0`, so the later call wins:
`user_boards_vehicle` overwrites `pu_time` on each call. This is not caused by P1.2 —
`skip_output` touches no simulation logic, and the default-config run of this same code is
byte-identical to the pre-P1.2 baseline. It matters for P1.7 because §6.1 charges
`+w_pickup - w_wait * (pu_time - rq_time)/60` on `record_boarding`: without per-rid idempotency
`on_pickup` would pay rid 50 twice, and charging on the first call would use a `pu_time` that
never reaches the output file. §6.4 requires `on_exit` to be idempotent but says nothing about
`on_pickup`. Flagged for P1.7, not acted on here.

VERIFY findings:
- All three buffers still clear when writes are suppressed: **matched the spec**, and the
  spec's warning is exactly right — all three clears sit inside their write blocks, so each
  guard wraps the write statement only. Confirmed at runtime in check 3.
- Every file write in `src/FleetSimulationBase.py` covered by a guard: **matched the spec** —
  `to_csv` / `.write(` / `open(` finds lines 432, 448+449, 569, 620 (487 is commented out),
  i.e. the four locations and five statements the spec describes; 448 and 569 sit inside
  `save_scenario_inputs` / `save_final_state`, guarded at their call sites, and 620 is reachable
  only through `record_stats` (callers: `run()` and `record_remaining_assignments()`).
  **Two sites those greps do not find**, both now guarded and both recorded in the spec:
  `create_or_empty_dir` (reaches `os.makedirs` / `os.remove` / `os.rmdir`) and
  `logging.FileHandler(self.log_file)`, whose construction is what creates `00_simulation.log`.
- Nothing under `src/evaluation/` reads `2_vehicle_types.csv`: **DIFFERED** —
  `src/evaluation/standard.py:226` and `src/evaluation/standard_with_peak.py:230` both
  `pd.read_csv(os.path.join(output_dir, "2_vehicle_types.csv"))`. The spec's contingency holds:
  `evaluate()` is guarded by the same flag, so write and read are suppressed together and
  evaluation runs are unaffected. Spec updated to state the finding.

Spec changes made this turn (§7 P1.2):
- Files line now lists `src/demand/demand.py` and `src/fleetctrl/FleetControlBase.py`.
- "Do NOT guard" extended to `demand.record_remaining_users()`, with the argument.
- `self.repo.record_repo_stats()` added as a fourth write site to guard.
- `op_output[op_id]` shared-list note added: the clear must stay in-place `.clear()`.
- `create_or_empty_dir` and `logging.FileHandler` recorded as file-touching sites the
  prescribed greps miss.
- `src/evaluation/` VERIFY replaced with the finding.
- Logging guard scoped to RL mode, with the `run_examples.py` sequential-run reasoning.
- "How Ritun verifies" updated for the RL-mode-only logging guard.

Decisions:
- Asked: (A) guard `demand.record_remaining_users()` or not; (B) blanket vs RL-scoped logging
  guard; (C) P1.2's file list omits two files.
  Ritun: all three accepted as proposed — leave `record_remaining_users` unguarded, scope the
  logging guard to RL mode with non-RL behaviour bit-identical, update the Files line.
- Asked: leave `self.repo.record_repo_stats()` unguarded since `repo` is None here?
  Ritun: guard it too — "skip_output = 1 produces no files" should hold unconditionally.

---

## P1.3 — STARTED 2026-09-12 16:19
Files I will touch: src/rl_gym/__init__.py, src/rl_gym/fleetctrl_rl.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.3 — DONE 2026-09-12 16:26 — awaiting Ritun's verification

Files changed — both new; **no existing source file modified** (`git diff --stat -- src/` is
empty; `RLPoolingIRSOnly` resolves through the P1.1 dev hook):
- `src/rl_gym/__init__.py` — package marker, deliberately import-free
- `src/rl_gym/fleetctrl_rl.py` — `PendingDecision` and
  `RLPoolingIRSOnly(PoolingInsertionHeuristicOnly)` with `build_assignment_context`,
  `commit_assignment_choice`, greedy-fallback `user_request`, `set_reward_tracker`, and the
  `_record_request_cpu_time` helper
- `docs/SDPDP_GYM_SPEC_v2.md` — corrections 6 and 7 and the CPU-timing decision (below)
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification — everything passed:

1. **Byte-for-byte, the Phase 1 headline test.** Full day with `op_module = RLPoolingIRSOnly`,
   no gym: `1_user-stats.csv` **identical to `docs/baseline_user_stats.csv`** (`cmp` reports no
   differing byte; md5 `53879ea79cf211d700f670dee1173dd5`; 117,056 bytes).
2. **Byte-for-byte again with a reward tracker attached.** Re-ran the same day with a stub
   tracker on `set_reward_tracker`: still identical, same md5. This is what proves the two
   label hooks are pure bookkeeping that does not perturb the simulation.
3. **Request reconciliation, exact:** 436 decisions + 0 reservation-branch + 9 empty-candidate
   + 0 same-origin-destination + 0 duplicate-rid = **445**. Every request in exactly one bucket.
   The 9 empty-candidate cases match the figure in §2.8.
4. **Tracker labels:** `note_no_candidates` fired for exactly 9 rids
   (79, 85, 86, 220, 264, 266, 332, 341, 372) — the same 9 as bucket 3, and P1.7's expected
   count. `note_rejection` fired 0 times under greedy, as P1.7 expects.
5. **Per-decision invariants asserted on all 436 decisions:** slot 0 is the `argmin`; the
   candidate list is sorted ascending by `delta_cfv`; no vid appears twice, so `vid -> plan` is
   a function. Candidate list length: min 1, median 5, mean 4.60, max 11, with 13 lists longer
   than K=8 (relevant to P1.5 truncation).
6. **Paths greedy never reaches**, on a truncated run driven by a scripted policy: 20
   rejections via `choice=None` produced `note_rejection` exactly 20 times, left no rejected rid
   in `tmp_assignment`, and yielded no real offer; 41 assignments at the **last** candidate
   index (deliberately not slot 0) committed without error.
7. **Bounds assertion** in `commit_assignment_choice` rejects `choice` of 2 and 5 against a
   2-candidate list and rejects -1, each with the rid in the message.
8. `_reward_tracker` defaults to `None`, so non-RL scenarios are unaffected.

VERIFY findings:
- `insertion_with_heuristics` side effects on `fleetctrl` state: **DIFFERED from "none" — one
  exists, and it is benign.** `insert_prq_in_selected_veh_list` calls
  `veh_plan.set_utility(current_vehplan_utility)`, mutating `fleetctrl.veh_plans[vid]` by
  caching the utility when it was `None`. No restoration is needed: `build_assignment_context`
  calls `insertion_with_heuristics` exactly once per actionable request at the same point the
  parent calls it, so the mutation is identical. Nothing touches `rid_to_assigned_vid` and
  nothing reassigns `veh_plans`.
- `op_vpi_nr_plans` (`G_VPI_KEEP`) unset so at most one plan per vid: **matched the spec, and
  more strongly than it assumed.** The key is absent from the constant config and is never
  added to `rv_heuristics` (`FleetControlBase.py` lines 174–203), *and*
  `insert_prq_in_selected_veh_list` defaults `nr_plans_per_vehicle` to 1 and truncates
  `keep_plans[:1]`. So `vid -> plan` is a function unconditionally, not merely by config.
  Confirmed empirically in check 5.

Three facts checked beyond the VERIFY list, all de-risking the byte gate:
- **No RNG anywhere in the insertion path.** `random` is imported at `PoolingIRSOnly.py:3` but
  never used, and `insertion.py` / `searchVehicles.py` contain no `random` reference at all.
  The §0 failure mode "the build/commit split consumes global RNG differently" cannot arise
  through this path.
- `rv_heuristics` is `{}` in the reference scenario (the run banner prints `RV Heuristics: {}`),
  so no post-insertion truncation fires and the returned list is the complete sorted list.
- `min(list_tuples, key=lambda x: x[2])` is exactly `list_tuples[0]`: the sort in `insertion.py`
  is a stable ascending `sorted()` and `min` returns the first minimum on ties. D3 holds.

Spec changes made this turn:
- §1 and §4: "duplicate rid" removed — three internal-resolution cases, not four, because the
  parent has no duplicate-rid branch (lines 109–111 overwrite `rq_dict[rid_struct]`).
- P1.3: same correction; plus the `G_FCTRL_CT_RQU` bookkeeping now stated to apply to the
  reservation and empty-candidate branches only, the `o_pos == d_pos` branch returning before
  it; plus `cpu_t0` renamed `cpu_elapsed` with the CPU-time accounting decision recorded.
- P1.10: duplicate-rid bucket kept, expected 0, with a note that non-zero means the source
  changed.

Note: P1.3 verification left two gitignored result directories,
`studies/example_study/results/p13_rl_greedy_check/` and `p13_tracker_greedy_check/`. Both are
reproducible and safe to delete. `example_depot_time_pool_irsonly_rs_42/` was not touched and
still matches the baseline.

Decisions:
- Asked: (6) the spec lists a duplicate-rid internal-resolution case the parent does not have;
  (7) the `o_pos == d_pos` branch skips the CPU-time bookkeeping, contradicting "including the
  `G_FCTRL_CT_RQU` bookkeeping".
  Ritun: both corrections accepted. Remove "duplicate rid" from §1, §4 and P1.3; keep P1.10's
  bucket and note that a non-zero value means the source changed. Do not add bookkeeping to the
  `o_pos == d_pos` branch; amend P1.3 to scope the bookkeeping to the other two branches.
- Asked: should commit time the whole build-to-commit span, folding in agent latency, or sum
  the two computation spans and exclude the wait?
  Ritun: sum the spans, exclude the wait — `G_FCTRL_CT_RQU` should measure fleet-control
  computation, not policy inference plus scheduler latency, and it surfaces in evaluation runs
  where the contamination would be worst. Rename `PendingDecision.cpu_t0` to `cpu_elapsed`, a
  duration rather than a timestamp, with commit adding its own span before writing.

---

## P1.4 — STARTED 2026-09-12 17:00
Files I will touch: src/rl_gym/sim_env_rl.py, docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PROGRESS.md

## P1.4 — DONE 2026-09-12 17:07 — awaiting Ritun's verification

Files changed — one new source file; **no existing source file modified**
(`git diff --stat -- src/` is empty):
- `src/rl_gym/sim_env_rl.py` — `RLImmediateDecisionsSimulation` with `step_generator`,
  `run_generator` and the `_rl_operator` guard
- `docs/SDPDP_GYM_SPEC_v2.md` — §2.2 undecided-traveller finding, P1.4 Files line, the
  try/finally scoping reason, the raise-don't-fall-back rule, the two presentation deviations
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification — everything passed:

1. **Byte-for-byte.** A driver calling `run_generator()` and sending `0` at every yield, with
   `sim_env = RLImmediateDecisionsSimulation` and `op_module = RLPoolingIRSOnly`, no gymnasium:
   `1_user-stats.csv` **identical to `docs/baseline_user_stats.csv`** (`cmp` reports no
   differing byte; md5 `53879ea79cf211d700f670dee1173dd5`).
2. **436 gym steps**, matching P1.3's 436 decisions exactly. Slot 0 asserted to be the `argmin`
   and the candidate list asserted non-empty at every yield.
3. **Wrong operator raises.** With `op_module = PoolingIRSOnly` the generator raises `TypeError`
   on the first `next()`, and the message names both `RLImmediateDecisionsSimulation` and
   `PoolingIRSOnly`. No silent fallback to `user_request`.
4. **`close()` mid-episode is clean and cheap.** After 6 steps, `close()` raised nothing,
   returned in 0.000 s, left the generator exhausted, and — the point of the try/finally
   scoping — ran **neither** `record_remaining_assignments` nor `record_remaining_users`.
5. **Reject through the generator:** `send(None)` committed 8 rejections without error.
6. **`_started` guard:** a second `run_generator()` on a used simulation object yields nothing
   (trap 7).
7. `src/rl_gym/sim_env_rl.py` byte-compiles.

Timing figures, for P1.10's results file: 436 steps in 37.93 s wall, 11.5 steps/second;
inter-step wall gaps min 0.0068 s, median 0.0759 s, mean 0.0864 s, p95 0.1664 s, max 0.4497 s.

VERIFY findings (both from §2.2, checked here because P1.4 is where `step()` is mirrored):
- Interleaved per-request processing as claimed: **matched the spec.** The loop at
  `ImmediateDecisionsSimulation.py` ~line 91 completes `user_request`, `get_current_offer`,
  `receive_offer` and `_rid_chooses_offer` for one request before starting the next, so the
  heuristic does re-run against an updated plan for a same-timestamp arrival. The proposal's
  §3.1 requirement is satisfied natively; no change needed.
- Whether `get_undecided_travelers` is ever non-empty: **verified empirically — it is not.**
  Over a full day it was empty at all 4,480 steps, and all 445 requests reached `user_request`
  exactly once. No rid produces a second decision epoch. Recorded in §2.2 along with *why*:
  the guarantee is config-dependent, resting on `check_sim_env_spec_inputs` enforcing
  `user_max_decision_time == 0`; a non-zero value would let riders stay undecided across steps
  and silently produce two epochs for one rid.

One implementation detail worth recording: `_end_realtime_plot()` is **not** called
unconditionally in the `finally`. The parent calls it as the last statement of `run()`, after
finalisation, so calling it right after the loop would reorder teardown relative to
`record_stats` / `evaluate` on the normal path. It is instead guarded by a `completed` flag —
the `finally` tears the plot down only on an abort (GeneratorExit or an escaping exception),
and the normal path calls it at the end exactly where `run()` does. With
`realtime_plot_flag = 0` in the reference scenario both are no-ops, so this is about not
leaving a latent ordering bug for whoever enables plotting.

Spec changes made this turn:
- §2.2: the interleaving item recorded as verified; the undecided-traveller VERIFY replaced
  with the finding, the mechanism, and the `user_max_decision_time == 0` dependency.
- P1.4: Files line reduced to `src/rl_gym/sim_env_rl.py`; the `load_simulation_environment`
  contingency dropped; try/finally scoping and its reason added; the raise-don't-fall-back rule
  added; the tqdm and timing-report suppression recorded.
- D3 and P1.10: `K = 8` confirmed against the measured candidate-length distribution
  (436 decisions, min 1, median 5, mean 4.60, max 11, 13 exceeding K), recorded as the figure
  P1.10 must reproduce.
- P2.6: slot-selection frequency must be logged — frequent selection of slot 7 means `K` is
  binding.

Decisions:
- Asked: (1) P1.4's Files line lists `src/misc/init_modules.py`, which the P1.1 dev hook makes
  unnecessary; (2) tqdm and the timing report across a thousand episodes; (3) what belongs in
  the try/finally.
  Ritun: all three accepted. Files line is `src/rl_gym/sim_env_rl.py` only and the
  `load_simulation_environment` contingency is dropped; suppress tqdm and the report under
  `skip_output` and keep them otherwise; loop in the try with `_end_realtime_plot` in the
  finally and finalisation only after normal completion, with the reason noted — an aborted
  episode must not advance the simulation past `end_time`.
- Asked: raise or fall back when the operator is not RL-capable?
  Ritun: raise, naming both the `sim_env` and the `op_module`. A silent fallback means training
  runs greedy while reporting that it is learning, and it would surface weeks later as a
  trained policy matching the baseline exactly.
- Ritun: `K` stays at 8, justified by the P1.3 distribution. Record it in P1.10's results file
  and note in P2.6 that slot-selection frequency should be logged.

---

## P1.5 — STARTED 2026-09-12 21:12
Files I will touch: src/rl_gym/spaces.py, tests/test_rl_gym_spaces.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Note: this session was interrupted by a usage limit after P1.5 was approved but before any
file was written. Resume check found P1.4 committed with a matching DONE, no P1.5 STARTED
entry, and no P1.5 code — the item never began, so there was nothing to salvage. The one
uncommitted file at that point was the P1.10 gap-distribution spec amendment, which Ritun
committed separately as 8909652.

## P1.5 — DONE 2026-09-12 21:16 — awaiting Ritun's verification

Files changed — two new; **no existing source file modified** (`git diff --stat -- src/` is
empty):
- `src/rl_gym/spaces.py` — `make_action_space`, `reject_action`, `truncate_candidates`,
  `candidate_slot_validity`, `build_action_mask`. Pure functions, no state; `K` is passed in,
  since it is owned by `SDPDPAssignmentEnv` (P1.8).
- `tests/test_rl_gym_spaces.py` — 29 stdlib `unittest` tests. `tests/` created.
- `docs/SDPDP_GYM_SPEC_v2.md` — P1.6 `is_valid` requirement and trap 12
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification — **29 tests, all pass** (`python -m unittest discover tests`, 0.008 s):

The three cases P1.5 names:
1. Truncation preserves input order exactly — including a tied-`delta_cfv` list in an order no
   sort would produce, and a deliberately *descending* list that must come back descending.
   That is the direct test that no sort or tie-break is applied (D3, trap 10).
2. Fewer than `K` candidates: validity is `[True]*n + [False]*(K-n)` and the mask masks only
   the surplus slots.
3. `K` larger than the candidate count leaves the list unchanged; `K` smaller takes a prefix of
   the first `K`, so the dropped candidates are always the most expensive ones.

Beyond those: exactly `K` candidates; empty list; `n_candidates` of 0 leaving reject as the
only legal action; reject always legal across `n = 0..14`; mask never all-`False` across
`n = 0..14` and `K in {1, 2, 8, 20}`; mask shape `(K+1,)` and dtype `bool`;
`ValueError` on `k_max <= 0` and negative `n_candidates`, `TypeError` on non-int arguments
(including `bool`, which is an `int` subclass and would otherwise slip through);
`truncate_candidates` returning a new list so a caller's mutation cannot reach back into
`PendingDecision.candidates`.

Three invariants later work items depend on, asserted here so a drift fails loudly:
- **mask[:K] is exactly `candidate_slot_validity(n, K)`** across `n = 0..14` — trap 12's
  single-source requirement, checked rather than merely documented.
- **validity agrees with truncation length** across `n = 0..14`: exactly the slots truncation
  fills are the valid ones, and no others.
- **every unmasked slot `k < K` is a legal index into the truncated list** — the same condition
  `RLPoolingIRSOnly.commit_assignment_choice` asserts, so the mask can never offer an action
  that commit would reject.
- `len(build_action_mask(n, K)) == make_action_space(K).n` for `K in {1, 2, 8, 20}` — an
  off-by-one here would silently shift which slot MaskablePPO thinks it is choosing.
- The candidate lengths actually observed on the reference day (1, 4, 5, 8, 9, 11) all behave,
  covering both sides of `K = 8`.

Also confirmed `import src.rl_gym.spaces` pulls in only `src.rl_gym` and itself — no FleetPy
fleet-control stack — so the unit tests stay fast and P1.8 can import it cheaply.

VERIFY findings: **P1.5 contains no `VERIFY` items** (confirmed by grep over the work item's
spec text: zero matches). Nothing to record.

Spec changes made this turn:
- P1.6: `CandidateObserver` must derive `is_valid` from `spaces.candidate_slot_validity`, never
  from a fresh `k < len(candidates)`, with a pointer to trap 12.
- New trap 12: the action mask and the `is_valid` feature must come from one source; two
  independent computations can drift with nothing raising, and the likely reintroduction is a
  later "simplification" of `is_valid` to an inline `k < len(candidates)` in `CandidateObserver`
  — an expression that looks equivalent and is in fact what the shared function evaluates,
  until one side changes.

Decisions:
- Asked: `pytest` is absent from the `fleetpy_rl` environment and from `env_fleetpy_rl.yml`, and
  the repo has no existing test suite; P1.5's Files line names no test file.
  Ritun: use stdlib `unittest`, no new dependency. `tests/` and the separate file name
  `tests/test_rl_gym_spaces.py` are both fine; keep `tests/test_rl_gym.py` for P1.10's rollout
  gate.
- Asked: put `translate_action` in `spaces.py` next to the mask, or leave it to P1.8?
  Ritun: leave it to P1.8 — agreed, to avoid bundling two work items.
- Ritun: the mask/`is_valid` coupling goes into the spec now rather than at P1.6, so it does not
  exist only in chat if a session ends.

---

## P1.6 — STARTED 2026-09-12 22:30
Files I will touch: src/rl_gym/observers.py, tests/test_rl_gym_observers.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.6 — DONE 2026-09-12 22:40 — awaiting Ritun's verification

Files changed — two new; **no existing source file modified** (`git diff --stat -- src/` is
empty):
- `src/rl_gym/observers.py` — `AbstractObserver` (with `observe`, `output_length`,
  `observe_vector`), `signed_log1p`, `CandidateObserver` (3*K), `GlobalStateObserver` (4)
- `tests/test_rl_gym_observers.py` — 37 stdlib `unittest` tests
- `docs/SDPDP_GYM_SPEC_v2.md` — §5.1 rewritten per the decisions below; §5.2 availability-count
  note
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification:

**Unit tests: 66 pass across the suite** (37 new for P1.6, plus P1.5's 29), 0.011 s.
Covering `signed_log1p` oddness, strict monotonicity, and that `argmin` over the transform
agrees with `argmin` over raw `delta_cfv` on 200 random draws (P1.10 depends on that);
`is_valid` sourced from `candidate_slot_validity` for every `n` in 0..11; padded slots all-zero
across all three features; the offered-wait formula against the `_create_user_offer`
computation; the normalizer read from `scenario_parameters` rather than hardcoded (checked by
swapping `op_max_wait_time` to 4200, trap 8); truncation preserving order; `time_sin`/`time_cos`
as absolute clock time including the midnight wrap, and distinct from episode progress;
progress endpoints, midpoint, and clipping past `end_time`; `idle_fraction` excluding
`OUT_OF_SERVICE` from the denominator, counting only `VRL_STATES.IDLE` and not `WAITING` /
`PLANNED_STOP` / `REPO_TARGET`, and guarding the divide for an all-out-of-service and an empty
fleet; observer lengths summing to `3*K + 4` for `K` in 1, 4, 8, 16.

**Full scripted greedy day, 436 decision epochs, every check passed:**
- observation length 28 = `3*K + 4` at every epoch, all identical
- dtype `float32` everywhere
- **no NaN and no inf** across all 12,208 scalars
- slot 0's `delta_cfv` is the minimum over valid slots at all 436 epochs
- `is_valid` equals the action mask's candidate half at all 436 epochs (trap 12, enforced
  rather than assumed)
- episode progress within [0, 1]; offered wait non-negative on every valid slot

Observed feature ranges over the day: `is_valid` 0–1 (mean 0.568); `delta_cfv` −14.508 to 0.000
(mean −7.851); `offered_wait` 0.000–0.9999 (mean 0.398); `time_sin` −1.000 to 0.965; `time_cos`
−1.000 to 0.259; `day_progress` 0.0013–0.9643; `idle_fraction` 0.000–1.000 (mean 0.190).

**A premise in the spec turned out to be false, and it is one added this same turn.** Real
`delta_cfv` values on this scenario are **negative** — transformed range [−14.508, 0.000], the
0.000 end being padding, so the raw most-negative value is about −2.0e6. Inserting a request
*improves* the objective, because an unserved request carries a penalty, and stock's
`min(list_tuples, key=...)` therefore picks the most negative delta. Consequently **padding at
0.0 is the largest value in the slot, not the smallest**, and a naive unrestricted `argmin`
over all `K` slots would still land on slot 0.

That inverts the stated rationale in two places: P1.10's "padded slots, whose `delta_cfv` is
padding rather than a cost and would win", and the sentence added to §5.1 this turn, "a padded
`delta_cfv` of 0.0 wins a naive `argmin` over positive real costs". The **decision** is
unaffected — 0.0 remains the right padding value, on the `VecNormalize` argument alone — and the
**instruction** to restrict the scripted driver to `is_valid` should stand, because it is
correct regardless of sign and the sign is a property of this objective function rather than of
the design. But the justification is wrong and the spec should not keep it. A side effect worth
naming: P1.10's byte-for-byte gate would pass even with the `is_valid` restriction removed, so
that test does not actually protect against a padding bug on this scenario. Correction proposed
to Ritun, not yet applied.

**`OUT_OF_SERVICE` vehicles are real and frequent on this day**, which makes the dead-code
finding consequential rather than cosmetic: of 12 vehicles, between 0 and 4 are out of service
at a decision epoch (mean 0.45), and **147 of the 436 epochs have at least one**. Had the
observer used the upstream `== 5` comparison, feature 4's denominator would have been a constant
12 and the feature wrong at a third of all decisions.

VERIFY findings — P1.6 carries no `VERIFY` markers of its own, but it depends on three §5.1
source claims, all checked:
- `pax_info[rid][0] - prq.rq_time` as the offered wait: **matched the spec, and it is the
  authoritative formula.** `PoolingIRSOnly._create_user_offer` (~line 365) unpacks
  `pu_time, do_time = assigned_vehicle_plan.pax_info.get(prq.get_rid_struct())` and quotes
  `pu_time - prq.rq_time`. Feature 3 reproduces it exactly.
- `VRL_STATES` values: **matched the spec.** `IDLE = (0, "idle")`,
  `OUT_OF_SERVICE = (5, "out_of_service")`, with `WAITING (4)`, `PLANNED_STOP (6)` and
  `REPO_TARGET (7)` all distinct, as feature 4 requires.
- `veh_search_for_immediate_request` skipping `OUT_OF_SERVICE` at `searchVehicles.py` ~line 21:
  **DIFFERED — that line is dead code.** `VRL_STATES` is a plain `Enum` whose members hold
  `(int, str)` tuples and which defines no `__eq__` against ints, so
  `VRL_STATES.OUT_OF_SERVICE == 5` is unconditionally `False` (verified at runtime);
  `veh_obj.status` is always an enum member (`Vehicles.py` ~line 68). The same inert comparison
  appears at `searchVehicles.py` ~line 90 and `insertion.py` ~line 414. The **live** filter is
  `simple_insert` at `insertion.py` ~line 36, which uses the correct enum comparison and returns
  early, so an out-of-service vehicle yields no insertion and never becomes a candidate. §5.1's
  conclusion stands; only its citation was wrong. This is upstream FleetPy, not this fork.
  Ritun verified the finding independently.

Spec changes made this turn:
- §5.1: features 1–2 and 3 documented as different quantities, with `t_of_day` as absolute clock
  time and feature 3 as episode progress, plus the note that the circular encoding is convention
  here because this day never wraps midnight.
- §5.1: feature 4's justification recited to `simple_insert` (`insertion.py` ~36) as the live
  filter, with an explicit note that `searchVehicles.py` ~21, ~90 and `insertion.py` ~414 are
  inert comparisons that have never fired, that this is upstream FleetPy rather than a defect
  introduced here, and that "fixing" them would change which vehicles are considered and break
  every byte-for-byte comparison.
- §5.1: feature 4 recorded as a coarse fleet-utilisation signal rather than a true availability
  count, because `simple_insert` also skips `no_show_event` vehicles.
- §5.1: padding documented as 0.0 for all three features of an unoccupied slot. **The
  `VecNormalize` half of that rationale holds; the `argmin` half is disproven above and needs
  correcting.**
- §5.2: a proper availability count added to the global block — the fraction of the fleet that
  could actually receive the request, excluding both `OUT_OF_SERVICE` and `no_show_event`, with a
  note that the two notions diverge exactly while a no-show is being waited out.

Decisions:
- Asked: is `t_of_day` absolute clock time or episode fraction, given §5.1 lists `sin`/`cos` of
  it *and* "fraction of the day elapsed"?
  Ritun: different quantities, as read — `sin`/`cos` over `(sim_time mod 86400)/86400` for
  absolute clock time, feature 3 as episode progress for the D6 horizon signal. Note that the
  `sin`/`cos` pair is convention here since this day never wraps midnight.
- Asked: what value pads an invalid slot?
  Ritun: 0.0 for all three features; beyond the `argmin` argument, a large sentinel would distort
  `VecNormalize`'s per-feature running statistics in Phase 2.
- Asked: feature 4's denominator is broader than the set of vehicles that could actually serve
  the request, because `simple_insert` also excludes `no_show_event` vehicles.
  Ritun: implement §5.1 as written and record the narrowing; note the proper availability count
  in §5.2's global block.
- Ritun: correct §5.1 to cite `simple_insert` as the live filter and state explicitly that the
  three `== 5` comparisons are inert upstream code, so it does not later read as our bug.

## P1.6 — FOLLOW-UP 2026-09-12 23:09 — corrections after Ritun's verification

Ritun approved correcting the two passages whose reasoning P1.6 disproved, plus the D3 ordering
language, plus a test with teeth.

Files changed:
- `docs/SDPDP_GYM_SPEC_v2.md`
  - §5.1 padding: the `argmin` rationale removed. `VecNormalize` is now stated as the whole
    justification for 0.0, with the measured fact recorded — real `delta_cfv` is negative
    (transformed range [−14.508, 0.000] over 436 decisions, raw minimum about −2.0e6), so
    padding at 0.0 is the largest value in the slot, not the smallest.
  - P1.10: the rationale replaced. The `is_valid` restriction is required **independent of the
    sign of `delta_cfv`**, the sign being a property of this objective function
    (`distance_and_user_times_with_walk` penalises unserved requests, so serving one improves
    the objective) and changeable with a different control function, scenario, or Phase 2
    shaping. Records explicitly that the byte-for-byte gate would pass with the restriction
    removed and so does not by itself protect against a padding bug.
  - D3: "the `k`-th cheapest candidate" replaced with exact ordering language — ascending by
    `delta_cfv`, element 0 the minimum and most negative, each later slot larger, and **a more
    negative `delta_cfv` is a larger improvement to the objective**. "Cheapest" is now avoided
    deliberately and the reason is stated. The truncation note no longer says "most expensive
    candidates" but "the largest `delta_cfv` values, i.e. the weakest insertions".
  - P1.10 additionally now requires its driver to select through a **tested helper** rather than
    an inline `np.argmin`, with a test that fails if the restriction is dropped — "a guard with
    no test that fails when it is removed is decoration".
- `tests/test_rl_gym_observers.py` — new `TestPaddingMustNotCompeteInArgmin`, 6 tests.

Verification: **72 tests pass** (66 before, 6 new), 0.011 s.

The new tests supply the counter-example the real scenario does not, using positive `delta_cfv`
in the valid slots with 0.0 padding: that padding is then strictly the minimum; that an
unrestricted `argmin` lands on a **padded** slot and is wrong; that the restricted `argmin`
returns slot 0; that this holds for every valid-slot count 1..K, with the unrestricted form
disagreeing whenever a padded slot exists; that the restricted form is also correct under the
real scenario's negative costs, where the two coincide — so the restriction is harmless as well
as necessary; and the single-valid-slot case.

**Scope note, stated plainly:** these 6 tests pin the *contract and the counter-example*. They do
not yet make a removed guard fail, because the guard lives in P1.10's driver, which does not
exist. That is why the spec now requires P1.10's driver to go through a tested helper. The direct
"remove the restriction, a test fails" coverage lands in P1.10.

---

## P1.7 — STARTED 2026-09-12 23:54
Files I will touch: src/rl_gym/reward.py, src/demand/demand.py,
tests/test_rl_gym_reward.py, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.7 — DONE 2026-09-13 00:04 — awaiting Ritun's verification

Note on the working tree: the P1.6 FOLLOW-UP changes above (spec corrections plus
`TestPaddingMustNotCompeteInArgmin`) were not committed before P1.7 began, so they sit in the
tree alongside this item. Last commit is 6baf6c1 "RL-GYM: add minimal observation builders".

Files changed:
- `src/rl_gym/reward.py` — **new.** `RewardTracker` with `on_pickup`, `on_exit`,
  `note_rejection`, `note_no_candidates`, `flush`, `episode_summary`, plus `classify` and
  `DEFAULT_REWARD_WEIGHTS` (the §6.1 values).
- `src/demand/demand.py` — **modified**, +23 lines, three `# RL-GYM:` sites: the two callback
  attributes defaulting to `None` in `Demand.__init__`, the exit hook in `record_user`, and the
  boarding hook at the end of `record_boarding`. Both hooks are `None`-guarded and wrapped in
  `try/except` so a reward bug can never kill a simulation.
- `tests/test_rl_gym_reward.py` — **new**, 34 stdlib `unittest` tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — §6.4 eighth branch and its notes; §2.4 corrections.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed:

**Unit tests: 106 pass across the suite** (34 new for P1.7), 0.011 s. Covering the §6.1 weight
values; unknown-weight keys rejected so a config typo cannot silently do nothing; the pickup
term; last-write-wins across a repeat, including one that straddles a `flush` boundary; the
dedupe-on-first counter-example (stale 92.9 s vs realized 290 s); every §6.4 branch in order,
with each earlier branch shown to win against all later flags set; `no_show` gated on
`pu_time is None` and checked after `diffusion_cancelled`; `chosen_operator_id = 0` counting as
accepted, since operator 0 is falsy and the check must be `is not None`; no fallback to rider
decline; `on_exit` idempotent across three calls; labels charging nothing until `on_exit`;
`w_horizon = 0` counted but not charged, and charged when non-zero; `flush` summing and
resetting its window; `episode_reward` surviving flushes.

**Full scripted greedy day with both callbacks wired, all 13 reconciliation checks exact:**

| | tracker | baseline |
|---|---|---|
| pickups (distinct rids) | 288 | 288 |
| served | 288 | 288 |
| rider declined | 118 | 118 |
| diffusion cancelled | 28 | 28 |
| no candidates | 9 | 9 |
| no-show | 2 | 2 |
| operator rejected | 0 | 0 |
| **unclassified** | **0** | 0 |
| unserved at horizon | 0 | 0 |
| duplicate boardings | 1 | 1 |
| boarding calls | 289 | 289 |
| exits | 445 | 445 |
| terminal outcomes sum | 445 | 445 |

**Byte-for-byte, both ways.** `demand.py` is an existing file every scenario uses, so both
paths were re-run: the RL greedy day **with** the tracker and both callbacks attached is
identical to `docs/baseline_user_stats.csv` (md5 `53879ea79cf211d700f670dee1173dd5`), and the
**stock non-RL** `run_examples.py` scenario with the callbacks left `None` is identical too.
The hooks perturb nothing, attached or not.

**Independent arithmetic check of the reward.** Recomputing the episode total straight from
`baseline_user_stats.csv` — 288 pickups at `w_pickup`, less `w_wait` times the summed wait, less
118 declines, 28 cancellations, 2 no-shows and 9 no-candidates at their weights — gives
**116.510947**, against the tracker's **116.510947**, difference 0.000000000. Mean wait 588.7 s
over 288 pickups, consistent with the 0.398 mean normalized offered-wait P1.6 measured against
`op_max_wait_time = 1500`.

**Flush accounting (D6).** 436 flushes for 436 gym steps, 263 of them non-zero; the flush sum
equals `episode_reward` exactly and `unflushed_reward` is 0.0, so the final flush did capture
the episode tail — the events `record_remaining_assignments` and `record_remaining_users`
produce after `end_time`.

VERIFY findings:
- Which of `Demand` / `SlaveDemand` `ImmediateDecisionsSimulation` instantiates:
  **matched the spec — `Demand`.** `_load_demand_module` takes the `SlaveDemand` branch only
  when `sim_env == "MobiTopp"`; this project's is `RLImmediateDecisionsSimulation`.

Two facts recorded in §2.4 alongside it, both found while wiring:
- `record_user` is defined **only** on `Demand`, so the single exit hook covers both classes.
- `record_boarding` **is** overridden by `SlaveDemand` (~line 363), so the boarding hook on
  `Demand.record_boarding` does not cover that override. Correct by scope here, but a silent gap
  for anyone who later runs MobiTopp: they would get exit events and no pickup events at all.

§2.4 correction: the dead `user_cancels_request` is on **`SlaveDemand`**, not `Demand` —
demand.py ~line 355, inside `class SlaveDemand(Demand)`, and the line number had also drifted
from 350 after P1.2. The conclusion is stronger than the spec stated: dead twice over, since
nothing calls it *and* its class is never instantiated here. Confirmed no caller anywhere.

Six live `record_user` paths confirmed, matching §6.4's count exactly:
`FleetSimulationBase.py` ~756 (undecided leaves system), ~781 (chose < 0), ~921 (diffusion
cancellation), `demand.py` ~253 (`record_no_show`), ~271 (`record_alighting_start`, the success
path), ~282 (`record_remaining_users`). All five §6.4 request attributes exist on `RequestBase`:
`no_show` (~66), `diffusion_cancelled` (~80), `rider_declined` (~90), `pu_time` (~116),
`do_time` (~119), plus `chosen_operator_id` (~112) for the new branch 7.

Spec changes made this turn:
- §6.4 now has **eight** branches, with `pu_time is None and chosen_operator_id is not None ->
  unserved at horizon, -w_horizon` inserted at 7 and unclassified moved to 8.
- §6.4 records why the charge lives there rather than in an env-side end-of-episode sweep: a
  second charging site would contradict the rule that all reward is charged once in `on_exit`,
  and it keeps branch 8 meaning strictly "a path was missed".
- §6.4 records that branch 7 is **unreachable on the reference day** and why that is expected
  rather than evidence it is dead — 0 unclassified, 288 pickups against 288 dropoffs, so
  `record_remaining_assignments` completes every in-flight trip — and when it becomes live: a day
  where the `end_time + 14400` cap binds, or a policy that over-commits.
- §2.4: `user_cancels_request` reattributed to `SlaveDemand` with the stronger conclusion; the
  `Demand`-is-instantiated VERIFY replaced with the confirmed finding; the `record_user`-only-on-
  `Demand` and `record_boarding`-overridden-by-`SlaveDemand` facts recorded.

Decisions:
- Asked: §6.1 charges `-w_horizon` at "end of episode" but §6.4's classification has no such
  branch, so an accepted-but-never-picked-up rider falls into "unclassified — charge nothing",
  which §6.4 says means a path was missed. Explicit branch, or a separate env-side sweep?
  Ritun: take the recommendation — explicit branch between no-show and unclassified, making
  §6.4 eight branches. He confirmed `chosen_operator_id` independently: initialized `None` at
  `TravelerModels.py:112`, set only inside `choose_offer` on acceptance; diffusion-cancelled
  baseline rows carry 0 while declined and no-candidate rows are empty, so the attribute means
  what is needed and earlier branches catch everyone who accepted and then failed another way.
  He also asked that the argument against the env-side sweep be kept in §6.4, and that branch 7's
  unreachability on this day be recorded so a future reader does not assume it is dead.
- Ritun: §2.4 correction accepted, with the stronger conclusion recorded, plus the
  `SlaveDemand.record_boarding` override noted as a silent gap for MobiTopp.

---

## P1.8 — STARTED 2026-09-13 01:02
Files I will touch: src/rl_gym/gym_env.py, tests/test_rl_gym_env.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.8 — DONE 2026-09-13 01:10 — awaiting Ritun's verification

Files changed — two new; **no existing source file modified** (`git diff --stat -- src/` empty):
- `src/rl_gym/gym_env.py` — `SDPDPAssignmentEnv` and `derive_study_name`
- `tests/test_rl_gym_env.py` — 25 tests, including the `MaskRespectingShim` used only by the
  `check_env` test
- `docs/SDPDP_GYM_SPEC_v2.md` — §5.1 Box bounds; P1.8 collision and shim resolution; §10
  caching entry
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification — **131 tests pass across the suite, no failures and no skips**, 37.8 s
(the env tests build real simulations).

- `check_env` **passes** through the shim, in 5.3 s.
- `reset()` returns the declared shape `(28,)` and dtype `float32`, in-space.
- 10 valid actions step without error; reject is legal at every step; mask is `(K+1,)`, bool,
  never all-False, and agrees slot-for-slot with the observation's `is_valid` block.
- `action_masks()` returns the same array across repeated calls without advancing the
  simulation.
- 20 reset/close cycles leak no file handles (`psutil.num_fds`, tolerance 2).
- Termination: driving reject to the horizon gives `terminated=True`, `truncated=False` (D6),
  a zeros observation that is in-space, `episode_summary` in `info`, and a mask with reject as
  the only legal action.
- `close()` idempotent and safe before `reset()`; `step()` before reset and after termination
  both raise `RuntimeError`; out-of-space actions raise `ValueError`.

**The masked-action assert is genuinely exercised.** My first version of that test skipped —
the first decision of the day happens to fill all 8 slots, so there was no masked slot to send.
A skipped test on the central guard is exactly the decoration problem, so the test now advances
until it finds a decision with a masked slot, then asserts on **every** masked slot rather than
just the first, with a complementary test that valid slots (including the last valid one, not
only slot 0) do not assert.

**`reset()` wall clock, measured for the §10 decision:** 1.068 s on the first, cold reset, then
0.455 / 0.460 / 0.431 / 0.469 s — **median 0.46 s, mean 0.577 s** over five. Against a ~38 s
episode that is **~1.5% of episode wall clock**, materially below the 2–4 s that had been
assumed. Recorded in §10: caching the routing engine or any simulation object across `reset()`
is out of scope, because the saving is invisible and the correctness risk — stochastic
travel-time state, dynamic network state and RNG state leaking across episodes — is not.

**`check_env`'s seed-determinism check passes vacuously at P1.8.** Until P1.9 wires per-episode
seeding, `reset()` accepts the `seed` argument for API conformance but builds the simulation
with the scenario row's own `random_seed`, so two resets with the same seed match trivially
rather than because seeding works. P1.9's verification — same seed giving identical
trajectories, different seeds giving different output — is therefore **not** redundant with this;
it is the first real test of seeding.

VERIFY findings:
- `ConstantConfig` / `ScenarioConfig` API and the config-addition idiom: **matched the spec.**
  `ConstantConfig` is a `dict` subclass loading CSV or YAML by extension, so plain
  `cfg[key] = value` is the idiom; `__add__` returns a **new** `ConstantConfig` via
  `{**self, **other}`, non-mutating, right operand winning; `ScenarioConfig` is a `list` of
  `ConstantConfig` rows whose `read_csv` passes `comment="#"`, which is what drops the nine
  disabled rows so the reference scenario file yields exactly one.

Two facts the idiom does not make obvious, both handled:
- **`study_name` must be derived, not hardcoded.** `run_scenarios` computes
  `basename(dirname(dirname(abspath(path))))` and `get_directory_dict` depends on it.
  `derive_study_name` reproduces it and was confirmed against four paths **outside**
  `studies/example_study` — an absolute path under a different study, a path with no `studies`
  segment at all, a path containing `..`, and a `.yaml` — matching `run_examples`' own
  computation on every one. Hardcoding was the failure mode caught during planning; deriving it
  wrongly in the other direction would have been invisible on the reference scenario alone.
- **`n_cpu_per_sim` is mandatory**, read as `scenario_parameters["n_cpu_per_sim"]` in
  `FleetControlBase.__init__` with no default. Set to 1, as P1.8 specifies.

Spec changes made this turn:
- §5.1: the observation space declared as `Box(low=-inf, high=inf, shape=(3K+4,),
  dtype=np.float32)`, with the reason — `delta_cfv` has no a priori bound even after
  `sign * log1p`, and bounding belongs in Phase 2's `VecNormalize(clip_obs=10.0)`.
- P1.8: the `check_env`-versus-assert collision stated outright, with the measurement
  (24 of 40 runs failed, nondeterministically) and the shim resolution, plus explicit
  instructions not to resolve it by clamping to reject or by a masking-off config flag.
- §10: caching the routing engine or any simulation object across `reset()` added as out of
  scope, with the measured 0.46 s figure.

Decisions:
- Asked: P1.8 requires both "assert on masked actions" and "`check_env` passes", which exclude
  each other — `check_env` samples uniformly from `Discrete(K+1)` ignoring the mask. Measured
  24/40 failures on a stand-in.
  Ritun: the collision is real and was his; keep the assert and run `check_env` through the
  test-only shim; the argument against clamping is decisive, since a policy bug appearing as a
  preference for rejecting riders is the silent corruption this design keeps engineering out.
  Amend P1.8 so the next reader does not try to reconcile the two requirements again.
- Asked: terminal observation, P1.8/P1.9 split, and `info` contents.
  Ritun: all three accepted, including zeros for the terminal observation — that was in v1 and
  was lost in v2.
- Ritun: declare the Box bounds in §5.1; report the `reset()` wall clock and write the §10
  caching entry with the measured figure, but report and stop instead if it came out materially
  above a few seconds; record the vacuous seed-determinism point so P1.9 does not later look
  redundant; and confirm the `study_name` derivation against a path outside
  `studies/example_study`.

---

## P1.9 — STARTED 2026-09-13 01:27
Files I will touch: src/rl_gym/gym_env.py, tests/test_rl_gym_env.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.9 — DONE 2026-09-13 01:39 — awaiting Ritun's verification

Files changed — only RL-owned files (`git diff --stat -- src/` touches `src/rl_gym/` alone):
- `src/rl_gym/gym_env.py` — `MAX_EPISODE_SEED`, `_worker_base_seed`, `_apply_episode_seed`,
  `_apply_episode_scenario_name`; `reset()` seeds and names the episode; `episode_summary()`
  reports `random_seed`, `env_id` and `episode`
- `tests/test_rl_gym_env.py` — `TestSeeding` (11) and `TestScenarioNameUniqueness` (2), plus a
  second `check_env` test with `base_seed` set
- `docs/SDPDP_GYM_SPEC_v2.md` — D7 reworded; P1.9 seed range, the `episode_summary` seed field
  and the uniqueness-key caveat; P1.11 must raise on a missing `base_seed`
- `docs/RL_GYM_PROGRESS.md` — this entry

**A real bug the tests caught, and it would not have been obvious later.** My first
implementation drew episode seeds from `[0, 2**31)`. Seven tests then failed with
`ValueError: Seed must be between 0 and 2**32 - 1` raised from **inside simulation
construction**, at `demand.py` line 78. `Demand.load_demand_file` does
`np.random.seed(int(1712 * np_random_seed))` — it **multiplies the seed by 1712** before using
it, and `load_parcel_demand_file` (~line 132) does the same. The usable range is therefore
`[0, (2**32 - 1) // 1712]` = `[0, 2_508_742]`, not the full 32-bit range. Fixed by deriving
`MAX_EPISODE_SEED` from that expression rather than picking a literal, with the derivation in a
comment. Had this shipped, training would have crashed partway into an episode with a message
pointing at demand loading rather than at seeding — roughly 99.9% of draws from `[0, 2**31)`
exceed the bound, so it would have failed almost immediately, but for a reason that reads as
someone else's fault.

Verification — **145 tests pass across the suite**, 75.3 s, no failures and no skips.

Seeding (11 tests):
- `base_seed` absent leaves `G_RANDOM_SEED` at the row's **42**, even when `reset(seed=999)` is
  passed — this is what keeps P1.10's byte gate comparing like with like
- `base_seed` set gives a distinct seed every episode, none equal to 42, all within
  `MAX_EPISODE_SEED`
- same `reset(seed=...)` → same episode seed; different → different
- **same seed → identical trajectories**: rid sequence, `sim_time`, candidate counts and the
  full reward sequence compared exactly over 40 steps
- **different seeds → different trajectories**
- four `env_id`s with one `base_seed` give four distinct streams; `_worker_base_seed` is
  reproducible for the same `(base_seed, env_id)` and differs across `env_id`
- `MAX_EPISODE_SEED` bound asserted directly: `1712 * MAX_EPISODE_SEED` is accepted by
  `np.random.seed` and `1712 * (MAX_EPISODE_SEED + 1)` raises
- `episode_summary()` reports `random_seed`, `env_id`, `episode`

File-level, with `skip_output = 0` and truncated episodes:
- same reset seed → **identical `1_user-stats.csv`** (md5 `5e00f189…` twice)
- different reset seed → **different `1_user-stats.csv`** (`9a04a9ce…`), episode seeds 335672
  vs 1934854
- successive resets on one env write `…_ep1`, `…_ep2`, `…_ep3` — three distinct directories
- four distinct `env_id`s write four distinct directories at the same episode index
- all directories cleaned up afterwards; no strays left under `results/`

`check_env` (3): passes through the shim with `base_seed` absent **and** with `base_seed` set.
Recording why both were run: with `base_seed` absent the seed-determinism check passes
vacuously, since `reset()` leaves `G_RANDOM_SEED` alone; only with `base_seed` set does it
actually exercise the seeding path. That was the open point carried over from P1.8, now closed.

**A check of mine that was wrong, not the code.** My first file-level script rolled out three
*separate env instances* and asserted they would write three distinct directories. They all
wrote `…_ep1`, because `episode_counter` starts at 1 in each instance — by design. The real
claims are that successive resets on one env differ, and that distinct `env_id`s differ; both
verified after correcting the script.

That did surface a genuine edge, now recorded in P1.9's spec text: the uniqueness key is
`(env_id, pid, episode counter)`, so **two env instances sharing an `env_id` in one process do
collide** on their first episode. Verified deliberately. It requires the `DummyVecEnv` pattern
D8 forbids; under `SubprocVecEnv` each worker is its own process with its own `env_id`.

VERIFY findings: P1.9 carries no `VERIFY` markers. The source facts it depends on were checked
during planning and all held — every stochastic component (rider decline, diffusion random
term, no-show, initial vehicle state and SoC, stochastic travel time) draws from the global
`np.random` stream that `FleetSimulationBase.__init__` seeds from `G_RANDOM_SEED`, so writing
that key before construction is sufficient and complete. The 1712 multiplier above is the one
thing that planning missed and testing caught.

Spec changes made this turn:
- **D7 reworded.** It said "Per-episode reseeding is mandatory", which under this change would
  have contradicted P1.9 — a DECIDED section against a work item, which §0 says to stop on. It
  now says reseeding is mandatory *for training* and is switched on by `base_seed`; with
  `base_seed` absent the scenario row's seed is used unchanged, because the byte-for-byte gates
  in P1.3, P1.4 and P1.10 compare against a baseline generated at seed 42. The reason is stated
  so nobody restores unconditional reseeding and breaks the exit gate.
- D7 also records that the default which is safe for reproducibility is unsafe for training —
  absent `base_seed`, a real run silently replays one sample path with nothing erroring — and
  names the two guards: `train_sdpdp.py` must raise, and the env reports the seed in
  `episode_summary()`.
- P1.9: the `SeedSequence([base_seed, env_id])` idiom, the `[0, MAX_EPISODE_SEED]` range with
  the 1712 reason, the `episode_summary` seed field, and the uniqueness-key caveat.
- P1.11: must raise if `base_seed` is missing rather than defaulting it.

Decisions:
- Asked: if `reset()` always overwrites `G_RANDOM_SEED`, P1.10's byte-for-byte gate cannot pass,
  since the baseline was generated at seed 42. Make `base_seed` the switch, with absent meaning
  "do not reseed"?
  Ritun: yes — the only resolution that keeps P1.10 testing the plumbing. The D7/P1.10 collision
  was his, written without checking the two were compatible. `SeedSequence([base_seed, env_id])`
  agreed as numpy's intended idiom. Amend D7 in the same turn, since a DECIDED section
  contradicting a work item is a stop condition; note that the reproducibility-safe default is
  training-unsafe, with `train_sdpdp.py` raising and the seed recorded in `episode_summary`; and
  exercise `check_env`'s seed-determinism check in both modes.

---

## P1.10 — STARTED 2026-09-13 01:57
Files I will touch: src/rl_gym/policies.py, tests/test_rl_gym.py,
tests/test_rl_gym_observers.py, docs/RL_GYM_PHASE1_RESULTS.md,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.10 — DONE 2026-09-13 02:08 — awaiting Ritun's verification

# # # THE PHASE 1 EXIT GATE PASSES, BYTE FOR BYTE. # # #

Files changed — no existing source file modified (`git diff --stat -- src/` empty):
- `src/rl_gym/policies.py` — **new.** `greedy_action(obs, mask, k_max)` and `greedy_choice`
- `tests/test_rl_gym.py` — **new.** The exit gate, 7 tests
- `tests/test_rl_gym_observers.py` — `TestGreedyActionHelper`, 9 tests
- `docs/RL_GYM_PHASE1_RESULTS.md` — **new**, all figures below
- `docs/SDPDP_GYM_SPEC_v2.md` — P1.10 Files line and the `policies.py` rationale; P2.7 must
  import the same helper; §6.4 branch-7 correction (below)
- `docs/RL_GYM_PROGRESS.md` — this entry

### The gate

`1_user-stats.csv` from a scripted greedy rollout driven entirely through the Gym API is
**identical to `docs/baseline_user_stats.csv`** — md5 `53879ea79cf211d700f670dee1173dd5` both,
117,056 bytes, zero differing bytes. `base_seed` absent so `G_RANDOM_SEED` stayed at 42 (D7).

Reconciliation, exact: 436 decisions + 0 reservation + 9 empty-candidate + 0 same-origin-
destination + 0 duplicate-rid = **445**.

Reward counts reconcile against the baseline again through the gym path: pickups 288, served
288, declined 118, diffusion-cancelled 28, no-candidates 9, no-show 2, operator-rejected 0,
**unclassified 0**, exits 445, duplicate boardings 1, `episode_reward` 116.510947 with
`unflushed_reward` 0.0 and the flush sum matching it exactly.

Throughput: 436 steps in 38.00 s, 11.47 steps/second.

### Gaps between decision epochs

Simulated seconds, all gaps: min 0.0, median 60.0, mean 99.2, p95 300.0, max 660.0.
**Zero-gap count reported separately as its own figure: 119 of 435, 27.4%.** Those windows
carry no simulated time at all — two requests in the same time step — so they can contain only
the action's own immediate consequence. Excluding them: min 60.0, median 120.0, mean 136.5,
p95 360.0, max 660.0. Two distinct regimes, which is what matters for P2.5.

Wall clock, for throughput only: min 0.0071, median 0.0771, mean 0.0872, p95 0.1707,
max 0.4494 s.

### The `record_remaining_assignments` tail — and a correction it forced

**The tail adds zero simulated seconds, with zero riders in flight at `end_time`.** The cap
(`end_time + 14400`) is 0% used, so it is nowhere near binding.

The instrumentation confirmed `record_remaining_assignments` was entered, so this is a real
measurement, not a missed hook. The reason is that the day finishes its work early: last
request at `rq_time` 68400, latest pickup 69064.2, latest dropoff 69805.3, all below
`end_time` 70000. The baseline has no row with a pickup or dropoff past 70000.

**This corrects a claim I made in the P1.7 entry and wrote into §6.4.** I had said 288 pickups
against 288 dropoffs meant "`record_remaining_assignments` completes every in-flight trip".
That inference was wrong. The tail completes *nothing*, because nothing is in flight. Same
conclusion — nobody stranded — but a different mechanism, and the difference matters: the
margin is only about **195 simulated seconds** between the last dropoff and `end_time`. A later
demand tail, heavier load, longer trips, or a policy that defers pickups would push work past
`end_time` and the tail would start doing real work. §6.4 now states the measured reason and
records that `w_horizon = 0.0` is a placeholder resting on that 195 s margin, not a settled
decision.

So, to Ritun's question about the tail being a surprise at scale: **on this day it costs
nothing**, and the thing to watch is the 195 s margin rather than the tail itself.

### Candidate lengths

436 decisions, min 1, median 5, mean 4.60, max 11, 13 exceeding `K = 8` — reproducing P1.3
exactly through a different code path.

### The tested helper

`greedy_action` lives in `src/rl_gym/policies.py`, one file and one function, with the
`obs[K:2K]` layout dependency stated in its docstring. Nine tests, beside
`TestPaddingMustNotCompeteInArgmin`: it picks slot 0 on sorted negative and sorted positive
lists; **an unrestricted `argmin` lands on a padded slot and disagrees** under positive costs;
it selects by value rather than assuming index 0, so it does not silently depend on
`insertion.py`'s ordering; it rejects when no candidate is valid; the returned action is legal
under the mask for every candidate count 0..11; shape mismatches raise; and the `delta_cfv`
slice is pinned so a reordering of `CandidateObserver`'s dict fails here rather than silently
selecting on `is_valid` or `offered_wait`.

Suite total: **161 tests pass**, 114.9 s, no failures and no skips. No stray result directories.

VERIFY findings: P1.10 carries no `VERIFY` markers. Its reconciliation rests on §2.8's 445
requests and P1.3's bucket counts, both re-established independently here through the gym API.

Decisions:
- Asked: where should the tested greedy helper live — `observers.py` (owns the layout),
  `spaces.py`, or a new `policies.py`?
  Ritun: `policies.py`. The deciding factor is P2.7: the greedy baseline for the RL comparison
  is this same function, and if it diverged from the greedy P1.10 tested, the headline result
  would be quietly invalid. One file, one function, layout dependency in the docstring rather
  than implied by co-location; add it to P1.10's Files line and note in P2.7 that it imports
  from there.
- Ritun: report the zero-gap count as its own figure rather than folded into the distribution,
  since same-timestamp windows are a distinct regime; and if the tail approached +14400, treat
  it as a finding and say so plainly. It did not — it is 0.

---

## P1.11 — STARTED 2026-09-13 02:28
Files I will touch: train_sdpdp.py, docs/RL_GYM_PHASE1_RESULTS.md,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

## P1.11 — DONE 2026-09-13 02:43 — awaiting Ritun's verification

Files changed:
- `train_sdpdp.py` — **new.** `make_env`, `check_config`, `smoke_test`, CLI. Skeleton only.
- `src/rl_gym/gym_env.py` — one line: `log_level` accepted from the env config, defaulting to
  `"warning"` exactly as before. Needed for the log-separation check (below); a parameter with a
  safe default rather than a changed default.
- `docs/RL_GYM_PHASE1_RESULTS.md` — P1.11 section appended
- `docs/SDPDP_GYM_SPEC_v2.md` — new §8a on the import-order workaround
- `docs/RL_GYM_PROGRESS.md` — this entry

Verification — four workers, one episode each, random legal actions:

| | |
|---|---|
| start method | **forkserver**, not `spawn` — SB3 prefers it where available |
| construct 4 workers | 1.01 s |
| wall clock, four episodes | 61.4 s (vs 38.0 s for one alone: 1.6× for 4× throughput) |
| per-worker steps | 443 / 443 / 444 / 443 |
| peak worker RSS | 1.61 GB total, 0.40 GB per worker |
| worker exit codes | `[0, 0, 0, 0]` |
| orphaned workers after `close()` | **none** |
| log files | four separate, 292–296 KB, **no interleaving**, none truncated |

Each worker drew a distinct seed and reported `unclassified = 0`. Under random actions they
rejected 76–85 and picked up 196–205 against greedy's 288, so the env behaves sensibly off the
greedy path. Full suite still **161 tests pass**, including the P1.10 byte gate, after the
`gym_env.py` change.

**A measurement of mine that was wrong, corrected.** My first run reported two orphaned
processes after `close()`. They were not workers: they were multiprocessing's own
`resource_tracker` and `forkserver` helpers, which live as long as the parent. The real workers
had already exited with code 0. I had been diffing "all new child PIDs" instead of reading the
worker PIDs from `venv.processes`. Fixed to take the PIDs from SB3 and to report the helper
count separately, so the distinction is visible rather than silently folded in. This also
surfaced that SB3 chooses **forkserver**, which the spec had assumed was `spawn`.

**The log check was vacuous until I forced it.** At the env's default `log_level = "warning"`
each worker creates its log file but writes nothing to it, because nothing warns — and an empty
file cannot demonstrate non-interleaving. Added `log_level` as an env config key (default
unchanged) and re-ran at `info`: each log then carries 3800+ lines and, since the format is
`%(process)d-…`, the PID prefix identifies the writer. Every file contains **exactly one**
distinct PID, its own. No cross-writing, and all four end on a complete newline-terminated line.

Recorded as a caveat rather than fixed: in RL mode the P1.2 logging guard configures handlers
once per process, so a *second* episode in the same worker with output on would keep logging
into the first episode's directory. Training uses `skip_output = 1` and writes no logs, and
P1.9's unique `scenario_name` separates the user-stats regardless, so this only affects someone
debugging a multi-episode run with output enabled.

**The OpenMP blocker, and the environment answer Ritun asked for.**

Importing `stable_baselines3` or `torch` aborts the process outright —
`OMP: Error #15: … libomp.dylib already initialized`, `Abort trap: 6`. Isolated to pure import
order: `import torch` alone aborts, `import stable_baselines3` alone aborts, `import torch,
numpy` aborts; `import numpy, torch` and `import numpy, stable_baselines3` are fine. torch is
pip-installed while numpy and scipy come from conda-forge, so two `libomp` copies are linked.
Worked around by importing numpy first, with a loud comment at the import site; **not** with
`KMP_DUPLICATE_LIB_OK=TRUE`, which OpenMP itself warns may silently produce incorrect results.
Recorded in §8a as temporary, to be removed once torch comes from conda-forge and P1.10 has
been re-verified.

On whether the clone disturbed the original environment: **it did not.**
- `fleetpy_Ax_client` currently holds numpy 2.2.6, torch 2.10.0, botorch 0.16.1, gpytorch
  1.15.2 — identical to `fleetpy_rl`, and self-consistent, since botorch 0.16.1 requires
  torch ≥ 2.x and could not run on 1.13.1.
- The `torch==1.13.1` pin lives only in `env_fleetpy_linux.yml` and `fleetpy_backup.yml`, the
  legacy files the spec header says predate the RL work. `env_fleetpy_rl.yml` correctly records
  2.10.0. So the original was upgraded as a set at some earlier point, not by the clone.
- The duplicate-libomp condition is present in **both** environments, so it predates and is
  independent of the RL work.
- `AxClient` (used by the calibration scripts) imports fine. The top-level
  `from ax import optimize` API that `MOBO_for_micro.py` and `SOBO_for_micro.py` use no longer
  exists in this Ax version — those two are already broken independently of OpenMP and of
  anything done here.

**One live footgun found while checking: `conda run -n fleetpy_Ax_client` silently runs
`fleetpy_rl`'s interpreter** in this shell — `sys.prefix` comes back as
`/opt/anaconda3/envs/fleetpy_rl`. My first probes of the original environment were therefore
invalid and were redone with `/opt/anaconda3/envs/fleetpy_Ax_client/bin/python` directly. Use
the direct interpreter path for anything meant to run in the Ax environment, or work in an
activated shell.

VERIFY findings: P1.11 carries no `VERIFY` markers.

Decisions:
- Asked: handle the OpenMP conflict by import order, or fix the environment first?
  Ritun: import-order workaround now; the reasoning against `KMP_DUPLICATE_LIB_OK` is right,
  since "silently produce incorrect results" is the failure mode this whole design exists to
  prevent. The environment has passed ten byte-for-byte gates, which is empirical proof its
  numpy reproduces the baseline, and reinstalling torch or numpy risks moving numpy and
  breaking that with no visible cause. The proper fix — torch from conda-forge — happens as its
  own task before Phase 2 training, followed by re-running the P1.10 gate; if it still matches,
  the workaround comes out. Record the workaround as temporary, with a loud comment and a spec
  note.
- Ritun: record the logging caveat as a debugging annoyance rather than a correctness issue,
  and confirm the clone did not disturb `fleetpy_Ax_client`.
- Ritun (carried from P1.10): add the per-episode last-dropoff-to-`end_time` margin to P2.6's
  logging plan, since a trained policy can move it and closing it makes `w_horizon` a real
  decision. Added.

## P1.11 — FOLLOW-UP 2026-09-13 02:53 — forkserver correction, Phase 1 closed

Ritun flagged that §8a's reasoning assumed `spawn` re-importing `__main__`, while SB3 actually
uses forkserver, which forks from a template. He was right, and the mechanism I had written was
wrong even though the conclusion held. Traced it to the source rather than reasoning about it:

- `subproc_vec_env.py`: `start_method = "forkserver" if forkserver_available else "spawn"` —
  SB3 **overrides** `mp`'s default, and forkserver is available on macOS. Confirmed at runtime:
  `venv.processes[0]._start_method == "forkserver"`.
- `multiprocessing/forkserver.py` line 40: `self._preload_modules = ['__main__']` by default,
  and SB3 never calls `set_forkserver_preload`. Line 173 calls `spawn.import_main_path(...)`.
- `multiprocessing/spawn.py` lines 286–290: the entry script is executed under
  `run_name="__mp_main__"`, which is what makes the `if __name__ == "__main__":` guard False
  inside the forkserver.

So the ordering reaches the workers by a different route than I wrote: **the forkserver imports
the entry script once and every worker is forked from that image**; workers do not each
re-import `__main__`. The numpy-first ordering is established exactly once and inherited. The
guard is still required, but because the preload *executes* the module — without it, `main()`
would run inside the forkserver process itself.

**P1.11's "construct envs inside `_init()`" requirement is unaffected, and its stated reason was
already correct**: SB3 passes `CloudpickleWrapper(env_fn)` as a `Process` argument, so whatever
crosses the boundary must pickle, and a pre-built env holding a routing engine and open file
handles cannot. That is true under forkserver and spawn alike — it is about picklability, not
about how `__main__` is imported. Only the §8a paragraph needed correcting.

Files changed:
- `docs/SDPDP_GYM_SPEC_v2.md` — §8a mechanism corrected with the source citations; **new P2.0**
  added to §8 as a standalone prerequisite task: install `torch` from conda-forge, re-run the
  P1.10 gate, and only then remove the import-order workaround and §8a — with the explicit
  instruction that if the gate stops matching, that is the finding, report and stop, since the
  current environment works and has passed every gate.
- `train_sdpdp.py` — the stale "required for spawn" comment on the `__main__` guard replaced
  with the verified forkserver mechanism; the startup line no longer prints `mp`'s default
  start method as though it were the one in use.

Re-ran the smoke test after both edits: 2 workers, exit codes `[0, 0]`, no orphans, forkserver
confirmed.

Phase 1 is closed: P1.1 through P1.11 implemented, verified and committed, with the exit gate
passing byte for byte.

---

## P2.0b — STARTED 2026-10-10 11:54
Files I will touch: src/rl_gym/reward.py, src/rl_gym/gym_env.py,
tests/test_rl_gym_reward.py, src/rl_gym/tools/__init__.py,
src/rl_gym/tools/reward_trace.py, docs/RL_GYM_REWARD_TRACE.md,
docs/RL_GYM_PHASE1_RESULTS.md, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Phase 2 starts here: P2.0 is deferred by Ritun (§8), so the import-order workaround of §8a
stays in place for all of Phase 2.

Approved before starting, from the §8 review this session:
- Finding 1 — §6.6 said Phase 1 used §6.1's weights; the code shipped w_reject = 0.5 and
  w_noshow = 0.8 (reward.py:36-45), which is what P1.10's episode_reward 116.510947 requires.
  Ritun: accepted; name the Phase 1 weights in §6.6, state that P2.0b replaced them, and record
  the weights behind 116.510947 in docs/RL_GYM_PHASE1_RESULTS.md. Also refresh the stale comment
  above DEFAULT_REWARD_WEIGHTS ("Phase 1 ships these unchanged", "weight design is P2.5").
- Finding 2 — after the default change, w_noshow, w_horizon and w_no_candidates are all 0.0, so
  tests/test_rl_gym_reward.py's charging tests would assert 0.0 == 0.0 and pass even if those
  branches stopped charging. Ritun: accepted; run the charging tests against an explicit
  non-zero weight dict and check the defaults separately in test_defaults_match_spec_6_1.
- src/rl_gym/tools/__init__.py is not in P2.0b's Files line; the import works without it
  (namespace subpackage, tested), but P1.1 settled on explicit packages. Ritun: add it.
- §2.9's present-tense corpus layout: leave it, P2.2 makes it true.
- P2.1's bbox explanation (lat corners are inside the node hull, not outside): correct it in
  P2.1, not here.

## P2.0b — DONE 2026-10-10 12:14 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/reward.py` — **modified.** `DEFAULT_REWARD_WEIGHTS` moved to §6.1's Phase 2
  values (`w_reject` 0.5 → 1.0, `w_noshow` 0.8 → 0.0; the other six already matched), with the
  stale comment above it replaced — it had said Phase 1 ships these unchanged and pointed at
  "P2.5" for weight design. `RewardTracker(weights, track_events=False, end_time=None)`;
  `_add(amount, kind=None, rid=None, detail=None)` appends `(kind, rid, amount, detail)` when
  tracking is on and leaves both accumulators untouched on a zero amount; `flush_events()`;
  `on_exit` now emits an event for **every** classified outcome including the zero-weighted
  ones; `episode_summary()` gains `last_dropoff` and `horizon_margin`.
- `src/rl_gym/gym_env.py` — **modified.** `track_events` config key; the tracker receives it
  and the scenario's `end_time`; `info["reward_events"]` on both `step()` paths.
- `tests/test_rl_gym_reward.py` — **modified**, 34 → 52 tests.
- `src/rl_gym/tools/__init__.py` — **new.** Package marker, with the one-way dependency rule:
  nothing in `src/rl_gym/` may import from `tools/`.
- `src/rl_gym/tools/reward_trace.py` — **new.** The trace driver.
- `docs/RL_GYM_REWARD_TRACE.md` — **new**, generated.
- `docs/SDPDP_GYM_SPEC_v2.md` — §6.6 rewritten (Finding 1).
- `docs/RL_GYM_PHASE1_RESULTS.md` — one paragraph recording the weights behind 116.510947.
- `docs/RL_GYM_PROGRESS.md` — this entry.

No source file outside `src/rl_gym/` was touched: `git diff --stat -- src/` reports
`src/rl_gym/` only.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte.** Full suite: **179 tests pass**, 116.4 s, no failures and
   no skips (161 before; +18 reward tests). Independently, a trace run with
   `track_events = True` and output on: `cmp docs/baseline_user_stats.csv
   …_env0_pid5461_ep1/1_user-stats.csv` reports **no differing byte**, md5
   `53879ea79cf211d700f670dee1173dd5` both, 117,056 bytes both. The event list perturbs
   nothing. The committed `example_depot_time_pool_irsonly_rs_42/1_user-stats.csv` still
   carries the same md5 — untouched. The trace run's directory was removed afterwards.
2. **`flush()` is identical in both modes, at full scale.** Two greedy episodes, tracking off
   and on: the **per-step reward sequences are bit-identical** across all 436 steps,
   `episode_reward` is bit-identical (`118.11094709822194` both), and **no `episode_summary()`
   field differs**. This is what the zero-amount events had to be shown not to disturb.
3. **The trace.** 436 steps, **734 events**, written to `docs/RL_GYM_REWARD_TRACE.md`.
   Σ event amounts **118.110947** against `episode_reward` **118.110947**, difference
   **0.00e+00**; Σ step rewards the same; `unflushed_reward` 0.0. **Steps whose events do not
   sum to the step reward: 0.** Labels reconcile exactly with P1.10: 289 `pickup` events over
   288 distinct rids, 288 `served`, 118 `rider_declined`, 28 `diffusion_cancelled`, 9
   `no_candidates`, 2 `no_show`, 445 exits, `unclassified` **0**.
4. **`horizon_margin`.** `last_dropoff` **69805.25709890177**, `horizon_margin` **194.74 s** —
   matching P2.0b's expected 69805.3 and ~194.7 s.
5. Arithmetic cross-check of the new defaults against `baseline_user_stats.csv`: 288 pickups,
   2825.7811 wait-minutes, 118 declines, 28 cancellations, 2 no-shows, 9 no-candidates give
   116.510947 at the Phase 1 weights and **118.110947** at §6.1's — reproducing the measured
   episode total to the last digit, from the output file alone.

Two things the trace surfaced that the episode-level counts cannot show, which is its whole
point:

- **The rid-50 pair is now visible as two events.** Step 52 charges `+0.922585` at the stale
  92.9 s wait; step 55 charges `-0.164252`; the two sum to `+0.758333`, which is exactly one
  pickup priced at the final 290 s wait — the value `1_user-stats.csv` records (§6.4,
  last-write-wins). Step 55 also carries the `no_show` event for rid 45 at the same stop, so
  the mechanism and its consequence appear side by side.
- **Zero-amount events are load-bearing for readability, not just completeness.** On this day
  `served` (288), `no_candidates` (9) and `no_show` (2) all carry amount 0.000000 under §6.1's
  weights. Without them the trace would show 436 steps of pickups, declines and cancellations
  and nothing else — and the §6.4 ladder for 299 of the 445 exits would be unobservable.

One judgement call I made inside P2.0b, worth a look:

- `reward_events` is drained on **both** `step()` paths and on **neither** `reset()` path.
  `reset()` does not flush, so anything charged while advancing to the first decision belongs
  to step 1's reward window; draining it in `reset()` would drop those events from the trace
  while their reward stayed in the sum, and the per-step reconciliation would fail for step 1.
  Nothing is charged before the first decision on this day, so the choice is invisible here —
  it is there so the invariant holds on a day where something is.
- I added a **"Riders whose `record_boarding` fired more than once"** section to the report,
  beyond the step listing P2.0b specifies. Reason: the step selection rule ("first 40 steps,
  and any step with three or more events") happened to list rid 50's *second* event and not its
  first, so the trace showed a lone negative pickup, which reads as a defect rather than as the
  re-price. The section lists both halves of every such pair. The specified selection rule is
  unchanged.

VERIFY findings: **P2.0b carries no `VERIFY` markers** (grep over the work item's spec text:
zero matches). Per §0's "verify, don't trust", the claims P2.0b and its verification rest on
were each checked before use, and all held:

- `last_dropoff` 69805.3 and `horizon_margin` ≈194.7 s (P2.0b line 1810): **matched** —
  69805.25709890177 and 194.7429, recomputed from `baseline_user_stats.csv` before writing any
  code and reproduced by the tracker afterwards.
- `DEFAULT_REWARD_WEIGHTS` holds the Phase 1 values (P2.0b line 1793): **matched** —
  `reward.py:36-45` before the change, and `116.510947` is arithmetically reachable only with
  `w_noshow = 0.8`.
- The env passes `reward_weights = None` by default, so anything run without explicit weights
  uses the defaults (P2.0b line 1794): **matched** — `gym_env.py` `cfg.get("reward_weights")`,
  and `train_sdpdp.py`'s `DEFAULT_CFG` carries no `reward_weights` key.
- `on_exit` adds nothing when the penalty is 0 (P2.0b line 1786): **matched** — the
  `if penalty:` guard at `reward.py:143` before the change.
- `src/rl_gym/tools/` needs no `__init__.py` to import: **matched** — probed with a temporary
  module inside `src/rl_gym/`, which imported cleanly as a namespace subpackage. Added the
  marker anyway, per Ritun and P1.1's convention.
- Eight weights in §6.1, all eight consumed: **matched** — pinned by a new test.

Spec changes made this turn:
- §6.6 retitled "Phase 1 behaviour — superseded by P2.0b" and rewritten: it now names Phase 1's
  eight weights, states the two that differ from §6.1, records that `116.510947` reproduces
  only at `w_noshow = 0.8` while §6.1's weights give `118.110947` on the same day, says plainly
  that an earlier draft claiming Phase 1 used §6.1's weights was wrong, and notes that no
  Phase 1 gate depended on the weights — they scale the signal and touch no decision, which is
  why the byte gates were blind to the difference.

Note on the working tree: three tracked `__pycache__/*.pyc` files show as modified
(`src/rl_gym/gym_env`, `src/rl_gym/reward`, `tests/test_rl_gym_reward`) plus
`src/routing/NetworkBasic`, which was already modified at the start of the session. These are
bytecode byproducts of running the tests; `.gitignore` covers `__pycache__` since b1fd0a6 but
these files were tracked before that, so they still appear. Ritun's call whether to commit or
untrack them.

Phase 1 result directories from earlier items are still present and are reproducible:
`p13_rl_greedy_check`, `p13_tracker_greedy_check`, `p14_generator_check`, `p17_reward_check`.
P2.0b left no new ones.

Nothing failed, so there is no fix to propose. **Stopping here** — not starting P2.1.

---

## P2.1 — STARTED 2026-10-10 12:39
Files I will touch: data/networks/example_network/base/crs.info,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.0b committed as 12eddb2, the bytecode untracking as cf01072, working tree
clean.

Approved before starting:
- The one-value change to `crs.info`, written with `printf` so the file stays exactly 10 bytes
  with no trailing newline (trap 15: no `# RL-GYM:` comment — the file is read raw into
  `self.crs` and handed to pyproj). `base - Copy/crs.info` left alone.
- P2.1's bbox explanation corrected: the corner longitudes fall outside the `nodes.csv` hull,
  the latitudes inside. Ritun supplied the mechanism clause — grid convergence of about
  0.5–0.7° — replacing my "lines of constant northing bow away from the central meridian".
  Verified before writing it: 0.5403°–0.6575° by closed form, 0.5382°–0.6549° measured as the
  lean of a grid-north step off true north over all 4,084 nodes.
- §2.10's reader list extended with the re-search result P2.1 asks for.

## P2.1 — DONE 2026-10-10 12:44 — awaiting Ritun's verification

Files changed:
- `data/networks/example_network/base/crs.info` — `EPSG:32632` → `EPSG:32610`. Written with
  `printf 'EPSG:32610' >` so the file could not gain a newline. Exactly **two bytes** differ
  (`cmp -l`: position 9 `3`→`1`, position 10 `2`→`0`); still **10 bytes**, still no trailing
  newline (`git diff` reports `\ No newline at end of file` on both sides). No `# RL-GYM:`
  comment (trap 15).
- `docs/SDPDP_GYM_SPEC_v2.md` — P2.1's bbox explanation corrected; §2.10's reader list extended
  with the re-search result.
- `docs/RL_GYM_PROGRESS.md` — this entry.

`base - Copy/crs.info` left alone: still `EPSG:32632`, and `git status` reports it unmodified.
No source file was touched — `git diff --stat -- src/` is empty.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte — the arbiter for this item.** Full suite: **179 tests
   pass**, 117.8 s, no failures and no skips. Independently, a scripted greedy run with output
   on: `cmp docs/baseline_user_stats.csv …_env0_pid6600_ep1/1_user-stats.csv` reports **no
   differing byte**, md5 `53879ea79cf211d700f670dee1173dd5` both, 117,056 bytes both. §2.10's
   prediction holds: the correction has no runtime effect in the reference scenario. The run's
   directory was removed afterwards; no strays left.
2. **`return_network_bounding_box()` through the real engine.** Constructed
   `NetworkBasicWithStore` on `example_network`: `self.crs` reads back as exactly
   `'EPSG:32610'` — no stray whitespace from the newline-free file — and the method returns
   `[(-122.11017985264547, 37.29207658100817), (-121.91532037433075, 37.407608253664044)]`.
   All four values are within **2.4e-5°** of P2.1's stated corners, well inside the 1e-3°
   tolerance.
3. **The reward trace is unchanged by the correction.** Re-running `reward_trace.py` after the
   change reproduces 436 steps, **734 events**, Σ events = `episode_reward` = **118.110947**,
   0 non-reconciling steps, `horizon_margin` 194.74 s, `unclassified` 0 — byte-identical to the
   committed report except for the wall-clock line (see the note below).

Checks of §2.10's evidence, all of which held (P2.1 carries no `VERIFY` markers; these are the
claims the change rests on):

- Converting all 4,084 `pos_x`/`pos_y` pairs from EPSG:32610 reproduces the `lat`/`lon`
  columns: **matched** — max |dlat| **4.504e-09**, max |dlon| **6.237e-10**, against §2.10's
  4.5e-9 and 6.2e-10.
- Read as EPSG:32632 the coordinates land exactly 132° east, latitudes surviving: **matched** —
  max |dlon| **1.320e+02**, while |dlat| is **identical (4.504e-09) under both CRSs**, since
  UTM zones differ only in central meridian. That is precisely why the error went unnoticed.
- Grid convergence here is about 0.5–0.7° (Ritun's wording for the bbox explanation):
  **matched** — **0.5403°–0.6575°** by the closed form
  `arctan(tan(λ − λ₀)·sin φ)` with λ₀ = −123°, and **0.5382°–0.6549°** measured as the lean of
  a 1 km grid-north step off true north, over all 4,084 nodes.
- `realtime_plot` unset in the reference scenario, so nothing calls the two `self.crs` users
  during a run: **matched** — the key is absent from both config files.
- Only two `crs.info` files exist in the repository: **matched**.

Spec changes made this turn:
- **P2.1's "How Ritun verifies"**: the corner figures and the 1e-3° tolerance are unchanged;
  the explanation is replaced. It had said the corners "sit fractionally outside the range of
  the `lat`/`lon` columns", which is **false for latitude** — measured, the corner longitudes
  fall outside the hull (−122.1102 against −122.1095; −121.9153 against −121.9162) while the
  corner latitudes fall **inside** it (37.2921 against 37.2915; 37.4076 against 37.4089). The
  mechanism is now named: the UTM grid here is turned about 0.5–0.7° from true north (grid
  convergence), so a corner of the UTM rectangle is not at the extreme latitude or longitude of
  the node set. A verifier comparing hulls rather than the stated corners would have read a
  pass as a failure.
- **§2.10's "Who reads the file"**: line references added for the `NetworkBasic` read and the
  zone script; plus the two re-search findings — that the single `NetworkBasic` read reaches
  every registered routing engine but `NetworkTTMatrix` (`NetworkBasicWithStore`,
  `NetworkPartialPreprocessed` and `NetworkBasicCpp` inherit directly, the other three
  transitively), and that three further readers exist as unregistered dead copies
  (`NetworkBasic_backup.py` ~193, `Backup_files_by_Ritun/NetworkBasic.py` ~189,
  `Backup_files_by_Ritun/NetworkBasic_with_sto_netdyn_update.py` ~190), absent from
  `get_src_routing_engines()` and so unreachable from a config, marked do-not-edit.

One thing checked beyond the list, since the no-newline rule exists for it: all four read sites
consume a newline-free file correctly. `NetworkBasic` ~195 and `NetworkTTMatrix` ~117 do a bare
`f.read()`, which is exactly why the rule exists; `ReplayFromResult.py` ~431 does
`.read().strip()` and then `int(crs[5:])`, giving 32610; `create_rectangle_zones.py` ~165 does
`.read().strip()`.

**Note on `docs/RL_GYM_REWARD_TRACE.md`.** It shows as modified, by one line: the wall-clock
figure, 38.75 s → 39.08 s. I used `reward_trace.py --output` as P2.1's independent byte check,
and the tool rewrites its report. Every reward figure, event count and label in it is
byte-identical to the committed version, so the diff is pure timing noise — and the fact that
it is identical is itself evidence the CRS change altered nothing. I have not reverted it: §0
forbids git commands that change state, and `git checkout -- <file>` is one. Ritun's call
whether to restore or keep it. For later items I will drive the byte check from the P1.10 gate
or a scratchpad driver instead, so a committed report is not rewritten as a side effect.

Nothing failed, so there is no fix to propose. **Stopping here** — not starting P2.2.

---

## P2.2 — STARTED 2026-10-10 14:08
Files I will touch:
data/demand/example_demand/matched/example_network/corpus_eval/ (new, 26 files moved in),
data/demand/example_demand/matched/example_network/corpus_excluded/ (new, 5 files moved in),
data/demand/example_demand/matched/example_network/corpus/ (132 -> 101 csv),
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.1 committed as 2ef25f3, trace-report change discarded by Ritun, tree clean.

Approved before starting:
- Filesystem moves only, no git commands (§0). The 26 evaluation days and 5 excluded days come
  from §2.9's literal lists, which P2.2 makes authoritative; §2.9's algorithm is re-derived
  first as a cross-check, and a mismatch is a stop condition.
- `.DS_Store` stays in `corpus/`. It is untracked and `git ls-files` counts exactly 132 files
  under `corpus/`, so only CSVs move.
- Two §2.9 additions: (a) `thursday/` also holds `2024-01-18.csv`, byte-identical to its corpus
  copy and unused by any scenario, which stays a training day; (b) a new rule that every reader
  of the corpus directories lists demand days by `*.csv` only and ignores every other entry,
  since macOS creates and rewrites `.DS_Store` on its own — binding on P2.3's rotation, P2.4's
  sweep, P2.6's manifest and P2.9's corpus check, with P2.9 additionally carrying a test that a
  stray `.DS_Store` does not make construction raise. Ritun asked for the rule; I am also
  putting the test requirement into P2.9's verification list so it is not missed when P2.9 is
  implemented.

## P2.2 — DONE 2026-10-10 14:14 — awaiting Ritun's verification

Files changed — filesystem moves only, no git commands:
- `data/demand/example_demand/matched/example_network/corpus_eval/` — **new**, the 26
  evaluation days from §2.9's list.
- `…/corpus_excluded/` — **new**, the 5 calendar-explained excluded days.
- `…/corpus/` — **132 → 101** CSVs. The untracked `.DS_Store` was left in place; only `.csv`
  files moved.
- `docs/SDPDP_GYM_SPEC_v2.md` — two §2.9 additions and one line in P2.9.
- `docs/RL_GYM_PROGRESS.md` — this entry.

No code file touched; `git diff --stat -- src/ tests/` is empty.

Verification — everything passed, nothing failed:

1. **The cross-check P2.2 requires, run before anything moved.** Re-deriving the evaluation
   list with §2.9's algorithm — `default_rng(20260929)`, months in calendar order, running
   per-weekday counts — reproduced §2.9's literal 26-day list **exactly**, so the stop
   condition at P2.2 line 1882 did not trigger. Per-month `n` came out 2,3,2,3,3,2,3,3,2,3 over
   127 kept days. The 31 files were then moved **by name from §2.9's literal lists**, which
   P2.2 makes authoritative, not from the derivation.
2. **Counts: 101 / 26 / 5, 132 in total.** No filename in two of the three directories (all
   three pairwise intersections empty).
3. **Weekday counts exact:** training **Tue 35 / Wed 33 / Thu 33**, evaluation
   **Tue 8 / Wed 9 / Thu 9**.
4. **Every month 1–10 present in both splits.** Training days per month 9, 10, 10, 10, 11, 9,
   10, 10, 10, 12 — inside §2.9's stated 9–12.
5. **Checksums unchanged by the move.** md5 was snapshotted for all 132 files before the first
   move and recompared afterwards across all three directories: **zero mismatches, all 132
   accounted for**.
6. **`thursday/2024-06-20.csv` untouched** — md5 `2ad73f37ce40dac2eade120470bf7e8e` and mtime
   `1788379479.6600573`, both identical to the pre-move snapshot. `thursday/` still holds
   exactly its two files.
7. **The P1.10 gate, byte for byte.** Full suite **179 tests pass**, 123.4 s, no failures and
   no skips; the gate alone re-run verbosely, all 7 tests `ok` including
   `test_user_stats_matches_baseline_byte_for_byte`. Driven from the gate this time rather than
   `reward_trace.py`, so no committed report was rewritten — the lesson from P2.1. No stray
   result directories.

Pre-flight checks, all of which held:
- 132 days, 44 each of Tue/Wed/Thu, Jan 2 – Oct 31 2024, no missing or extra date: **matched**.
- All 26 evaluation and 5 excluded days present in `corpus/` before the move, the two lists
  disjoint: **matched**.
- **Nothing in any `.py` reads `corpus/`**: **matched** — only `docs/` mentions it, so the move
  could not break code. This is why no test needed changing.
- `corpus/` has no subdirectories: **matched**.
- `.DS_Store` untracked, `git ls-files corpus/` counting exactly 132: **matched**.

**A mistake of mine, caught by its own failure.** My first attempt moved the files with a shell
`for d in $EVAL` loop. zsh does not word-split unquoted parameter expansions, so `$EVAL` stayed
one word and `mv` was handed a single 300-character filename. It failed with
`File name too long` **before writing anything**, and because the loop was in an `&&` chain the
`corpus_excluded` moves never ran either. Verified the state afterwards rather than assuming:
`corpus/` still held all 132, both new directories were empty, no file with a space in its name
existed anywhere under the demand tree, and `git status` on the demand tree was clean. Redone in
Python with `shutil.move` and a pre-flight assertion per file — every source present, every
destination absent — which is what the move should have been from the start, since the file list
is data rather than shell words.

**What `git status` shows, so it is not a surprise:** 31 deletions under `corpus/` plus two
untracked directories, not 31 renames. Rename detection runs against staged content, so the
pairing appears once the new directories are `git add`-ed; the contents are bit-identical
(check 5), so the similarity index will be 100%.

VERIFY findings: **P2.2 carries no `VERIFY` markers.** The §2.9 claims it rests on were each
checked and are recorded above — the split algorithm, the 132-day inventory, the weekday and
month structure, and the `thursday/` carve-out.

Spec changes made this turn (§2.9, plus one line in P2.9):
- **The second content-identical twin recorded.** `thursday/2024-01-18.csv` is byte-identical
  to its corpus copy — same md5, 426 rows — rather than a line-ending twin like 2024-06-20. No
  scenario reads it, and 2024-01-18 is not in the evaluation split, so it stays a **training**
  day in `corpus/`. §2.9 previously read as though 2024-06-20 were the only overlap, so a later
  reader checking "no day sits in two places" would have found this and not known whether it
  was expected.
- **New rule: list demand days by `*.csv` only.** Every reader of the corpus directories
  enumerates by extension and ignores every other entry, because macOS creates and rewrites
  `.DS_Store` in these directories on its own and it is untracked — it can appear, change or
  vanish between runs with no demand file changing. A reader enumerating directory entries
  would see a phantom day, and in P2.6's manifest a `.DS_Store` would put a volatile hash into
  a frozen artifact and fail every later corpus check for no real reason. Stated as binding on
  **P2.3's rotation, P2.4's sweep, P2.6's manifest and P2.9's corpus check**, with "do not
  delete these files to work around it — they come back."
- **P2.9's verification** gains the test Ritun asked for: dropping a stray `.DS_Store` into the
  temporary corpus copy must leave construction working. Put into P2.9's own text, not only
  §2.9, so it is not missed when P2.9 is implemented — otherwise it is the kind of rule that
  passes every test and then fails the first time Finder opens the directory.

Nothing failed, so there is no fix to propose. **Stopping here** — not starting P2.3.

---

## P2.3 — STARTED 2026-10-10 14:29
Files I will touch: src/rl_gym/day_rotation.py (new), src/rl_gym/gym_env.py, train_sdpdp.py,
tests/test_rl_gym_env.py, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.2 committed as 7a0cacd, tree clean.

Approved before starting:
- `src/rl_gym/day_rotation.py` as a new file, not in P2.3's Files line. D10's selection is a
  pure function of (sorted days, base_seed, n_workers, env_id, episode index), so verification
  item 3's two passes over 3 workers and 10 days are millisecond unit tests instead of 20 real
  episodes (~13 minutes), and the rotation is testable without FleetPy.
- **Rotation mode requires `base_seed` as well as `n_workers`**, and the env raises without it.
  P2.3 line 1921 named only `n_workers`, but D10's permutation comes from
  `SeedSequence([base_seed, 1010, p + 1])`; defaulting it is the failure mode D7 forbids.
  P2.3's sentence and Files line updated.
- Construction validates that every named day (`day`, and each day in `eval_pairs`) exists as a
  `*.csv` in `day_dir`; otherwise a typo fails deep inside `load_demand_file`.
- Rotation-mode output directories keep P1.9's name; only fixed pairs get the day-and-seed name
  P2.3 specifies. The counter keeps them unique and `episode_summary()` records the day.
- An unparseable filename stem leaves weekday/month `None` rather than raising at `reset()`, so
  a non-ISO `rq_file` on the reference path still runs; P2.9 raises when it needs them (§5.2).
- The smoke test may use rotation.
- **Ritun's change: `n_workers` must NOT go in `DEFAULT_CFG`.** It is passed into `make_env`
  from the same value that sizes the `SubprocVecEnv`, so the two cannot disagree — a config
  value of 4 run with `--workers 3` would silently drop a quarter of every pass. The env
  additionally raises when `env_id >= n_workers`, with a test for that raise.

## P2.3 — DONE 2026-10-10 14:44 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/day_rotation.py` — **new.** `training_days`, `pass_permutation`,
  `positions_per_pass`, `day_for_episode`, `PASS_STREAM_TAG`. Pure functions, no FleetPy import.
- `src/rl_gym/gym_env.py` — **modified.** `parse_day_stem`; `_configure_days`,
  `_check_seed_range`, `_resolve_demand_dir`, `_apply_episode_day`, `_episode_pair_seed`;
  `_apply_episode_seed` honours a pinned seed; `_apply_episode_scenario_name` names the pair
  when one is fixed; `episode_summary()` gains `day`, `day_dir`, `weekday`, `month`, `pass`,
  `pass_position`.
- `train_sdpdp.py` — **modified.** `day_dir = "corpus"` in `DEFAULT_CFG`; `n_workers`
  deliberately **not** a config key — `make_env(cfg, env_id, n_workers)` takes it from the same
  value that sizes the `SubprocVecEnv`, and itself rejects `env_id >= n_workers`; the per-worker
  report prints day, pass and position, and warns if a day repeats within a pass.
- `tests/test_rl_gym_env.py` — **modified**, 25 → 57 tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — P2.3's Files line, the `base_seed`/`n_workers`/`env_id` rules,
  the day-validation and stem-parsing paragraphs, the summary fields, and the VERIFY finding.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — all five of P2.3's criteria passed, nothing failed:

1. **`day_dir` absent → the P1.10 gate, byte for byte.** Full suite **211 tests pass**,
   119.6 s, no failures and no skips (179 before; +32). The gate's own
   `test_user_stats_matches_baseline_byte_for_byte` is among them, and a construction test
   asserts that with `day_dir` absent the scenario row's `day_dir_name = thursday` and
   `rq_file = 2024-06-20.csv` are untouched.
2. **`day_dir = "corpus_eval"`, `day = "2024-06-20"`, `base_seed` absent → byte-identical.**
   md5 `53879ea79cf211d700f670dee1173dd5`, 436 steps, seed 42, pickups 288 / declined 118 /
   cancelled 28 / no-show 2 / unclassified 0. The line-ending difference between
   `corpus_eval/2024-06-20.csv` and `thursday/2024-06-20.csv` is indeed invisible to the loader.
3. **The 3-worker / 10-day rotation**, as pure unit tests: per-pass shares **4 / 3 / 3**; over
   two full passes **every day appears exactly twice**; within one pass the three workers
   **partition** the days; each worker's sequence is deterministic given `base_seed` and changes
   when `base_seed` does; and pass `p`'s permutation equals
   `default_rng(SeedSequence([base_seed, 1010, p + 1])).permutation(days)` for p = 0, 1, 5.
4. **`episode_seed = 42` → byte-identical** (md5 as above), **`episode_seed = 43` → differs**
   (md5 `471db32e…`, 427 steps, 297 pickups, 101 declines). **Both `episode_seed` and
   `base_seed` → raises.** The fixed-pair output directory named the pair:
   `…_rs_42_2024-06-20_s42_env0_pid8909_ep1`.
5. **`eval_pairs` runs its pairs in order and wraps**, checked over 7 resets of a 3-pair list:
   each episode's `day`, `day_dir` and `G_RANDOM_SEED` matched its pair.

Beyond the five:

- **The rotation works end to end under `SubprocVecEnv`, and matches the pure function.**
  `train_sdpdp.py --workers 3` ran three workers on three different training days — worker 0
  `2024-09-26`, worker 1 `2024-03-27`, worker 2 `2024-07-02`, all pass 0 at positions 0, 1, 2 —
  with three distinct episode seeds, exit codes `[0, 0, 0]`, no orphans, `unclassified = 0` in
  every worker. Recomputing those three days from `day_for_episode` over the real 101-day corpus
  **predicted all three exactly**. A full pass across 3 workers covers all 101 days exactly once
  (shares 34 / 34 / 33).
- **Every rotation misconfiguration raises** rather than defaulting: no `base_seed`, no
  `n_workers`, `env_id >= n_workers`, `episode_seed` with `base_seed`, `episode_seed` out of
  range, `eval_pairs` with `day` / `episode_seed` / `base_seed`, `eval_pairs` without `day_dir`,
  empty `eval_pairs`, an `eval_pairs` seed out of range, an unknown `day`, an unknown day inside
  `eval_pairs`, an unknown `day_dir`, and — worth its own test — a **training** day named
  against `corpus_eval`, which exists but in the other split.
- `training_days` lists `*.csv` only: a `.DS_Store` and a `notes.txt` dropped into a temporary
  directory are both ignored (§2.9), and the real `corpus/` comes back as exactly 101 sorted
  days with no evaluation day among them.

VERIFY findings:
- **The `scenario_parameters` keys carrying the demand directory and file, and whether anything
  caches the demand path before construction: matched the spec.** `G_DAY_DIR = "day_dir_name"`
  (`globals.py:23`), `G_RQ_FILE = "rq_file"` (`globals.py:104`). The directory is assembled at
  construction by `get_directory_dict` —
  `dirs[G_DIR_DEMAND] = data/demand/<demand_name>/matched/<network_name>/<day_dir>`
  (`globals.py:741`) — from a single call in `FleetSimulationBase.__init__` (`:150`); the
  filename is read at `:344` and passed straight into `load_demand_file` with `G_RANDOM_SEED`.
  **Nothing caches it**: the only other `get_directory_dict` callers are
  `ReplayFromResult.py:406`, `evaluation/temporal.py:465,999` and the two `standard*.py`
  evaluators, all outside a run. `G_RQ_FILE` is in `input_parameters_mandatory` and read with
  `[]`, so a missing key fails loudly. Recorded in P2.3's VERIFY line.
- D10's two seed details, both checked rather than assumed: `SeedSequence` pads with zeros, so
  `[base_seed, 1010, 0]` **is** the same stream as `[base_seed, 1010]` — which is exactly why
  `p + 1` is required; and across 80 passes and 16 worker ids the pass streams are all distinct
  and **never** intersect the episode-seed streams.

A design note, since it is the one place I went beyond the spec's structure: `_resolve_demand_dir`
validates day names by calling FleetPy's own `get_directory_dict` on a copy of the scenario
parameters rather than reassembling the path. That way the validation cannot drift from what
construction will compute. It caches nothing for the simulation's benefit — each `reset()` writes
`G_DAY_DIR` / `G_RQ_FILE` and lets construction derive its own `dir_names`.

Spec changes made this turn:
- P2.3's Files line now lists `src/rl_gym/day_rotation.py`, with the reason it exists (a pass
  over several workers becomes a unit test rather than one episode per position).
- The `n_workers` bullet became `n_workers` **and** `base_seed`, with the mechanism — D10 draws
  each pass from `SeedSequence([base_seed, 1010, p + 1])`, so without `base_seed` there is no
  pass order at all — plus the `env_id >= n_workers` raise and the rule that `n_workers` is not
  a `train_sdpdp.py` config key but comes from the value sizing the `SubprocVecEnv`.
- Added: every named day must exist in `day_dir`, checked at construction; day listings are
  `*.csv` only (§2.9); `episode_summary()` records `day_dir`, `weekday`, `month`, `pass` and
  `pass_position`, and in rotation mode is the only record of which day an episode ran; a
  non-ISO stem yields `None` for weekday and month rather than raising, with P2.9 as the place
  that raises.
- P2.3's VERIFY line now carries the finding instead of only the instruction.

Also in this turn: the STARTED entry above was written with the time 15:02, which was wrong — I
composed it before `date` returned. Corrected to 14:29 in the same turn. Noting it rather than
leaving a silently edited timestamp in an append-only log.

Nothing failed, so there is no fix to propose. **Stopping here** — not starting P2.4.

---

## P2.4 — STARTED 2026-10-10 15:05
Files I will touch: src/rl_gym/tools/corpus_sweep.py (new),
docs/RL_GYM_CORPUS_SWEEP.md (new), docs/RL_GYM_PROGRESS.md

Resume state: P2.3 committed as 88bebaa, tree clean.

Approved before starting:
- `corpus_sweep.py` carries its own copy of P1.10's instrumentation — the bucket classifier
  monkeypatching `build_assignment_context`, and the tail measurement monkeypatching
  `record_remaining_assignments` / `update_sim_state_fleets` — rather than importing it from
  `tests/test_rl_gym.py`, which would point a shipped tool at a test module. The duplication is
  made self-checking: when 2024-06-20 is in the sweep set the tool asserts its row against
  P1.10's figures and fails loudly otherwise, so P2.4's manual verification becomes automatic.
- At most 4 processes (16 GB Mac), and the full sweep runs under `caffeinate -i`.
- **Ritun's change 1: the three trial days run one after another in a single process, with
  2024-06-20 last.** Training builds many simulations in one worker process and the Pool reuses
  processes the same way, so the reference day reproducing P1.10 exactly *after* two other days
  have been simulated in the same process is evidence that nothing carries over between
  simulations. If it does not match, stop and report.
- **Ritun's change 2:** the docstring and report header write the command as
  `caffeinate -i python -m src.rl_gym.tools.corpus_sweep …`, with a note that `caffeinate` is
  macOS-only, rather than an absolute `/opt/anaconda3` interpreter path — the tool will be
  re-run after the routing fix, possibly on HPC3.

Trial days, in execution order: 2024-03-06 (the only day with two requests before
`start_time`), 2024-10-09 (October, the high-demand regime), 2024-06-20 (the reference day,
last).

## P2.4 — DONE 2026-10-10 16:25 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/tools/corpus_sweep.py` — **new.** The sweep driver, with its own copy of P1.10's
  instrumentation and an automatic reference-day check.
- `docs/RL_GYM_CORPUS_SWEEP.md` — **new**, generated: 127 per-day rows and the summaries.
- `docs/RL_GYM_PROGRESS.md` — this entry.

No change to the env or the simulation (P2.4 line 1991); `git diff --stat -- src/rl_gym/` shows
only the new tool. P2.4 is not in §8's list of items that re-run the P1.10 gate (line 1727);
the reference-day row is the equivalent check here, and it is asserted automatically.

Verification — the sweep completed, and everything reconciles. One defect of **mine** was found
and fixed first; details below.

- **127 days swept, 24.2 min, 4 processes, 4 distinct worker pids.**
- **Reconciliation failures: 0.** Three checks per day: `steps + empty + reservation + o=d +
  duplicate-rid = loaded`, `exits = loaded`, and the eight §6.4 terminal outcomes summing to
  `loaded`.
- **`unclassified = 0` on all 127 days.** No new §6.4 path exists anywhere in the corpus.
- **The reference day reproduces P1.10 exactly** — 445 loaded, 436 steps, 9 empty lists, max
  list 11, 13 over `K`, `horizon_margin` 194.7 s, 288 pickups, 118 declines, 28 cancellations,
  2 no-shows, 1 duplicate boarding — asserted by the tool, which reports `MATCHES`.
- Corpus totals: 59,190 requests loaded (mean 466/day, 356–634), 57,447 gym steps (mean 452,
  352–603). Reservation bucket 0, duplicate-rid bucket 0, operator-resolved o=d bucket 0 across
  the whole corpus. Duplicate boardings on 9 of 127 days, at most 2 per day.

**Trial first, per Ritun: three days in one process with 2024-06-20 last.** 2024-03-06,
2024-10-09, then the reference day, all in pid 9749. The reference day matched P1.10 exactly
*after* two other full simulations had run in the same process — evidence that nothing carries
over between simulations: global RNG, routing caches, stochastic travel-time state, logging.
That is the arrangement training uses, so it is worth more than the same check run cold.

**A defect in my own counting, which the sweep caught.** The first full pass reported 21
reconciliation failures — 7 days × 3 checks, every one exactly one request short. Diagnosis,
not symptom: `load_demand_file` applies **two** filters, not one (`demand.py` ~103-105):

    future_requests = tmp_df[(tmp_df[G_RQ_TIME] >= start_time) & (… < end_time)]
    future_requests = future_requests[future_requests[G_RQ_ORIGIN] != …[G_RQ_DESTINATION]]

I had modelled only the time filter. A row whose `start` node equals its `end` node is removed
**before the simulation begins**: it never enters `future_requests`, never reaches
`build_assignment_context`, never calls `record_user`. So it is correctly absent from every
bucket, and counting it as "loaded" was the error. The 7 failing days are **exactly** the 7
corpus days carrying one such row — 2024-02-15 (rid 120), 2024-02-20 (307), 2024-03-05 (72),
2024-05-23 (33), 2024-05-30 (73), 2024-06-12 (310), 2024-06-13 (166) — an exact set match
against an independent scan of all 127 files, with no false positives either way. Two other
hypotheses were tested and rejected first: requests past the loop's last retrieval step
(`rq_time > 69990`; none exist, and `rq_time` is minute-aligned), and duplicate `request_id`
(zero duplicates anywhere in the corpus, so §2.9's "unique request ids" holds).

Fixed by applying both filters and reporting the dropped count as its own column, `o=d drop`,
kept distinct from the `o=d` bucket — the first is dropped at load, the second is resolved by
the operator. Re-ran the 7 days: all reconcile. Then re-ran the full 127 so the committed
report is clean rather than carrying 21 explained-away failures.

### `K = 8`, the corpus-wide picture Ritun asked for

- **share of all decisions whose candidate list exceeds `K = 8`: 2,947 of 57,447 = 5.13%**
- **days whose p95 list length is above 8: 63 of 127**
- days with at least one list above 8: **127 of 127**
- per-day p95: min 7, median 8, max 10
- per-day max: min 9, median 11, **largest list anywhere 12**
- lists over `K` per day: min 4, median 21, max 55 (2024-03-05)

The reference day's 13 lists over `K` is well below the corpus median of 21, so P1.10's figure
understates how often truncation bites. Truncation still removes only the weakest insertions
(D3); whether the policy wants what it cannot see is answered by P2.13's slot-selection
frequency. **Decision on `K` stays with Ritun, before P2.8.**

### The tail against its cap — the branch-7 indicator

Reported as Ritun directed, in place of my earlier framing:

- **longest tail across the sweep: 1,950 s on 2024-05-01 — 13.5% of the 14,400 s cap**, leaving
  12,450 s of headroom; the cap is **7.4×** the longest tail observed.
- **days where the cap bound: 0.** **Days where §6.4's branch 7 fired: 0.**
- days where the tail advanced the simulation at all: **81 of 127**; days with a negative margin:
  **79 of 127**; margin min −1917.5 s, p25 −690.3, median −234.4, p75 +186.5, max +1103.8;
  48 of 127 days finish before `end_time`.
- most riders in flight when the tail starts, anywhere in the corpus: **5**.

The cap is `if c_time > self.end_time + 2 * 7200: break` (`FleetSimulationBase.py` ~625 — written
`2 * 7200`, which is why grepping for `14400` does not find it), and it breaks the loop with
vehicles still en route. That break is the only way a rider who accepted an offer can end the
day unpicked-up, so the tail-to-cap distance is the indicator and the margin is not.

Ritun's correction to my trial finding was right and is recorded in the report: a negative
margin does not bring branch 7 closer, it only means the tail is completing trips after
`end_time`, which is **expected on busier days**. My trial wording had conflated the two.

VERIFY findings: **P2.4 carries no `VERIFY` markers.** The claims it rests on were checked:
- the 127 kept days are 101 `corpus/` + 26 `corpus_eval/`, `*.csv` only, never
  `corpus_excluded/`: **matched**;
- §2.9's "unique request ids": **matched** — zero duplicate `request_id` in any of the 127 files;
- §2.9's four pre-`start_time` requests: **matched** earlier in P2.2's checks;
- the tail cap is `end_time + 14400`: **matched**, written `2 * 7200` at
  `FleetSimulationBase.py` ~625, with the `break` that makes branch 7 reachable;
- **the `o_pos == d_pos` internal-resolution case is not reached by same-node demand rows** —
  see the spec proposals below. This is the one finding that contradicts the spec as written.

No spec edits were made this turn. Three passages rest on the premise Ritun corrected, and a
fourth on the one above; proposed wording for all four is in the report to Ritun, **not applied**
— he asked to see it first.

Nothing failed at the end of the item. **Stopping here** — not starting P2.5.

## P2.4 — FOLLOW-UP 2026-10-10 16:49 — spec corrections after Ritun's review

Ritun accepted all four proposals and asked for two adjustments. Applied to
`docs/SDPDP_GYM_SPEC_v2.md` only; no code changed, and the full suite still passes
(**211 tests**, 118.7 s, no failures, no skips).

**Adjustment to proposal 2, answered with data first.** Ritun's point: P2.13 must log a value
that exists, so check whether the tail is derivable from `horizon_margin` before writing a
bullet that depends on it. Tested across all 127 days:

- On **all 79** negative-margin days, `tail = ceil(−margin / 10) × 10 + 30` seconds **exactly**
  — the 10 s is `time_step`, the 30 s is the tail loop's three closing iterations.
- On **all 48** non-negative-margin days it fails: the tail is 0 s on 46 and 10 s on 2
  (2024-02-07 margin +25.4, 2024-09-11 margin +24.6, both with nothing in flight — a vehicle
  can hold an assigned route at `end_time` without a late dropoff), against a predicted 30 s.

So the relation does **not** hold on every day, and per Ritun's rule `episode_summary()` gains a
`tail_seconds` field in P2.13. Recorded in the bullet with the reason: a quantity that is exact
in one regime and wrong in another is what gets misread later. The tail is measured in
`RLImmediateDecisionsSimulation`, which owns the finalisation that runs
`record_remaining_assignments`.

**A consequence worth flagging:** P2.13 now edits `sim_env_rl.py` and `gym_env.py`, so it
touches the env. §8's gate list (line ~1797) named P2.0b, P2.3, P2.7–P2.12 and P2.14; P2.13 is
now in it, so the range reads P2.7–P2.14. Without that, the one item that adds a field to the
simulation env would have been the only env-touching item not re-running the P1.10 gate.

Spec changes made this turn:
- **§6.4's branch-7 paragraph rewritten.** The old text said the branch "becomes live as soon as
  that margin closes" and rested `w_horizon = 0.0` on the reference day's 195 s margin. Both
  were wrong: 79 of 127 days already have a negative margin (median −234 s, range −1918 to
  +1104), and the reference day's +195 s is late in the distribution — 96 of 127 days finish
  later. The branch turns on the **tail against its 14,400 s cap** instead, with the cap's
  source cited (`if c_time > self.end_time + 2 * 7200: break`, `FleetSimulationBase.py` ~625,
  written `2 * 7200`, which is why grepping for 14400 misses it) and the measurements: longest
  tail 1,950 s = 13.5% of the cap, 12,450 s of headroom, cap bound on 0 days, branch 7 fired on
  0 days, at most 5 riders ever in flight when a tail began. The margin↔tail relation and its
  two regimes are recorded there too. Marked as corrected in P2.4.
- **P2.13's horizon-margin bullet rewritten** per the adjustment above: a negative margin is the
  normal case and not a warning; `tail_seconds` is logged rather than derived; `sim_env_rl.py`
  and `gym_env.py` added to P2.13's Files line.
- **§8's gate list** now reads P2.7–P2.14, with a note saying why P2.13 joined it.
- **P2.15's "Reported, not judged"**: "horizon margin (does branch 7 approach?)" became the
  margin *and* the tail-to-cap distance, naming the cap as the indicator.
- **§1 gained a fourth bullet**: a demand row whose `start` node equals its `end` node never
  reaches the operator — removed by `load_demand_file`'s second filter (`demand.py` ~105) — so
  it generates no step **and appears in no bucket**. 7 of 127 days carry one, and the
  operator-resolved o=d bucket is 0 on all 127 including those 7. The `o_pos == d_pos` branch
  can only fire if distinct nodes resolve to one position, which I have **not** tested, so the
  wording keeps it an open question rather than declaring the branch dead.
- **§2.9's post-filter sentence replaced** with both filters, per Ritun's second adjustment: the
  four early requests, **and** one same-node row on each of the 7 named days. 2024-03-05 loses
  one row to each filter — 426 in the file, 425 after the window, 424 loaded — and the note
  records that modelling only the first filter is what produced P2.4's first-pass shortfall.
- **P1.10's reconciliation note**: 445 is the count after *both* filters, which coincides with
  the file's row count only because the reference day loses nothing to either; and the
  same-origin-destination bucket is expected to be 0 for a different reason than the
  duplicate-rid bucket — such requests are deleted before the operator sees them, so a 0 is not
  evidence that none existed.

**Stopping here** — not starting P2.5.

---

## P2.5 — STARTED 2026-10-10 17:01
Files I will touch: src/rl_gym/offline/__init__.py (new),
src/rl_gym/offline/build_zone_table.py (new),
data/rl_gym/example_network/h3_neighbours.csv (new), src/rl_gym/zones.py (new),
tests/test_rl_gym_zones.py (new), docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.4 committed as 4c9969d, tree clean. K stays at 8 for now, per Ritun; D3 and
P2.13's K-binding watch unchanged.

Approved before starting:
- `src/rl_gym/offline/__init__.py`, not in P2.5's Files line — the same explicit-package
  convention as `tools/__init__.py` in P2.0b.
- A `--check` mode on the builder, rebuilding in memory and diffing against the committed CSV,
  so the artifact is re-verifiable without regenerating it.
- **Ritun's adjustment: `--check` compares the parsed `(cell, neighbour)` pairs as sets, not
  file bytes**, so a line-ending difference on another machine cannot fail it — the same lesson
  as the corpus/thursday twins in §2.9.
- One sentence added to P2.5 recording the measured gap behind the 1e-9° rule: the 88 neighbour
  pairs are at distance exactly 0.0 and the nearest non-neighbour is 1.377e-02, so every
  threshold from 0 to 1e-2 gives the same 88 pairs. The rule is exact, not approximate, and the
  sentence exists so nobody later "tightens" it thinking it is delicate.
- Both lookups raise on an unknown key rather than returning empty: P2.7 keys events by origin
  cell and P2.9 reads the counts, so an empty set would zero out every zone count silently.

## P2.5 — DONE 2026-10-10 17:08 — awaiting Ritun's verification

Files changed — all new except the two docs:
- `src/rl_gym/offline/__init__.py` — package marker, with the one-way dependency rule: nothing
  in `src/rl_gym/` may import from `offline/`, so a builder cannot be pulled into a training run.
- `src/rl_gym/offline/build_zone_table.py` — the builder, with `--check`.
- `data/rl_gym/example_network/h3_neighbours.csv` — **213 rows + header**, sorted.
- `src/rl_gym/zones.py` — `ZoneTable` with `cell_of_node`, `zone_set`, `zone_set_of_node`,
  `neighbours`, `cells`, `n_nodes`.
- `tests/test_rl_gym_zones.py` — 38 tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — the approved sentence on the measured gap.
- `docs/RL_GYM_PROGRESS.md` — this entry.

No existing source file modified: `git diff --stat -- src/ tests/` is empty, everything under
`src/rl_gym/offline/`, `src/rl_gym/zones.py` and `tests/test_rl_gym_zones.py` is new. P2.5 is
not in §8's gate list (P2.0b, P2.3, P2.7–P2.14) and `zones.py` is unused until P2.7 and P2.9,
so no P1.10 gate was required; the full suite was run anyway.

Verification — everything passed, nothing failed:

1. **Full suite: 249 tests pass**, 118.7 s, no failures and no skips (211 before; +38).
   Re-run under `-W error::ResourceWarning` as well, to confirm the suite is warning-clean.
2. **Every figure P2.5 names, read back from the committed CSV** rather than from the builder's
   in-memory data, by an independent script: header `cell,neighbour`, **213 rows**, **37 cells**,
   **88 undirected pairs**, degree histogram **2:1, 3:9, 4:5, 5:5, 6:17** — so every cell has
   2–6 neighbours inside the set and **17 have all 6** — symmetric, reflexive, sorted, no
   duplicate rows.
3. **The geojson's 37 ids equal the `nodes.csv` set**, both directions, and every id in the
   table is one of them.
4. **`--check` passes**, comparing parsed `(cell, neighbour)` pairs. A test writes a CRLF copy of
   the table, asserts the two files differ **as bytes**, and asserts `read_table` returns the
   same pair set from both — Ritun's adjustment, exercised rather than just implemented.
5. `zone_set` sizes are `1 + degree`: 3 on one cell, 4 on nine, 5 on five, 6 on five, 7 on
   seventeen. `cell_of_node` matches `nodes.csv` on sampled nodes and accepts numpy ints and
   int-valued floats, which is what FleetPy positions carry.
6. **Unknown keys raise**, with the offending key in the message: an unknown node (−1, 4084,
   1e9), a non-numeric node, an unknown cell. `zone_set` never returns empty for any of the 37.
7. **Malformed tables are rejected at construction**, not at the first decision: missing file
   (the message names the build command), wrong header, asymmetric relation, missing self row,
   empty table, and a table that is internally consistent but does not cover every cell the
   network's nodes sit in.
8. **`h3` is not imported and not installed**, asserted three ways: importing `zones` and the
   builder leaves `h3` out of `sys.modules`; `import h3` raises; and a regex scan of every
   `*.py` under `src/rl_gym/` finds no `import h3` / `from h3` line (§10).

VERIFY findings: **P2.5 carries no `VERIFY` markers.** Every figure in its "How Ritun verifies"
list was checked and **matched**: 88 undirected pairs, 2–6 neighbours per cell, 17 cells with
all 6, symmetry, and the geojson/`nodes.csv` id agreement. Also checked and matched: 37 valid
single polygons, no null `h3_id`, `node_index` unique over 0–4083, 4,084 nodes mapped,
1–379 nodes per cell (median 68).

**The finding behind the spec sentence.** P2.5 describes the neighbour rule as "polygons lie
within 1e-9° of each other", which reads like a float tolerance chosen by judgement. Measured
over all 666 cell pairs: the 88 neighbour pairs are at shapely distance **exactly 0.0** —
adjacent hexagons in this geojson share identical vertex coordinates, so edge-sharing is exact,
not approximate — and the nearest **non**-neighbour pair is at **1.377e-02**. Every threshold
from 0 to 1e-2 yields the same 88 pairs. The rule is therefore doing no rounding at all, and the
tolerance sits in a gap seven orders of magnitude wide on either side. Three tests pin this: all
neighbours at exactly 0.0, every non-neighbour more than 1e6× the tolerance away, and the pair
count invariant across 1e-15 … 1e-3.

Two design choices worth recording:
- **`ZoneTable` is a class, not module-level functions with global state.** P2.5 says `zones.py`
  "exposes `cell_of_node(node)` and `zone_set(cell)`", which methods satisfy; a class lets a test
  point the loader at a temporary table, which is what the six malformed-table tests need.
  `zone_set` returns a `frozenset` and is precomputed per cell, so it is O(1) per decision —
  P2.7 calls it for every event and P2.9 for every request.
- **The self rows are what make `zone_set` mean "cell plus ring"** without the reader adding the
  cell back, and `zones.py` refuses a table missing one rather than silently returning a zone set
  that omits its own cell.

Spec changes made this turn: the one approved sentence in P2.5, recording the measured gap with
the numbers and an explicit "do not tighten or loosen it thinking it is delicate".

Nothing failed. **Stopping here** — not starting P2.6.

---

## P2.6 — STARTED 2026-10-10 17:19
Files I will touch: src/rl_gym/offline/build_arrival_baseline.py (new),
data/rl_gym/example_network/arrival_baseline.csv (new),
data/rl_gym/example_network/corpus_manifest.json (new),
tests/test_rl_gym_baseline.py (new), docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.5 committed as 743fd5d, tree clean.

Approved before starting:
- **`c_d(t, W)` counts requests as `load_demand_file` keeps them — both filters.** 5 of the 7
  same-node days are training days (2024-02-15, 02-20, 03-05, 05-30, 06-13); counting their
  same-node rows would inflate 150 (month, minute) buckets at W=30 and 300 at W=60 by up to
  0.11 arrivals, and the online side cannot see them, since P2.7's arrival hook is
  `build_assignment_context`.
- Correcting the two figures that did not reproduce, plus verifying the other three in that
  paragraph, with the instruction: **if any re-measured figure no longer supports the
  month-over-weekday conclusion, stop and report rather than just updating the number.**
  It still supports it — see the DONE entry.
- The builder writes **both artifacts or neither**.
- **Ritun's adjustment: no metadata inside `arrival_baseline.csv`** — a comment line breaks a
  plain `pd.read_csv`. The manifest records a hash of the baseline next to `corpus_hash`, so the
  manifest ties corpus and baseline together while the CSV stays a plain table. The baseline
  hash is over **parsed content**, like `--check`, not bytes.

## P2.6 — DONE 2026-10-10 17:28 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/offline/build_arrival_baseline.py` — **new.** Builds both artifacts or neither,
  with `--check`.
- `data/rl_gym/example_network/arrival_baseline.csv` — **new.** 14,940 rows + header,
  `month,t_seconds,window_s,mean,sd`. A plain table: no comments, no metadata.
- `data/rl_gym/example_network/corpus_manifest.json` — **new.** 101 files with hashes,
  `corpus_hash`, `baseline_hash`, the two vocabularies, and the window and floor constants.
- `tests/test_rl_gym_baseline.py` — **new**, 31 tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — the `c_d` definition, five figure corrections, the
  manifest/baseline link, and a note on the verification's day choice.
- `docs/RL_GYM_PROGRESS.md` — this entry.

No existing source file modified. P2.6 is not in §8's gate list and touches no env code — the
online side is P2.11 — so no P1.10 gate was required; the full suite was run anyway.

Verification — everything passed, nothing failed:

1. **Full suite: 280 tests pass**, 119.4 s, no failures and no skips (249 before; +31). The new
   file was also run under `-W error::ResourceWarning`.
2. **`--check` passes on both artifacts**, comparing parsed content: the baseline matches a
   fresh build, the manifest's `corpus_hash` matches the directory, and its `baseline_hash`
   matches the committed CSV. P2.5's table still checks out too.
3. **P2.6's check 1 — `c_d` by hand.** For 3 training days × 3 minutes × 2 windows, the count is
   recomputed straight from the dataframe with both filters applied inline and compared against
   `counts_for_day`. All 18 match. A separate test pins the half-open window: an arrival exactly
   at `t` is excluded, one exactly at `t − W` included.
4. **P2.6's check 2 — October above the rest.** October's day-mean level is **22.45** arrivals
   per 30 min, the highest of the ten months (next: June 19.75, September 19.53; lowest August
   16.76), and October exceeds **every** other month at **412 of 747 minutes (55.2%)**. Reported
   numerically rather than as a plot: with 9–12 days per month, minute-level noise means no
   month dominates at every single minute, and the level comparison is the claim that matters.
5. **P2.6's check 3 — manifest hashes.** `files` equals a fresh directory scan entry for entry,
   sorted by filename, 101 entries, no evaluation day among them; `corpus_hash` equals the hash
   of the `<filename>:<sha256>` lines; and it changes if a file is removed, if one file's hash
   is altered, or if the order is reversed.
6. **The same-node exclusion, asserted directly.** The five training days are re-derived from
   the corpus (not hardcoded from P2.4) and match; `kept_arrival_times` returns one fewer
   arrival than the in-window rows on each, at exactly the right minute; and rebuilding one
   affected February bucket **both ways** shows the inflation is exactly **0.1** arrivals and
   that the committed baseline carries the correct value, not the inflated one.
7. `sd` is pooled, so it is constant across months for each `(minute, window)` — asserted over
   all 1,494 keys. Sample sd, `ddof = 1`. No NaN anywhere; every mean and sd non-negative; the
   60-minute mean is never below the 30-minute mean; rows sorted.
8. **The SD floor is not decoration**: `sd` at `W = 30` runs min 0.000, median 4.678, max
   10.148, and **6 of 747 minutes fall below the 1.0 floor** — including `t = start_time`, where
   the trailing window lies entirely before the day and every day's count is 0.
9. A `.DS_Store` and a `notes.txt` dropped into a copy of the corpus change neither the day list
   nor `corpus_hash` (§2.9's `*.csv`-only rule).
10. A stale-manifest scenario is exercised: regenerate the baseline, leave the manifest, and
    `baseline_hash` no longer matches — which is the failure that field exists to catch.

**The five "Why month" figures Ritun asked me to verify — the conclusion holds.** Ritun's
instruction was to stop and report if any re-measured figure no longer supported the
month-over-weekday choice. It still supports it, and slightly more strongly:

| Figure | Spec said | Measured |
|---|---|---|
| residual spread, month baseline | 4.9 | **4.75** |
| residual spread, weekday baseline | 5.3 | **5.20** |
| residual spread, no baseline | 5.6 | **5.45** |
| residual spread, weekday shape × month level | 5.07 | **4.91** |
| October vs a weekday baseline, whole day | ~+0.7 SD | **+0.69** |
| … at 10:00 | +0.66 | **+0.58** |
| … at 15:30 | +0.78 | **+0.84** |
| 15:30 window, Tuesdays | 22.1 | **21.7** |
| 15:30 window, overall | 27.2 | **27.2** |
| month share of daily-total variance | 50% | **56.0%** |
| weekday share | "none" | **0.2%** |
| weekday daily means | 453–454 | **463.4 / 468.8 / 465.6** |

Same ordering throughout, and the month-over-weekday gap is **wider** than the original figures
showed (0.45 against 0.40). The five that were off all predate the October days landing in the
corpus (`6eeb05e`); October runs 507–600 against about 450 earlier (§2.9), which raises both the
weekday means and month's explanatory share. Recorded in the spec with that explanation.

One figure I added rather than corrected: in the 15:30 window **Wednesdays average 37.3** against
Tuesdays' 21.7. The spec cited only the Tuesday half, which understates the case for keeping the
weekday one-hot in the observation — a 15.6-arrival spread between two weekdays at the afternoon
peak is the strongest evidence in the paragraph for that feature, and §5.2 keeps it.

**A mistake of mine, caught by its own test.** My first version of the by-hand check picked
2024-05-15 as a "random training day". It is an **evaluation** day, so the test failed with a
`FileNotFoundError` rather than a wrong number. Fixed by picking from `corpus/` and asserting
membership in `training_day_files()` first, so the probe days cannot silently drift out of the
training split. Added the same caution to P2.6's "How Ritun verifies" line, since the next person
to pick three days by eye will hit the same trap.

VERIFY findings: **P2.6 carries no `VERIFY` markers.** The claims it rests on were checked and
are recorded above — the two filters, the 747-minute grid, the 101 training days and their
9–12-per-month distribution, the vocabularies, and all twelve "Why month" figures.

Spec changes made this turn:
- **`c_d`'s definition now names both of the loader's filters**, with the five affected training
  days, the measured inflation (150 buckets at W=30, 300 at W=60, up to 0.11 arrivals) and the
  reason it matters: comparability with what P2.7 observes is the whole point of sharing §5.2's
  window definition. Marked as corrected in P2.6.
- **The "Why month, not weekday" paragraph re-measured**, with all figures updated, the
  in-sample/parameter-count caveat stated, and a note that the stale figures predate October.
- **The manifest paragraph** now records `baseline_hash`, the both-or-neither rule, that the hash
  is over parsed rows rather than bytes, and **why it lives in the manifest rather than in the
  CSV** — a comment or metadata line would break a bare `pd.read_csv`.
- **P2.6's verification line** now warns to pick the three days from `corpus/`.

Nothing failed. **Stopping here** — not starting P2.7.

## P2.6 — FOLLOW-UP 2026-10-10 17:41 — month-only baseline kept, bias recorded

Ritun: keep the month-only baseline; record the Wednesday peak shift as a known bias of it, and
add a weekday-by-time adjustment to "After Phase 2" as an option to consider before full
training. Documentation only — `git diff --name-only` is the two docs files, no code touched.

**The +1 SD figure, measured against the baseline actually in use** rather than taken on trust.
Against the **month-only** baseline, in the window ending 15:30: Wednesdays **+1.07 SD**
(worst +1.09 at 15:25), Tuesdays **−0.58**, Thursdays **−0.45**, pooled sd 9.19 at that minute.
Across the 15:00–16:00 band, Wednesday **+0.62**. Over the whole day the weekday bias is
**negligible — −0.02, +0.02, +0.01** — which is the useful half of the finding: month-only is
sound in general, and the defect is confined to about an hour a day.

Spec changes made this turn:
- **§8 P2.6's "Why month" paragraph** gained a "Known bias of the month-only baseline, accepted
  deliberately" note with those figures, stating that `arrivals_z_*` is reliably positive on
  Wednesday afternoons and negative on the other two weekdays for a reason the anomaly feature
  itself cannot express, that the whole-day bias is negligible, and that the weekday one-hot is
  what lets the policy discount it.
- **§8 "After Phase 2" gained a step 4**, the weekday-by-time adjustment, written as an option
  rather than a decision, with the cost stated: 30 weekday×month cells over 101 training days is
  3–4 days per cell, too few for a per-minute mean, so any version needs smoothing or a scaled
  weekday shape — and the scaled shape measured **4.91** residual spread against month-only's
  **4.75**, i.e. **worse in-sample**, so it is explicitly not a drop-in improvement. Also records
  that adopting it rebuilds the baseline and the manifest, changes `baseline_hash`, and
  invalidates anything trained against the old baseline (trap 16), which is why it belongs
  before full-length training.
- **Renumbering, which the insertion forced**: the old steps 4–6 became 5–7, and the trailing
  "Steps 1, 3 and 4 change the simulation" became "Steps 1, 3 and 5", with a new sentence
  distinguishing step 4 — it changes no simulation output but invalidates trained policies.
  Checked that nothing else in the spec cites these steps by number; the two other references to
  "After Phase 2" (lines ~315, ~1040) name the section, not a step.

Re-ran `TestMonthOverWeekday` (4 tests, OK) to confirm the figures written into the spec still
match what the code measures. **Stopping here** — not starting P2.7.

## P2.6 — FOLLOW-UP 2 2026-10-10 17:45 — step 4 rewritten as the additive weekday term

Ritun corrected my step 4: the option is not per-(weekday, month) cells and not a weekday shape
scaled by month, it is **additive** —

    expected(m, wd, t, W) = mean(m, t, W) + δ(wd, t, W)

with `δ(wd, t, W)` the mean, over all training days of that weekday (33–35 days, pooled across
months), of `c_d(t, W) − mean(month(d), t, W)`. No weekday×month cells, no smoothing. He also
supplied leave-one-training-day-out figures to verify. Documentation only; `git diff
--name-only` is the two docs files.

**His LOO figures reproduce on training days only**, refitting month means *and* `δ` on the
other 100 days each time (rms residual, month-only → additive):

| | whole day | 14:00–17:00 |
|---|---|---|
| `W = 30` | 5.50 → **5.18** (his: 5.50 → 5.18) | 7.08 → **6.10** (his: 7.09 → 6.11) |
| `W = 60` | 8.15 → **7.72** (his: 8.15 → 7.72) | 10.69 → **9.32** (his: 10.70 → 9.33) |

Four exact, two off by 0.01 — band-edge or rounding. Better out of sample on both windows and
both ranges. Weekday counts confirmed: Tue 35, Wed 33, Thu 33, so `δ` is estimated from 33–35
days rather than the 3–4 a weekday×month cell would hold.

**One instruction I did not follow as given, with the evidence.** Ritun asked me to "keep the
scaled-shape figure as the variant that does not help". Measured on *his* leave-one-out metric,
the scaled shape **does** help: 5.26 whole day and 6.38 in the band at `W = 30`, against
month-only's 5.50 and 7.08. It only looked unhelpful on the in-sample per-minute-SD metric I had
used earlier in P2.6 (4.91 against month-only's 4.75), where it is indeed worse. The two metrics
therefore **disagree about the scaled shape** and **agree about the additive term**, which is the
stronger reason to prefer the additive form than "the other one does not work".

So step 4 now says the scaled shape is the **weaker variant**, gives both metrics' verdicts on
it, and states plainly that the additive term wins on both. It also warns that the two metrics
are not comparable — one is an rms over every day-minute residual, the other a per-minute SD
averaged over the day — so nobody reads 5.18 against 4.75 as a comparison. Writing "does not
help" would have put a claim in the spec that my own verification contradicts, which §0 forbids
working around silently.

Spec changes made this turn:
- **§8 "After Phase 2" step 4 rewritten**: the additive formula, what `δ` is and why pooling
  across months is what makes it estimable, the verified LOO table, the scaled-shape comparison
  on both metrics with the non-comparability warning, and the retained cost note — a weekday
  dimension in `arrival_baseline.csv`, both artifacts rebuilt, `baseline_hash` changed, anything
  trained against the old baseline invalidated (trap 16). Step numbering 1–7 and "Steps 1, 3 and
  5 change the simulation" re-checked and still correct.
- **§10's after-Phase-2 line** now names four items instead of three, adding the weekday term,
  with "P2.6's baseline stays month-only — do not add the weekday term, and do not add a config
  key for it."

**Stopping here** — not starting P2.7.

---

## P2.7 — STARTED 2026-10-10 18:00
Files I will touch: src/rl_gym/rolling_stats.py (new), src/rl_gym/reward.py,
src/rl_gym/fleetctrl_rl.py, src/rl_gym/sim_env_rl.py, src/rl_gym/gym_env.py,
tests/test_rl_gym_rolling_stats.py (new), docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PROGRESS.md

Resume state: P2.6 committed as e1e61be, tree clean.

VERIFY confirmed before starting: the single entry point every loaded request passes through is
`build_assignment_context` — `step_generator` calls it unconditionally for every
`(rid, rq_obj)` (`sim_env_rl.py:90`), before any branch, so it fires for the internally-resolved
cases too.

Approved before starting:
1. **The arrival hook lives in `fleetctrl_rl.py`**, right after `self.rq_dict[rid_struct] = prq`
   and *before* the `o_pos == d_pos` early return — the `PlanRequest` with the origin node is
   created there, and hooking the operator covers both the gym generator and `user_request`'s
   greedy fallback. P2.7's Files line stops hedging.
2. **Trap 13 enforced by construction**: the §6.4 ladder becomes a module-level
   `classify_exit(...)` in `reward.py`, `RewardTracker.on_exit` **returns** the outcome it
   already computes, and the exit fan-out passes that one outcome to the stats tracker. One
   classification per exit, so the two trackers cannot label the same exit differently.
3. The clock is read only by declines and post-match cancellations, both of which fire inside
   the step loop; pickups are timed by `rq.pu_time`. The clock is stale during the end-of-day
   finalisation and that is harmless — asserted in a test rather than left as reasoning.
4. Pickups are stored **per rid**, replaced not appended, so a repeat `record_boarding` leaves
   one wait-gap sample at the final `pu_time` (§6.4, §5.2).
5. The "a few dozen events" figure corrected to the computed values.

Ritun's two conditions:
1. **The arrival hook must be a no-op when no rolling-stats tracker is attached**, since the
   P1.3/P1.4 comparisons run the RL operator outside the gym. Test required.
2. **`RewardTracker.on_exit` is idempotent per rid: a repeated call must return `None`, and the
   fan-out must skip it**, so the stats tracker records each exit at most once. Test required,
   with a rider whose exit fires twice.

## P2.7 — DONE 2026-10-10 18:15 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/rolling_stats.py` — **new.** `RollingStatsTracker`: `set_clock`, `on_arrival`,
  `on_exit`, `on_pickup`, `count`, `zone_count`, `wait_gap_mean`, `episode_summary`.
- `src/rl_gym/reward.py` — the §6.4 ladder extracted to a module-level `classify_exit`;
  `RewardTracker.classify` delegates to it; `on_exit` now **returns** the outcome, or `None` on
  a repeat.
- `src/rl_gym/fleetctrl_rl.py` — `set_stats_tracker`, and the arrival hook in
  `build_assignment_context`.
- `src/rl_gym/sim_env_rl.py` — a class-level `_stats_tracker = None`, `set_stats_tracker`, and
  the clock at the top of `step_generator`.
- `src/rl_gym/gym_env.py` — `_zone_table`, `_make_quoted_wait_fn`, `_on_pickup`, `_on_exit`;
  wiring in `reset()`; the stats totals in `episode_summary()`.
- `tests/test_rl_gym_rolling_stats.py` — **new**, 36 tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — the VERIFY findings, the Files line, the event-rate figure.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — all four of P2.7's checks passed, nothing failed:

1. **The P1.10 gate, byte for byte** — md5 `53879ea79cf211d700f670dee1173dd5`. The arrival hook
   sits inside `build_assignment_context`, on the live path, so this is the check that matters
   here. Full suite: **316 tests pass**, 137.3 s, no failures and no skips (280 before; +36).
2. **End-of-day totals match P1.10 exactly**: 445 arrivals, 118 declines, 28 cancellations, 288
   distinct pickups, 289 boarding calls, and 0 rids whose origin could not be placed in a cell.
3. **20 random decision times against an independent recomputation from
   `1_user-stats.csv`: 0 mismatches** across 20 times × 16 counts × 2 wait-gap means — that is
   fleet-wide and zone-set counts for all four event kinds at both windows, plus both means.
   Drawn from the 364 of 436 decisions whose windows cannot contain rid 50's overwritten first
   boarding, per P2.7's caveat.
4. **Fleet-wide arrival counts at every decision**, against P2.6's definition recomputed from
   the demand file with both loader filters: **0 mismatches across 436 decisions × 2 windows**.

Ritun's two conditions, both tested:
1. **The arrival hook is a no-op when unattached.** Three tests: the operator and the sim env
   both default to `None`; and a real simulation is built, the tracker detached from both, 25
   steps driven, and the arrival total asserted unchanged. This is the path P1.3, P1.4 and the
   P1.10 gate run, so it is load-bearing for three byte-for-byte comparisons.
2. **A repeated exit returns `None` and the fan-out skips it.** `on_exit` returns the outcome on
   the first call and `None` on the second and third; a test drives the env's fan-out pattern
   three times over one rid and asserts the stats tracker recorded exactly one decline. The
   integration tests additionally assert the two trackers agree on every exit count —
   `stats_declines == rider_declined`, `stats_cancels == diffusion_cancelled`,
   `stats_pickups == pickups`, `stats_boarding_calls == boarding_calls`.

Beyond those: the half-open window on both ends; that a request is not counted in its own
observation (`rq_time == sim_time` at its arrival step); pruning never dropping an event still
inside the longest window, and bounding memory over 5,000 arrivals while the cumulative total
stays exact; exits timed by the clock rather than `rq_time`; the per-rid pickup store replacing
rather than appending on rid 50's double boarding, leaving one sample at the final `pu_time`;
negative wait gaps (the common case here — the planner assumes 300 s per stop against a realized
~56 s); an unpriced pickup counting but staying out of the mean; a raising quote lookup not
killing the simulation; and an unplaceable origin counting fleet-wide but in no zone.

VERIFY findings:
- **The single entry point every loaded request passes through is `build_assignment_context`:
  matched the spec.** `step_generator` calls it unconditionally for every `(rid, rq_obj)` at
  `sim_env_rl.py` ~90, before any branch, so internally-resolved requests are arrivals too;
  §2.2's always-empty `get_undecided_travelers` makes it exactly once per request. Recorded in
  §8 P2.7, and the Files line no longer hedges about where the hook goes.
- **Which column carries each event's time: matched** — declines at `rq_time` (all 118 have an
  empty `decision_time`), post-match cancellations at `decision_time`, pickups at
  `pickup_time`, the quoted wait as `t_wait` in `offers`, and `diffusion_decision_time`
  differing from `decision_time` in 4 of the 28 cancellations.
- **The quoted wait is `prq.offer.offered_waiting_time` and is not overwritten after
  acceptance: matched.** `_create_user_offer` builds it as `pu_time - prq.rq_time`, already
  relative to `rq_time`; the only callers in this scenario are `commit_assignment_choice` and
  the parent's unused `user_request`, and nothing re-offers. A rejected request carries a
  `Rejection` with `offered_waiting_time = None`.
- **The "a few dozen events in a 60-minute window" figure: DIFFERED** — understated by about
  5×. P2.6's busiest (month, minute) averages **73.7** arrivals in a 60-minute window and
  reaches about **115** at +3 SD; with the other three kinds a window holds roughly **200**
  events. The scan design is unaffected and the spec now carries the computed figures, since
  that number is the stated justification for it.

Two things worth recording:
- **`_stats_tracker` on the sim env is a class-level default, not an `__init__` assignment.**
  `RLImmediateDecisionsSimulation` defines no `__init__`, and P1.4 forbids adding a parameter to
  `FleetSimulationBase.__init__`, so a class attribute is the way to give it a safe default
  without touching construction.
- **`ZoneTable` is built once per env and shared across episodes**, while the tracker is rebuilt
  every reset. The table is static data — `nodes.csv` plus a committed CSV — so §10's
  no-caching rule, which is about simulation state leaking between episodes, does not reach it.

**A mess of mine, cleaned up.** My scratchpad verification script crashed twice before reaching
its `shutil.rmtree` — first because it read `env._stats` before `reset()` created it, then
because it parsed the user-stats `start` column as a bare node when it is a position string like
`1169;-1;-1`. Each crash left a result directory behind (`…_env0_pid13776_ep1`,
`…_env0_pid13804_ep1`); both removed, and `example_depot_time_pool_irsonly_rs_42/` confirmed
still at md5 `53879ea7…`. Neither was a defect in the item, but the cleanup belonged in a
`finally` and did not start there. The position-string detail is now recorded in P2.7's
verification line, since the next person writing that recomputation will hit it.

Nothing failed. **Stopping here** — not starting P2.8.

## P2.7 — FOLLOW-UP 2026-10-10 18:25 — the tracker slot is per instance, verified

Ritun asked, before committing, whether the class-level default is only ever *shadowed* by an
instance attribute and never written on the class — because a class-level write would hand a
dead tracker to every later simulation built in the same process, including P1.4's driver, which
constructs `RLImmediateDecisionsSimulation` directly with no gym and no tracker. Nothing would
raise; the stale tracker would simply keep recording.

**Verified, not reasoned about. It is per instance.**

- `set_stats_tracker` does `self._stats_tracker = tracker` (`sim_env_rl.py:51`), which creates
  an instance attribute shadowing the class default.
- Measured on the class: before attaching, `_stats_tracker` is absent from the instance `__dict__`
  and reads `None` from the class; after attaching it is present in the instance `__dict__`, the
  instance sees its own tracker, and **the class attribute is still `None`**. A fresh instance in
  the same process reads `None` with a clean `__dict__`. Detaching leaves the class alone too.
- A grep over `src/` and `tests/` finds **no assignment to the class attribute anywhere**: the
  only writes are the two `self._stats_tracker = tracker` setters, and the only call sites are
  `gym_env.py:438-439`, both on instances (`op`, `self.sim`).

Four new tests pin it, in a class named for the concern —
`TestTheTrackerSlotIsPerInstanceNotPerClass`: attaching shadows rather than writes; a later
instance in the same process sees no tracker; detaching also leaves the class alone; and an
end-to-end version building **two real envs in one process**, asserting each sim points at its
own tracker, that the two trackers are distinct objects (§10 rebuilds per reset), that the class
slot is still `None` with two live simulations, and that a third simulation built afterwards
still starts clean.

**A weak test of mine, found while answering and fixed.**
`test_operator_defaults_to_no_stats_tracker` read

    self.assertIsNone(RLPoolingIRSOnly._stats_tracker
                      if hasattr(RLPoolingIRSOnly, "_stats_tracker") else None)

The operator sets the slot in `__init__`, so the class has no such attribute, the `hasattr`
guard was False, and the assertion was `assertIsNone(None)` — it would have passed no matter
what the code did. That is precisely the decoration §0 rules out. Replaced with an assertion of
the actual structure: the name is **absent** from `vars(RLPoolingIRSOnly)` and **present** in
`__init__`'s code names, so the operator's slot is per instance by construction rather than by
a vacuous check. The sim env's test now also asserts the class attribute genuinely exists before
asserting it is `None`.

Full suite after the additions: **320 tests pass**, 137.0 s, no failures and no skips (316
before; +4). No stray result directories. Tests only — no source file changed, so the P1.10
gate result from the DONE entry above still stands.

**Stopping here** — not starting P2.8.

---

## P2.8 — STARTED 2026-10-10 18:31
Files I will touch: src/rl_gym/observers.py, src/rl_gym/gym_env.py, src/rl_gym/policies.py,
src/rl_gym/spaces.py, src/rl_gym/tools/corpus_sweep.py, src/rl_gym/tools/reward_trace.py,
tests/test_rl_gym.py, tests/test_rl_gym_observers.py, tests/test_rl_gym_rolling_stats.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.7 committed as f1189dc, tree clean.

Approved before starting:
- **Two files P2.8's Files line omits**, both callers of the function whose signature changes,
  both created after §8's P2.8 text was written: `src/rl_gym/tools/reward_trace.py` (P2.0b) and
  `tests/test_rl_gym_rolling_stats.py` (P2.7). Without them the item does not compile.
- The layout **raises on a duplicate feature name** — P2.9 and P2.10 both add blocks, and a
  collision would leave one feature unreachable by name while the vector still had the right
  length.
- `src/rl_gym/README.md` is left for its post-Phase-2 revision (commit 74ee9c0), so its
  `greedy_action(obs, mask, k_max)` and `obs[K:2K]` lines go stale on purpose.

**Ritun's addition: `greedy_action` must also read `is_valid` by name and raise unless it
exactly equals the mask.** Two failures at once:
  1. It enforces trap 12 on **every gate run**, not just in the unit tests — mask and
     `is_valid` must come from one source, and now a drift stops the gate.
  2. It **refuses a `VecNormalize`'d observation** (P2.12). After normalization `is_valid` is no
     longer 0/1, and more importantly each `delta_cfv` slot is scaled by its **own** running
     mean and variance, so an argmin across slots would compare z-scores from different
     distributions rather than costs — plausible actions, silently wrong. The `is_valid` check
     is what catches that, since a normalized `is_valid` cannot be exactly 0/1.
  Test required: a normalized-looking `is_valid` raises.

## P2.8 — DONE 2026-10-10 18:41 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/observers.py` — `AbstractObserver.feature_spec()`; `output_length` derived from
  it; `observe_vector` raises when `observe()` disagrees with the spec; new
  `build_observation_layout`; both observers declare their specs; the padding docstring
  replaced with §5.1's.
- `src/rl_gym/gym_env.py` — publishes `observation_layout`, built from the observers' specs at
  construction; `obs_len` summed from the same observers tuple.
- `src/rl_gym/policies.py` — `greedy_action(obs, mask, layout)` and
  `greedy_choice(obs, mask, layout)`; `delta_cfv` and `is_valid` read by name; the hardcoded
  `(3K + 4,)` check gone; the `is_valid`-equals-mask enforcement added.
- `src/rl_gym/spaces.py` — the "k-th cheapest candidate" docstring replaced with D3's exact
  ordering language.
- `src/rl_gym/tools/corpus_sweep.py`, `src/rl_gym/tools/reward_trace.py`,
  `tests/test_rl_gym.py`, `tests/test_rl_gym_rolling_stats.py` — callers updated.
- `tests/test_rl_gym_observers.py` — callers updated; two new test classes, 18 tests.
- `docs/SDPDP_GYM_SPEC_v2.md` — the Files line, the derived `output_length`, the duplicate-name
  raise, and the `is_valid`/`VecNormalize` rule.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte** — all 7 gate tests `ok`, including
   `test_user_stats_matches_baseline_byte_for_byte`. Full suite **340 tests pass**, 142.4 s, no
   failures and no skips (320 before; +20).
2. **The layout's slices tile `[0, obs_len)` with no gap or overlap**, asserted two ways:
   consecutive slices meet exactly and the last ends at `obs_len`; and every index is covered
   exactly once. Also that the layout's names and order equal the concatenated declarations,
   that the Phase 1 positions are `is_valid` 0:8, `delta_cfv` 8:16, `offered_wait` 16:24,
   `idle_fraction` 27:28, and that each slice addresses the values `observe()` actually
   produced in a real vector.
3. **`check_env` through `MaskRespectingShim` passes with `base_seed` absent and set** — both
   tests `ok`.
4. Both tools re-run after the signature change: `corpus_sweep.py` on the reference day reports
   0 reconciliation failures, 0 unclassified, and `2024-06-20 vs P1.10: MATCHES`.

Ritun's addition, tested eight ways: an agreeing mask and `is_valid` are accepted for every
candidate count 0..K; a mask that disagrees raises and names trap 12; **a normalized
observation raises**, with the message naming `VecNormalize`; a wholly normalized vector raises
too; `0.999` is rejected, because the check is exact on purpose; a layout missing `delta_cfv`
or missing `is_valid` raises rather than guessing; and an observation too short to cover the
slices raises.

Also tested: a duplicate feature name raises and names the colliding feature; a non-positive
declared length raises; and an `observe()` that renames a feature raises from `observe_vector`,
naming `feature_spec`, rather than silently shifting every later slice.

VERIFY findings: **P2.8 carries no `VERIFY` markers.** Two findings of its own:
- **The Files line omitted two callers**, both created after §8's P2.8 text was written:
  `src/rl_gym/tools/reward_trace.py` (P2.0b) and `tests/test_rl_gym_rolling_stats.py` (P2.7).
  The item does not compile without them. Added, with the reason noted in the spec.
- **`tests/test_rl_gym_env.py:61` defines its own local `greedy_action(env, obs)`** — a
  different function with a different signature, unaffected by this change. Checked rather than
  assumed, since a global rename would have been wrong there.

One consequence worth stating plainly, because it is a deliberate loss of a check:
**removing the `(3K + 4,)` shape assertion means a trailing-truncated observation is no longer
rejected.** That is the point of the item — the layout's slices are the contract, so a vector
that covers them reads correctly and P2.9–P2.11 can widen it without touching any consumer. A
test pins the new behaviour explicitly (`greedy_action` gives the same answer on a vector with
the global block dropped), so the change is recorded as intended rather than discovered later.
What replaces it is narrower and more useful: the slices must be in range, the mask must match
the derived `K`, and `is_valid` must equal the mask.

**A test of mine that asserted the old contract.** `test_shape_mismatches_raise` required
`greedy_action(obs[:-1], ...)` to raise — true only while the total length was checked, which
this item removes. It failed, correctly. Split into three: a wrong-length mask raises, an
observation that does not cover the layout raises, and the total length is deliberately no
longer the contract.

`src/rl_gym/README.md` is now stale on two lines — it documents `greedy_action(obs, mask, k_max)`
and the `obs[K:2K]` slice. Left for the post-Phase-2 revision commit 74ee9c0 promises, as agreed.

Nothing failed. **Stopping here** — not starting P2.9.

---

## P2.9 — STARTED 2026-10-10 19:34
Files I will touch: src/rl_gym/corpus.py (new), src/rl_gym/observers.py,
src/rl_gym/day_rotation.py, src/rl_gym/offline/build_arrival_baseline.py,
src/rl_gym/gym_env.py, tests/test_rl_gym_observers.py, tests/test_rl_gym_env.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.8 committed as d0dc3a7, tree clean.

VERIFY confirmed before starting: the `PlanRequest` origin and destination attributes are
`prq.o_pos` / `prq.d_pos` (`PlanRequest.py:55,59`), node at element `[0]`, and `prq.nr_pax`
(line 47). Both default to `rq.o_pos` / `rq.d_pos` because `build_assignment_context` passes no
`pickup_pos`/`dropoff_pos`, so they are the raw request nodes. No boarding-point or walking keys
are configured, despite the control function being named `distance_and_user_times_with_walk`.

**Ritun's coordinate-scaling instruction, measured:** scaling by `return_network_bounding_box()`
would put **13 of 4,084 nodes outside [−1, 1]** in latitude, reaching −1.0106 and +1.0222,
because P2.1 showed the reprojected UTM corners fall *inside* the node latitude hull. Scaling by
`nodes.csv`'s own min/max puts the extremes exactly at ±1. §5.2 already specifies the node hull,
so this reinforces the spec; the test Ritun asked for pins it.

Approved before starting:
- **`src/rl_gym/corpus.py`**, a shared runtime module, because `offline/__init__.py` forbids
  `src/rl_gym/` importing from `offline/` and the alternative is two definitions of
  `corpus_hash` that agree today and drift later — the exact failure the manifest exists to
  prevent. The offline builder imports it, so the dependency still runs one way.
- The observer gets P2.7's tracker through an explicit `set_stats_tracker`, called from
  `reset()`, rather than reaching into `fleetpy_module._stats_tracker`.
- **The P1.10 gate now depends on corpus integrity** (trap 16): the manifest check runs at
  construction unconditionally, so a corpus edit breaks the byte gate even though the gate reads
  `thursday/`. The raise names the offending files so the message explains itself.

Ritun's two conditions on `corpus.py`:
1. After the builder imports from it, `build_arrival_baseline --check` must pass and the
   committed hashes must be unchanged. Recorded here for the comparison:
   `corpus_hash   6b232cf105d05ad3ccc6c9121e845dace88e406471e3bbd04286edc5dabb85a3`
   `baseline_hash 5638cb266b54615492c85cb52de1be49faefde16cfe55e532f623fe5913622e1`
2. **The same single-definition argument applies to listing training days.** There are three
   copies of the `*.csv` listing today — `day_rotation.py:45`, `build_arrival_baseline.py:81`
   and `corpus_sweep.py:94` — so D10's rotation, the manifest and the corpus check can disagree
   about what a training day is. `day_rotation.training_days()` will delegate to `corpus.py`,
   and `day_rotation.py` joins the Files line.

## P2.9 — DONE 2026-10-10 19:49 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/corpus.py` — **new.** The single definitions: `training_day_files`,
  `file_sha256`, `corpus_file_hashes`, `corpus_hash`, `load_manifest`, `verify_corpus`.
- `src/rl_gym/day_rotation.py` — `training_days` now delegates to `corpus.py`.
- `src/rl_gym/offline/build_arrival_baseline.py` — imports the four shared functions instead of
  defining its own.
- `src/rl_gym/observers.py` — **new** `NodeCoordinates` and `RequestObserver` (24 features).
- `src/rl_gym/gym_env.py` — `corpus_dir` config key; the manifest load and corpus check at
  construction; the request observer built and wired; the observation concatenated from the
  observers tuple so the new block is picked up; `_zones` initialised before the observers need
  it.
- `tests/test_rl_gym_observers.py` — `TestNodeCoordinateScaling` (6) and `TestRequestObserver`
  (11).
- `tests/test_rl_gym_env.py` — `TestCorpusCheckAtConstruction` (7) and
  `TestRequestBlockInTheEnv` (9); the two existing shape assertions updated to 52.
- `docs/SDPDP_GYM_SPEC_v2.md` — the Files line and `corpus.py`'s rationale, the bbox rule with
  the measurement, the injected-dependency paragraph, and the gate-coupling note.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte, with the block present** — md5
   `53879ea79cf211d700f670dee1173dd5`. Full suite **373 tests pass**, 145.9 s, no failures and
   no skips (340 before; +33).
2. **Observation length 28 → 52**, the request block contributing exactly 24, the layout still
   tiling `[0, 52)` with no gap or overlap, and the block order candidate → request → global
   (§5.2).
3. **Every request feature at 10 random decisions, against an independent hand computation:
   0 mismatches** across 10 decisions × 17 checks — the four coordinates recomputed from
   `nodes.csv` with the hull applied by hand, `n_pax` from the `PlanRequest`, both one-hots, and
   all six zone counts recomputed from `1_user-stats.csv` through P2.5's zone sets.
4. **Ritun's scaling test: all 4,084 nodes land within [−1, 1]**, and the extremes sit exactly
   at ±1. The counter-example is pinned too: scaling by `return_network_bounding_box()` puts
   **13** nodes outside, at −1.0106 and +1.0222, so a switch to the helper fails a test rather
   than drifting.
5. **The corpus check**, each against a temporary copy so the committed corpus is never touched:
   an untouched copy constructs; **removing** a file raises and names it; **editing** one byte of
   a file raises and names it; **adding** a day raises and names it; a missing directory raises;
   the message contains both the consequence ("invalid") and the fix
   ("build_arrival_baseline"); and **a stray `.DS_Store` plus a `notes.txt` leave construction
   working** — §2.9's `*.csv`-only rule, the test P2.2 promised.
6. An unknown weekday or month raises at `set_episode_day`, i.e. at reset, over seven cases
   including `None` (what a non-ISO filename yields), a lowercase `"thu"`, and month 0.
   `observe` raises if either per-episode dependency is missing, and the request observer is
   re-pointed at the current episode's tracker on every reset.
7. `check_env` through `MaskRespectingShim` passes with `base_seed` absent and set (both in the
   suite).

**Ritun's condition 1 — the refactor moves neither hash.** After the builder started importing
from `corpus.py`:
- `build_arrival_baseline --check` passes: "the committed baseline and manifest match a fresh
  build, and agree with each other".
- `corpus_hash` **6b232cf105d05ad3ccc6c9121e845dace88e406471e3bbd04286edc5dabb85a3** — identical
  to the value recorded in the STARTED entry, to the committed manifest, and to a fresh
  recomputation through `corpus.py`.
- `baseline_hash` **5638cb266b54615492c85cb52de1be49faefde16cfe55e532f623fe5913622e1** — the
  same three ways.
- `git status -- data/rl_gym/` is empty: `--check` wrote nothing.

**Ritun's condition 2 — one definition of a training day.** There were three `*.csv` listings
(`day_rotation.py:45`, `build_arrival_baseline.py:81`, `corpus_sweep.py:94`), so D10's rotation,
the manifest and the corpus check could have disagreed about what a training day is.
`day_rotation.training_days` and the builder now both call `corpus.training_day_files`, and a
test asserts the two return the same 101 days. `corpus_sweep.py:94` is deliberately left alone:
it enumerates **two** directories as `(day_dir, day)` pairs including `corpus_eval/`, which is a
different question from "what are the training days", and folding it in would have meant giving
the shared function a second shape for one caller.

VERIFY findings:
- **The `PlanRequest` origin and destination attributes: matched the spec** — `prq.o_pos` and
  `prq.d_pos` (`PlanRequest.py:55,59`), node at element `[0]`, and `prq.nr_pax` at line 47. Both
  default to `rq.o_pos`/`rq.d_pos` because `build_assignment_context` passes no
  `pickup_pos`/`dropoff_pos`, so they are the raw request nodes. **No boarding-point or walking
  keys are configured**, despite the control function being named
  `distance_and_user_times_with_walk` — checked, because the name invites the opposite
  conclusion.
- **The bbox source: DIFFERED from what a reader might assume**, and Ritun's instruction is the
  correct one. §5.2 already said "the min/max over all nodes", but P2.1's verification figures
  come from `return_network_bounding_box()`, and using that helper here would put 13 nodes
  outside [−1, 1]. Both the rule and the measurement are now in §8 P2.9 so the two cannot be
  conflated again.

Two mistakes of mine, both caught by their own tests:
- **An initialisation-order bug.** `_zones` was set in the "live episode state" block, *after*
  the observers that ask for it at construction, so the first `SDPDPAssignmentEnv(...)` raised
  `AttributeError: no attribute '_zones'`. Moved above the observers, with a comment saying why
  the position matters.
- **A test helper that skipped the case it was testing.** My
  `test_an_unknown_weekday_or_month_raises_at_set_episode_day` went through a helper that only
  calls `set_episode_day` when the weekday is not `None` — so the `(None, 6)` case never called
  it and the assertion failed. Rewritten to call `set_episode_day` directly over seven cases.
  `None` is precisely the case that most needs covering, since it is what P2.3's
  `parse_day_stem` returns for a non-ISO filename.

Also hit and fixed: my new env test called `greedy_action` and got
`tests/test_rl_gym_env.py`'s **local** `greedy_action(env, obs)` helper rather than the policy
function — the name collision flagged in P2.8. Now imported as `policy_greedy_action`, with a
comment at the call site.

Nothing failed. **Stopping here** — not starting P2.10.

---

## P2.10 — STARTED 2026-10-10 20:21
Files I will touch: src/rl_gym/observers.py, src/rl_gym/gym_env.py,
tests/test_rl_gym_observers.py, tests/test_rl_gym_env.py, docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PROGRESS.md

Resume state: P2.9 committed as 29ec24b, tree clean. `K` stays 8.

Measured before starting, so the "after" figure has a same-tree baseline: the gate driver on
this tree runs **436 steps in 38.2 / 38.5 s → 11.48 and 11.32 steps/s** (median 11.40), against
P1.10's 11.47. P2.7's tracker and P2.9's request block cost nothing measurable.

Confirmed before starting (the two load-bearing facts of §5.2 exception b):
- **`travel_time_infos` is the only cache the observer's calls can write.**
  `NetworkBasicWithStore` declares exactly one store (`:72`) with two writers:
  `_add_to_database` (`:151`), which writes **only if the key is absent** so a query can never
  overwrite an entry, and `add_travel_infos_to_database` (`:125`) for externally computed
  multiprocessing results, which nothing on the observer's path calls. On the base class both
  hooks are `pass` (`NetworkBasic.py:976,979`) and every routing entry point funnels writes
  through `_add_to_database` (`:514,559,619`), so the one override covers `1to1`, `1toX`,
  `Xto1` and the `best_route` family. The observer's only routing call is
  `return_travel_costs_1to1` — directly for `added_distance`, and as the **sole** routing call
  inside the re-timing (`VehiclePlan.py:860`); `return_position_coordinates`,
  `get_section_overhead` and `test_and_get_trivial_route_tt_and_dis` are pure reads.
- **A correction that changes how the restore must be written:**
  `_reset_internal_attributes_after_travel_time_update` **rebinds** `travel_time_infos` to a
  fresh dict (`:123`) rather than clearing it, and `load_tt_file` calls it at every operator
  travel-time file load — observed at sim_times 32400, 43200, 57600, 64800 in a full episode.
  So the restore reads `routing_engine.travel_time_infos` through the attribute each time and
  never holds the dict object. My own first measurement held a reference, went stale and
  reported nonsense; it fails invisibly.
- **Two mutations the restore cannot undo, both inert.** Every Dijkstra writes scratch fields on
  `Node` objects (`prev`, `next`, `cost`, `settled`, `cost_index`) and advances
  `nw.current_dijkstra_number`. Each `Router` takes `current_dijkstra_number + 1` as its
  generation (`Router.py:62`) and the counter is initialised to 1 at construction
  (`NetworkBasic.py:191`) and never reset, so no run can read an earlier run's leftovers as its
  own, and the only number that could collide with the node defaults (`settled = 1`,
  `cost_index = -1`) is 1, which no run ever gets.
- **No random draw on the observation path.** The only RNG in the routing stack is the
  stochastic travel-time redraw, which fires exclusively from `update_network`
  (`NetworkBasic.py:291` → `_draw_stochastic_tt_new`, `np.random.lognormal` at `:367,372`). The
  observer never calls `update_network`, `load_tt_file`, `reset_network`,
  `assign_route_to_network` or `move_along_route`. `Router` has no RNG, `VehiclePlan.py` has
  none, and `src/rl_gym/` draws only in `gym_env` (episode seed) and `day_rotation` (D10's
  permutation), both outside the observation path.

Projected before starting, by enumerating the legs the observer would route and checking each
against the live cache read-only (routing nothing): 7,956 queries per episode, 18.2 per
decision, of which 191 trivial, **7,765 already cached by the simulation and 0 genuine new
Dijkstras**. The reason is structural: `insertion_with_heuristics` re-times every candidate plan
it returns, so every leg of plan `k` is cached by construction, and at 0.72 pre-insertion stops
per candidate the pre-insertion legs are a near-subset of what insertion already explored. For
scale, the episode already runs 22,465 genuine Dijkstras itself, 27.6 s of its 38 s. So the
restore is expected to have nothing to delete on the reference day, and it stays in regardless.

Approved before starting:
- The remedy (a private observer-side memo and a read-through proxy engine) is **out of P2.10**.
  If the measurement contradicts the projection, report and stop; do not implement it.
- `position_encoding` defaults to `"latlon"`; `"relative"` is implemented and tested but unused.
- **Ritun's addition to the verification:** after implementing, also run the greedy driver on
  **2024-10-09** (`corpus_eval`, fixed-day mode) and report steps per second, the number of new
  route computations the observer triggers, and the number of cache entries the restore deletes,
  alongside the reference-day figures. If either count is non-zero there, report how often and
  **stop before proposing any remedy**.

## P2.10 — DONE 2026-10-10 21:05 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/observers.py` — `CandidateObserver` extended from 3 to **12 features per slot**
  (§5.2's 4–12); new module-level `operator_plan_request`, `quoted_waiting_time` (moved here
  from `gym_env`), `quoted_pickup_time`, `route_distance` and `unit_vector`; new
  `_cache_keys` / `_restore_cache` / `_retimed_copy` / `_scaled_position` / `_pending_rids`;
  a `diagnostics` counter dict; `FEATURE_NAMES` as the vector order; module docstring now
  carries the two rules (trap 14 and no-RNG).
- `src/rl_gym/gym_env.py` — config keys `wait_normalizer_s` and `position_encoding`;
  `NodeCoordinates` hoisted to a local and shared by the candidate and request blocks;
  `_make_quoted_wait_fn` now delegates to `observers.quoted_waiting_time` so the quote has one
  definition.
- `tests/test_rl_gym_observers.py` — the stub harness rebuilt (`StubStop`, `StubPlan` with a
  copy/re-time record, `StubOffer`, `StubRider`, `StubLeg`, `StubCoords`, `StubNetwork` with
  `NetworkBasicWithStore`'s write-if-absent cache semantics, one `StubOperator` that both
  observers can read, integer vids as the real operator uses); `TestCandidateBlock` (29) and
  `TestCandidateBlockLeavesSimulationStateAlone` (11).
- `tests/test_rl_gym_env.py` — `OBS_LEN` / `CANDIDATE_FEATURES` constants replacing the
  hardcoded 52; `TestCandidateBlockInTheEnv` (8), which checks the cache and plan-integrity
  rules against the **real** `VehiclePlan`, `PlanStop` and `NetworkBasicWithStore` over 15
  consecutive decisions.
- `docs/SDPDP_GYM_SPEC_v2.md` — §5.2 exception (b) gains the four cache findings; the pending
  rider, `remaining_stops` and `rel_pos` VERIFY answers; the corrected `lateness_pre` sign
  expectation; §8's P2.10 gains the length, the single quote definition, the skip-when-no-pending
  note, and a rewritten verification list (see the two corrections below).
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte** — all 7 gate tests `ok`, including
   `test_user_stats_matches_baseline_byte_for_byte`. Full suite **426 tests pass**, 171.8 s, no
   failures and no skips (373 before; +53).
2. **The routing cache, both days — nothing to restore, because nothing is added.**

   | | reference day | 2024-10-09 |
   |---|---|---|
   | observer `1to1` queries | 6,946 | 7,845 |
   | **new route computations** | **0** | **0** |
   | **cache entries deleted by the restore** | **0** | **0** |
   | steps | 436 | 512 |

   So **Ritun's stop condition did not trigger**: both counts are zero on 2024-10-09 as well as
   on the reference day. The reason is structural, confirmed rather than assumed:
   `insertion_with_heuristics` re-times every candidate plan it returns, so every leg of plan `k`
   is already cached at that decision, and the pre-insertion legs are a near-subset of what
   insertion explored. The restore stays in regardless — it costs 38 µs per decision, and "no
   entries today" is not "no entries ever".
3. **The two rules, on the real objects.** Over 15 consecutive decisions per test:
   `routing_engine.travel_time_infos` holds exactly the same keys before and after every
   observation, and every `veh_plans[vid]` keeps its stops, boarding/alighting lists, `pax_info`
   and `utility` — §5.2's exception (a) never fired, as predicted, because insertion has already
   made that same call for every candidate vehicle at the same decision.
4. **`offered_wait` is bit-identical to Phase 1's formula** with `wait_normalizer_s` absent:
   exact `float32` equality on **1,982/1,982** candidate slots on the reference day and
   **2,151/2,151** on 2024-10-09, 0 mismatches — and the gate agrees.
5. **Hand computation of features 9, 10 and 12: 0 mismatches.** 10 decisions × 3 features on the
   reference day (one pending rider each) and 10 decisions × 3 on 2024-10-09 **with two pending
   riders**, recomputed independently from the stored plan's boarding rids, a separately re-timed
   copy, `prq.offer` and plan `k`'s `pax_info`.
6. **`directionality`** matches `filter_directionality`'s formula on constructed cases: parallel
   +1, opposed −1, perpendicular 0, a hand dot product 0.6, an idle vehicle 0, and a vehicle
   whose route ends at its own position 0.
7. **Distribution over the reference day, valid slots only** (1,982 slots, scaled values):

   | feature | min | median | p95 | max | exactly 0 |
   |---|---|---|---|---|---|
   | `free_seats` | +0.333 | +0.833 | +1.000 | +1.000 | 0.0% |
   | `remaining_stops` | 0 | +1 | +2 | +3 | 39.6% |
   | `directionality` | −1.000 | 0.000 | +0.959 | +1.000 | 41.4% |
   | `lateness_pre` | −0.360 | 0.000 | 0.000 | +0.322 | 91.9% |
   | `lateness_post` | −0.360 | 0.000 | 0.000 | +0.801 | 91.8% |
   | `added_distance` (km) | −2.956 | +10.482 | +22.816 | +33.039 | 0.2% |
   | `added_pickup_delay` | 0.000 | 0.000 | 0.000 | +0.791 | 99.4% |

   `free_seats` never reaches 0, so no candidate vehicle is ever full. `added_distance` is large
   because `pre` is 0 for an idle vehicle, making "added" the whole trip; 3 of its 1,979 non-zero
   slots are negative, so §5.2's merge case is real and rare.
8. **Throughput — and the measurement had to be redesigned, see the corrections below.**
   Interleaved A/B in one process, Phase-1-sized block against P2.10's: **9.66 → 9.57 steps/s,
   a 0.8% cost.** The profiler agrees: the whole observation is **0.16 s of a 40 s episode
   (0.4%)**, of which `CandidateObserver` is 0.13 s (0.30 ms per decision), the cache snapshot
   38 µs per decision, and its 6,946 routing calls 1.2 µs each. `reset()` is unchanged — median
   **0.50 s** warm, 1.21 s cold, against §10's ~0.46 s. 2024-10-09 ran 512 steps at 10.81
   steps/s under instrumentation.
9. **Both new guards fail when removed**, checked by breaking them deliberately and reverting:
   moving the restore out of its `finally` fails
   `test_the_restore_runs_even_when_a_feature_raises`; holding the cache dict instead of reading
   the attribute fails `test_the_cache_is_read_through_the_attribute_not_held`. A third test
   (`test_without_the_restore_the_cache_would_be_polluted`) pins that the observer really does
   write to the cache, so the restore tests cannot pass vacuously.

VERIFY findings:
- **`travel_time_infos` is the only cache the observer's calls can write: matched** what Ritun
  and I both read. Two writers only, `_add_to_database` (write-if-absent, so `after − before` is
  exactly the added set) and `add_travel_infos_to_database` (multiprocessing results,
  unreachable here); `NetworkBasic`'s hooks are both `pass`; every routing entry point funnels
  through `_add_to_database`.
- **`rel_pos` is the fraction already travelled: matched the spec**
  (`return_position_coordinates` forms `rel * c_dest + (1 − rel) * c_origin`,
  `NetworkBasic.py:410`; `get_section_overhead` documents it as the already-travelled share).
- **A rider whose boarding is in progress: resolved, and it is onboard rather than pending.**
  `veh_obj.pax` gains the rider when the boarding leg **starts** (`Vehicles.py:254`), which is
  why `get_nr_pax_without_currently_boarding` exists. My run-time probe for the divergence found
  0 cases, so it is not observable within a decision epoch here; the source is the evidence.
- **The stop currently being served still counts in `remaining_stops`: resolved, it counts.**
  84 of 1,982 candidate slots had a first stop already started (85 locked) and
  `len(list_plan_stops)` includes it, so a vehicle mid-boarding reads 1 rather than 0.
- **The quoted pickup is not overwritten after acceptance: matched** P2.7's finding —
  `prq.offer.offered_waiting_time`, set once by `_create_user_offer`; 0 pending riders lacked a
  quote across both days.
- **`update_tt_and_check_plan`'s signature and copy behaviour: matched.** Its only routing call
  is `return_travel_costs_1to1` (`VehiclePlan.py:860`); `keep_feasible` and `init_plan_state`
  stay at their defaults so neither `set_infeasible_locked` nor the `pax_info` carry-over branch
  runs; `VehiclePlan.copy()` copies every `PlanStop` (`:578`); `pax_info` is rebound to `{}` and
  repopulated with fresh lists before anything appends, so the shallow `pax_info.copy()` leaks
  nothing. §5.2 exception (a) is confirmed at `PlanStop.copy()` (`:324`, shallow
  `boarding_dict.copy()`) and `:897` (`boarding_dict[-1].remove(rid)`), and never fired.
- **`free_seats` over `veh_obj.pax`: matched** — `rq.nr_pax` is on the traveler
  (`TravelerModels.py:98`), and `max_parcels` is a separate capacity with no parcels in this
  scenario.

Two corrections to the spec, both found by the verification failing to be runnable as written:

- **§8's P2.10 asked for "10 decisions where some candidate has two or more pending riders". No
  such candidate exists on the reference day** — the maximum there is **1**, over 1,982 candidate
  slots in 436 decisions. The requirement is not satisfiable on the day the item names, which is
  why Ritun's 2024-10-09 addition mattered beyond the cache question: that day has 23 candidate
  slots with 2 pending riders across 22 decisions, and the hand computation ran there. Both §5.2
  and §8 now record the limit and where to go for a multi-rider candidate.
- **An absolute steps/second comparison against P1.10's 11.47 measures the machine, not the
  code.** The pre-P2.10 tree measured **11.40** steps/s early in this session and **9.66** two
  hours later, unchanged, at a load average of 2.84. Had I reported the naive before/after I
  would have claimed a 16% regression that the profiler puts at 0.4%. §8's P2.10 now specifies
  the interleaved A/B instead, with the figures.

One deliberate deviation from §5.2, stated because it is a change in when work happens: **the
re-timed copy is skipped when a candidate vehicle has no pending rider.** §5.2 says "one
re-timed copy per candidate vehicle per decision"; features 9, 10 and 12 are 0.0 in that case
anyway, so the copy would be computed and discarded. 168 of 436 decisions re-time anything at
all. No feature value changes, and a test pins both the skip and the one-copy-when-needed rule.

Nothing failed. **Stopping here** — not starting P2.11.

---

## P2.11 — STARTED 2026-10-10 21:40
Files I will touch: src/rl_gym/observers.py, src/rl_gym/gym_env.py, src/rl_gym/corpus.py,
src/rl_gym/offline/build_arrival_baseline.py, tests/test_rl_gym_observers.py,
tests/test_rl_gym_env.py, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.10 committed, tree clean. `K` stays 8. Observation length 124 → **139**.

VERIFY confirmed before starting, all four against the source:
- **The `op_act_fs_file` path and formula: matched §5.2 exactly.**
  `dir_names[G_DIR_FCTRL]/elastic_fleet_size/<file>` (`TimeBasedFS.py:51`) and
  `min(max(int(np.round(share × nr_vehicles)), 0), nr_vehicles)` (`:98`) over the column
  `share_active_fleet_size`. It reproduces §8's expected steps: 0.7 × 12 = 8.4 → **8** at 07:00,
  0.9 × 12 = 10.8 → **11** at 08:00, 1.0 → **12** at 10:00, 0.9 → **11** at 17:00. The rounding
  is why the feature is not simply the share (8/12 = 0.667), which is why `nr_vehicles` is needed
  at all — taken from `fleetpy_module.nr_vehicles`, the identical attribute `TimeBasedFS`
  multiplies by, rather than parsed out of `op_fleet_composition`.
  `_read_active_vehicle_file` also drops rows before `start_time`, which changes nothing here
  because the file's first row is exactly `start_time`.
- **The committed baseline's `sd` is pooled across months**, as P2.6 defines it: exactly one
  distinct value per `(t_seconds, window_s)` over all ten months. The lookup may therefore take
  `sd` from the episode's own month row.
- **The grid is 747 minutes × 10 months × 2 windows = 14,940 rows**, `t_seconds` 25200–69960,
  and October's mean is the highest at `W = 30` (22.45 against 16.8–19.8) — consistent with
  P2.6's verification.
- **P2.7's API gives what the block needs**: `count(kind, window_s)` fleet-wide with `cells`
  omitted, and `wait_gap_mean(window_s)` returning seconds or `None`.

Approved before starting — all three guards, plus:
- **Guard 2 brings two files into the item.** `baseline_hash`, `canonical_baseline_text`,
  `FLOAT_FMT`, `BASELINE_COLUMNS` and `read_baseline` move from
  `offline/build_arrival_baseline.py` to `src/rl_gym/corpus.py`, because `src/rl_gym/` must not
  import from `offline/`; the builder imports them back. Ritun's condition, as in P2.9: the
  committed `corpus_hash` and `baseline_hash` must be **unchanged** and
  `build_arrival_baseline --check` must still pass. Recorded here for the comparison:
  `corpus_hash   6b232cf105d05ad3ccc6c9121e845dace88e406471e3bbd04286edc5dabb85a3`
  `baseline_hash 5638cb266b54615492c85cb52de1be49faefde16cfe55e532f623fe5913622e1`
- **Guard 1:** the observer validates its windows and the scenario's `start_time`/`end_time`
  against the manifest at construction, so a scenario off the baseline's grid fails there rather
  than as a `KeyError` 40 s into an episode.
- **Guard 3:** an unknown month raises at `reset()`, as P2.9's `set_episode_day` does.
- **Record the minute-alignment count in §5.2.** §5.2 calls the online and offline windows the
  "identical definition", which is exactly true only when `sim_time` is minute-aligned; otherwise
  observed `[sim_time − W, sim_time)` and expected `[t − W, t)` are offset by up to 59 s. Every
  `rq_time` in both days checked is minute-aligned, so the flooring should be a no-op. Measure
  the count of decisions with `sim_time % 60 ≠ 0`, record it, change no behaviour either way.

## P2.11 — DONE 2026-10-10 22:30 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/observers.py` — `GlobalStateObserver` extended from 4 to **19 features**; new
  `ArrivalBaseline` (P2.6's table, the `z` formula, `floor_minute`, `check_scenario`) and
  `ActiveFleetSchedule` (`share_at`, `active_fraction`) loaders beside `NodeCoordinates`; both
  are **required** constructor arguments of the observer, with `set_stats_tracker` and
  `set_episode_month` as the per-episode injection.
- `src/rl_gym/corpus.py` — `BASELINE_COLUMNS`, `FLOAT_FMT`, `DEFAULT_BASELINE`,
  `canonical_baseline_text`, `baseline_hash`, `read_baseline` moved in from the offline builder,
  plus new `verify_baseline`.
- `src/rl_gym/offline/build_arrival_baseline.py` — imports those six back instead of defining
  them; its now-unused `hashlib` import removed. No behaviour change.
- `src/rl_gym/gym_env.py` — builds the baseline and the schedule at construction (the baseline
  verifying its hash and checking the scenario's grid as it loads); new `_active_fleet_path`
  resolving `op_act_fs_file` through `get_directory_dict` the way `TimeBasedFS.add_init` does;
  injects the tracker and the month into the global observer in `reset()`.
- `tests/test_rl_gym_observers.py` — `write_baseline` / `write_active_fleet` /
  `global_observer` / `wide_global_observer` factories that build the **real** loaders over temp
  artifacts rather than stub doubles; the tracker stubs gained `count` and `wait_gap_mean`;
  `TestArrivalBaseline` (14), `TestActiveFleetSchedule` (9), `TestGlobalBlock` (18).
- `tests/test_rl_gym_env.py` — `GLOBAL_BLOCK` constant and `OBS_LEN` now 139;
  `TestGlobalBlockInTheEnv` (10).
- `docs/SDPDP_GYM_SPEC_v2.md` — the `active_*` and pooled-`sd` VERIFY answers, the two new
  guards and the injection rule in §5.2; the minute-alignment measurement under §5.2 Windows;
  §8's P2.11 Files line, the `corpus.py` move and its proof; trap 16 extended to the baseline.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte** — all 7 gate tests `ok`. Full suite **477 tests pass**,
   169.8 s, no failures and no skips (426 before; +51).
2. **Observation length 124 → 139**, the global block contributing exactly 19, the layout still
   tiling `[0, 139)` with no gap or overlap, block order candidate → request → global, and
   `active_60` last.
3. **Every one of the 15 new features hand-computed at 10 decisions: 0 mismatches.** The
   recomputation is independent of P2.7's tracker: arrival counts come from the demand file's
   kept rows (both `load_demand_file` filters), declines and cancellations from a separate spy on
   the exit callback, the wait gap from the pickup callback and `prq.offer`, `expected` and `sd`
   straight out of `arrival_baseline.csv` with pandas, and `active_*` from
   `example_active_fleetsize.csv` with the formula applied by hand.
4. **`active_now` × 12 over the reference day: 8 → 11 → 12 → 11**, at the first decision after
   each schedule change (07:01, 08:01, 10:00, 17:00) — §8's expected figures. `active_30` and
   `active_60` lead by 30 and 60 min, checked both in a unit test and against the committed file
   at 25200/28800/36000/61200/69999.
5. **Minute alignment: 0 of 436 decisions** have `sim_time % 60 ≠ 0`, so the baseline's flooring
   is a no-op and §5.2's "identical definition" of the online and offline windows is exactly
   true here. Recorded in §5.2 with the structural reason; a test keeps the count at 0.
6. **Distribution of the 15 new features over the reference day** (436 decisions):

   | feature | min | median | p95 | max | exactly 0 |
   |---|---|---|---|---|---|
   | `arrivals_30` | 0 | 19 | 26 | 30 | 0.5% |
   | `arrivals_60` | 0 | 39 | 48 | 51 | 0.5% |
   | `arrivals_expected_30` | 0.44 | 21.50 | 26.78 | 28.11 | 0% |
   | `arrivals_expected_60` | 0.44 | 42.72 | 51.22 | 54.44 | 0% |
   | `arrivals_z_30` | −3.63 | −0.53 | +0.97 | +1.72 | 0% |
   | `arrivals_z_60` | −2.68 | −0.64 | +0.58 | +0.89 | 0% |
   | `declines_30` / `_60` | 0 / 0 | 4 / 9 | 10 / 17 | 15 / 20 | 2.8% |
   | `cancels_30` / `_60` | 0 / 0 | 1 / 2 | 4 / 5 | 5 / 5 | 38.5% / 17.4% |
   | `wait_gap_30` | −0.099 | −0.022 | +0.058 | +0.136 | 0.7% |
   | `wait_gap_60` | −0.087 | −0.025 | +0.047 | +0.097 | 0.7% |
   | `active_now` | 0.667 | 1.000 | 1.000 | 1.000 | 0% |
   | `active_60` | 0.917 | 1.000 | 1.000 | 1.000 | 0% |

   Worth noting, not a defect: **`arrivals_z` runs negative on this day** (median −0.53 at
   W = 30). 2024-06-20 is an evaluation day with 445 requests, and the baseline is built from
   **training** days only (§8 P2.6), June's averaging 19.75 arrivals per 30 min against this
   day's median 19. A single day sitting half an SD below its month's training mean is ordinary;
   the negative median is the anomaly feature working, not misreading.
7. **Guard 1**, four ways: a window the baseline has no rows for raises and names it; a scenario
   starting before or ending after the grid raises and names the covered minutes; the reference
   window is accepted; and an observer subclass declaring a 7200 s window fails at construction.
8. **Guard 2**, five ways: an edited baseline row makes construction raise, naming
   `baseline_hash` and trap 16; a manifest without `baseline_hash` raises; a missing baseline
   names the build command; the committed pair loads cleanly through the runtime path; and the
   end-to-end env test corrupts a copy of the real baseline and gets the raise with the rebuild
   command in it.
9. **Guard 3**: an unknown month raises at `set_episode_month` over four cases including `None`;
   `observe` raises without a tracker and without a month; and the env re-injects both on every
   reset (asserted by identity, so a stale tracker from the previous episode fails).
10. **Throughput: no measurable cost.** Interleaved A/B in one process, 4-feature global block
    against 19: **10.98 → 10.99 steps/s, −0.0%**. Measured this way for the reason P2.10
    established — an absolute figure compared across sessions measures the machine.

**Ritun's condition on the `corpus.py` move — neither hash moved.**
- `build_arrival_baseline --check`: "the committed baseline and manifest match a fresh build,
  and agree with each other".
- `corpus_hash` **6b232cf105d05ad3ccc6c9121e845dace88e406471e3bbd04286edc5dabb85a3** and
  `baseline_hash` **5638cb266b54615492c85cb52de1be49faefde16cfe55e532f623fe5913622e1** — each
  identical three ways: the value recorded in the STARTED entry, the committed manifest, and a
  fresh recomputation through `corpus.py`.
- `git status -- data/` is empty: nothing under `data/` changed.

VERIFY findings:
- **The `op_act_fs_file` path and formula: matched the spec exactly**, including the figures §8
  expects. Recorded in §5.2 with the note that the rounding is why the feature is not the share,
  and that `nr_vehicles` comes from `fleetpy_module.nr_vehicles`.
- **The committed baseline's `sd` is pooled across months: matched P2.6's definition** — one
  distinct value per `(t_seconds, window_s)` over all ten months. A test asserts it against the
  real artifact, because the lookup is keyed by `(t, window)` and would silently take one
  month's value if that ever stopped being true.
- **The baseline's grid: matched** — 14,940 rows, 747 minutes, 25200–69960, ten months, both
  windows, `sd_floor` 1.0 and `minute_s` 60 read from the manifest rather than literals.
- **P2.7's query API: matched** — `count(kind, window_s)` fleet-wide with `cells` omitted (a test
  asserts the global block never passes `cells`, which is the request block's job) and
  `wait_gap_mean` returning seconds or `None`.

One mistake of mine, caught immediately by a guard P2.8 added: **my first `observe` emitted
`arrivals_expected_30, arrivals_z_30, arrivals_expected_60, arrivals_z_60` while `feature_spec`
declares both `expected`s then both `z`s.** `observe_vector` raised on the very first run and
named both lists. Without P2.8's check the vector would have been built in the emission order
while every consumer read it in the declared order — two features silently swapped, which no
byte gate would catch. Fixed by computing the pair per window and emitting in declared order,
with a comment saying why.

A second mistake, in a test of mine rather than the code: `test_z_uses_the_sd_floor` asserted the
fixture's `sd` was below the floor, but the fixture writes `sd = 0.25 × month` and the lookup is
keyed by `(t, window)`, so the last month written (10) wins at 2.5 — above the floor. The test
failed, correctly. Rewritten with explicit rows that exercise **both** sides of
`max(sd, sd_floor)`: sd 0.25 with the floor applying, and sd 4.0 with the real sd applying.

**§5.2 is now complete**: 96 candidate + 24 request + 19 global = 139 at `K = 8`.

Nothing failed. **Stopping here** — not starting P2.12.

---

## P2.12 — STARTED 2026-10-10 22:55
Files I will touch: train_sdpdp.py, src/rl_gym/gym_env.py, tests/test_rl_gym_env.py,
tests/test_rl_gym_train.py (new), docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.11 committed, tree clean. Observation length 139.

VERIFY confirmed before starting, against the installed sb3 2.9.0 / sb3_contrib 2.9.0 /
torch 2.10.0 / gymnasium 1.3.0 / numpy 2.2.6:
- **`VecNormalize(venv, training=True, norm_obs=True, norm_reward=True, clip_obs=10.0,
  clip_reward=10.0, gamma=0.99, epsilon=1e-8, norm_obs_keys=None)`.** `gamma` **defaults to
  0.99**, exactly the trap §5.3 warns about: left alone it would normalise rewards against a
  ~100-step horizon while PPO discounts over ~1000. It must come from the same config value PPO
  reads.
- **`VecNormalize.save(path)` and `VecNormalize.load(path, venv)`**, the latter a static method
  taking the venv to attach to.
- **Masks pass through the wrapper untouched, structurally.** `get_action_masks` on a `VecEnv`
  does `np.stack(env.env_method("action_masks"))`; `VecNormalize` **is** a `VecEnv`, does **not**
  override `env_method`, and `VecEnvWrapper.env_method` is a bare forward to `self.venv`.
- **`is_masking_supported`** — what `MaskablePPO` itself calls, and what would silently turn
  masking off — goes through `has_attr`, which `VecEnvWrapper` also forwards.
- **`VecNormalize` transforms observations and rewards only**, so there is no path by which
  normalisation could reach a mask: masks never travel through `step()`'s return.

Approved before starting:
- **Ritun's placement decision: the wrapped-venv tests go in a new
  `tests/test_rl_gym_train.py`, not `tests/test_rl_gym_env.py`** — that keeps `torch`, and with
  it §8a's deferred OpenMP import-order constraint, out of the env test module. P2.13 extends
  the same file. `tests/test_rl_gym_train.py` joins P2.12's Files line (§8 listed it under
  P2.13).
- **Ritun's two added checks**, both on a real wrapped `SubprocVecEnv`:
  1. `get_action_masks` on the wrapped env returns each worker's mask **unchanged**, equal to
     what the unwrapped envs report.
  2. The **normalised** observation is never fed to `greedy_action`, and its `is_valid` guard
     refuses it. Two cases, which fail differently: at the first reset the running variance is
     zero so every normalised feature is 0.0, and after a few steps `is_valid` is a non-0/1
     float. The raw observation must still pass, so the test cannot pass by `greedy_action`
     refusing everything.
- Stated plainly because it bounds what the gate proves: **the P1.10 gate cannot prove
  `VecNormalize` is harmless**, since the gate drives the unwrapped env and the wrapper sits
  outside it (§8). What the gate proves here is that the non-finite guard — new code in the
  env's hot path — changes nothing. The wrapper rests on the mask and round-trip tests.

## P2.12 — DONE 2026-10-10 23:40 — awaiting Ritun's verification

Files changed:
- `train_sdpdp.py` — `build_venv(cfg, n_workers, normalize=True, training=True)`,
  `save_vecnormalize(venv, checkpoint_path)`, `load_vecnormalize(checkpoint_path, venv,
  for_evaluation=True)`; `gamma` config key (0.999) and `VECNORMALIZE_FILE` / `CLIP_OBS`
  constants; `smoke_test(..., normalize=True)` so the wrapper is exercised by
  `python train_sdpdp.py` rather than first inside a training run; `--no-vecnormalize` and
  `--gamma` flags; the worker-PID bookkeeping now reads through `venv.unwrapped`.
- `src/rl_gym/gym_env.py` — `_check_finite`, called from `_observe`, which is the single site
  both `reset()` and `step()` pass through.
- `tests/test_rl_gym_env.py` — `TestNonFiniteObservationGuard` (7). No sb3 import.
- `tests/test_rl_gym_train.py` — **new.** `TestVecNormalizeWiring` (10),
  `TestMasksPassThroughVecNormalize` (4), `TestNormalisedObservationsNeverReachGreedy` (5).
- `docs/SDPDP_GYM_SPEC_v2.md` — §5.3 gains the wiring note, the two findings and the guard's
  message rule; §8's P2.12 gains the Files line, the test-module decision and what the gate
  does and does not prove; **§8a gains the forkserver-preload measurement below**.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte** — all 7 gate tests `ok`. Full suite **503 tests pass**,
   184.3 s, no failures and no skips (477 before; +26).
2. **`check_env` through `MaskRespectingShim` on the full 139-length observation**, with
   `base_seed` absent and set — both `ok`.
3. **Ritun's check 1 — the masks pass through untouched.** On a real 2-worker
   `VecNormalize(SubprocVecEnv)`: `get_action_masks(wrapped)` equals `get_action_masks(inner)`
   and `np.stack(inner.env_method("action_masks"))` element for element, at the first decision
   and across 5 further steps; shape `(2, 9)`, dtype `bool_`, values only `{True, False}`;
   reject legal in every mask; a second read agrees with the first, so reading never advances
   anything. `is_masking_supported` — what `MaskablePPO` itself calls, through `has_attr` — is
   True on both the wrapped and the unwrapped venv.
4. **Ritun's check 2 — the normalised observation is refused.** `greedy_action` raises
   `ValueError` naming `VecNormalize` on the **very first** normalised observation and again
   after 5 steps, when `is_valid` is a non-0/1 float. The control passes: the raw observation
   from the **same** wrapper (`get_original_obs`) is accepted for both workers, its `is_valid`
   equals the mask exactly, and the chosen action is legal — so the guard refuses normalised
   input rather than everything. A further test asserts the wrapper really is transforming the
   observation, so that comparison is not vacuous.
5. **Save → load round trip**: `normalize_obs` on a fixed 139-vector is identical before and
   after, and `obs_rms` mean, var and count all match. `save_vecnormalize` writes
   `vecnormalize.pkl` beside the checkpoint and raises `TypeError` on an unwrapped venv;
   `load_vecnormalize` raises `FileNotFoundError` naming the file when it is absent, sets
   `training = False` **and** `norm_reward = False` for evaluation while leaving `norm_obs` on,
   and leaves both flags on when `for_evaluation=False`.
6. **`gamma` comes from the config, not SB3's default**: 0.999 on the wrapper, asserted
   `!= 0.99`, and a config of 0.95 reaches it. §5.3's settings asserted directly:
   `norm_obs`, `norm_reward`, `clip_obs = 10.0`, `training`.
7. **The non-finite guard**, seven ways: a NaN at reset raises naming the feature and
   `VecNormalize`; a NaN at step raises; an inf raises and reports the value; a poisoned
   candidate slot names the slot (`delta_cfv[3]`); a whole poisoned feature reports
   "8 of 139 values"; 40 real decisions never trip it; and the terminal all-zero observation is
   finite and passes.
8. **The wrapped smoke test runs**: `python train_sdpdp.py --workers 2` → 547 and 410 steps,
   exit codes 0, no orphans, `VecNormalize: True`, forkserver, D10 rotation giving distinct
   days (2024-09-26, 2024-03-27), `unclassified 0` on both.

VERIFY findings:
- **`VecNormalize`'s signature and defaults: matched**, and the `gamma = 0.99` default is real —
  hence the explicit pass and the test that pins it.
- **`save(path)` / `load(path, venv)`: matched**, `load` a static method taking the venv.
- **Masks pass through `env_method`: matched** the structural reading, and now measured.
- **`is_masking_supported` forwards through `has_attr`: matched.**

**Two things I got wrong, both caught by the tests rather than by reasoning:**

- **§8a's `__main__` preload does not carry the numpy-first order into a test module's
  workers, and my proposal said it would.** Under `python -m unittest …`, `__main__` is
  unittest's own `__main__.py`: the default `preload = ['__main__']` establishes no ordering in
  the forkserver, and it would execute `unittest.main()` inside the forkserver, re-entering the
  suite. All three wrapped-venv classes died in `setUpClass` with `OMP: Error #15 … Abort trap:
  6`, while the same file run as a script passed — which is exactly the asymmetry §8a describes
  for scripts. Fixed with `mp.set_forkserver_preload(["numpy"])` at the top of the module, which
  loads numpy into the forkserver image before any worker forks from it and re-enters nothing:
  **19/19 pass both under `-m unittest` and as a script.** Recorded in §8a with the measurement,
  since the next test module that spawns workers will need the same line.
- **"The first reset normalises everything to zero" was wrong.** I predicted a zero variance
  from a single sample; SB3's `RunningMeanStd` starts at `count = 1e-4, mean = 0, var = 1`, so
  the first update pulls the mean *almost* to the sample and leaves a tiny non-zero variance. A
  raw `is_valid` of 1.0 comes out at about **0.005** with two workers and **0.007** with one —
  neither 0.0 nor 1.0. My test asserted the all-zero vector and failed, correctly. Rewritten to
  assert the measured mechanism, which is the stronger statement anyway: the guard refuses the
  normalised observation from the very first step, not only once the statistics have moved.

One smaller defect of my own, also caught by its test: the guard's message rendered offsets as
`delta_cfv[np.int64(3)]` under numpy 2, turning a message meant to point at a slot into
something you have to decode. Fixed in the code — plain `int`/`float` — not in the test.

Nothing failed. **Stopping here** — not starting P2.13.

---

## P2.13 — STARTED 2026-10-11 00:10
Files I will touch: train_sdpdp.py, src/rl_gym/callbacks.py (new), src/rl_gym/sim_env_rl.py,
src/rl_gym/gym_env.py, tests/test_rl_gym_train.py, docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PROGRESS.md

Resume state: P2.12 committed, tree clean.

Checked before starting:
- **TensorBoard is importable** — `tensorboard 2.21.0` and
  `torch.utils.tensorboard.SummaryWriter`. Verified end to end rather than by import alone:
  SB3's logger configured with `["tensorboard"]`, one scalar recorded and dumped, produced an
  `events.out.tfevents.*` file whose `rollout/probe` read back as `(1, 1.5)` through
  `EventAccumulator`. **No install needed** (§0).
- **SB3's TensorBoard writer takes strings via `add_text` and numpy arrays / torch tensors via
  `add_histogram`**, so the day logs as text and the day-visit and candidate-length
  distributions as arrays, with no custom writer.
- **`MaskableEvalCallback` syncs the statistics but does not set the flags.** `_on_step` calls
  `sync_envs_normalization(self.training_env, self.eval_env)`, gated on
  `self.model.get_vec_normalize_env() is not None`, and that function deep-copies **`obs_rms`
  and `ret_rms` only** — it never touches `training` or `norm_reward`. Those are the caller's
  job at construction, which is what §8's "synced, `training = False`" means. It also
  **asserts** the eval env is wrapped the same way, so an unwrapped eval venv fails loudly.
- **VERIFY, how SB3 spreads `n_eval_episodes`:**
  `episode_count_targets = [(n_eval_episodes + i) // n_envs for i in range(n_envs)]`, summing
  to `n_eval_episodes`, with the **later** envs taking the remainder. Giving every eval env the
  whole pair list would therefore replay the first few pairs and never reach the rest; the
  pairs must be **partitioned** by those counts.
- **VERIFY, `MaskablePPO(seed=...)` would bypass D7, as §8 says.**
  `BaseAlgorithm.set_random_seed` ends with `self.env.seed(seed)` and `VecEnv.seed` sets
  `self._seeds = [seed + idx for idx in range(num_envs)]`, handing worker `i`
  `base_seed + i` at its next reset. So no `seed=` to the model; `set_random_seed(s)` in the
  parent with `s` from `SeedSequence([base_seed, 2020])`.
- **The eight reward weights** in `DEFAULT_REWARD_WEIGHTS` match §6.1's names exactly.

Approved before starting:
- **Ritun's point 1:** `mp.set_forkserver_preload(["numpy"])` moves into
  `prepare_multiprocessing()`, called from `build_venv`, so the training venv, the evaluation
  venv and P2.14's harness all get it without relying on the caller's import order. The
  module-level call comes **out** of `tests/test_rl_gym_train.py`, which turns its existing 19
  tests into the proof, plus one test pinning the preload list itself.
- **Ritun's point 2:** `--verify-run`, a committed re-runnable command printing a pass/fail
  line per check, not a scratchpad script, because Ritun re-runs every verification himself
  (§0).
- **Ritun's point 3:** the eval-pair partitioning is tested across **two consecutive**
  evaluations, not one. His reasoning is right and it shapes the design: an extra discarded
  episode at the end of evaluation 1 advances that worker's `eval_pairs` rotation, so the
  second evaluation starts at a different offset. **Per-worker slices make that safe**, and the
  argument is worth writing down: if worker `i` holds exactly its own `L_i = (E + i) // N`
  pairs and runs `L_i` counted episodes per evaluation, then `L_i` consecutive positions of a
  cycle of length `L_i` cover every pair exactly once **whatever the starting offset** — the
  order rotates, the set does not. Both evaluations will log and assert every (day, seed).

## P2.13 — DONE 2026-10-11 01:55 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/callbacks.py` — **new.** `partition_eval_pairs`; `EpisodeLogCallback` (the
  per-episode scalars, the slot frequencies, the two histograms, one dump per episode);
  `EpisodeCheckpointCallback` (episode-counted, with statistics and metadata);
  `load_run_metadata` / `check_resume_base_seed`; `PairLoggingMaskableEvalCallback`.
- `train_sdpdp.py` — `prepare_multiprocessing` (called by both venv builders),
  `DEFAULT_HYPERPARAMS`, `REQUIRED_REWARD_WEIGHTS` / `PHASE2_REWARD_WEIGHTS`,
  `make_env(..., overrides=)`, `build_eval_venv`, `parent_seed`, the extended `check_config`,
  `build_model`, `train`, `verify_run` with `_check_reload_determinism` and
  `_check_loss_determinism`; `--train`, `--verify-run`, `--timesteps`, `--out-dir`,
  `--resume-from`, `--keep`; the module docstring rewritten around the three items.
- `src/rl_gym/sim_env_rl.py` — `_max_sim_time` and the `tail_seconds` property, via a
  three-line `update_sim_state_fleets` override.
- `src/rl_gym/gym_env.py` — `tail_seconds` in `episode_summary()`; **`info["episode"]` renamed
  to `info["episode_index"]`** (see below).
- `tests/test_rl_gym_env.py` — `TestInfoKeysDoNotCollideWithSB3` (3).
- `tests/test_rl_gym_train.py` — the module-level preload call removed;
  `TestForkserverPreload` (3), `TestEvalPairPartitioning` (8), `TestEpisodeLogCallback` (6),
  `TestEpisodeCheckpointCallback` (5), `TestResumeGuard` (3), `TestTrainingConfigGuards` (6),
  `TestParentSeeding` (3).
- `docs/SDPDP_GYM_SPEC_v2.md`, `docs/RL_GYM_PROGRESS.md`.

Verification — everything passed, nothing failed:

1. **The P1.10 gate, byte for byte** — all 7 gate tests `ok`. Full suite **541 tests pass**,
   187.4 s, no failures and no skips (503 before; +38).
2. **`python train_sdpdp.py --verify-run --workers 2`: 24/24 checks passed in 8.3 min**,
   exit 0. The committed command Ritun asked for, printing a line per check:
   the three config/resume raises; the run completing with worker exit codes `[0, 0]` and 8
   episodes; `unclassified == 0` in every episode; all 19 required scalars and both histograms
   present in the event files; slot frequencies for all 9 slots; no training day visited twice
   and each worker running exactly the days D10 assigns it, in order; the episode seeds being
   D7's rather than `base_seed + env_id`; three evaluations each covering every pair exactly
   once; the evaluation env still `training=False, norm_reward=False`; two checkpoints with
   their statistics and metadata; a reloaded checkpoint reproducing its 15 deterministic
   actions; and two runs with the same `base_seed` giving identical first-update losses
   (1.027919888496399 both times).
3. **Ritun's point 2 confirmed empirically, and the shift is real.** Evaluation 1 ran the pairs
   in order; **evaluation 2 ran them as `[03-19, 08-13, 01-11, 06-20]`** — rotated, because a
   discarded episode advanced a worker's rotation — and still covered all four exactly once, as
   did evaluation 3. A unit test simulates the same thing over three evaluations with 1, 2 and
   5 discarded episodes across 1, 2 and 3 workers, asserts the order really does change (so the
   test is not vacuous), and pins the counter-example: handing every worker the whole list
   covers only 4 of 6 pairs.
4. **`tail_seconds` cross-checks against P2.4's formula exactly.** Reference day, margin
   +194.7 s → **0.0 s**; 2024-10-09, margin −1038.3 s → **1070.0 s**, which is
   `ceil(1038.3/10) × 10 + 30` to the second. Two independent measurements agreeing is what
   makes the field trustworthy rather than plausible.
5. **TensorBoard checked before being relied on** (Ritun's point 2 of the proposal):
   `tensorboard 2.21.0` importable, and SB3's logger verified writing a scalar that reads back
   through `EventAccumulator`. No install.
6. **The forkserver preload moved** into `prepare_multiprocessing`, called by `build_venv` and
   `build_eval_venv`. `tests/test_rl_gym_train.py` no longer sets it and all 54 of its tests
   pass both under `-m unittest` and as a script — the proof Ritun asked for. Three tests pin
   the mechanism: no module-level call in the test file (checked by **parsing**, not grepping,
   because one test legitimately calls it inside a function to set the broken default),
   `prepare_multiprocessing` setting `["numpy"]`, and `build_venv` restoring it after the
   broken default is deliberately installed.

VERIFY findings:
- **How SB3 spreads `n_eval_episodes`: measured**,
  `[(n_eval_episodes + i) // n_envs for i in range(n_envs)]`, later workers taking the
  remainder. The partitioning matches it, and a test compares against that formula directly
  rather than against hardcoded slice sizes.
- **`MaskablePPO(seed=...)` would bypass D7: confirmed.** `BaseAlgorithm.set_random_seed` ends
  with `self.env.seed(seed)`; `VecEnv.seed` sets `[seed + idx for idx in range(num_envs)]`. No
  `seed=` is passed; `parent_seed` tags its own stream and a test asserts it can never equal
  `base_seed + env_id` or collide with D7's or D10's streams.
- **`MaskableEvalCallback` syncs statistics but not the flags: confirmed**, and the callback
  asserts the flags afterwards.
- **The episode-seed derivation: matched.** Predicted 523045 for `base_seed=20261011, env_id=1`
  from `SeedSequence([base_seed, env_id])` → `default_rng(worker_seed).integers(...)`; the env
  produced 523045. `base_seed + env_id` would have been 20261012.

**One real defect found, and only a real training run could have found it.** The env put the
episode counter in `info["episode"]`, which **SB3 reserves** for the `Monitor` wrapper's
statistics dict: `_update_info_buffer` extends `ep_info_buffer` with it and `dump_logs` then
calls `len()` on the entry, so the first `MaskablePPO.learn` died with
`TypeError: object of type 'int' has no len()`. Nothing earlier could have caught it — the
gates, `check_env` and every observation item drive the env directly, and only PPO reads that
buffer. Renamed to `info["episode_index"]`; it stays `episode` inside `episode_summary()`,
which SB3 never inspects. Three regression tests in `tests/test_rl_gym_env.py`.

**Two mistakes of my own, both caught by the thing they were meant to check:**
- `--verify-run`'s loss-determinism check reported "no train/loss recorded". The cause is a
  real SB3 ordering detail: `OnPolicyAlgorithm.learn` calls `dump_logs` **before**
  `self.train()`, so an update's `train/*` keys are written only at the following dump, and my
  single-rollout runs never reached one. Three rollouts now, and the check passes with
  identical losses to the last digit. Recorded in §8 so the next short run does not repeat it.
- Two test-fixture errors: `BaseCallback.logger` and `.training_env` are **read-only
  properties** reading `self.model.logger` and `self.model.get_env()`, so the stubs had to
  provide them through the model. And my first "this module sets no preload" test grepped the
  source, which flagged its own fixture; it parses the AST for module-level calls instead.

Nothing failed. **Stopping here** — not starting P2.14.

## P2.14 — STARTED 2026-10-11 09:40
Files I will touch: src/rl_gym/kpis.py (new), src/rl_gym/evaluate.py (new),
src/rl_gym/gym_env.py, docs/RL_GYM_EVAL_SEEDS.csv (new), docs/baseline_op_stats.csv (new),
tests/test_rl_gym_kpis.py (new), tests/test_rl_gym_env.py, tests/test_rl_gym.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.13 committed (4900bc4), tree clean. K stays at 8.

Checked before starting:
- **The reference output directory's checksums, recorded before any run.**
  `studies/example_study/results/example_depot_time_pool_irsonly_rs_42/1_user-stats.csv` is
  md5 `53879ea79cf211d700f670dee1173dd5`, **identical to `docs/baseline_user_stats.csv`**, and
  `2-0_op-stats.csv` is md5 `ded74ef39a274397c921c29f128f6950`.
- **`studies/example_study/results/` is already git-ignored** (`.gitignore:1`, confirmed with
  `git check-ignore -v`) and `git ls-files` shows nothing tracked under it. Both policies' runs
  land there, so **no `.gitignore` entry is needed.**
- **D9's premise, checked against the four committed runs of the reference day at seed 42**
  (stock, P1.3's RL operator, P1.7's tracker, P1.4's generator): `1_user-stats.csv` identical
  in all four (`53879ea7…`) and **`2-0_op-stats.csv` identical in all four** (`ded74ef3…`).
  `3-0_op-dyn_atts.csv` **differs** (`b780aa53…` vs `887beb57…`); diffed column by column, the
  only two differing columns are `user_requests` and `dyn_fleetsizing_strategy`, i.e.
  `G_FCTRL_CT_RQU` and `G_FCTRL_CT_DFS` (`globals.py:679,684`) — `perf_counter` durations,
  nondeterministic between any two runs and deliberately recomposed by P1.3's split. No KPI
  reads that file.
- **`offers == "0:"` is exactly the 9 no-candidate rows** of the reference day (set equality
  against P1.7's definition), and `offers != "0:"` is 436 = the gym-step count. So the file
  alone identifies the no-offer group and only its *split* needs the summary JSON.
- **`direct_route_travel_time` is safe as a denominator**: over the 288 served riders, no NaN
  and no zero (min 54.80 s); detour ratio runs 0.709–3.253, median 1.320.
- **`op_total_km` is `op_vehicle_df["driven_distance"].sum()/1000.0`**
  (`evaluation/standard.py:477`, `G_VR_LEG_DISTANCE = "driven_distance"`), unfiltered over the
  op-stats rows, which is what the VKT KPI reproduces.
- `docs/RL_GYM_EVAL_SEEDS.csv` does not exist, so this generation is the one that counts.

Approved before starting (Ritun's answers to the three questions in the proposal):
- **`2-0_op-stats.csv` joins the byte gate**, with `docs/baseline_op_stats.csv` committed from
  the stock reference run and never overwritten, same rule as `baseline_user_stats.csv`. It is
  the stronger check that the observers never perturb routing.
- The `rl_episode_summary.json` test goes in `tests/test_rl_gym_env.py` (no torch import).
- Generate all 260 seed rows now; the *runs* keep defaulting to an explicit pair list.

## P2.14 — DONE 2026-10-11 11:20 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/kpis.py` — **new.** KPIs from one output directory, identically for both
  policies. Reads `1_user-stats.csv`, `2-0_op-stats.csv` and `rl_episode_summary.json` and
  nothing else. `_RowRequest` adapts a CSV row to the attributes `reward.classify_exit` reads,
  so §6.4's ladder is **reused, not copied** (trap 13); `classify_user_stats`, `kpi_row`,
  `fleet_vkt_km`, `aggregate` / `mean_se` (per day, per month, overall; `sd/√n`, `ddof = 1`),
  `format_table` / `format_per_run_table`.
- `src/rl_gym/evaluate.py` — **new.** `evaluation_days`, `derive_eval_seeds`,
  `write_seed_file` (refuses to overwrite), `read_seed_file`, `check_seed_file`,
  `pairs_from_seed_file`; `_base_scenario_parameters`, `output_dir_for`, `guard_output_dir`,
  `build_greedy_scenario_parameters`, `run_greedy_pair(s)`; `run_env_greedy_pair`;
  `run_rl_pairs`; `kpi_rows`, `format_report`; `verify()`; the CLI.
- `src/rl_gym/gym_env.py` — `EPISODE_SUMMARY_FILE`, `_json_default`,
  `_write_episode_summary` (called at both terminal paths, while `self.sim` is still alive),
  and **`scenario_name` added to `episode_summary()`**.
- `docs/RL_GYM_EVAL_SEEDS.csv` — **new**, 260 rows, md5 `559b836e7c61fb7dadd2e7bd9bc8891d`.
- `docs/baseline_op_stats.csv` — **new**, copied from the stock reference run's
  `2-0_op-stats.csv`, md5 `ded74ef39a274397c921c29f128f6950`.
- `tests/test_rl_gym_kpis.py` — **new**, 38 tests. No torch.
- `tests/test_rl_gym.py` — `assert_byte_identical` helper and
  `test_op_stats_matches_baseline_byte_for_byte`; the gate is now 8 tests.
- `tests/test_rl_gym_env.py` — `TestEpisodeSummaryFile` (5), on a truncated `end_time`.
- `docs/SDPDP_GYM_SPEC_v2.md`, `docs/RL_GYM_PROGRESS.md`.

Verification — `python -m src.rl_gym.evaluate --verify`: **13/13 in about 3 minutes**, exit 0.
The committed re-runnable command, printing a line per check:

1. **The P1.10 gate, byte for byte, now on both files** — 8 gate tests `ok`. Full suite
   **585 tests pass**, 205.8 s, no failures and no skips (541 before; +44).
2. **The reference directory's md5s, before and after every run the command makes**:
   `1_user-stats.csv` `53879ea79cf211d700f670dee1173dd5` and `2-0_op-stats.csv`
   `ded74ef39a274397c921c29f128f6950`, unchanged, and the command fails if either moves.
3. **Stock greedy on (2024-06-20, 42)** writes a `1_user-stats.csv` byte-identical to
   `docs/baseline_user_stats.csv` **and** a `2-0_op-stats.csv` byte-identical to
   `docs/baseline_op_stats.csv`. A second baseline run on (2024-08-13, its first seed) leaves
   both output directories intact.
4. **The KPI counts reconcile with P1.10** exactly: 445 requests, 436 offers made, 318
   accepted, 288 served, 118 declines, 28 cancellations, 2 no-shows, 0 operator rejections, 9
   no-candidate requests, 0 unserved-at-horizon, 0 unclassified.
5. **D9's premise holds — no KPI column differs.** Env-driven greedy and stock greedy on
   (2024-06-20, 42) out of `corpus_eval/`: served 288, mean wait 588.70 s, detour ratio
   1.3701, decline rate 0.2706, cancellation rate 0.0881, no-show rate 0.0063, 0 rejections, 9
   no-candidate requests, VKT 2568.96 km — identical on every metric and every count, and both
   output CSVs byte-identical to the two baselines. **The only difference anywhere in the
   output directory is two columns of `3-0_op-dyn_atts.csv`**: `user_requests` and
   `dyn_fleetsizing_strategy` = `G_FCTRL_CT_RQU` and `G_FCTRL_CT_DFS`
   (`globals.py:679,684`). Diagnosis: `perf_counter` durations, so they differ between *any*
   two runs of the same scenario, and P1.3's split deliberately recomposed the first to keep
   policy-inference time out of fleet-control CPU time. No KPI reads that file.
6. **The seed file.** 26 evaluation days — re-derived and confirmed **identical to §2.9's
   list** — × 10 seeds = 260 rows, all in `[0, 2508742]`, 260 distinct overall and no duplicate
   within any day. `--check-seeds` matches its derivation; `--derive-seeds` a second time
   refuses and exits 1. A test writes a sentinel at the target path, asserts `FileExistsError`,
   **and asserts the sentinel's bytes are unchanged** — so it fails if the refusal ever moves
   to after the open.
7. **The RL path exercised end to end**, since `run_rl_pairs` would otherwise be unverified
   code: a 64-step `MaskablePPO` checkpoint with its `vecnormalize.pkl`, then
   `run_rl_pairs([('2024-06-20', 2071786)], ckpt)` produced a real KPI row (served 209, mean
   wait 824.59 s, VKT 2185.60 km) — and **36 operator rejections against 0 no-candidate
   requests**, which is the first real exercise of the split the summary JSON exists for. The
   file↔JSON cross-check passed (36 + 0 = the 36 rows carrying `offers = "0:"`), and the output
   directory resolved correctly through `episode_summary()["scenario_name"]`.
8. **`mean_wait_s` and `mean_detour_ratio` pinned against an independent computation** —
   plain `csv`, no pandas, no `kpis.py` — over the 288 served baseline rows: 588.7043870907 and
   1.3701307813.

VERIFY findings:
- **The four overrides reach the simulation unchanged and no scenario file is edited: matched.**
  `day_dir_name`, `rq_file`, `random_seed` and `scenario_name` land on an in-memory
  `ConstantConfig + ScenarioConfig` object; the files are untouched (`git status` clean for
  `studies/`). The run also resolves to the **stock** `PoolingIRSOnly` /
  `ImmediateDecisionsSimulation`, now asserted — a baseline quietly running the RL subclasses
  would make D9 compare the RL path with itself.
- **`op_total_km` is `op_vehicle_df["driven_distance"].sum()/1000.0`
  (`evaluation/standard.py:477`): matched**, unfiltered, and the KPI reproduces it to 9 places.
- **`offers == "0:"` identifies the no-offer group and nothing else: matched.** Set equality
  with P1.7's no-candidate definition on the reference day, 9 rows; `offers != "0:"` is 436 =
  the gym-step count.
- **`direct_route_travel_time` is safe as a denominator: matched.** No NaN, no zero over the
  288 served rows (min 54.80 s).
- **`studies/example_study/results/` is already git-ignored: matched.** `.gitignore:1`,
  confirmed with `git check-ignore -v`; `git ls-files` lists nothing under it. **No `.gitignore`
  entry needed.** Sizing recorded in §8: ~1.2 MB per run, so a full 26×10 sweep of both
  policies is ~600 MB in a OneDrive-synced folder, which is why the CLI takes an explicit pair
  list rather than defaulting to all 260.

**One defect of my own, and it is the trap-1 failure mode.** `TestEpisodeSummaryFile`'s first
version registered `addCleanup(shutil.rmtree, sim.dir_names["output"])` unconditionally. With
`skip_output` on, P1.9 leaves `scenario_name` exactly as the row has it, so that path **is**
`studies/example_study/results/example_depot_time_pool_irsonly_rs_42/` — and the test deleted
the reference run's output directory. Nothing is *written* there in that mode, which is what
made it easy to miss.

What it cost and what it did not: both committed baselines were intact (`docs/` is tracked and
the copy of `baseline_op_stats.csv` was made before the test ran), the directory was never in
git, and rerunning `run_scenarios(cc, sc, log_level="info", n_cpu_per_sim=1, n_parallel_sim=1)`
— `run_examples.py`' own call — **restored it with both CSVs byte-identical to the two
baselines**, which is also a useful datum: the reference run is exactly reproducible.

The fix is a condition, not care: cleanup is registered only when
`sim.scenario_name != scenario_parameters[G_SCENARIO_NAME]`, true exactly when P1.9 made the
name unique, and the equality branch **asserts `skip_output`** so a future variant fails loudly
instead of removing results. Recorded in trap 1 and in §0's never-overwrite rule, since anyone
writing a cleanup in a test or tool will meet the same thing.

Two further things worth carrying:
- **`SubprocVecEnv` resets unconditionally on `done`**, so each `run_rl_pairs` worker leaves one
  stray output directory per invocation — the abandoned auto-reset episode. Measured: it holds
  only `00_config.json`, `2_vehicle_types.csv` and `3-0_op-dyn_atts.csv` and **no
  `1_user-stats.csv`**, so it cannot be read as a finished run. Deliberately not deleted:
  identifying it means reconstructing P1.9's name by string surgery to then `rmtree` a results
  directory, which is exactly what trap 1 says not to write. Nothing globs for runs.
- **The env keeps tqdm when output is on** (P1.4's deliberate choice), so `--verify`'s console
  output is ~1.3 MB of progress bar. Harmless, and unchanged — but it is why the verification
  is worth redirecting to a file and grepping for `PASS`/`FAIL`.

Spec corrections proposed and applied in this turn: §0 (never delete from the reference output
directory either), §2.8 (`baseline_op_stats.csv`, its md5, and the reference run's
reproducibility), §7 P1.10 and §8's preamble (the gate compares two files), §8 P2.14 (the Files
line, the draw order, the overwrite refusal, the greedy-parameter findings, where output goes
and git, the KPI reading decisions, `--verify`, and D9's result), §8 After Phase 2 steps 1 and 6
(both baselines), trap 1 (the `skip_output` output-directory hazard and P2.14's guard).

**Stopping here** — not starting P2.15.

## P2.15 — STARTED 2026-10-11 16:56
Files I will touch: src/rl_gym/tools/phase2_run.py (new), src/rl_gym/callbacks.py,
tests/test_rl_gym_train.py, .gitignore, docs/RL_GYM_PHASE2_RESULTS.md (new),
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.14 committed (`de97ea8`; `a8f4604` before it carries the same message but is
only the deletion of a tracked root `.DS_Store`), tree clean. K stays at 8, observation
length 139, 585 tests passing as of P2.14.

Ritun's decisions on the proposal:
- **D1 (b): a committed driver**, `src/rl_gym/tools/phase2_run.py`, with the one-line
  correction to §8 P2.15's "Files: no code". The house pattern — P2.0b's `reward_trace.py` and
  P2.4's `corpus_sweep.py` are also committed drivers for report-producing items — and §0 has
  him re-running every verification himself, which a scratchpad script cannot support. The
  reason a driver is needed at all: `train_sdpdp.py`'s CLI cannot set `n_steps`, `eval_freq`,
  `n_eval_workers`, or eval pairs from the seed file (`--train` hardcodes
  `eval_pairs=VERIFY_EVAL_PAIRS`, seeds 11–14, and `eval_freq=2048`, which would fire the
  callback only twice).
- **D2 yes**: `PairLoggingMaskableEvalCallback` also records each evaluation episode's
  `episode_summary`, plus a test, so pass criterion 2 (`unclassified = 0`) covers the
  in-callback evaluation episodes instead of only the training ones.
- **D3**: artifacts in `runs/p215/`, and `runs/` added to `.gitignore`.
- Parameters as proposed: `base_seed = 20261015`, `total_timesteps = 22,528` (22 rollouts ×
  1024, 5,632 steps per worker, ~22 updates), `n_steps = 256`, 4 training workers,
  `eval_freq = 1,700` (fires at calls 1700/3400/5100 of 5,632 — three evaluations), the 4
  callback pairs being the first seed of 2024-01-11, 2024-03-19, 2024-06-20 and 2024-08-13
  over 2 evaluation workers, `checkpoint_every_n_episodes = 12`.
- Pre-flight: the full suite first.

Run conditions: Mac plugged in, heavy apps closed, the long run under `caffeinate -i`.
**Load average at start: 2.51 / 2.41 2.91** (10-core M4, 4P + 6E, 16 GB), recorded because
P2.10 showed throughput figures track machine load rather than the code.

## P2.15 — DONE 2026-10-11 18:40 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/tools/phase2_run.py` — **new.** The gate driver (D1): `run_training` with the
  §6.1 weights and P2.15's sizing, `run_harness` (P2.14's functions in process, so the rows
  come back structured for criterion 7), `check_training` / `check_harness` printing a
  `PASS`/`FAIL` line per criterion, `collect_figures` writing `p215_figures.json`,
  `make_mask_audit_callback` (criterion 4, per step), `ResourceSampler`, `helper_pids` /
  `live_children`, `tb_scalars`. `--skip-harness` / `--harness-only --checkpoint` run either
  half.
- `src/rl_gym/callbacks.py` — D2: `PairLoggingMaskableEvalCallback.episode_summaries` keeps
  every **counted** evaluation episode's summary (only counted ones: `evaluate_policy` calls
  the hook solely for workers below their target, so a faster worker's discarded episode is
  absent, exactly as for `evaluation_pairs`).
- `train_sdpdp.py` — `train(..., extra_callbacks=None)`, appended to the callback list.
  Needed because criterion 4's audit reads `action_masks` and `actions` out of
  `collect_rollouts`' locals, and without it the audit would have to be written inside the
  script it checks. Default changes no behaviour.
- `tests/test_rl_gym_train.py` — `_MinimalVecEnv` and
  `TestEvalCallbackRecordsEpisodeSummaries` (6).
- `.gitignore` — `runs/` (D3).
- `docs/RL_GYM_PHASE2_RESULTS.md` — **new**, the report.
- `docs/SDPDP_GYM_SPEC_v2.md` — §8 P2.15's Files line, with why it changed.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification: **22/22 checks in 24.0 min**, exit 0, and the full suite after the changes.

1. **The gate: 22/22** (`caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir
   runs/p215b`). Training 17.7 min, 47 episodes (12/12/11/12 per worker, all pass 0), 22
   updates; harness 6.2 min. All eight criteria and all four sizing statements in
   `docs/RL_GYM_PHASE2_RESULTS.md` §2.
2. **The full suite after the changes: 591 tests, 200.3 s, OK** (585 at the pre-flight; +6).
   **The P1.10 gate 8/8**, both byte comparisons. Ritun asked for this explicitly, and he was
   right to: the pre-flight ran *before* the edits to `callbacks.py` and `train_sdpdp.train()`,
   so it did not cover them.
3. **The reference run untouched**: `53879ea79cf211d700f670dee1173dd5` and
   `ded74ef39a274397c921c29f128f6950` before and after everything (trap 1).
4. **Two runs at the same `base_seed` agree bit for bit** on everything the policy and the
   simulation produced — `kpi_report.txt` md5 `db34f5aea5f8cd59437fb2628c9534e0` in both, same
   day visits, same slot counts, same outcome statistics, same reloaded-checkpoint action
   sequence. Only wall clock, load and RSS differ (7.10 against 7.44 steps/s per worker, load
   medians 4.23 and 3.87). Not a planned check; it is the strongest thing the run says, and it
   is what makes the weight sweep comparable.

VERIFY findings: **P2.15 carries no `VERIFY` markers.** The claims it rests on were checked
before being relied on:
- **`eval_freq` is counted in `_on_step` calls, so an evaluation fires every
  `eval_freq × n_workers` timesteps: matched** (`self.n_calls % self.eval_freq`, sb3-contrib
  2.9.0). This is what makes "three evaluations" a derivation rather than a hope — they fired at
  timesteps 6,800 / 13,600 / 20,400 as predicted.
- **`action_masks` and `actions` are both in `collect_rollouts`' locals at `on_step`: matched**
  — `callback.update_locals(locals())` after the action array is materialised, which is what
  makes criterion 4 a positive per-step measurement.
- **The five P2.15 days are all in `docs/RL_GYM_EVAL_SEEDS.csv`: matched**, and the first two
  seeds of each are the 10 harness pairs.
- **`episode_summary()` carries `unclassified`, `tail_seconds` and `horizon_margin` but **not**
  per-episode steps or wall clock** — those are computed in `EpisodeLogCallback` from `info` and
  exist only in TensorBoard, so the throughput figures are read back with `EventAccumulator`
  rather than recomputed.
- **`_counts` is initialised with every outcome at 0**, so `unclassified` is always present;
  the check nonetheless fails on the key's *absence* as well as on a non-zero value, since
  `s.get(...)` on a missing key is falsy.

**Two defects of my own, both in the driver's orphan check, both found because run A reported
them as failures** (run A: 20/22; the other 20 checks passed, and run B reproduced them all
after the fix):
- **False positive.** It flagged `caffeinate -i python -m src.rl_gym.tools.phase2_run`.
  Reproduced directly: `caffeinate -i <utility>` **execs the utility in its own process and
  forks a child to hold the power assertion**, and that child keeps the original argv, so it
  appears as a child of the driver. Never a FleetPy worker.
- **False negative, the serious one.** The filter skipped children whose cmdline contained
  `forkserver` — but a forkserver child is `fork`ed without `exec`, so **every worker inherits
  the forkserver's cmdline**. Measured with two workers alive, the check reported *no* live
  children: it could not have detected a real orphan. A guard that cannot fail is decoration
  (§0, P1.10).
  Fixed by resolving the two helpers **by pid** (`forkserver._forkserver._forkserver_pid`,
  `resource_tracker._resource_tracker._pid`) and ignoring any child that is not this
  interpreter; if those internals move, the helpers read as orphans and the check fails loudly
  instead of silently passing. Re-verified in both directions on the real machinery: with a
  2-worker `SubprocVecEnv` open it lists exactly the two worker pids, after `close()` none, the
  same for a `Pool(maxtasksperchild=1)`, and caffeinate's holder is in the raw child list
  throughout and correctly excluded — so the re-verification is not vacuous.

**One measurement artifact found and left open, per Ritun's instruction** (recorded in the
report §6, not fixed here): `EpisodeLogCallback._log_episode` measures an episode's wall clock
as the gap between consecutive episode completions on that worker, so an evaluation or update
landing inside an episode is charged to it — mean 87.7 s against a median of 65.5 s here, and
2.56 against a true 10.47 steps/s in a truncated smoke where nearly every episode straddled an
evaluation. It touches only `episode/wall_seconds` and `episode/steps_per_second`, never the
reward, the policy or any criterion. The driver sidesteps it by timing its own call gaps. The
fix is to measure the episode's elapsed time inside the env rather than differencing completion
times in the callback. *Ritun approved adding it to the spec: it is now §8's **After Phase 2
step 7**, between regenerating the baselines and full-length training, since a long run is
where the artifact is worst; full-length training renumbers 7 → 8, and the closing paragraph's
"Steps 1, 3 and 5" references are unaffected.*

**My pre-run wall-clock estimate was 30% optimistic per episode, and the cause is measured.**
I predicted ~10 steps/s per worker from P2.4's 44.7 s per day; the truth is **7.10**. P2.4's
figures are the **greedy** driver with the Phase 1 observation, while this run has longer
candidate lists off the greedy path (5.88 per decision against 4.60; ~55 lists per episode over
`K` against greedy's 13 on the reference day), the full 139-feature observation, per-step
inference, 6 FleetPy processes rather than 4, and more load. The total envelope held anyway
(24.0 min against 20–25 predicted) because the evaluation estimate was accurate — ~89 s per
evaluation against ~85 s predicted.

Two figures worth Ritun's attention, both reported not judged:
- **The worst tail was 2,130 s, 14.8% of the 14,400 s cap — above greedy's worst anywhere in
  the corpus** (1,950 s, 13.5%, P2.4). Still 6.8× headroom and `unserved_at_horizon` is 0 in all
  47 training episodes and all 20 harness runs, so branch 7 has not fired; but this is the first
  measured sign that a policy lengthens tails, which is what P2.13 said to watch.
- **`K = 8` reads both ways.** Slot 7 is the least-used candidate slot (1.9%) and the frequency
  decays monotonically, so there is no pile-up at the truncation boundary; but 11.9% of decisions
  had a list longer than `K`, against 5.13% corpus-wide under greedy. Worth re-reading after the
  weight sweep. Decision stays with Ritun.

Decisions:
- Asked: D1, how to drive a run that `train_sdpdp.py`'s CLI cannot configure — scratchpad
  script, committed tool, or new CLI flags.
  Ritun: a committed `src/rl_gym/tools/phase2_run.py`, with the one-line P2.15 Files
  correction.
- Asked: D2, whether to close the gap where criterion 2 reads `unclassified` on the training
  episodes only.
  Ritun: yes, add the one line and its test.
- Asked: D3, where the artifacts live.
  Ritun: `runs/p215/`, and add `runs/` to `.gitignore`.
- Asked: the sizing — `base_seed`, `total_timesteps`, `eval_freq`, the callback pairs.
  Ritun: as proposed, and run the pre-flight suite first.
- Asked (mid-item, by Ritun): re-run the full suite after the run, since P2.15 changed
  `callbacks.py` and `train_sdpdp.train()` after the pre-flight; and record the
  `episode/steps_per_second` artifact as a known issue to fix after Phase 2 without changing it
  here.
  Both done — items 2 above and the open issue.

Spec corrections proposed and applied in this turn: §8 P2.15's Files line (the driver, the two
small code changes it needs, `.gitignore`, and why "no code" could not hold); §8 After Phase 2
gains step 7, the per-episode timing fix above, with full-length training renumbered to 8.
Nothing else in the spec needed correcting — the item's figures, sizing and criteria all held
as written.

**Re-running this gate** (§0: Ritun verifies independently). On this machine, in `fleetpy_rl`,
from the repository root:

    mkdir -p runs/p215_ritun && caffeinate -i python -m src.rl_gym.tools.phase2_run \
        --out-dir runs/p215_ritun 2>&1 | tee runs/p215_ritun/console.log

(`mkdir` first because `tee` opens its file before the driver creates the directory.)

`runs/p215_ritun/kpi_report.txt` must come out **md5 `db34f5aea5f8cd59437fb2628c9534e0`** — the
figure both runs here produced, byte for byte, at `base_seed 20261015` with the driver's default
sizing. `p215_figures.json` will **not** match: wall clock, load and RSS differ by design.

**Stopping here.** Phase 2's work items are complete; §8's After Phase 2 steps are Ritun's, not
work items.

## P2.16 — STARTED 2026-10-12 12:20
Files I will touch: train_sdpdp.py, src/rl_gym/callbacks.py, src/rl_gym/evaluate.py,
src/rl_gym/tools/phase2_run.py, tests/test_rl_gym_train.py, docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PHASE2_RESULTS.md, docs/RL_GYM_PROGRESS.md

Resume state: P2.15 committed (`406c951`), tree clean.

**Why this item exists.** Ritun's code review at `406c951` suspected that all checkpoints share
one `VecNormalize` statistics file. An inspection-only pass confirmed it, and found it worse in
one respect than suspected: the earlier checkpoints' statistics are **destroyed, not shadowed**.
`save_vecnormalize` wrote the fixed basename `vecnormalize.pkl` into the checkpoint's directory,
and all four readers derived the path from the directory rather than the checkpoint's name.

Evidence on P2.15's folders, read without loading any policy: `ret_rms.count = 22,528.0001`
against `model_ep00047.zip`'s `num_timesteps = 22,528`, while ep12, ep24 and ep36 stand at
6,236, 11,900 and 17,540; the file's mtime is the final checkpoint's; `runs/p215` and
`runs/p215b` agree to the last digit.

Ritun's decisions on the proposal:
- **P2.16 is a numbered work item** under §0, not an After Phase 2 step.
- **Naming and pairing check as proposed**, with `vecnormalize_path_for` the only definition of
  the map, `ret_rms` (not `obs_rms`) the quantity checked, a 1e-6 tolerance, and `obs_rms` in
  the error message only.
- **No `--migrate-stats`, and nothing ever writes into an existing run folder.** `runs/p215/`
  and `runs/p215b/` are the evidence for the published P2.15 figures. Instead the loader raises
  and names which checkpoint the shared file belongs to, and takes an **explicit** statistics
  path, exposed as `--stats` on `evaluate --rl` and `phase2_run --harness-only`, still
  pairing-checked.
- **The verification checks become per-checkpoint**, dropping the "not all identical bytes"
  idea since the pairing check subsumes it.
- Fold in the resume branch's silent `if os.path.isfile(...)` and `phase2_run`'s wrong docstring
  example.
- **Spec text approved in advance**; docs edited only after (a)–(e) pass.
- Three additions: `vecnormalize_path_for` must map a path with or without `.zip` to the same
  file, with a test; check (c) records before/after md5s of every result directory the harness
  overwrites; and the drift figures must be labelled as a simulated accumulation.
- Two further verifications added mid-item: **(d)** `evaluate --verify`, since `evaluate.py`
  changes, and **(e)** the full gate at `base_seed 20261015` into a fresh out-dir, since
  `phase2_run.check_training` changes and no unit test covers that file.

## P2.16 — DONE 2026-10-12 13:55 — awaiting Ritun's verification

Files changed:
- `train_sdpdp.py` — `VECNORMALIZE_SUFFIX`, `STATS_COUNT_EPSILON`, `STATS_PAIRING_TOL`;
  `vecnormalize_path_for` (the one definition of the map; strips only a `.zip`);
  `checkpoint_timesteps` (zip `data` entry, no policy load); `check_statistics_pairing`;
  `verify_statistics_pairing` (the pre-venv form); `_missing_statistics_message` (the
  legacy-folder message); `save_vecnormalize` and `load_vecnormalize` through the helper, the
  latter gaining `stats_path=`; `check_checkpoint_statistics`; the resume branch now
  `load_vecnormalize(..., for_evaluation=False)`; `_check_reload_determinism` through the same
  loader; `--verify-run`'s folder check replaced; `import json`. `VECNORMALIZE_FILE` is kept
  **only** for the legacy message — nothing writes it.
- `src/rl_gym/callbacks.py` — docstring only: the three artifacts, with the per-checkpoint name.
- `src/rl_gym/evaluate.py` — `run_rl_pairs(..., stats_path=)`, verified **before** the
  `SubprocVecEnv` is built so a refusal orphans nothing; `--stats`; docstring.
- `src/rl_gym/tools/phase2_run.py` — `run_harness(..., stats_path=)` verifying the pair before
  the ten greedy runs; `--stats`; `check_training` gains the per-checkpoint statistics check;
  docstring example corrected to `model_ep00047.zip`.
- `tests/test_rl_gym_train.py` — `TestPerCheckpointStatistics` (21), three tests added to the
  existing classes, two assertions updated, and the `save_stats` fixture that hardcoded the
  shared name now goes through `vecnormalize_path_for`.
- `docs/SDPDP_GYM_SPEC_v2.md` — §5.3, §8 P2.12, §8 P2.13, the P2.16 entry, After Phase 2 step 8.
- `docs/RL_GYM_PHASE2_RESULTS.md` — the visible correction note.
- `docs/RL_GYM_PROGRESS.md` — this entry.

Verification — all five passed, in the order Ritun set, before any doc was edited:

1. **(a) The full suite: `python -m unittest discover tests` → 615 tests, 208.1 s, OK**
   (591 before; +24). **The P1.10 gate 8/8**, both byte comparisons.
2. **(b) `python train_sdpdp.py --verify-run` → 24/24 in 7.8 min**, exit 0. The replaced check
   reads `[PASS] every checkpoint has its own statistics file, each paired with it -- 2
   checkpoint(s), each with its own statistics, each paired`, and that run's two checkpoints
   wrote `model_ep00004_vecnormalize.pkl` and `model_ep00008_vecnormalize.pkl`.
3. **(c) The real-artifact check → `kpi_report.txt` md5
   `db34f5aea5f8cd59437fb2628c9534e0`**, 3/3 checks in 6.3 min, reproducing P2.15's published
   table through the **explicit** `--stats` path (`-- statistics: vecnormalize.pkl, paired with
   model_ep00047.zip`). Nothing was altered:
   - `runs/p215/checkpoints/` all six files byte-unchanged, `vecnormalize.pkl` still
     `9cee9181d8a6df6b24595b4e6efd966d`;
   - all ten `greedy_<day>_s<seed>` directories, **20 md5s identical before and after** — the
     harness regenerated them byte for byte, which also re-confirms stock greedy's determinism
     at fixed seeds;
   - the reference run `53879ea79cf211d700f670dee1173dd5` / `ded74ef39a274397c921c29f128f6950`.
   - **Negative control**: the same `--stats` with `model_ep00012.zip` raised in **1.6 s**,
     before any simulation, with `they imply 22528 timesteps (ret_rms.count 22528.0001 - 1e-4)
     but that checkpoint was trained for 6236`, and produced no KPI table.
4. **(d) `python -m src.rl_gym.evaluate --verify` → 13/13**, including both baseline byte
   comparisons, D9's premise, and its own "the reference output directory is byte-unchanged by
   every run above".
5. **(e) The full gate at `base_seed 20261015` → 23/23 in 24.9 min**, exit 0, into
   `runs/p216_gate`. All four of Ritun's expectations met:
   - every check passed — **23, not 22, because the per-checkpoint statistics check adds a
     line**;
   - four checkpoints, each with its own `model_epNNNNN_vecnormalize.pkl`, each passing the
     pairing check, and **no shared `vecnormalize.pkl` written at all**;
   - the four files have **four distinct md5s** (`33a1cc45…`, `914579f2…`, `e02d52bc…`,
     `9cee9181…`);
   - `kpi_report.txt` md5 **`db34f5aea5f8cd59437fb2628c9534e0`**, as expected: training is
     unchanged and the seed is the same. Confirmed directly — day visits, slot-selection counts,
     episode outcomes, horizon figures and candidate-list figures are all **identical** to
     `runs/p215b`, and episodes per worker are again 12/12/11/12. Only throughput moved (6.8
     against 7.1 steps/s per worker, at load 3.96 against 2.48 at start).

**Two findings from (e), both worth carrying:**

- **The byte-level confirmation of the whole diagnosis.** (e)'s
  `model_ep00047_vecnormalize.pkl` is **byte-identical** to P2.15's shared `vecnormalize.pkl`
  (`9cee9181d8a6df6b24595b4e6efd966d`). So the shared file was demonstrably the *final*
  checkpoint's statistics, the harness that used it was correctly paired, and P2.15's published
  figures stand — now on identical bytes rather than on count arithmetic.
- **The 1e-6 tolerance is load-bearing, and my justification for it was incomplete.** I argued
  it was pure float safety because a simulated accumulation showed **zero** drift at 22,528,
  3.2M and 8M timesteps. (e)'s own `model_ep00024` came out at `11900.000100000001` —
  **1.8e-12** off — so a strict equality check would have failed a correctly paired checkpoint.
  The simulation sampled three lengths and missed the case; the real artifacts found it in the
  first run. The tolerance stays at 1e-6, now with a measured reason rather than a theoretical
  one, and §5.3 and the P2.16 entry both record that the 3.2M and 8M figures are simulated, not
  real runs.

VERIFY findings: **P2.16 carries no `VERIFY` markers.** The claims it rests on were checked
against the installed SB3 2.9.0 before being relied on:
- **`RunningMeanStd.__init__` sets `count = epsilon`, default 1e-4: matched**, and it is **not**
  `VecNormalize(epsilon=1e-8)`, which is the normalisation floor — a different number.
- **`_update_reward` is gated on `self.training` alone and `reset()` never updates `ret_rms`:
  matched** (`reset` zeroes `self.returns` and updates `obs_rms` only). This is what makes
  `ret_rms` the exact quantity and `obs_rms` the one carrying `n_envs` per `learn()` call.
- **`OnPolicyAlgorithm.collect_rollouts` advances `self.num_timesteps += env.num_envs`:
  matched**, on the same iteration, which is why the two sides track exactly.
- **An SB3 checkpoint's `data` entry is JSON carrying `num_timesteps`: matched** — read with
  `zipfile` + `json`, no policy construction and no torch import.

One contract stated rather than left implicit: when **no checkpoint zip exists** beside the
statistics (as several unit tests arrange), the pairing check cannot run and `load_vecnormalize`
loads unchecked. Every real caller loads the model from the same path moments later, so an
absent zip fails at once; a test pins the behaviour so it is a stated contract and not an
accident.

Decisions:
- Asked: whether P2.16 is a work item or an After Phase 2 step.
  Ritun: a numbered work item under §0.
- Asked: the naming scheme, the pairing check, what to do with old folders, the test and
  `--verify-run` changes, the doc corrections, and the blast radius.
  Ritun: approved as proposed, with no migration command, an explicit `--stats` instead, and
  the three additions recorded above.
- Asked (mid-item, by Ritun): add (d) `evaluate --verify` and (e) the full gate, before the doc
  edits.
  Both run; results above.

Spec corrections proposed and applied in this turn, all from the text Ritun approved in advance:
§5.3 (per-checkpoint naming, the pairing relation, the tolerance with the simulated-versus-real
drift note), §8 P2.12 and §8 P2.13 (what was actually implemented), the new §8 P2.16 entry, and
After Phase 2 step 8 (**requires P2.16**). `docs/RL_GYM_PHASE2_RESULTS.md` carries a visible
correction note rather than a silent rewrite; no P2.15 figure changed.

**Stopping here.** No commits made (§0).

## P2.17 — STARTED 2026-10-18 (session start)
Files I will touch: src/rl_gym/corpus.py, src/rl_gym/evaluate.py, train_sdpdp.py,
src/rl_gym/tools/phase2_run.py, src/rl_gym/tools/corpus_sweep.py,
docs/RL_GYM_HELDOUT_SPLIT.csv (new), tests/test_rl_gym_kpis.py, tests/test_rl_gym_env.py,
tests/test_rl_gym_baseline.py, the 12 moved demand files; then
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md, docs/RL_GYM_PHASE2_RESULTS.md.

Resume state: P2.16 committed (`b86360c`), tree clean, 615 tests passing as of P2.16.

This STARTED entry is written before the work per §0's interruption protocol; every other doc
edit waits until the verification passes, as Ritun directed.

Ritun's decisions on the proposal:
- **Split rule and seed `20261018` approved**, both lists; he reproduced the 12/14 independently.
- **No `split` column.** `docs/RL_GYM_EVAL_SEEDS.csv` stays byte-frozen (md5
  `559b836e7c61fb7dadd2e7bd9bc8891d`) because P2.14-P2.16 cite it as the frozen record. The
  labels go in a separate committed `docs/RL_GYM_HELDOUT_SPLIT.csv` (26 rows, `day,split`), and
  G4 applies to that file instead.
- `--final-test` approved; G1-G4 approved; `train()`'s pre-flight before `build_venv`; the
  report header line.
- `evaluation_days` -> `held_out_days` approved.
- **The file move is mine to do with plain `mv`, no git commands**; Ritun stages the two
  directories himself.
- **No full `phase2_run` gate.** The harness half only, on P2.16's final checkpoint, into a
  fresh out-dir; `kpi_report.txt` must be md5 `db34f5aea5f8cd59437fb2628c9534e0`.
  `--verify-run` covers the training-side changes.
- Spec (a), (c) and (e) approved, including the After Phase 2 step 2 contradiction; (b) and (d)
  to be shown as final prose before being written.
- The comment-only fix approved as part of P2.17, with the exact proposed text.
- Order: code and tests, then the move, then the five verifications, then the docs.

## P2.17 — DONE 2026-10-18 — awaiting Ritun's verification

Files changed:
- `src/rl_gym/corpus.py` — the split resolver, beside `training_day_files`: `VAL_DAY_DIR` /
  `TEST_DAY_DIR` / `TRAIN_DAY_DIR`, `HELD_OUT_DIRS` (**the one definition of the half -> directory
  map**), `validation_days`, `test_days`, `held_out_days`, `split_of_day` (resolved from the
  filesystem; raises on neither **and on both**), `day_dir_for` (G3, both directions on one code
  path), `read_split_file` / `check_split_file` (G4). Here rather than in `evaluate.py` so
  `train_sdpdp.py` and `phase2_run.py` reach it without importing the harness, and because
  `corpus` imports nothing heavier than csv/hashlib/json.
- `docs/RL_GYM_HELDOUT_SPLIT.csv` — **new**, 26 rows of `day,split`, 12 `val` + 14 `test`. The
  committed record of the decision; the directories stay the runtime truth, and G4 binds them.
- `src/rl_gym/evaluate.py` — `evaluation_days` **removed**, `held_out_days` imported from
  `corpus` instead of wrapped (a wrapper would be a second definition); `check_seed_file`
  re-derives over both halves and reports G4; `pairs_from_seed_file(split=)` (checks named days,
  selects when none are given); `build_greedy_scenario_parameters(split=)` with the directory
  **derived from the day**; `run_greedy_pair` takes the split in its task tuple;
  `run_greedy_pairs(split=)` checks every pair before the first simulation;
  `run_env_greedy_pair(split=)`; `resolve_pairs_split` (new) and `run_rl_pairs(split=)` replacing
  `day_dir=`; `report_header` (provenance); `format_report(header=)`; `--validation` /
  `--final-test` mutually exclusive and required (G1); `verify()` now **15 checks**.
- `train_sdpdp.py` — `check_eval_pairs_split` (new), called from `train()` **before
  `build_venv`**; `build_eval_venv`'s `eval_day_dir` default `corpus_eval` -> `corpus_val`;
  `_check_reload_determinism` resolves 2024-06-20's directory rather than naming it; the
  `corpus` import. Plus the **comment-only fix**: the `STATS_PAIRING_TOL` comment and
  `check_statistics_pairing`'s docstring no longer claim the pairing holds with zero drift, and
  both now carry P2.16's measured 1.8e-12 at 11,900 timesteps.
- `src/rl_gym/tools/phase2_run.py` — `HARNESS_SPLIT = "val"`, threaded through
  `pairs_from_seed_file`, `run_greedy_pairs` and `run_rl_pairs`; the half in the console line and
  in `p215_figures.json`. **`kpi_report.txt` deliberately keeps no provenance header**, with a
  comment saying why: its md5 is a pinned artifact across P2.15, P2.16 and P2.17.
- `src/rl_gym/tools/corpus_sweep.py` — `SWEEP_DIRS` gains `corpus_val`, the `dir` legend gains
  `c_val`. Without this the sweep CLI would have refused to start (`expected 127 kept days`, it
  would have found 115), and **no test covered it** — it would have surfaced only when someone
  re-ran P2.4.
- `tests/test_rl_gym_kpis.py` — `TestHeldOutSplit` (12) and `TestSplitGuardsOnTheRunPaths` (7);
  the two `evaluation_days()` call sites renamed; 2024-08-13's expected `day_dir` is now
  `corpus_val`.
- `tests/test_rl_gym_env.py` — `test_a_day_from_the_other_split_is_rejected` (4 sub-cases,
  replacing `test_training_day_is_rejected_from_corpus_eval`);
  `test_the_corpus_is_unchanged_by_the_held_out_split` (new); `TestEvalPairsRotation` and four
  config tests moved to `corpus_val`; `test_unknown_day_in_eval_pairs_raises` now asserts the
  **unknown** day is named, so it can no longer pass for the wrong reason.
- `tests/test_rl_gym_train.py` — `TestTrainingTimeEvaluationStaysOnValidation` (7), including one
  that patches `build_venv` to fail loudly, so the pre-flight's position is measured rather than
  asserted.
- The 12 demand files, moved `corpus_eval/` -> `corpus_val/` with plain `mv` (§0, P2.2's
  precedent); Ritun stages the two directories.
- `docs/SDPDP_GYM_SPEC_v2.md`, `docs/RL_GYM_PHASE2_RESULTS.md`, `docs/RL_GYM_PROGRESS.md`.

The split, at seed **20261018**: validation 2024-01-11, 02-07, 02-27, 03-19, 04-17, 05-23,
06-20, 07-31, 08-13, 08-15, 09-04, 10-01 (Tue 4 / Wed 4 / Thu 4); test 2024-01-30, 02-08,
03-20, 04-09, 04-11, 05-07, 05-15, 06-12, 07-09, 07-25, 08-28, 09-12, 10-09, 10-24
(Tue 4 / Wed 5 / Thu 5). Every month in both halves. Ritun reproduced both lists independently
before approving.

Verification — all five passed, in the order Ritun set:

1. **The full suite: 642 tests, 211.6 s, OK** (615 before; +27). **The P1.10 gate 8/8**, both
   byte comparisons, run separately to report it. Re-run after the late `evaluate.py` import fix
   below — the first pass (216.4 s, also OK) predated it, which is P2.15's lesson applied.
2. **`python train_sdpdp.py --verify-run` -> 24/24 in 8.3 min**, exit 0. The three evaluations
   each covered all four `VERIFY_EVAL_PAIRS` out of `corpus_val/`, the second in the rotated
   order; the reloaded checkpoint reproduced its 15 deterministic actions on (2024-06-20, 42)
   now read from `corpus_val/`.
3. **`python -m src.rl_gym.evaluate --verify` -> 15/15**, exit 0 (13 before). Both byte
   comparisons hold with the reference day read out of `corpus_val/`:
   `1_user-stats.csv` == `docs/baseline_user_stats.csv` and `2-0_op-stats.csv` ==
   `docs/baseline_op_stats.csv`, for stock **and** env-driven greedy, and D9's premise with no
   differing KPI column. The two new checks: the 26 committed labels agree with the directories,
   and G3 refuses in both directions. The reference directory was
   `53879ea79cf211d700f670dee1173dd5` / `ded74ef39a274397c921c29f128f6950` before and after.
4. **One `--validation` greedy run**, exit 0: `--validation --greedy --days 2024-09-04
   --seeds 1` printed `half: val (corpus_val/)` and wrote a report whose Provenance block reads
   `half: **val** (corpus_val/, every choice is made here)`. Its output directory was removed
   afterwards through `output_dir_for`, asserting first that the path is not the reference run's
   and that the basename starts with `greedy_` (trap 1). The three guards were also exercised
   from the CLI: no half given -> argparse error naming both options; 2024-06-20 under
   `--final-test` -> refused, naming it a **val** day; 2024-01-30 under `--validation` ->
   refused, naming it a **test** day.
5. **The harness check -> `kpi_report.txt` md5 `db34f5aea5f8cd59437fb2628c9534e0`**, 3/3 in
   7.2 min, exit 0, into `runs/p217_check` — P2.15's published figure, byte for byte, on
   P2.16's `model_ep00047.zip`. Nothing was altered: all nine files in
   `runs/p216_gate/checkpoints/` plus both reference CSVs have **identical md5s before and
   after** (11 compared, 0 changes), and `runs/p215/` and `runs/p215b/` still carry
   `vecnormalize.pkl` `9cee9181d8a6df6b24595b4e6efd966d`. `p215_figures.json` is not written in
   `--harness-only` mode (pre-existing), so the half is in `runs/p217_check/console.log`:
   `10 pair(s) on the val half`.

Data checks run before and after the move:
- **The 12 files' md5s are identical before and after** (12 compared, 0 changes) — the move
  changed each file's directory and nothing else.
- **101 / 12 / 14, 127 kept days, the three directories pairwise disjoint** — now a unit test.
- **`verify_corpus(corpus/)` still passes**, `corpus_hash` `6b232cf105d05ad3…` unchanged, so
  the arrival baseline, `corpus_manifest.json` and `baseline_hash` are untouched and trap 16
  does not fire. The manifest records training files only, which is why a held-out move is
  invisible to it.
- **`thursday/` untouched**: `2024-06-20.csv` `2ad73f37ce40dac2eade120470bf7e8e`,
  `2024-01-18.csv` `bd18ecf3e024e67878c564961972e067`.
- **`docs/RL_GYM_EVAL_SEEDS.csv` is byte-frozen** at md5 `559b836e7c61fb7dadd2e7bd9bc8891d`,
  and all 260 rows re-derive identically over `held_out_days()`. A test pins both that md5 and
  the md5 of the three seed columns, `36599d9aeb886dc4b1055d777565069d` — the second survives
  any later annotation and still fails on a single changed seed.

VERIFY findings: **P2.17 carries no `VERIFY` markers.** The claims it rests on were checked
before being relied on:
- **The seed file survives the split: checked by running it**, not reasoned about. Re-deriving
  over the sorted union of the two halves reproduces all 260 rows, because `derive_eval_seeds`
  consumes one bulk draw row-major over `days` **in sorted order** and a union of the two
  directories sorts to exactly the original 26-day list.
- **Every month's held-out days have distinct weekdays: matched**, and it is load-bearing —
  it is what makes "pick a weekday" name a unique day inside a month. A consequence of §2.9's
  own rule taking weekdays in Tue/Wed/Thu order.
- **The P1.10 gate never reads a corpus directory: matched.** `tests/test_rl_gym.py` builds the
  env with **no `day_dir`**, so it reads the scenario row's `day_dir_name = thursday` /
  `rq_file = 2024-06-20.csv` (`constant_config_depot_cali_sc_1.csv:9-10`). So the gate and both
  byte baselines are structurally outside the split, not incidentally unaffected.
- **No KPI reads a day's directory: matched.** `kpis.kpi_row`'s fields and
  `format_per_run_table`'s columns are `policy, day, seed`, `METRICS` and `unclassified`. That
  is why `kpi_report.txt`'s md5 could be expected to hold, and it did.
- **`build_eval_venv`'s default is `train()`'s only control over the callback's directory:
  matched** — `train()` calls it as `build_eval_venv(cfg, eval_pairs, n_eval_workers)` with no
  directory argument, so changing the default is sufficient, and a test pins the default by
  signature rather than by behaviour.
- **`train()` builds the training venv before `build_eval_venv`: matched**
  (`build_venv` at the top, `build_eval_venv` inside the `eval_pairs` branch), which is why the
  pre-flight is beside `check_config` and not inside `build_eval_venv` — a raise there would
  orphan the training workers.

**One defect of my own, found by the verification and not by the tests.** `verify()` called
`read_split_file` without importing it into `evaluate.py`, so `evaluate --verify` died with a
`NameError` at check 3 after two checks had passed. The unit tests did not catch it because they
call `corpus.read_split_file` directly and **`verify()` has no unit test** — it is the committed
command, which is exactly why §0 has it re-run. Fixed by adding the import. I then wrote a short
AST pass over all five edited modules looking for the same class of error — a loaded name that is
not local, global, imported or a builtin — and it reports nothing but `__file__` in each. Worth
recording: the `finally` block still printed its reference-directory check on the raise path, so
the trap-1 guard held even while the command was failing.

Two things worth carrying:
- **The gate report keeps no provenance header, deliberately.** `evaluate`'s CLI reports gain
  one, because those are the tables that get filed and read later; `phase2_run`'s
  `kpi_report.txt` does not, because its md5 is pinned by three work items and a header would
  have retired that check silently. The asymmetry is commented at both ends.
- **`corpus_sweep` was the one place with no test to catch the split.** Its CLI asserts 127
  kept days, so it would have refused to run rather than produce a wrong report — a guard that
  fails loudly, which is the good case, but it was found by grep rather than by the suite.

Decisions:
- Asked: the split rule, the seed, the data change, where each half is used, the guards, the
  tests, and spec text (a)-(e).
  Ritun: approved, with one change — **no `split` column**: `docs/RL_GYM_EVAL_SEEDS.csv` stays
  byte-frozen because P2.14-P2.16 cite it as the frozen record, and the labels go in a separate
  `docs/RL_GYM_HELDOUT_SPLIT.csv` with G4 applied to it. Also: `--final-test` approved; the move
  by plain `mv` with him staging; **no full gate re-run**, the harness half only against
  P2.16's final checkpoint; and (b) and (d) to be shown as prose before being written.

Spec corrections proposed and applied in this turn, all from text Ritun approved: §2.9's
preamble and table (four directories, 12 and 14), the "Held-out days (26)" heading and the
pointer to the split block, 2024-06-20's corpus copy now in `corpus_val/`, "the four corpus
directories are disjoint"; §8 P2.2's "26 held-out files"; §8 P2.3's `day_dir` note and its
verification steps 2 and 4; §8 P2.13's `corpus_val` with the reason; §8 P2.14's two `day_dir`
overrides and D9's result line; §8 P2.15's five days marked validation; §8 After Phase 2 step 2
(**the contradiction fixed**: validation days come out of the held-out 26, not the training
split). `docs/RL_GYM_PHASE2_RESULTS.md` criterion 6 carries a note rather than a rewrite; no
P2.15 figure changed.

**Still to write, held for Ritun's sign-off:** §2.9's split block **(b)** and the §8 P2.17 entry
**(d)**, shown as final prose in this turn's report. Everything else is applied.

**Stopping here.** No commits made (§0).


---

## P2.18 — STARTED 2026-10-19
Files I will touch: src/rl_gym/offline/build_arrival_baseline.py, src/rl_gym/corpus.py,
src/rl_gym/observers.py, src/rl_gym/gym_env.py, train_sdpdp.py, src/rl_gym/evaluate.py,
src/rl_gym/tools/phase2_run.py, src/rl_gym/callbacks.py,
data/rl_gym/example_network/arrival_baseline.csv,
data/rl_gym/example_network/corpus_manifest.json, tests/test_rl_gym_baseline.py,
tests/test_rl_gym_observers.py, tests/test_rl_gym_env.py, tests/test_rl_gym_train.py,
docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md, docs/RL_GYM_PHASE2_RESULTS.md

## P2.18 — DONE 2026-10-19 — awaiting Ritun's verification

Files changed (17, all from the STARTED list):

Code — `src/rl_gym/corpus.py` (`BASELINE_COLUMNS[0]` -> `"weekday"`, a string through
`canonical_baseline_text` and `read_baseline`, module docstring);
`src/rl_gym/offline/build_arrival_baseline.py` (`compute_baseline` groups by weekday and
centres the sd on each day's own weekday curve; rows emitted in Tue/Wed/Thu order;
diagnostics `days_per_weekday` beside `days_per_month`; `main()`'s print; docstring);
`src/rl_gym/observers.py` (`ArrivalBaseline` keyed by weekday, `self.months` ->
`self.weekdays`, `expected`/`z` take a weekday; `GlobalStateObserver.set_episode_month` ->
`set_episode_weekday`, `_month` -> `_weekday`; new `layout_fingerprint`);
`src/rl_gym/gym_env.py` (the `set_episode_weekday` call, and `observation_contract`);
`train_sdpdp.py` (`OBSERVATION_CONTRACT_FIELDS`, `contract_env_cfg`,
`current_observation_contract`, `verify_artifact_contract`; the contract recorded in
`train()`'s checkpoint metadata off `venv.get_attr`; the resume pre-flight; four new
`--verify-run` checks); `src/rl_gym/evaluate.py` and `src/rl_gym/tools/phase2_run.py` (the
guard beside `verify_statistics_pairing`); `src/rl_gym/callbacks.py` (docstring).

Data — `data/rl_gym/example_network/arrival_baseline.csv` and `corpus_manifest.json`,
regenerated together. 4,482 rows; `baseline_hash`
`5638cb266b546154…` -> `a6f3c3824794ec75…`; `baseline_rows` 14940 -> 4482. **`corpus_hash`
unchanged** at `6b232cf105d05ad3…` and `month_vocab` kept (P2.19 removes it).

Tests — `tests/test_rl_gym_baseline.py` (`TestMonthOverWeekday` -> `TestWeekdayOverMonth`,
rewritten; new `TestWeekdayBaselineIsRecentred`; the weekday column, the row order, the
inflation test's group, and a derived tamper index);
`tests/test_rl_gym_observers.py` (the `write_baseline` fixture keyed by weekday with a
per-weekday level, 8 `set_episode_month` call sites, the off-grid lookup);
`tests/test_rl_gym_env.py` (new `TestObservationContract`, 10 tests; the weekday injection;
a new test pinning that `_episode_month` still feeds the request block);
`tests/test_rl_gym_train.py` (the contract in the checkpoint metadata; new
`TestResumeChecksTheObservationContract`, 3 tests).

Docs — `docs/SDPDP_GYM_SPEC_v2.md` (§5.2's `arrivals_expected_*` row, sd bullet and injection
bullet; §8 P2.6's subsection rewritten as "Why weekday, not month" with the old "Known bias"
paragraph deleted; P2.6's and P2.11's verification lines; the new §8 P2.18 entry; After Phase 2
step 4 rewritten as closed; §10's last bullet split and reversed; the two retired md5 pins
annotated in P2.16 and P2.17); `docs/RL_GYM_PHASE2_RESULTS.md` (a block saying the report is
not reproducible from P2.18 on, and why, with the figures standing as the record);
`docs/RL_GYM_PROGRESS.md`.

Verification — all eight, in the order Ritun set, plus the re-centring test:

1. **The full suite: 663 tests, 218.1 s, OK** (642 before; +21). Run **twice**: 214.8 s on the
   first pass and re-run after the four late `--verify-run` checks landed, which is P2.17's
   lesson applied. **The P1.10 gate 8/8** separately, 43.7 s, both byte comparisons —
   `1_user-stats.csv` == `docs/baseline_user_stats.csv` and `2-0_op-stats.csv` ==
   `docs/baseline_op_stats.csv`. The gate reads `thursday/2024-06-20.csv`, a Thursday, so it
   exercises the new lookup; it passing is what says the four redefined features perturbed no
   simulation output (trap 14).
2. **`build_arrival_baseline --check` passes** on the regenerated pair: 101 training days,
   747 minutes, 4,482 rows, `days per weekday {'Tue': 35, 'Wed': 33, 'Thu': 33}`, "the
   committed baseline and manifest match a fresh build, and agree with each other".
3. **The old `baseline_hash` no longer verifies.** `5638cb266b546154…` against the committed
   `a6f3c3824794ec75…`, and `verify_baseline` with a manifest still carrying the old value
   raises, naming `4482 rows found, 14940 expected`.
4. **An unknown weekday raises at `reset()`.** `2024-06-22` (a Saturday) -> `parse_day_stem`
   gives `('Sat', 6)` and reset raises naming the vocabulary; a non-ISO stem -> `(None, None)`
   and reset raises. Both from the **request** block's guard, which runs first in `reset()`;
   the global block's own guard was exercised directly on a real env and refuses `None`,
   `"Sat"`, `"Mon"`, `6` and `"thu"`, accepting only `"Thu"`. The Saturday file was a copy of a
   `corpus_val/` day under a Saturday name — `corpus_eval/` was not read.
5. **`python -m src.rl_gym.evaluate --verify` -> 15/15**, exit 0. Both byte comparisons hold for
   stock and env-driven greedy, D9's premise holds with no differing KPI column, and the
   reference directory was `53879ea79cf211d700f670dee1173dd5` /
   `ded74ef39a274397c921c29f128f6950` before and after.
6. **`python train_sdpdp.py --verify-run` -> 28/28 in 8.6 min**, exit 0 (24/24 before; the four
   new checks are the contract's write path). It recorded
   `{'baseline_hash': 'a6f3c38247…', 'obs_layout_fingerprint': '353882d00f…',
   'observation_length': 139, 'position_encoding': 'latlon', 'version': 1,
   'wait_normalizer_s': 1500.0}`, which equals what `current_observation_contract` derives; the
   guard accepts the run's own final checkpoint and refuses it once `baseline_hash` is moved,
   naming both values.
7. **The guard refuses `runs/p216_gate/checkpoints/model_ep00047.zip` at all three call sites**,
   each before any venv: `phase2_run --harness-only` (exit 1, after printing its header and
   before a single greedy simulation), `evaluate --validation --rl`, and `train(...,
   resume_from=...)` with `build_venv` patched to fail loudly — which proves the position rather
   than asserting it. The message names the file, says it predates P2.18, says which four
   features were re-defined and why an old policy would read them as if nothing had changed,
   and says there is no migration and no override.
8. **Nothing was altered by any of it.** `runs/p216_gate/checkpoints/` — four `.zip`s and
   `run_metadata.json` — plus `docs/baseline_user_stats.csv`, `docs/baseline_op_stats.csv` and
   `docs/RL_GYM_EVAL_SEEDS.csv` (`559b836e7c61fb7dadd2e7bd9bc8891d`) all carry their committed
   md5s after every refusal and every run above.

**The re-centring test, which is the one check nothing else would make.** A weekday mean paired
with a month-centred sd **passes `--check`** (it compares a fresh build against the committed
pair, so it compares the defect with itself) and passes the pooled-sd test (a month-centred sd
replicated across three weekday rows is still one sd per `(minute, window)`), while giving a
wrong `z` at every decision of every episode. `TestWeekdayBaselineIsRecentred` pins it directly:
the committed sd equals the residual spread about each day's own weekday curve at all 1,494
`(minute, window)` points, and at t = 55440, W = 30 it is **7.6205** against the month-centred
**10.1478**.

Figures — every one of Ritun's confirmed, none refuted. Measured over `corpus/` and
`corpus_val/` only; `corpus_eval/` was not read in code, tests or scripts:

| | expected | measured |
|---|---|---|
| days per weekday | Tue 35, Wed 33, Thu 33 | Tue 35, Wed 33, Thu 33 |
| baseline rows | 4,482 from 14,940 | 4,482 from 14,940 |
| sd mean, W=30 / W=60 | 4.750 -> 5.198 / 7.042 -> 8.158 | 4.7503 -> 5.1984 / 7.0416 -> 8.1578 |
| sd max, W=30 / W=60 | 10.148 -> 9.192 / 13.616 -> 12.796 | 10.1478 -> 9.1916 / 13.6161 -> 12.7964 |
| sd at t=55440, W=30 | 10.148 -> 7.620 | 10.1478 -> 7.6205 |
| minutes with sd < 1.0 | W=30 6->2, W=60 5->2 | 6->2, 5->2 |
| one sd exactly 0 | t=25200 | t=25200, both windows, both tables |
| standing z, W=30 | Oct ~ +0.69, Aug ~ -0.35 | Oct +0.6874, Aug -0.3472 |
| observation length | 139 unchanged | 139, 44 named features |
| validation rms, W=30 | 5.731 / 5.698 / 5.294 | 5.731 / 5.698 / 5.294 |
| validation rms, W=60 | 9.015 / 9.003 / 7.922 | 9.015 / 9.003 / 7.922 |

Two notes on reading them. **The sd < 1.0 counts are grid minutes, not CSV rows** — one sd
serves all three weekday rows of a minute, so as rows it is 60 -> 6 and 50 -> 6; Ritun's counts
match grid minutes exactly. And **t = 55440 is the sharpest probe for a mechanical reason**: at
15:24 the weekday means are Tue 20.63 / Wed 38.79 / Thu 23.21, an 18-arrival spread the
month-centred residual carries as noise, and it is also the month table's own W=30 maximum. The
new maximum, 9.1916, sits at t = 58140.

**The validation RMSE, as an observation and not a test.** Fitting all three baselines on
`corpus/` alone and scoring the 12 validation days: pooled 5.731, weekday 5.698, month 5.294 at
W=30; 9.015 / 9.003 / 7.922 at W=60. **Month predicts better on both windows**, and weekday
barely improves on no conditioning at all. No test asserts an ordering here — the spec records
it in §8 P2.6 — and `TestWeekdayOverMonth` deliberately keeps the two in-sample figures that
also favour month (4.75 against 5.20), with the message changed from "conditioning on month must
beat weekday" to "month still fits better averaged over the day", so the trade stays visible
rather than being quietly dropped.

VERIFY findings — **P2.18 carries no `VERIFY` markers**, and five claims were checked before
being relied on:

- **`SDPDPAssignmentEnv.__init__` builds no simulation: confirmed, and load-bearing.** Measured
  at 67 ms with no routing engine loaded — `load_simulation_environment` is in `reset()`. This
  is what lets the contract pre-flight construct a real env in process and refuse before any
  `SubprocVecEnv` exists, so P2.16's "a refusal must orphan no workers" is kept for free rather
  than by a second derivation of the fields.
- **`kpis.month_of` does not depend on `_episode_month` or the summary's `month`: DIFFERED from
  the premise given.** It is `str(day)[:7]`, and `aggregate(by="month")` keys off `r["day"]`, so
  it would survive their removal. They stay for stronger reasons: the request block's `month_*`
  one-hot (10 of the 139 features, until P2.19), `tools/corpus_sweep.py:247`'s report column,
  and the test pinning `episode_summary()["month"]`. Corrected in the P2.18 entry, and a new
  test pins the dependency where it actually is.
- **The layout fingerprint does not move in this item: confirmed, and reported rather than
  discovered later.** Same names, same widths, so `baseline_hash` alone catches P2.18 and the
  fingerprint earns its keep at P2.19 (139 -> 129). A test asserts both directions, including
  that `position_encoding="relative"` and `wait_normalizer_s=900` leave the fingerprint
  identical — which is the reason those two are separate recorded fields.
- **`--check` cannot catch a mis-centred sd: confirmed by reading what it compares.** It hashes
  a fresh build against the committed pair, so a defect present in the builder is present on
  both sides. Hence the direct test.
- **The `.zip` sort order and the hash purity: checked by construction.** Sorting
  `canonical_baseline_text` lexically on the weekday name keeps the hash free of any ordering
  table, and the builder emits Tue/Wed/Thu so the file still reads in calendar order; a test
  pins the file order by vocabulary index and another pins that the hash survives a CRLF
  round trip.

One defect of my own, found by the verification rather than the tests:
`test_an_unknown_month_or_minute_raises_rather_than_returning_zero` kept passing after the
rename, but **for the wrong reason** — its off-grid case was `expected(6, 25230, 1800)`, and the
`6` now fails as a weekday before the minute is ever looked at, so the off-grid branch was no
longer exercised. Rewritten to use a weekday the table covers for the off-grid probe, and to
check the unknown-weekday cases separately, including `6` as the stale-caller case. Found by
grepping the edited modules for surviving month literals, not by a red test.

Decisions:
- Asked: the four concerns (§10 and After Phase 2 step 4 forbidding this item; P2.18 not being
  step 4's additive form, with month predicting better out of sample; the `kpis.month_of`
  premise; the retired md5 pin), the row-order option, the escape hatch, and whether
  `position_encoding` / `wait_normalizer_s` go in the fingerprint or in separate fields.
  Ritun: proceed on all four, rewriting §10 and step 4 in this item and recording the
  "a month-conditioned table is itself a month code" reason in the entry; the recommended
  row-order option (Tue/Wed/Thu in the file, lexical inside `canonical_baseline_text`); **no
  escape hatch**, with `runs/p215`, `runs/p215b` and `runs/p216_gate` accepted as unevaluable;
  separate recorded fields, with every refusal naming the field, both values and the checkpoint
  path; the subsection rewritten in place in §8 P2.6; and **no new md5 pin until after P2.19**,
  since P2.19 changes the observation again.
- Asked: the §8 P2.18 entry and the rewritten subsection, as prose.
  Ritun: approved both as written.

**Stopping here.** No commits made (§0).

---

## P2.19 — STARTED 2026-10-19
Files I will touch: src/rl_gym/observers.py, src/rl_gym/corpus.py,
src/rl_gym/offline/build_arrival_baseline.py, src/rl_gym/gym_env.py, train_sdpdp.py,
src/rl_gym/rolling_stats.py, data/rl_gym/example_network/corpus_manifest.json,
tests/test_rl_gym_observers.py, tests/test_rl_gym_env.py, tests/test_rl_gym_baseline.py,
tests/test_rl_gym_train.py, docs/SDPDP_GYM_SPEC_v2.md, docs/RL_GYM_PROGRESS.md,
docs/RL_GYM_PHASE2_RESULTS.md

Contract recorded at c9438a6, before any edit, as the "before" a test pins:
obs_layout_fingerprint 353882d00f0e1184e48fff437aca9e5d92c28df546b8342b03d3b16f2b33bae5,
observation_length 139, baseline_hash a6f3c3824794ec75ad4e5efe564de3348323f0731d5fa71e00996cf8ba23528b
(unchanged by this item), position_encoding latlon, wait_normalizer_s 1500.0.
Suite at c9438a6: 663 tests, OK. arrival_baseline.csv md5 3659dd90b729e32c591f588d32423427.

## P2.19 — DONE 2026-10-19 — awaiting Ritun's verification

Files changed (14, all from the STARTED list):

Code — `src/rl_gym/observers.py` (`RequestObserver` loses the `month` one-hot, the
`month_vocab` parameter, `self.month_vocab` and `self._month_index`; `set_episode_day` takes
the weekday only and still raises at `reset()`; the empty/duplicate-vocabulary check and the
"no episode day" `RuntimeError` are weekday-only; class docstring 24 -> 14; module docstring
139 -> 129, `24 request` -> `14 request`; `layout_fingerprint`'s docstring names P2.19 as the
first item it caught, with both fingerprints, and 44 names -> 43);
`src/rl_gym/corpus.py` (`load_manifest`'s required keys drop `month_vocab`);
`src/rl_gym/offline/build_arrival_baseline.py` (`MONTH_VOCAB`, the training-day month check,
the manifest key and the `--check` key comparison all removed; new `FORBIDDEN_MANIFEST_KEYS`
and the `--check` test that uses it; module docstring);
`src/rl_gym/gym_env.py` (the `RequestObserver` construction, the `set_episode_day` call,
`parse_day_stem`'s docstring, the `_episode_month` comment, `_check_finite`'s docstring
139 -> 129, and a P2.19 paragraph on the `observation_contract`);
`train_sdpdp.py` (the no-contract refusal message and `verify_artifact_contract`'s docstring,
both of which stated 139 as the current length);
`src/rl_gym/rolling_stats.py` (the stale scale figure, see below).

Data — `data/rl_gym/example_network/corpus_manifest.json` regenerated; the whole diff is the
12 removed `month_vocab` lines. `arrival_baseline.csv` was rewritten by the same `write_both`
call and is **byte-identical**.

Tests — `tests/test_rl_gym_observers.py` (`TestRequestObserver` 24 -> 14; the month one-hot,
the unknown-month cases and the `month_vocab` arguments gone; new
`test_the_setter_no_longer_takes_a_month`);
`tests/test_rl_gym_env.py` (`REQUEST_BLOCK` 14, `OBS_LEN` 129, the `FINGERPRINT_P218` /
`FINGERPRINT_P219` / `OBS_LEN_P218` literals, the one-hot test, the month-is-reporting test,
the fingerprint and contract assertions; new `test_no_feature_name_mentions_the_month`,
`TestNoMonthDependencyLeft` and `test_the_guard_refuses_a_P2_18_era_checkpoint`);
`tests/test_rl_gym_baseline.py` (the `MONTH_VOCAB` import and manifest-key assertion gone; new
`test_the_committed_manifest_carries_no_month_vocabulary` and
`test_check_refuses_a_manifest_that_still_carries_month_vocab`);
`tests/test_rl_gym_train.py` (139 -> 129 in three places).

Docs — `docs/SDPDP_GYM_SPEC_v2.md` (§5.2's length, block table, the `month_*` row, the
vocabulary bullet, "Not in the observation", the non-finite message's count, §8 P2.3's
weekday/month sentence, P2.6's new known-limitation paragraphs and its manifest pointer,
P2.9's "+24", P2.11's length pointer, three P2.18 pointers, and the new §8 P2.19 entry);
`docs/RL_GYM_PROGRESS.md` (this entry); `docs/RL_GYM_PHASE2_RESULTS.md` (the opening block's
replacement md5 pin).

### What this item is

Month leaves the observation entirely. Request block 24 -> **14**, observation 139 -> **129**
at `K = 8`; the weekday one-hot (3) stays. Since P2.18 the baseline no longer carries month, so
**no feature encodes the calendar month any more.** `delta_cfv` is still at `obs[8:16]` --
the request block sits after the candidate block, so nothing before it moves.

The contract, recorded off `c9438a6` before any edit and now:

| | P2.18 (`c9438a6`) | P2.19 |
|---|---|---|
| `obs_layout_fingerprint` | `353882d00f0e1184e48fff437aca9e5d92c28df546b8342b03d3b16f2b33bae5` | **`1a9c1144963b5402fc5822254815b072c74a502d04c29cf891ee9a10e1b2d96c`** |
| `observation_length` | 139 | **129** |
| named features | 44 | **43** |
| `baseline_hash` | `a6f3c382…` | `a6f3c382…` unchanged |
| `corpus_hash` | `6b232cf1…` | `6b232cf1…` unchanged |
| `arrival_baseline.csv` md5 | `3659dd90…` | `3659dd90…` byte-identical |
| contract `version` | 1 | 1 |

`version` stays 1: no field is added, removed or re-typed -- only two values move. The format
did not change, so nothing justifies bumping it.

### Everything that reads the month, and which side it is on

Observation, and therefore removed: `RequestObserver`'s one-hot, `month_vocab` and
`_month_index`; the `_episode_month` argument `gym_env` passed to `set_episode_day`;
`load_manifest`'s required `month_vocab`; the builder's `MONTH_VOCAB`, its training-day month
check, the manifest key and the `--check` comparison.

Reporting, and therefore kept: `parse_day_stem`'s second return value; `_episode_month` and
`episode_summary()["month"]`; `tools/corpus_sweep.py:247` and `:472`'s report column; the KPI
report's "By month" level (`kpis.month_of` + `kpis.aggregate`, `evaluate.py:692`, `:860`,
`:862`) -- which reads `str(day)[:7]` and never touched `_episode_month`; and the builder's
`days_per_month` print, which is a description of the corpus in the build report rather than an
input. `src/ReplayFromResult.py:612`'s `today.month` is an unrelated wall-clock date.

### Why `--check` needed a forbidden-key test

**This item moves neither hash.** `corpus/` is untouched and the baseline is byte-identical, so
a P2.18 manifest and a P2.19 manifest have the same `corpus_hash` and the same `baseline_hash`,
and every other `--check` comparison passes on the stale one. The removed key is the only thing
that distinguishes them, and a comparison loop only sees the keys it names -- so without an
explicit check a stale manifest passes silently. Verified in both directions: the fresh pair
exits 0, and the same pair with `month_vocab` put back exits 1 naming the key, P2.19 and the
rebuild command. No runtime raise was added, by the judgement call Ritun approved: online the
key is simply unread, so a stale manifest is inert there.

### VERIFY findings

- **Observation length 129, request block 14** -- matched: `(129,)` observation space, 43 named
  features, `96 + 14 + 19`, the layout tiling `[0, 129)` with no gap or overlap.
- **`delta_cfv` still at `obs[8:16]`** -- matched, `slice(8, 16, None)`.
- **No layout name containing "month"** -- matched, and a test now asserts the substring rather
  than the exact name, so a reintroduced `month_sin` or `month_idx` would fail too.
- **`arrival_baseline.csv` byte-identical, both hashes unchanged** -- matched; md5
  `3659dd90b729e32c591f588d32423427` before and after, and `git diff --stat data/` shows only
  the manifest.
- **The guard refuses a P2.18-era checkpoint naming both fields and not `baseline_hash`** --
  matched; message quoted below.
- **An unknown weekday still raises at `reset()`** -- matched; `None`, `"Mon"`, `"Sat"`, `""`,
  `"thu"` and a bare `6` all raise from `set_episode_day`.
- **The known-limitation figures Ritun supplied** -- all eight recomputed over `corpus/` and
  `corpus_val/` only and **all matched**: Wed 44.40 / 21.25 (25 and 8 days), Tue 20.78 / 20.12,
  Thu 24.04 / 20.14, 2024-02-21 at 22, Wednesday daily totals 475.8 / 446.8, the table's 38.79
  with sd 7.62, the summer-Wednesday mean z of -2.30, and 2024-07-31 at 15 with z -3.12. Two
  details added: the Tue/Thu split is 27/8 and 26/7 days (only Wednesday's was stated), and
  2024-02-21 is **tied** for fifth-lowest of the 33 Wednesdays with 2024-08-14, both at 22 --
  the wording Ritun corrected.
- **`corpus_eval/` was not read**, in code or by hand, for any of the above.

### Three stale P2.18 figures corrected, all comments

`rolling_stats.py`'s scale note said *"The busiest (month, minute) in P2.6's baseline averages
73.7 arrivals in a 60-minute window and reaches about 115 at +3 SD"* -- of a table that has had
no month buckets since P2.18. Re-measured against the committed weekday table: the busiest
**(weekday, minute)** is Wednesday at t = 56640, **66.7** at `W = 60`, about **104** at +3 SD.
The argument it supports (roughly 200 events a window, so scanning beats indexing) is unchanged.
Grepping for the same class of leftover found two more, both saying the baseline has "month
means": `gym_env.py`'s trap-16 comment and `corpus.py`'s `verify_corpus` docstring. Both now say
"weekday means". Flagged in the proposal and approved; no behaviour touched by any of the three.

### Verification

**1. The full suite** — `python -m unittest discover -s tests`: **669 tests, OK**, 225.6 s.
663 at `c9438a6`; the six added are `test_the_setter_no_longer_takes_a_month`,
`test_no_feature_name_mentions_the_month`,
`TestNoMonthDependencyLeft.test_an_untrained_month_resets_and_observes`,
`test_the_guard_refuses_a_P2_18_era_checkpoint`,
`test_the_committed_manifest_carries_no_month_vocabulary` and
`test_check_refuses_a_manifest_that_still_carries_month_vocab`. Nothing was deleted; several
were renamed for the new widths.

**2. The P1.10 gate, byte for byte** — `python -m unittest tests.test_rl_gym`: **8 tests, OK**,
43.8 s. `test_user_stats_matches_baseline_byte_for_byte` and
`test_op_stats_matches_baseline_byte_for_byte` both pass, so the narrower vector perturbed no
simulation output (trap 14). Greedy reads `delta_cfv` and `is_valid`, both before the request
block, which is why a width change there could only have broken it through a side effect.

**3. The artifacts.**

    $ python -m src.rl_gym.offline.build_arrival_baseline --check
    training days 101 | minute grid 747 | windows [1800, 3600] | rows 4482
    days per weekday {'Tue': 35, 'Wed': 33, 'Thu': 33}
    days per month   {1: 9, 2: 10, 3: 10, 4: 10, 5: 11, 6: 9, 7: 10, 8: 10, 9: 10, 10: 12}
    corpus_hash   6b232cf105d05ad3ccc6c9121e845dace88e406471e3bbd04286edc5dabb85a3
    baseline_hash a6f3c3824794ec75ad4e5efe564de3348323f0731d5fa71e00996cf8ba23528b
    the committed baseline and manifest match a fresh build, and agree with each other

`arrival_baseline.csv` md5 **`3659dd90b729e32c591f588d32423427`** both at `c9438a6` (via
`git show`) and after the rebuild — byte-identical. `git diff --stat data/` is one file,
`corpus_manifest.json`, 12 deletions, and the diff is exactly the `month_vocab` block.
`baseline_hash` and `corpus_hash` as above, unmoved. With `month_vocab` put back into a copy of
the manifest, `--check` exits **1**:

    MISMATCH:
      manifest carries 'month_vocab', which this builder no longer writes: removed in P2.19
      with the request block's `month` one-hot; a manifest carrying it was built before that
      and is stale, even though corpus_hash and baseline_hash are unchanged by P2.19.
      Rebuild it with `python -m src.rl_gym.offline.build_arrival_baseline`.

**4. The layout.** `observation_space (129,)`, `observation_length 129`, request block **14**,
candidate 96, global 19, **43** named features, names containing "month": **none**,
`delta_cfv slice(8, 16, None)`, `dow slice(101, 104, None)`, the layout tiling `[0, 129)` with
no gap or overlap, `obs_layout_fingerprint 1a9c1144963b5402fc5822254815b072c74a502d04c29cf891ee9a10e1b2d96c`,
`version 1`.

**5. `python -m src.rl_gym.evaluate --verify`** — **15/15 checks passed**, including D9's
env-driven greedy row identical to stock on (2024-06-20, 42), both byte comparisons against
`docs/baseline_user_stats.csv` and `docs/baseline_op_stats.csv`, and the reference output
directory byte-unchanged.

**6. `python train_sdpdp.py --verify-run`** — **28/28 checks passed in 8.2 min**, including
"the metadata records the observation contract" and "the recorded contract is the one this code
and these artifacts produce", both quoting `observation_length 129` and the new fingerprint.

**7. The guard.** A synthetic checkpoint carrying the P2.18 contract:

    model_ep00047.zip was trained under a different observation contract (P2.18):
      obs_layout_fingerprint: recorded '353882d0…bae5', current '1a9c1144…d96c'
        — the observation's feature names, widths or order changed
      observation_length: recorded 139, current 129 — the observation is a different length
    … Checkpoint: /var/folders/…/model_ep00047.zip

Both fields named, both values on each, the path given, and **`baseline_hash` does not appear** —
asserted in the test, not just observed. `runs/p216_gate/checkpoints/model_ep00047.zip` is still
refused, on the no-`observation_contract` branch, whose message now states 139 as what was then
and 129 as what is now.

**8. The untrained month.** `TestNoMonthDependencyLeft` — ok, 1.2 s. A corpus Tuesday
(`2024-01-09`) copied into a temp directory as `2024-11-05.csv`, `day_dir` pointed at the
absolute temp path: `reset()` returns a finite 129-vector, `dow` reads `[1, 0, 0]` (Tue),
`episode_summary()["month"]` is 11, and a greedy-by-name step runs on it. No November data,
folder, seed file or flag added.

**9. md5s unchanged.** `docs/RL_GYM_EVAL_SEEDS.csv` `559b836e7c61fb7dadd2e7bd9bc8891d`;
`docs/RL_GYM_HELDOUT_SPLIT.csv` `ff1d9c8714d8368bf61fa4abbf4bd76a`;
`docs/baseline_user_stats.csv` `53879ea79cf211d700f670dee1173dd5`;
`docs/baseline_op_stats.csv` `ded74ef39a274397c921c29f128f6950`; `git status --short` on all
four is empty. `runs/p216_gate/` — 14 files, tree md5 `796f1c168765e7ef84af30fd0adb76f9`, and no
file in it has an mtime later than this session's start, which is the available evidence since
`runs/` is git-ignored.

**10. The P2.15 gate — passed, and it exposed a defect that is not mine.**

`caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p219_gate`:
**23/23 checks passed in 26.8 min**, load average at end (8.27, 7.27, 6.08). `kpi_report.txt`
md5 **`bcd4904da181b5a0bbc4383ebaa62667`**, final checkpoint `model_ep00047.zip`.

**I lost the per-check lines of that run to my own `tail -120` on the pipe.** The aggregate line
and the exit code (0 — the driver exits non-zero if any check fails) are what I have for the
training half; the harness half's three lines were recovered from the `--harness-only` runs
below. Re-running the gate to recapture them costs 27 minutes and I did not spend it unasked.

**Then the md5 did not reproduce.** Three runs of the same ten pairs, same checkpoint, same
statistics file (`model_ep00047_vecnormalize.pkl`, pairing-checked), same 5 RL workers:

| run | command | checks | `kpi_report.txt` md5 |
|---|---|---|---|
| `runs/p219_gate` | full gate | 23/23 | **`bcd4904da181b5a0bbc4383ebaa62667`** |
| `runs/p219_check` | `--harness-only` | 3/3 | `a2e2e9f362133d0bf0cab97bb3532826` |
| `runs/p219_check2` | `--harness-only` | 3/3 | `7f39b75e88e95f23b332b1ca24f7c170` |

What varies, measured rather than inferred:

- **Every stock-greedy row is byte-identical across all three runs.** The demand, the
  simulation, the no-show and cancellation models and the KPI code are all reproducible.
- **8 of the 10 RL rows are identical across all three.** The two that move are
  (2024-01-11, 1186391) — 273 / 271 / 273 served — and (2024-03-19, 2483245) — 235 / 236 / 236.
- **Each moves by exactly two riders, and they are no-shows.** `diff` of the two
  `1_user-stats.csv` for the first pair: rids 7 and 29 are `BasicRequest_no_show` in the gate run
  and absent from that section in the check run. `fleet_vkt_km` is identical (2184.50) in both.
- **Both are the second episode of their worker** (env0 `ep2`, env1 `ep2`). Run alone as a
  worker's *first* episode with `n_workers=1`, (2024-01-11, 1186391) gave
  `1_user-stats.csv` md5 `e8945812b69c9b5c2ff05540bebdb3f3` in **three** separate processes —
  equal to the gate's value for it. So a worker's first episode is reproducible and its second
  is not.
- The other three `ep2` pairs are stable across all three runs, so the leak only sometimes
  changes an outcome.

My reading: a `SubprocVecEnv` worker's second episode is not fully isolated from its first, and
the leftover state occasionally flips a rider-side draw near its threshold. D7's per-episode
reseeding is in force, and greedy running the identical pairs in separate processes is stable,
which is what narrows this to episode sequencing inside a worker rather than to the demand or the
rider models. I did not diagnose it further and **I have not proposed or applied a fix** (§0).

**What I did to the pin, and what I am asking.** Ritun's instruction was to pin the md5 "as the
new reference" and to give the `--harness-only` command "that should reproduce" it. The md5 is
pinned in §8 P2.19 and in the opening block of `docs/RL_GYM_PHASE2_RESULTS.md` as a **record of
what `runs/p219_gate` produced**, with the three-md5 measurement beside it and the command shown
for what it actually does. I did not write it as a reproducibility check, because it is not one —
and §0 forbids characterising that as minor or relaxing the comparison. **Three questions:**
whether to keep the md5 pinned at all on those terms; whether chasing the worker-second-episode
leak is its own work item; and whether to spend 27 minutes re-running the gate to recapture the
per-check lines I truncated. P2.20 is not started.

**Stopping here.** No commits made (§0).

## P2.19 — DECISIONS 2026-10-19 (appended after the DONE entry above, §0's append-only rule)

- Asked: the known-limitation paragraph's wording for 2024-02-21.
  Ritun: it is **tied** for fifth-lowest of the 33 Wednesdays with 2024-08-14, both at 22 — say
  "tied for fifth-lowest". Applied in §8 P2.6.
- Asked: whether `rolling_stats.py`'s stale "(month, minute) … 73.7 … about 115" figure should be
  corrected in this item or left for later.
  Ritun: correct it, and record it in the DONE entry. Done, together with the two "month means"
  comments in `gym_env.py` and `corpus.py` that the same grep turned up.
- Asked: the two judgement calls — keeping the name `set_episode_day`, and adding no runtime
  raise for a manifest that still carries `month_vocab`.
  Ritun: both approved as proposed.
- Asked: whether to keep `kpi_report.txt` md5 `bcd4904d…` pinned, given that three runs produced
  three different md5s.
  Ritun: **keep it recorded on exactly those terms** — an observation of what `runs/p219_gate`
  produced, **not a reference and not a check** — and make sure no "how to verify" text anywhere
  asks it to reproduce. Applied: §8 P2.19's md5 paragraph and its "How Ritun verifies" bullet,
  the opening block of `docs/RL_GYM_PHASE2_RESULTS.md`, and the two earlier pointers that
  promised a replacement figure after P2.19 (§8 P2.16's retirement note and §8 P2.18's
  "no replacement figure is pinned in this item"). The P2.18-retired `db34f5ae…` slot stays
  **empty** — nothing replaces it in this item.
- Asked: whether the worker-second-episode leak is its own work item.
  Ritun: **yes, P2.20.** The gate is re-run after that fix, and that is when its md5 becomes the
  real reference. The November-data item that this item's prompt called P2.20 moves to **P2.21**;
  §8 P2.19's "no November data" paragraph now says P2.21 and why the number moved.
- Asked: whether to re-run the gate to recapture the per-check lines I truncated with my own
  `tail -120`.
  Ritun: **no re-run now** — the gate is re-run after P2.20 anyway.

Ritun: P2.19 is done; he will verify and commit it. **P2.20 is not to be started until he sends
its prompt.** Nothing further done here.

## P2.20 — STARTED 2026-10-20 16:54
Working in the new clone `~/code/FleetPy_stochasticity` (same branch, `1002549`); the OneDrive
copy is neither read nor written.
Files I will touch: src/rl_gym/output_integrity.py (new), src/rl_gym/sim_env_rl.py,
src/rl_gym/gym_env.py, src/rl_gym/evaluate.py, src/rl_gym/kpis.py, train_sdpdp.py,
src/rl_gym/tools/phase2_run.py, src/rl_gym/README.md, tests/test_rl_gym_output_integrity.py
(new), tests/test_rl_gym_kpis.py, tests/test_rl_gym_env.py, docs/SDPDP_GYM_SPEC_v2.md,
docs/RL_GYM_PROGRESS.md, docs/RL_GYM_PHASE2_RESULTS.md

## P2.20 — DONE 2026-10-20 17:58 — awaiting Ritun's verification

Files changed (14, all from the STARTED list):

Code -- `src/rl_gym/output_integrity.py` (new: `refuse_synced_path` / `synced_folder_match`,
`RowCounter`, `count_data_rows`, `verify_rows`, `check_episode_output`, `write_rows_record`,
`read_rows_record`, `verify_output_dir`; standard library only);
`src/rl_gym/sim_env_rl.py` (an `__init__` with the parent's signature that releases P1.2's
once-only logging flag when the episode writes output, or when a file handler from an earlier
output-on episode is still attached, and closes the handlers the base replaces; the two
"defines no `__init__`" comments and the module docstring updated);
`src/rl_gym/gym_env.py` (the guard at construction with output on; `RowCounter` attached at
reset with output on; `_check_episode_output` at both terminal paths before the summary;
`_row_counter` cleared in `close()`; a comment on `evaluate = 0` saying nothing reads it, line
left in place);
`src/rl_gym/evaluate.py` (`results_dir()`, `REFERENCE_RERUN_COMMAND`; the guard in
`run_greedy_pairs`, at the top of `run_rl_pairs`, in `build_greedy_scenario_parameters`, in
`verify` and for `--out` in `main`; `run_greedy_pair` constructs, counts, runs and checks instead of
calling `run_single_simulation`; the abandoned-directory comment corrected; `verify` 15 -> 17
checks);
`src/rl_gym/kpis.py` (`kpi_row` calls `verify_output_dir` first; the file-name constants come from
`output_integrity`; docstrings: four files read, the `standard_eval.csv` reason corrected);
`train_sdpdp.py` (the guard as `train()`'s first statement);
`src/rl_gym/tools/phase2_run.py` (the guard on `--out-dir` and, unless `--skip-harness`, on the
results directory, before `makedirs`);
`src/rl_gym/README.md` (the touch-point row and the `sim_env_rl.py` section).

Tests -- `tests/test_rl_gym_output_integrity.py` (new, 25 tests, no torch): every marker refused, a
symlink into a synced folder refused after resolving, a local path and a symlink merely named
`OneDrive` accepted, `~/Desktop` / `~/Documents` carrying no marker, every entry point refusing
before it creates anything, `RowCounter` on a stub with both clear styles, a 4-row band at data
rows 120-123 raising with both counts and the path, an op-stats band, `kpi_row` refusing a banded
directory and one with no record, extra rows, a repeated header, a torn and a blank line, a
missing file, and the record written only after a pass.
`tests/test_rl_gym_kpis.py` (the two fixture helpers write the record a checked run carries).
`tests/test_rl_gym_env.py` (5 new: an output-on episode's record matches its files; an output-off
episode counts nothing and writes no record; the terminal step raises on a short file and writes
no record; two output-on episodes each get their own log and the replaced handler is closed; an
output-off episode after an output-on one logs into no file. `test_the_committed_run_folders_are_
refused` now `skipTest`s, naming the three folders, when none exists).

Docs -- `docs/SDPDP_GYM_SPEC_v2.md` (new §8 P2.20; italic notes in §8 P1.2, §8 P2.14 (four), §8
P2.16, §8 P2.18, §8 P2.19 (two) and trap 3; new trap 17); this entry;
`docs/RL_GYM_PHASE2_RESULTS.md` (the opening block: the pin, and P2.19's defect closed).

No FleetPy file is edited. No file under `corpus_eval/` was read. The OneDrive copy was neither
read nor written.

### What this item is

P2.19's KPI table did not reproduce because the repository sat in a OneDrive-synced folder and
the sync client dropped bands of appended rows from `1_user-stats.csv` (the two diagnosis reports
Ritun accepted; summarised in §8 P2.20). Ritun moved the repository out. This item makes that
hold: (1) a run is refused before it starts if it would write inside a cloud-synced folder; (2)
every finished run's two CSVs are checked against the rows the simulation wrote, the counts are
recorded beside them, and the KPI script refuses any directory without a record or whose files
no longer match it; (3) each output-on episode gets its own `00_simulation.log`.

### Corrections to earlier records (this log is append-only, §0, so they are made here)

- **P1.2 DONE, lines 149-151** ("RL mode: a second construction in the same process adds no
  handler (1 -> 1) and the only handler is a `NullHandler`"): still true **with output off**,
  which is what was measured. With output on, a second construction now replaces the handler
  with the new episode's own file handler, and the count still stays 1.
- **P2.14 DONE, lines 3482-3484** ("~600 MB in a OneDrive-synced folder, which is why the CLI
  takes an explicit pair list"): superseded. Syncing was the hazard, not the volume; the
  repository has left OneDrive and such a run is now refused. The explicit pair list stays.
- **P2.14 DONE, lines 3505-3510** (the abandoned auto-reset directory "holds only
  `00_config.json`, `2_vehicle_types.csv` and `3-0_op-dyn_atts.csv` and **no
  `1_user-stats.csv`**"): wrong for a multi-pair run. A worker that has finished its slice keeps
  being stepped until the slowest worker finishes, so its abandoned episode flushes rows until
  `close()`. Measured in this item: 179, 271, 290 and 310 rows, and one with none, identical in
  three runs. It is still never read as a finished run -- it has no `rl_output_rows.json`, and
  `kpi_row` refuses it.
- **P2.19 DONE, lines 4512-4514** ("Each moves by exactly two riders, and they are no-shows ...
  rids 7 and 29 are `BasicRequest_no_show`"): wrong. `BasicRequest_no_show` is the `rq_type` of
  every row -- the traveler class's name, not an outcome. Rids 7 and 29 have `no_show_stat`
  False and were served; they were among the rows the file lost.
- **P2.19 DONE, lines 4515-4521** ("Both are the second episode of their worker ... a worker's
  first episode is reproducible and its second is not"): a correlation, not the mechanism.
  Exposure is wall-clock time spent appending to a synced path.
- **P2.19 DONE, lines 4523-4527** ("My reading: a `SubprocVecEnv` worker's second episode is not
  fully isolated from its first, and the leftover state occasionally flips a rider-side
  draw"): wrong. Nothing leaked between episodes; the simulation was deterministic throughout.
- **P2.19 DONE, line 4536, and P2.19 DECISIONS, line 4562** ("the worker-second-episode leak"):
  that name describes a leak that does not exist; P2.20 is the storage defect.
- The P2.14-era claim that `standard_eval.csv` exists for stock greedy and not for an env run
  appears in no progress-log entry; it was in `kpis.py` and §8 P2.14, both corrected in place.

### VERIFY findings and checks against the brief

- **The handoff's report 1 placed the "no `1_user-stats.csv`" claim in P2.19**: DIFFERED -- it is
  P2.14's (§8 P2.14, this log's P2.14 DONE at 3505-3510, `evaluate.py`'s comment). Corrected at
  all three.
- **`standard_eval.csv` exists for env runs**: matched, and the cause found -- `evaluate` is set
  at `run_examples.py:79`, `gym_env.py:313` and `evaluate.py:323` and read nowhere; `run()`
  (`FleetSimulationBase.py:1071`) and `run_generator()` (`sim_env_rl.py:207`) call `evaluate()`
  whenever output is on. Every RL episode directory of this item's harness runs has one.
- **The two CSVs have exactly two write sites**: matched -- `demand.py:191` and
  `FleetSimulationBase.py:654`; grep finds no other `1_user-stats` / `op-stats` writer.
  `save_user_stats` is reached from `record_stats` (`:637`) and `record_remaining_users`
  (`demand.py:306`); `record_stats` from the time loop, `record_remaining_assignments` (`:633`)
  and `run()` -- none during construction, so attaching after construction misses no row.
- **The logging leak can be fixed in the RL subclass without editing `FleetSimulationBase`**:
  matched. The base reads the flag through `getattr(FleetSimulationBase, ...)` (`:206-207`) and
  removes handlers without closing them (`:210-211`); `self.log_file` is set unconditionally
  (`:234`).
- **The reference run's output directory and `runs/` are absent in the clone**: matched (both
  git-ignored). `evaluate --verify`'s byte-unchanged check built its comparison only from files
  that exist (`evaluate.py:738-740` before this item) and so passed vacuously; the run-folders
  test `continue`d past each missing folder. Both fixed as Ritun decided.
- **The baselines' row counts**: 445 and 1140 data rows, 32 and 24 fields, no repeated header,
  counted with `csv.reader`.
- **Absolute paths into OneDrive in tracked files**: none (see §8 P2.20, item 4).
- **One figure in the handoff does not reconcile, and I did not quote it**: report 1 gives
  "`1_user-stats.csv` 425 vs 423 rows" for the gate/check pair and, for the same comparison, "4
  complete, well-formed lines gone". A clean subsequence missing 4 lines would be 425 vs 421.
  §8 P2.20 states the shape of the loss without either pair of numbers.

### Verification

All logs are in this session's scratchpad; the lines below are copied from them.

**0. Step 0: regenerate the reference directory in the clone** --
`caffeinate -i python -c "import os, run_examples as r; s = os.path.join('studies', 'example_study',
'scenarios'); r.run_scenarios(os.path.join(s, 'constant_config_depot_cali_sc_1.csv'),
os.path.join(s, 'example_depot_cali_sc_1.csv'), log_level='info', n_cpu_per_sim=1,
n_parallel_sim=1)"`: exit 0, 40 s. `1_user-stats.csv` md5 `53879ea79cf211d700f670dee1173dd5` and
`2-0_op-stats.csv` md5 `ded74ef39a274397c921c29f128f6950`; `cmp` against
`docs/baseline_user_stats.csv` and `docs/baseline_op_stats.csv`: **both byte-identical**.

**1. The full suite** -- `python -m unittest discover -s tests`: **Ran 699 tests in 213.3 s, OK
(skipped=1)**. 669 at P2.19 + 25 (`test_rl_gym_output_integrity.py`) + 5 (`test_rl_gym_env.py`)
= 699. The skip is `test_the_committed_run_folders_are_refused`: "none of runs/p215, runs/p215b,
runs/p216_gate exists in this checkout (runs/ is git-ignored), so there is no committed run
folder to refuse".

**2. The P1.10 gate** -- `python -m unittest -v tests.test_rl_gym`: **8 tests, OK**, 39.6 s,
`test_user_stats_matches_baseline_byte_for_byte` and the op-stats one among them. The env with
output on now attaches the counter, runs the check and opens a log per episode, and the gate is
byte-identical through all three.

**3. `python -m src.rl_gym.evaluate --verify`** -- **17/17 checks passed**, 122 s:

    PASS  the reference output directory holds both CSVs
    PASS  seed file matches its derivation
    PASS  write_seed_file refuses to overwrite the committed file
    PASS  the 26 committed split labels agree with the two directories
    PASS  G3: 2024-01-11 refused in test mode and 2024-01-30 in validation mode, each accepted in its own
    PASS  guard_output_dir refuses the reference scenario_name
    PASS  stock greedy (2024-06-20, 42) 1_user-stats.csv == docs/baseline_user_stats.csv
    PASS  stock greedy (2024-06-20, 42) 2-0_op-stats.csv == docs/baseline_op_stats.csv
    PASS  two baseline runs on different pairs leave both output directories intact
    PASS  stock greedy KPI counts reconcile with P1.10
    PASS  D9: env-driven greedy KPI row identical to stock on (2024-06-20, 42)
    PASS  env-driven greedy 1_user-stats.csv == docs/baseline_user_stats.csv
    PASS  env-driven greedy 2-0_op-stats.csv == docs/baseline_op_stats.csv
    PASS  rl_episode_summary.json written by the env run only
    PASS  integrity record of both runs == the baselines' row counts {'1_user-stats.csv': 445, '2-0_op-stats.csv': 1140}
    PASS  KPI report renders per run, per day, per month and overall, with its half
    PASS  the reference output directory is byte-unchanged by every run above

The stock-greedy byte checks are Ritun's condition: `run_greedy_pair` no longer goes through
`run_single_simulation`, and stock greedy still reproduces both reference CSVs byte for byte.

**3b. The missing-directory FAIL, demonstrated once** -- `verify()` with `output_dir_for` patched
to return a nonexistent scratchpad path for the reference row only (the real directory was not
touched): **15/17**, the two FAILs being

    FAIL  the reference output directory holds both CSVs -- missing ['1_user-stats.csv', '2-0_op-stats.csv'] in <path>; recreate it, from the repository root, with: python -c "import os, run_examples as r; ..."
    FAIL  the reference output directory is byte-unchanged by every run above -- nothing to compare: the directory or a file is missing

**4. `python train_sdpdp.py --verify-run`** -- **28/28 checks passed in 7.1 min**, including the
observation-contract checks quoting `observation_length 129` and fingerprint `1a9c1144…d96c`.

**5. The P2.15 gate** -- `caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir
runs/p220_gate`: **23/23 checks passed in 22.4 min**, load average (1.88, 2.51, 2.57) at start
and (4.94, 4.86, 3.93) at end; 47 episodes over 4 workers in 16.6 min of training; checkpoints
`model_ep00012/24/36/47.zip`, each with its own paired statistics; final checkpoint
`runs/p220_gate/checkpoints/model_ep00047.zip`. Every check line, in order: 1. workers exited 0;
1. no orphans; 2. unclassified == 0 in 47 training and 12 evaluation episodes; 3. no non-finite
observation (~22587); 4. 22528 actions audited, 0 masked; 4. masks at all 5632 rollout steps; 5. 47
distinct days; 5. D10's assignment in order; 5. pass 0 only; 6. reloaded checkpoint reproduces
its actions; 8. 19 TensorBoard keys; 8. both histograms; 8. 9 slots; sizing: 3 evaluations, each
covering all 4 pairs once, training=False / norm_reward=False, 4 checkpoints, each paired,
metadata with base_seeds [20261015]; 7. both policies on the same 10 pairs; 7. 20 rows with every
metric; 7. no orphans after the harness.

**6 and 7. `--harness-only` from that checkpoint into two fresh folders** --
`caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p220_check1 --harness-only
--checkpoint runs/p220_gate/checkpoints/model_ep00047.zip`, and the same into
`runs/p220_check2`: **3/3 checks each**, 5.6 and 5.7 min.

**The three md5s:**

    7f39b75e88e95f23b332b1ca24f7c170 runs/p220_gate/kpi_report.txt
    7f39b75e88e95f23b332b1ca24f7c170 runs/p220_check1/kpi_report.txt
    7f39b75e88e95f23b332b1ca24f7c170 runs/p220_check2/kpi_report.txt

`cmp`: all three byte-identical. **Pinned**, per Ritun's condition, in §8 P2.20, the results
file's opening block and the P2.16 / P2.18 / P2.19 pointers. It equals P2.19's `runs/p219_check2`
md5 (line 4504 above): training reproduced across the move, and that was the intact one of P2.19's
three tables. The two pairs that moved in P2.19 read 273 served (2024-01-11, 1186391) and 236
(2024-03-19, 2483245) in all three runs, against P2.19's 273/271/273 and 235/236/236.

**On disk, across the three harness runs:** all 30 finished RL episode directories (ep1, ep2)
and all 10 greedy directories carry `00_simulation.log` and `rl_output_rows.json`; all 15
abandoned auto-reset directories (ep3) carry their own `00_simulation.log` -- through P2.19 they
would have had none -- and **no** record, with partial `1_user-stats.csv` files of 179, 271, 290
and 310 rows and one with none, the same in every run.

**Two comment-only edits after the verification chain**, held back so no file in the code path
changed while it ran: `phase2_run.py`'s guard comment said "the results directory both halves of
it write to" (training writes no simulation output), and `run_greedy_pair`'s docstring said an
exception now propagates "rather than leaving a partial directory behind" (a raised exception
still leaves one; what changed is that it is no longer swallowed and returned as a finished run).
Both files re-compiled, and `tests.test_rl_gym_output_integrity` and `tests.test_rl_gym_kpis`
re-run: OK.

### Decisions

- Asked: how to restore the reference output directory, missing in the clone, and whether
  `--verify` should fail when it is missing.
  Ritun: **not** copied from the OneDrive copy -- its files were written by the same
  sustained-append path. Regenerated with the stock rerun as verification step 0, both CSVs
  confirmed byte-identical. `--verify` FAILs when the directory or either file is missing, naming
  the command that recreates it.
- Asked: the run-folders test that asserts nothing without `runs/`.
  Ritun: `skipTest` naming the missing folders; he will not copy them, the synthetic no-record
  test covers the behaviour, and those runs are unevaluable anyway.
- Asked: where the corrections to the P2.19 DONE record go.
  Ritun: in this DONE entry, citing each line; no exception to append-only.
- Asked: whether to refuse `~/Desktop` and `~/Documents`, and whether to comment `gym_env.py:313`.
  Ritun: **do not** refuse them -- the guard keeps to the listed markers (his change to his first
  answer). Comment the line and leave it alone.
- Ritun's conditions: `evaluate --verify`'s stock-greedy byte checks must pass as the proof that
  the baseline is still stock FleetPy (they did); `maxtasksperchild=1` stays (it does); the spec
  states that an exception in a greedy run now propagates (§8 P2.14's note, §8 P2.20); pin the md5
  only if all three are identical (they are).

**Stopping here.** No commits made (§0). P2.21 is not started.

---

## Network data replaced, and a guard for it — 2026-12-30 12:43 (Ritun's changes, not a §8 item)

§0 asks for data-file changes to be recorded here as well as in the commit message. Two commits:
`909f8e1` (the data) and the commit that carries this entry (the guard).

### `909f8e1` — the network data

Ritun generated new network data on another (Windows) machine and copied it back here (every
file stamped 11:40:43). Checked against HEAD before committing:

- `base/edges.csv`: same 9,602 edges, order, columns, distances and base `travel_time`. New
  `peak_cv`/`offpeak_cv` (set per highway group) and all 24 `hr_` columns. The lat/lon columns
  differ by float noise of at most 1e-9.
- `operator_exp_tt`: five folders (25200, 32400, 43200, 57600, 64800) became fifteen hourly ones
  (21600-72000). Each equals its hour's `hr_` column of the new `edges.csv` to within 6e-14 s;
  the old files were not tied to the `hr_` columns (ratio 0.46-1.88). `travel_time` moved to the
  last column; `load_tt_file` reads it by name. `network_dynamics.csv` lists the fifteen. The
  21600 folder is never loaded in the reference scenario, which starts at 25200.
- Fixed before committing:
  - `base/crs.info` had come back as `EPSG:32632`, the value before `2ef25f3`. Rewritten to
    `EPSG:32610` with no trailing newline: byte-identical to `2ef25f3`, so not in the commit.
  - Every copied file had CRLF line endings; converted to LF. `nodes.csv` and
    `tt_stochastic.csv` differed from HEAD only in line endings and are byte-identical again, so
    not in the commit.
  - The fleet-size edit (07:00 0.7 -> 0.75, 08:00 0.9 -> 0.75) reverted at Ritun's request, to
    the committed bytes (which are CRLF; kept). With the edit,
    `test_the_active_features_follow_the_schedule_over_the_day` failed three subtests (9 active
    vehicles instead of 8 and 11).
  - `base/time_stamps.csv` deleted at Ritun's request: redraw times come from
    `sto_tt_update_interval`, the live loader's read is commented out (`NetworkBasic.py:207`),
    and the only reader left is the unregistered `Backup_files_by_Ritun/NetworkBasic.py:225`.
- Deleted by Ritun, read by nothing: `base - Copy/`, `base/edges_backup_latest.csv`,
  `base/nodes_backup_latest.csv`, `example_active_fleetsize - Copy.csv`, and
  `data/networks/network_dynamics.csv` (`nw_dynamic_f` resolves inside the network folder).
- Spec, same commit: §2.5 records the replacement; P2.21's bias example moves to the new CVs
  (2.0% at CV 0.9 and 1.2% at CV 0.7, 30 s edge); its "Not in this item" note says the
  `operator_exp_tt` gap is closed and the group_2 finding no longer applies as written; §2.10
  and P2.1 note that `base - Copy/` is gone.

Checks: `tests.test_stochastic_tt_schedule` and `tests.test_rider_decline_model`, 25 tests, OK.
`TestGlobalBlockInTheEnv.test_the_active_features_follow_the_schedule_over_the_day`, OK, building
the env on the new network. The reference output directory is untouched (files still dated
2026-10-20). Not run: the P1.10 gate and `evaluate --verify`. The new data moves simulation
output, so they fail by construction until the one-time re-establishment (After Phase 2, step 1).

### This commit — the guard

The copy-back is what brought in the stale CRS and the CRLF, and the generating machine is
outside the repository, so the guard sits where the files land:

- `.gitattributes` (new): `data/networks/**/*.csv` and `data/networks/**/crs.info` are
  `text eol=lf`. Scoped on purpose: 161 committed files elsewhere are CRLF, among them the demand
  corpus (`corpus_hash`), `arrival_baseline.csv` (`baseline_hash`) and `RL_GYM_EVAL_SEEDS.csv`
  (frozen md5); normalising those would make the env refuse to start (trap 16). Every network
  file was already LF in the index, so nothing is renormalised; `git status` showed only the two
  new files.
- `tests/test_network_data.py` (new, 2 tests, on the network that
  `constant_config_depot_cali_sc_1.csv` names): `crs.info` must reproduce the nodes' `lat`/`lon`
  from `pos_x`/`pos_y` within 1e-6° (§2.10's check); every folder in `network_dynamics.csv` must
  exist, and its `operator_exp_tt.csv` must list each edge of `edges.csv` exactly once with a
  finite, positive `travel_time`. A check that each folder equals its `hr_` column was left out
  (Ritun).

Verification:
- `python -m unittest -v tests.test_network_data`: 2 tests, OK, 0.2 s. Under the CRS in the repo
  the errors are 4.5e-9° (lat) and 6.2e-10° (lon), §2.10's figures.
- Against broken scratch copies: `EPSG:32632` misses longitude by 132° and fails; an operator
  file cut to 8,999 edges reports 603 missing; an absent folder is reported.
- `git check-attr`: the rule applies to the network CSVs and `crs.info`, and not to the `.tif`,
  the corpus, `arrival_baseline.csv` or `RL_GYM_EVAL_SEEDS.csv`.
- In a throwaway repo in the scratchpad: CRLF network files are stored as LF on `git add`, a CRLF
  demand file stays CRLF, and a CRLF-only re-copy of an unchanged file shows `M` but has an empty
  diff and leaves nothing to commit after `git add`.
- `python -m unittest discover -s tests` discovers 726 tests (699 at P2.20, plus 27), with no
  import failures. The full suite was not run: it contains the gate.

### Open, Ritun's

- The new CVs are not reviewed yet (deferred by Ritun).
- The hour lookup `int(round(t / 3600))`: vehicles move onto the next hour's mean 20 or 30
  minutes before the operator's folder changes (P2.21, "Not in this item").
- On the generating machine: `to_csv(..., lineterminator="\n")`, and copy back only what the
  generator writes (`edges.csv`, the `time_*` folders, `network_dynamics.csv`).

Commits: `909f8e1` and this one, both made by Claude at Ritun's request, without a co-author
line. P2.21 is not started.

---

## P2.22 — STARTED 2026-12-30 14:19
Files I will touch: src/routing/NetworkBasic.py, tests/test_stochastic_tt_schedule.py,
docs/SDPDP_GYM_SPEC_v2.md (§2.5, §8 P2.21 and P2.22, After Phase 2, §10), docs/RL_GYM_PROGRESS.md

Ritun asked for it (2026-12-30): port `calibration_project` commit `2c3e598` (branch
`hazard-recalibration`), which centres the stochastic travel-time draws on the current hour's mean
instead of the nearest hour's. Not part of this item, and already uncommitted in the working tree:
the `observers.py` docstring fix (load times, routing-fix wording) and Ritun's config edits
(`op_max_wait_time`, `op_max_detour_time_factor`, `op_const_boarding_time`).

## P2.22 — DONE 2026-12-30 14:22 — awaiting Ritun's verification

Files changed:
- `src/routing/NetworkBasic.py` — `loadNetwork` reads `hr_6`-`hr_20` (was `hr_7`-`hr_20`);
  `update_network` takes the hour as `int(simulation_time // 3600)`, clamped to 6-20 (was
  `int(round(simulation_time / 3600))`, clamped to 7-20). Both carry `# RL-GYM: P2.22` comments;
  the loop's old comment ("This 7 and 21 is for the operation period in our current study") is
  replaced. Same behaviour as `calibration_project` `2c3e598`.
- `tests/test_stochastic_tt_schedule.py` — new `TestHourLookup`, 5 tests; module docstring and
  imports updated for them.
- `docs/SDPDP_GYM_SPEC_v2.md` — §8 P2.22 (new); P2.21's "Not in this item" note points to it;
  §2.5 states the lookup; After Phase 2 step 1 and §10 name P2.22 beside P2.21.
- `docs/RL_GYM_PROGRESS.md` — the STARTED entry and this one.

### VERIFY findings

- Only `NetworkBasic` reads `hourly_tt_dict` and computes the hour (search of `src/`, the backup
  copies aside). `NetworkBasicWithStore.update_network` is `return super().update_network(...)`;
  `NetworkImmediatePreproc` also calls `super()`. `NetworkPartialPreprocessed` overrides
  `update_network` without stochastic redraws; it is not this scenario's type and is unchanged.
- `calibration_project`, branch `hazard-recalibration`: `2c3e598` (2026-11-15) is the only change
  to `NetworkBasic.py` after its initial commit `e3bce59`. The network data of `909f8e1` is
  byte-identical to that branch's (`edges.csv`, `nodes.csv`, `tt_stochastic.csv`,
  `network_dynamics.csv`, the operator files), except `crs.info`, which is `EPSG:32632` there.

### Verification

1. `python -m unittest -v tests.test_stochastic_tt_schedule`: 16 tests, OK (11 before, 5 new).
2. The 5 new tests against HEAD's `NetworkBasic.py`, loaded from `git show HEAD:` into a scratch
   module: all 5 fail, 69 failures across subtests, exactly in the `round` windows (07:30 -> hr_8,
   08:40 -> hr_9, ...), and the loader test fails on the missing `hr_6`.
3. The real network through the reference engine: `NetworkBasicWithStore` on `example_network`,
   `stochastic_tt` on, the draw replaced by its mean so no random number is consumed. Hours loaded:
   6-20. At all 103 redraws from 07:00 to 24:00, every one of the 9,602 edges is centred on
   `hr_(t // 3600)` to within 2.8e-14 s.
4. `tests.test_stochastic_tt_schedule`, `tests.test_network_data`, `tests.test_rider_decline_model`
   and `tests.test_rl_gym_observers` together: 209 tests, OK.

Not run: the two-runs-one-seed and env-driven-greedy-against-stock-greedy checks that P2.22's
"How Ritun verifies" lists, the P1.10 gate, and the full suite (it contains the gate, which fails
by construction until the re-establishment). The working tree also carries Ritun's uncommitted
config edits, so a simulation run now would test the two changes together.

**Stopping here.** No commits made (§0).

---

## P2.21 — STARTED 2026-12-30 15:26 (Part 1 only: measurement, no code change)
Files I will touch: docs/RL_GYM_PROGRESS.md. The measurement script lives in the session
scratchpad (Ritun: scratchpad, not a committed tool); its simulation runs write to
`studies/example_study/results/p2_21_part1_*` (git-ignored), never the reference run's directory.

Config: the committed reference config, `3b0ca40` (Ritun: commit it first and measure on it).

### Correction to earlier records (append-only, §0)

Lines 4564-4565 (P2.19 DECISIONS) say the November-data item "moves to **P2.21**", and line 4822
(P2.20 DONE) says "P2.21 is not started" in that sense. That item was never written; P2.21 is the
travel-time item Ritun added on 2026-12-18, and the spec's two references to the November item no
longer carry a number (`6310a59`, §8 P2.19).

## P2.21 — Part 1 DONE 2026-12-30 15:35 — awaiting Ritun's decision on Part 2

Files changed: `docs/RL_GYM_PROGRESS.md` (the STARTED entry and this one). No code changed.
Script, data and logs in the session scratchpad
(`/private/tmp/claude-501/-Users-ritunsaha-code-FleetPy-stochasticity/d0869789-1dfc-48f6-a241-4adcbae5845a/scratchpad/p2_21_part1/`:
`p2_21_part1.py`, `data/`, `logs/analysis_10_seeds.txt`, `logs/mc_grid.txt`). Simulation output in
`studies/example_study/results/p2_21_part1_s42` ... `_s51` and `p2_21_part1_plain_s42` (git-ignored).

### Method

Stock greedy on the reference day (2024-06-20, committed config `3b0ca40`, so the network of
`909f8e1` and P2.22's hour lookup), seeds 42-51. `NetworkBasic.update_network` and
`move_along_route` are wrapped at runtime in each worker process; nothing in `src/` is edited.
Recorded: every redraw (time, the draw of all 9,602 edges) and every complete edge traversal
(vehicle, leg, edge, entry and exit time, draw at entry). Compared: each traversal with the draw in
force when the vehicle entered (the last redraw at or before entry; entry exactly at a redraw takes
the new draw). "Operator window" read as the hour each operator travel-time folder is in force.

### Checks

- Recording does not perturb the run: recorded and unrecorded seed 42 have byte-identical
  `1_user-stats.csv`, `2-0_op-stats.csv`, `final_state.csv`, `standard_eval.csv` and
  `standard_mod-0.0_veh_eval.csv`; they differ only in the run's name and path in
  `00_config.json`, the log, and the two `perf_counter` columns of `3-0_op-dyn_atts.csv`.
- No unknown entries or edge mismatches; the draw read at entry equals the snapshot in every case.
- 153,138 of 153,148 traversals match "entry draw until the redraw, the new draw after" to 7.3e-12 s
  (as on 2026-11-01). The other **10** took 27 s to 2.9 h longer than continuous driving allows:
  the vehicle stood on the edge for part of the traversal. Not traced; left out of the
  measurement, with the 10 driving legs containing them. Three resume within 7 s after 17:00.
- The reference run's directory is untouched (files dated 2026-10-20).

### Results: mean traversal / mean entry draw - 1 (10 seeds, ± SE over seeds)

| group, regime (CV) | traversals/day | straddling | mean entry draw | observed | formula | MC, same entries |
|---|---|---|---|---|---|---|
| group_1 off-peak (0.23) | 317 | 7.9% | 46.0 s | -0.18% ± 0.27 | -0.37% | -0.40% |
| group_1 peak (0.7) | 357 | 7.2% | 44.5 s | **-3.05% ± 0.64** | -3.15% | -3.11% |
| group_2 off-peak (0.1) | 4,536 | 2.7% | 16.5 s | +0.01% ± 0.04 | -0.03% | 0.00% |
| group_2 peak (0.7) | 5,556 | 2.8% | 17.0 s | **-1.19% ± 0.17** | -1.36% | -1.35% |
| group_3 off-peak (0.9) | 1,875 | 3.0% | 18.6 s | **-1.78% ± 0.31** | -2.27% | -2.27% |
| group_3 peak (0.3) | 2,672 | 2.8% | 18.7 s | -0.23% ± 0.06 | -0.24% | -0.21% |
| **all** | 15,314 | 3.0% | 18.6 s | **-0.84% ± 0.05** | -0.97% | -0.96% |

"Formula" is -m²c²/(2I) summed over the traversals' own means and CVs, over the sum of means; the
hour-change term m(m'-m)/(2I) moves it by under 0.03 points anywhere. "MC, same entries" draws
fresh travel times for each observed entry (its actual time to the next redraw, 200 repetitions).
No continuous traversal spanned two redraws. Every cell agrees with the formula within 1.6 SE;
overall the observed bias is 0.12 points smaller than the Monte Carlo (2.3 SE over seeds, 7 of 10
seeds above it). The measurement is heavy-tailed (seed 44 alone: -0.53% against -0.97%), so ten
seeds do not settle whether that gap is real.

### Results: whole driving legs per operator window

624 complete legs a day, mean ~450 s; 62.5% contain at least one straddling traversal. Driving
time against the entry-draw counterfactual (sum of entry draws, ignoring knock-on timing):
**-0.84% ± 0.05% overall**; by the hour the leg starts, from -0.34% (13:00-14:00) and -0.36%
(07:00-08:00) to -1.21% (11:00-12:00) and -1.31% (18:00-19:00). Affected legs differ by 7-19 s on
average; per window the 5th percentile runs -5% to -11% and the 95th +2% to +7%.

### Formula cross-check (network-only Monte Carlo, 4M paired samples per cell)

Holds within the Monte Carlo's SE for every mean of 10-300 s and CV of 0.1-0.9 where draws stay
under I = 600 s. It overstates where they do not: 120 s at CV 0.9, -7.8% against -8.1%; 300 s at
CV 0.7 and 0.9, -10.7% and -15.7% against -12.3% and -20.3%. This network's mean entry draws are
16-46 s, so the formula applies here.

**Stopping here.** Ritun decides whether Part 2 proceeds. No commits made (§0).

Ritun (2026-12-30): findings logged, P2.21 kept open. Still to decide, later: whether Part 2
proceeds (and its three decisions), more seeds to settle the 0.12-point gap, whether the
standing-on-an-edge traversals get looked into, and keeping or deleting the eleven
`results/p2_21_part1_*` folders.
The script, data and logs are copied to `studies/example_study/results/p2_21_part1_analysis/`
(git-ignored, 63 MB; the scratchpad does not survive the session). Re-running
`python p2_21_part1.py analyze --data <that folder>/data` there reproduces
`logs/analysis_10_seeds.txt` exactly.

---

## Open item: the rider decline model may have to be turned off — 2026-12-31 06:28 (Ritun's question, not a §8 item)

Ritun asked what turning the decline model off (`rider_decline_model = none`) would do, and keeps
it as an open item: the decline may have to be turned off. Nothing in the repository changed.

### What was measured

Stock greedy on the reference day (2024-06-20), committed config `3b0ca40` with the decline model
overridden to `none` in memory only, seeds 42-51; against P2.21 Part 1's runs of the same seeds,
which use the committed `logit` model. Mean per day, ± SE of the paired difference:

| | logit (committed) | none | change |
|---|---|---|---|
| offers accepted | 354.2 | 445.0 | +90.8 ± 1.9 |
| declines | 90.8 (20.4% of offers) | 0 | -90.8 |
| served | 327.7 | 364.0 | +36.3 ± 1.9 |
| post-match cancellations | 24.5 (6.9% of accepted) | 79.0 (17.8%) | +54.5 ± 1.4 |
| mean wait | 527 s | 554 s | +27 ± 9 s |
| fleet distance | 2,275 km | 2,522 km | +247 ± 21 km |

Unchanged: 445 requests, every one offered, 0 rejections, 0 no-candidate requests, 2 no-shows.
Of the ~91 riders a day who decline under `logit`, ~36 are served and ~55 cancel after being
matched: the diffusion cancellation model takes over from the decline model, after a vehicle may
already be driving to them. The diffusion model scores every wait above
`waiting_time_upper_bound` (1500 s) as fully bad, and offers now reach `op_max_wait_time` (2092 s),
so this touches the open question about that bound (Ritun, 2026-12-30).

### What would move if it is turned off

- Config: `rider_decline_model,none` (the logit parameters then go unread).
- Spec: §2.5's "Do not disable, seed-freeze, or short-circuit any of these" names rider decline;
  §2.3; the §5.2 features `declines_30/60` and `zone_declines_30/60`, which become constant zero
  (the observation length does not change, so the observation contract would not notice); §6's
  reward, where `w_decline` never fires and research question 2's implicit ETA threshold is "partly
  set by `w_decline / w_reject`"; and the After Phase 2 weight sweep, which lists `w_decline`.
- Tests: `test_all_four_streams_see_events` needs at least one decline.
- The global random stream: `logit` draws on every offer, `none` on none, so every later draw
  shifts. Simulation output moves, so it joins the one-time re-establishment.
- Not checked: whether the real service shows declines; the calibration data would tell.

Script and per-seed KPIs: `studies/example_study/results/whatif_no_decline_analysis/`
(git-ignored); runs in `results/whatif_no_decline_s42` ... `_s51`.

---

## Finding: the diffusion cancellation model's pattern under the committed config — 2026-12-31 07:32 (Ritun's question, not a §8 item)

Nothing in the repository changed.

### How the model works as coded

`BasicRequest_no_show.decision_model`, called each step from
`FleetSimulationBase._check_request_cancellations_diffusion_model` for accepted riders who are
waiting and not no-shows. A walk in ticks of `diffusion_model_time_step` (0.05 s), started at the
request time: `x <- 0.99 x + q(w) + N(0, 5)`. `q(w)` is +1 for an expected wait `w` (planned pickup
minus request time) up to 700 s, falls linearly to -1 at 1500 s, and is -1 beyond. `w` is read from
the assigned plan (`PoolingIRSOnly._return_expected_pickup_time`, i.e. `pax_info[0]`) and refreshed
every `ETA_update_interval` (20 s). The walk stops at +80 (kept, final) or -80 (cancel). Otherwise,
at `rq_time + max_decision_time` (30 s; in practice 30-40 s, depending on where the request falls
in its 10 s step), the rider cancels if `x < max_dec_time_def_state_lower_bound` (-7). The walk's
memory is about 5 s and its stationary SD 15.9 against an asymptotic mean of 100 q.

### The pattern

The model alone (20,000 paths per wait, exactly as coded) gives P(cancel | w) of about 0 up to
900 s, 2% at 1000 s, 33% at 1100 s, 64% at 1150 s, 87% at 1200 s and about 100% from 1300 s: in
effect a cut-off at about 1,125 s with a 10-90% band of about 1,050-1,210 s. Riders above
~1350 s reach -80 within 7-20 s. Nothing that happens after the first ~30-40 s of a wait can cause
a cancellation.

The 20 reference-day runs on disk (P2.21 Part 1, logit decline; the decline what-if, decline off;
seeds 42-51 each) match the curve above 1000 s: 1,035 cancellations, every one decided within 30 s
of the request (median 10.7 s), two thirds by reaching -80 and one third at the deadline.

### A second cause: pickups pushed back within the same step

Demand comes on a 60 s grid, so several requests often share a step. They are handled one by one
before the cancellation check, and a later request inserted into an earlier rider's vehicle moves
that rider's planned pickup. Every one of the 293 accepted riders whose expected wait jumped by more
than 300 s between the quote and the walk had another accepted request after them in the same step
(median jump ~900 s, up to the 2,092 s wait limit). Riders quoted under 1000 s: 14.4% of those with
such a follower cancel, against 0.02% of those without. Per day, of 24.5 cancellations under logit,
13.2 follow such a push and 11.3 come from the quoted wait; with decline off, 15.2 and 63.8. Whether
this is intended is Ritun's call. The rise of `op_max_wait_time` to 2092 s widened how far a pickup
can be pushed.

### Correction to the decline open item above

It says riders who accept instead of declining cancel "after a vehicle may already be driving to
them". Every cancellation is decided within 40 s of the request, so the vehicle has barely started.
The +247 km with decline off comes mainly from the 36 more riders served (+11% served, +11% km).

### Open

- The same-step pushes: intended or not.
- Ritun (2026-12-31) does not want the cut-off and the ~40 s decision. He wants realistic ride-
  pooling cancellation: riders taking longer to decide and reacting to ETA increases and decreases
  while they wait, modelled with this diffusion model, possibly with the decline model off.
  A parameter plan is to be agreed before anything changes.

Script and output: `studies/example_study/results/gdm_pattern_analysis/` (git-ignored).

---

## Open item: rider-to-rider differences in the cancellation model, on hold — 2026-12-31 12:02 (Ritun's decision, not a §8 item)

Raised while planning the diffusion-model redesign (finding above). Ritun keeps it on hold and will
come back to it later. Nothing in the repository changed.

### What it is

Every rider shares one set of diffusion-model parameters: wait bounds, thresholds, feedback rate,
noise variance, and in the redesign the broken-promise weight. Two riders with the same ETA path
differ only through the noise term. The option is to draw each rider's own tolerance when they book,
for example a shift of the wait bounds or their own lower threshold, so that some riders are patient
and others impatient.

### Why it is on hold

- It flattens the population's response. Mixing tolerances turns each rider's steep response into a
  gentler one across riders, against the steep wait sensitivity Ritun chose for the redesign. The
  per-rider curve would have to be fitted steeper to compensate.
- Differences hidden from the agent only add noise to outcomes. None of the 12 candidate features
  (§5.2, `CandidateObserver`) describes the rider, so the agent cannot act on them: results get
  noisier and need more seeds, with nothing new to learn. The one learnable effect, that riders who
  stay through a long wait are probably the patient ones, needs each pending rider's time waited,
  which the agent does not see.
- Differences linked to something the agent observes (for example, short-trip riders less patient)
  give RL a lever greedy does not use: pick up the impatient riders first. That needs a new feature,
  an observation-contract change that refuses existing checkpoints, and it is a modelling assumption
  rather than a measurement.
- The redesign is easier to verify when every rider follows one rule.

### What suggests riders differ

From `calibration_project` (branch `hazard-recalibration`, `docs/real_cancellations.md` §5), 2024
request data that Ritun considers unreliable:

- Riders with 3 or more cancellations in their first 10 accepted requests cancel 12.9% of later
  ones, against 5.0% for riders with none.
- Trips under 1 mile (straight line) are cancelled 10.0% of the time, against 6.5% at 3 miles or more.
- Wheelchair riders cancel 5.6% against 7.6%, although their median wait is almost twice as long
  (24 against 13 min).

### When to come back to it

- RL learns the redesigned, uniform model easily and a harder test is wanted, or
- a reader of the results asks about rider variety.

### If it is taken up

- Link the differences to an attribute the agent observes, and add that feature in the same item.
- Fit the per-rider curve so that the population still meets the redesign's targets.
- Consider drawing each rider's tolerance from its own random stream. On the global stream (§2.5),
  one more draw per request shifts every later draw on it, travel time and the diffusion term included.

---

## P2.23 — STARTED 2026-12-31 13:23
Files I will touch: studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv,
tests/test_rl_gym_rolling_stats.py, tests/test_rl_gym_env.py, docs/SDPDP_GYM_SPEC_v2.md (§2.3,
§2.5, §2.8, §5.2, §6, After Phase 2), docs/RL_GYM_PROGRESS.md

Ritun asked for it (2026-12-31), the first of P2.23–P2.26 (spec `1ad249a`). Decisions taken before
starting:
- Asked: `test_all_four_streams_see_events` needs declines; switch its class to `logit` in memory,
  or assert 0 declines?
  Ritun: agreed with the suggestion: the test classes that need declines run on a temporary copy of
  the reference config with only `rider_decline_model` set to `logit`. Besides
  `TestWiredToARealSimulation` in `tests/test_rl_gym_rolling_stats.py`, this covers the class of
  `test_the_rolling_counts_match_the_tracker_at_a_real_decision` in `tests/test_rl_gym_env.py`,
  which would otherwise pass trivially (0 = 0). That file is not in the item's Files list; added here.
- Asked: drop `w_decline` from the weight sweep?
  Ritun: agreed: it is left out of the sweep while declines are off, and the weight stays in §6.1 at
  0.1.

## P2.23 — DONE 2026-12-31 13:44 — awaiting Ritun's verification

Files changed:
- `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv` — `rider_decline_model`
  `logit` → `none`. One line; CRLF line endings kept (92 CRLF lines, no final newline, as before).
  The `logit` and `ramp` parameters stay, unread.
- `tests/test_rl_gym_rolling_stats.py` — `TestWiredToARealSimulation` now runs on a temporary copy
  of the reference config with only `rider_decline_model` set to `logit`
  (`write_reference_config_with_logit_declines`, written under `<tmp>/example_study/scenarios/`
  because `derive_study_name` reads the study from the path; removed in `tearDownClass`). New
  test `test_the_copy_differs_from_the_reference_config_only_in_the_decline_model`.
- `docs/SDPDP_GYM_SPEC_v2.md` — §2.3 (declines off in the reference config; the `logit` paragraph
  kept as a record), §2.5 (rider decline excepted from "do not disable"), §2.8 (parameter table and
  the logit sentence below it), §5.2 (`zone_declines_*` and `declines_*` read 0), §6.1 (note:
  `w_decline` cannot fire, weight stays at 0.1), After Phase 2 step 2 (`w_decline` out of the sweep).

Not changed, against the STARTED entry: `tests/test_rl_gym_env.py`. The STARTED entry said its
`test_the_rolling_counts_match_the_tracker_at_a_real_decision` would pass trivially (0 = 0) with
declines off, implying `logit` would fix that. Wrong: the test reads the observation from
`reset()`, the day's first decision (sim_time 25260), when no rider can have declined under
either model. Checked: under `logit` the decline count at `reset()` is 0 and the first decline
appears at step 2 (sim_time 25500). Switching that class would change nothing, so it is left
alone. Its decline and cancellation checks were already 0 = 0 before P2.23; that is not
addressed here.

Verification:
1. Stock greedy on the reference day from the committed config file, no in-memory override,
   seeds 42–51 (`results/p2_23_s42` … `_s51`): 0 declines on every seed. Against the what-if runs
   `results/whatif_no_decline_s42` … `_s51` (same key set in memory): `1_user-stats.csv`,
   `2-0_op-stats.csv`, `2_vehicle_types.csv`, `final_state.csv`, `rl_output_rows.json`,
   `standard_eval.csv` and `standard_mod-0.0_veh_eval.csv` byte-identical on all ten;
   `3-0_op-dyn_atts.csv` identical apart from the two timer columns; `00_config.json` identical
   apart from the scenario name and output path. These are two independent runs per seed, so
   they also cover "two runs on one seed".
2. KPI rows (`kpis.kpi_row`), all ten seeds: 445 requests, 445 offers made, 445 accepted,
   0 declines, decline rate 0.0. Cancellations 71–87 (mean 79.0), served 356–372 (mean 364.0),
   as in the what-if.
3. Env-driven greedy on (2024-06-20, 42) (`run_env_greedy_pair`, output in
   `results/example_depot_time_pool_irsonly_rs_42_2024-06-20_s42_env0_pid7622_ep1`):
   `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` byte-identical to stock
   `p2_23_s42`.
4. `tests.test_rl_gym_rolling_stats`: 41 tests, OK (40 before, 1 new). With
   `tests.test_rider_decline_model`, `tests.test_rl_gym_reward`, `tests.test_rl_gym_kpis` and
   `tests.test_rl_gym_env`: 304 tests, 1 failure, 1 skipped. The failure,
   `test_rl_gym_env.TestObservationContract.test_the_contract_matches_the_committed_artifacts`,
   asserts `wait_normalizer_s == 1500.0` and gets 2092.0. That comes from `3b0ca40`'s
   `op_max_wait_time` change (Ritun's open `wait_normalizer_s` question of 2026-12-30), not from
   P2.23. The asserts before it pass: observation length 129 and the P2.19 layout fingerprint, so
   turning declines off leaves the observation's shape and contract unchanged.

Not run: the P1.10 gate and the full suite. The gate fails by construction until the one-time
re-establishment (After Phase 2, step 1), which this change joins.

VERIFY findings:
- `_check_rider_decline_config` accepts `none` with the `logit` and `ramp` parameters present:
  matched. Under `none` it checks only that the retired switches are unset; all ten runs loaded.
- Nothing besides `choose_offer` reads `rider_decline_model`, and nothing assumes a decline:
  matched for the model key. It is read only in `TravelerModels.py`, by `_rider_decline_model`,
  which `_check_rider_decline_config` and `_rider_decline_probability` (called from
  `choose_offer`) use. `kpis.py`'s decline rate is 0.0. Two places pin the pre-change decline
  counts: `evaluate.py --verify` check 5 expects P1.10's figures (118 declines, 318 accepted, …)
  and `tests/test_rl_gym.py::test_reward_counts_reconcile_with_the_baseline` reads
  `docs/baseline_user_stats.csv`. Both already fail by construction. The first is hard-coded, so
  it needs new figures at the re-establishment, not just new baselines.
- The spec's claim that code and config are unchanged since the what-if: confirmed by
  verification 1.

Decisions: the two in the STARTED entry. Not asked, and Ritun's to confirm: leaving
`tests/test_rl_gym_env.py` alone (above).

Scripts, comparison output and test log: `studies/example_study/results/p2_23_analysis/`
(git-ignored).

**Stopping here.** No commits made (§0).

---

## P2.24 — STARTED 2026-12-31 13:48
Files I will touch: src/FleetSimulationBase.py, src/misc/globals.py,
studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv, tests/test_plan_retiming.py
(new), docs/SDPDP_GYM_SPEC_v2.md (§2.2, §2.5, §2.8), docs/RL_GYM_PROGRESS.md

Ritun asked for it (2026-12-31), the second of P2.23–P2.26. P2.23 is committed (`01167f6`).
Re-time every vehicle plan from the vehicle's position at each ETA update, every 10 s, through
FleetPy's existing forced plan update.

## P2.24 — PAUSED 2026-12-31 13:55 — a VERIFY item differed; awaiting Ritun's decision

No code changed. The spec's VERIFY line "`update_plan` with no passed legs changes only planned
times and the feasibility flag, never stops, their order, locks or assignments" **DIFFERED**:
- `VehiclePlan.update_plan` step 2 can lock the first stop (`set_locked(True)`, when the
  vehicle's current leg is locked and ends there) and set its start time
  (`set_started_at(veh_obj.cl_start_time)`, during a stop process).
- `update_tt_and_check_plan` with `keep_feasible=True` (what `update_plan` passes by default)
  sets `infeasible_locked` on every stop up to the last infeasible one whenever the re-timed plan
  breaks a latest-pickup time or capacity. Nothing ever clears it, and
  `insertion.insert_prq_in_selected_veh_list`'s loop skips placing a new pickup before such a
  stop.

These are what happens today at leg ends, boarding starts and insertions; forced re-timing would
do it every 10 s.

Measured before any change (probe forcing the update every step, reference day, seed 42, against
an unforced run of the same seed; `studies/example_study/results/p2_24_analysis/`):
- 52,416 update calls with no passed legs (6 in the unforced run). Stops or their order changed:
  0. numpy's global random state moved: 0. `structural_feasible` turned False: 0. First stop
  locked: 4. Stop start time set: 51. Plan returned time-infeasible: 2,691.
- Stops newly infeasible-locked: 91 (31 by the forced calls, 60 at leg ends), against 89 in the
  unforced run, all at leg ends. The two runs diverge after the first forced update, so this
  compares orders of magnitude, not pairs.
- Waiting riders' planned pickup moved 17,727 times on forced updates: 56% later, 44% earlier,
  median +0.3 s, 90% within -8.7 s and +6.4 s per update, extremes -275 s and +265 s.

The other two VERIFY items, by reading: `RLPoolingIRSOnly` does not override
`receive_status_update`, and `PoolingIRSOnly`'s override adds only the `pos_veh_dict` append,
which runs every step already; matched. Re-timing draws no random number: matched (above).

*Correction to the entry above: the loop that skips infeasible-locked stops is in
`insertion.simple_insert`, not `insert_prq_in_selected_veh_list`.*

### P2.24 pause, addendum 2026-12-31 14:16: what causes the infeasible locks

Ritun asked whether a higher `op_max_wait_time` later (the operator always finding a vehicle,
rejection left to the agent) would change the choice. For this operator a stop is
infeasible-locked when the re-timed plan breaks one of three limits:
- a pickup after `rq_time + op_max_wait_time` (`PlanRequest.t_pu_latest`; nothing in this
  operator tightens it after the offer: `_lock_vid_rid_pickup` is never called);
- a drop-off after the rider's pickup + `max_trip_time` = (100 + `op_max_detour_time_factor`)/100
  × (direct travel time + boarding time), i.e. 1.45 × at the committed 45;
- capacity.

The same probe, now classifying each lock (seed 42; `p2_24_analysis/probe2_*`):

| | pickup window | ride-time limit | total |
|---|---|---|---|
| today (all at leg ends) | 1 | 88 | 89 |
| forced every step: forced updates | 6 | 25 | 31 |
| forced every step: leg ends | 0 | 60 | 60 |

Almost every lock comes from the ride-time limit. A higher `op_max_wait_time` would remove the
pickup-window locks under either option, but not the ride-time ones, so it barely changes the
comparison.

### P2.24 pause, addendum 2026-12-31 14:32: extra locks under option 1, ten seeds

Ritun asked for the probe that decides between option 1 (forced update every 10 s, which also sets
infeasible locks) and option 2 (times refreshed every 10 s, locks only where today's code sets
them). `p2_24_analysis/probe_extra_locks.py`, run as option 1 on the reference day, seeds 42–51,
stock greedy. Every keep-feasible re-timing that today's code also makes (status update with
passed legs, the forced update at a boarding or alighting start, `assign_vehicle_plan`, fleet
sizing) tags the stops it would lock. A lock without the tag is one option 2 would not have at
that moment. Each `simple_insert` call counts the pickup positions it skips because of an
infeasible lock.

Found along the way: `PlanStop.copy()` does not copy `infeasible_locked`, so every newly
assigned plan (a copy) starts without locks, and `assign_vehicle_plan` re-applies them only if
the new plan is still infeasible. A lock lasts until the vehicle's next assignment or until its
stop is done, not for good as the pause entry said.

Mean per day over ten seeds (per-seed values in `lockprobe_s*.json`):
- 5,340 insertion searches (vehicle × request).
- Stops newly locked: 41.3 by option 1's extra re-timings, 38.0 by today's re-timings.
- Pickup positions skipped because of a lock option 2 would not have had: 81.1 on plans that were
  late at that moment (harmless: every insertion into a late plan fails anyway), and **31.3 on
  plans that were on time (seeds: 3–56), in 22.0 searches for 21.8 of the 445 requests**. Those
  are the insertions option 1 may block; an upper bound, since a skipped position can be
  infeasible for other reasons.
- For comparison, positions skipped on on-time plans because of locks both options set: 45.6.

Not measured: the effect on served riders, waits or cancellations. That needs option 2 built and
compared, and the runs would be unpaired.

### P2.24 pause, addendum 2026-12-31 14:43: how stale riders' ETAs are today

Ritun asked whether re-timing is needed at all, or whether today's plan updates (leg ends, boarding
starts, insertions) are enough. Measured on today's code, unchanged
(`p2_24_analysis/probe_staleness.py`, stock greedy, reference day, seeds 42–51). At every step,
just before the cancellation check, a copy of each vehicle's plan is re-timed from the vehicle's
position; for each waiting rider the gap between that fresh pickup time and the stored one is
recorded. One record is one 10 s step of waiting. The real plans are untouched: each run's
`1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` are byte-identical to
`p2_23_s<seed>`.

Means over ten seeds (per-seed values in `stale_s*.json`), about 20,500 waiting steps a day for
443 riders:
- Gap, fresh minus stored: median 0 s, middle half -10 to +15 s, 90% within -54 to +90 s, 98%
  within -102 to +187 s; mean +6.6 s; later in 47% of steps, earlier in the rest.
- Share of waiting time with the stored ETA more than 1 min off: 12.8%; more than 2 min: 3.7%;
  more than 5 min: 0.2%.
- Per rider, the largest gap during the wait: median 37 s; over 1 min for 139 riders a day (31%),
  over 2 min for 43 (10%), over 5 min for about 2.
- Stored pickup already in the past (overdue): 3.4% of waiting time; by a median of 34 s, 95th
  percentile 3 min, 99th 5 min.
- A rider's stored pickup changes every 62 s at the median (75th percentile 3.3 min, 95th
  7.8 min). The estimate of "about every 5 minutes" given to Ritun before this measurement was too
  pessimistic.

## P2.24 — DROPPED 2026-12-31 14:55 — Ritun's decision

- Asked: drop P2.24 and keep today's plan updates (leg ends, boarding starts, insertions), now
  that the staleness measurement shows riders' ETAs are within 1 min of a fresh re-timing for 87%
  of waiting time and within 2 min for 96%?
  Ritun: yes, drop it and make the edits.

No code or config was changed by P2.24. The only changes are this log, the spec, and the
git-ignored probe folder `studies/example_study/results/p2_24_analysis/`, which holds the three
probes and their per-seed output. It also left six probe run folders in `results/`:
`p2_24_probe_s42`, `p2_24_probe_s42_unforced`, `p2_24_lockprobe_s42` … `_s51`,
`p2_24_stale_s42` … `_s51`.

Spec edits (`docs/SDPDP_GYM_SPEC_v2.md`):
- P2.24's heading says "DROPPED by Ritun; do not start", with a paragraph on why (the VERIFY that
  did not hold, the measurements, the overdue gap). The original text is kept as a record.
- P2.25 gains the **overdue rule**, Ritun's decision of 2026-12-31: the rider's ETA is
  `E = max(planned pickup, now)`, with `R = E − t` and `L = max(0, E − P_q)`. A vehicle whose
  stored pickup has passed therefore shows no wait left but growing lateness. Also new: a note
  that the ETA is today's plan time, with the measurement, and a unit test for an overdue vehicle.
  Its proposed refusal of `remaining` without re-timing is replaced. Byte-identity is now
  checked against P2.23's code, not P2.24's. Under `gdm_wait_measure = total` (the default) the
  wait is read as today, without the overdue rule; `L` uses `E` but counts only when β > 0, so
  the defaults stay draw for draw.
- P2.26: "P2.24's re-timing every 10 s" is out of the fixed settings, and step 1's scripted paths
  are to include the stepwise updates riders see. A new decision 3 is `ETA_update_interval`
  (10 s recommended, against 20 s now). Ritun's "try 10 s" was about P2.24's re-timing, so this
  is not settled. Its comparison runs are P2.23's.
- P2.23's, P2.25's and P2.26's headers note that P2.24 was dropped. After Phase 2 step 1 and the
  §10 exception no longer name P2.24.

*Correction to the entry above: the probe run folders number 22, not six: `p2_24_probe_s42`,
`p2_24_probe_s42_unforced`, `p2_24_lockprobe_s42` … `_s51` (ten) and `p2_24_stale_s42` … `_s51`
(ten). P2.23's env-driven run folder,
`example_depot_time_pool_irsonly_rs_42_2024-06-20_s42_env0_pid7622_ep1`, is also still there.*

### After the P2.24 drop — 2026-12-31 15:02

- Asked: `ETA_update_interval` for P2.26 (decision 3): 10 s or 20 s?
  Ritun: 10 s is fine. Spec P2.26 decision 3 now reads "decided, 10 s"; the config moves in P2.26.
- Asked: delete the probe run folders?
  Ritun: if it is safe. Deleted by exact name, 23 folders: `p2_24_probe_s42`,
  `p2_24_probe_s42_unforced`, `p2_24_lockprobe_s42` … `_s51`, `p2_24_stale_s42` … `_s51`, and
  P2.23's env-driven run `example_depot_time_pool_irsonly_rs_42_2024-06-20_s42_env0_pid7622_ep1`.
  Each one's `00_config.json` named its own folder, and no kept script reads them. Kept:
  `p2_24_analysis/` (probes and per-seed results), `p2_23_analysis/`, and P2.23's
  `p2_23_s42` … `_s51`, which P2.25 compares against byte for byte. The reference run's folder
  lists the same files before and after. Older env-driven folders from earlier sessions were not
  touched.

---

## P2.25 — STARTED 2026-12-31 15:02
Files I will touch: src/demand/TravelerModels.py, src/FleetSimulationBase.py, src/misc/globals.py,
tests/test_diffusion_model.py (new), docs/SDPDP_GYM_SPEC_v2.md (§2.5, P2.25 if needed),
docs/RL_GYM_PROGRESS.md

Ritun asked for it (2026-12-31), after P2.24 was dropped (`d562865`). The diffusion model gets
the remaining-wait measure, the broken-promise term and the overdue rule, behind new keys whose
defaults reproduce today's model draw for draw. The reference config does not switch in this item.

## P2.25 — DONE 2026-12-31 15:19 — awaiting Ritun's verification

Files changed:
- `src/demand/TravelerModels.py`
  - Three module-level, pure helpers: `gdm_config` (reads and checks `gdm_wait_measure` and
    `gdm_broken_promise_weight`), `gdm_effective_wait` (W = R + β·L with the overdue-rule ETA
    `E = max(planned pickup, now)`), and `gdm_offer_quality` (today's quality expression, moved
    unchanged).
  - `RequestBase.__init__` checks the new keys at demand load and sets `gdm_revised` plus the new
    per-rider attributes.
  - `decision_model` judges the effective wait at every tick instead of once per call. It fixes the
    quote at the first walk step from the rider's own offer, `rq_time + t_wait`. It treats an
    absent or empty `decision_threshold_upper` or `max_decision_time` as off, and records
    `gdm_end_reason` (`lower`, `upper` or `deadline`).
  - New `gdm_cancels`.
  - `record_data` writes `gdm_quoted_pickup_time`, `gdm_max_lateness` and
    `gdm_effective_wait_at_decision` only when `gdm_revised`.
  - Every edit carries `# RL-GYM: P2.25`.
- `src/FleetSimulationBase.py` — `_check_request_cancellations_diffusion_model` asks
  `rq_obj.gdm_cancels(...)` instead of testing the state itself. With a deadline that is the same
  test as before; without one, the end reason decides.
- `src/misc/globals.py` — `G_GDM_WAIT_MEASURE`, `G_GDM_BROKEN_PROMISE_WEIGHT` and the three
  `G_RQ_GDM_*` record keys.
- `tests/test_diffusion_model.py` (new) — 26 tests. They include a verbatim copy of the method
  before P2.25 as the draw-for-draw reference, and `run_walk`, which plays the simulation's
  cancellation check on scripted ETA paths.
- `docs/SDPDP_GYM_SPEC_v2.md` — §2.5's post-match cancellation row describes the revision.

Verification:
1. `tests.test_diffusion_model`: 26 tests, OK.
   - New keys absent: the same state after every call, the same decision and decision time, and
     the same numpy random state as the pre-P2.25 method. Checked on constant ETAs from 300 to
     2,000 s × 25 seeds (both outcomes occur), an ETA jump inside the decision × 50 seeds, and a
     walk that reaches the deadline.
   - The revised walk:
     - a content rider whose state passed +80 still cancels after a 40-min rise, and is kept if
       the old +80 threshold is set;
     - no deadline: the walk continues past 30 s;
     - `W` falls by the tick between plan reads;
     - an overdue vehicle raises the recorded lateness with the clock;
     - on 150 paired seeds a 15-min rise cancels whenever a 10-min rise does, and no later;
   - Plus `gdm_cancels`, the records, and the config refusals.
2. Stock greedy on the reference day with the committed config, new keys absent, seeds 42–51
   (`results/p2_25_s42` … `_s51`), against P2.23's `p2_23_s<seed>`. Byte-identical on all ten:
   `1_user-stats.csv`, `2-0_op-stats.csv`, `2_vehicle_types.csv`, `final_state.csv`,
   `rl_output_rows.json`, `standard_eval.csv` and `standard_mod-0.0_veh_eval.csv`.
   `3-0_op-dyn_atts.csv` is identical apart from its timer columns (see the finding below), and
   `00_config.json` apart from names.
3. Env-driven greedy on (2024-06-20, 42)
   (`results/example_depot_time_pool_irsonly_rs_42_2024-06-20_s42_env0_pid10242_ep1`):
   `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` byte-identical to stock
   `p2_25_s42`.
4. Smoke run, the revised model switched on in memory with the unit tests' illustrative,
   unfitted values (`results/p2_25_revised_smoke_s42`, seed 42). Values: remaining, β 1, dt 1 s,
   ρ 0.995, σ² 1, θ −100, w1 600, w2 1800, no upper threshold, no deadline,
   `ETA_update_interval` 10.
   - It runs end to end and writes the three new columns; 445 accepted, 46 cancelled (10.3%),
     397 served.
   - Cancellations come 1.6–17.5 min after the request (median 3.0), and the deadline is never
     reached.
   - The recorded quote equals `rq_time` + the offered wait for every accepted rider.
   - Not a fit: P2.26 sets the values.
5. With `tests.test_rl_gym_rolling_stats`, `tests.test_rider_decline_model`,
   `tests.test_rl_gym_reward`, `tests.test_rl_gym_kpis` and `tests.test_rl_gym_env`: 330 tests,
   1 failure, 1 skipped. The failure is the known
   `TestObservationContract.test_the_contract_matches_the_committed_artifacts`
   (`wait_normalizer_s` 2092 != 1500, since `3b0ca40`), unchanged from P2.23.

Not run: the P1.10 gate and the full suite, which fail by construction until the
re-establishment. Two runs of the new code on one seed were not run separately; verification 2
compares two codes on the same seeds and found them identical.

VERIFY findings:
- The quote: the rider's own offer `t_wait` equals the operator-side quote that
  `observers.quoted_pickup_time` reads: matched. A read-only hook compared
  `rq_time + offer[op][t_wait]` with `quoted_pickup_time(operator, rid)` for every accepted rider:
  445 of 445 equal on each of the ten seeds and on the smoke run.
- No reader of `1_user-stats.csv` requires an exact set of columns: matched. `kpis.read_user_stats`
  reads columns by name, `output_integrity` counts rows, and `evaluate.py` only compares bytes
  against the baselines (the gate). Under the defaults no column is added anyway.
- §5.2's rule that no observer reads a diffusion-model attribute: holds. Nothing under
  `src/rl_gym/` reads `gdm_*`; the quote check above reads the operator side.
- Found along the way: **`3-0_op-dyn_atts.csv` has three timer columns, not two.** P2.14 (§8,
  ~line 3190 and ~3226) names `user_requests` and `dyn_fleetsizing_strategy` as the only varying
  columns. `reservation_time_trigger` (`G_FCTRL_CT_RES`, `FleetControlBase` ~line 759) is also
  `round(time.perf_counter() - t0, 3)`. It is usually 0.0 at that rounding, but on seed 44 one
  step read 0.001 against 0.0, with six runs in parallel. Every other file of that seed is
  byte-identical. Proposed correction for Ritun: name all three in P2.14's text. Not changed here.

Decisions: none asked in this item. Ritun's earlier decisions applied: remaining wait, lateness
against the original quote, no credit for early pickups, current (forgiving) lateness, and the
overdue rule.

Run folders created: `p2_25_s42` … `_s51`, `p2_25_revised_smoke_s42`, and the env-driven folder
above (git-ignored). Script, comparison and test log: `studies/example_study/results/p2_25_analysis/`.

**Stopping here.** No commits made (§0).

---

## P2.26 — STARTED 2026-12-31 15:27
Files I will touch: dev/fit_diffusion_model.py (new),
studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv, docs/SDPDP_GYM_SPEC_v2.md
(§2.3, §2.5, §2.8, stale references to the old wait bounds), docs/RL_GYM_PROGRESS.md

Ritun asked for it (2026-12-31), after P2.25 (`9282ffb`). Fit the revised diffusion model to the
design targets offline (step 1), switch the reference config and check the whole system on the
reference day (step 2), then run five training days across demand levels (step 3). Report and
stop: Ritun decides whether the model needs changes.
Decisions before starting: decision 3 is settled (`ETA_update_interval` 10 s). Decision 1, where
the fitting script lives, was not answered; I am following the recommendation (`dev/`), which
Ritun can reverse before anything is committed. Decision 2 (`wait_normalizer_s`) stays open and is
not needed here.

## P2.26 — PAUSED 2026-12-31 15:53 — step 1 done; no parameter set meets every target

No config change yet: steps 2 and 3 wait for Ritun's decision, as P2.26 says ("report the closest
set and which targets conflict; Ritun decides").

Step 1, offline (`dev/fit_diffusion_model.py`; output in
`studies/example_study/results/p2_26_analysis/`):
- **The vectorised walk equals `decision_model` draw for draw.** `check`: 330 of 330 sampled
  riders (30 per scenario, 79 of them cancelling) gave the same outcome and the same cancellation
  tick as the real method driven through the unit tests' `run_walk`.
- **Scenarios.**
  - Targets 1–4 as the spec states them. Target 2's riders are quoted as on the decline-off
    reference day: 4,450 offered waits of accepted riders from `p2_23_s42` … `_s51`, median
    9.4 min.
  - Read for targets 3–4: "+10 min at minute 3" means a pickup at 20 min, "+5 min" a pickup at
    15 min, and "falls to 15 min" a pickup at 15 min from the request.
- **Search.**
  - Loss: squared misses in units of each target's tolerance.
  - 600 random parameter sets at 2,000 paths, then Nelder–Mead from the best four at 4,000 paths
    with common random numbers. All four ended missing the same targets. The best was refined once
    more (loss 9.6).
- **Closest set:** w1 73 s, w2 1,686 s, ρ 0.996674 (memory 301 s, half-life 3.5 min), σ² 120.45,
  θ −241.2 (0.80 of the steady state), β 0.821. dt is 1 s, with no upper threshold and no
  deadline.

Checked at 20,000 paths per scenario on fresh random numbers (`fit_report_20k.json`):

| target | achieved | wanted |
|---|---|---|
| 1: quoted 5 / 10 / 15 / 20 min | 0.8 / 3.0 / 11.3 / 30.9 % | ≤1 / 3 / 10 / 30 % |
| 1: quoted 25 / 30 / 35 min | **61.1** / 87.5 / 96.6 % | 65 / 90 / 97 % |
| 2: median quote → cancellation; first minute; last 2 min | 4.1 min; 1.6 %; 1.1 % | 3–5 min; ≤10 %; ≤5 % |
| 3: quoted 10, +10 min at minute 3 | 57.3 % (20-min quote 30.9 %) | ~55 % |
| 3: median after that rise | **4.8 min** | 2–4 min |
| 3: quoted 10, +5 min at minute 3 | **13.5 %** (15-min quote 11.3 %) | ~20 % |
| 4: quoted 25, falls to 15 at minute 2 | **23.5 %** | ≤20 % |

The overall level of target 2's riders, 12.6% cancelling with constant ETAs, is inside target 5's
10–20% before broken promises add to it.

Which targets conflict:
- **The two rise targets, under a linear β·L.** Scanning β alone on the closest set:
  - β 0.8 gives +10 min 55% but +5 min 13%;
  - β 1.2 gives +5 min 19% but +10 min 78%.

  The targets want a 5-min rise to count relatively more than a 10-min one; a term proportional
  to the lateness cannot do that.
- **The 2–4-min reaction and the improvement case (≤20%) against the rest.** Both need riders to
  forget faster, i.e. a shorter memory. The improvement case does not depend on β (it is 22.9% at
  every β scanned). Every fit settled on 300 s or more of memory, which the constant-ETA curve and
  target 2's timing favour.
- **Quoted 25 min (61.1%)** is noise in the fit. It read 63.8% on the 4,000 paths the fit used and
  61.1% on fresh numbers. A refit at more paths should bring it back within 3 points.

### P2.26 resumed — 2026-12-31 (Ritun's decision)

- Asked: (A) relax the three missed targets and continue, (B) refit favouring them, or (C) change
  the broken-promise term so small delays count more (a code change), for the conflicts above?
  Ritun: go with A, then run step 2.
- The relaxed targets: 5-min rise about 13% (was about 20%), median reaction 2–5 min (was 2–4),
  improvement at most 25% (was at most 20%). Spec P2.26 and `dev/fit_diffusion_model.py` now carry
  them, with a note of the originals.
- Next: refit at more paths (the 25-min point read 61.1% on fresh numbers), report at 20,000 paths,
  switch the reference config, and run step 2. Step 2's check (at least a quarter of
  cancellations after an ETA rise of 3 min or more) shows whether small delays need option C.

### P2.26 step 1 (relaxed targets) and step 2 — 2026-12-31 20:47

**Step 1, refit to the relaxed targets.**
- Nelder–Mead from the closest set: 10,000 paths, 300 evaluations, loss 0.34.
- Checked at 20,000 paths on fresh numbers: every target met, loss 0.93.
  - Target 1: 0.5 / 2.5 / 10.6 / 31.0 / 63.3 / 89.5 / 97.6 %.
  - Target 2: median 3.9 min; 1.6% in the first minute; 0.8% in the last 2 min.
  - Target 3: +10 min 55.4%, median 4.8 min after the rise; +5 min 11.8%.
  - Target 4: 24.0%.
- The rounded values written to the config meet them all too (`config_values_report_20k.json`).

**Reference config switched** (`constant_config_depot_cali_sc_1.csv`, CRLF kept, one line per key,
two new lines):

| key | value |
|---|---|
| `waiting_time_lower_bound` / `_upper_bound` | 76.4 / 1669.7 (were 700 / 1500) |
| `diffusion_model_time_step` | 1 (was 0.05) |
| `decision_feedback_rate` | 0.996386 (was 0.99) |
| `random_term_variance` | 103.13 (was 5) |
| `decision_threshold_lower` | −220.82 (was −80) |
| `decision_threshold_upper`, `max_decision_time`, `max_dec_time_def_state_lower_bound` | empty, i.e. off (were 80, 30, −7) |
| `ETA_update_interval` | 10 (was 20) |
| `gdm_wait_measure` (new) | remaining |
| `gdm_broken_promise_weight` (new) | 0.76 |

The section header line says so. The loader reads the empty cells as `None`.

**Step 2, reference day, stock greedy, seeds 42–51** (`results/p2_26_ref_s42` … `_s51`;
`p2_26_analysis/p2_26_runs.py`, `step2_analysis.txt`). A read-only hook recorded each rider's
planned pickup at the first walk read. Seeds 42 and 43 were run again after the hook's file failed
to save a numpy integer; the simulation had finished.

Means per day:
- **Target 5:** 79.4 of 444.9 accepted riders cancel, 17.9% (wanted 10–20%).
- **Check:** 39.3% of cancellations come after an ETA rise of 3 min or more since the quote
  (`gdm_max_lateness` ≥ 180 s); wanted at least 25%.
- **Same-step pushes:** 19.0 riders a day are pushed more than 5 min before the walk first reads
  their pickup. 16.5 of them cancel (87%), which is 20.8% of all cancellations.
- **Timing:** median 4.6 min from the request to the cancellation; 2.0% within the first minute;
  0.4% in the last 2 min before the planned pickup.
- **Against P2.23** (old model, declines off):

  | | P2.23 | P2.26 |
  |---|---|---|
  | served | 364.0 | 363.5 |
  | mean wait | 554 s | 561 s |
  | fleet km | 2,522 | 2,618 (+96, +3.8%) |
  | cancellations a day | 79.0 | 79.4 |

  The cancellation count is about the same, but the old ones were all decided within 40 s,
  while the new ones come over several minutes, after vehicles have started driving to the
  riders.

Chance of cancelling by offered wait, simulation against the offline constant-ETA curve at the
bin's upper end:

| offered wait (min) | 0–5 | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 | 30+ |
|---|---|---|---|---|---|---|---|
| simulation | 1.3% | 6.5% | 12.7% | 31.9% | 55.6% | 80.6% | 95.0% |
| offline, ETA never changes | 0.5% | 2.5% | 10.6% | 31.0% | 63.3% | 89.5% | 97.6% |

At short offered waits the simulation is above the constant-ETA curve: the delays and pushes that
follow the quote. At long waits it sits below the bin-end value, as a bin average should.

### P2.26 step 3 — demand variation — 2026-12-31 21:25

Stock greedy, declines off, the fitted config, seeds 42–51 on five training days
(`results/p2_26_<day>_s42` … `_s51`, 50 runs), plus step 2's reference day. Run under
`caffeinate -i`. `p2_26_analysis/step3_analysis.txt`. Means per day:

| day | requests | accepted | cancel | share | served | mean wait | km | after ETA rise ≥3 min | after same-step push | median to cancel |
|---|---|---|---|---|---|---|---|---|---|---|
| 2024-04-16 | 356 | 356.0 | 46.1 | 12.9% | 306.9 | 504 s | 2,075 | 44.7% | 27.8% | 4.4 min |
| 2024-01-09 | 406 | 406.0 | 70.7 | 17.4% | 331.3 | 534 s | 2,260 | 42.0% | 21.5% | 4.6 min |
| 2024-06-20 (ref) | 445 | 444.9 | 79.4 | 17.9% | 363.5 | 561 s | 2,618 | 39.3% | 20.8% | 4.6 min |
| 2024-09-18 | 456 | 456.0 | 89.9 | 19.7% | 361.1 | 551 s | 2,519 | 39.9% | 21.0% | 4.8 min |
| 2024-10-31 | 554 | 553.6 | 120.5 | 21.8% | 429.1 | 577 s | 2,810 | 37.3% | 18.3% | 4.5 min |
| 2024-06-06 | 634 | 632.3 | 167.2 | 26.4% | 461.1 | 627 s | 2,990 | 39.4% | 16.2% | 4.6 min |

- **The share rises with demand, smoothly and monotonically**, from 12.9% on the quietest training
  day to 26.4% on the busiest. It does not vanish on quiet days.
- **It goes over 20% on the two busiest days:** 21.8% at the 90th percentile and 26.4% on the
  busiest, which has 42% more requests than the reference day.
- **The rider side is the same on every day.** The chance of cancelling by offered wait is similar
  across days: 11–17% at 10–15 min, 44–63% at 20–25 min, 78–81% at 25–30 min. The share also
  after ETA rises stays at 37–45%, and the timing (median 4.4–4.8 min, at most 2% in the first
  minute, at most 1.5% in the last 2 min) does not move.
- **What rises with demand is the service:** longer offered waits, more riders pushed within a
  step (15 to 32 a day) and longer mean waits (504 to 627 s).
- Same-step pushes make up a smaller share on busy days (28% to 16%) although there are more of
  them, because other causes grow faster.
- **Stock against env-driven greedy on a training day:** on (2024-04-16, 42),
  `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` are byte-identical
  (`step3_d9_check.log`).

## P2.26 — DONE 2026-12-31 21:28 — awaiting Ritun's verification and his decision on the busy days

Files changed:
- `dev/fit_diffusion_model.py` (new). The walk is vectorised, with subcommands `mix`, `check`,
  `search`, `fit` and `report`. The targets are the relaxed ones (option A), with the
  originals noted. `dev/` needs no `# RL-GYM:` comment (§0).
- `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`: the fitted diffusion
  model, as in the step 1/2 addendum above. CRLF kept.
- `docs/SDPDP_GYM_SPEC_v2.md`:
  - §2.3: the ramp shares `waiting_time_lower_bound` with the diffusion model; the logit
    paragraph is marked historical.
  - §2.5: the cancellation row says the reference config uses the fitted model.
  - §2.8: parameter table rows, and a note on the ramp window.
  - §8 P2.26: targets 3 and 4 relaxed, with a note of the originals.

Verification:
1. **Step 1.**
   - `check`: the vectorised walk matched `decision_model` for 330 of 330 riders, in outcome
     and cancellation tick.
   - Search: 600 random sets, then Nelder–Mead from four, then a refit to the relaxed targets at
     10,000 paths.
   - At 20,000 paths on fresh numbers, every relaxed target is met, with the rounded config values
     too (`config_values_report_20k.json`).
2. **The config parses as intended.** `_base_scenario_parameters()` returns the fitted numbers,
   `None` for the three empty keys, `'remaining'`, and `rider_decline_model` `'none'`.
3. **Step 2** (reference day, 10 seeds): 17.9% of accepted riders cancel (target 10–20%); 39.3% of
   cancellations follow an ETA rise of 3 min or more (check at least 25%). Details in the addendum.
4. **Step 3** (five training days, 10 seeds each): the share rises with demand from 12.9% to 26.4%;
   the rider-side pattern is the same on every day. Details in the addendum.
5. **Env-driven greedy equals stock greedy** on a training day with the new config: (2024-04-16, 42)
   byte-identical in `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv`.
6. **Tests.** `tests.test_diffusion_model`, `test_rl_gym_rolling_stats`,
   `test_rider_decline_model`, `test_rl_gym_reward`, `test_rl_gym_kpis` and
   `test_rl_gym_env` on the switched config: 330 tests, 1 failure, 1 skipped. The failure is the
   known `wait_normalizer_s` assertion (2092 != 1500, since `3b0ca40`).

Not run: the P1.10 gate and the full suite (they fail by construction until the
re-establishment, which this change joins).

VERIFY findings:
- **"How stock greedy loads a `corpus/` day (P2.4's sweep did it)": DIFFERED.**
  - The stock-greedy harness (`evaluate.build_greedy_scenario_parameters` →
    `corpus.day_dir_for`) resolves held-out days only, by design (G2/G3).
  - P2.4's sweep ran through the env (`src/rl_gym/tools/corpus_sweep.py`, `day_dir`).
  - Step 3 ran stock FleetPy with `day_dir_name = corpus` and `rq_file` set directly in the
    parameters (`p2_26_analysis/p2_26_runs.py`); verification 5 shows it equals env-driven greedy
    on such a day.
  - Only this VERIFY line's wording in P2.26 is wrong; nothing else depends on it.
- **"A vectorised copy is allowed if first shown to match `decision_model` draw for draw":** done
  (verification 1).

Decisions:
- Asked: the targets that conflict (option A, B or C)? Ritun: A, then run step 2.
- Asked: run step 3? Ritun: yes.
- Decision 1 (where the fitting script lives) was not answered; the recommendation was followed
  (`dev/`). Decision 3 was settled earlier (10 s).

**For Ritun (P2.26's closing question: does the model need changes?).** The share stays above 10%
on the quietest day and rises smoothly with demand, but goes over 20% on the two busiest training
days: 21.8% and 26.4%. The rider-side response is the same on every day, so the rise comes from
the service: longer offered waits and more pushes. This is the intended mechanism.

Run folders created (git-ignored): `p2_26_ref_s42` … `_s51`, `p2_26_<day>_s42` … `_s51` for the
five days, and the env-driven `example_depot_time_pool_irsonly_rs_42_2024-04-16_s42_env0_pid13750_ep1`.
Scripts, fits, reports, analyses and logs: `studies/example_study/results/p2_26_analysis/`.

**Stopping here.** No commits made (§0).

### P2.26 reopened — 2026-12-31 22:06 — the level lowered (Ritun's decision)

- Asked (the DONE entry's closing question): does the model need changes, with the two busiest days
  over 20%? Options: (1) accept; (2) shift the whole curve to longer waits; (3) cap long quotes on
  the operator side.
  Ritun: he leans towards option 2; cancellations are a bit on the high side.
- Offline scan (6,000 paths), moving both wait bounds later, reference-day quote mix:
  +0 min 11.9%, +1 10.4%, +2 9.3%, +3 8.3%, +4 7.2%. Same-step pushes do not shrink with the
  shift, so the expected levels with +3 min are about 10% on the quietest day, 13% on the reference
  day and 20% on the busiest.
- Asked: +3 min, and re-run steps 2 and 3?
  Ritun: go with +3 min and re-run steps 2 and 3.
- The change: `waiting_time_lower_bound` 76.4 → 256.4 and `waiting_time_upper_bound`
  1669.7 → 1849.7. Every other fitted value stays. Riders tolerate 3 more minutes and otherwise
  behave the same. The design targets become the relaxed ones with every wait 3 minutes later.
  The new runs are named `p2_26_shift3_*`, so the first set stays for comparison.

### P2.26, option 2 (+3 min) — offline check and steps 2–3 re-run — 2026-12-31 22:27

**Offline**, at 20,000 paths on fresh numbers (`shift3_report_20k.json`, `report --shift-min 3`):
with every scripted wait 3 min later, the shifted model meets every relaxed target; the numbers
are within sampling noise of the unshifted fit's. The reference-day quote mix, with ETAs never
changing, falls from 12.4% to 8.6%.

**Config:** `waiting_time_lower_bound` 256.4, `waiting_time_upper_bound` 1849.7; section header
updated; CRLF kept. **Spec:** §2.3, §2.8 and P2.26 (a note under the targets).

**Steps 2 and 3 re-run**, stock greedy, seeds 42–51, the reference day and the five training days
(`results/p2_26_shift3_<ref|day>_s42` … `_s51`, 60 runs under `caffeinate -i`;
`shift3_analysis.txt`). Means per day, with the first fit in brackets:

| day | requests | cancel share | served | mean wait | km | after ETA rise ≥3 min | after push |
|---|---|---|---|---|---|---|---|
| 2024-04-16 | 356 | 10.9% (12.9) | 314.3 (306.9) | 548 s (504) | 2,129 (2,075) | 49.1% | 31.0% |
| 2024-01-09 | 406 | 13.9% (17.4) | 345.6 (331.3) | 589 s (534) | 2,355 (2,260) | 47.2% | 22.7% |
| 2024-06-20 (ref) | 445 | **14.0%** (17.9) | 380.3 (363.5) | 621 s (561) | 2,728 (2,618) | 43.7% | 23.5% |
| 2024-09-18 | 456 | 15.8% (19.7) | 378.6 (361.1) | 618 s (551) | 2,630 (2,519) | 42.1% | 22.3% |
| 2024-10-31 | 554 | 18.1% (21.8) | 449.1 (429.1) | 648 s (577) | 2,936 (2,810) | 41.3% | 21.9% |
| 2024-06-06 | 634 | **22.6%** (26.4) | 484.7 (461.1) | 711 s (627) | 3,113 (2,990) | 39.7% | 15.7% |

- **Target 5 (reference day 10–20%):** 14.0%. **Check (at least 25% after an ETA rise):** 43.7%.
- **All days are inside 10–20% except the busiest, at 22.6%.** The estimate was about 20%; the
  reduction is smaller on busy days because the system responds. Fewer cancellations mean more
  riders served, hence longer waits (reference +60 s, busiest +84 s) and more delays, which wins
  back part of the cancellations.
- **Timing is unchanged across days:** median 4.5–4.8 min from the request to the cancellation,
  at most 2% in the first minute, at most 2.1% in the last 2 min.
- **Same-step pushes:** 19.2 riders a day on the reference day, of whom 14.7 cancel (77%, was 87%);
  15.7–31.0% of cancellations by day.
- **The chance of cancelling by offered wait is similar across days.** On the reference day:
  1.7 / 4.9 / 9.0 / 22.4 / 39.1 / 62.5 / 81.5% by 5-min bin, against the shifted model's offline
  constant-ETA curve at each bin's upper end of 0.3 / 1.1 / 4.9 / 17.1 / 43.0 / 77.1 / 94.2%.

## P2.26 — DONE (option 2) 2026-12-31 22:30 — awaiting Ritun's verification

This replaces the earlier DONE entry's closing question: Ritun chose option 2, and the levels are
the "+3 min" ones above.

Files changed, against `9282ffb`:
- `dev/fit_diffusion_model.py` (new; `report --shift-min` added for option 2).
- `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`: the fitted model with
  both wait bounds 3 min later: 256.4 / 1849.7, dt 1, ρ 0.996386, σ² 103.13, θ −220.82, β 0.76,
  remaining wait. The upper threshold, deadline and deadline bound are empty;
  `ETA_update_interval` is 10.
- `docs/SDPDP_GYM_SPEC_v2.md`: §2.3, §2.5, §2.8, and P2.26 (relaxed targets, then the
  option-2 note).

Verification, in addition to the earlier DONE entry's:
1. The shifted model meets every relaxed target, moved 3 min later, at 20,000 paths.
2. The config parses: 256.4 / 1849.7, and `None` for the empty keys.
3. Steps 2 and 3 re-run on 60 runs, as above. The reference day is at 14.0% with 43.7% of
   cancellations after an ETA rise; every day is within 10–20% except the busiest, at 22.6%.
4. Tests on the shifted config: the same six modules, 330 tests, 1 failure (the known
   `wait_normalizer_s`), 1 skipped.
5. Env-driven against stock greedy: checked on a training day with the first fit (verification 5
   of the earlier DONE). The shift changes two config numbers and no code path, so it was not
   repeated.

Run folders (git-ignored): the 60 `p2_26_shift3_*` runs, plus the first fit's 61 (`p2_26_ref_*`,
`p2_26_<day>_*` and one env-driven folder). The first fit's runs are superseded and can be deleted.

**Stopping here.** No commits made (§0).

---

## Record: how the cancellation level was lowered after the first fit, and how to lower it further — 2026-12-31 22:52 (Ritun's request)

Ritun asked for a detailed record, so that the level can be lowered again if needed. Everything
below refers to the reference config `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`
as committed with P2.26.

### The lever: move both wait bounds later by the same amount

The quality the rider judges is `q(W) = +1` up to `w1`, linear to −1 at `w2`, −1 beyond, where
`W = remaining wait + β·lateness`. Moving both bounds later by Δ gives
`q(W; w1 + Δ, w2 + Δ) = q(W − Δ; w1, w2)`. **A rider then behaves as if every wait were Δ shorter,
i.e. tolerates Δ more**, and nothing else changes: memory, noise, threshold, broken-promise weight,
timing and reaction speed all stay as fitted.

- The design targets keep holding, with every wait Δ later. Checked for Δ = 3 min:
  `dev/fit_diffusion_model.py report --shift-min 3`, all relaxed targets met at 20,000 paths.
- The one small difference: the final Δ minutes of a wait, when W < Δ, read +1 under both settings,
  so no cancellation happens there either way.

### What was done

| | `waiting_time_lower_bound` | `waiting_time_upper_bound` | other keys |
|---|---|---|---|
| first fit (P2.26 step 1, option A) | 76.4 | 1669.7 | ρ 0.996386, σ² 103.13, θ −220.82, β 0.76, dt 1, remaining wait; upper threshold and deadline empty; ETA 10 s |
| **committed (option 2, Δ = +3 min)** | **256.4** | **1849.7** | unchanged |

### How large the effect was

Offline, the reference day's real quote mix with ETAs never changing (`fit_diffusion_model.py`,
6,000 paths; Δ = total shift from the first fit):

| Δ | P(cancel) at quoted 10 / 15 / 20 / 25 / 30 / 35 min | reference-day quote mix | +10 min rise | +5 min rise | improvement case |
|---|---|---|---|---|---|
| 0 | 2.8 / 10.3 / 31.1 / 64.1 / 90.8 / 97.8 % | 11.9 % | 55.2 % | 11.1 % | 24.9 % |
| +1 min | 2.1 / 7.9 / 26.0 / 57.4 / 86.9 / 97.0 % | 10.4 % | 46.9 % | 8.4 % | 21.1 % |
| +2 min | 1.5 / 6.0 / 21.4 / 50.2 / 82.5 / 96.0 % | 9.3 % | 39.6 % | 6.2 % | 17.4 % |
| **+3 min** | 1.2 / 4.9 / 17.0 / 44.0 / 77.2 / 94.4 % | 8.3 % | 32.6 % | 4.4 % | 14.3 % |
| +4 min | 0.8 / 3.7 / 13.8 / 37.8 / 71.2 / 92.4 % | 7.2 % | 25.9 % | 3.2 % | 11.8 % |

In the simulation (stock greedy, declines off, seeds 42–51; cancellations as a share of accepted
riders):

| day | requests | Δ = 0 | Δ = +3 min | change | per minute |
|---|---|---|---|---|---|
| 2024-04-16 | 356 | 12.9 % | 10.9 % | −2.0 | −0.7 |
| 2024-01-09 | 406 | 17.4 % | 13.9 % | −3.5 | −1.2 |
| 2024-06-20 (ref) | 445 | 17.9 % | 14.0 % | −3.9 | −1.3 |
| 2024-09-18 | 456 | 19.7 % | 15.8 % | −3.9 | −1.3 |
| 2024-10-31 | 554 | 21.8 % | 18.1 % | −3.7 | −1.2 |
| 2024-06-06 | 634 | 26.4 % | 22.6 % | −3.8 | −1.3 |

Three things limited the fall:
- **Feedback from the service.** Fewer cancellations mean more riders served: reference 363.5 →
  380.3, busiest 461 → 485. Mean waits then rise (reference 561 → 621 s, busiest 627 → 711 s), which
  wins back part of the cancellations. The busiest day came down to 22.6% against an expected ~20%.
- **Same-step pushes are a floor the shift barely touches.** On the reference day about 19 riders a
  day are pushed more than 5 min before they first react, and 77% of them still cancel
  (14.7 a day, about 3.3 points of the 14.0%). Only operator behaviour (an RL policy, or a change to
  how the heuristic inserts) lowers these.
- **The quietest day fell least** (−0.7 points a minute). Its waits are short and sit mostly below
  the curve's steep part.

**Rough guide for further shifts** (linear from the above; the response may flatten as pushes
become a larger share):

| Δ | quietest | reference | busiest |
|---|---|---|---|
| +4 min | ~10.2% | ~12.7% | ~21.3% |
| +5 min | ~9.5% | ~11.4% | ~20.0% |

What also moves with Δ: the +10 min rise case (55% → 33% at +3 → 26% at +4) and the +5 min rise
case (11% → 4% → 3%), so small delays matter less as Δ grows. The step-2 check, at least a
quarter of cancellations after an ETA rise of 3 min or more, went *up* (39.3% → 43.7% on the
reference day), because quote-driven cancellations fall faster than delay-driven ones.

### How to lower it further (recipe)

1. **Config.** For a total shift of S minutes from the first fit, set
   `waiting_time_lower_bound = 76.4 + 60·S` and `waiting_time_upper_bound = 1669.7 + 60·S`:
   S = 4 gives 316.4 / 1909.7, S = 5 gives 376.4 / 1969.7. Edit those two lines and the `##3`
   section header only.
   - The file has CRLF line endings and no final newline: edit bytes, not text (as P2.26 did with
     a short Python byte replacement).
   - Then check the parse: `src.rl_gym.evaluate._base_scenario_parameters()` must return the new
     numbers and `None` for the three empty keys.
2. **Offline check.** Write the new values into a params JSON, as
   `studies/example_study/results/p2_26_analysis/config_values_shift3.json` with the two bounds
   changed, then run:

       python dev/fit_diffusion_model.py report --mix studies/example_study/results/p2_26_analysis/offered_waits_p2_23.csv --params <new>.json --paths 20000 --shift-min S
       python dev/fit_diffusion_model.py report --mix <same> --params <new>.json --paths 20000 --out <curve>.json

   - The first must still meet every target (they hold S minutes later).
   - The second gives the constant-ETA curve at real waits, for the comparison in step 3.
   - If `offered_waits_p2_23.csv` is gone (the folder is git-ignored), rebuild it with
     `fit_diffusion_model.py mix --runs <ten decline-off reference-day runs>`.
3. **Simulation.** Run the six days (2024-06-20 and the five training days 2024-04-16, 2024-01-09,
   2024-09-18, 2024-10-31, 2024-06-06) × seeds 42–51 under `caffeinate -i`, six at a time:

       python studies/example_study/results/p2_26_analysis/p2_26_runs.py run --tag p2_26_shiftS --day <day> --seed <seed>
       python studies/example_study/results/p2_26_analysis/p2_26_runs.py analyze --tag p2_26_shiftS --fit <curve>.json

   - `p2_26_runs.py` runs stock FleetPy with `day_dir_name = corpus` for training days: the
     stock-greedy harness refuses training days by design.
   - A read-only hook records each rider's first-read pickup, used to count same-step pushes.
   - Look at: the share per day against 10–20%, the share after ETA rises (at least 25%), and the
     timing (median 3–5 min, at most 10% in the first minute, at most 5% in the last 2 min).
   - About 25 minutes on this machine.
4. **Tests.** Run `tests.test_diffusion_model`, `test_rl_gym_rolling_stats`,
   `test_rider_decline_model`, `test_rl_gym_reward`, `test_rl_gym_kpis` and
   `test_rl_gym_env`. Only the known `wait_normalizer_s` failure is expected until that question
   is settled.
5. **Record it.** Update spec §2.3 and §2.8, where the bounds appear, and the option-2 note under
   P2.26's targets; add a log entry and commit.

### Other levers, and why they were not used

- **β (broken-promise weight, 0.76).** Lowering it cuts delay-driven cancellations only. It weakens
  the reaction to broken promises, which Ritun wanted strong, and the +10 min rise target. The
  after-ETA-rise share (43.7%) leaves room if needed.
- **θ (threshold, −220.82).** More negative lowers everything, but also slows decisions (the timing
  targets) and changes the curve's shape: it needs a refit (`fit_diffusion_model.py fit`), not a
  one-line change.
- **σ² (noise).** Sets how wide the uncertain band is, not mainly the level; it also needs a refit.
- **Operator side.** A lower `op_max_wait_time` means fewer long quotes, but it is outside the
  cancellation model, changes rejections, and is tied to the open `wait_normalizer_s` question.
  The same-step pushes above are also operator behaviour.

### Files

- Committed: `dev/fit_diffusion_model.py`, the config, the spec, this log.
- Git-ignored, on this machine only: `studies/example_study/results/p2_26_analysis/`, which holds
  the search and fit outputs, `fit_A.json`, `config_values*.json`, the 20,000-path reports,
  `offered_waits_p2_23.csv`, `p2_26_runs.py`, `step2_analysis.txt` and `step3_analysis.txt`
  (first fit), and `shift3_analysis.txt` (final).
- Run folders kept: the 60 `p2_26_shift3_*` (final).
- Run folders deleted: the first fit's 61. Their per-day results are in `step2_analysis.txt`,
  `step3_analysis.txt` and the tables above.

### The run script moved into `dev/` — 2026-12-31 23:00 (Ritun's request)

`p2_26_runs.py` was only in the git-ignored `studies/example_study/results/p2_26_analysis/`. It
is now committed as **`dev/p2_26_runs.py`**, and the git-ignored copy is removed. This replaces the
script path in step 3 of the recipe above. Changes:
- The repo path comes from the file's location, not a hard-coded home directory.
- `--tag` is required.
- A run refuses to overwrite an existing folder of the same name unless `--overwrite` is given:
  FleetPy empties it.
- `pairs` prints the 60 "day seed" pairs for `xargs`.
- The P2.23 comparison is skipped when those runs are absent.
- The module docstring carries the full 60-run command.

Checked before removing the old copy:
- `analyze --tag p2_26_shift3` prints exactly the saved `shift3_analysis.txt`.
- A fresh `run --tag p2_26_devcheck --day 2024-06-20 --seed 42` is byte-identical to
  `p2_26_shift3_ref_s42` in `1_user-stats.csv`, `2-0_op-stats.csv`, `final_state.csv` and the
  hook's `p2_26_first_read.json`.
- Repeating that run stops with `FileExistsError`, and `run` without `--tag` is refused.
- The test folder was deleted.

Recipe step 3 now reads:

    caffeinate -i sh -c 'python dev/p2_26_runs.py pairs | xargs -n 2 -P 6 sh -c \
        "python dev/p2_26_runs.py run --tag p2_26_shiftS --day \$0 --seed \$1 > /dev/null 2>&1; echo \$0 \$1 \$?"'
    python dev/p2_26_runs.py analyze --tag p2_26_shiftS --fit <curve>.json

Still git-ignored and on this machine only: `offered_waits_p2_23.csv`; it can be rebuilt with
`dev/fit_diffusion_model.py mix`.

---

## Check: planned against actual stop durations — 2026-12-31 23:19 (Ritun's question, not a §8 item)

Ritun asked to confirm that the operator plans every stop at the constant 30 s, while the vehicle
actually stops for the maximum of the gamma-drawn boarding times. It holds. Nothing in the
repository changed.

### By reading the code

- **The plan.** `insertion_with_heterogenous_PUDO_duration` is FALSE, so `insertion.simple_insert`
  plans a new pickup or drop-off stop at `std_bt` = `op_const_boarding_time` = 30 s. A rider
  merged into an existing stop adds `add_bt` = `op_add_boarding_time` = 0. A planned stop is
  therefore 30 s however many riders board or alight there, and plan re-timing uses that 30 s.
- **The draws.** `BasicRequest_no_show.__init__` sets each rider's `duration_pudo_boarding` with
  `sample_PU_duration`: gamma with shape 0.800782948, loc 0, scale 1.082305279, in minutes, × 60.
  That is because `draw_stochastic_PU` is TRUE and `column_PUDO_duration_boarding` is empty.
  `duration_pudo_alighting` comes from the demand column `pudo_alighting_duration`. `PlanRequest`
  carries both as `real_duration_boarding` / `real_duration_alighting`.
- **The vehicle.** `FleetControlBase._build_VRLs` gives a boarding leg
  `duration = max(real boarding durations of the riders boarding there + real alighting durations
  of the riders alighting there)`. `SimulationVehicle` stays that long (`cl_remaining_time =
  ca.duration`), or `max(duration, no_show_wait_time)` (180 s) when a rider at the stop is a
  no-show (`Vehicles.py` ~line 663).

### On a run

Stock greedy on 2024-06-20, seed 42, with the committed config (`results/p2_26_shift3_ref_s42`).
The per-rider draws were rebuilt by constructing the simulation without running it, under a
throwaway scenario name whose folder was then removed. Every boarding leg in
`2-0_op-stats.csv` was then compared with the max rule.

- **Draws:** 445 riders, mean 59.5 s, median 40.0 s, 41% under 30 s, largest 534 s. The
  distribution's own mean is 52.0 s and its median 32.6 s (§2.5). Alighting: 30 s for every rider.
- **All 712 stops follow the max rule exactly:**
  - pickup only: 357 of 357, mean 63.1 s;
  - drop-off only: 345 of 345, mean 30.0 s;
  - both: 10 of 10, mean 54.8 s;
  - the 5 stops where two or more riders boarded last exactly as long as the longest draw.
- No stop in this run had a no-show wait, so that branch is checked by reading only.

### To be aware of

- **Alighting is not drawn.** `pudo_alighting_duration` is 30 s on every row of all 129 demand
  files (thursday/, corpus/, corpus_val/, corpus_eval/; 60,072 rows). So a drop-off-only stop
  always lasts exactly the planned 30 s, and at a mixed stop 30 s is a floor under the boarding
  draws: the service-time uncertainty is all at pickups. This is the setup spec §2.5 describes.
- **Stale in spec §2.5's PUDO row:** "the planner assumes the constant `op_const_boarding_time =
  300.0`" (it is 30 since `3b0ca40`). It is already on the list of references left stale by that
  commit. The row also does not spell out the max rule.

---

## Check: do per-link travel-time draws average out over a route? — 2026-12-31 23:47 (Ritun's question, not a §8 item)

Ritun suspected that, because travel times are drawn independently per link, the draws average
out over a route and stochastic travel time has little effect next to the hourly means. It holds.
Nothing in the repository changed.

### The CVs as they stand (`data/networks/example_network/base/edges.csv`, network data of 2026-12-30)

| group | roads | edges | length | peak CV | off-peak CV |
|---|---|---|---|---|---|
| group_1 | motorway, motorway_link | 480 | 230 km | 0.7 | 0.23 |
| group_2 | trunk, primary, secondary (+ links) | 4,256 | 542 km | 0.7 | 0.1 |
| group_3 | tertiary, residential, unclassified (+ links) | 4,866 | 560 km | 0.3 | 0.9 |

`NetworkBasic._draw_stochastic_tt_new` redraws every edge every 600 s, independently of every other
edge and of the previous window. The draw is lognormal with the current hour's mean (`hr_h`) and
SD = CV × mean. The peak CV applies when the redraw time is in 09:00–12:00 or 16:00–19:00 (both
ends inclusive), the off-peak CV otherwise. group_3's inversion (peak lower than off-peak) is
Ritun's open item of 2026-12-30.

### Link against route variability

The committed config, reference day, `p2_26_shift3_ref_s42` … `_s51`: 174,515 link traversals in
7,226 driving legs (`cv_check_analysis/route_cv.py`, output `route_cv.txt`). Each link's
actual time is divided by the hourly mean of the redraw in force when the vehicle entered it.

- **Per link the CV is as configured:**

  | | peak | off-peak |
  |---|---|---|
  | group_1 | 0.684 (0.7) | 0.222 (0.23) |
  | group_2 | 0.684 (0.7) | 0.101 (0.1) |
  | group_3 | 0.298 (0.3) | 0.863 (0.9) |

  Slightly below in each case: the redraw truncation of P2.21. Mean ratios are 0.99–1.00.

- **Per leg (a vehicle's drive between two stops) the CV falls with the number of links**, close to
  the independent-draw prediction `sqrt(Σ(cv·m)²) / Σ m`:

  | leg length | legs | links (median) | observed CV | prediction | 10th–90th percentile of actual/expected |
  |---|---|---|---|---|---|
  | < 1 min | 340 | 2 | 0.370 | 0.483 | 0.56–1.46 |
  | 1–2 min | 537 | 4 | 0.285 | 0.339 | 0.66–1.28 |
  | 2–5 min | 1,776 | 11 | 0.211 | 0.225 | 0.76–1.22 |
  | 5–10 min | 2,712 | 21 | 0.149 | 0.161 | 0.82–1.15 |
  | 10–20 min | 1,690 | 40 | 0.116 | 0.123 | 0.86–1.13 |
  | 20–60 min | 171 | 69 | 0.094 | 0.108 | 0.90–1.10 |

- **Overall:** the median leg is 6.5 min over 19 links. The time-weighted leg CV is 0.143, and the
  mean ratio 0.989 (P2.21's bias). The actual leg time is a median 28 s from the expected (90th
  percentile 106 s). Peak and off-peak differ little at leg level (0.193 against 0.181).

### The system with stochastic travel times switched off

The reference day, seeds 42–51, with `stochastic_tt` FALSE in memory only (vehicles drive on the
hourly means the operator plans with). `cv_check_analysis/run_tt_off.py`, runs
`results/cv_tt_off_ref_s42` … `_s51`. Against the committed model's runs, means per day:

| | stochastic (committed) | hourly means |
|---|---|---|
| cancellation share | 14.1% | 14.5% |
| served | 380.3 | 378.5 |
| mean wait | 621 s | 598 s |
| fleet km | 2,728 | 2,655 |
| cancellations after an ETA rise ≥ 3 min | 44.0% | 42.2% |
| riders never late against the quote | 35.0% | 15.9% |
| riders late > 5 min at some point | 10.6% | 9.4% |
| pickup minus quote: median / 90th percentile / SD | 1 s / 176 s / 153 s | 0 s / 133 s / 129 s |

- **The cancellation level does not move, and lateness happens anyway.** With deterministic
  travel, 84% of riders run late at some point. That comes from pickups taking about 63 s on
  average against the planned 30 s, and from same-step pushes.
- **Stochastic travel time only widens the spread of pickup times**, by about a fifth (SD
  129 → 153 s). Faster draws also make some riders early.
- **Of the four uncertainties, travel time is the weakest in its effect on the system.**

### What this means

- **Raising the link CVs alone would not fix it.** With independent draws, a 6.5-min leg at CV 0.3
  needs link CVs of about 1.3. That is implausibly heavy-tailed per link, and it enlarges the
  redraw bias of P2.21, which grows with CV².
- **What is missing is correlation.** Real congestion is shared by neighbouring links and
  persists over time. A shared factor does not average out:
  `route CV² ≈ CV_factor² + CV_link² · Σm²/(Σm)²`.
- **That is a change to the stochastic travel-time model,** which §10 keeps out of scope unless
  Ritun makes it a work item. He asked what such an item would be; not started.
- The H3 resolution-7 cells on the edges (`mid_h3_id`: 37 cells, the same as the RL zone
  features; median 158 edges and 27 km of road per cell) would be the natural spatial unit.

The 10 `cv_tt_off_ref_*` run folders are kept for now (git-ignored).

## Groundwork for P2.27: how a shared factor correlates links, the CVs against the network's own congestion, and the revised design — 2027-01-01 15:15 (Ritun's questions; P2.27 not started)

P2.27 was written into spec §8 earlier today (uncommitted). Ritun then asked:
- how links correlate over a route under it;
- whether the current CVs are okay;
- how congestion levels in the H3 cells could be inferred for Cupertino (the SV Hopper service
  area), or whether real conditions can be ignored.

He then asked for P2.27 to be revised as proposed, and for this entry. Nothing in `src/` or the
config changed. The scripts are in `studies/example_study/results/cv_check_analysis/`
(git-ignored), each with a `.txt` of its output: `cells_per_leg.py`, `hourly_profile.py` and
`shared_cv_preview.py`.

### How links correlate under a shared factor

With `T = m · F · ε`, the two factors of mean 1 and independent, take links i and j with total CVs
c_i and c_j:

| pair of traversals | correlation |
|---|---|
| in different units | 0, however close |
| same unit, same window | c_F² / (c_i · c_j) |
| same unit, k windows apart | about φᵏ · c_F² / (c_i · c_j) |
| today, any pair | 0 |

- **A route breaks into stretches, one per unit.** Links within a stretch move together, and the
  stretches move independently.
- **Under the first draft the file's CVs would set the correlations.** That draft read the file's
  CVs as each link's total (its recommended mode). With c_F 0.3 at peak this gives:
  - 0.18 between two motorway or arterial links (CV 0.7);
  - 0.43 between an arterial and a residential link (0.3);
  - 1.0 between two residential links.

  The per-group CVs, not traffic, would decide these.
- **Other flaws:**
  - Cell borders are hard.
  - Freeway and local streets in one cell share one factor.
  - Both directions of a road share it.

### How much a shared factor averages out over a leg

The P2.26 reference-day routes, 7,226 legs (as the 2026-12-31 check). "Share kept" is
`√(Σ share_u²)`, the RMS over legs, where share_u is a leg's expected time in unit u. It is the
share of c_F a leg keeps when the units' factors are independent and equal in CV.

| leg length | legs | links (median) | cells (median) | share kept, per cell | units (median), cell × class | share kept, cell × class | time on motorways |
|---|---|---|---|---|---|---|---|
| < 1 min | 340 | 2 | 1 | 0.99 | 1 | 0.99 | 1% |
| 1–2 min | 537 | 4 | 1 | 0.98 | 1 | 0.96 | 4% |
| 2–5 min | 1,776 | 11 | 1 | 0.90 | 2 | 0.89 | 2% |
| 5–10 min | 2,712 | 21 | 2 | 0.78 | 2 | 0.77 | 5% |
| 10–20 min | 1,690 | 40 | 4 | 0.60 | 4 | 0.58 | 14% |
| 20–60 min | 171 | 69 | 7 | 0.45 | 9 | 0.40 | 35% |

- **Correction to the first P2.27 draft.**
  - The draft said a leg's CV "levels off near F's CV", and target 1 asked it to level off with
    leg length. That holds only below about 5 min.
  - Longer legs cross more units, so the F part still falls with length, by units instead of by
    links. Between 5–10-min and 20–60-min legs it falls from 0.77 to 0.40 of c_F.
  - What rises is the level. The revised text says so.
- **Separating motorways from other roads costs little averaging** (0.78 → 0.77 at 5–10 min).
  Typical legs spend little time on motorways.
- There are 58 units: 37 cells, 24 of them with motorway edges, and 3 with motorway edges only.

### The committed CVs against the network's own congestion

The congestion index is Σ hr_h / Σ free-flow time, where free-flow time is `distance /
max_speed_mps`, summed over the edges. "CV drawn" is by the redraw time. The peak windows are
32400–43200 and 57600–68400 with both ends inclusive, so at 12:00 and 19:00 only the first window
draws the peak CV (*).

| hour | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| group_1 (motorway) | 1.89 | 2.32 | 2.03 | 1.81 | 1.91 | 1.94 | 2.00 | 1.99 | 2.12 | 2.09 | 2.40 | 2.15 | 1.72 |
| group_2 | 1.77 | 2.06 | 1.82 | 1.79 | 1.78 | 1.76 | 1.74 | 1.96 | 2.00 | 2.06 | 2.37 | 2.00 | 1.70 |
| group_3 | 1.44 | 1.69 | 1.54 | 1.57 | 1.60 | 1.62 | 1.61 | 1.69 | 1.85 | 1.79 | 1.92 | 1.67 | 1.69 |
| all | 1.60 | 1.89 | 1.69 | 1.67 | 1.70 | 1.71 | 1.69 | 1.82 | 1.93 | 1.92 | 2.13 | 1.84 | 1.69 |
| CV drawn | off | off | peak | peak | peak | peak* | off | off | off | peak | peak | peak | peak* |

Hours 0–6 and 20–23 are 1.28 for every group, a uniform night value. The simulation runs from
07:00 to 19:27 (`end_time` 70000).

- **08:00 draws the off-peak CV.** It is the slowest morning hour overall, and the worst hour
  on motorways (2.32).
- **10:00–12:00 draw the peak CV**, yet they sit at the 13:00 level.
- **15:00 draws the off-peak CV**, yet it is as slow as 16:00.
- **group_3 gets its highest CV, 0.9, off-peak**, when its means show it at its least congested.
- **Where the windows come from.** They are the config keys `morning_hr_start/end` and
  `evening_hr_start/end`. They also set the evaluation's peak KPIs (`src/evaluation/standard.py`
  and `standard_with_peak.py`).
- **The hourly means are jumpy per edge.** Between consecutive hours (07–20):
  - the median |log change| is 0.102, about 11%;
  - the 90th percentile is 0.767, a factor of 2.15.

  In conversation I first gave this as "a factor of 2.2 or more"; 2.15 is the measured value.

### Congestion by H3 cell

- **Each cell's index at its worst hour** (07–19) ranges from 1.67 to 2.81, with a median of 2.18.
- **Worst hours:**
  - 17:00 for 20 cells;
  - 08:00 for 5, including all three motorway-only cells;
  - 15:00 for 5 and 16:00 for 3;
  - 19:00 for 2;
  - 12:00 and 14:00 for 1 each.
- **The shared CV the revised P2.27 would give:** c_F = κ (I − I_0) / I at κ 0.75. Here I_0 is
  the unit's lowest index over the 24 hours, which is 1.28 for the median unit and 1.11 at the
  lowest.

  | hour | 07 | 08 | 09 | 12 | 15 | 17 | 19 |
  |---|---|---|---|---|---|---|---|
  | median unit | 0.14 | 0.26 | 0.22 | 0.20 | 0.27 | 0.30 | 0.19 |
  | range across the 58 units | 0.00–0.37 | 0.08–0.44 | 0.00–0.41 | 0.00–0.39 | 0.05–0.43 | 0.10–0.48 | 0.18–0.29 |

  **Motorway units run higher.** At 17:00 their median delay share (I − I_0) / I is 0.52,
  against 0.37 for the other units. The motorway medians also dip at 10:00 (0.25, between 0.43
  and 0.39), which reflects the jumpy hourly means.

### Data sources, and whether real conditions can be ignored (as told to Ritun)

- **Recommended: derive c_F from the network's own hourly means.** Empirical studies report that
  the SD of travel time grows roughly in proportion to mean delay (Eliasson for Stockholm;
  Mahmassani and colleagues for US networks). I quoted these from memory; check them before
  citing.
- **What the hourly means cannot show** is persistence (φ) and how far congestion spreads.
  Possible sources:
  - Caltrans PeMS: free 5-minute detector speeds, for I-280 and SR-85 only;
  - SV Hopper trip timestamps, if `calibration_project` has them, which would give the leg-level
    target directly;
  - commercial probe data (INRIX, HERE, TomTom, Google), which has cost and licence limits.
- **The stance.** For the gym, exact Cupertino values are not needed, as with cancellations, where
  the targets are designed. What is kept:
  - a plausible size of ETA error;
  - the right structure: shared in space, persistent in time, and larger where and when roads are
    congested;
  - a sensitivity run with low and high κ and φ.

### P2.27 revised in the spec (uncommitted, together with the first draft)

- **The shared CV:** c_F(u,h) = κ (I_u,h − I_u,0) / I_u,h, with one scale κ
  (`sto_tt_shared_scale`). It replaces `sto_tt_shared_cv_peak/offpeak`.
- **The unit:** cell × {motorway, other} is recommended (58 units). `sto_tt_shared_factor` takes
  `none`, `cell` or `cell_class`.
- **F's AR(1) is standardised**, with Z standard and σ applied per window. This settles the first
  draft's open detail, how to keep E[F] = 1 and the CV across a change of period.
- **Each link's own part:** `sto_tt_link_cv_mode` takes `uniform` (recommended, with
  `sto_tt_link_cv`) or `file_total`. This replaces the draft's `total|idiosyncratic`.
- **Target 1** is now set by hour, for 5–10-min legs: about 0.25 at 17:00 and 0.15 at midday. The
  level-off claim is gone.
- **The decisions are now:**
  1. the unit;
  2. the targets;
  3. the delay base (new);
  4. each link's own part, which absorbs group_3's inversion;
  5. neighbour correlation.
- **"Not in this item" adds** the peak-window keys and the evaluation's peak KPIs, and a check
  against real data.
- **The commit message** is now `RL-GYM: correlated travel-time variability (shared factor per
  area, scaled by congestion)`.

## Peak windows moved to Ritun's values; the real SV Hopper trips checked; the cancellation level under the new windows — 2027-01-01 16:15 (Ritun's requests, not a §8 item)

Ritun gave new peak windows, placed a file of real trips in `docs/`, and asked:
- for the file to be git-ignored and checked;
- for the new windows to be set in the config;
- whether the cancellation model needs refitting, since it was fitted on the old windows.

### The config change

In `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv` (CRLF, no final newline,
edited at byte level). Ritun's windows are AM peak 08:00 up to 10:00, PM peak 15:00 up to 18:00,
and off-peak otherwise.

| key | before | now |
|---|---|---|
| `morning_hr_start` | 32400 (09:00) | 28800 (08:00) |
| `morning_hr_end` | 43200 (12:00) | 35999 |
| `evening_hr_start` | 57600 (16:00) | 54000 (15:00) |
| `evening_hr_end` | 68400 (19:00) | 64799 |

- **Both ends are inclusive**, in `NetworkBasic._draw_stochastic_tt_new` and in the
  evaluation's peak masks. So each end is set one second before 10:00 and 18:00.
- **Checked when loaded:** the values come in as ints. Peak redraws run 08:00–09:50 and
  15:00–17:50, and the 10:00 and 18:00 redraws are off-peak.
- The `##10` header now states the windows.
- **The same keys set the evaluation's peak KPIs** (`src/evaluation/standard.py`,
  `standard_with_peak.py`).
- **Simulation output moves**, so the change joins the one-time re-establishment (After
  Phase 2, step 1).
- **Spec:** §2.5 has a new paragraph on the windows, and P2.27's bullet is marked as describing
  the old windows.

### Does the cancellation model need refitting? No

I made 60 stock-greedy runs with `dev/p2_26_runs.py run --tag peakwin`: the six P2.26 days,
seeds 42–51. I compared them with the committed `p2_26_shift3` runs, using the share of accepted
riders who cancel.

| day | requests | old windows | new windows | difference | SE |
|---|---|---|---|---|---|
| 2024-04-16 | 356 | 10.87% | 11.12% | +0.25 | 0.69 |
| 2024-01-09 | 406 | 13.89% | 13.18% | −0.71 | 0.58 |
| 2024-06-20 (reference) | 445 | 14.05% | 14.18% | +0.13 | 0.56 |
| 2024-09-18 | 456 | 15.84% | 16.67% | +0.83 | 0.59 |
| 2024-10-31 | 554 | 18.11% | 18.22% | +0.11 | 0.46 |
| 2024-06-06 | 634 | 22.56% | 22.33% | −0.23 | 0.58 |

- **Within noise.** The mean over days is +0.06 points (SE 0.24), and no day is beyond 1.5 SE.
  The comparison is unpaired: the draws change, so the runs follow different sample paths.
- **The reference day's other measures:**
  - cancellations after an ETA rise of at least 3 min: 43.7% → 46.6%;
  - cancellations after same-step pushes: 23.5% → 25.2%;
  - served: 380.3 → 379.8;
  - mean wait: 621 → 593 s;
  - fleet km: 2,728 → 2,721.
- **The chance of cancelling by offered wait** is unchanged within noise on every day.
- **Why no refit is needed:**
  - The rider model's parameters were fitted offline (`dev/fit_diffusion_model.py`) on
    scripted waits, with no travel times involved.
  - Only the overall level depends on the simulation, and travel-time randomness moves it
    little: switching it off entirely adds 0.4 points (2026-12-31).

### The real trips: `docs/OUTPUT_file.csv` (Ritun's, git-ignored)

- **Format:** 403,904 rows and 31 columns, a spreadsheet export.
  - The first six columns are derived (CITY_ID, RIDE_ID, `van_wait_time` and three time
    differences). They are blank for rows without a ride ID.
  - The last three columns hold notes (denial-rate formulas).
- **Two services.** CITY_ID 77 is Cupertino: 215,407 rows from 2022-06-01 to 2024-11-25.
  CITY_ID 269 is around Richmond in the East Bay (188,497 rows) and not ours.
- **Timestamps are in whole minutes.**
- **Rows without a ride ID.** 74,101 Cupertino rows have none, and all are unfulfilled requests:
  Not Accepted 44,335, Out of Service Hours 17,110, Seat Unavailable 7,564, and Other Error / Skip
  Billing 5,092. Ride IDs are unique otherwise.
- **Cupertino's outcomes:**
  - Completed 129,744;
  - Not Accepted 44,335;
  - Out of Service Hours 17,123;
  - Cancelled 9,955;
  - Seat Unavailable 7,564;
  - Other Error / Skip Billing 5,539;
  - No-Showed 1,137.
- **Privacy.** It holds hashed rider IDs and exact coordinates, so it stays local, `.gitignore`
  lists it (with an `# RL-GYM:` comment), and only aggregates are printed.
- **The simulation's demand is all 2024** (confirmed for Ritun).
  - The corpus has 101 days, `corpus_val` 12, `corpus_eval` 14 and `corpus_excluded` 5. With the
    reference day 2024-06-20, all are Tuesdays to Thursdays from 2024-01-02 to 2024-10-31.
  - `extra_demand/` (22 days of November–December 2023) and `tuesday/` (2023-01-03) are not in
    the corpus.
  - So the analysis uses 2024, Tuesday to Thursday, January to October: 38,399 completed rides
    on 132 days.

### Travel times in the real trips (2024 days)

**Method.** The rides kept are:
- solo: no other completed ride of the same vehicle overlaps, which holds for 62.5%;
- snapped: origin and destination lie within 250 m of a network node (98.0%);
- direct: `RIDE_DISTANCE` is 0.85–1.25 × the network's shortest distance. The median is 1.03 for
  solo rides and 1.15 for shared ones;
- at least 2 min of expected time.

That leaves 19,940 rides. The expected time is the fastest path on `hr_h` of the pickup hour.
Minute rounding is removed in quadrature (SD 24.5 s).

| expected leg | rides | median actual ÷ expected | CV, rounding removed | simulation (2026-12-31) |
|---|---|---|---|---|
| 2–5 min | 1,752 | 1.12 | 0.39 | 0.21 |
| 5–10 min | 9,197 | 0.94 | 0.32 | 0.15 |
| 10–20 min | 7,783 | 0.96 | 0.27 | 0.12 |
| 20–60 min | 1,208 | 1.01 | 0.22 | 0.09 |

- **The hourly means are right on average.** The median ratio is 0.93–1.00 in each hour from 07
  to 18. At 19:00 it is 1.25, but on only 87 rides.
- **About 45% of the variance is fixed per origin–destination pair.** Within node pairs ridden
  at least 5 times (604 pairs, 5,216 rides), the residual SD is 0.21, against 0.285 overall. The
  snap distance does not explain it: the SD is 0.28, 0.29 and 0.27 for snaps of 0–75, 75–150 and
  150–250 m.
- **Little is shared between vehicles.** I measured the covariance of the log-ratio residual
  between rides of different vehicles on the same date.
  - **From the same origin cell:** the correlation is 0.06–0.08 at every lag, from 0–10 min to
    6–12 h. It is 0.070 on different dates too. So it is a fixed location effect, not congestion
    that comes and goes.
  - **From different origin cells:** about 0 at every lag, so there is no day-level or
    network-wide effect.
  - **All years pooled** (2022–24, 77,223 rides) show a short-lived excess at 0–10 min: a
    covariance of 0.0068 against 0.0036 on different dates, fading by 20–30 min. That is a
    shared CV of at most about 0.1 per cell. P2.27's c_F of 0.3 would give about four times the
    observed same-cell covariance.
- **The spread does not grow with congestion.**
  - By hour, 5–10-min legs have a CV of 0.29–0.34 in every hour.
  - By the route's delay share at that hour (1 − T_night / T_hour, in fifths from 0.28 to 0.51),
    the SD is 0.265, 0.258, 0.258, 0.265 and 0.279 (`congestion_vs_spread.py`).
- **Median speed by pickup hour** (km/h): 07 31.7, 08 25.4, 09 27.1, 10 28.0, 11 27.6, 12 27.3,
  13 27.0, 14 26.7, 15 25.8, 16 24.9, 17 23.4, 18 25.6.
  - Ritun's windows fit: 08:00 and 17:00 are the slowest hours.
  - 18:00 is as slow as 15:00, in the trips and in the network's means (1.84 against 1.93).
- **Caveat:** the timestamps are whole minutes, and the pickup-to-drop-off interval includes
  boarding and the noise of when the driver presses the button. So the ride spread is an upper
  bound for travel time.

### Ritun's direction for P2.27 (2027-01-01)

**His constraints.**
- No variation per vehicle.
- Don't complicate the stochastic travel-time model; moving a little away from the real
  behaviour is fine.
- The aim is a somewhat realistic model that is useful for the RL study. He gave the trips to
  learn about the service.

**What I proposed** (awaiting his answer; the spec text of P2.27 is not yet rewritten): a
minimal P2.27.
- **The model:** one shared lognormal factor per H3 cell per redraw window. It has mean 1 and
  one CV for all hours, and it multiplies today's link draw, which is otherwise unchanged. It
  needs two keys.
- **The target:** a CV of about 0.25 for 5–10-min legs, which needs c_F ≈ 0.25.
- **Dropped:**
  - the congestion-scaled CV, because the trips show no rise of spread with congestion;
  - the motorway split, the link-CV modes and the delay baseline, which only served that CV or
    the old windows;
  - persistence, because it is short-lived in the data. He was asked whether to keep a short one
    (half left after 20 min, φ ≈ 0.7 per window), which would give the agent a learnable signal.
- **Side effect:** a link's total CV rises somewhat (0.7 → 0.76 and 0.1 → 0.27 at c_F 0.25).
  P2.21's redraw bias grows a little with it.

### Files

- `studies/example_study/results/trip_data_analysis/` (git-ignored):
  - `trip_tt.py` (`--corpus` for the 2024 days), with `trip_tt_2024_corpus.txt` and
    `trip_tt_all_years.txt`;
  - `congestion_vs_spread.py` and its `.txt`.
- 60 `peakwin_*` run folders in `results/` (git-ignored).
- **Checks with the new windows:**
  - Env-driven greedy equals stock greedy on (2024-04-16, 42): `1_user-stats.csv`,
    `2-0_op-stats.csv` and `final_state.csv` are byte-identical (`dev/p2_26_runs.py env`).
  - `python -m unittest discover -s tests` ran 758 tests with 4 failures:
    - the known `wait_normalizer_s` contract failure (2092 ≠ 1500);
    - the three byte-gate tests of `TestPhase1ExitGate` (op-stats, user-stats and reward
      counts against `docs/baseline_*`). These fail by construction until the one-time
      re-establishment, as they have since the simulation changes of 2026-10-25.

    Earlier entries gave 330 tests; that was a narrower run, not this discover command.

## P2.27 rewritten as a minimal model — 2027-01-01 17:09 (Ritun's decisions; P2.27 not started)

After the trips check (previous entry), Ritun asked for a simple, somewhat realistic model that is
useful for RL, without variation per vehicle. Over several questions he settled the design.
Spec §8 P2.27 is replaced with it. Nothing in `src/` changed. The previews are in
`studies/example_study/results/cv_check_analysis/` (git-ignored), each with a `.txt` of its output.

### Ritun's decisions (2027-01-01)

- **One shared factor per H3 cell**, with a single CV for all hours and no congestion scaling.
- **A memory of half after 20 min**, kept as a key, so that step 2 can test its value for RL.
- **One link-CV pair on every road: 0.3 peak, 0.2 off-peak.** It is set through the config,
  inside P2.27; `edges.csv` is not edited.
- **Redraws every 5 min** (`sto_tt_update_interval` 300).
- **Dropped:** the congestion-scaled CV, the motorway split, the link-CV modes and the delay base.
  The reasons are in "What this rests on".
- **Not chosen:** moving the peak/off-peak difference from the links to the shared factor. I
  recommended it, and Ritun chose the one pair. See "How links correlate".
- **A curiosity question: could the model work without CVs?** The answer given was to keep them.
  - The alternatives (incidents, traffic states per area, replaying historical days, resampling
    the trips, background traffic) need data or tuning we don't have, or they bring back variation
    per vehicle.
  - The trips' spread looks roughly lognormal: on 5–10-min legs the plain and robust spreads are
    0.32 and 0.30.

### What this rests on

**Leg CVs on the P2.26 reference-day routes, new peak windows** (`minimal_p2_27_preview.py`). This
is exact within one window; c_F was solved for 0.25 on 5–10-min legs.

| link CVs | c_F | < 1 min | 1–2 | 2–5 | 5–10 | 10–20 | 20–60 | mean link CV² (by driving time) |
|---|---|---|---|---|---|---|---|---|
| file CVs (committed) | 0 | 0.537 | 0.310 | 0.228 | 0.162 | 0.118 | 0.111 | 0.296 |
| file CVs | 0.238 | 0.600 | 0.394 | 0.317 | 0.250 | 0.188 | 0.157 | 0.378 (at 0.25) |
| **0.3 peak / 0.2 off-peak, all roads** | **0.304** | 0.374 | 0.335 | 0.292 | 0.250 | 0.193 | 0.148 | 0.157 (at 0.30) |
| 0.2, all roads and hours | 0.309 | 0.354 | 0.328 | 0.290 | 0.250 | 0.193 | 0.146 | 0.134 (at 0.30) |

For 5–10-min legs under the chosen row, the peak gives 0.257 and off-peak 0.245.

**The redraw interval** (`redraw_interval_preview.py`). It uses P2.21's bias formula per traversal,
−m c² / (2I), weighted by driving time over 174,515 traversals. The shared factor's share is scaled
by (1 − φ) for its memory.

| model | at 10 min | at 5 min |
|---|---|---|
| committed (file CVs) | −0.94% | −1.89% |
| file CVs + factor 0.24, no memory | −1.13% | −2.25% |
| file CVs + factor 0.24, half after 20 min | −1.00% | −1.95% |
| 0.3/0.2 + factor 0.30, no memory | −0.48% | −0.96% |
| **0.3/0.2 + factor 0.30, half after 20 min** | **−0.28%** | **−0.48%** |

- P2.21 measured −0.84% for the committed model at 10 min.
- φ for half after 20 min is 0.707 per redraw at 10 min and 0.841 at 5 min. The factor then jumps
  at a redraw by 0.77 and 0.56 × its spread.
- **Redraw time,** from a throwaway run in its own folder, removed afterwards: 34 ms for 9,602
  edges. That is 75 redraws a day (2.5 s per episode) at 10 min, and 150 (5.1 s) at 5 min.
- The interval has to be a multiple of `time_step` (10 s), so 300 s needs no code change.

**What sets the road groups apart with one pair** (`group_cv_preview.py`).
- **The hourly means give each group its own speed and timing** (km/h):

  | group | speed limit (avg) | 07 | 08 | 12 | 15 | 17 | 19 |
  |---|---|---|---|---|---|---|---|
  | motorway | 92 | 49 | 40 | 48 | 44 | 38 | 54 |
  | arterial | 61 | 34 | 29 | 34 | 30 | 26 | 36 |
  | residential | 41 | 29 | 24 | 26 | 22 | 22 | 25 |

- **The swing in seconds per km differs.** At 17:00 and CV 0.3 the SD is 28 s per km on
  motorways, 42 on arterials and 50 on residential streets.
- **Route geometry makes their legs vary differently.** The CVs of 5–10-min legs, by the group
  holding most of their time:

  | link CVs | mostly motorway | mostly arterial | mostly residential |
  |---|---|---|---|
  | one pair | 0.232 | 0.244 | 0.269 |
  | by group (0.35/0.10, 0.30/0.20, 0.20/0.15) | 0.230 | 0.245 | 0.267 |

  Group-specific link CVs change legs by at most 0.003 once the factor is on.

**How links correlate** (`link_correlation_preview.py`). Within one cell the correlation is
`c_F² / (c_i c_j)`, and the shared part decays by `0.5^(min/20)`.

| two links | peak | off-peak |
|---|---|---|
| same cell, same window | 0.48 | 0.67 |
| 5 min apart | 0.40 | 0.56 |
| 10 min apart | 0.33 | 0.47 |
| 20 min apart | 0.23 | 0.33 |
| 40 min apart | 0.12 | 0.16 |
| different cells | 0 | 0 |

- **The quirk:** links correlate less in the peak than off-peak. The peak's extra variability is
  link noise, not shared congestion.
- **The alternative not chosen:** links at 0.2 in all hours, with c_F 0.312 peak and 0.300
  off-peak. It gives the same 5–10-min leg CVs (0.254 and 0.241) and correlations of 0.69 and
  0.67.

**A correction to the conversation.** I said that at CV 0.25, 1 in 10 ten-minute legs takes under
7.5 min. The lognormal gives 7.1 min (median 9.7, 90th percentile 13.3). The spec has 7.1.

### P2.27 in the spec now

- **The model:** T = hourly mean × F(cell, window) × ε(link, window).
  - F is lognormal with mean 1 and CV c_F, a standard AR(1) in log space, with φ = 0.5^(I/H).
  - ε is today's lognormal at the config's link-CV pair.
  - The draw order is the 37 cell draws in sorted `mid_h3_id` order, then the edges.
- **Values:**
  - interval 300 s;
  - c_F about 0.30, which step 1 confirms;
  - H = 1200 s;
  - link CVs 0.3 / 0.2.
- **New keys:**
  - `sto_tt_shared_factor`, `none` or `cell`;
  - `sto_tt_shared_cv`;
  - `sto_tt_shared_half_life`, where 0 means no memory;
  - `sto_tt_link_cv_peak` and `sto_tt_link_cv_offpeak`, both or neither.

  Absent, they reproduce today's model draw for draw.
- **Targets:**
  1. a leg CV of about 0.25 for 5–10-min legs;
  2. log F's autocorrelation of 0.5 after 20 min;
  3. the mean ratio within 1% of today's.
- **Step 2 includes the predictability check:** a vehicle's past 10-min lateness against its next
  10–20 min, with H = 1200 and H = 0.
- **Still Ritun's:** c_F after step 1, keeping the memory after step 2, and any step 3 shift.
- **The commit message** is now `RL-GYM: correlated travel-time variability (shared factor per H3
  cell, 5-min redraws)`.

## Check: do busier periods have slower rides? Demand against travel times in the real trips — 2027-01-01 17:48 (Ritun's question, not a §8 item)

Ritun wondered whether demand and network travel times need to relate to each other. In the
simulation they don't: every day uses the same hourly means, whether it has 356 requests or 634.
This checks whether they relate in the real service. Nothing in `src/` or the config changed. The
script is `studies/example_study/results/trip_data_analysis/demand_vs_tt.py`, with a `.txt` of
its output (git-ignored).

### Method

- **The days:** the Cupertino trips (`docs/OUTPUT_file.csv`, CITY_ID 77) on the demand corpus's
  days: 2024, Tuesday to Thursday, January to October (132 days).
- **Demand:** all requests of any outcome, by `REQUEST_TIME`. That is a median of 485 a day
  (10th–90th percentile 420–594, range 242–671). The reference day 2024-06-20 has 483 rows of any
  outcome in the file and 300 completed rides. The simulation's demand file for that day has 445
  requests; how the two relate was not examined here.
- **Slowness:** log(actual ÷ expected) for the 19,940 solo direct rides, selected as in
  `trip_tt.py`. It is centred on pickup hour and leg-length bin only, so effects of the day and the
  month stay in. Its SD is 0.287.

### Results

| level | quieter periods | busier periods | association |
|---|---|---|---|
| day, raw | quietest quarter (439 requests): −2.6% | busiest quarter (588): +3.8% | Pearson +0.63, Spearman +0.48 |
| **day, within its month** | demand −9.5%: **−1.4%** | demand +11.6%: **+1.3%** | Pearson +0.47, Spearman +0.29; 10% more demand ≈ 1.3% slower |
| **hour** (1,650 day-hours, demand against that hour's usual) | demand −27%: **−2.2%** | demand +27%: **+1.9%** | weighted correlation +0.18, Spearman +0.17 |

**By month:**

| month | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| requests per day | 430 | 474 | 480 | 471 | 513 | 503 | 455 | 462 | 515 | 590 |
| slower than average | −2.2% | −1.6% | −2.0% | −2.7% | +0.5% | −2.7% | −1.6% | +0.6% | **+3.9%** | **+7.2%** |

Across months, requests per day and slowness have a Spearman correlation of +0.53.

**Day-to-day slowness varies** by about 0.038 (SD, net of sampling noise) across all days, and by
about 0.022 within a month.

### What it means

- **In the real service they relate, a little.** Busier hours and days run slightly slower, and
  autumn (September and October) runs 4–7% slower than the network's hourly means.
- **The cause is common causes, not the service.** SV Hopper's dozen vans do not cause
  congestion. The likely common causes are the school calendar, weather, events and the general
  level of activity. Part may be the trip mix: busy days may have more trips through congested
  spots. Location was not controlled for.
- **For the simulation the effect is small.** The day and hour effects (1–2%) are small next to
  the leg spread P2.27 targets (about 25%). The seasonal gap is the largest: autumn days are
  slightly optimistic in the simulation.
- **A correction to "Peak windows moved…" above.** That entry said that rides from different
  cells show about 0 correlation at every lag, "so there is no day-level or network-wide effect".
  The pair-wise test there was too coarse for an effect this small, because its residual was also
  centred on each month. This direct test finds a day-level effect of about 2% within a month,
  linked to that day's demand.

### Decision and changes (Ritun, 2027-01-01)

- **Leave travel times unlinked to demand,** as a known limitation. A day-level factor tied to
  demand could be its own item later: about 1.3% slower per 10% more demand, hidden from the
  operator.
- **Ritun asked whether the old travel-time model can be restored after P2.27.** It can, by
  config only. He asked for the switch-back and a check of it to be written down.
- **Spec §8 P2.27:**
  - a "Switching back to the old model" list;
  - a **VERIFY** that checkpoints run under either model;
  - an end-to-end check in Verification: with the switch-back settings, the reference day on
    seed 42 must reproduce `results/peakwin_ref_s42` byte for byte (`1_user-stats.csv`,
    `2-0_op-stats.csv`, `final_state.csv`);
  - the demand relation under "Not in this item";
  - `docs/RL_GYM_TRAVEL_TIME_MODEL.md` added to Files, because its status line and values need
    updating when P2.27 is done.
- **`docs/RL_GYM_TRAVEL_TIME_MODEL.md`:**
  - the demand relation under Limitations;
  - a "Switching back to the old model" table;
  - the switch-back check;
  - this entry and the script under Sources.

## P2.27 — STARTED 2027-01-01 17:53
Files I will touch: src/routing/NetworkBasic.py, src/misc/globals.py, tests/test_correlated_tt.py
(new), dev/p2_27_calibrate.py (new, step 1); after Ritun's step-1 decision also
studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv, docs/SDPDP_GYM_SPEC_v2.md
(§2.5, §2.8, P2.27), docs/RL_GYM_TRAVEL_TIME_MODEL.md, docs/RL_GYM_PROGRESS.md

Ritun asked for it (2027-01-01), after the design was settled and committed (`ea57831`,
`2322c78`, `f1db4f1`).

**Plan.**
1. The code and its unit tests, behind new keys whose absence reproduces today's model draw for
   draw. The reference config does not switch yet.
2. Step 1 offline: confirm c_F.
3. Pause: c_F is Ritun's decision (spec: "Still his to decide").
4. Then the config switch, step 2 and step 3.

**Both VERIFY items of the config section hold.**
- **Every edge has a cell.** All 9,602 edges of `base/edges.csv` have a `mid_h3_id` (15
  hexadecimal characters), with 37 distinct cells.
- **One draw path.** `update_network` is the only place the draws are made.
  `NetworkBasicWithStore.update_network` only returns `super().update_network(...)`. The old
  `_draw_stochastic_tt` is called only from the backup copies in `src/routing/Backup_files_by_Ritun/`.
  `reset_network` calls `update_network` but is not called in a run.
- **Each redraw time is processed once.** The log of `results/peakwin_ref_s42` shows 75 redraws
  from 25200 to 69600, each time once. So the shared factor's memory advances exactly once per
  redraw.

## P2.27 — PAUSED 2027-01-01 18:10 — code, tests and step 1 done; c_F is Ritun's decision

**Files changed:**
- `src/misc/globals.py`: five keys, with `# RL-GYM: P2.27` comments: `G_STO_TT_SHARED_FACTOR`,
  `G_STO_TT_SHARED_CV`, `G_STO_TT_SHARED_HALF_LIFE`, `G_STO_TT_LINK_CV_PEAK`,
  `G_STO_TT_LINK_CV_OFFPEAK`.
- `src/routing/NetworkBasic.py` (`# RL-GYM: P2.27`):
  - a module-level, pure `correlated_tt_config(scenario_parameters, interval_s)`. It reads and
    checks the keys and returns `CorrelatedTTConfig(mode, shared_cv, sigma, half_life, phi,
    link_cvs)`, with `phi = 0.5 ** (interval / half_life)`.
    - Refused, with the key named: an unknown mode; a value that is not a finite number ≥ 0
      (strings and booleans included); `cell` without both of its keys; `none` with either; one
      of the link-CV pair alone.
  - the loader keeps each edge's `mid_h3_id` where the column exists.
  - `_configure_stochastic_tt_schedule` ends with `_configure_correlated_tt`. With `cell`, every
    edge needs a cell, and the cells are kept sorted.
  - `_advance_shared_factors`: one `np.random.standard_normal` per cell, in sorted order. The
    first redraw takes Z ~ N(0, 1), and later redraws step Z ← φZ + √(1−φ²)η. F = exp(σZ − σ²/2),
    stored as Python floats.
  - `update_network`'s redraw loop draws the factors first, uses the link-CV pair if set, and
    multiplies each edge's own draw by its cell's factor.
  - With the keys absent the loop is today's. `NetworkBasicWithStore` reaches it through
    `super()`. `NetworkBasicCpp` overrides `loadNetwork` without `stochastic_tt` and is unaffected.
- `tests/test_correlated_tt.py` (new, 20 tests):
  - the config and its refusals;
  - **keys absent: today's draws, draw for draw, with the same position of the global stream**,
    against a verbatim copy of the old loop;
  - the link-CV pair alone draws no extra numbers;
  - the pair replaces every edge's CV, peak or off-peak by the redraw time (20,000 edges: CV
    0.3 / 0.2);
  - F has mean 1 and CV 0.3 in every window (200,000 cells), and Z stays at variance 1;
  - every edge of a cell gets the same F in a window;
  - cells are independent (50,000 redraws, with and without memory);
  - the memory is φ per redraw, 0.5 after 20 min, and none at half-life 0; a CV of 0 gives F = 1;
  - the draw order;
  - the loader: cells read, `cell` refused without `mid_h3_id`, and `none` needs no column;
  - the reference edges' 37 cells.
- `dev/p2_27_calibrate.py` (new): step 1. It computes the exact leg variance under the model on
  driven routes, with each link in the window it was entered in.

The reference config is unchanged.

### Checks

- **A whole run with the keys absent is today's model.**
  - `dev/p2_26_runs.py run --tag p2_27_keysabsent` (reference day, seed 42) was compared with
    `peakwin_ref_s42`, made before the code change.
  - `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` are byte-identical.
  - `3-0_op-dyn_atts.csv` differs only in its `perf_counter` timer columns
    `dyn_fleetsizing_strategy` and `user_requests` (under 0.51 s), which differ between any two
    runs.
- **The tests.** `python -m unittest discover -s tests` ran 778 tests (758 + 20) with the same 4
  failures as before P2.27:
  - the known `wait_normalizer_s` contract failure (2092 ≠ 1500);
  - the three `TestPhase1ExitGate` byte-gate tests, which fail by construction until the
    re-establishment. Their md5s (`eff19de…`, `1a8d831…`) are the same as before the change.
- **A smoke run with the settled settings**, applied in memory only (reference day, seed 42, c_F
  0.313). This is not step 2:
  - it runs;
  - 150 redraws;
  - the 37 cells' F over the day has mean 0.989 and CV 0.324 along one path;
  - log F's autocorrelation after 4 redraws (20 min) averages 0.44 over cells, against 0.5 by
    design, from one path of 146 points per cell;
  - the cancellation share is 16.9%, against 14.2% for `peakwin_ref_s42`. That is one seed, but
    it is the expected direction.

### Step 1: c_F

This uses `dev/p2_27_calibrate.py` on P2.26's reference-day routes (`p2_26_shift3_ref_s42`…`_s51`,
7,226 legs), with link CVs 0.3 / 0.2 and the new peak windows.

| case | c_F for 0.25 on 5–10-min legs | < 1 min | 1–2 | 2–5 | 5–10 | 10–20 | 20–60 | 5–10 peak / off-peak |
|---|---|---|---|---|---|---|---|---|
| **settled: 5-min redraws, half-life 20 min** | **0.313** | 0.381 | 0.341 | 0.295 | 0.250 | 0.192 | 0.147 | 0.257 / 0.245 |
| 5-min redraws, no memory | 0.368 | 0.426 | 0.381 | 0.315 | 0.250 | 0.188 | 0.146 | 0.256 / 0.245 |
| 10-min redraws, half-life 20 min | 0.312 | 0.380 | 0.340 | 0.295 | 0.250 | 0.192 | 0.147 | 0.257 / 0.245 |
| links 0.3 / 0.2 only, no factor | — | 0.213 | 0.148 | 0.098 | 0.072 | 0.055 | 0.050 | 0.087 / 0.059 |

- **The settled design needs 0.313**, against 0.304 in the preview, which computed the variance
  within one window only. A leg spans several 5-min windows, and the memory keeps most of the
  factor across them.
- **Without memory it would need 0.368**, because the factor then averages out across windows.
- **The interval makes no difference to c_F** (0.312 at 10 min).
- **The cross-check on the `peakwin` routes** (7,203 legs) gives the same: 0.313, 0.367 and 0.312.
- **Around the solution**, 5–10-min legs have a CV of 0.205 at c_F 0.25, 0.226 at 0.28, 0.241 at
  0.30, 0.255 at 0.32 and 0.277 at 0.35.
- The outputs are in `studies/example_study/results/p2_27_analysis/step1_*.json` (git-ignored).

### Next, after Ritun's decision on c_F

1. Switch the config: `sto_tt_update_interval` 600 → 300, and the five keys.
2. Step 2: the reference day, seeds 42–51, against `peakwin`, with the predictability check.
3. Step 3 if a day leaves 10–20%.

The run folders `p2_27_keysabsent_ref_s42` and `p2_27_smoke_ref_s42` are in `results/`
(git-ignored).

## P2.27 — PAUSED 2027-01-01 18:37 — step 2 done; two decisions are Ritun's (keep the memory; step 3)

Ritun chose **c_F = 0.31** (2027-01-01) and asked for step 2.

### The config switch

In `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv` (CRLF, no final newline,
edited at byte level):
- the `##5` header now describes the model;
- `sto_tt_update_interval` 600 → **300**;
- new keys: `sto_tt_shared_factor` cell, `sto_tt_shared_cv` 0.31, `sto_tt_shared_half_life` 1200,
  `sto_tt_link_cv_peak` 0.3, `sto_tt_link_cv_offpeak` 0.2.

They load as numbers. `correlated_tt_config` gives σ 0.3029 and φ 0.8409.

### Tools

- **`dev/p2_26_runs.py`:** `run --set KEY=VALUE` (repeatable, in memory only). With `cell`, a
  read-only hook writes each redraw's time and factors to `p2_27_factors.json`.
- **`dev/p2_27_check.py` (new): the step 2 analysis.**
  - It covers legs and links (actual ÷ expected, with the run's own interval), the factors'
    memory, predictability and the system measures.
  - **Checked on `p2_26_shift3`,** it reproduces the 2026-12-31 figures: 5–10-min leg CV 0.149,
    mean ratio 0.989, cancellation share 14.05%, never late 34.8%, late by more than 5 min 10.6%,
    and pickup minus quote of 1 / 176 / 153 s.

### The runs

- **`p2_27`:** 60 runs, the six P2.26 days with seeds 42–51, on the committed config.
- **`p2_27_nomem`:** 10 reference-day runs with half-life 0 and c_F 0.37, set with `--set`. That
  is step 1's value for the same 0.25 leg CV without memory.

All 70 exited with 0.

### Reference day: legs (targets 1 and 3)

| actual ÷ expected | before (`peakwin`) | **P2.27** | no memory |
|---|---|---|---|
| CV, < 1 min | 0.445 | 0.386 | 0.403 |
| CV, 1–2 min | 0.253 | 0.340 | 0.349 |
| CV, 2–5 min | 0.197 | 0.295 | 0.280 |
| **CV, 5–10 min** | 0.145 | **0.248** | 0.217 |
| CV, 10–20 min | 0.104 | 0.179 | 0.165 |
| CV, 20–60 min | 0.088 | 0.145 | 0.135 |
| CV, 5–10 min, peak / off-peak | 0.166 / 0.127 | 0.268 / 0.232 | 0.224 / 0.213 |
| **mean ratio** (weighted by expected time) | 0.987 | **0.996** | **0.931** |

- **Target 1 is met,** and the length profile follows step 1's (0.381 / 0.341 / 0.295 / 0.250 /
  0.192 / 0.147).
- **Peak and off-peak differ more than the preview said** (0.268 / 0.232, against 0.257 / 0.245).
- **Links have total CVs of 0.37–0.44** in every group and period. That matches
  √((1 + c_L²)(1 + c_F²) − 1) = 0.44 peak and 0.37 off-peak. The old model ranged from 0.10 to 0.85.

**Mean ratio by planned leg length:**

| planned length | < 1 min | 1–2 | 2–5 | 5–10 | 10–20 | 20–60 |
|---|---|---|---|---|---|---|
| before | 0.959 | 0.988 | 0.983 | 0.987 | 0.987 | 0.994 |
| P2.27 | 1.022 | 1.013 | 1.001 | 0.998 | 0.991 | 1.007 |
| no memory | 1.020 | 0.952 | 0.942 | 0.927 | 0.929 | 0.934 |

- **Target 3 is met.** With the memory, the hourly means stay right on average at every length,
  and P2.21's shortfall shrinks (0.987 → 0.996).
- **Finding: without memory, vehicles run 5–8% faster than planned.** The likely mechanism is
  that an area's factor, redrawn independently mid-leg, lets a vehicle cover more of its route
  during fast draws. The memory removes most of this because each draw resembles the previous
  one. The size is not explained by a simple limit: 1/(1 + c_F²) would give 0.88, and 0.93 is
  observed. So I record the mechanism as likely, not proven.
  - **A correction.** My redraw-bias estimate of 2027-01-01 (−0.96% with no memory at 5 min)
    used link times. The relevant time is how long a vehicle stays in a cell.
  - **Consequence:** half-life 0 is not a neutral switch-off. The switch-back to the old model
    removes the keys, as the spec says.

### Reference day: the factors (target 2) and predictability

| | P2.27 | no memory |
|---|---|---|
| F mean / CV (37 cells × 150 redraws × 10 runs) | 1.005 / 0.310 | 0.999 / 0.370 |
| log F autocorrelation after 5 / 10 / 20 / 30 / 40 min | 0.83 / 0.69 / **0.47** / 0.31 / 0.20 | about 0 |
| design 0.5^(lag/20) | 0.84 / 0.71 / 0.50 / 0.35 / 0.25 | 0 |

- **Target 2 is met.** Sample autocorrelations of a finite path, centred on each path's own mean,
  run slightly low.

**Predictability:** a vehicle's slowness, log(actual ÷ expected), over its links of the last 10
min, against its next 10 and 20 min.

| | before | **P2.27** | no memory |
|---|---|---|---|
| correlation, next 10 min | 0.004 | **0.295** | 0.035 |
| correlation, next 20 min | −0.005 | **0.253** | 0.009 |
| samples (next 10 min) | 11,231 | 11,056 | 10,590 |

- **The memory is what creates the learnable signal.** Under P2.27 the regression slope is 0.295.
  A vehicle that ran 30% slow over the last 10 min is expected to run 8% slow over the next 10,
  about 50 s on a 10-min drive. The SD of a 10-min window's slowness is 0.24.
- **Without memory, or under the old model, there is almost none.**
- **A correction for the explainer.** Its "worth 1–2 minutes" was my estimate before
  measuring. The measured figure is about 50 s for a vehicle 30% slow. That is to be fixed at
  DONE.

### Reference day: the system (means over seeds)

| | before | **P2.27** | no memory |
|---|---|---|---|
| cancellation share (SD over seeds) | 14.18% (0.83) | 14.99% (1.34) | 14.41% (0.93) |
| served | 379.8 | 375.8 | 378.7 |
| mean wait | 593 s | 619 s | 574 s |
| fleet km | 2,721 | 2,699 | 2,727 |
| riders never late against the quote | 34.8% | 35.9% | 41.2% |
| riders late by more than 5 min at some point | 10.2% | **14.1%** | 10.6% |
| pickup minus quote: median / 90th percentile / SD | 2 / 165 / 149 s | 11 / **262** / **183** s | −10 / 172 / 162 s |

- **Lateness matters more now.** The spread of pickup times widens by 23% (SD 149 → 183 s), the
  90th percentile rises by 97 s, and 4 points more riders run more than 5 min late. For
  comparison, switching randomness off entirely had narrowed the SD by only a fifth (153 → 129 s).
- **The no-memory runs are less affected,** because their vehicles run faster than planned.

### The cancellation level on six days (step 3)

P2.27 against `peakwin`, seeds 42–51, share of accepted riders who cancel:

| day | requests | before | P2.27 | difference | SE |
|---|---|---|---|---|---|
| 2024-04-16 | 356 | 11.12% | 10.87% | −0.25 | 0.66 |
| 2024-01-09 | 406 | 13.18% | 13.90% | +0.72 | 0.48 |
| 2024-06-20 (reference) | 445 | 14.18% | 14.99% | +0.80 | 0.50 |
| 2024-09-18 | 456 | 16.67% | 16.28% | −0.39 | 0.49 |
| 2024-10-31 | 554 | 18.22% | 18.94% | +0.72 | 0.51 |
| 2024-06-06 | 634 | 22.33% | 21.54% | −0.79 | 0.57 |

- **The level does not move:** the mean difference is +0.13 points (SE 0.22), and no day is beyond
  1.6 SE.
- **Cancellations after an ETA rise of at least 3 min** are 39–50% of cancellations across the
  days (`dev/p2_26_runs.py analyze --tag p2_27`).
- **The busiest day stays above 20%.** It was already there before P2.27 (22.3%), and Ritun
  accepted that with P2.26's option 2. No day left 10–20% because of P2.27.
- **So step 3 is not needed** unless Ritun wants the busiest day lowered. That is his decision.

### Verification

- **Env-driven greedy equals stock greedy** on (2024-04-16, 42): `1_user-stats.csv`,
  `2-0_op-stats.csv` and `final_state.csv` are byte-identical (`dev/p2_26_runs.py env`).
- **Two runs on one seed are byte-identical:** `p2_27_twice_ref_s42` against `p2_27_ref_s42`, the
  three files plus `p2_27_factors.json` and `p2_26_first_read.json`.
- **The tests.** `python -m unittest discover -s tests` with the switched config ran 778 tests with
  the same 4 failures:
  - `wait_normalizer_s`;
  - the three byte-gate tests. Their md5s now differ from before (`aff3f37…`, `60847bb…`) because
    the reference runs use the new model, and they join the one-time re-establishment.

### Pending (Ritun)

1. **Keep the memory?** I recommend yes. It is what makes recent lateness predictive (0.30
   against 0.03), and without it the means are biased by about −7%.
2. **Step 3.** I recommend no shift, because P2.27 did not move the level.
3. **Then DONE:**
   - spec §2.5 (the travel-time row and the redraw schedule, now 300 s) and §2.8 (a row for the
     new keys);
   - P2.27's text (c_F 0.31, and the no-memory finding);
   - `docs/RL_GYM_TRAVEL_TIME_MODEL.md`: status, the final values, the measured results, and the
     corrected RL figure.

**Run folders** in `results/` (git-ignored):
- `p2_27_*` (60), `p2_27_nomem_ref_s*` (10), `p2_27_twice_ref_s42`, `p2_27_keysabsent_ref_s42` and
  `p2_27_smoke_ref_s42`;
- the env folders `example_depot_time_pool_irsonly_rs_42_2024-04-16_s42_env0_pid30076_ep1` and
  `…pid34007_ep1`;
- the analysis outputs in `results/p2_27_analysis/`.

## P2.27 — DONE 2027-01-01 19:00 — awaiting Ritun's verification

**Ritun's decisions** (2027-01-01): keep the memory (half-life 1200 s), and no step 3, because the
cancellation level did not move. With c_F 0.31 from after step 1, the reference config stays as the
step 2 entry switched it.

### Files changed in P2.27 (all uncommitted)

- `src/misc/globals.py` and `src/routing/NetworkBasic.py`: the model. See "P2.27 — PAUSED …
  code, tests and step 1 done".
- `tests/test_correlated_tt.py` (new, 20 tests).
- `dev/p2_27_calibrate.py` (new, step 1) and `dev/p2_27_check.py` (new, step 2).
- `dev/p2_26_runs.py`: `run --set KEY=VALUE`, and the read-only record of the shared factors in
  `p2_27_factors.json`.
- `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`:
  - `sto_tt_update_interval` 600 → 300;
  - `sto_tt_shared_factor` cell, `sto_tt_shared_cv` 0.31, `sto_tt_shared_half_life` 1200;
  - `sto_tt_link_cv_peak` 0.3, `sto_tt_link_cv_offpeak` 0.2;
  - the `##5` header.
- **`docs/SDPDP_GYM_SPEC_v2.md`:**
  - §2.5: the travel-time row describes the model, and the redraw schedule says 300 s since P2.27.
  - §2.8: a row with the new keys and the peak windows.
  - §8 P2.27:
    - the status line is DONE, with an "Outcome" paragraph;
    - c_F is 0.31 in the values table;
    - the measured RL signal;
    - "Decided by Ritun after the steps";
    - the finding that half-life 0 is not a neutral switch-off;
    - the correlation table for c_F 0.31 (0.49 / 0.69 in the same window, 0.34 / 0.48 after
      10 min, 0.24 / 0.34 after 20 min), against 0.48 / 0.67, 0.33 / 0.47 and 0.23 / 0.33 at 0.30;
    - the measured mean ratio next to the bias formula.
- **`docs/RL_GYM_TRAVEL_TIME_MODEL.md`:**
  - the status and summary are rewritten for the implemented model;
  - c_F is 0.31;
  - section 4's table holds step 2's measured values instead of the preview;
  - **the RL figure is corrected:** "worth 1–2 minutes" becomes the measured 8%, about 50 s on a
    10-min drive for a vehicle 30% slow, with a correlation of 0.30;
  - a limitation: half-life 0 is not neutral;
  - section 7 gives the values in the reference config, and the switch-back table says P2.27 did
    not shift the wait bounds;
  - section 8 gives the targets met, the steps done and the switch-back check passed;
  - the new sources;
  - the correlation table and the limitation at c_F 0.31.
- `docs/RL_GYM_PROGRESS.md`: the P2.27 entries.

### Verification (the spec's list)

- **The unit tests in `tests/test_correlated_tt.py`** pass, covering every item the spec lists.
- **`tests/test_stochastic_tt_schedule.py`** passes with 300 s in the reference config.
- **In the simulation** (step 2 entry):
  - targets 1–3 are met (0.248; 0.47 against 0.5; 0.996);
  - two runs on one seed are byte-identical;
  - env-driven greedy equals stock greedy.
- **The end-to-end switch-back.** With the keys absent and 600 s, the reference day on seed 42
  was byte-identical to `peakwin_ref_s42` in `1_user-stats.csv`, `2-0_op-stats.csv` and
  `final_state.csv` (`p2_27_keysabsent_ref_s42`). That was run before the config switched, so the
  settings came from the committed config of the time, not from memory overrides.
- **Still open: the VERIFY that a checkpoint trained under one model runs under the other.** No
  checkpoint has been trained under the new model yet, so it is left for the first training run.
- **The byte gate** fails by construction: the reference runs use the new model, so it joins the
  one-time re-establishment (After Phase 2, step 1).
- **The full suite** ran 778 tests with the same 4 failures as before P2.27 (`wait_normalizer_s`,
  and the three byte-gate tests).
