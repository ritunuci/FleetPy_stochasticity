# SDPDP Gym Environment — Implementation Spec v2

Repository: `FleetPy_stochasticity`, branch: `fleetpy_stochasticity_RL` 
(this has been created by branching out from `no_show_model_update` branch and retains everything from that branch)
Environment: `fleetpy_rl` (conda), captured in `env_fleetpy_rl.yml` (in the branch: `fleetpy_stochasticity_RL`). The other environment
files predate the RL work, do not use them for this project.
Fleet control: `PoolingIRSOnly` → `src/fleetctrl/PoolingIRSOnly.py::PoolingInsertionHeuristicOnly`
Simulation env: `ImmediateDecisionsSimulation`
Simulation config files are: `constant_config_depot_cali_sc_1.csv` and `example_depot_cali_sc_1.csv`
`baseline_user_stats.csv` lives in `docs` directory at the root.
RL library: Stable-Baselines3 + `sb3-contrib` (MaskablePPO)
Companion reaserch proposal document: `SDVRP_project_proposal.pdf` — the research design this implements

The action space is top-K ranked candidates, the architecture is generator-based,
and reward is anchored on **pickup**.

---

## 0. Working protocol — READ THIS FIRST

This project is implemented in **manual, permission-gated mode**. The protocol overrides
any default tendency to work autonomously.

**Before writing any code for a work item:**
1. State which work item you are starting (e.g. "P1.3").
2. List every file you will create or modify.
3. Summarise what you will change in each, and flag any `VERIFY` item that turned out
   different from what this document says.
4. **Ask for permission and stop.** Wait for an explicit go-ahead.

**After implementing a work item:**
1. Report exactly which files changed and what changed in each.
2. Run that work item's verification yourself, including a full simulation run where the
   check requires one.
3. Report the result of every check: what passed, what failed, and for each failure your
   diagnosis of the cause — not just the symptom.
4. Record every `VERIFY` item from that work item in the DONE entry, including ones that
   matched — a silent match is indistinguishable from a skipped check. When a `VERIFY`
   item differs from this spec, propose the correction to §2 in the same turn; the spec's
   ground truth must stay true or later work items inherit a false premise.
5. If anything failed, propose a fix and **ask whether to apply it**. Do not apply it
   unasked. Do not proceed to the next work item either way.
6. **Stop.** Do not start the next work item.

Ritun will then re-run the verification independently, confirm the feature works, commit to
the repo, and signal you to continue. Nothing proceeds without that signal. Your
verification does not replace his — it catches failures before he spends simulation time
discovering them.

**On the byte-for-byte comparisons (P1.3, P1.4, P1.10):**
A scripted greedy policy is the same policy as stock `PoolingIRSOnly` — slot 0 is the
`argmin`. There is no legitimate source of difference, so any mismatch indicates a defect.
Report how many rows differ, which columns, and your diagnosis. **Never characterise a
difference as minor or acceptable, and never propose relaxing the comparison.** Likely
causes, in order: the build/commit split consumes global RNG differently from the parent's
`user_request`; `insertion_with_heuristics` has a side effect the split does not restore;
the candidate sort tie-breaks differently; an observation feature is not monotonic in
`delta_cfv`, so the scripted driver is not actually reproducing greedy. Small output
differences are what all four of these look like. Ritun decides what happens next.

**Additional rules:**
- **Do not run git commands that change state.** No commits, branches, stashes, resets, or
  checkouts — Ritun handles version control. Read-only inspection is permitted and expected:
  `git status`, `git log`, `git diff`.
- You may run unit tests and short Python snippets freely. You may also run full
  simulations — use a truncated `end_time` while iterating, and a full run only for the
  final verification of a work item. **Never overwrite `baseline_user_stats.csv` or
  `baseline_op_stats.csv`** (the second added in P2.14; both live in `docs/` and both come from
  the stock reference run). **And never delete anything from the reference run's own output
  directory,** `studies/example_study/results/example_depot_time_pool_irsonly_rs_42/` — see
  trap 1, which records how that happened once and what makes it unrepeatable.
- One work item at a time. Never bundle two, even if the second is trivial.
- Sections marked **DECIDED** are settled. If you believe one is wrong, say so and stop.
  Do not substitute your own design.
- Every item marked **VERIFY** must be checked against the actual source in this repository
  before you rely on it. If a `VERIFY` item contradicts this document, **stop and report**
  rather than working around it — the design decisions depend on those facts.
- Every edit to a **source-code** file outside `src/rl_gym/` and `dev/` carries a `# RL-GYM:`
  comment. Data files under `data/` (CSV, JSON, `crs.info`) and documentation (`docs/`, any
  `*.md`) are exempt: a comment would break their readers or adds nothing. Record such changes in
  the commit message and the progress log instead.
- Prefer adding a parameter with a safe default over changing an existing default.
- **Do not install, upgrade, or remove any package.** If an import fails, stop and report
  which package is missing. Ritun manages the environment — a dependency resolution that
  moves `numpy`, `scipy` or `torch` would change floating-point results and invalidate
  `baseline_user_stats.csv`.
- If you run into any confusion or have any questions, pause and ask Ritun, do not assume something.
  Ritun will tell you what to do and then you can continue.

**Verify, don't trust — this document included.**

This spec was written from reading the code and the data, by people and by an AI, across many
sessions. It can be wrong, out of date, or inconsistent with itself; a review before Phase 2
found and corrected about twenty such problems, and more may remain. Treat it accordingly:

- Every factual claim here — what a function does, line numbers, column contents, file names,
  counts, the figures a verification expects — is a hypothesis until you have checked it.
  `VERIFY` marks the claims already known to be load-bearing; hold every other claim that your
  work item or its verification depends on to the same standard. Line numbers are approximate:
  find code by symbol, not by line.
- Before relying on such a claim, check it independently: read the source, inspect the data, or
  run a short experiment. Prefer evidence you produced in this session over anything written
  here, including in the progress log.
- If something does not hold — a claim is false; two sections disagree; a verification cannot
  pass as written, or could pass while the thing it guards is broken; a Files list omits a file
  the item clearly needs; or following an instruction would break a gate or a DECIDED choice —
  **stop and report before writing code that depends on it.** Say what the spec says (section
  and line), what you found (file and line, or command output), why it matters, and the
  correction you propose. Do not silently choose an interpretation, and do not work around it.
- Skepticism is not licence to redesign. DECIDED choices stay decided: propose a change, never
  substitute one.
- Record each such check in the DONE entry next to the `VERIFY` findings — the ones that
  confirmed the spec as well as the ones that did not. A silent match cannot be told apart from
  a skipped check.

**If a session is interrupted — usage limit, crash, closed window:**

Maintain `docs/RL_GYM_PROGRESS.md` as an append-only log. Never edit or delete earlier
entries. Before starting a work item, append a STARTED entry. After implementing and
reporting, append a DONE entry. Format:

    ## P1.3 — STARTED <date time>
    Files I will touch: src/rl_gym/__init__.py, src/rl_gym/fleetctrl_rl.py

    ## P1.3 — DONE <date time> — awaiting Ritun's verification
    Files changed: <list>
    Verification: <what you ran, what passed, what failed>
    VERIFY findings:
    - <item>: matched the spec  |  DIFFERED — <what the source actually says>
      (one line per VERIFY item in the work item, including the ones that matched)

    Decisions:
    - Asked: <the question>
      Ritun: <the answer>
      (one entry per time you stopped and asked; omit the section if you never did)

**On resuming, before writing or changing anything:**
1. Re-read this spec in full.
2. Read `docs/RL_GYM_PROGRESS.md`.
3. Run `git status` and `git log --oneline -10`.
4. Report: the last STARTED entry, whether a matching DONE exists, whether the working tree
   is clean, and which commits have landed.
5. State whether you believe the last item completed, partially completed, or never began,
   and what you propose doing next. **Ask before acting.**

An item interrupted mid-implementation leaves uncommitted changes with no matching commit
and no DONE entry. **Do not try to salvage partial work.** Propose reverting to the last
commit and redoing the item cleanly. Ritun decides. Half-finished edits that look plausible
are the most dangerous state this project can be in — the byte-for-byte tests are the only
thing that would catch them, and they only run at the end of an item.

---

## 1. Goal and phasing

Expose the ride-pooling assignment decision of `PoolingIRSOnly` as a Gymnasium environment,
so an SB3 policy replaces the greedy `argmin(delta_cfv)` rule that currently chooses which
vehicle serves each incoming request.

- One gym step = one request for which the operator has an actual choice to make. Requests
  resolved internally with no choice available — origin equals destination, the reservation
  branch, or an empty candidate list — do not generate a step. There are three such cases,
  not four: `PoolingInsertionHeuristicOnly.user_request` has no duplicate-rid branch, it
  simply overwrites `rq_dict[rid_struct]`. See P1.3.
- **A fourth kind of request never reaches the operator at all, so it is not one of those
  cases.** `load_demand_file` removes any demand row whose `start` node equals its `end` node
  before the simulation begins (`demand.py` ~105, the second of its two filters). Such a row
  never enters `future_requests`, never reaches `build_assignment_context` and never calls
  `record_user`, so it generates no step **and appears in no reconciliation bucket**. Measured
  under P2.4: 7 of the 127 kept days carry exactly one such row, and the operator-resolved
  origin-equals-destination bucket is **0 on all 127 days, those 7 included**. The
  `o_pos == d_pos` branch in `user_request` can therefore only fire if a `PlanRequest` built
  from *distinct* origin and destination nodes resolves to a single position — untested, so
  keep the branch and keep the bucket, but do not expect either to fire.
- One episode = one full simulation day (defined by simulation start and end time).

**Phase 1 — plumbing.** A correct, valid, single-threaded Gym environment with a minimal
observation and a counting-only reward. No learning. Exit gate: a scripted greedy policy
driven through the Gym API reproduces the stock greedy simulation byte for byte.

**Phase 2 — learning machinery.** The full observation (§5.2), rolling statistics, the frozen
corpus with multi-day rotation, `VecNormalize`, MaskablePPO, and the stock-greedy evaluation
harness. Exit gate: a short test training run that exercises all of it end to end (P2.15).
Performance is not judged in Phase 2; the weight sweep, repositioning and full-length training
come after it (§8).

---

## 2. Ground truth about this repository

Established by reading the source. `VERIFY` each before depending on it.

### 2.1 The decision point

`PoolingInsertionHeuristicOnly.user_request(self, rq, sim_time)`, around line 88:

1. Builds a `PlanRequest` (`prq`), stores it in `self.rq_dict[rid_struct]` and
   `self.rq_dict_store[rid_struct]`.
2. Auto-rejects if `prq.o_pos == prq.d_pos`.
3. Routes to `self.reservation_module` if the request is beyond `self.opt_horizon`.
4. Calls `insertion_with_heuristics(sim_time, prq, self, force_feasible_assignment=True)`,
   returning `List[Tuple[vid, VehiclePlan, delta_cfv]]`.
5. **`min(list_tuples, key=lambda x: x[2])`** ← the line the RL replaces.
6. Stores the winner in `self.tmp_assignment[rid_struct]`, calls
   `self._create_user_offer(prq, sim_time, vehplan)`.
7. If the list is empty, calls `self._create_rejection(prq, sim_time)`.
8. Records CPU time under `G_FCTRL_CT_RQU`.

`user_request` returns `None`. The offer is fetched separately via `get_current_offer(rid)`.

### 2.2 `ImmediateDecisionsSimulation.step(sim_time)`

Confirmed structure, and it is short and self-contained:

1. `update_sim_state_fleets(sim_time - time_step, sim_time)`; `routing_engine.update_network`;
   `inform_network_travel_time_update` per operator if travel times changed.
2. `list_undecided_travelers = list(demand.get_undecided_travelers(sim_time))` and
   `list_new_traveler_rid_obj = demand.get_new_travelers(sim_time, since=last_time)`.
3. **Interleaved per request**: for each `(rid, rq_obj)` in
   `list_undecided_travelers + list_new_traveler_rid_obj` → `user_request` →
   `get_current_offer` → `receive_offer` → `_rid_chooses_offer`. Then the next request.
4. `_check_request_cancellations_diffusion_model(sim_time)`.
5. `op.time_trigger(sim_time)` per operator.
6. Charging operator triggers; `record_stats()`.

**This already satisfies the research proposal's §3.1 requirement** that the insertion heuristic
re-runs after each assignment so an updated vehicle plan is visible for the next
same-timestamp request. No change needed. Verified under P1.4: the loop at
`ImmediateDecisionsSimulation.py` line ~91 processes each request completely — `user_request`,
`get_current_offer`, `receive_offer`, `_rid_chooses_offer` — before starting the next.

Note that step 3 iterates undecided travelers *plus* new arrivals. **`get_undecided_travelers`
is never non-empty in this scenario**, verified under P1.4 over a full day: empty at all 4,480
steps, and all 445 requests reached `user_request` exactly once. No rid produces a second
decision epoch, so §1's "one gym step = one actionable request" holds with no re-request case
to handle.

**That guarantee is config-dependent, not structural.** `get_new_travelers` adds every arrival
to `undecided_rq` (`demand.py` ~line 216) and `_rid_chooses_offer` removes it in all three of
its branches (`FleetSimulationBase.py` ~lines 759, 784, 797). An entry survives only through
line ~764 — `choose_offer` returned `None` *and* the rider did not leave the system. What keeps
that path unreachable is `ImmediateDecisionsSimulation.check_sim_env_spec_inputs`, which raises
unless `user_max_decision_time` (`G_AR_MAX_DEC_T`) is 0. A non-zero value would let riders stay
undecided across time steps and silently produce two decision epochs for one rid. If that
parameter ever changes, this analysis must be redone.

### 2.3 After the offer

`_rid_chooses_offer` → `rq_obj.choose_offer(...)`. With `rq_type = BasicRequest_no_show`, a rider
offered a single offer declines it with a probability set by **`rider_decline_model`**. Two models
are implemented; `none`, the default, accepts every offer. A rider flagged as a no-show always
accepts under either model: the no-show is the uncertainty they carry.

- **`ramp`** -- the original model. No random draw up to `waiting_time_lower_bound`; above it the
  rider declines with probability

  ```
  1 - (rider_decline_max_wait_time - offered_wait_time) / (rider_decline_max_wait_time - waiting_time_lower_bound)
  ```

  rising linearly to 1 at `rider_decline_max_wait_time`. Its lower bound is the same key the
  diffusion cancellation model uses (below). Since P2.26 that key is set for the diffusion model
  (256.4 s), so selecting `ramp` again needs a lower bound of its own (§2.8).
- **`logit`** -- added after Phase 2. Every offer takes a draw, and the rider declines with
  probability

  ```
  expit((offered_wait_time - rider_accept_w50) / rider_accept_scale)
  ```

  which is one half at `rider_accept_w50` and rises with the wait; `rider_accept_scale > 0` sets
  how sharply (the slope at the midpoint is `1 / (4 * rider_accept_scale)` per second).

The offered wait is expected pickup time minus request time, in seconds, and all four parameters
are in seconds. Both models draw from numpy's global stream, but the ramp only above its lower
bound and the logit on every offer, so switching models moves every later draw on that stream.
`BasicRequest_no_show._check_rider_decline_config` refuses, at demand load, an unknown model,
logit parameters that are not numbers or a scale that is not positive, a ramp whose maximum is not
above its lower bound, and the retired on/off switches (`stochastic_rider_service_decline`,
`stochastic_rider_service_decline_ramp_model`, `stochastic_rider_service_decline_logit_model`) when
set.

**Declines are off in the reference config: `rider_decline_model = none` (P2.23, Ritun's decision
of 2026-12-31).** Rider decline is not one of the four uncertainties the study is about, and with
it off every "no" from a rider is a post-match cancellation (P2.25–P2.26 redesign that model).
`ramp` and `logit` stay implemented and selectable; their parameters stay in the config, unread.
The rest of this paragraph records how the `logit` values were chosen.

**Which model: Ritun planned to use `logit` instead of `ramp` going forward.** Both stay implemented
and selectable. Until P2.23 the reference config selected `logit` with `rider_accept_w50 = 1100`
and `rider_accept_scale = 200`. The midpoint is the
diffusion cancellation model's neutral wait: `TravelerModels.decision_model` gives an offer quality
of +1 up to `waiting_time_lower_bound` (700 s), −1 from `waiting_time_upper_bound` (1500 s) and
zero halfway, at 1100 s, so only riders accepting waits around there or longer can drift to a
post-match cancellation. The slope at the midpoint, 1/800 per second, equals the ramp's. Over five
seeds on the reference day these values gave about 123 declines and 30 post-match cancellations a
day, against the ramp's 121 and 25. The first values tried, 600 / 120, gave about 240 declines and
2 cancellations: a midpoint well below 1100 s screens out the riders who would later cancel, and
so all but removes post-match cancellation as an uncertainty. *(These are the diffusion model's
values at the time. P2.25 changed the model and P2.26 refitted it (§2.8), so the 1100 s midpoint
no longer matches anything in it.)*

Accepted → `user_confirms_booking` → `assign_vehicle_plan` commits the plan from
`tmp_assignment`. Declined → `user_cancels_request`, `tmp_assignment` discarded.

**The action selects which offer to make, not which vehicle gets the rider.** Acceptance is
a stochastic transition. The reward must distinguish operator rejection from rider decline.

### 2.4 Event choke points for reward

| Event | Method | Calls `record_user`? |
|---|---|---|
| **Pickup** | `Demand.record_boarding` (demand.py ~line 229) | **No** |
| Alighting | `Demand.record_alighting_start` | Yes |
| No-show | `Demand.record_no_show` | Yes |
| Rider decline / operator reject | `FleetSimulationBase._rid_chooses_offer` calls `demand.record_user` directly (lines ~721, ~746) | Yes |
| Diffusion cancellation | `FleetSimulationBase` line ~887 | Yes |
| Undecided leaves system / chose −1 | `FleetSimulationBase` lines ~722, ~747 | Yes |
| End of day | `Demand.record_remaining_users` | Yes |

`user_cancels_request` (demand.py ~line 355) also calls `record_user`, but is dead code —
nothing invokes it. Do not instrument it. Every reference in the codebase is to
`operator.user_cancels_request` on `FleetControlBase` / `PoolingIRSOnly`, which is a
different method and never touches `Demand`. Note it is defined on **`SlaveDemand`, not
`Demand`** (it sits inside `class SlaveDemand(Demand)`), so it is dead twice over: nothing calls
it, and the class it belongs to is never instantiated here.

Because reward is pickup-anchored, **two callbacks are needed**, not one: `record_boarding`
for pickup and `record_user` for every terminal outcome.

`Demand` is the class to instrument, verified under P1.7: `_load_demand_module` takes the
`SlaveDemand` branch only when `sim_env == "MobiTopp"`, and this project's `sim_env` is
`RLImmediateDecisionsSimulation`.

Two facts about where the hooks land:

- `record_user` is defined **only** on `Demand`, so one callback there covers both classes.
- `record_boarding` **is** overridden by `SlaveDemand` (demand.py ~line 363). Instrumenting
  `Demand.record_boarding` therefore does **not** cover that override. Correct by scope here,
  since `SlaveDemand` is never instantiated — but it is a silent gap for anyone who later runs
  MobiTopp, who would get exit events and no pickup events at all.

Callers live in `FleetSimulationBase.update_sim_state_fleets` around lines 647
(`record_boarding`), 654 (`record_alighting_start`), 669 (`record_no_show`).

### 2.5 Stochasticity present in the simulator

| Uncertainty | Implemented? | Where |
|---|---|---|
| Travel time | Yes | `NetworkBasic`, `stochastic_tt = TRUE`. Every edge is redrawn at `start_time` and every `sto_tt_update_interval` seconds (300 since P2.27; 600 before) after it, with no end, so the post-`end_time` tail is redrawn too. Since P2.27 each draw is the edge's own lognormal draw around the hourly mean, at one CV pair for every road (`sto_tt_link_cv_peak` 0.3 / `sto_tt_link_cv_offpeak` 0.2), times a factor shared by the edge's H3 cell (`sto_tt_shared_factor = cell`, CV `sto_tt_shared_cv` 0.31, memory `sto_tt_shared_half_life` 1200 s). With those keys absent the model is the one before P2.27, draw for draw (§8, P2.27; `docs/RL_GYM_TRAVEL_TIME_MODEL.md`). Vehicles move on the draws; operator routing uses `operator_exp_tt` (below). |
| Post-match booking cancellation | Yes | `FleetSimulationBase._check_request_cancellations_diffusion_model`, with the diffusion model in `RequestBase.decision_model`. Since P2.25 the rider can judge the remaining wait plus a broken-promise term (`gdm_wait_measure = remaining`, `gdm_broken_promise_weight`; the ETA follows the overdue rule `max(planned pickup, now)`), and `decision_threshold_upper` and `max_decision_time` can be left empty: no final keep and no deadline, so reaching `decision_threshold_lower` is the cancellation. With those keys absent the model is the one before P2.25, draw for draw. The reference config uses the revised model since P2.26, with parameters fitted to design targets (§2.8; §8, P2.26). |
| Rider no-show | Yes | `BasicRequest_no_show`, `PoolingIRSOnly.sim_veh_no_show_requests_cleanup` |
| **Service duration at stops** | **Yes — boarding drawn per request, alighting from the data** | **Boarding:** with `draw_stochastic_PU = TRUE`, `BasicRequest_no_show.sample_PU_duration` (`TravelerModels.py`) draws each request's `duration_pudo_boarding` from a gamma fit in minutes (`PU_gamma_dist_shape` 0.800782948, `PU_gamma_dist_loc` 0, `PU_gamma_dist_scale` 1.082305279), times 60 for seconds: mean 52.0 s, median 32.6 s. **Alighting:** `duration_pudo_alighting` still comes from the demand file column `pudo_alighting_duration` (a constant 30 s on `2024-06-20.csv`). Both are carried on `PlanRequest` as `real_duration_boarding` / `real_duration_alighting` and set the stop time vehicles actually spend. With `insertion_with_heterogenous_PUDO_duration = FALSE`, the **planner** assumes the constant `op_const_boarding_time = 300.0` while the **realized** duration is the draw. That planner-versus-reality gap *is* the service duration uncertainty. The draws come from numpy's global stream right after `load_demand_file`'s `np.random.seed(1712 × seed)`, one per request in request-time order: deterministic per (day, seed) and identical for greedy and RL on the same pair, but they shift every later draw on that stream (rider decline, the diffusion term, travel time). A non-empty `column_PUDO_duration_boarding` would take precedence over the draw, so it is left empty. *(Changed after Phase 2, commit `1bcccd1`: boarding came from the demand file column `actual_pudo_boarding_duration` — mean 56 s, range 0–473 s on `2024-06-20.csv`. Ritun replaced it with the gamma draw and retired the data-column version.)* |

Plus dynamic fleet size (`TimeBasedFS` + `op_act_fs_file`), and rider decline on offer
(`rider_decline_model`, §2.3), which the reference config has turned off (`none`) since P2.23.

**Do not disable, seed-freeze, or short-circuit any of these.** They are the point of the
formulation. *(Rider decline is the one exception: Ritun turned it off in P2.23, 2026-12-31. It is
not one of the four uncertainties of the table above.)*

**Realized travel times stay out of operator routing -- fixed after Phase 2.** Through Phase 2,
`NetworkBasic._set_stoch_edge_tt` wrote each realized draw into the edge object
(`edge_obj.set_tt`). `Router.py`'s Dijkstra reads edge objects, so operator routing computed
after a redraw used the realized draw instead of `operator_exp_tt`, and `NetworkBasicWithStore`
cached that result in `travel_time_infos` until the next operator file load (07:00, 09:00,
12:00, 16:00, 18:00). It was left in place deliberately while every gate depended on it.
**Ritun fixed it after Phase 2** (commit `c3a8f36`): `_set_stoch_edge_tt` now writes the draw
only into the nodes' `travel_infos_stochastic_*`, which `move_along_route` reads, and never into
the edge, so the edges -- and Dijkstra, and the cache -- carry `operator_exp_tt` alone. The
operator plans on expected travel times; vehicles drive on realized ones.

**The redraw schedule** followed: `sto_tt_update_interval` (600 s; 300 s since P2.27) from
`start_time`, open-ended, replacing the explicit `sto_time_stamps` list. That list sat two minutes off the ten-minute grid
by mistake (07:00, then 07:02, 07:12, …) and ended at a fixed time, so a change of `end_time`
needed a hand edit; `sto_time_stamps` is no longer read. `stochastic_tt` alone now decides
whether vehicles move on the draws -- the schedule used to double as that switch. With the
uniform grid every operator file load coincides with a redraw, which is harmless now that draws
never touch the edges.

**Both changes moved simulation output**, so the byte-gate baselines predate them and are
re-established once the remaining simulation changes are in (§8, After Phase 2, step 1). The
routing-cache restoration in observation code (§5.2 (b), trap 14) stays: it is now the
"unnecessary but harmless" case §5.2 (b) anticipated.

**The network data was replaced on 2026-12-30.** It also moves simulation output and joins the
same re-establishment. `base/edges.csv` keeps its 9,602 edges, distances and base `travel_time`,
with new hourly means (`hr_0`–`hr_23`) and new peak and off-peak CVs on every edge.
`operator_exp_tt` went from five folders (07:00, 09:00, 12:00, 16:00, 18:00) to fifteen hourly
ones, 06:00 to 20:00, each equal to its hour's `hr_` column, so the operator now plans on the
hourly means the draws are centred on; `network_dynamics.csv` lists them. The 06:00 folder is
never loaded in the reference scenario, which starts at 07:00. `base/time_stamps.csv` was
deleted: redraw times come from `sto_tt_update_interval`, and its only remaining reader was the
unregistered copy `Backup_files_by_Ritun/NetworkBasic.py`. The backup copies of the network
(`base - Copy/`, `base/*_backup_latest.csv`) and the unused `data/networks/network_dynamics.csv`
went with it.

**Each redraw is centred on the current hour's mean**, `hr_{t // 3600}` clamped to 6–20, which is
the hour of the operator folder in force (P2.22, ported from `calibration_project`, where this
network data comes from). Before P2.22 it was the nearest hour's (`round`), which moved vehicles
onto the next hour's mean at h:30 or h:40 while the operator kept the current one until the hour.

**The peak CV applies in the peak windows, by the redraw time.** The windows are
`morning_hr_start/end` and `evening_hr_start/end`, in seconds, with both ends inclusive.
- **Since 2027-01-01** (Ritun's values) they are 08:00 up to 10:00 and 15:00 up to 18:00:
  28800–35999 and 54000–64799. The redraws at 10:00 and 18:00 are off-peak.
- **Before**, they were 09:00–12:00 and 16:00–19:00: 32400–43200 and 57600–68400.
- **The same keys set the evaluation's peak KPIs** (`src/evaluation/standard.py`,
  `standard_with_peak.py`).
- **The change moved simulation output** and joins the same re-establishment. Its effect on the
  cancellation level is in the progress log, "Peak windows moved…" (2027-01-01).

### 2.6 Constructor side effects — the reset problem

`FleetSimulationBase.__init__` does all of this on **every** instantiation:

- `create_or_empty_dir(self.dir_names[G_DIR_OUTPUT])` — **wipes the output directory**
- `self.save_scenario_inputs()`
- removes all `logging.root.handlers`, then `logging.basicConfig` with a new `FileHandler` —
  **process-global**
- `random.seed(G_RANDOM_SEED)`, `np.random.seed(G_RANDOM_SEED)` — **process-global**
- Loads the routing engine (~4,084 nodes, ~9,602 edges, 52 MB network directory), demand,
  charging, fleet control, vehicles, initial state

`run()` additionally calls at the end: `record_stats()`, `save_final_state()`,
`record_remaining_assignments()`, `demand.record_remaining_users()`, `evaluate()` →
`standard_evaluation`.

There is **no** `skip_output` flag in this fork. You will add one (P1.2).

### 2.7 Module registration

`src/misc/init_modules.py` imports `dev.misc.init_modules` inside a `try/except
ModuleNotFoundError` and calls ten `add_*` functions on it:
`add_dev_simulation_environments`, `add_dev_routing_engines`, `add_request_models`,
`add_fleet_control_modules`, `add_repositioning_modules`, `add_charging_strategy_modules`,
`add_dynamic_pricing_strategy_modules`, `add_dynamic_fleetsizing_strategy_modules`,
`add_reservation_strategy_modules`, `add_ride_pooling_batch_optimizer_modules`.

Use this hook. Do not edit `get_src_fleet_control_modules()` directly.

### 2.8 Scale and the reference scenario

**The reference scenario is the one `run_examples.py` actually runs**, not the
`constant_config_depot.csv` / `example_depot.csv` pair, which is stale and materially
different. Use:

- `studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`
- `studies/example_study/scenarios/example_depot_cali_sc_1.csv`

Key parameters:

| Parameter | Value |
|---|---|
| `start_time` / `end_time` | 25200 / **70000** (~12.4 h) |
| `time_step` | 10 → 4,480 simulation steps per episode |
| `op_fleet_composition` | **`default_vehtype:12`** |
| `op_max_wait_time` | **1500.0** |
| `waiting_time_lower_bound` / `waiting_time_upper_bound` | **256.4 / 1849.7** (diffusion model: fitted in P2.26 as 76.4 / 1669.7, then both 3 min later by Ritun's option 2; were 700 / 1500) |
| diffusion model, other keys (P2.26) | `gdm_wait_measure = remaining`, `gdm_broken_promise_weight = 0.76`, `diffusion_model_time_step = 1`, `decision_feedback_rate = 0.996386` (memory 277 s), `random_term_variance = 103.13`, `decision_threshold_lower = −220.82`; `decision_threshold_upper`, `max_decision_time` and `max_dec_time_def_state_lower_bound` empty (off); `ETA_update_interval = 10` |
| stochastic travel time (P2.27) | `sto_tt_update_interval = 300` (was 600); `sto_tt_shared_factor = cell`, `sto_tt_shared_cv = 0.31`, `sto_tt_shared_half_life = 1200`; `sto_tt_link_cv_peak` / `sto_tt_link_cv_offpeak` = 0.3 / 0.2, replacing `edges.csv`'s per-group CVs; peak windows `morning_hr_start/end` 28800 / 35999 and `evening_hr_start/end` 54000 / 64799 (since 2027-01-01) |
| `rider_decline_model` | **`none`** (P2.23; `logit` and `ramp` still selectable, §2.3) |
| `rider_accept_w50` / `rider_accept_scale` | 1100 / 200 (logit only; unread under `none`) |
| `rider_decline_max_wait_time` | 1500.0 (ramp only; unread under `none`) |
| `op_max_detour_time_factor` | 20.0 |
| `op_const_boarding_time` | 300.0 (planner assumption only, see §2.5) |
| `no_show_wait_time` | 180.0 |
| `rq_file` / `day_dir_name` | `2024-06-20.csv` / `thursday` |


Demand `2024-06-20.csv` has **445 requests**. Expect **fewer than 445 gym steps** — requests
resolved internally generate no step (§1), and on the baseline that was about 9 empty-candidate cases plus any reservation-branch requests. Two of the 445 carry `no_show_status = True`.

Under the **ramp** model, because `rider_decline_max_wait_time = 1500` and
`waiting_time_lower_bound = 700`, the rider-decline window from §2.3 is only 800 s wide: decline
probability is 0 at an offered wait of 700 s and 1 at 1500 s. *(That was the case until P2.26.
The ramp shares `waiting_time_lower_bound` with the diffusion model, which P2.26 set to
256.4 s. Selecting `ramp` again would give a window of 256.4–1500 s unless it gets a bound of its
own.)* The **logit** model, which the
reference config selected until P2.23 turned declines off, has no such window: with `rider_accept_w50 = 1100` and
`rider_accept_scale = 200` the decline probability is 0.4% at 0 s, 12% at 700 s, 50% at 1100 s and
88% at 1500 s. Every observation normalizer must read these from `scenario_parameters`.

The research proposal specifies a 5-second time step, which would double simulation steps to ~9,000
per episode and roughly double wall-clock, while leaving the gym step count unchanged.
**Confirm with Ritun before changing `time_step`** — it is pure overhead for the RL loop.

`example_depot_cali_sc_1.csv` contains 10 rows, of which only the `random_seed = 42` row is
active — the rest are disabled by a `#` prefix on `op_module`. `baseline_user_stats.csv` 
was generated from that row; the run's own output directory is
`studies/example_study/results/example_depot_time_pool_irsonly_rs_42/`.

**`docs/baseline_op_stats.csv` is the second half of the byte gate**, added in P2.14 from the
same run's `2-0_op-stats.csv` (md5 `ded74ef39a274397c921c29f128f6950`, against the user-stats
file's `53879ea79cf211d700f670dee1173dd5`). P2.14's VKT KPI is the first figure to read that
file, and it is the stronger check that observation code never perturbs the simulation
(trap 14): what a leaked routing-cache entry or a mutated stored plan moves is where the
vehicles drive, which this file records leg by leg.

**The reference run is exactly reproducible from the scenario files.** Measured in P2.14:
`run_scenarios(cc, sc, log_level="info", n_cpu_per_sim=1, n_parallel_sim=1)` — the call
`run_examples.py` itself makes — rebuilt the directory with both CSVs byte-identical to the two
committed baselines. So the committed `docs/baseline_*.csv` are the artifacts that matter and
the output directory is recoverable; it is still not a licence to delete it (trap 1).

### 2.9 The demand corpus — frozen

Training, validation and test days live in **four** sibling directories under
`data/demand/example_demand/matched/example_network/`:

| Directory | Days | Role |
|---|---|---|
| `corpus/` | 101 | training |
| `corpus_val/` | 12 | held-out validation — every choice (P2.17) |
| `corpus_eval/` | 14 | held-out test — the final results only (P2.17) |
| `corpus_excluded/` | 5 | kept on record, never read |

That is 132 demand days, 2 Jan – 31 Oct 2024, exactly 44 each of Tuesday, Wednesday and
Thursday. `rq_file` is the date, e.g. `2024-06-20.csv`. Weekday and month for §5.2's request
block are derived from the filename — the demand rows carry `rq_time` as seconds from midnight
and no date column, so **the filename is the only record of which day a file is**. Every file
has the reference column set, unique request ids and minute-aligned `rq_time` — the ids checked
under P2.4, which found zero duplicate `request_id` in any of the 127 kept files.

**`load_demand_file` applies two filters, and request counts anywhere in Phase 2 use the count
after both** (`demand.py` ~103-105):

1. `rq_time` in `[start_time, end_time)`. Four requests fall before `start_time` — one each on
   02-29 and 03-05, two on 03-06 — and are dropped.
2. `start` node ≠ `end` node. **One row is dropped on each of 7 days**: 2024-02-15, 2024-02-20,
   2024-03-05, 2024-05-23, 2024-05-30, 2024-06-12 and 2024-06-13, measured under P2.4. These
   rows never reach the operator at all (§1), so they appear in no reconciliation bucket.

2024-03-05 loses one row to each filter: 426 rows in the file, 425 after the window, **424
loaded**. Modelling only the first filter is what made P2.4's first pass report a one-request
shortfall on exactly those 7 days.

**Excluded — calendar-explained days only:** 2024-01-02, 2024-01-03, 2024-01-04 (the week
after New Year; 237–264 requests), 2024-06-19 (Juneteenth; 295), 2024-07-04 (Independence
Day; 216). No day is excluded on volume alone.

**Demand level shift.** From the week of 24 Sep the daily level rises: 24–26 Sep run 551–579
and all 15 October days run 507–600 (median 556), against about 450 for January to
mid-September. Within October no day stands out (robust z −2.2 to +2.0 against October's own
median and MAD), and 24–26 Sep sit inside October's range, so this is a level change, not a set
of outliers. Those days stay in. Jun 4–6 (553–634) and the single-day volume outliers (Apr 9,
Feb 22, Apr 16, Aug 8) also stay in: none has a calendar explanation, and in both high
clusters the uplift is spread over the whole day and the core H3 cells, with no new cells,
unchanged passengers per request, and no dominant origin–destination pair.

**Split rule.** Per month, `n = round(0.2 × kept days)` days are held out (Python `round`; here
`n` is always 2 or 3). One generator, `rng = numpy.random.default_rng(20260929)`, is used
throughout, months in calendar order, with a running count of held-out days per weekday that
starts at 0:

1. If `n = 3`, the weekdays are taken in the order Tue, Wed, Thu, with no draw.
2. If `n = 2`, draw `keys = rng.random(3)` — one key each for Tue, Wed, Thu, in that order —
   sort the three weekdays ascending by (running count, key), and take the first two, in that
   order.
3. For each chosen weekday, in that order, the day is `pool[rng.integers(len(pool))]`, where
   `pool` is that month's kept days of that weekday, sorted; then add 1 to its running count.

This reproduces the list below exactly (checked). Result: 26 held-out days (Tue 8, Wed 9,
Thu 9) and 101 training days (Tue 35, Wed 33, Thu 33); every month appears in both splits, with
9–12 training days each. **P2.17 later split those 26 into 12 validation and 14 test** — see
the block after the list; it moved files between the two held-out directories and changed
nothing about `corpus/`.

**Held-out days (26):**
2024-01-11, 2024-01-30, 2024-02-07, 2024-02-08, 2024-02-27, 2024-03-19, 2024-03-20,
2024-04-09, 2024-04-11, 2024-04-17, 2024-05-07, 2024-05-15, 2024-05-23, 2024-06-12,
2024-06-20, 2024-07-09, 2024-07-25, 2024-07-31, 2024-08-13, 2024-08-15, 2024-08-28,
2024-09-04, 2024-09-12, 2024-10-01, 2024-10-09, 2024-10-24

The training days are the remaining 101. Files are **moved, not copied** — no day can sit in
two splits.

**Validation / test split of the held-out days (P2.17).** The 26 are split 12 / 14. The **12
validation days** are what every choice is made on — which checkpoint, which reward weights,
when to stop, the training-time callback. The **14 test days** are read once, by the final
evaluation. Separate directories, `corpus_val/` and `corpus_eval/`, so a run's day source names
the half it is drawing from.

One generator, `rng = numpy.random.default_rng(20261018)`, used throughout. The five days a
trained policy had already run on under P2.15 and P2.16 — 2024-01-11, 2024-03-19, 2024-06-20,
2024-08-13, 2024-10-01 — are validation days by decision, not by draw: a day a policy has been
evaluated on cannot be held back afterwards. Running validation weekday counts therefore start
at Tue 3, Wed 0, Thu 2, and the rest of the rule is §2.9's own shape — **the running count
decides and the random key only breaks ties**, so balance is produced rather than hoped for:

1. **One validation day per month.** For each month with no preset day, in calendar order (Feb,
   Apr, May, Jul, Sep): draw `keys = rng.random(k)`, one per weekday present in that month's
   held-out days, in Tue, Wed, Thu order; take the weekday minimising `(running count, key)`;
   that month's held-out day of that weekday becomes validation; increment its count. → 10.
2. **Two more.** `order = rng.permutation(6)` over the six months with 3 held-out days (Feb,
   Apr, May, Jul, Aug, Oct) in calendar order; its first two entries are the months contributing
   a second validation day. For each, in calendar order, draw `keys = rng.random(k)` over that
   month's weekdays **not already validation**, in Tue, Wed, Thu order, and take the min by
   `(running count, key)`. The draw picked **Feb and Aug**. → 12.
3. Everything else is test. → 14.

**Every month has at most one held-out day per weekday**, a consequence of §2.9's held-out
selection rule taking weekdays in Tue/Wed/Thu order — which is what makes "pick a weekday" name
a unique day inside a month. Checked, and load-bearing: without it steps 1 and 2 would be
ambiguous.

**Validation (12), `corpus_val/`:** 2024-01-11 (Thu), 2024-02-07 (Wed), 2024-02-27 (Tue),
2024-03-19 (Tue), 2024-04-17 (Wed), 2024-05-23 (Thu), 2024-06-20 (Thu), 2024-07-31 (Wed),
2024-08-13 (Tue), 2024-08-15 (Thu), 2024-09-04 (Wed), 2024-10-01 (Tue)

**Test (14), `corpus_eval/`:** 2024-01-30 (Tue), 2024-02-08 (Thu), 2024-03-20 (Wed),
2024-04-09 (Tue), 2024-04-11 (Thu), 2024-05-07 (Tue), 2024-05-15 (Wed), 2024-06-12 (Wed),
2024-07-09 (Tue), 2024-07-25 (Thu), 2024-08-28 (Wed), 2024-09-12 (Thu), 2024-10-09 (Wed),
2024-10-24 (Thu)

| | Tue | Wed | Thu | total |
|---|---|---|---|---|
| validation | 4 | 4 | 4 | 12 |
| test | 4 | 5 | 5 | 14 |

Perfectly balanced, and the best the 8/9/9 pool allows — proportional targets are Tue 3.69 /
Wed 4.15 / Thu 4.15. Per month, validation holds 1 day in every month and 2 in Feb and Aug; test
holds 1 in every month and 2 in Apr, May, Jul and Oct. **Every month appears in both halves by
construction**, since only a 3-day month can give a second validation day.

**Nothing was chosen by its results.** Recorded as an observation and not a criterion: loaded
request counts come out validation mean 457.8 (median 442, range 389–586) against test 474.5
(median 465.5, range 391–561), and October's three days split 1 validation / 2 test, so §2.9's
post-24-Sep demand level is present in both halves.

**Files are moved, not copied** (§2.9's rule, enforced in code): `corpus.split_of_day` raises
when a day is in **both** directories, because a day in two places would be selected on and
reported on at once. Measured across the move: all 12 checksums unchanged, 101 / 12 / 14 with
the three directories pairwise disjoint.

**The seed file was not regenerated, and no seed moved.** `docs/RL_GYM_EVAL_SEEDS.csv` stays
byte-identical at md5 `559b836e7c61fb7dadd2e7bd9bc8891d`: P2.14's draw is one bulk call consumed
row-major over the days **in sorted order**, and the union of the two directories sorts to
exactly the original 26-day list, so re-deriving over `corpus.held_out_days()` reproduces all
260 rows. A test pins that md5 and also the md5 of the three seed columns,
`36599d9aeb886dc4b1055d777565069d`, which survives any later annotation and still fails on a
single changed seed. The split labels live in a separate committed record,
**`docs/RL_GYM_HELDOUT_SPLIT.csv`** (26 rows of `day,split`): the directories are the runtime
truth about where a day's data is, that file is the frozen record of the decision, and
`corpus.check_split_file` binds them so neither can drift.

**The reference path is outside all of this.** `thursday/2024-06-20.csv` does not move and the
P1.10 gate builds its env with no `day_dir`, so it reads the scenario row's
`day_dir_name = thursday` and never enumerates a corpus directory. Both byte baselines are
therefore structurally unaffected, not incidentally so.

**The reference scenario is not part of this.** `thursday/2024-06-20.csv` stays exactly where
it is, and `constant_config_depot_cali_sc_1.csv` keeps `day_dir_name = thursday`. The
byte-for-byte gates compare against a baseline generated from that path, and nothing about the
corpus may be able to affect them. 2024-06-20 happens to fall in the held-out split, so its
corpus copy lives in **`corpus_val/`** (it is a validation day under P2.17; it was in
`corpus_eval/` from P2.2 until then). The two files have identical content but different line
endings, so their checksums differ — compare them with pandas, not md5.

`thursday/` also holds **`2024-01-18.csv`**, which is **byte-identical** to its corpus copy
(same md5, 426 rows) rather than a line-ending twin. No scenario reads it —
`constant_config_depot_cali_sc_1.csv` names `rq_file = 2024-06-20.csv` — and 2024-01-18 is not
in the held-out split, so it stays a **training** day in `corpus/`. Recorded so that a later
reader checking "no day sits in two places" does not mistake it for a split error: the four
corpus directories are disjoint, and `thursday/` sits outside the split system by design.

**`extra_demand/` is outside the corpus, and nothing reads it.** It holds 22 demand days from
Nov–Dec 2023, all Tue/Wed/Thu, landed in commit `1951175` and kept for possible future reference.
Checked 2026-12-30: no training, validation, test, sweep or gate path names the directory; no
frozen record (`corpus_manifest.json`, `RL_GYM_EVAL_SEEDS.csv`, `RL_GYM_HELDOUT_SPLIT.csv`) lists
any of its days; and none of its filenames appears in another demand directory. Using it for
anything is Ritun's decision and would be a work item of its own.

**List demand days by `*.csv` only.** Every reader of the corpus directories enumerates days by
the `.csv` extension and ignores every other entry. macOS creates and rewrites `.DS_Store` in
these directories on its own — `corpus/` holds one now — and it is untracked, so it can appear,
change or vanish between runs without any demand file changing. A reader that enumerates
directory entries instead would see a phantom day, and in P2.6's manifest a `.DS_Store` would
put a volatile hash into a frozen artifact and make every later corpus check fail for no real
reason. This binds **P2.3's day rotation, P2.4's sweep, P2.6's manifest and P2.9's corpus
check**; P2.9 additionally carries a test that a stray `.DS_Store` does not make construction
raise. Do not delete these files to work around it — they come back.

**Frozen.** Adding, removing or moving a demand file after P2.2 shifts the arrival baseline
(P2.6) and silently invalidates anything trained against it. P2.6's manifest records a hash of
every training file's name and contents, and from P2.9 on the env refuses to start when
`corpus/` no longer matches (trap 16).

### 2.10 Network coordinate reference — corrected

`data/networks/example_network/base/crs.info` said `EPSG:32632` (UTM zone 32N, central
Europe). The network is in **`EPSG:32610`** (UTM zone 10N). The evidence:

- `base/nodes.csv` carries `lat` and `lon` columns alongside `pos_x`/`pos_y`. Converting all
  4,084 `pos_x`/`pos_y` pairs from EPSG:32610 reproduces those columns to within 4.5e-9° of
  latitude and 6.2e-10° of longitude.
- Read as EPSG:32632, the same coordinates land at longitude 9.89°–10.08°, exactly 132° (22 UTM
  zones) east of the network. Latitudes survive the error (37.29°–37.41°), which is why it went
  unnoticed.

Who reads the file: `NetworkBasic.__init__` reads it into `self.crs` at every construction
(`NetworkBasic.py` ~194). Only `return_network_bounding_box` and `return_positions_lon_lat` use
`self.crs`, and only the realtime plot calls them (`FleetSimulationBase` ~1093, ~1126), which is
off in the reference scenario (`realtime_plot` unset). Outside a simulation run:
`ReplayFromResult.py` (post-hoc replay, which draws the network in Germany until the fix),
`NetworkTTMatrix` (not this scenario's network type), and a zone preprocessing script
(`create_rectangle_zones.py` ~161). The correction is therefore expected to have no runtime
effect; P2.1 makes the byte gate the arbiter. `base - Copy/crs.info` carries the same wrong
value; nothing loads that directory and it is left alone. *(`base - Copy/` was deleted on
2026-12-30 with the other backup copies of the network; §2.5.)*

Two additions from the re-search P2.1 requires, neither of which changes the above:

- **That one read reaches every registered routing engine but `NetworkTTMatrix`**, which has its
  own. `NetworkBasicWithStore` (the reference scenario's), `NetworkPartialPreprocessed` and
  `NetworkBasicCpp` inherit from `NetworkBasic` directly; `NetworkImmediatePreproc`,
  `NetworkBasicWithStoreCpp` and `NetworkPartialPreprocessedCpp` transitively. So the corrected
  value reaches whichever engine a scenario selects.
- **Three further readers, all unregistered dead copies**: `NetworkBasic_backup.py` ~193,
  `Backup_files_by_Ritun/NetworkBasic.py` ~189, and
  `Backup_files_by_Ritun/NetworkBasic_with_sto_netdyn_update.py` ~190. Each reads `crs.info` into
  `self.crs` and carries the same two `Transformer.from_proj` users. None appears in
  `get_src_routing_engines()` (`src/misc/init_modules.py` ~39–54), so none is reachable from a
  config; they would inherit the corrected value if ever run, which is the right outcome. Do not
  edit them.

Phase 2's position features read `lat`/`lon` from `nodes.csv` (§5.2), not those helpers —
`return_positions_lon_lat` builds a new pyproj transformer on every call. Directionality works
in `pos_x`/`pos_y` metres through `return_position_coordinates` and is unaffected either way.

---

## 3. DECIDED design choices

### D1. Generator-based control inversion. No threads.

The gym owns the time loop. `RLImmediateDecisionsSimulation` exposes a generator that yields
at each decision epoch and receives the action via `.send()`.

The research proposal's design — decisions only at request arrival, requests processed FIFO with the wall clock
frozen, never pausing mid-time-step — makes the generator approach viable, and
`ImmediateDecisionsSimulation.step()` is short and self-contained enough to mirror.

What this buys: no threads, no queues, no abort sentinel, no poll timeouts, no liveness
checks, no `error_slot`. The environment is steppable in a normal debugger and profileable
with a normal profiler.

What it costs: mirroring ~35 lines of `step()` and ~20 lines of the `run()` loop in a
subclass. Acceptable — this fork already diverges heavily from upstream.

Fall back to threads only if a future decision point cannot be reached from `step()` without
restructuring. Repositioning (deferred) fires in `op.time_trigger(sim_time)`, which is inside
`step()` at a fixed point, so a second yield site there is equally easy.

### D2. Subclass, never edit, `PoolingInsertionHeuristicOnly`.

`RLPoolingIRSOnly(PoolingInsertionHeuristicOnly)` splits `user_request` into two methods and
overrides nothing else. Offers, confirmations, cancellations, no-show cleanup, and
`_return_expected_pickup_time` are all inherited. The diffusion and no-show work stays
untouched and non-RL scenarios keep running.

### D3. Action space is `Discrete(K + 1)` over **ranked candidates**.

Slot `k` for `k in [0, K)` = "offer the insertion plan for the candidate at index `k` in the
ordering below". Slot `K` = "reject". Reject is always legal.

**The ordering, stated exactly:** ascending by `delta_cfv`, so element 0 holds the **minimum**
— the most negative value — and each later slot is larger. "Cheapest" is avoided deliberately:
`delta_cfv` is a *change* in the control objective, and on this scenario it is negative
throughout (§5.1), because the objective penalises unserved requests and serving one improves
it. **A more negative `delta_cfv` is a larger improvement to the objective**, so slot 0 is the
best insertion and slot `K-1` the worst of those kept. Stock's
`min(list_tuples, key=lambda x: x[2])` selects that same minimum, which is why slot 0 is the
greedy choice.

- `K` is a config parameter. **`K = 8`, confirmed against measured data.** The candidate-list
  length distribution over the 436 decisions on the reference day is min 1, median 5, mean
  4.60, max 11, with 13 lists longer than 8. Those 13 lose only their tail — the largest
  `delta_cfv` values, i.e. the weakest insertions — which a policy would not select. `K` is
  owned by `SDPDPAssignmentEnv` alone. 
  `RLPoolingIRSOnly` receives a semantic choice(candidate index or reject), never a raw action.
- Candidates are used in the order `insertion_with_heuristics` returns them. That list is
  already sorted ascending by `delta_cfv` (`insertion.py` line ~569, a stable sort), so
  element 0 is exactly what stock's `min(list_tuples, key=lambda x: x[2])` selects. 
  **Do not re-sort and do not add a tie-break.** Any re-sort risks diverging from stock on
  tied costs: the upstream order within ties comes from a backwards Dijkstra ordered by
  proximity to the request origin, not by vid, so a `vid` tie-break would pick a different
  vehicle whenever tied candidates sit at different positions — and break the byte-for-byte
  exit gate.
- When fewer than `K` candidates return, pad the remaining slots and mask them.
- Slot 0 is by construction the greedy choice, so the policy is learning *when to deviate
  from greedy* — which is research question 2.

The ranked design is fleet-size-independent, so one trained policy stays valid
across fleet-sizing scenarios.

Use `sb3_contrib.MaskablePPO`. `SDPDPAssignmentEnv` implements `action_masks()` directly
(P1.8). **Do not use `ActionMasker`** — sb3-contrib documents that it cannot be used with
`SubprocVecEnv`, which D8 requires, and masks would silently fail to reach the policy.
Do not use plain PPO with an unmasked space and an invalid-action penalty.

For evaluation, use `MaskableEvalCallback` from `sb3_contrib.common.maskable.callbacks` and
`evaluate_policy` from `sb3_contrib.common.maskable.evaluation`. The base SB3 versions ignore
masks and will report misleading results.

### D4. Reward is anchored on **pickup**, not trip completion.

Per Ritun's decision. No positive reward at assignment; the positive reward fires when the
rider is successfully picked up. See §6 for the full specification and for the one
consequence that needs a deliberate choice.

### D5. Fixed-size observation, `K` candidate slots.

Phase 1 ships a deliberately minimal observation with the correct shape and mechanism.
Phase 2 replaces the contents without touching any plumbing. See §5.

### D6. Episode end is `terminated=True`, not `truncated`.

One episode is one service day, no state carries to the next day, and normalized time-of-day
is in the observation, so the critic can learn `V → 0` at the horizon. Flush all pending
reward events into the final step.

The final flush includes reward events from `record_remaining_assignments`, which completes
in-flight trips after `end_time`. `w_horizon` therefore applies only to riders never picked
up even after that tail, which is the intended meaning.

### D7. Per-episode reseeding is mandatory for training, and is switched on by `base_seed`.

`reset(seed=...)` draws an episode seed and writes it to
`scenario_parameters[G_RANDOM_SEED]` before the simulation is constructed. Per research
proposal §3.1.2, each day is replayed under several seeds and the agent must see demand
variation over the months that Ritun will finally decide to work on. Without this every episode
replays one sample path.

**Reseeding happens only when `base_seed` is set in the env config. With `base_seed` absent,
the scenario row's own `random_seed` is used unchanged and nothing is overwritten.** That is
not a weakening of D7; it is what makes D7 compatible with the rest of Phase 1. The
byte-for-byte gates in P1.3, P1.4 and P1.10 compare against `baseline_user_stats.csv`, which
was generated at `random_seed = 42`. P1.10 drives *this env* and requires the output to match
byte for byte, so if `reset()` always overwrote the seed, that gate would fail on a different
sample path — travel times, declines and no-shows all differ — for a reason having nothing to
do with the plumbing it exists to test. **Do not "fix" this back to unconditional reseeding:**
doing so breaks the Phase 1 exit gate and every byte comparison behind it.

`reset(seed=...)` still seeds the env's own `np.random.Generator` in both modes, so the
Gymnasium contract holds either way. Per-worker streams come from
`np.random.SeedSequence([base_seed, env_id])` — numpy's intended idiom for independent streams,
which also sidesteps any question about adjacent seeds correlating.

**The default that is safe for reproducibility is unsafe for training.** If `base_seed` is
absent during a real training run, every episode silently replays one sample path and nothing
errors — the agent would overfit a single day's realisation while the logs looked healthy.
Two guards: `train_sdpdp.py` (P1.11) must **raise** if `base_seed` is missing rather than
defaulting, and the env records the `G_RANDOM_SEED` actually used for the episode in
`episode_summary()`, so the seed is visible in training logs rather than inferred.

### D8. `SubprocVecEnv`, never `DummyVecEnv`.

`FleetSimulationBase.__init__` reconfigures process-global logging and global RNG state.
One env per OS process.

### D9. The greedy baseline for evaluation is stock `PoolingIRSOnly`.

P2.14 runs unmodified FleetPy — no gym, no observation, no normalization — on the same
(day, seed) pairs as the RL evaluation. P1.10 proved that env-driven greedy reproduces stock
greedy byte for byte, so stock is the same policy with nothing in between that could differ.
`greedy_action` in `policies.py` stays, but only to drive the P1.10 gate and the P2.4 corpus
sweep. It is not the evaluation baseline.

### D10. Training days rotate in global shuffled passes.

Within each pass, every training day is assigned exactly once. Pass `p` uses one permutation of
the sorted training-day list, drawn from `np.random.SeedSequence([base_seed, 1010, p + 1])` —
identical in every worker. The constant `1010` tags the stream, and `p + 1` keeps the last entry
non-zero: `SeedSequence` pads with zeros, so `[base_seed, 1010, 0]` would equal
`[base_seed, 1010]`. Together they keep it from ever coinciding with a worker's episode-seed
stream `SeedSequence([base_seed, env_id])` (D7, P1.9). Worker `env_id` of
`n_workers` takes the days at positions `env_id, env_id + n_workers, …` of that permutation, then
moves on to pass `p + 1`.

Across a whole run, visit counts stay close but are not exactly ±1. With 101 days and 4 workers,
worker 0 owns 26 positions per pass and the others 25, and SB3 advances workers by steps rather
than episodes, so workers move through passes at slightly different rates; over about 70 passes,
counts differ by a few visits. The day-visit histogram (P2.13) reports it. Episode seeds stay
independent per D7. Drawing a day uniformly at random per episode is not used: it balances only
on average, and over a short run can skip days entirely.

---

## 4. Relationship to the project proposal

### Implemented as specified

Decision epochs are per actionable request. In practice a request with no available choice — origin equals
destination, reservation branch, or no feasible candidate — is resolved inside
`build_assignment_context` and generates no gym step, because there is nothing for the policy
to decide. One episode per day; days replayed across seeds and
across the frozen 132-day demand corpus (§2.9);
`K+1` action space with reject always available; no immediate positive reward for acceptance; 
delayed credit; explicit penalty for post-match
cancellation; FIFO handling of same-timestamp arrivals with the heuristic re-running between
them (already native to `ImmediateDecisionsSimulation`).

### Phase 2 and after

Phase 2 implements the full observation — H3-zoned rolling statistics, the arrival anomaly, the
full candidate and global feature sets (§5.2) — plus the multi-day training machinery and a
short test training run (§8). The reward weight sweep and full-length training follow Phase 2.

### Gaps that need decisions from Ritun

1. **Service duration uncertainty is implemented and must not be touched.** Realized boarding
   durations are drawn per request from a gamma fit (mean 52.0 s, median 32.6 s), alighting
   durations come from the demand file, and the planner assumes
   `op_const_boarding_time = 300.0` (§2.5). All four of the proposal's uncertainties are
   therefore present. The mechanism is Ritun's: do not change it, add further draws or related
   globals or config keys, or propose replacing it. See §10. *(Updated after Phase 2: this said
   the mechanism was data-driven, boarding durations coming from the demand file (mean ~56 s,
   range 0–473 s on `2024-06-20.csv`). Ritun replaced that with the gamma draw in commit
   `1bcccd1`.)*
2. **No-show penalty asymmetry.** The proposal gives cancellation both a forfeited reward and
   an explicit penalty, but gives no-show only the forfeited reward. Operationally no-show is
   the more expensive failure — the vehicle drove to the pickup and idled for
   `no_show_wait_time`. Since rider no-show is a headline uncertainty, it needs its own
   penalty term or the policy has no gradient toward avoiding no-show-prone assignments.
   §6 includes one; the weight is Ritun's call or check with Ritun if he wants to consider the no-show in the reward signal at all.
   **Decided:** `w_noshow = 0.0` (§6.1). A no-show rider forfeits the pickup reward and nothing
   more.

---

## 5. Observation

### 5.1 Phase 1 — minimal

Length `3 * K + 4`. For `K = 8` that is **28**. `float32`.

**The space is `Box(low=-inf, high=inf, shape=(3*K + 4,), dtype=np.float32)`.** Unbounded is the
honest declaration: `delta_cfv` has no a priori bound even after the `sign * log1p` transform,
and inventing one would either clip real values or be a lie the checker cannot catch. Bounding
happens in Phase 2 where it belongs, via `VecNormalize(clip_obs=10.0)` (§5.3).

**Per candidate slot `k`** (3 features × K):
1. `is_valid` — 1 if a candidate occupies this slot
2. `delta_cfv_k`, transformed as `sign(x) * log1p(|x|)`. No further scaling in Phase 1 —
   the transform already compresses the range and `VecNormalize` (§5.3) handles the rest in
   Phase 2. Do not invent a scaling constant.
3. offered wait time under plan `k`: `pax_info[rid][0] - prq.rq_time`, divided by
   `op_max_wait_time`

**Global (4)**:
1. `sin(2π · t_of_day)`
2. `cos(2π · t_of_day)`
3. fraction of the day elapsed
4. fraction of active vehicles currently idle

Features 1–2 and feature 3 are **different quantities**. `t_of_day` is absolute clock time,
`(sim_time mod 86400) / 86400`, so the `sin`/`cos` pair is a circular encoding of where the
day sits on a 24-hour clock. Feature 3 is episode progress,
`(sim_time - start_time) / (end_time - start_time)`, which is the horizon signal D6 relies on.
On the reference day the episode covers 07:00–19:26, so the two differ throughout. The circular
encoding is convention here — this day never wraps midnight, so `sin`/`cos` only earn their
keep if a full 24-hour day is ever run.

Feature 4 is the `IDLE` count divided by the count of vehicles whose status is not
`OUT_OF_SERVICE`. `IDLE` means `VRL_STATES.IDLE` only — not `WAITING`, `PLANNED_STOP` or
`REPO_TARGET`. Guard the divide: if no vehicle is active, emit 0.

`OUT_OF_SERVICE` is the operative definition of inactive because **`simple_insert`
(`insertion.py` line ~36) returns early on it**: `if veh_obj.status == VRL_STATES.OUT_OF_SERVICE:
return`. An out-of-service vehicle therefore yields no insertion and never becomes a candidate.
That is the live filter.

**Three other comparisons that look like this filter are inert and have never fired:**
`searchVehicles.py` line ~21, `searchVehicles.py` line ~90, and `insertion.py` line ~414 all
test `veh_obj.status == 5`. `VRL_STATES` is a plain `Enum` whose members hold `(int, str)`
tuples and which defines no `__eq__` against ints, so `VRL_STATES.OUT_OF_SERVICE == 5` is
unconditionally `False`. `veh_obj.status` is always a `VRL_STATES` member
(`Vehicles.py` line ~68). **This is upstream FleetPy, not this fork — do not read it as a
defect introduced here, and do not "fix" it.** Changing those lines would start excluding
vehicles that are currently included and would break every byte-for-byte comparison.

Feature 4 as defined is a coarse fleet-utilisation signal, not a true availability count:
`simple_insert` also returns early on `veh_obj.no_show_event`, so the set of vehicles that could
actually serve the request is strictly narrower, and the two notions diverge exactly while a
no-show is being waited out. That is accepted for Phase 1; see §5.2.

**Padding.** Every feature of an unoccupied candidate slot is `0.0`. The justification is
`VecNormalize`: a large sentinel would distort its per-feature running mean and variance in
Phase 2 (§5.3), and 0.0 is neutral there. That is the whole reason.

It is *not* justified by what a naive `argmin` would pick. Measured under P1.6, real
`delta_cfv` on this scenario is **negative** — transformed range [−14.508, 0.000] over 436
decisions, where the 0.000 end is padding and the raw minimum is about −2.0e6. So padding at
0.0 is the **largest** value in the slot, not the smallest, and an unrestricted `argmin` would
still land on slot 0 here. See P1.10 for why the `is_valid` restriction is nonetheless required.

All wait-related features divide by `op_max_wait_time` read from `scenario_parameters`
(1500 in the reference scenario), never a literal. Phase 2 routes this through
`wait_normalizer_s` (§5.3), whose fallback when absent is exactly `op_max_wait_time`, so these
values do not change.

Feature 2 is required for the Phase 1 exit gate — the scripted greedy driver picks
`argmin` over the `delta_cfv` slots, so it must be readable from the observation.
Do NOT add an implied-decline-probability feature, in either phase. It is derivable
from feature 3 and `scenario_parameters`, and Ritun has excluded it from the state
design. Do not propose it.

### 5.2 Phase 2 — full (DECIDED)

Per proposal §3.1.1–§3.1.3, as settled with Ritun. Same `Box`, same observer→dict→concat
mechanism, wider vector. For `K = 8` the length is **129**:

| Block | Features | Length at `K = 8` |
|---|---|---|
| Candidate | 12 per slot | 96 |
| Request | 14 | 14 |
| Global | 19 | 19 |

*(**139**, with a 24-feature request block, from P2.11 until P2.19 dropped the 10-wide `month`
one-hot. Items P2.9 through P2.18 below quote the lengths that held when they ran.)*

Block order in the vector is candidate, request, global. Inside the candidate block the layout
stays feature-major, as in Phase 1 — each feature is a length-`K` vector — and the three
Phase 1 features keep their positions, so `delta_cfv` is still at `obs[K:2K]`. **Nothing may
depend on that.** P2.8 publishes a layout map, and every consumer reads features by name.

#### Candidate block

Padding is 0.0 for every feature of an unoccupied slot (§5.1).

| # | Feature | Definition | Scaling |
|---|---|---|---|
| 1 | `is_valid` | unchanged from §5.1, from `spaces.candidate_slot_validity` (trap 12). Stays first. | — |
| 2 | `delta_cfv` | unchanged from §5.1. Kept for now; Ritun may drop it later (note below). | `sign·log1p` |
| 3 | `offered_wait` | unchanged from §5.1 | ÷ `wait_normalizer_s` |
| 4–5 | `veh_lat`, `veh_lon` | vehicle's current position | [−1, 1] over the node bbox |
| 6 | `free_seats` | `max_pax − Σ rq.nr_pax` over `veh_obj.pax` (passengers, not riders) | ÷ `max_pax` |
| 7 | `remaining_stops` | `len(list_plan_stops)` of the **pre-insertion** plan | raw count |
| 8 | `directionality` | cosine in [−1, 1], formula of `SelectRV.filter_directionality`, pre-insertion | — |
| 9 | `lateness_pre` | max over pending riders of planned pickup in the re-timed pre-insertion plan − quoted pickup | ÷ `wait_normalizer_s` |
| 10 | `lateness_post` | max over pending riders of planned pickup in plan `k` − quoted pickup | ÷ `wait_normalizer_s` |
| 11 | `added_distance` | route distance of plan `k` − route distance of the pre-insertion plan | km |
| 12 | `added_pickup_delay` | Σ over pending riders of planned pickup in plan `k` − planned pickup in the re-timed pre-insertion plan | ÷ `wait_normalizer_s` |

What the features mean together: 4–9 describe the vehicle as it is, independent of the
decision. 10–12 describe what inserting this request into plan `k` does. `lateness_pre` is how
late the vehicle already runs against its promises; `added_pickup_delay` is how much further
this insertion pushes the riders already waiting for it; `lateness_post` is the worst promise
after the insertion. Riders already onboard can no longer cancel and the reward carries no
ride-time term (§10), so their delay is deliberately not counted.

Definitions:

- **Pre-insertion plan** = `veh_plans[vid]`, the vehicle's committed plan without the new
  request. **Plan `k`** = the candidate plan from `insertion_with_heuristics`, which already
  contains the new rider (P1.6 reads its `pax_info` for `offered_wait`).
- **Re-timed copy.** Stored plan times refresh only at leg events — the vehicle finishes a leg,
  or starts boarding or alighting — because `update_sim_state_fleets` runs with
  `force_update_plan=False`. After a stochastic travel-time update they are stale until the
  vehicle's next leg event. *(Since the §2.5 fix a redraw no longer changes the travel times
  routing reads; stored times now drift as the vehicle drives on realized travel times, and at
  operator file loads. Re-timing a copy remains the remedy.)* Candidate plans do not have this problem: `insertion.py` copies the
  plan (~line 45) and re-times the copy with `update_tt_and_check_plan` at decision time.
  Features 9 and 12 do the same: `copy()` the pre-insertion plan, call
  `update_tt_and_check_plan(veh_obj, sim_time, routing_engine)` on the copy exactly as
  `insertion.py` does, read the times, discard the copy. One re-timed copy per candidate
  vehicle per decision, shared by both features. **Never re-time, reassign or otherwise touch
  `veh_plans[vid]` itself (trap 14).** VERIFY the call signature, and that re-timing a copy
  leaves the stored plan's stops, `pax_info` and utility unchanged. Two exceptions were found in
  review:
  - **(a) Shallow copy.** `PlanStop.copy()` copies `boarding_dict` shallowly, so the no-show
    branch of `update_tt_and_check_plan` (`VehiclePlan.py`, `boarding_dict[-1].remove(rid)`)
    can change the stored plan's list through the copy. Insertion already does exactly this for
    every candidate vehicle at the same decision, so the observer's call finds the rider already
    removed and changes nothing further. Report what you observe; the P1.10 gate decides.
  - **(b) Routing cache.** Re-timing, and `added_distance`, call
    `routing_engine.return_travel_costs_1to1`, which on `NetworkBasicWithStore` stores every new
    origin–destination result in `travel_time_infos`. Until the §2.5 defect is fixed, Dijkstra
    runs on the live random draw, so a cache entry the observer creates now changes what later
    planning reads, and the gate can fail. The candidate observer therefore records the cache's
    keys before computing its features and deletes every key it added afterwards, leaving the
    cache exactly as it found it. VERIFY the attribute name; if the network type has no such
    cache, there is nothing to restore. Once the defect is fixed this is unnecessary but
    harmless. *(It is fixed, in `c3a8f36`: Dijkstra now runs on `operator_exp_tt` alone. The
    restoration stays, as the harmless case.)*

    Four findings from P2.10, all confirmed against the source:

    - **`travel_time_infos` is the only cache in play.** `NetworkBasicWithStore` declares exactly
      one store (`:72`), and it has two writers: `_add_to_database` (`:151`), which writes **only
      when the key is absent** and so can never overwrite an entry the simulation owns, and
      `add_travel_infos_to_database` (`:125`), which takes externally computed multiprocessing
      results and is unreachable from the observation path. On `NetworkBasic` both the store hook
      and the reset hook are `pass` (`:976`, `:979`), and every routing entry point funnels
      writes through `_add_to_database` (`:514`, `:559`, `:619`), so the one override covers
      `1to1`, `1toX`, `Xto1` and the `best_route` family alike. Because writes never overwrite,
      `after − before` is **exactly** the added set, which is what makes the restore exact
      without duplicating the engine's key derivation.
    - **Read the cache through the attribute; never hold the dict.**
      `_reset_internal_attributes_after_travel_time_update` **rebinds** `travel_time_infos` to a
      fresh dict (`:123`) rather than clearing it, and `load_tt_file` does that at every operator
      travel-time file load — observed at sim_times 32400, 43200, 57600 and 64800 on the
      reference day. Code that snapshots the dict object goes stale from the first load onwards
      and nothing raises. A test pins this with a network that rebinds mid-observation.
    - **Two mutations the restore cannot undo, both inert.** Every Dijkstra writes scratch fields
      on `Node` objects (`prev`, `next`, `cost`, `settled`, `cost_index`) and advances
      `nw.current_dijkstra_number`. Each `Router` takes `current_dijkstra_number + 1` as its
      generation (`Router.py:62`) and the counter is initialised to 1 at construction
      (`NetworkBasic.py:191`) and never reset, so no run can read an earlier run's leftovers as
      its own; the only number that could collide with the node defaults (`settled = 1`,
      `cost_index = -1`) is 1, which no run ever gets.
    - **In practice the observer adds no entries at all, on either day measured.** Of 6,946
      `1to1` queries on the reference day (7,845 on 2024-10-09), **0** ran a Router: 191 were
      trivial and the rest already cached. `insertion_with_heuristics` re-times every candidate
      plan it returns, so every leg of plan `k` is cached by construction, and the pre-insertion
      legs are a near-subset of what insertion explored at the same decision. The restore stays
      regardless — it is 38 µs per decision, and "no entries today" is not "no entries ever".
- **Pending riders** of a vehicle: riders with a boarding entry in the pre-insertion plan's
  stops who are not in `veh_obj.pax`. The new rider is never pending. *(VERIFIED in P2.10: a
  rider whose boarding is **in progress** counts as onboard, not pending. A rider is appended to
  `veh_obj.pax` when the boarding leg **starts** (`Vehicles.py:254`), which is exactly why
  `get_nr_pax_without_currently_boarding` exists (`Vehicles.py:871`) — so such a rider already
  holds a seat in feature 6 and is correctly not counted again in features 9, 10 and 12.)*
- **At most one pending rider per candidate on the reference day.** Measured in P2.10 over 436
  decisions and 1,982 candidate slots: the maximum is **1**, so features 9–12 never aggregate
  more than one rider there and the `max`/`Σ` distinction is untestable on that day. On
  2024-10-09 the maximum is **2**, on 23 candidate slots across 22 decisions. Anything that needs
  a multi-rider candidate — the hand computation in §8's P2.10 included — has to use a busier
  day.
- **Quoted pickup** of pending rider `i` = `prq_i.rq_time` + the offered wait the operator
  quoted in `_create_user_offer`, as stored on the operator side (`prq.offer`, set by
  `set_service_offered`). VERIFY the attribute and that the quote is not overwritten after
  acceptance. **Never read `rq_obj.expected_pickup_time`, `ETA_update_time_stamp`,
  `diffusion_state_*`, or any other diffusion-model attribute** — the operator has no knowledge
  of the behavioural model (proposal §3.1.2).
- **No pending riders** → 0.0 for features 9, 10 and 12.
- **Signs are kept.** Lateness is negative when a rider will be picked up ahead of the quote,
  which the planner's 300 s stop assumption against a realized mean of about 56 s (§4 gap 1)
  suggests will be common. *(Measured in P2.10, it is only half so: of the 160 non-zero
  `lateness_pre` slots on the reference day, 53% are negative and 47% positive. The feature is
  ≤ 0 on 96.2% of all slots, but 91.9% of slots are exactly 0 for want of a pending rider, so
  the headline share says nothing about the sign.)* `added_distance` and `added_pickup_delay` can
  be slightly negative because routes minimise time rather than distance, and stops can merge —
  3 of 1,979 non-zero `added_distance` slots are negative, so the case is real and rare. Do not
  clip any of them.
- **`added_distance`**: remaining route distance from `veh_obj.pos` through the plan's stops,
  summing `routing_engine.return_travel_costs_1to1(last_pos, pos)[2]` and skipping consecutive
  equal positions — exactly the distance term of `distance_and_user_times_with_walk` in
  `objectives.py` — computed the same way for both plans. It is an observation, never a reward
  term (§10).
- **`remaining_stops`**: pre-insertion. With repositioning off, 0 means idle, and that is what
  separates idle vehicles from perpendicular ones in feature 8, so no companion flag is added.
  *(VERIFIED in P2.10: the stop currently being served **does** still count. Of 1,982 candidate
  slots on the reference day, 84 had a first stop whose `get_started_at()` is set and 85 had it
  locked, and `len(list_plan_stops)` includes it. So a vehicle mid-boarding reads 1, not 0 —
  which is the right reading for a feature describing remaining work, but it means
  `remaining_stops == 0` is "no stops at all", not "nothing happening now".)* The "0 means idle"
  equivalence must be rechecked when repositioning goes on.
- **`directionality`**: re-implement the dot product of `SelectRV.filter_directionality`
  (lines ~15–38); do not call the function — the heuristic behind it is off in this scenario,
  and it returns a filtered vehicle list, not scores. Request vector: destination minus origin
  coordinates. Vehicle vector: coordinates of the destination of the last leg of
  `veh_obj.assigned_route` minus the vehicle's current coordinates. Both through
  `routing_engine.return_position_coordinates` (`pos_x`/`pos_y` metres — never lat/lon, which
  would skew every angle by cos 37.35° ≈ 0.79). Unit-normalise; a zero-length vector gives 0.
  `assigned_route` is the committed route, so this is pre-insertion by construction.
- **Vehicle position**: `veh_obj.pos` is `(node, None, None)` at a node or
  `(o_node, d_node, rel_pos)` on an edge; interpolate linearly between the two nodes' lat/lon by
  `rel_pos`. *(VERIFIED in P2.10: `rel_pos` **is** the fraction already travelled.
  `return_position_coordinates` forms `rel * c_dest + (1 − rel) * c_origin`
  (`NetworkBasic.py:410`), and `get_section_overhead` documents `position[2]` as the
  already-travelled share with `from_start=True` (`:469`). Interpolating the two nodes'
  hull-scaled coordinates is identical to scaling the interpolated ones, the scaling being
  linear, so no raw-coordinate accessor is needed.)*
- **Why `delta_cfv` carries almost nothing.** The objective subtracts `LARGE_INT = 1,000,000`
  per rider in the plan (`objectives.py`), so raw `delta_cfv` is about −1,000,000 plus a few
  hundred cents of real cost. After `sign·log1p` the real cost moves only the sixth significant
  digit — one float32 step is about one cent, i.e. 40 m or 2.2 s of rider time — and Phase 1's
  raw minimum near −2.0e6 shows the offset occasionally doubles, which will set the slot's scale
  under `VecNormalize`. Features 11 and 12 carry the insertion-cost signal instead.

#### Request block

| Feature | Definition | Scaling |
|---|---|---|
| `o_lat`, `o_lon`, `d_lat`, `d_lon` | request origin and destination node | [−1, 1] over the node bbox |
| `n_pax` | `prq.nr_pax` | raw |
| `dow_*` (3) | one-hot over the weekday vocabulary (Tue, Wed, Thu) | — |
| `zone_arrivals_30`, `zone_arrivals_60` | arrivals in the request's zone set | raw count |
| `zone_declines_30`, `zone_declines_60` | rider declines in the zone set; 0 under the reference config since P2.23 | raw count |
| `zone_cancels_30`, `zone_cancels_60` | post-match cancellations in the zone set | raw count |

- The weekday vocabulary comes from P2.6's manifest, never literals. An unknown weekday raises.
- **No month term, anywhere in the observation** (P2.19). A `month_*` (10) one-hot over Jan–Oct
  sat under `dow_*` from P2.9 to P2.18, and the arrival baseline was month-conditioned until
  P2.18. Both are gone: the daily *level* is carried unlabelled by `arrivals_30/60`, and §8 P2.6's
  *"Why weekday, not month"* is the argument, including the limitation the weekday table accepts.
- VERIFY the `PlanRequest` attributes for the origin and destination nodes.
- **Zone set** = the request's origin H3 cell (resolution 7) plus its neighbours from P2.5's
  table. Events are keyed to **the event rider's origin cell**.

#### Global block

| Feature | Definition |
|---|---|
| `time_sin`, `time_cos`, `day_progress`, `idle_fraction` | unchanged from §5.1 |
| `arrivals_30`, `arrivals_60` | fleet-wide arrivals in the window — also the anomaly's "observed" |
| `arrivals_expected_30`, `arrivals_expected_60` | P2.6 baseline mean for this **weekday** at this minute of day (month through P2.17; P2.18) |
| `arrivals_z_30`, `arrivals_z_60` | `(observed − expected) / max(sd, 1.0)`, `sd` from P2.6 — the spread about that weekday's own curve |
| `declines_30`, `declines_60` | fleet-wide rider declines; 0 under the reference config since P2.23 |
| `cancels_30`, `cancels_60` | fleet-wide post-match cancellations |
| `wait_gap_30`, `wait_gap_60` | mean of (realized wait − quoted wait) over riders picked up in the window; 0.0 if none; ÷ `wait_normalizer_s` |
| `active_now`, `active_30`, `active_60` | scheduled active vehicles now, at +30 min and at +60 min, ÷ fleet size |

- The fleet-wide arrival count and the anomaly's observed count are the same number and appear
  once.
- **`wait_gap`**: realized wait = `pu_time − rq_time`; the quoted wait is the operator's quote as
  above. Mean rather than median: on the reference day under greedy, 17% of pickups land within
  1 s of their quote, so a 30-minute window's median sits within 1 s of zero in 26% of windows,
  while the mean responds to the late tail (6% of pickups arrive more than 5 min after their
  quote). One entry per distinct rid, following `on_pickup`'s last-write-wins (§6.4).
- **`active_*`**: computed from `op_act_fs_file` (`example_active_fleetsize.csv`), read once at
  env construction from the same path `TimeBasedFS.add_init` uses
  (`dir_names[G_DIR_FCTRL]/elastic_fleet_size/<file>`), with the identical formula
  `min(max(int(np.round(share × nr_vehicles)), 0), nr_vehicles)` from
  `TimeBasedFS._read_active_vehicle_file`. `TimeBasedFS` keeps no schedule that can be queried —
  the parsed table is local to that method, and the activation lists it leaves behind are
  consumed as they fire — so reading the file is the only route. The share in force at time `t`
  is the last row with time ≤ `t`, and the last row beyond the end. Read-only: nothing on the
  fleet-sizing module is touched. *(VERIFIED in P2.11: both the path (`TimeBasedFS.py:51`) and
  the formula (`:98`, over the column `share_active_fleet_size`) matched exactly. The rounding
  is why the feature is **not** simply the share — 0.7 × 12 = 8.4 → 8 → 0.667 — so
  `nr_vehicles` is needed, and it is read from `fleetpy_module.nr_vehicles`, the identical
  attribute `TimeBasedFS` multiplies by, rather than parsed out of `op_fleet_composition`.
  `_read_active_vehicle_file` also drops rows before `start_time`, which changes nothing here
  because the reference file's first row is exactly `start_time`.)* The fleet is
  `default_vehtype:12` and the schedule is the same on every day, so these are a deterministic
  function of clock time, included as an explicit signal.
- **The baseline's `sd` is pooled across weekdays**, so a lookup may take it from any weekday's
  row. *(VERIFIED in P2.11 against the then-committed month table: exactly one distinct `sd` per
  `(t_seconds, window_s)` over all ten months. Re-checked in P2.18 over the three weekdays.)*
  **It is centred on the weekday curve, not a month curve** (P2.18): `sd(t, W)` is the spread of
  `c_d(t, W)` about `mean(weekday(d), t, W)`, pooled over all 101 training days. Re-centring with
  the mean is what stops the Tue/Wed/Thu spread being divided into `z` as if it were noise — at
  t = 55440 the sd is 7.620 rather than the month table's 10.148 at `W = 30`.
- **Two construction-time guards, added in P2.11**, because every failure they catch would
  otherwise surface as a `KeyError` or a silent zero mid-episode:
  - the observer's windows and the scenario's `[start_time, end_time)` are checked against the
    baseline's own windows and minute grid. The baseline covers 747 minutes of the reference
    scenario; a scenario outside that grid has no row to read.
  - the manifest's `baseline_hash` is verified against the baseline's parsed rows, the companion
    to P2.9's `corpus_hash` check (trap 16). P2.11 is the first item that reads the baseline at
    runtime, so it is the first that can check it.
- **The anomaly's two per-episode dependencies are injected, not discovered**, as P2.9 does for
  the request block: the rolling-stats tracker and the episode's **weekday** (P2.18; the month
  through P2.17, and the request block took both until P2.19). An unknown weekday
  **raises at `reset()`** — `None`, which is what a non-ISO
  demand filename yields, and a name like `Sat`, which is what an ISO date outside the corpus's
  three weekdays yields.
  Both the baseline and the schedule are **required** constructor arguments: an absent one could
  only mean zeros for 10 of the 19 features, and a feature that silently reads 0.0 is the
  failure this design keeps engineering out.

#### Windows

All windows are trailing and half-open: an event counts when its time is in
`[sim_time − W, sim_time)`, `W ∈ {30, 60}` minutes. Arrivals are timed by `rq_time`, declines
and cancellations by the moment they fire, pickups by pickup time. Requests with the same
timestamp that were processed earlier in the same step are therefore not counted. P2.6's
offline baseline uses the identical definition, which is what keeps observed and expected
comparable.

**That identity depends on `sim_time` being minute-aligned, and it is.** The baseline is read at
`sim_time` floored to the minute, so a decision at, say, 30 030 s would compare an observed
window `[28 230, 30 030)` against an expected one for `[28 200, 30 000)` — 30 minutes each, but
offset. **Measured in P2.11: 0 of the 436 decisions on the reference day have
`sim_time % 60 ≠ 0`**, so the flooring is a no-op and the two windows coincide exactly. The
reason is structural rather than lucky: every `rq_time` in the corpus is minute-aligned (§2.9),
`start_time` is a multiple of 60, and `time_step` is 10, so a request is processed at the step
equal to its own `rq_time`. A test asserts the count stays 0; if it ever fails, the z-score is
comparing slightly different windows and the offset is what to look at first.

#### Positions

**Position encoding** is a config key, `position_encoding ∈ {"latlon", "relative"}`, default
`"latlon"`. `"relative"` replaces a candidate's `veh_lat`, `veh_lon` with its offset from the
request origin, scaled by the bbox half-spans; request coordinates stay absolute. The length is
the same either way. The earlier `"h3"` option is removed: a raw cell id is not a usable
network input, and a one-hot would add 37 dimensions per position. H3 is the aggregation key
for rolling statistics only.

**Node coordinates** come from the `lat`/`lon` columns of `base/nodes.csv` (§2.10), loaded once
at env construction as static data. The bbox is the min/max over all nodes.

#### Not in the observation

Settled; do not add, and see §10: infeasible-plan fractions, a rejection-rate anomaly, a
separate availability fraction, plan-independent proximity (distance or ETA to pickup), slack
to a latest-pickup bound, H3 centroid coordinates, an idle companion flag, the ETA gap for
cancelled riders, an implied-decline-probability feature, the request's direct travel time,
**the calendar month in any encoding** — one-hot, index, cyclical pair, or inside an expected
curve (P2.18, P2.19; §10's baseline bullet covers the last of those).

### 5.3 Normalization

Two layers.

1. **Manual scaling**, as listed per feature in §5.2. Wait-type features (`offered_wait`,
   `lateness_pre`, `lateness_post`, `added_pickup_delay`, `wait_gap_*`) divide by
   **`wait_normalizer_s`**, an env config key. **Absent → `op_max_wait_time` from
   `scenario_parameters`** (1500 in the reference scenario), which reproduces Phase 1's
   `offered_wait` bit for bit. Set it explicitly once `op_max_wait_time` is relaxed, so that
   relaxing the operator's bound does not silently rescale every wait feature. Positions scale
   to [−1, 1] over the node bbox, so 0.0 padding sits mid-range. Distances are in km, counts are raw. 
   No other wait-time or scenario-dependent literal anywhere.
2. **`VecNormalize(norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.999)`.** Its `gamma`
   must equal PPO's (§6.5) and come from the same config value: `VecNormalize` scales rewards
   by a running estimate of the discounted return, and its default of 0.99 would normalise
   against the wrong horizon. Save its statistics with every checkpoint **in a file named after
   that checkpoint** (`<stem>_vecnormalize.pkl`) and reload them with the model; at evaluation
   set `training = False` and `norm_reward = False`. Evaluating with mismatched statistics is a
   silent and very common failure.

   **A single shared filename per folder is the trap here**, and it is the one this project
   fell into: every checkpoint after the first overwrites it, so only the newest keeps the
   statistics it was trained under and every earlier one silently loads a later point's. That is
   what P2.12–P2.15 shipped; P2.16 fixes it. The loader therefore verifies the pairing rather
   than trusting the filename: `ret_rms.count − 1e-4 == num_timesteps`, read from the checkpoint
   zip's `data` entry. The relation is exact — `_update_reward` is gated on `training` alone and
   adds one row per env per step iteration, `reset()` never touches `ret_rms`, and
   `num_timesteps` advances by `n_envs` on the same iteration — so the 1e-6 tolerance is float
   safety, not slack. **It is not decorative**: a *simulated* accumulation (not a real training
   run) shows zero drift at 22,528, 3.2M and 8M timesteps, but P2.16's own gate run produced
   `11900.000100000001` at 11,900 timesteps, 1.8e-12 out, which a strict equality would have
   rejected.

   *(Wired in P2.12 as `train_sdpdp.build_venv` / `save_vecnormalize` / `load_vecnormalize`,
   with `gamma` a config key the same value feeds to PPO in P2.13. Two findings worth carrying:
   **the masks pass through the wrapper untouched** — `get_action_masks` calls
   `env_method("action_masks")`, `VecNormalize` does not override it and `VecEnvWrapper`
   forwards to `self.venv` — verified on a real 2-worker venv, including that
   `is_masking_supported`, which is what `MaskablePPO` itself calls, also forwards; and
   **`RunningMeanStd` starts at `count = 1e-4, mean = 0, var = 1`**, so even the very first
   normalised observation is neither the raw value nor zero — a raw `is_valid` of 1.0 comes out
   at about 0.005. That is what makes `greedy_action`'s `is_valid` guard refuse a normalised
   vector from the first step onwards, rather than only once the statistics have moved.)*

The env raises `ValueError` if any observation value is non-finite, at reset and at step
(P2.12). **The message names the offending features through the layout map**, because with 129
features the alternative is a silent dead policy: `VecNormalize` would absorb a NaN into its
running mean, every later observation of that feature would come out NaN, and the loss would go
to NaN some updates later with nothing pointing back at the observation that caused it.

---

## 6. Reward

### 6.1 Structure

Reward events accumulate in a `RewardTracker` and are flushed each gym step. `step(action)` returns the sum of everything that fired after that action was applied, upto
the next decision point — the action's own immediate consequence plus whatever the simulation
produced while advancing. `flush()` is called after `.send()`, never before. The simulation is
frozen while the agent decides, so the window boundaries are exact.

| Event | Fires at | Term |
|---|---|---|
| Operator rejected | `record_user`; labelled at the decision by `commit_assignment_choice` | `-w_reject` |
| Rider declined the offer | `record_user` from `_rid_chooses_offer` | `-w_decline` |
| Post-match cancellation | Diffusion model via `record_user` | `-w_cancel` |
| No-show | `record_no_show` via `record_user` | `-w_noshow` |
| **Pickup** | **`record_boarding`** | `+w_pickup - w_wait * (pu_time - rq_time)/60` |
| Unserved at horizon | End of episode | `-w_horizon` per request accepted but never picked up (pu_time is None) at end of episode |
| No candidates | `record_user`; labelled by `build_assignment_context` when the list is empty | `-w_no_candidates` |

**Phase 2 weights (DECIDED for the short test training, P2.15):**
`w_pickup=1.0, w_wait=0.05, w_reject=1.0, w_decline=0.1, w_cancel=0.6, w_noshow=0.0, w_horizon=0.0, w_no_candidates=0.0`.

`w_noshow = 0.0` is Ritun's decision on §4 gap 2: a no-show rider forfeits the pickup reward and
nothing more. The weights are revised by a sweep over `w_pickup`, `w_wait`, `w_reject`,
`w_cancel` and `w_decline` after Phase 2 and before full-length training (§8, After Phase 2).

How these weights shape rejection: with `w_reject = w_pickup`, an offer's own outcome rarely
scores below rejection's −1 while `w_decline < 1` — a pickup at the 1500 s cap scores −0.25, a
cancellation −0.6, a declined offer `−w_decline`. Rejection then pays mainly when an insertion
delays riders already assigned. Once `w_decline > 1`, an offer near 1500 s (decline probability
approaching 1) scores below rejection. The implicit ETA threshold of research question 2 is
therefore partly set by `w_decline / w_reject`, and the sweep should span values on both sides
of 1.

*(Since P2.23 the reference config has declines off, so `w_decline` never fires and the paragraph
above applies only if a decline model is selected again. The weight stays in the reward at 0.1, so
selecting `logit` again needs no code change. With declines off, the implicit ETA threshold is set
by the wait penalty, the cancellation charge and `w_reject`.)*

All weights come from the env config. Do not hardcode.

### 6.2 Why pickup-anchoring works well here

Charging `-w_wait` at each rider's *own* pickup automatically internalizes the delay that an
insertion imposes on other already-assigned riders. If accepting request *j* pushes back the
pickups of three riders already on that vehicle's plan, those three each incur a larger wait
penalty at their own pickup events. The pooling tradeoff is priced correctly without any
explicit "delay imposed on others" reward term.

It also shortens the credit path considerably relative to completion-anchoring: pickup
typically follows assignment by minutes, whereas dropoff can be 30+ minutes later.

### 6.3 What pickup-anchoring deliberately leaves unpriced

In-vehicle time after pickup, and fleet kilometres, carry no reward term. Reward is
throughput plus pre-pickup wait. This is settled — do not add a detour term, a distance
term, or a planned-ride-time term, and do not propose them.

### 6.4 Classifying terminal outcomes

`record_user` is reached from six live paths, one of which is success. Classification order
matters; the first match wins.

1. `rid` in the no-candidates set → no candidates
2. `rid` in the operator-rejection set → operator rejected
3. `rq.do_time is not None` → served; no terminal penalty
4. `rq.diffusion_cancelled` → post-match cancellation
5. `rq.rider_declined` → rider declined
6. `rq.pu_time is None` and `rq.no_show` → no-show
7. `rq.pu_time is None` and `rq.chosen_operator_id is not None` → unserved at horizon,
   `-w_horizon`
8. otherwise → unclassified; count it, charge nothing, and report the count in
   `episode_summary()`. A non-zero count here means a path was missed.

**There is no fallback to rider decline.** Anything unmatched is unclassified, not a decline.

**Branch 7 is where `-w_horizon` is charged — not in a separate end-of-episode sweep.** A rider
accepted but never picked up reaches `record_user` through `record_remaining_users` at end of
day, so it is already an `on_exit` arrival; charging it anywhere else would create a second
charging site and contradict the rule below that all reward is charged once, in `on_exit`. It
also keeps branch 8 meaning strictly "a path was missed" rather than doubling as a legitimate
outcome.

`chosen_operator_id` is initialized to `None` (`TravelerModels.py` ~line 112) and set only
inside `choose_offer` on acceptance, so "accepted but never picked up" is directly expressible.
Branches 4–6 run first, so everyone who accepted and then failed another way — diffusion
cancellation, decline, no-show — is already claimed before branch 7 is reached.

**Branch 7 is unreachable on the reference day, and that is expected, not evidence it is dead.**
Classifying all 445 baseline rows by this order gives served 288, rider declined 118, diffusion
cancelled 28, no candidates 9, no-show 2, unclassified 0.

The reason nobody is stranded is narrower than it looks, and was measured under P1.10 rather
than inferred: **the day simply finishes its work before `end_time`.** The last request arrives
at `rq_time = 68400`, the latest pickup is 69064.2 and the latest dropoff 69805.3, all below
`end_time = 70000`. Nothing is in flight when the main loop ends, so
`record_remaining_assignments` completes no trips and advances the simulation **zero** extra
seconds — it is not that the tail rescues in-flight riders, it is that there are none. The
margin is only about **195 simulated seconds**.

**The margin closing is not what makes the branch live, and the reference day's margin is
atypical.** Measured under greedy across all 127 kept days (P2.4): **79 of 127 days already
have a negative margin**, the median is **−234 s**, the range is −1918 s to +1104 s, and the
reference day's +195 s is late in the distribution — **96 of 127 days finish later than it**.
A negative margin only means `record_remaining_assignments` is completing trips after
`end_time`, which is **expected on busier days**: more requests arriving late leaves more trips
running at `end_time`, and the tail finishes them.

The branch becomes live only when **that tail's own cap binds**:
`if c_time > self.end_time + 2 * 7200: break` (`FleetSimulationBase.py` ~625 — written
`2 * 7200`, which is why grepping for `14400` does not find it), which breaks the loop with
vehicles still en route and strands whoever is left. **The indicator is therefore the longest
tail against the 14,400 s cap, not the margin.** Measured across the corpus: the longest tail
anywhere is **1,950 s on 2024-05-01, 13.5% of the cap**, leaving 12,450 s of headroom — the cap
is 7.4× the worst tail observed — the cap bound on **0 of 127 days**, and branch 7 fired on
**0 of 127 days**. At most 5 riders were ever in flight when a tail began.

The tail is a near-exact function of the margin where it matters: on every one of the 79
negative-margin days, `tail = ceil(−margin / 10) × 10 + 30` seconds, the 10 s being
`time_step` and the 30 s the loop's three closing iterations. It does **not** hold on the 48
non-negative-margin days, where the tail is 0 s (46 days) or 10 s (2 days) — a vehicle can
still hold an assigned route at `end_time` without a late dropoff. So the margin bounds the
tail in the long-tail regime and says nothing in the short one, which is why P2.13 logs the
tail itself.

Do not delete the branch for want of a firing, and do not treat `w_horizon = 0.0` as settled —
but what would unsettle it is a tail approaching 14,400 s, not a margin going negative.
*(Corrected in P2.4: an earlier draft said the branch "becomes live as soon as that margin
closes" and rested `w_horizon = 0.0` on the reference day's 195 s margin. Both were wrong —
the margin had already closed on most of the corpus with no effect on branch 7.)*

`rq.no_show` is set at load time from the demand file column (`TravelerModels.py:555`), so it
is a rider attribute, not an outcome. It must be checked *after* `diffusion_cancelled` and
must be gated on `pu_time is None`, or a no-show-flagged rider who cancelled while waiting
gets reported as a no-show.

`note_rejection` and `note_no_candidates` only **label** — they record the rid in a set and
charge nothing. All reward is charged once, in `on_exit`. `on_exit` must be idempotent per
rid: `record_alighting_start` and `record_remaining_users` can both fire for a rider who is
mid-alighting when the day ends.

**`on_pickup` is last-write-wins, not dedupe-on-first.** `record_boarding` can fire more than
once for the same rid. The cause is the no-show mechanism: when a no-show rider shares a
boarding stop with another rider on the same vehicle,
`sim_veh_no_show_requests_cleanup` calls `simple_remove_bulk`, and the replan re-fires the
boarding stop for the co-located rider. It therefore recurs whenever a no-show shares a
boarding stop, not only in the one observed case. On the reference day this is rid 50 — two
calls, vid 4, same `pu_pos`, at `sim_time = 33032.898...` then `33230`, with rid 45 the
no-show at the same stop, same vehicle, same origin/destination.

FleetPy overwrites `pu_time` on each call and the output file records the **last** value
(33230 for rid 50), so the reward must match that. Charging on the first call would price a
92.9 s wait against a realized 290 s and would bias the policy against precisely those riders
delayed by someone else's no-show.

`on_pickup` therefore stores the amount charged per rid and, on a repeat, charges the
**delta**, so the net is exactly one pickup priced at the final `pu_time`. Dedupe-on-first is
wrong for the same reason: it keeps the stale wait.

P1.7 must report the duplicate-boarding count in `episode_summary()` — the number of rids
whose `record_boarding` fired more than once — so it is visible whether this stays at one per
day.

### 6.5 Discounting

A pickup reward can land 10–30 decisions after the assignment that caused it. Set
**`gamma = 0.999`**, not SB3's default of 0.99. With ~440 steps per episode, 0.99 gives an
effective horizon of ~100 decisions, which is marginal for pickup credit.

### 6.6 Phase 1 behaviour — superseded by P2.0b

The tracker records and **counts** every event. Phase 1 delivered the wiring and the event
counts, not a tuned reward, and did no weight design; the economics are Phase 2.

**Phase 1 ran its own weights, not §6.1's.** `DEFAULT_REWARD_WEIGHTS` through P1.11 held
`w_pickup=1.0, w_wait=0.05, w_reject=0.5, w_decline=0.1, w_cancel=0.6, w_noshow=0.8,
w_horizon=0.0, w_no_candidates=0.0` — differing from §6.1 in two keys, `w_reject` (0.5 against
1.0) and `w_noshow` (0.8 against 0.0). Every Phase 1 reward figure is at those values:
`episode_reward = 116.510947` in `docs/RL_GYM_PHASE1_RESULTS.md` reproduces only with
`w_noshow = 0.8`; §6.1's weights give 118.110947 on the same day. **P2.0b replaced the defaults
with §6.1's Phase 2 weights**, so that figure is not reproducible from the current code and the
two must not be compared. An earlier draft of this section said Phase 1 used §6.1's weights as
given; it never did. *(Corrected in P2.0b.)*

No Phase 1 gate depended on the weights — they scale the reward signal and touch no decision,
which is why the byte-for-byte gates were blind to the difference.

---

## 7. Phase 1 work items

Each is independently implementable, verifiable, and committable. Follow the §0 protocol
around every one.

---

### P1.1 — `dev` extension package

**Files:** `dev/__init__.py`, `dev/misc/__init__.py`, `dev/misc/init_modules.py`

Expose all ten `add_*` functions from §2.7. Eight return `{}`. The two that matter:

```
add_fleet_control_modules()      -> {"RLPoolingIRSOnly": ("src.rl_gym.fleetctrl_rl", "RLPoolingIRSOnly")}
add_dev_simulation_environments() -> {"RLImmediateDecisionsSimulation": ("src.rl_gym.sim_env_rl", "RLImmediateDecisionsSimulation")}
```

Point them at modules that do not exist yet; that is fine, the dict values are lazy.

**VERIFY** the exact ten function names against `src/misc/init_modules.py`. Note the
inconsistency between `add_dev_simulation_environments` and `add_simulation_environments`.
Missing one raises `AttributeError` the first time the corresponding `get_src_*()` getter is
called — not at import. The `dev_content.add_*()` calls sit inside the getters, so a bare
import will not surface the problem; it will instead fail partway into a simulation.

**How Ritun verifies:** every one of the ten `get_src_*()` getters is called and returns
without error, still containing its stock entries. Importing the module is not sufficient —
the `add_*` calls live inside the getters. Confirm
`get_src_fleet_control_modules()["PoolingIRSOnly"]` and
`get_src_simulation_environments()["ImmediateDecisionsSimulation"]` still resolve and that
the two RL entries now appear. Then run the existing greedy scenario and match
`baseline_user_stats.csv`.

**Commit:** `RL-GYM: add dev extension package for module registration`

---

### P1.2 — Output, logging, and seed guards

**Files:** `src/misc/globals.py`, `src/FleetSimulationBase.py`, `src/demand/demand.py`,
`src/fleetctrl/FleetControlBase.py`

Two of the three write sites named below live outside `FleetSimulationBase`:
`Demand.save_user_stats` is in `src/demand/demand.py` and
`record_dynamic_fleetcontrol_output` is in `src/fleetctrl/FleetControlBase.py`. Note that
`src/demand/demand.py` is also P1.7's file — P1.2 touches it first, for a different reason.

Add `G_SKIP_OUTPUT = "skip_output"` and `G_RL_MODE = "rl_mode"`.

Guard behind `if not self.scenario_parameters.get(G_SKIP_OUTPUT, False):`
- `create_or_empty_dir(self.dir_names[G_DIR_OUTPUT])`
- `self.save_scenario_inputs()`
- in `run()`: `save_final_state()`, `evaluate()`
- in `_load_fleetctr_vehicles()`, line ~432: `veh_type_df.to_csv(veh_type_f, index=False)`,
  which writes `2_vehicle_types.csv`. Guard the write only — `veh_type_list` and
  `self.sim_vehicles` must still be built, so nothing in memory changes. This is a separate
  method from `save_scenario_inputs` and is called from `__init__` at line ~295, so it is
  easy to miss.

`record_stats()` fires at the end of **every** simulation time step
(`ImmediateDecisionsSimulation.step()` line ~119) with `force=True` by signature default, so
it writes on any step where a buffer is non-empty. Guarding only the `run()` call is
insufficient. Guard the three write sites, not the `record_stats` call itself, and each site
must still clear its buffer:
`Demand.save_user_stats` (~line 182), `record_stats` (~line 620), and
`FleetControlBase.record_dynamic_fleetcontrol_output` (~line 860). Guard the fourth write
that hangs off the last line of `record_dynamic_fleetcontrol_output` as well:
`self.repo.record_repo_stats()`, which writes via `RepositioningBase.record_repo_stats`
(~line 66). `self.repo` is `None` in the reference scenario, but "`skip_output = 1` produces
no files" must hold unconditionally, not only while `repo` happens to be unset.

`self.op_output[op_id]` is created at `FleetSimulationBase.py` ~line 394 as a list **shared
with every `SimulationVehicle`** — each vehicle is handed the same list object at
construction. Its clear must stay the in-place `.clear()`. Rebinding it to `[]` orphans the
vehicles' reference: they keep appending to the old list, the guarded buffer never fills,
and nothing raises. The other two clears (`user_stat_buffer`, `dyn_output_dict`) are
rebinds and may stay rebinds.

**Do NOT guard `record_remaining_assignments()` or `demand.record_remaining_users()`.**
Neither is an output operation despite its name.

`record_remaining_users` (`demand.py` ~line 275) is the end-of-day `record_user` sweep —
`for rid in list(self.rq_db.keys()): self.record_user(rid)` followed by one
`save_user_stats(force=True)`. That trailing call is its only write and is already covered by
the write-site guard above. Guarding the method itself would contradict the
"`record_user` must keep running with output off" rule below and §2.4, which lists it as a
`record_user` choke point; it would delete the §6.1 unserved-at-horizon events and every §6.4
terminal classification for riders still in `rq_db` at the end of the day. RL episodes would
then be scored differently from the P1.7 reconciliation run, which runs with output on — the
same failure the `record_remaining_assignments` argument below guards against.

As for `record_remaining_assignments()`: despite its name it is not an output
operation — it advances the simulation past `end_time` (up to `end_time + 14400`) until every
vehicle finishes its assigned route, and `update_sim_state_fleets` fires `record_boarding`,
`record_alighting_start` and `record_no_show` throughout. Riders in flight at `end_time` are
picked up and dropped off during this tail (D6). Suppressing it would mean the agent trains
against a different reward than it is evaluated on. It writes nothing itself — its only output
is `record_stats()` at line ~604, already covered by the write-site guards above — so it runs
identically in both modes.

**`record_user` must keep running with output off** — the reward callbacks ride on it. Only
file writing is suppressed.

**VERIFY** that all three buffers still clear when writes are suppressed: `user_stat_buffer`,
`op_output[op_id]`, and `dyn_output_dict`. The third is on the operator, not the demand
object, and is the one an early-return from `record_stats` would silently skip.

**VERIFY** that every file write in `src/FleetSimulationBase.py` is covered by a guard. Grep
for `to_csv`, `.write(`, and `open(` with a write mode. There are five write sites in the
current source: lines ~432, ~448, ~569, ~620. Lines 448 and 569 sit inside
`save_scenario_inputs` and `save_final_state`, which are already guarded. Confirm line 620 is
reachable only through `record_stats`, and report any site that is not covered.

Those greps do not find every site that touches the filesystem. Two more, both real and both
guarded by this work item:

- `create_or_empty_dir(...)` (~line 188) reaches `os.makedirs` / `os.remove` / `os.rmdir`
  (~lines 92–104). It is destructive rather than a write, and matches none of the three greps.
- `logging.FileHandler(self.log_file)` (~lines 220 and 223) **creates `00_simulation.log` on
  disk**. Handler construction is a file-creating site; the logging guard below is what covers it.

`src/evaluation/standard.py` line ~226 and `src/evaluation/standard_with_peak.py` line ~230
both `pd.read_csv(os.path.join(output_dir, "2_vehicle_types.csv"))`. `evaluate()` is guarded by
the same flag as the write, so write and read are suppressed together and evaluation runs are
unaffected.

Logging: guard the handler setup so it runs once per process — **in RL mode only**.

```
# RL-GYM: configure process logging exactly once in RL mode
if rl_mode and not getattr(FleetSimulationBase, "_logging_configured", False):
    ... existing handler setup ...
    FleetSimulationBase._logging_configured = True
```

Non-RL behaviour must stay bit-identical. `run_examples.py` line ~97 runs scenarios
sequentially **in one process** whenever `n_parallel_sim == 1`, which is how `run_examples.py`
invokes it, and `example_depot_cali_sc_1.csv` holds ten seed rows. A blanket once-per-process
guard would route every scenario's log into the first scenario's `00_simulation.log` and leave
the remaining output directories with no log file at all. It would not change
`1_user-stats.csv`, so the byte-for-byte gate would not catch it. The motivation for the guard
— 1,000 episodes in one worker opening 1,000 file handlers — is an RL-mode concern only.

In RL mode with `G_SKIP_OUTPUT`, force `log_level` to warning with a `NullHandler`.

*(Corrected in P2.20. Once per process was right with output off and wrong with output on: every
later episode's records went into the **first** episode's `00_simulation.log` and the later
episodes had none -- the same defect as FleetPy's own `# TODO # log of subsequent simulations is
saved in first simulation log`. `RLImmediateDecisionsSimulation.__init__` now clears
`_logging_configured` before the
base runs whenever the episode writes output, or whenever a file handler from an earlier
output-on episode is still attached; the base's own handler code then gives the episode its own
log, or the `NullHandler`. The base removes the handlers it replaces **without closing them** --
the descriptor leak this rule was avoiding -- so the subclass closes them afterwards. Output off
after output off is untouched, so training still configures once. `FleetSimulationBase` is not
edited; no parameter is added (P1.4).)*

**How Ritun verifies:** the greedy scenario with default config still matches
`baseline_user_stats.csv` exactly; the same scenario with `skip_output = 1` produces no files
and does not erase an existing results directory; constructing the sim object twice in one
process in RL mode does not add a second log handler, while two non-RL constructions still
get one handler each, as they do today.

**Commit:** `RL-GYM: add skip_output flag and guard global logging setup`

---

### P1.3 — Split `user_request` in `RLPoolingIRSOnly`

**Files:** `src/rl_gym/__init__.py`, `src/rl_gym/fleetctrl_rl.py`

```
class PendingDecision:
    prq, candidates (list of (vid, vehplan, delta_cfv) exactly as insertion_with_heuristics
    returned it — do not re-sort), sim_time, rid_struct, cpu_elapsed

class RLPoolingIRSOnly(PoolingInsertionHeuristicOnly):
    def build_assignment_context(self, rq, sim_time) -> PendingDecision | None
    def commit_assignment_choice(self, pending, choice: int | None, sim_time) -> None
    def user_request(self, rq, sim_time)   # greedy fallback: build + commit with choice 0
    def set_reward_tracker(self, tracker) -> None
```

`build_assignment_context` performs everything `user_request` does up to the `argmin`. It
returns `None` when the request was fully resolved internally and no decision is needed:
`o_pos == d_pos` auto-reject, the reservation branch, or an empty candidate list — three
cases, not four. There is no duplicate-rid branch in the parent to reproduce; lines 109–111
overwrite `rq_dict[rid_struct]` unconditionally.

In those cases it must reproduce the parent's behaviour exactly, including `_create_rejection`
and the `G_FCTRL_CT_RQU` bookkeeping — **but the bookkeeping applies to the reservation and
empty-candidate branches only.** The `o_pos == d_pos` branch is a bare `return` at
`PoolingIRSOnly.py` line ~116 that jumps over the bookkeeping at lines ~133–141, and must keep
doing so. Adding bookkeeping there would write a `G_FCTRL_CT_RQU` value the parent never writes.

**CPU-time accounting across the yield.** The parent measures `perf_counter() - t0` across the
whole of `user_request`. In the split, the agent's decision sits between build and commit, so a
single timestamp would fold policy inference and scheduler latency into `G_FCTRL_CT_RQU`.
`G_FCTRL_CT_RQU` measures fleet-control computation, and the contamination would be worst in
evaluation runs, which is exactly where that number is read. So `PendingDecision` carries
`cpu_elapsed` — a **duration, not a timestamp**: build stores its own elapsed span, and commit
adds its own span before writing the sum. The two are identical for the greedy fallback, where
build and commit are adjacent.

Sorting has already happened inside `insertion_with_heuristics`; `build_assignment_context`
stores the list as returned. Do not re-sort it — see D3.

`commit_assignment_choice` takes a semantic choice, not a raw action. `choice` is an index
into `pending.candidates`, or `None` to reject. On an index it sets `tmp_assignment`, calls
`_create_user_offer`, and closes the CPU-time bookkeeping; on `None` it calls
`_create_rejection`. Assert `choice is None or 0 <= choice < len(pending.candidates)` — this
catches an off-by-one in the env's translation, which is otherwise silent.

`RLPoolingIRSOnly` knows nothing about `K` or the action space. `K` lives only in the env
(P1.8), which owns the single source of truth and performs the translation.

`user_request` must be a faithful greedy fallback so the class works outside RL: build, then commit with choice 0. 
Since slot 0 is the minimum by construction, this is exactly the
parent's behaviour.

`RLPoolingIRSOnly` holds an optional reward tracker, attached via
`set_reward_tracker(tracker)`, defaulting to `None` so non-RL scenarios are unaffected. Two
call sites, both guarded by a `None` check: `commit_assignment_choice` calls
`tracker.note_rejection(rid)` when `choice is None`; `build_assignment_context` calls
`tracker.note_no_candidates(rid)` on the empty-candidate branch only. Both only **label** —
they record the rid in a set and charge no reward. All charging happens in `on_exit` (§6.4).
Both are pure bookkeeping and must not perturb the simulation; the byte-for-byte test below
confirms it.

**VERIFY** that `insertion_with_heuristics` has no side effects on `fleetctrl` state beyond
what the parent already tolerates — read
`src/fleetctrl/pooling/immediate/insertion.py::immediate_insertion_with_heuristics`. If it
mutates `veh_plans` or `rid_to_assigned_vid`, the split path must restore state identically.

**VERIFY** that `op_vpi_nr_plans` (`G_VPI_KEEP`) is unset so at most one plan per vid is
returned. If more than one can appear, keep the best per vid so `vid → plan` is a function.

**How Ritun verifies:** run the existing scenario with `op_module = RLPoolingIRSOnly` and no
gym involved. Output must match `baseline_user_stats.csv` **byte for byte**. This is the most
important test in Phase 1 — it proves the split does not perturb the simulation.

**Commit:** `RL-GYM: split PoolingIRSOnly.user_request into build/commit with greedy fallback`

---

### P1.4 — `RLImmediateDecisionsSimulation` generator

**Files:** `src/rl_gym/sim_env_rl.py`

`src/misc/init_modules.py` needs no edit: P1.1 already registers
`RLImmediateDecisionsSimulation` through the dev hook, and
`get_src_simulation_environments()` returns it.

```
class RLImmediateDecisionsSimulation(ImmediateDecisionsSimulation):
    def step_generator(self, sim_time)   # mirrors step(), yields PendingDecision, receives action via send()
    def run_generator(self)              # mirrors the run() loop, `yield from step_generator(t)`, then finalisation
```

`step_generator` mirrors §2.2 exactly. Inside the request loop:

```
ctx = op.build_assignment_context(rq_obj, sim_time)
if ctx is None:
    pass                      # already resolved internally
else:
    action = yield ctx
    op.commit_assignment_choice(ctx, action, sim_time)
amod_offer = op.get_current_offer(rid)
...
self._rid_chooses_offer(rid, rq_obj, sim_time)
```

`run_generator` mirrors `run()`'s loop over `range(start_time, end_time, time_step)` and then
runs the same finalisation, subject to the P1.2 guards. Wrap the loop in `try/finally` so
`generator.close()` unwinds cleanly.

**Only the loop goes in the `try`, and only teardown goes in the `finally`** —
`_end_realtime_plot()`. The finalisation (`record_stats`, `save_final_state`,
`record_remaining_assignments`, `record_remaining_users`, `evaluate`) runs *after* a normally
completed loop and must stay out of the `finally`: `record_remaining_assignments` advances the
simulation up to `end_time + 14400` until every vehicle finishes its route, and an aborted
episode — `close()` on an env being torn down — must not pay that cost or advance the
simulation past `end_time`. An abandoned episode ends cheaply.

`step_generator` requires every operator to expose `build_assignment_context`, i.e. to be
`RLPoolingIRSOnly` or a subclass. If one does not, **raise**, naming both the `sim_env` and the
offending `op_module`. Do not fall back to `user_request`: a silent fallback would train
against greedy while reporting that it is learning, and the symptom would be a trained policy
that matches the baseline exactly, discovered weeks later.

Two presentation-only deviations from `run()`, both deliberate: the tqdm progress bar and the
end-of-scenario timing report are suppressed when `skip_output` is set and kept otherwise.
Across a thousand training episodes both are noise, and neither touches an output file.

**Do not** add `hook_manager` or any new positional parameter to
`FleetSimulationBase.__init__`.

**How Ritun verifies:** a small driver script that calls `run_generator()` and sends action 0
at every yield produces output identical to `baseline_user_stats.csv`. Still no gymnasium
involved.

**Commit:** `RL-GYM: add generator-driven simulation environment`

---

### P1.5 — Candidate truncation and action masking

**Files:** `src/rl_gym/spaces.py`

Top-`K` truncation, padding, and mask construction. **No sorting or tie-breaking** — the
list arrives ordered from `insertion_with_heuristics` and truncation takes a prefix (D3).
Slot `K` (reject) is always `True`. The mask must never be all-`False`.

**How Ritun verifies:** unit tests — truncation preserves the input order exactly; fewer
than `K` candidates pad and mask correctly; `K` larger than the candidate count leaves the
list unchanged and masks only the surplus slots.

**Commit:** `RL-GYM: add candidate truncation and action masking utilities`

---

### P1.6 — Minimal observation builder

**Files:** `src/rl_gym/observers.py`

`AbstractObserver.observe(fleetpy_module, ctx) -> dict`, plus `CandidateObserver` and
`GlobalStateObserver` producing §5.1. Concatenation happens in the env. Keep the two
observers separate so each can be unit-tested for shape independently.

Read all normalization constants from `scenario_parameters`.

Each observer exposes its own output length, and the env builds `observation_space` by
summing them. Do not hardcode the shape anywhere. Phase 2 changes the feature set and the
position encoding (§5.2), and the space must follow automatically.

`CandidateObserver` reads `K` from the env config — the same value the env uses for
truncation and translation. Do not parameterise it separately.

**`is_valid` must come from `spaces.candidate_slot_validity` (P1.5), never from a fresh
`k < len(candidates)`.** That function is the single source of truth shared by the action mask
and this feature, and the two must agree slot for slot. See trap 12.

**How Ritun verifies:** shape is `(3*K + 4,)`, dtype `float32`, no NaN or inf across a full
scripted run; slot 0's `delta_cfv` is always the minimum.

**Commit:** `RL-GYM: add minimal observation builders`

---

### P1.7 — `RewardTracker` with event wiring

**Files:** `src/rl_gym/reward.py`, `src/demand/demand.py`

```
class RewardTracker:
    def __init__(self, weights: dict)
    def on_pickup(self, rid, rq)          # from record_boarding
    def on_exit(self, rid, rq)            # from record_user
    def note_rejection(self, rid)         # from commit_assignment_choice
    def note_no_candidates(self, rid)     # from build_assignment_context
    def flush(self) -> float
    def episode_summary(self) -> dict
```

Two callbacks in `demand.py`, both optional and both defensive:

```
# RL-GYM: optional observers for RL reward attribution
self._boarding_callback = None
self._exit_callback = None
```

Called at the end of `Demand.record_boarding` and inside `Demand.record_user` respectively,
each wrapped in `try/except` so a reward bug can never kill a simulation.

`Demand` is the instantiated class — confirmed, see §2.4. `SlaveDemand` is reserved for MobiTopp
coupling and is never built here.

Phase 1 uses counting-only weights (§6.6).

**How Ritun verifies:** across a scripted greedy run, the tracker's counts reconcile against
`baseline_user_stats.csv`:
- pickups = rows with non-empty `pickup_time`
- no-shows = rows with `no_show_stat = True`
- post-match cancellations = rows with `diffusion_cancelled = True`
- rider declines = rows with `rider_declined = True`
- no-candidates = rows with `rider_declined = False`, empty `pickup_time`, and both
  `diffusion_cancelled` and `no_show_stat` `False` — 9 on the reference day
- operator rejections = 0, since a scripted greedy policy never selects slot `K`
- unclassified = 0 — every request that reaches `record_user` matched one of the branches
  in §6.4
- duplicate boardings — rids whose `record_boarding` fired more than once. Expected 1 on the
  reference day (rid 50). The pickup count above must still be 288 distinct rids, not 289
  calls; `on_pickup` is last-write-wins per §6.4.

Any mismatch means a choke point was missed.

**Commit:** `RL-GYM: add reward tracker with pickup and exit event wiring`

---

### P1.8 — `SDPDPAssignmentEnv`

**Files:** `src/rl_gym/gym_env.py`

`gymnasium.Env` subclass. `reset()` builds a fresh simulation, creates the generator, advances
to the first decision. `step(action)` uses `.send(action)`, catches `StopIteration` for
episode end. `close()` calls `generator.close()`. `action_masks()` returns the mask that
arrived with the current observation. `action_masks()` must be callable at any point after `reset()` or `step()` returns, without
advancing the simulation. Store the mask alongside the observation when the generator yields.

Config keys: `constant_cfg_path`, `scenario_cfg_path`, `scenario_pool`, `env_id`, `K`,
`skip_output`, `reward_weights`, `base_seed`.

`SDPDPAssignmentEnv` owns `K` and is the only place it appears. Per decision it truncates
`pending.candidates` to the first `K` for the observation and mask — a prefix, so slot
indices map directly onto candidate indices — and translates the policy's action before
calling down: `action == K` → `commit_assignment_choice(pending, None, sim_time)`;
`action < K` → `commit_assignment_choice(pending, action, sim_time)`. Actions at or beyond
`len(candidates)` other than `K` are masked and must never be sent; assert rather than
handle them.

`__init__` loads `ConstantConfig` + `ScenarioConfig` from `src/misc/config.py`, forces
`sim_env = RLImmediateDecisionsSimulation`, `op_module = RLPoolingIRSOnly`, sets
`G_SKIP_OUTPUT`, `G_RL_MODE`, `n_cpu_per_sim = 1`, `evaluate = 0`.

After `reset()` builds the simulation, attach the tracker before advancing the generator:
`sim.operators[0].set_reward_tracker(tracker)`, plus the two `demand.py` callbacks from P1.7.

**VERIFY** the `ConstantConfig` / `ScenarioConfig` API and the config-addition idiom against
`src/misc/config.py`. This reference scenario uses CSV, though the API accepts YAML too.

Keep all diagnostic state in this class. Do not put subclass-specific state in a base class.

**`check_env` and the assert are in direct conflict — resolved with a test-only shim.**
`gymnasium.utils.env_checker.check_env` calls
`env_step_passive_checker(env, env.action_space.sample())`, a uniform draw over `Discrete(K+1)`
that ignores the mask entirely. Measured on a stand-in with 3 valid slots, `check_env` failed
**24 of 40 runs**, and nondeterministically, which reads as a flaky environment rather than a
contract mismatch. Both requirements were written without noticing they exclude each other.

The resolution: **keep the assert, and run `check_env` against a thin shim defined in the test
file** whose `step` maps an illegal sampled action onto the nearest legal one before delegating.
`check_env` then still exercises everything it is good for — space validity and limits,
reset/step return types, observation-in-space, reset-seed determinism, step determinism — while
the real env keeps a hard assert, which gets its own direct unit test so it is not decoration.
The shim never appears in `gym_env.py`.

Do **not** resolve it by clamping an invalid action to reject: a policy bug would then surface
as an apparent preference for rejecting riders, which is exactly the class of silent corruption
this design keeps engineering out. Do not add a config flag that disables masking for the check
either — that puts a production code path in the tree solely for a test.

`check_env` performs several resets and each builds a full FleetPy simulation, so it takes
seconds, not milliseconds.

**How Ritun verifies:** `check_env` passes through the shim; `reset()` returns the declared
shape and dtype; 10 arbitrary valid actions step without error; 20 reset/close
cycles leak no memory and no file handles.

**Commit:** `RL-GYM: add SDPDPAssignmentEnv gymnasium environment`

---

### P1.9 — Per-episode seeding

**Files:** `src/rl_gym/gym_env.py`

`reset(seed=None)` seeds the env's own `np.random.Generator` on first call, then draws an
episode seed from it and writes `scenario_parameters[G_RANDOM_SEED] = int(episode_seed)`
before construction. Each `SubprocVecEnv` worker gets a different base seed derived from
`env_id`, via `np.random.SeedSequence([base_seed, env_id])`.

**This applies only when `base_seed` is set (D7).** With `base_seed` absent, `reset()` seeds
the env's own generator but leaves `G_RANDOM_SEED` at whatever the scenario row provides, so
the byte-for-byte gates keep testing the plumbing rather than the seeding. P1.10 runs in that
mode.

Episode seeds are drawn from `[0, MAX_EPISODE_SEED]`, with
`MAX_EPISODE_SEED = (2**32 - 1) // 1712 = 2,508,742` (defined in `gym_env.py`):
`np.random.seed` raises above `2**32 - 1`, and `Demand.load_demand_file` seeds with 1712 × the
episode seed. *(Corrected before Phase 2: an earlier draft of this item said `[0, 2**31)`; the
code has always used the bound above.)* Every stochastic component in the simulator — rider decline, the diffusion random term, no-show,
initial vehicle state and SoC, stochastic travel time — draws from the global `np.random`
stream that `FleetSimulationBase.__init__` seeds from this key, so writing it before
construction is both sufficient and complete.

The env records the seed actually used in `episode_summary()` under `random_seed`, so a
training log shows which sample path each episode ran.

**Phase 1 implements seeding only.** The demand day is not per-scenario-row —
`example_depot_cali_sc_1.csv` carries only `op_module`, `scenario_name` and `random_seed`,
while `day_dir_name` and `rq_file` live in the constant config, so rotating rows would
change the seed and nothing else. Multi-day rotation is deferred to Phase 2 and will write
`G_DAY_DIR` / `G_RQ_FILE` into `scenario_parameters` directly (research proposal §3.1.2).
Accept `scenario_pool` in the config for forward compatibility but leave it unused.

When `skip_output` is False, set
`scenario_name = f"{base}_env{env_id}_pid{os.getpid()}_ep{counter}"`. Both the pid and the
counter are needed — pid because independently-launched processes can share an `env_id`,
counter because `create_or_empty_dir` would otherwise erase the previous episode.

The uniqueness key is therefore `(env_id, pid, episode counter)`. **Two env *instances* sharing
an `env_id` inside one process still collide** on their first episode, since all three
components match — verified. That requires constructing several envs in a single process with
the same `env_id`, which is the `DummyVecEnv` pattern D8 forbids; under `SubprocVecEnv` each
worker is its own process with its own `env_id`. Give every env a distinct `env_id` and the key
holds.

**How Ritun verifies:** two resets with the same seed give identical trajectories under a
fixed action sequence; two resets with different seeds produce different `1_user-stats.csv`
output. Both must hold.

**Commit:** `RL-GYM: add per-episode seeding`

---

### P1.10 — Phase 1 exit gate: scripted greedy rollout

**Files:** `src/rl_gym/policies.py`, `tests/test_rl_gym.py`

`policies.py` holds `greedy_action(obs, mask, k_max)` — one file, one function. It is the
tested helper the driver selects through. Its dependence on the observation layout
(`delta_cfv` at `obs[K:2K]`) is stated in its docstring rather than implied by where the file
sits. *Superseded in Phase 2:* the evaluation baseline is stock `PoolingIRSOnly` (D9), not this
function, and P2.8 makes it select `delta_cfv` by name through the layout map.

Drive the env entirely from outside: `obs, _ = env.reset()`, then at each step choose the
`argmin` of `delta_cfv` **restricted to slots where `is_valid = 1`**. Equivalently, since the
list arrives sorted and truncation is a prefix, the scripted greedy action is always slot 0
whenever any candidate is valid. Step, repeat until `terminated`. Run with
`skip_output = 0` so a user-stats file is produced.

**The restriction is required independent of the sign of `delta_cfv`.** On this scenario real
`delta_cfv` happens to be negative (§5.1), so 0.0 padding is the largest value in the slot and
an unrestricted `argmin` would coincidentally also return slot 0 — meaning **this byte-for-byte
gate would pass even with the restriction removed, and does not by itself protect against a
padding bug.** The sign is a property of this objective function
(`distance_and_user_times_with_walk`, which penalises unserved requests so that serving one
improves the objective) and could change with a different control function, a different
scenario, or a Phase 2 reward-shaping change. A padded slot holds padding, not a cost, and must
never compete. The counter-example — positive costs in the valid slots, where an unrestricted
`argmin` returns a padded slot — is pinned by
`tests/test_rl_gym_observers.py::TestPaddingMustNotCompeteInArgmin`.

Those tests pin the contract, not the driver. **P1.10's driver must therefore select its action
through a tested helper rather than an inline `np.argmin`**, and that helper must be covered by a
test that fails if the `is_valid` restriction is dropped. A guard with no test that fails when it
is removed is decoration.

The resulting `1_user-stats.csv` must match `baseline_user_stats.csv` **byte for byte**, and
**from P2.14 the run's `2-0_op-stats.csv` must match `baseline_op_stats.csv` the same way** —
both baselines from the stock reference run, neither ever overwritten (§2.8). The second file is
the stronger check that observation code leaves the simulation alone (trap 14): what a leaked
routing-cache entry or a mutated stored plan moves is where the vehicles drive, and that is what
`2-0_op-stats.csv` records leg by leg.

If it passes, the generator, observation extraction, ranking, masking, action translation,
reward wiring, seeding, and episode termination are all correct simultaneously — with no RL
library involved.

**If it nearly matches, do not relax the comparison to a tolerance.** A near-match means the
RL path consumes global RNG differently from the greedy path, and that will quietly
contaminate every stochastic result reported later. Report it and stop.

Also report: step count, wall-clock seconds, steps/second, reward-event breakdown, and how
many requests took the reservation branch or returned an empty candidate list.

Also report the distribution of gaps between consecutive decision epochs
(min, median, mean, 95th percentile, max), in **both** of these, separately labelled:

- **simulated seconds** — `sim_time` elapsed between one epoch and the next. This is the
  one that matters for the reward question: the simulated gap is how much world each reward
  window sweeps up, so it bounds how many pickups, declines, cancellations and no-shows can
  land in a single `flush()`. A long tail here means high per-step reward variance.
- **wall-clock seconds** — compute time between epochs, for throughput planning only.

Measured under P1.4 with a scripted greedy driver, wall-clock: 436 steps in 37.93 s,
11.5 steps/second, gaps min 0.0068 s, median 0.0759 s, mean 0.0864 s, p95 0.1664 s,
max 0.4497 s. The simulated-second distribution has not been measured yet.

Create if `docs/RL_GYM_PHASE1_RESULTS.md` is absent. Write these figures to `docs/RL_GYM_PHASE1_RESULTS.md` as well as reporting them: step
count, reservation-branch count, empty-candidate count, wall-clock seconds, steps/second,
the full `episode_summary()` breakdown, and the candidate-list length distribution
(min, median, mean, max, and the count exceeding `K`). Measured under P1.3 on the reference
day, as the figure to reproduce: 436 decisions, lengths min 1, median 5, mean 4.60, max 11,
13 exceeding `K = 8` (D3).

**How Ritun verifies:** the byte comparison, plus a step-count reconciliation:
step count + reservation-branch count + empty-candidate count + same-origin-destination
count + duplicate-rid count = 445. Every request must be accounted for in exactly one bucket.
The duplicate-rid bucket is expected to be **0** — the parent has no such branch (§1). Keep
the bucket and report it: a non-zero value means the source changed.

**445 is the count after *both* of `load_demand_file`'s filters, not the row count of the
file** (§2.9). The reference day happens to lose nothing to either, so the two coincide here
and the distinction is invisible — it is not invisible on the corpus. The
**same-origin-destination bucket is also expected to be 0, and for a different reason than the
duplicate-rid one**: same-node rows are deleted at load and never reach the operator (§1), so
the bucket stays 0 even on the 7 corpus days that contain one. P2.4 measured it as 0 on all 127
days. Keep it and report it, but do not read a 0 as evidence that no such request existed.

**Commit:** `RL-GYM: add scripted greedy rollout test (Phase 1 exit gate)`

---

### P1.11 — `SubprocVecEnv` smoke test

**Files:** `train_sdpdp.py` (skeleton only)

`make_env(cfg, env_id)` closure; envs constructed **inside** `_init()`, never before
`SubprocVecEnv`. FleetPy objects hold routing engines and file handles and are not picklable.

**`train_sdpdp.py` must raise if `base_seed` is missing from the config, never default it.**
With `base_seed` absent the env deliberately does not reseed (D7), so a training run would
replay one sample path every episode with nothing erroring and the logs looking healthy.

4 workers, random masked actions, one episode each. No learning algorithm yet.

Append to (creating if absent) `docs/RL_GYM_PHASE1_RESULTS.md`: worker count, per-episode wall clock under
four workers, peak memory, and whether any process orphaned or any log file interleaved.

**How Ritun verifies:** four processes run to completion, no crashes, no orphaned processes
after `env.close()`, no interleaved or corrupted log files.

**Commit:** `RL-GYM: add SubprocVecEnv smoke test harness`

---

## 8. Phase 2 work items

Phase 1 is closed: the exit gate passes byte for byte and the results are in
`docs/RL_GYM_PHASE1_RESULTS.md`. The items below were expanded from the Phase 2 topics in the
design sessions of 27–29 Sep 2026. §0's protocol applies unchanged. **Order matters.**

Phase 2 builds **machinery**. It ends with a short test training run (P2.15) that exercises
every component end to end, with repositioning off. Performance is not judged in Phase 2; the
weight sweep, the scenario changes and full-length training come after it (end of this
section).

**Every item that touches the env, the trackers or the observation (P2.0b, P2.3, P2.7–P2.14)
re-runs the P1.10 gate as part of its verification.** Reading a feature must never change the simulation (trap 14), and
the gate is the only check that would notice. **From P2.14 the gate compares two files**, the
run's `1_user-stats.csv` against `docs/baseline_user_stats.csv` and its `2-0_op-stats.csv`
against `docs/baseline_op_stats.csv` (§2.8). *(P2.13 was added to this list in P2.4: it now
edits `sim_env_rl.py` and `gym_env.py` for the `tail_seconds` field, so it touches the env like
the rest.)*

---

### P2.0 — Resolve the duplicate OpenMP runtime — **DEFERRED by Ritun; do not start**

**Status:** deferred. Phase 2 starts at P2.0b. The import-order workaround (§8a) stays in place
for all of Phase 2, and §8a is not deleted. Every new entry point that imports `torch`,
`stable_baselines3` or `sb3_contrib` — scripts, test files and notebooks alike — imports `numpy`
first, per §8a. Do not reorder those imports, and do not run an import sorter such as `isort`
over them.

Why it is deferred: the workaround works and has passed every gate, including P1.11's
multi-worker run; a violation fails loudly and at once (`OMP: Error #15`), never silently; the
conflict is specific to macOS, while full-length training runs on Linux (HPC3); and the fix
itself risks moving `numpy` or `scipy`, which would invalidate `baseline_user_stats.csv`. The
text below is kept for when Ritun revisits it.

**Files:** `train_sdpdp.py`; §8a of this spec

Install `torch` from conda-forge so `fleetpy_rl` links a single `libomp` — **Ritun does the
install** (§0: Claude Code does not install packages) — then **re-run the P1.10 gate**. If
`1_user-stats.csv` still matches `baseline_user_stats.csv` byte for byte, remove the
import-order workaround in `train_sdpdp.py` and delete §8a. If it does not match, that is the
finding — report it and stop; the environment as it stands works and has passed every gate, so
nothing is lost by leaving the workaround in place.

This is its own task, not a step inside another. It moves `torch`, and a resolution that also
moved `numpy` or `scipy` would change floating-point results and invalidate the baseline with no
visible symptom — which is exactly why the re-verification is part of the task rather than an
afterthought.

**How Ritun verifies**, after the install and again after removing the workaround:
1. The P1.10 gate, byte for byte.
2. In fresh interpreters with no workaround, `python -c "import torch"`,
   `python -c "import stable_baselines3"` and `python -c "import torch, numpy"` all exit 0. The
   P1.10 gate never imports `torch`, so on its own it cannot show that the OpenMP conflict is
   gone.
3. P1.11's `SubprocVecEnv` smoke test completes.

**Commit:** `RL-GYM: single OpenMP runtime; remove import-order workaround`

---

### P2.0b — Per-epoch reward breakdown

**Files:** `src/rl_gym/reward.py`, `src/rl_gym/gym_env.py`, `tests/test_rl_gym_reward.py`,
`src/rl_gym/tools/reward_trace.py` (new); report `docs/RL_GYM_REWARD_TRACE.md`

Three related changes to the tracker and its readout. None changes what is charged under explicit
weights.

1. **Per-event breakdown.** `RewardTracker._add` takes optional `kind`, `rid` and `detail` and
   appends `(kind, rid, amount, detail)` to a per-window event list; `detail` is the wait in
   seconds for pickups and `None` otherwise. `flush()` returns the total as now; a companion
   `flush_events()` returns the list and clears it. `SDPDPAssignmentEnv` puts the list in
   `info["reward_events"]` on each step. With tracking on, **every classified exit appears as an
   event**, with amount 0 where its weight is 0 — `on_exit` currently adds nothing when the
   penalty is 0, and with §6.1's weights that would hide served, no-show, no-candidate and
   unserved-at-horizon exits, which are exactly the labels the trace exists to check.
   Zero-amount events change no total. Behind a config key, `track_events`, defaulting to
   `False` — training does not need it and 7,000 episodes should not pay for it. `flush()`'s
   return value must be unchanged in both modes.
2. **Defaults follow §6.1.** `DEFAULT_REWARD_WEIGHTS` still holds the Phase 1 values
   (`w_reject = 0.5`, `w_noshow = 0.8`), and the env passes `reward_weights = None` by default,
   so anything run without explicit weights — this item's trace, P2.4's sweep — would silently
   use them. Change the defaults to §6.1's Phase 2 weights, and update the tests that pin the old
   values in `tests/test_rl_gym_reward.py`. P2.13 additionally requires explicit weights for
   training.
3. **Horizon margin in the summary.** `episode_summary()` gains `last_dropoff` — the largest
   `do_time` among served riders, taken in `on_exit` — and
   `horizon_margin = end_time − last_dropoff`: negative when the post-`end_time` tail did work,
   `None` if nobody was served. P2.4 and P2.13 read these; nothing else records the last dropoff.

**How Ritun verifies:**
- The P1.10 gate, byte for byte: the tracker must not perturb the simulation.
- A scripted greedy run with `track_events = True`, through `reward_trace.py`, writes to
  `docs/RL_GYM_REWARD_TRACE.md` the first 40 steps and any step with three or more events: for
  each, the step's reward and the events composing it, each with its kind, rid and amount, and
  for pickups the wait. Report any step where the listed amounts do not sum to the step's
  reward, and confirm the sum over all steps equals `episode_reward`.
- On the reference day, `last_dropoff` is 69805.3 and `horizon_margin` about 194.7 s (P1.10).

The point of the breakdown is to check the §6.4 ladder assigns the right label per event, which
the episode-level counts cannot show — 118 declines could be the correct total with several
individually misclassified.

**Commit:** `RL-GYM: add per-epoch reward breakdown, Phase 2 default weights, horizon margin`

---

### P2.1 — Correct the network CRS

**Files:** `data/networks/example_network/base/crs.info`

Change `EPSG:32632` to `EPSG:32610` (§2.10). Every other byte of the file stays as it is. The
file has no trailing newline and must not gain one. **No `# RL-GYM:` comment** — the file is read raw into `self.crs` and
handed to pyproj, so a comment line would corrupt it (trap 15). Search the repository again for
readers of `crs.info` and users of `self.crs`; the list in §2.10 comes from drafting, so report
any addition. Leave `base - Copy/` alone. *(It was deleted on 2026-12-30; §2.5.)*

**How Ritun verifies:** the P1.10 gate, byte for byte; `return_network_bounding_box()` now
returns the corners (−122.1102, 37.2921) and (−121.9153, 37.4076), each to within 1e-3°. These
are the two corners of the UTM rectangle reprojected, so they do not coincide with the
`lat`/`lon` hull in `nodes.csv` (37.2915–37.4089, −122.1095 to −121.9162): the **longitudes
fall fractionally outside** it (−122.1102 against −122.1095; −121.9153 against −121.9162) while
the **latitudes fall fractionally inside** (37.2921 against 37.2915; 37.4076 against 37.4089),
because the UTM grid here is turned about 0.5–0.7° from true north (grid convergence), so a
corner of the UTM rectangle is not at the extreme latitude or longitude of the node set. Compare
against the stated corners, not against the hull. Under the old value the longitudes read
9.89–10.08.

**Commit:** `RL-GYM: correct example_network CRS to EPSG:32610`

---

### P2.2 — Split and freeze the demand corpus

**Files:** the demand directories named in §2.9 only.

Create `corpus_eval/` and `corpus_excluded/` beside `corpus/`, and move the 26 held-out files
and the 5 excluded files per §2.9's lists. Filesystem moves only — no git commands (§0); Ritun
commits, and git records the moves as renames. **The 26 days listed in §2.9 are authoritative:
move exactly those.** As a cross-check, re-derive the list with §2.9's algorithm before moving
anything. It reproduces the list exactly, so a mismatch means the corpus or the reading of the
algorithm has changed — report the difference and stop.

**How Ritun verifies:** 101 / 26 / 5 files, 132 in total, no filename in two directories;
weekday counts Tue 35 / Wed 33 / Thu 33 for training and 8 / 9 / 9 for evaluation; every month
present in both; each moved file's checksum unchanged by the move; `thursday/2024-06-20.csv`
untouched; the P1.10 gate still byte for byte, since the reference path never reads the corpus.

**Commit:** `RL-GYM: split demand corpus into train, eval and excluded`

---

### P2.3 — Multi-day episodes and day rotation

**Files:** `src/rl_gym/day_rotation.py`, `src/rl_gym/gym_env.py`, `train_sdpdp.py`,
`tests/test_rl_gym_env.py`

P1.9 deferred this here. The env writes the demand directory and file into
`scenario_parameters` before construction (research proposal §3.1.2). D10's selection lives in
`day_rotation.py` as pure functions of `(sorted days, base_seed, n_workers, env_id, episode
index)` — no FleetPy import, no env state — so a pass over several workers is a millisecond
unit test instead of one real episode per position. New config keys:

- `day_dir` — demand directory name: `corpus` for training, `corpus_val` for validation and
  `corpus_eval` for test (P2.17 split the held-out days; `corpus_eval` meant all 26 before it).
  **Absent → the scenario's own `day_dir_name` / `rq_file` are used unchanged**, which is the
  reference path the gates need.
- `day` — optional fixed day (filename stem). When set, every episode runs that day. Used by
  P2.4 and P2.14.
- `n_workers` and `base_seed` — **both** required by D10 whenever `day_dir` is set and neither
  `day` nor `eval_pairs` is. `n_workers` splits each pass; `base_seed` is what
  `SeedSequence([base_seed, 1010, p + 1])` draws the permutation from, so without it there is no
  pass order at all. The env raises for either, and raises on `env_id >= n_workers` — a worker
  numbered outside the split owns no position in any pass and would silently run nothing of the
  rotation. **`n_workers` is not a `train_sdpdp.py` config key**: it is passed into `make_env`
  from the same value that sizes the `SubprocVecEnv`, because a config value of 4 run with
  `--workers 3` would drop a quarter of every pass with every episode still succeeding.
- `episode_seed` — optional. When set, every episode runs with exactly this `G_RANDOM_SEED`,
  which must lie in `[0, MAX_EPISODE_SEED]` (P1.9). It cannot be combined with `base_seed`; the
  env raises if both are set. With `day`, it pins one (day, seed) pair: used by P2.13's
  checkpoint check, P2.14 and P2.15.
- `eval_pairs` — optional ordered list of (day, seed). Episode `i` runs pair `i mod len`.
  Requires `day_dir`; cannot be combined with `day`, `episode_seed` or `base_seed`. Used by
  P2.13's evaluation callback.

With `day_dir` set and neither `day` nor `eval_pairs`, days rotate per D10. `episode_summary()`
records the day, and also `day_dir`, `weekday`, `month`, `pass` and `pass_position` — in
rotation mode the output directory does *not* name the day, so this is the only record of which
day an episode ran, and P2.13's day-visit histogram is built from it. When output is on and the
pair is fixed (`episode_seed` or `eval_pairs`), the output directory is
`f"{base}_{day}_s{seed}_env{env_id}_pid{pid}_ep{counter}"`, so it names the pair it holds.
`scenario_pool` stays accepted and unused.

Every day named in the config — `day`, and each day of `eval_pairs` — must exist as a `*.csv`
in `day_dir`, checked at construction; otherwise a typo surfaces as a path error deep inside
`load_demand_file`. Day listings are `*.csv` only, per §2.9.

The env parses weekday and month from the filename and exposes them for the request block
(P2.9). A stem that is not an ISO date yields `None` for both rather than raising, so the
reference path's `rq_file` need not be ISO-named; P2.9 is where an unknown weekday
raises, against P2.6's vocabulary (§5.2). *(An unknown **month** raised there too until P2.19
removed the one-hot it validated; the month is reporting-only from that item on.)*

VERIFY: the `scenario_parameters` keys that carry the demand directory and file, and that no
component caches the demand path before construction. *(Checked in P2.3: `G_DAY_DIR` and
`G_RQ_FILE`; the directory is assembled at construction by `get_directory_dict`
(`globals.py` ~741) from one call in `FleetSimulationBase.__init__` (~150), the filename read at
~344 and passed straight to `load_demand_file`. Nothing else caches it — the only other
`get_directory_dict` callers are the evaluation and replay tools, outside a run.)*

**How Ritun verifies:**
1. With `day_dir` absent, the P1.10 gate, byte for byte.
2. With `day_dir = "corpus_val"`, `day = "2024-06-20"` and `base_seed` absent, the scripted
   greedy run's `1_user-stats.csv` is byte-identical to `baseline_user_stats.csv`. The input
   differs from `thursday/` only in line endings, which the demand loader does not see.
3. A unit test with 3 workers and a 10-day list, each worker run through its own share of every
   pass (4 episodes for worker 0, 3 for workers 1 and 2): over two full passes every day appears
   exactly twice across the workers; each worker's day sequence is deterministic given
   `base_seed`; episode seeds still differ from episode to episode; and pass `p`'s permutation
   comes from `SeedSequence([base_seed, 1010, p + 1])` (D10).
4. With `day_dir = "corpus_val"`, `day = "2024-06-20"` and `episode_seed = 42`, the output is
   byte-identical to `baseline_user_stats.csv` (42 is the row's seed); with `episode_seed = 43`
   it differs. Setting both `episode_seed` and `base_seed` raises.
5. A unit test: `eval_pairs` runs its pairs in order and wraps around; each episode's
   `G_RANDOM_SEED` and day match its pair.

**Commit:** `RL-GYM: add multi-day episodes and shuffled-pass day rotation`

---

### P2.4 — Corpus sanity sweep under greedy

**Files:** `src/rl_gym/tools/corpus_sweep.py` (new); report `docs/RL_GYM_CORPUS_SWEEP.md`

Every Phase 1 figure comes from one day. Run the P1.10 greedy driver through the env on each of
the 127 kept days (fixed-day mode from P2.3, `base_seed` absent so the row's seed 42 applies),
one env per process (D8), in parallel. No change to the env or the simulation.

Per day, report:
- requests in the file, requests loaded after the window filter, gym steps, and the
  reconciliation buckets of P1.10 (empty candidate list, reservation, origin = destination,
  duplicate rid) — every loaded request in exactly one bucket;
- `unclassified` (must be 0) and duplicate boardings;
- candidate-list length: max, p95, and the count exceeding `K`;
- `last_dropoff` and `horizon_margin` from `episode_summary()` (P2.0b), and the simulated
  seconds added by the `record_remaining_assignments` tail, measured as in P1.10;
- pickups, declines, post-match cancellations, no-shows;
- episode wall clock.

Summarise: any day with `unclassified ≠ 0` (stop and report — a new §6.4 path exists), the days
where lists most exceed `K`, the days with the thinnest horizon margin, and any day where the
tail does real work. Decisions on `K` and `w_horizon` stay with Ritun.

**How Ritun verifies:** the 2024-06-20 row reproduces P1.10's figures exactly — 445 loaded,
436 steps, 9 empty lists, max list 11, 13 lists over `K`, `horizon_margin` about 194.7 s, 288
pickups, 118 declines, 28 cancellations, 2 no-shows.

**Commit:** `RL-GYM: add corpus sanity sweep and report`

---

### P2.5 — H3 neighbour table

**Files:** `src/rl_gym/offline/build_zone_table.py` (new),
`data/rl_gym/example_network/h3_neighbours.csv` (new), `src/rl_gym/zones.py` (new),
`tests/test_rl_gym_zones.py` (new)

The cells are the 37 resolution-7 cells in the `h3_id` column of `base/nodes.csv` (checked
against `h3` 4.5.0 `latlng_to_cell` for all 4,084 nodes during drafting). Neighbours are
computed from `data/networks/example_network/h3_hexagons.geojson` with shapely, which
`fleetpy_rl` already has: two cells are neighbours when their polygons lie within 1e-9° of each
other, which in a hexagonal tiling is exactly edge-sharing. **That tolerance is not a rounding
decision — it sits in a gap seven orders of magnitude wide on either side.** Measured over all
666 cell pairs under P2.5: the 88 neighbour pairs are at shapely distance **exactly 0.0**,
because adjacent hexagons in this geojson share identical vertex coordinates, and the nearest
**non**-neighbour pair is at **1.377e-02**; every threshold from 0 to 1e-2 yields the same 88
pairs. Do not tighten or loosen it thinking it is delicate. Output rows `(cell, neighbour)`,
including `(cell, cell)`, restricted to the 37 cells — neighbours outside them contain no nodes,
so no event can land there. **Nothing imports `h3`** (§10).

`zones.py` loads the node → cell map from `nodes.csv` and the table, and exposes
`cell_of_node(node)` and `zone_set(cell)`.

**How Ritun verifies:** against these figures, computed during drafting with `h3` 4.5.0
`grid_disk(cell, 1)` restricted to the 37 cells — `h3` is not installed and must not be (§0,
§10), so compare with the numbers rather than calling it: 88 undirected neighbour pairs, every
cell with 2–6 neighbours inside the set, 17 cells with all 6. Also: the relation is symmetric,
and the geojson's 37 ids equal the `nodes.csv` set.

**Commit:** `RL-GYM: add H3 neighbour table and zone lookup`

---

### P2.6 — Arrival baseline and corpus manifest

**Files:** `src/rl_gym/offline/build_arrival_baseline.py` (new),
`data/rl_gym/example_network/arrival_baseline.csv` (new),
`data/rl_gym/example_network/corpus_manifest.json` (new), `tests/test_rl_gym_baseline.py` (new)

Inputs: **training days only** (`corpus/`), never evaluation or excluded days.

For each training day `d`, each minute `t` in `[start_time, end_time)` of the reference scenario
(747 minutes), and `W ∈ {30, 60}`: `c_d(t, W)` = **requests as `load_demand_file` keeps them**,
with `rq_time` in `[t − W, t)` — the §5.2 window definition, so observed and expected are
comparable.

**Both of the loader's filters, not just the time window** (§2.9): `rq_time` in
`[start_time, end_time)` **and** `start` node ≠ `end` node. Counting raw file rows instead would
count requests the online side cannot see — P2.7's arrival hook is `build_assignment_context`,
which a same-node row never reaches (§1). Five training days carry one such row (2024-02-15,
2024-02-20, 2024-03-05, 2024-05-30, 2024-06-13), and counting them inflates 150 (month, minute)
buckets at `W = 30` and 300 at `W = 60` by up to 0.11 arrivals. Small, but one-sided and free to
avoid — and comparability is the whole reason this window definition is shared with §5.2.
*(Corrected in P2.6; the original definition named only the time filter.)*

- `mean(wd, t, W)` = mean of `c_d(t, W)` over the training days of weekday `wd` — Tue 35,
  Wed 33, Thu 33.
- `sd(t, W)` = sample standard deviation, over **all** training days, of
  `c_d(t, W) − mean(weekday(d), t, W)`. Pooled across weekdays, so it depends only on the minute
  and the window.

Online (P2.11): `expected = mean(weekday, t, W)` and `z = (observed − expected) / max(sd, 1.0)`,
with `t` = `sim_time` floored to the minute.

**Why weekday, not month.** *(P2.6 shipped a month-conditioned baseline; **P2.18 replaced it
with a weekday-conditioned one**. This is the rewritten justification, not a patch of the
original: the original argued the opposite case, and a reader needs the decision that holds
rather than the one it replaced. The measurements are facts about the corpus and are unchanged;
what changed is which of them the decision rests on.)*

**What this feature is for.** `arrivals_z_*` answers "busier than usual for this weekday and
time" (§5.2). That is not the same objective as predicting a day's arrival count, and the two
disagree here — see the validation figures below. The baseline's job is to define *usual* for
the day the policy is in, so that a deviation from it is something the policy can act on.

**Month is a level; weekday is a shape.** Month explains **56%** of the variance in daily
request totals and weekday **0.2%** — Tue, Wed and Thu average **463.4, 468.8 and 465.6** over
the 101 training days, within 5.4 requests of each other against a between-day SD of 50–64. But
the level is already in the observation, unlabelled and twice over: `arrivals_30` and
`arrivals_60` are the raw observed counts, so a busy day reads as busy with no calendar term at
all. What the raw counts cannot say is whether 38 arrivals in the last half hour is a lot, and
that depends on the weekday: in the window ending 15:24 the weekday means are Tue **20.63**,
Wed **38.79** and Thu **23.21** — an 18-arrival spread, and the largest systematic structure
anywhere on the grid.

**A month-conditioned baseline is itself a month code.** Each month carries its own expected
curve, so `arrivals_expected_30/60` encodes the month in two continuous features whatever the
request block does. Dropping the `month_*` one-hot — P2.19 — would therefore **not** have
removed month from the observation while the baseline stayed month-conditioned: it would have
left a month code the policy could still read and the spec no longer named. That is the argument
this change turns on.

**What the re-centring buys, measured.** `sd(t, W)` becomes the spread of `c_d(t, W)` about each
day's **own weekday** curve, pooled over all 101 days, so it stops carrying the weekday spread
as if it were noise. At t = 55440 (15:24) it falls from **10.148 to 7.620** at `W = 30` — the
month table's own maximum, at the minute where the Tue/Wed/Thu spread is widest — so a genuinely
unusual Wednesday afternoon registers instead of being divided by a spread that was mostly
Tuesday-against-Wednesday. Over the whole grid the sd *rises*, 4.750 → 5.198 at `W = 30` and
7.042 → 8.158 at `W = 60`, which is the same fact from the other side: 3 parameters against 10
leave more unexplained on average, and the average is not where this feature does its work. The
peak falls on both windows (10.148 → 9.192, 13.616 → 12.796), and the minutes with `sd < 1.0`
drop from 6 to 2 and from 5 to 2 — one of the survivors being the structural zero at t = 25200,
where the trailing window lies entirely before the day and the SD floor is what covers it.

**The bias removed, and the one accepted in its place.** Month-only mis-predicted the afternoon
peak by weekday: in the window ending 15:30, Wednesdays read **+1.07 SD**, Tuesdays −0.58 and
Thursdays −0.45 — reliably, for about an hour of every day. That is gone by construction. In
exchange the new table carries a standing month bias: averaged over the grid at `W = 30`,
October reads **+0.69 SD** and August **−0.35**, the ten months spanning 1.03 SD (Oct +0.69,
Jun +0.25, Sep +0.14, May +0.09, Mar −0.09, Jul −0.15, Jan −0.23, Apr −0.24, Feb −0.25,
Aug −0.35). That is §2.9's post-24-Sep level shift, now spread across all three weekday curves
rather than concentrated in two month curves — which is also why September's 7-before /
3-after blend stops being a special case. **The trade is explicit: a standing offset for whole
months, against an hour-a-day offset on every day.** It is taken because the second is a
within-day pattern this feature exists to describe, and the first is a level the raw arrival
counts already carry.

**A known limitation: the Wednesday peak is a school-year pattern, and a weekday table cannot
know that.** The afternoon peak the trade above rests on is not a property of Wednesdays as such.
Kept arrivals in `[53640, 55440)` — the `W = 30` window ending 15:24 — average **44.40** on the
25 non-summer training Wednesdays against **21.25** on the 8 from 2024-06-05 to 2024-08-14. The
other two weekdays barely move across the same split: Tuesdays **20.78** against **20.12** (27
days against 8), Thursdays **24.04** against **20.14** (26 against 7). Among non-summer
Wednesdays only 2024-02-21 reads low — **22**, tied for fifth-lowest of the 33 with the summer
Wednesday 2024-08-14 — and Wednesday daily totals hardly change at all, **475.8** against
**446.8**, so what the summer removes is a shape in the afternoon rather than a day's worth of
demand.

**The consequence, measured.** One mean per weekday has to average the two regimes: the table
expects **38.79** at t = 55440 with sd **7.62**, so a routine summer Wednesday afternoon reads
`arrivals_z_30` of about **−2.3** with nothing unusual happening — the eight summer Wednesdays
average **−2.30**, spanning −1.28 to −3.38. Validation day 2024-07-31, a Wednesday, has **15**
arrivals in that window, `z ≈ −3.1`. The policy is told the afternoon is very quiet for a
Wednesday when it is an ordinary July afternoon, for about an hour of every summer Wednesday.

**Recorded, not proposed.** §10 still holds: the conditioning is settled and is not open to
variants. A school-in-session term would change the baseline's conditioning, and that is Ritun's
decision, not an open option.

**Prediction accuracy goes the other way, and is recorded rather than optimised.** Out of sample
on the 12 validation days, with all three baselines fitted on `corpus/` alone — rms residual
over every day-minute: one pooled curve **5.731**, weekday **5.698**, month **5.294** at
`W = 30`; **9.015 / 9.003 / 7.922** at `W = 60`. **Month predicts better on both windows**, and
weekday barely improves on no conditioning at all, which is what month explaining the level and
the validation days inheriting it looks like. Recorded because it is true and a later reader
will measure it; not the criterion, for the reason the first paragraph gives.

*All figures here were re-measured in P2.18 over `corpus/` and `corpus_val/` only —
`corpus_eval/`'s 14 test days were not read, in code or by hand. (P2.6 had already re-measured
the nine figures carried from drafting, five of which were a little off because they predate the
October days landing in the corpus, `6eeb05e`.) The known-limitation paragraphs were measured in
P2.19, on the same two directories and under the same rule.*

**Manifest:** `files` — every training file, sorted by filename, with the SHA-256 of its bytes;
`corpus_hash`; `baseline_hash`; the month vocabulary (Jan–Oct); the weekday vocabulary
(Tue, Wed, Thu); `start_time`, `end_time`, the windows, and the SD floor. *(`month_vocab` left
the manifest in P2.19 with the one-hot that read it; `--check` now refuses a manifest carrying
it, since P2.19 moved neither hash and the key is the only difference.)* `corpus_hash` is the
SHA-256 of the UTF-8 text made of one line per entry of `files`, in order, each line
`<filename>:<SHA-256 of the file's bytes>`, joined with `\n`. It covers contents as well as
names, so an edited file is caught too, and the per-file list lets the env say which files
differ. The env-side check that uses it is
added in P2.9, the first item that reads the manifest (trap 16).

**The manifest is what ties the two artifacts together.** A baseline is only meaningful for the
corpus it was computed over, so the manifest also records `baseline_hash` beside `corpus_hash`,
and the builder writes **both artifacts or neither**. The hash is over the baseline's **parsed
rows**, not its bytes, so a line-ending difference on another machine cannot fail it — and it is
in the manifest rather than inside `arrival_baseline.csv` precisely so that file stays a plain
table a bare `pd.read_csv` can read; a metadata or comment line there would break every reader.
`--check` on the builder re-verifies the pair, comparing parsed content throughout.

**How Ritun verifies:** for 3 random training days and 3 random minutes, `c_d` recomputed by
hand from the CSV matches — **pick them from `corpus/`, since obvious-looking dates like
2024-05-15 are evaluation days**; `mean(wd, t, 30)` per weekday puts Wednesday well above the
other two across the 15:00–16:00 band (20.63 / 38.79 / 23.21 at 15:24); the manifest hash
matches the directory. *(Through P2.17 the second check was `mean(m, t, 30)` per month putting
October above the rest — a real property of the data, and still true of the counts, but no
longer of the committed table, which holds no month rows.)*

**Commit:** `RL-GYM: add month-conditioned arrival baseline and corpus manifest`

---

### P2.7 — `RollingStatsTracker`

**Files:** `src/rl_gym/rolling_stats.py` (new), `src/rl_gym/reward.py` (shared classifier),
`src/rl_gym/fleetctrl_rl.py` (arrival hook), `src/rl_gym/sim_env_rl.py` (tracker clock),
`src/rl_gym/gym_env.py` (wiring and the exit fan-out),
`tests/test_rl_gym_rolling_stats.py` (new)

Events:
- **arrival** — rid, `rq_time`, origin cell — at the single entry point every loaded request
  passes through, including origin = destination, reservation and no-candidate requests.
  *(VERIFIED in P2.7: it is `build_assignment_context`. `step_generator` calls it
  unconditionally for every `(rid, rq_obj)` before any branch — `sim_env_rl.py` ~90 — so it
  fires for the internally-resolved cases too, and §2.2's always-empty
  `get_undecided_travelers` means exactly once per request.)* **The hook therefore lives in
  `fleetctrl_rl.py`**, immediately after the `PlanRequest` is stored and *before* the
  `o_pos == d_pos` early return: the prq carrying the origin node does not exist at the call
  site, and hooking the operator covers the gym generator and `user_request`'s greedy fallback
  alike. It is a **no-op when no tracker is attached**, which is the path P1.3, P1.4 and the
  P1.10 gate all run.
- **decline** and **post-match cancellation** — from the same exit callback as `RewardTracker`,
  keyed to the rider's origin cell, timed when they fire. **One classification per exit, not two
  agreeing ones** (trap 13): the §6.4 ladder is a module-level `classify_exit` in `reward.py`,
  `RewardTracker.on_exit` **returns** the outcome it computed, and the env's exit fan-out hands
  that single string to the statistics tracker — so the two cannot label an exit differently
  even in principle. `on_exit` returns **`None`** for a repeated exit on an already-handled rid
  and the fan-out skips it, which is what keeps the statistics idempotent per rid without a
  second bookkeeping set.
  The exit callback receives only `(rid, rq)`, so the tracker keeps a clock:
  `step_generator` sets it to `sim_time` at the start of every step. A decline is therefore
  timed at its arrival step, and a post-match cancellation at the step its diffusion check
  fires. The clock is **stale during the end-of-day finalisation**, after the step loop, and
  harmlessly: only these two kinds read it and neither fires there, pickups carry their own
  `pu_time`, and the windowed queries are read only at decision epochs inside the loop.
- **pickup** — from the boarding callback; stores pickup time and realized minus quoted wait,
  last-write-wins per rid (§6.4) — the entry is **replaced, not appended**, so a repeat
  `record_boarding` leaves one sample priced at the final `pu_time`. Quoted wait from the
  operator side (§5.2); nothing from the diffusion model. *(VERIFIED in P2.7:
  `prq.offer.offered_waiting_time`, set once by `_create_user_offer` as `pu_time - prq.rq_time`
  — already relative to `rq_time`, so it subtracts directly from the realized wait — and **not
  overwritten after acceptance**: `_create_user_offer` runs once per request in this scenario
  and nothing re-offers. A rejected request carries a `Rejection` whose `offered_waiting_time`
  is `None`.)*

Queries, all over `[t − W, t)`: counts for a zone set, fleet-wide counts, and the mean wait gap
(`None` when empty; the observer writes 0.0). Per-kind deques, pruned beyond 60 minutes, and
pickups keyed per rid; zone counts scan rather than maintaining per-zone indices. **The busiest
(month, minute) in P2.6's baseline averages 73.7 arrivals in a 60-minute window and reaches
about 115 at +3 SD; with declines, cancellations and pickups on top such a window holds roughly
200 events fleet-wide** — a few hundred entries scanned a handful of times per decision, which
is far cheaper than indexing them. The tracker is rebuilt with the simulation at every reset
(§10); P2.5's `ZoneTable` is static data and is built once and shared.

**How Ritun verifies**, on a greedy reference-day run:
- end-of-day totals match P1.10: 445 arrivals, 118 declines, 28 cancellations, 288 distinct
  pickups;
- at 20 random decision times, every windowed count and the wait-gap mean equal an independent
  recomputation from `1_user-stats.csv`. VERIFY which columns carry each event's time. Found in
  review: declines leave `decision_time` empty (all 118 on the reference day) and fire in their
  arrival step, so their time is `rq_time`; post-match cancellations fire at `decision_time`
  (`leave_system_time`, set to the step time), while `diffusion_decision_time` is model-internal
  and differs in 4 of the 28; pickups are at `pickup_time`; the quoted wait is `t_wait` in
  `offers`. Draw the 20 times from outside [33032.9, 33230): rid 50's first boarding falls there
  and is later overwritten (§6.4), so `1_user-stats.csv` cannot reproduce a window containing
  it. *(All confirmed in P2.7. One more, for whoever writes the recomputation: the `start`
  column is a **position string** like `1169;-1;-1`, not a bare node index, so the origin node
  for the zone lookup is the part before the first `;`.)*
- online fleet-wide arrival counts at every decision equal P2.6's definition recomputed from the
  demand file;
- the P1.10 gate, byte for byte.

**Commit:** `RL-GYM: add rolling statistics tracker`

---

### P2.8 — Observation layout map; greedy by name

**Files:** `src/rl_gym/observers.py`, `src/rl_gym/gym_env.py`, `src/rl_gym/policies.py`,
`src/rl_gym/spaces.py` (docstring), `src/rl_gym/tools/corpus_sweep.py` and
`src/rl_gym/tools/reward_trace.py` (both drivers call `greedy_action`),
`tests/test_rl_gym.py`, `tests/test_rl_gym_observers.py`,
`tests/test_rl_gym_rolling_stats.py` (it drives greedy too). *(The last two tool/test files
were added to this line in P2.8: `reward_trace.py` arrived in P2.0b and
`test_rl_gym_rolling_stats.py` in P2.7, both after this item was first written, and the
signature change does not compile without them.)*

No feature changes in this item — the vector stays identical to Phase 1.

- Each observer declares its features statically: `feature_spec()` returns an ordered list of
  `(name, length)`, fixed at construction, and `output_length` is **derived from it** rather
  than written out separately, so the two cannot disagree. The env publishes
  `observation_layout` — an ordered mapping from feature name to slice — built from those specs
  at construction by `observers.build_observation_layout`. The observers'
  dicts exist only after `observe()` runs, so they cannot be the source. A test asserts that
  every `observe()` returns exactly the declared names, in the declared order and lengths —
  and `observe_vector` raises on a disagreement rather than leaving it to the test.
  **A duplicate feature name raises**: P2.9's request block and P2.10's candidate block both add
  features, and a collision would leave one unreachable by name while the vector still had
  exactly the right length.
- `greedy_action(obs, mask, layout)` finds `delta_cfv` by name, takes `K` from that slice's
  width, and keeps the `is_valid` restriction (P1.10). The hardcoded `(3K + 4,)` shape check
  goes — the layout's slices are the contract now, not the total length, which is what lets
  P2.9–P2.11 widen the vector without touching any consumer.
- **It also reads `is_valid` by name and raises unless it equals the mask exactly.** That
  enforces trap 12 on **every gate run** rather than only in unit tests, and it **refuses a
  `VecNormalize`'d observation** (P2.12). The second is the dangerous one: after normalization
  each `delta_cfv` slot is scaled by its *own* running mean and variance, so an argmin across
  slots compares z-scores drawn from different distributions instead of costs — plausible
  actions that are quietly not greedy, which no byte gate would catch. A normalized `is_valid`
  cannot be exactly 0/1, so the check catches it. **Drive greedy with the raw env observation,
  never a normalized one.**
- Fix two stale docstrings: `spaces.py`'s "k-th cheapest candidate" becomes "k-th candidate in
  ascending `delta_cfv` order" (D3); `observers.py`'s padding rationale is replaced by §5.1's
  (`VecNormalize` is the whole reason).

**How Ritun verifies:** the P1.10 gate, byte for byte; the layout's slices tile
`[0, obs_len)` with no gap or overlap; `check_env` through `MaskRespectingShim` passes with
`base_seed` absent and set.

**Commit:** `RL-GYM: add observation layout map; greedy selects by feature name`

---

### P2.9 — Request block

**Files:** `src/rl_gym/observers.py` (`RequestObserver`, `NodeCoordinates`),
`src/rl_gym/corpus.py` (new), `src/rl_gym/day_rotation.py`,
`src/rl_gym/offline/build_arrival_baseline.py`, `src/rl_gym/gym_env.py`,
`tests/test_rl_gym_observers.py`, `tests/test_rl_gym_env.py` (it asserts the observation shape)

**`src/rl_gym/corpus.py` holds the single definition of "a training day" and of
`corpus_hash`.** `offline/` may import from `src/rl_gym/`, never the reverse, so the runtime
check could not have reached P2.6's builder — and reimplementing the hash in the runtime path is
exactly the drift the manifest exists to prevent. `day_rotation.training_days` and the builder
both delegate to it, so **D10's rotation, P2.6's manifest and P2.9's check cannot disagree about
what the corpus is**; three separate `*.csv` listings is how they would. *(Added in P2.9, with
the two extra files; verified that the refactor leaves `corpus_hash` and `baseline_hash`
byte-identical and `--check` passing.)*

Per §5.2's request block. Node lat/lon and the bbox are loaded once at env construction from
`nodes.csv` (§2.10); vocabularies from P2.6's manifest; zone counts from P2.7 through P2.5's
zone sets.

**The bbox is the min/max of `nodes.csv`'s own `lat`/`lon` columns, never
`return_network_bounding_box()`.** Measured in P2.9: that helper reprojects the corners of the
UTM *rectangle*, and because the grid is turned about 0.5–0.7° from true north (P2.1) those
corners fall **inside** the node latitude hull — scaling by them puts **13 of the 4,084 nodes
outside [−1, 1]**, reaching −1.0106 and +1.0222. The node hull puts the extremes exactly at ±1.
A test asserts all 4,084 nodes land inside the box and that the extremes hit ±1, so a switch to
the helper fails rather than drifting.

**Two per-episode dependencies are injected, not discovered.** The rolling-stats tracker is
rebuilt every reset (§10) while observers are built once, and the episode's weekday and month
come from the demand filename (P2.3), so the env calls `set_stats_tracker` and
`set_episode_day` in `reset()`. `set_episode_day` validates against the manifest vocabularies
and **raises there** — at reset, not at the first decision — so a misconfigured episode fails
before it runs rather than 40 seconds in. `None`, which P2.3's `parse_day_stem` returns for a
non-ISO demand filename, is what that check mostly catches. `observe` raises if either
dependency is missing. *(Since P2.19 `set_episode_day` takes the **weekday alone** and validates
only that: the month one-hot it also fed is gone, so an unknown month is no longer a reason to
refuse an episode.)*

This item also adds the corpus check (trap 16): at construction the env loads P2.6's manifest,
recomputes `corpus_hash` over the files in the corpus directory exactly as P2.6 defines it, and
on a mismatch raises, naming the files that are missing, extra or changed (from the manifest's
per-file list). The corpus directory comes from a new config key, `corpus_dir`, defaulting to
`data/demand/example_demand/matched/example_network/corpus`, so a test can point it at a
temporary copy. Like every other corpus reader it enumerates days by `*.csv` only (§2.9).

**The check runs unconditionally, so from this item on the P1.10 gate depends on corpus
integrity.** The gate runs the reference path out of `thursday/` and never reads a corpus day,
but the request block's vocabularies come from the manifest, so a corpus edit now breaks the
byte gate. That is the intended coupling (trap 16); the raise names the files that are missing,
extra or changed, states that anything trained against the baseline is invalid, and gives the
rebuild command, so the message explains itself rather than looking like an unrelated failure.

**How Ritun verifies:** the P1.10 gate, byte for byte, with the block present; for 10 decisions,
every feature matches a hand computation — coordinates from `nodes.csv`, one-hots from the
filename, zone counts from P2.7's recomputation; observation length +24 (**+14 since P2.19**, which
removed this block's `month` one-hot); and with `corpus_dir`
pointed at a temporary copy of `corpus/`, removing one file makes construction raise and name
it, and editing one file does the same. **Also: dropping a stray `.DS_Store` into that copy must
leave construction working** — §2.9's `*.csv`-only rule, which is otherwise the kind of thing
that passes every test here and then fails on Ritun's machine the first time Finder opens the
directory.

**Commit:** `RL-GYM: add Phase 2 request observation block`

---

### P2.10 — Candidate block

**Files:** `src/rl_gym/observers.py` (`CandidateObserver`), `src/rl_gym/gym_env.py` (config
keys `wait_normalizer_s`, `position_encoding`), `tests/test_rl_gym_observers.py`,
`tests/test_rl_gym_env.py` (it asserts the observation shape)

Per §5.2's candidate block: features 4–12 appended after the three Phase 1 features. One
re-timed pre-insertion copy per candidate vehicle per decision, shared by features 9 and 12 —
and **skipped entirely when the vehicle has no pending rider**, which is what features 9, 10 and
12 are 0.0 for anyway (§5.2); 168 of 436 decisions re-time anything at all on the reference day.
The routing cache is restored after every observation, per §5.2 (b).

Observation length 52 → **124** at `K = 8`: 96 candidate + 24 request + 4 global. *(The request
block is **14** since P2.19; see §5.2 for today's table.)*

The quoted pickup used by features 9 and 10 comes from the **one** definition
`observers.quoted_pickup_time`, built on the same `prq.offer` lookup that
`gym_env._make_quoted_wait_fn` hands P2.7's statistics tracker — which now delegates to it.
A second copy of that lookup would be the drift trap 13 rules out for the exit classifier, in a
quantity feeding both the statistics and the observation.

**How Ritun verifies:**
- **the P1.10 gate, byte for byte — the critical check for this item**, since it re-times plan
  copies and queries the router (trap 14). Tests also assert that `veh_plans[vid]` — stops,
  `pax_info`, utility — is unchanged across an observation, apart from §5.2's exception (a), and
  that `routing_engine.travel_time_infos` holds the same keys before and after one;
- with `wait_normalizer_s` absent, `offered_wait` is bit-identical to Phase 1's;
- for 10 decisions where some candidate has two or more pending riders, features 9–12 match a
  hand computation. **Such a candidate does not exist on the reference day** — the maximum there
  is one pending rider, over 1,982 candidate slots (§5.2) — so this runs on a **busier day**;
  P2.10 used **2024-10-09**, which has 23 such slots. The reference day additionally
  gets 10 decisions at one pending rider, which exercises everything but the aggregation;
- `directionality` matches `filter_directionality`'s formula on constructed cases, including an
  idle vehicle (0) and a vehicle whose route ends at its own position (0);
- a distribution table over the reference day for features 6–12 (min, median, p95, max, share
  exactly zero). `lateness_pre` is ≤ 0 on 96.2% of slots, but that is mostly the 91.9% that are
  exactly 0 (no pending rider); **among the 160 non-zero slots it is 53% negative and 47%
  positive**, so §5.2's "picked up ahead of the quote will be common" holds much more weakly than
  the 300 s-against-56 s stop-duration gap suggests. Reported, not acted on;
- throughput. **Measure it as an interleaved A/B in one process, not as a figure compared against
  11.47 from an earlier session.** P1.10's 11.47 is not reproducible on a loaded machine: during
  P2.10 the *pre-P2.10* observation measured 11.40 steps/s early in the session and 9.66 two
  hours later on the same code, so an absolute before/after comparison measures the machine.
  Running both candidate blocks alternately in one process gives P2.10's own cost as **0.8%**
  (9.66 → 9.57 steps/s), which agrees with the profiler: the whole observation is 0.16 s of a
  40 s episode, 0.4%, of which the candidate block is 0.13 s (0.30 ms per decision), the cache
  snapshot 38 µs per decision and its 6,946 routing calls 1.2 µs each. `reset()` is unchanged at
  a median 0.50 s warm, 1.21 s cold, against §10's ~0.46 s.

**Commit:** `RL-GYM: add Phase 2 candidate observation block`

---

### P2.11 — Global block

**Files:** `src/rl_gym/observers.py` (`GlobalStateObserver`, `ArrivalBaseline`,
`ActiveFleetSchedule`), `src/rl_gym/gym_env.py`, `src/rl_gym/corpus.py`,
`src/rl_gym/offline/build_arrival_baseline.py`, `tests/test_rl_gym_observers.py`,
`tests/test_rl_gym_env.py` (it asserts the observation shape)

Per §5.2's global block: rolling counts and the wait gap from P2.7, the anomaly from P2.6's
baseline, `active_*` from `op_act_fs_file` read as §5.2 describes. Observation length 124 →
**139** at `K = 8`, which completes §5.2's table. *(139 is this item's figure and P2.11 through
P2.18's; §5.2's table reads **129** today, P2.19 having dropped the request block's 10-wide
`month` one-hot. Every 139 in this item and in its verification below is the length that held
when it ran.)*

**The last two files are there for the `baseline_hash` guard** (§5.2). `baseline_hash`,
`canonical_baseline_text`, `read_baseline`, `BASELINE_COLUMNS` and `FLOAT_FMT` move from
`offline/build_arrival_baseline.py` into `corpus.py`, because `src/rl_gym/` may not import from
`offline/` and a second implementation of the hash in the runtime path is the drift the manifest
exists to prevent — the same move, for the same reason, that P2.9 made for `corpus_hash`. The
builder imports them back. *(Done in P2.11: both committed hashes unchanged and `--check` still
passing, proved below.)*

**How Ritun verifies:** the P1.10 gate, byte for byte; for 10 decisions, every feature matches a
hand computation; across the reference day `active_now` × 12 steps 8 → 11 at 08:00, 11 → 12 at
10:00 and 12 → 11 at 17:00, with `active_30` and `active_60` leading by 30 and 60 min; total
observation length 139 at `K = 8`. Plus, for the guards: an edited baseline makes construction
raise and names `baseline_hash`; a window or scenario window outside the baseline's grid raises
at construction; an unknown weekday raises at `reset()` (an unknown *month* through P2.17,
which P2.18 replaced); and after the `corpus.py` move the
committed `corpus_hash` and `baseline_hash` are unchanged and
`build_arrival_baseline --check` still passes.

**Commit:** `RL-GYM: add Phase 2 global observation block`

---

### P2.12 — `VecNormalize` and the full-observation check

**Files:** `train_sdpdp.py`, `src/rl_gym/gym_env.py`, `tests/test_rl_gym_env.py`,
`tests/test_rl_gym_train.py` (new)

- Wrap the `SubprocVecEnv` in `VecNormalize` per §5.3, `gamma` taken from the same config value
  as PPO's.
- Save/load helpers: the statistics beside each checkpoint; the evaluation loader sets
  `training = False` and `norm_reward = False`. *(As implemented this was one shared
  `vecnormalize.pkl` per folder, not one file per checkpoint — P2.16 corrects it and records
  what it cost.)*
- The env raises `ValueError` on any non-finite observation value, at reset and at step.

**`tests/test_rl_gym_train.py` is the only test module that imports `torch` /
`stable_baselines3` / `sb3_contrib`, and the only one that spawns `SubprocVecEnv` workers.**
Ritun's decision in P2.12, and P2.13 extends the same file: §8a's OpenMP import-order
constraint is a `torch` problem, so confining it to one file keeps it out of
`tests/test_rl_gym_env.py` and the rest of the suite. That module must call
`mp.set_forkserver_preload(["numpy"])` before building a venv — see §8a, which P2.12 extended
with the measurement.

**How Ritun verifies:** `check_env` through `MaskRespectingShim` on the full observation, with
`base_seed` absent and set; a save → load round trip reproduces identical normalised observations
for a fixed input; the P1.10 gate, byte for byte (`VecNormalize` sits outside the env, and the
gate runs the unwrapped env). Plus the two checks Ritun added, both on a real wrapped venv:
`get_action_masks` on the wrapped env equals what the unwrapped envs report, element for
element; and the **normalised** observation is refused by `greedy_action`'s `is_valid` guard
while the raw one from the same wrapper still passes.

**What the gate does and does not prove here.** It drives the unwrapped env, so it cannot say
anything about `VecNormalize`; what it proves is that the non-finite guard — new code in the
env's hot path — changes nothing. The wrapper rests on the mask and round-trip tests instead.

**Commit:** `RL-GYM: add VecNormalize wiring and non-finite observation guard`

---

### P2.13 — Training script

**Files:** `train_sdpdp.py`, `src/rl_gym/callbacks.py` (new), `tests/test_rl_gym_train.py`
(created in P2.12), `tests/test_rl_gym_env.py` (the reserved-key regression test below),
`src/rl_gym/sim_env_rl.py` and `src/rl_gym/gym_env.py` (the `tail_seconds` field below)

**`info["episode"]` is reserved by SB3 and the env must not use it** *(found in P2.13, on the
first real `MaskablePPO.learn`)*. `BaseAlgorithm._update_info_buffer` treats `info["episode"]`
as the `Monitor` wrapper's statistics dict and extends `ep_info_buffer` with it; `dump_logs`
then calls `len(self.ep_info_buffer[0])` and raises `TypeError: object of type 'int' has no
len()` on an integer counter. Nothing earlier caught it because only PPO reads that buffer —
the gates, `check_env` and every observation item drive the env directly. The counter is
`info["episode_index"]`; it stays `episode` inside `episode_summary()`, which is ours and which
SB3 never inspects. A regression test in `tests/test_rl_gym_env.py` asserts the key's absence.

**The forkserver preload belongs to the venv builders, not the caller.**
`train_sdpdp.prepare_multiprocessing()` is called from `build_venv` and `build_eval_venv`, so
the training env, the evaluation env and P2.14's harness all inherit §8a's ordering without a
caller remembering. P2.12's module-level call in `tests/test_rl_gym_train.py` came out, which
makes that module's venvs the end-to-end proof; a test pins the preload list itself.

**`--verify-run` is the item's verification, committed and re-runnable**, not a scratchpad
script: `python train_sdpdp.py --verify-run --workers 2` trains for real and prints a
`PASS`/`FAIL` line per check, exiting non-zero if any failed. Measured: **24/24 in 8.3 min**.
A training run deliberately stays out of the default test suite; the pieces that can be checked
without PPO — the pair partitioning, the callbacks' arithmetic, the seeding, the config
guards — are unit tests in `tests/test_rl_gym_train.py`.

- `MaskablePPO` (`sb3-contrib`), `MlpPolicy`, `SubprocVecEnv` (D8), `VecNormalize` (P2.12),
  training days by D10 rotation (`day_dir = "corpus"`), `base_seed` required (the D7 guard
  stays). **Do not pass `seed=` to `MaskablePPO`.** In SB3 2.9.0 that calls `VecEnv.seed`, which
  hands worker `i` the seed `base_seed + i` at its next reset; the env would then seed its
  generator from that number and never use D7's `SeedSequence([base_seed, env_id])`, silently
  bypassing D7. Instead, before building the model, call
  `stable_baselines3.common.utils.set_random_seed(s)` in the parent process with
  `s = int(np.random.SeedSequence([base_seed, 2020]).generate_state(1)[0])`, so network
  initialisation and action sampling are reproducible too; reward weights from config (§6.1) — **all eight must be given
  explicitly, and the script raises if any is missing** rather than falling back to defaults;
  `skip_output = True`.
- Hyperparameters are config keys with these defaults: `gamma = 0.999` (§6.5),
  `gae_lambda = 0.95`, `learning_rate = 3e-4`, `n_steps = 1024` per env, `batch_size = 256`,
  `n_epochs = 10`, `clip_range = 0.2`, `ent_coef = 0.0`, `net_arch = [256, 256]`.
- `MaskableEvalCallback` on a separate evaluation `SubprocVecEnv` (D8) over **`corpus_val`** in
  `eval_pairs` mode (P2.3), sharing the training `VecNormalize` statistics (synced,
  `training = False`). The pairs are a config list (P2.15 takes them from P2.14's seed file).

  *(`corpus_eval` until P2.17, which split the held-out days: a training-time callback reading
  the test half would make those 14 days a selection criterion, which is the one thing holding
  them back is for. `build_eval_venv`'s default is the only control `train()` has over this
  directory, so that default is the guard; `train()` additionally refuses any `eval_pairs` day
  that is not a validation day, **before either venv is built**, so the default and the pairs
  cannot disagree and a refusal orphans no workers.)*
  Each evaluation must run every pair exactly once: VERIFY how SB3 spreads `n_eval_episodes`
  across the evaluation envs, split the pairs to match, and log the (day, seed) of every
  evaluation episode. Its size and frequency are config keys and small by default.

  *(VERIFIED in P2.13:
  `episode_count_targets = [(n_eval_episodes + i) // n_envs for i in range(n_envs)]`, summing
  to `n_eval_episodes`, with the **later** workers taking the remainder. So the pairs are
  **partitioned** by those counts, one slice per worker — handed the whole list, worker `i`
  would run only its first `(E + i) // n_envs` pairs and never reach the rest.*

  ***And the split has to survive more than one evaluation.** `evaluate_policy` stops only when
  every worker has hit its target, so a faster worker can complete an extra episode that is
  discarded — and that episode still advances its `eval_pairs` rotation, so the next evaluation
  starts at a different offset. Per-worker slices make that safe: `L` consecutive positions of
  a cycle of length `L` cover every element exactly once whatever the offset, so the order
  rotates between evaluations and the set does not. Measured in the verification run: three
  evaluations, each covering all four pairs, the second in the rotated order
  `[03-19, 08-13, 01-11, 06-20]` — the shift is real and coverage held.*

  ***On the statistics**: `MaskableEvalCallback._on_step` calls
  `sync_envs_normalization(training_env, eval_env)`, which deep-copies `obs_rms` and `ret_rms`
  **only**. It does not set `training` or `norm_reward`, so those must be False on the
  evaluation env from construction (P2.12's `build_venv(..., training=False)`), and
  `PairLoggingMaskableEvalCallback` asserts they still are after each evaluation. It also
  asserts the eval env is wrapped the same way, so an unwrapped one fails loudly.)*
- TensorBoard, per episode: reward; the `episode_summary()` counts (pickups, declines,
  cancellations, no-shows, rejections, no-candidates, and `unclassified`, which must stay 0);
  day and seed; steps per second. Aggregated: the day-visit histogram (D10) and the
  candidate-list length distribution. Two more that must be logged:
  - **Slot-selection frequency** — how often the policy picks each slot `0..K`. Frequent
    selection of slot `K − 1` means `K` is binding: the truncation is cutting off candidates
    the policy wants, and `K` would need raising. Read it together with the candidate-list
    lengths from P1.10 and P2.4 (D3).
  - **The per-episode horizon margin and the tail duration**, from
    `episode_summary()["horizon_margin"]` (P2.0b) and `episode_summary()["tail_seconds"]`,
    which this item adds. **A negative margin is the normal case, not a warning**: under greedy
    it is negative on 79 of the 127 kept days, median −234 s (P2.4). What §6.4's branch 7 turns
    on is the **tail against its 14,400 s cap**, so that is the number to watch; greedy's
    longest tail anywhere in the corpus is 1,950 s, 13.5% of the cap.
    **`tail_seconds` is logged rather than derived from the margin**, because the derivation is
    only valid in one regime: `tail = ceil(−margin / 10) × 10 + 30` is exact on all 79
    negative-margin days and wrong on all 48 non-negative ones, where the tail is 0 s or 10 s
    against a predicted 30 s (P2.4). A quantity that is exact in one regime and wrong in
    another is precisely what gets misread later. The tail is measured in
    `RLImmediateDecisionsSimulation`, which owns the finalisation that runs
    `record_remaining_assignments`, and surfaced through `episode_summary()`.
    A trained policy can move this: accepting more marginal requests pushes dropoffs later and
    lengthens tails. **If a tail approaches the cap, branch 7 goes live and `w_horizon = 0.0`
    stops being a placeholder and becomes a real decision** — so this is watched from the first
    training run, not discovered afterwards.
- Checkpoints every N episodes with their `VecNormalize` statistics and run metadata, including
  every `base_seed` the run has used. *(As implemented, "their statistics" was a single file per
  folder that each checkpoint overwrote; P2.16 makes it one per checkpoint.)* Resuming from a checkpoint requires a `base_seed` that is
  not in that list, and the script raises otherwise: resuming with the same `base_seed` would
  restart D10's rotation and the episode-seed streams from the beginning, and replay sample paths
  already trained on. The rotation restarts at pass 0 of the new seed; the day-visit histogram
  shows the small imbalance that leaves.

**How Ritun verifies:** `python train_sdpdp.py --verify-run --workers 2`, which runs all of it
and prints a `PASS`/`FAIL` line per check: a 2-worker, ~8-episode run completes and TensorBoard
shows every listed scalar (read back with `EventAccumulator`, not eyeballed); a checkpoint
reloads and, with `deterministic = True` on a fixed (day, seed) — `day` plus `episode_seed`
(P2.3) — reproduces the same action sequence as before saving; each worker's first-episode
`random_seed` in `episode_summary()` is the one D7 derives from
`SeedSequence([base_seed, env_id])`, not `base_seed + env_id`; two runs with the same
`base_seed` produce identical first-update losses; the script raises when any reward weight is
missing, and when resuming with a `base_seed` already used; no orphaned workers after `close()`
(P1.11's check). Plus the P1.10 gate, byte for byte, since this item edits `gym_env.py` and
`sim_env_rl.py`.

**One trap inside that loss check**, worth keeping: `OnPolicyAlgorithm.learn` calls `dump_logs`
**before** `self.train()`, so an update's `train/*` keys are only written at the *following*
dump. A single-rollout run records `train/loss` and never writes it, which is what made the
first version of the check report "no train/loss recorded". It runs three rollouts.

**Commit:** `RL-GYM: add MaskablePPO training script and callbacks`

---

### P2.14 — Evaluation harness: stock greedy baseline and KPI table

**Files:** `src/rl_gym/evaluate.py` (new), `src/rl_gym/kpis.py` (new),
`src/rl_gym/gym_env.py` (episode-summary file), `docs/RL_GYM_EVAL_SEEDS.csv` (new),
`docs/baseline_op_stats.csv` (new), `tests/test_rl_gym_kpis.py` (new),
`tests/test_rl_gym.py` and `tests/test_rl_gym_env.py`. *(The last three were added to this
line in P2.14, on Ritun's decision: `2-0_op-stats.csv` joins the byte gate with its own
committed baseline, and the `rl_episode_summary.json` test sits with the other env tests since
it needs no `torch`.)*

**The RL result is meaningless without the greedy baseline on the same held-out days.**

- **Seeds.** `eval_seeds_per_day` (default 10) per evaluation day, drawn once with
  `np.random.default_rng(np.random.SeedSequence(eval_seed_root))`, `eval_seed_root = 20261009`,
  as integers in `[0, MAX_EPISODE_SEED]` (`MAX_EPISODE_SEED = 2,508,742`, defined in
  `gym_env.py`; P1.9), days in sorted order. They are written to `docs/RL_GYM_EVAL_SEEDS.csv`
  once, never regenerated, and reused for every policy ever evaluated. The comparison is
  **unpaired**: rider decline, the diffusion random term and stochastic travel time all draw from
  one global stream (§2.5, P1.9), so two policies on the same seed share a sample path only until
  their first different decision. The seed list buys reproducibility, not common random numbers.

  **The draw order is part of the artifact** (fixed in P2.14): one `integers` call for
  `len(days) × seeds_per_day` values, consumed **row-major** — day 0's ten, then day 1's ten.
  Per-day `rng.integers` calls from the same root give a different sequence, and because the
  file is never regenerated there would be no way to tell afterwards which had been used. A test
  pins it against a hand-written draw. The file is 26 × 10 = 260 rows of
  `day,seed_index,seed`; `seed_index` is what makes P2.15's "first 2 seeds of each day" a column
  filter rather than a positional convention.

  **The generator refuses to overwrite, with no `--force`.** `write_seed_file` checks for the
  file for the sake of a message that explains itself and then opens with mode `"x"`, so there
  is no window between the two and no way for a later refactor to leave only the check.
  `--check-seeds` re-derives in memory and compares, writing nothing, which is how
  reproducibility is confirmed without the write path ever being taken twice.
- **Greedy baseline (D9).** Stock FleetPy through `run_examples.run_single_simulation(
  scenario_parameters)` — the function `run_scenarios` calls once per row; `run_scenarios` itself
  takes only file paths and cannot accept overrides. Build `scenario_parameters` exactly as
  `run_scenarios` does for the reference scenario's active row (constant config plus row,
  `study_name`, `n_cpu_per_sim = 1`, and `evaluate`, `log_level` and `keep_old` as
  `run_scenarios` sets them), then override `day_dir_name` to the day's own half —
  `corpus_val` or `corpus_eval`, resolved from the day by `corpus.day_dir_for` since P2.17 —
  `rq_file = "<day>.csv"`, `random_seed = <seed>` and
  `scenario_name = f"greedy_{day}_s{seed}"`. The unique name is required: every run otherwise
  inherits the row's `example_depot_time_pool_irsonly_rs_42`, and `create_or_empty_dir` would
  wipe each run's output, and the reference run's (trap 1). Output on; one process per run.
  VERIFY that these overrides reach the simulation unchanged and that no scenario file is
  edited.

  *(Done in P2.14. `evaluate.guard_output_dir` enforces the unique name **before** construction,
  by name and by resolved path — a test drives both branches. The four `run_scenarios` settings
  are `n_cpu_per_sim = 1`, `evaluate = 1`, `log_level = "info"`, `keep_old = False`, matching
  `run_examples`' own call for this scenario, so the reference pair reproduces the run both
  baselines came from; the overrides land on an in-memory config object and no scenario file is
  touched. The operator and `sim_env` are additionally asserted to be the **stock**
  `PoolingIRSOnly` / `ImmediateDecisionsSimulation`, since a baseline that quietly ran the RL
  subclasses would make D9 compare the RL path with itself. `Pool(maxtasksperchild=1)` gives each
  run a fresh interpreter, which is what "one process per run" is for: `__init__` seeds the
  global RNG and reconfigures process-global logging.)*

  *(Changed in P2.20. `run_greedy_pair` no longer calls `run_examples.run_single_simulation`: it
  runs that function's two lines itself -- `load_simulation_environment(params)`, then `.run()`
  -- so P2.20's row counter can be attached to the simulation object between them, and checks
  the output against it afterwards. The function's `bugfix` branch, which wraps `run()` in a
  `try/except` that prints and carries on, is left out: **an exception in a greedy run now
  propagates** instead of being swallowed, which would have handed the half-written directory to
  the KPI table as if it were a finished run. That this is
  still stock FleetPy is proved by `evaluate --verify`, whose stock run of the reference pair
  must reproduce both committed baselines byte for byte. `Pool(maxtasksperchild=1)` stays.)*

  **Where the output goes, and git:** `studies/<study>/results/<scenario_name>/` for both
  policies. `.gitignore` line 1 is already `studies/example_study/results/` and nothing under it
  is tracked, so **no `.gitignore` entry is needed** — verified in P2.14 with
  `git check-ignore -v` and `git ls-files`. Sizing, since it is not free: the reference
  directory is about 1.2 MB, so a full 26-day × 10-seed sweep of both policies is roughly
  600 MB inside a OneDrive-synced folder. Ignored by git, but it will sync — which is why the
  CLI takes an explicit `--days` / `--seeds` pair list rather than defaulting to all 260.
  *(Superseded by P2.20. Syncing turned out to be the hazard, not the volume: OneDrive dropped
  rows from the files it was syncing (trap 17). The repository has left OneDrive, and every run
  is refused before it starts if its output would land in a cloud-synced folder. The explicit
  pair list stays, for the run time.)*
- **RL policy.** The env with `day_dir` the day's own half (P2.17), `day` and `episode_seed` (P2.3) set to
  the pair, `skip_output = False`, the checkpoint and its `VecNormalize` statistics
  (`training = False`), deterministic actions. Keep the log level at `warning` (the P1.11
  logging caveat). When output is on, the env also writes `rl_episode_summary.json` — the
  `episode_summary()` dict — into its output directory; this item adds that to `gym_env.py`.

  *(Three implementation facts from P2.14. **`episode_summary()` gained `scenario_name`**,
  because it was the only field missing to get from a summary back to the CSVs beside it, and
  the harness resolves `studies/<study>/results/<scenario_name>` from it; an absolute path there
  would not be portable. **The venv is built raw and then wrapped by `load_vecnormalize`**,
  rather than by `build_eval_venv`, so the statistics are the ones saved beside the checkpoint:
  a freshly constructed `VecNormalize` starts at `count = 1e-4, mean = 0, var = 1` (P2.12) and
  would feed the policy observations on a scale it never trained on. And `SubprocVecEnv` resets
  unconditionally on `done`, so **each worker leaves one stray output directory per invocation**
  — the abandoned auto-reset episode. Measured: it holds only `00_config.json`,
  `2_vehicle_types.csv` and `3-0_op-dyn_atts.csv`, and **no `1_user-stats.csv`**, so it cannot
  be read as a finished run; nothing globs for runs, the table is built from the explicit
  directories the harness returns. It is deliberately not deleted — identifying it would mean
  reconstructing P1.9's name by string surgery to then `rmtree` a results directory, which is
  the one thing trap 1 says not to write.)*

  *(Corrected in P2.20: **the abandoned directory can hold a partial `1_user-stats.csv`.** A
  worker that has finished its slice is still stepped -- `eval_pairs` wraps -- until the slowest
  worker finishes, so its abandoned episode runs and flushes rows at every time step until
  `close()`. The measurement above was of a single-pair run, where it was abandoned at once;
  P2.20's diagnosis of P2.19's ten-pair harness found partial files of 290 of 425, 310 of 413,
  271 of 445 and 179 of 485 rows. What keeps such a directory from being read as a finished run
  is now P2.20's record: the abandoned episode never reaches its end-of-episode check, so it has
  no `rl_output_rows.json`, and `kpi_row` refuses a directory without one.)*

  **The env-driven greedy driver is separate from both**, `evaluate.run_env_greedy_pair`: it
  exists to test D9's premise and is never the baseline (D9). It drives the **raw** env
  observation, never a normalised one — after `VecNormalize` each `delta_cfv` slot is scaled by
  its own running statistics, so an argmin across slots would compare z-scores from different
  distributions, and `greedy_action`'s `is_valid` check refuses such a vector outright (P2.8).
- **KPI script** reads only the output directory, identically for both policies:
  - served count;
  - mean wait (`pickup_time − rq_time`) over served;
  - mean in-vehicle detour ratio, `(dropoff_time − pickup_time) / direct_route_travel_time`, over
    served;
  - decline rate (declines / offers made);
  - post-match cancellation rate (cancellations / accepted offers);
  - no-show rate (no-shows / accepted offers);
  - operator rejections and no-candidate requests. Both leave `offers = "0:"` in
    `1_user-stats.csv`, so the output file alone cannot separate them: for env runs read the
    split from `rl_episode_summary.json`; for stock greedy, operator rejections are 0 by
    construction and every such row is a no-candidate request;
  - total fleet VKT = Σ `driven_distance` in `2-0_op-stats.csv` / 1000, as
    `evaluation/standard.py` computes `op_total_km`.

  Tabulated per day, per month and overall, as mean ± standard error over seeds.

  *(Three decisions from P2.14, all about keeping the two policies measured identically.*
  ***The outcome counts come from `reward.classify_exit`, not a second ladder**: `kpis._RowRequest`
  adapts a `1_user-stats.csv` row to the six attributes that function reads, so §6.4's order —
  `no_show` after `diffusion_cancelled` and gated on `pu_time is None`, no fallback to decline —
  is reused rather than copied (trap 13). **The no-offer split is cross-checked**: the summary's
  `operator_rejected + no_candidates` must equal the number of rows carrying `offers = "0:"`, or
  `kpi_row` raises — otherwise a plausible KPI table could be built from a summary and CSVs
  belonging to different runs. And **two files in the same directory are deliberately not read**:
  `3-0_op-dyn_atts.csv`, whose only two varying columns are CPU-time accumulators (below), and
  `standard_eval.csv`, which exists for stock greedy (`evaluate = 1`) and not for an env run
  (`evaluate = 0`) — reading it would give the two policies different treatment, the one thing
  this script exists to prevent. The standard error is `sd/√n` with `ddof = 1`, so a single seed
  prints the mean alone rather than `± 0.00`.)*

  *(Corrected in P2.20: **`standard_eval.csv` exists for env runs too.** Nothing in FleetPy reads
  the `evaluate` key -- `run_examples.py`, `gym_env.py` and `evaluate.py` each set it and nothing
  consults it -- and both `run()` and `run_generator()` call `evaluate()` whenever output is on.
  The env's `evaluate = 0` therefore changes nothing; it carries a comment saying so and is left
  in place. The decision not to read the file stands: it is FleetPy's own aggregate over the
  same CSVs, and reading figures out of it would give the KPI script a second definition of
  each. And since P2.20 the KPI script reads a fourth file first, `rl_output_rows.json`, and
  refuses a directory whose CSVs do not hold the rows recorded there -- see §8 P2.20.)*

**How Ritun verifies:** the P1.10 gate, byte for byte (this item edits `gym_env.py`); the greedy
baseline on (2024-06-20, seed 42) writes a `1_user-stats.csv` byte-identical to
`baseline_user_stats.csv`, and two baseline runs on different pairs leave both output
directories intact; the KPI script's counts on that run reconcile with
P1.10's `episode_summary()`; the env-driven greedy on the same pair gives an identical KPI row,
which is D9's premise.

**`python -m src.rl_gym.evaluate --verify` is that verification, committed and re-runnable**,
printing a `PASS`/`FAIL` line per check and exiting non-zero if any failed — the same
arrangement Ritun asked for in P2.13, and for the same reason: he re-runs every verification
himself (§0). Measured: **13/13**, about 3 minutes. It records the reference directory's
`1_user-stats.csv` **and** `2-0_op-stats.csv` md5 before and after every run it makes and fails
if either moved.

**D9's premise holds, and the one differing column is outside the KPI set.** Measured in P2.14
on (2024-06-20, 42) out of the held-out corpus (`corpus_eval/` then, `corpus_val/` since
P2.17, the same bytes either way): env-driven greedy and stock greedy agree on **every**
KPI and count — served 288, mean wait 588.70 s, detour ratio 1.3701, decline rate 0.2706,
cancellation rate 0.0881, no-show rate 0.0063, 0 rejections, 9 no-candidate requests, VKT
2568.96 km — and their `1_user-stats.csv` and `2-0_op-stats.csv` are byte-identical to the two
committed baselines. The only difference between a stock and an env-driven run anywhere in the
output directory is **two columns of `3-0_op-dyn_atts.csv`**: `user_requests` and
`dyn_fleetsizing_strategy`, i.e. `G_FCTRL_CT_RQU` and `G_FCTRL_CT_DFS` (`globals.py:679,684`).
Both are `perf_counter` durations, so they differ between *any* two runs of the same scenario,
and P1.3's build/commit split deliberately recomposed the first so that policy-inference time
stays out of fleet-control CPU time. **No KPI reads that file**, which is the resolution rather
than a caveat.

**Commit:** `RL-GYM: add evaluation harness and KPI table`

---

### P2.15 — Short test training (Phase 2 exit gate)

**Files:** `src/rl_gym/tools/phase2_run.py` (new), `src/rl_gym/callbacks.py`,
`train_sdpdp.py`, `tests/test_rl_gym_train.py`, `.gitignore`; report
`docs/RL_GYM_PHASE2_RESULTS.md`.

*(Corrected in P2.15, on Ritun's decision. This line said "no code", and the run cannot be
driven without any: `train_sdpdp.py`'s CLI reaches none of `n_steps`, `eval_freq`,
`n_eval_workers`, or the evaluation pairs **from P2.14's seed file** that P2.13's item text
requires — `--train` hardcodes `VERIFY_EVAL_PAIRS` and `eval_freq = 2048`, which on this budget
fires the callback twice and misses the sizing below. So the run goes through a driver, and a
committed one, because §0 has Ritun re-running every verification himself; it sits beside
`corpus_sweep.py` (P2.4) and `reward_trace.py` (P2.0b), the other committed drivers for
report-producing items. Three small changes come with it, each tied to a pass criterion:
`PairLoggingMaskableEvalCallback` also keeps every counted evaluation episode's
`episode_summary` — without it criterion 2 reads `unclassified` on the training episodes only,
since `EpisodeLogCallback` rides on the training env; `train()` takes `extra_callbacks`, so
criterion 4's per-step mask audit can observe `collect_rollouts` instead of being written
inside the script it is checking; and `runs/` joins `.gitignore` for the artifacts.)*

Purpose: prove that all the machinery works together, with repositioning off. **Not a
performance test, and not a learning test.** It is sized to exercise every component a few
times, nothing more: about 20–25 minutes on the M4 MacBook.

Setup: §6.1's Phase 2 weights (`w_decline = 0.1`); 4 workers; 12 episodes per worker, 48 in
total — about half of pass 0 over the 101 training days (D10); P2.13's default hyperparameters except `n_steps = 256` for this run only, so the update path runs about 20 times instead of about 5; an evaluation callback that fires at least 3 times; checkpoints at least twice. At the end, P2.14's harness on 5 held-out days — 2024-01-11, 2024-03-19, 2024-06-20, 2024-08-13, 2024-10-01, all five **validation** days under P2.17 — × the first 2 seeds of each from `docs/RL_GYM_EVAL_SEEDS.csv`, for the trained
checkpoint and for stock greedy on the same pairs. All 26 days and the full `eval_seeds_per_day` belong to real training runs.

**Pass criteria:**
1. The run completes; worker exit codes are 0; no orphaned workers.
2. `unclassified = 0` in every episode.
3. No non-finite observation (the env would have raised).
4. No masked action is ever selected.
5. No training day is visited twice, and the days visited are exactly those D10 assigns:
   worker `env_id` runs positions `env_id, env_id + 4, …` of pass 0's permutation, in that
   order. Pass boundaries are covered by P2.3's unit test, not here.
6. A reloaded checkpoint reproduces its deterministic actions on a fixed (day, seed).
7. The KPI table exists for both policies on identical (day, seed) pairs.
8. Every TensorBoard scalar from P2.13 is present.

**Reported, not judged:** slot-selection frequency (is `K` binding?); the
the horizon margin and the tail-to-cap distance (does branch 7 approach? — the cap is the
indicator, not the margin, and greedy's worst tail anywhere in the corpus is 13.5% of it);
throughput — steps per second and episode wall clock
under the full observation; peak RSS per worker; and the projected wall clock of a full-length
run. The learning curve is logged but not read: 48 episodes say nothing about learning, and it is not
used to size the weight sweep.

**Commit:** `RL-GYM: Phase 2 short test training and results`

---

### P2.16 — One statistics file per checkpoint

**Files:** `train_sdpdp.py`, `src/rl_gym/callbacks.py` (docstring), `src/rl_gym/evaluate.py`,
`src/rl_gym/tools/phase2_run.py`, `tests/test_rl_gym_train.py`; `docs/SDPDP_GYM_SPEC_v2.md`,
`docs/RL_GYM_PHASE2_RESULTS.md`, `docs/RL_GYM_PROGRESS.md`

**The defect, found in review after P2.15.** `save_vecnormalize` wrote the fixed basename
`vecnormalize.pkl` into the checkpoint's directory, so every checkpoint after the first
**overwrote** the previous statistics: N checkpoints, one file, holding the state at the last
save. The earlier states were destroyed, not shadowed. `load_vecnormalize`, the `--resume-from`
branch, `_check_reload_determinism` and `evaluate.run_rl_pairs` all derived the path from the
checkpoint's *directory*, never its name, so any checkpoint but the newest silently loaded a
later point's statistics — §5.3's named failure, on the path that produces the KPI table.
Measured on P2.15's folders: `ret_rms.count = 22,528.0001` against `model_ep00047.zip`'s
`num_timesteps = 22,528`, while ep12, ep24 and ep36 stand at 6,236, 11,900 and 17,540 with no
statistics of their own.

**P2.15's published figures are unaffected** and were not re-run for correctness: its harness
evaluated `model_ep00047.zip`, and the shared file was written by that same `checkpointer.save()`
call. Confirmed at byte level in P2.16's gate run, whose `model_ep00047_vecnormalize.pkl` is
**byte-identical** to P2.15's shared `vecnormalize.pkl`. The defect was latent there; it bites
the first time anyone evaluates or resumes an earlier checkpoint, which is most of what a long
run produces.

- **Naming.** `vecnormalize_path_for(checkpoint_path)` is the **single definition** of the
  mapping — `model_ep00047.zip` → `model_ep00047_vecnormalize.pkl`, beside it — and every writer
  and reader goes through it. No globbing, no "newest" heuristic, no search. This is trap 13's
  rule applied to a filename: two agreeing derivations are what drift. A path given **with or
  without the `.zip`** maps to the same file, because `MaskablePPO.load` accepts both forms.
- **Pairing check at load.** `ret_rms.count − 1e-4` must equal the checkpoint's `num_timesteps`,
  read from the zip's `data` entry without loading the policy. The relation is exact (§5.3), so
  the tolerance is 1e-6 for float safety and nothing more — and it is **not decorative**: a
  *simulated* accumulation shows zero drift at 22,528, 3.2M and 8M timesteps, but the gate run's
  own `model_ep00024` came out 1.8e-12 off, which a strict equality would have rejected.
  `obs_rms.count` carries an additional `n_envs` per `learn()` call and is reported in the
  message, never tested. Statistics still at `count ≈ 1e-4` get their own message: they were
  never updated, and P2.12 measured what that does to the observation scale. The relation holds
  across `--resume-from`, since `reset_num_timesteps=False` keeps both sides counting from `T1`.
- **Old run folders are never written to and never fall back.** `load_vecnormalize` raises when
  the per-checkpoint file is missing, naming the shared `vecnormalize.pkl`, which checkpoint it
  belongs to (from `run_metadata.json`'s `checkpoints` list), and that the earlier checkpoints'
  statistics no longer exist. There is no migration command: `runs/p215/` and `runs/p215b/` are
  the evidence for the published P2.15 figures and stay byte-unchanged.
- **An explicit statistics path instead.** `load_vecnormalize(..., stats_path=)` takes a file
  directly, exposed as `--stats` on `evaluate --rl` and `phase2_run --harness-only`. The pairing
  check runs on an explicit path too, so pointing it at an old shared file **succeeds for the
  checkpoint it belongs to and raises for every other** — the mispairing cannot be re-entered by
  hand. The pair is verified **before** any venv is built, so a refusal costs no simulation and
  orphans no workers.
- **Two fixes folded in.** The `--resume-from` branch calls `load_vecnormalize(...,
  for_evaluation=False)` rather than its own `if os.path.isfile(...)`, so resuming without
  statistics **raises** instead of silently starting at `count = 1e-4`; and `phase2_run`'s
  docstring example names the checkpoint that run actually produces, `model_ep00047.zip`.
- **The verification checks move from the folder to the checkpoints.** `--verify-run`'s "the
  statistics were saved beside them" tested `os.path.isfile(ckpt_dir/vecnormalize.pkl)` — one
  boolean for the whole folder, which passed with N checkpoints sharing one file, and would have
  passed with one checkpoint's statistics and N−1 missing. It becomes
  `check_checkpoint_statistics`: **every `.zip` has its own statistics file, and each passes the
  pairing check.** `phase2_run.check_training` runs the same function, which is why its gate is
  now 23 checks rather than 22.

P2.16 touches no env, tracker or observation code, so it is not in this section's list of items
that re-run the P1.10 gate; the full suite, which contains the gate, runs anyway because
`train_sdpdp.py` changes (as in P2.12 and P2.15).

**How Ritun verifies:** the full suite; `python train_sdpdp.py --verify-run`;
`python -m src.rl_gym.evaluate --verify`, since `evaluate.py` changes; a real-artifact check
against P2.15's committed result — `phase2_run --harness-only` on
`runs/p215/checkpoints/model_ep00047.zip` with `--stats` pointing at that folder's shared
`vecnormalize.pkl` and a fresh `--out-dir`, which must reproduce `kpi_report.txt` md5
`db34f5aea5f8cd59437fb2628c9534e0` while leaving `runs/p215/` and the ten
`greedy_<day>_s<seed>` output directories byte-unchanged; the same `--stats` with
`model_ep00012.zip`, which must raise the pairing error naming 6,236 against 22,528; and the
full gate at `base_seed 20261015` into a fresh `--out-dir`, which must give four checkpoints with
four **distinct** statistics files and the same KPI md5, since training is unchanged.

*(**Both md5 checks in this entry are retired from P2.18 on**, which re-defined four
observation features and added a guard that refuses a checkpoint with no recorded
observation contract. The commands above now stop with that refusal, which is the
intended behaviour; the figures they produced stand as the record of what this item
verified when it ran. No replacement md5 is pinned until after P2.19. **Still none after it**:
P2.19 recorded a figure from its own gate run and then found the RL half of that table does not
reproduce, which is P2.20. A re-runnable md5 becomes possible once P2.20 lands. **P2.20 pinned
it:** `7f39b75e88e95f23b332b1ca24f7c170`, against `runs/p220_gate/`'s checkpoint; see §8 P2.20.)*

**Commit:** `RL-GYM: one VecNormalize statistics file per checkpoint, with a pairing check`

---

### P2.17 — Validation / test split of the held-out days

**Files:** `src/rl_gym/corpus.py`, `src/rl_gym/evaluate.py`, `train_sdpdp.py`,
`src/rl_gym/tools/phase2_run.py`, `src/rl_gym/tools/corpus_sweep.py`,
`docs/RL_GYM_HELDOUT_SPLIT.csv` (new), `tests/test_rl_gym_kpis.py`, `tests/test_rl_gym_env.py`,
`tests/test_rl_gym_train.py`, the 12 moved demand files; `docs/SDPDP_GYM_SPEC_v2.md`,
`docs/RL_GYM_PHASE2_RESULTS.md`, `docs/RL_GYM_PROGRESS.md`

**Why this item exists.** After Phase 2 step 2 needs validation days to score the weight sweep
on, and until P2.17 there was one held-out set of 26 serving both that job and the final results.
Choosing weights, checkpoints or a stopping point on the days the final figures come from makes
those figures a selection criterion — and nothing downstream would show it. §2.9's split rule
and seed are in the spec, so the same rule extends to the held-out days. The split and both lists
are in §2.9; this entry is the machinery.

**`corpus/` is untouched.** 101 training days, same files, same `corpus_hash`. The arrival
baseline, `corpus_manifest.json` and `baseline_hash` are all computed over `corpus/` alone, so
moving a held-out file is invisible to them and no trained policy is invalidated (trap 16).

- **One definition of the half.** `corpus.split_of_day(day)` resolves `"val"` / `"test"` **from
  the filesystem** — which directory the day's demand file sits in — and
  `corpus.day_dir_for(day, split)` is the only way a run gets a `day_dir`. So `corpus/` and
  `corpus_excluded/` are unreachable from any evaluation path, and a day cannot be aimed at the
  wrong half's directory even when it is named explicitly. It lives in `corpus.py`, beside
  `training_day_files`, so `train_sdpdp.py` and `phase2_run.py` reach it without importing the
  harness; `corpus` imports nothing heavier than csv/hashlib/json, so this costs no torch (§8a).
  `evaluate.evaluation_days` **became** `corpus.held_out_days` rather than being wrapped:
  "evaluation day" now means a test day specifically, and a wrapper would have been a second
  definition of the one thing §2.9 says must have only one (trap 13).
- **Four guards, each in one place.** **G1**: `--greedy` / `--rl` require exactly one of
  `--validation` or `--final-test`, with **no default** — a default is what gets used by
  accident, and reading the test days while choosing a checkpoint cannot be undone. The flag is
  spelled `--final-test` and there is no `--test`, so it cannot be typed while meaning the other.
  **G2**: the directory is derived from the day, never passed in. **G3**:
  `day_dir_for(day, split)` raises when the day is in the other half, **in both directions on
  one code path** — one failing direction with the other passing is the shape this would rot
  into. **G4**: every label in `docs/RL_GYM_HELDOUT_SPLIT.csv` must equal `split_of_day` for that
  day, checked by `--check-seeds`, by `evaluate --verify` and by a unit test; a stale label could
  not misroute a run, but it could misreport which half a filed KPI table came from, and a record
  nobody checks is not a record.
- **The training side.** `build_eval_venv`'s `eval_day_dir` default moves from `corpus_eval` to
  `corpus_val`; it is `train()`'s only control over that directory, so the default *is* the
  guard, and a test pins it by signature. `train()` additionally calls `check_eval_pairs_split`
  **before `build_venv`** — the training `SubprocVecEnv` is already up by the time
  `build_eval_venv` runs, so a refusal there would orphan workers, which is P2.16's ordering
  lesson. A test patches `build_venv` to fail loudly, so the check's position is measured rather
  than asserted.
- **A KPI table says which half it came from.** `evaluate`'s reports carry a Provenance block
  naming the half, the days, the checkpoint and its statistics file. `phase2_run`'s
  `kpi_report.txt` deliberately does **not**: its md5 is a pinned artifact across P2.15, P2.16
  and P2.17, and a header would have retired that check silently. The half goes to the console
  and into `p215_figures.json` instead. The asymmetry is commented at both ends.
- **Two latent breaks found by inspection.** `corpus_sweep.SWEEP_DIRS` was
  `("corpus", "corpus_eval")`, which would have found 115 days against the CLI's `expected 127
  kept days` and refused to start — a guard failing loudly, but **no test covered it**, so it
  would have surfaced only when someone re-ran P2.4. And `_check_reload_determinism` pinned
  `day_dir = "corpus_eval"` with `day = "2024-06-20"`, which would have failed `--verify-run`'s
  reload check at construction; it now resolves the directory from the day.
- **The comment-only fix folded in.** The `STATS_PAIRING_TOL` comment and
  `check_statistics_pairing`'s docstring claimed the pairing relation holds with zero drift. It
  holds exactly in arithmetic but not in floating point: P2.16's own gate run measured
  `model_ep00024` at `ret_rms.count 11900.000100000001`, **1.8e-12** off, which a strict equality
  would have rejected on a correctly paired checkpoint. Both now say so. No behaviour change.

P2.17 touches no env, tracker or observation code, so it is not in this section's list of items
that re-run the P1.10 gate; the gate runs anyway inside the full suite. The gate is structurally
outside the split in any case — it builds its env with no `day_dir` and reads `thursday/`.

**How Ritun verifies:** the full suite; `python train_sdpdp.py --verify-run`;
`python -m src.rl_gym.evaluate --verify`, now **15 checks**, which must show both byte
comparisons holding with the reference day read out of `corpus_val/` plus the two new split
checks; one `--validation` greedy run, whose report must carry `half: **val**`; and the harness
half on P2.16's final checkpoint into a fresh `--out-dir` —

    mkdir -p runs/p217_ritun && caffeinate -i python -m src.rl_gym.tools.phase2_run \
        --harness-only --checkpoint runs/p216_gate/checkpoints/model_ep00047.zip \
        --out-dir runs/p217_ritun 2>&1 | tee runs/p217_ritun/console.log

— which must give `kpi_report.txt` md5 **`db34f5aea5f8cd59437fb2628c9534e0`**, P2.15's published
figure, while leaving `runs/p216_gate/` and both reference CSVs byte-unchanged. **From P2.18 on
this command is refused** by the observation-contract guard: `runs/p216_gate/` predates it and
carries no record of what its features meant. The figure stands as what P2.17 verified. Plus the
data
checks: all 12 moved files' checksums unchanged, 101 / 12 / 14 with the directories disjoint,
`verify_corpus(corpus/)` passing, `thursday/` untouched, and `docs/RL_GYM_EVAL_SEEDS.csv` still
md5 `559b836e7c61fb7dadd2e7bd9bc8891d`.

**Commit:** `RL-GYM: split the held-out days into validation and test`

---

### P2.18 — Weekday-conditioned arrival baseline, and a checkpoint artifact guard

**Files:** `src/rl_gym/offline/build_arrival_baseline.py`, `src/rl_gym/corpus.py`,
`src/rl_gym/observers.py`, `src/rl_gym/gym_env.py`, `train_sdpdp.py`,
`src/rl_gym/evaluate.py`, `src/rl_gym/tools/phase2_run.py`, `src/rl_gym/callbacks.py`
(docstring); `data/rl_gym/example_network/arrival_baseline.csv` and
`data/rl_gym/example_network/corpus_manifest.json` (both regenerated);
`tests/test_rl_gym_baseline.py`, `tests/test_rl_gym_observers.py`,
`tests/test_rl_gym_env.py`, `tests/test_rl_gym_train.py`; `docs/SDPDP_GYM_SPEC_v2.md`,
`docs/RL_GYM_PROGRESS.md`, `docs/RL_GYM_PHASE2_RESULTS.md`

P2.6's baseline conditions on month. This item conditions it on weekday instead. The reasoning
is §8 P2.6's rewritten *"Why weekday, not month"*; this entry is the machinery. **P2.19 drops
the `month_*` one-hot and is a separate item** — month stays in the request block and in the
manifest here. *(Done: see P2.19.)*

- **One mean per (weekday, minute, window)**, over that weekday's training days: Tue 35, Wed 33,
  Thu 33.
- **One sd per (minute, window)**, the sample standard deviation of
  `c_d(t, W) − mean(weekday(d), t, W)`, pooled over all 101 training days. **Re-centring the sd
  is the substance of the change, and nothing that exists today would catch getting it wrong.**
  A weekday mean paired with a month-centred sd **passes `--check`** — which compares a fresh
  build against the committed pair, so it would be comparing the defect with itself — and passes
  `test_sd_is_pooled_so_it_does_not_vary_by_weekday`, since a month-centred sd replicated across
  three weekday rows is still one sd per `(minute, window)`. It would give a wrong `z` at every
  decision of every episode. A test therefore pins the centring directly: the committed sd equals
  the residual spread about each day's own weekday curve, and at t = 55440, `W = 30` it is
  **7.6205** and not the month-centred **10.1478**.
- **The first column becomes the weekday, stored as its name** (`Tue` / `Wed` / `Thu`).
  `BASELINE_COLUMNS`, `canonical_baseline_text` and `read_baseline` carry a string there.
  **The file is written in Tue/Wed/Thu order while `canonical_baseline_text` sorts lexically for
  hashing only**, so the artifact stays readable and the hash function keeps needing nothing but
  the rows — folding the vocabulary order into it would make `baseline_hash` move silently if the
  vocabulary were ever edited. A lexical sort of the *file* would have read Thu, Tue, Wed, which
  looks like a defect and is not; this avoids a reader "fixing" it and changing the hash.
  `test_rows_are_sorted` becomes "in (weekday-vocabulary, minute, window) order".
- `ArrivalBaseline`'s keys, `self.months` → `self.weekdays`, and `expected` / `z` take a weekday.
  `GlobalStateObserver.set_episode_month` → `set_episode_weekday`, still **raising at `reset()`**
  for a weekday outside the table — `None`, which `parse_day_stem` returns for a non-ISO demand
  filename, and a name like `Sat`, which it returns for an ISO date outside the corpus's three
  weekdays. The env passes `self._episode_weekday`, which P2.9 already computes.
- **4,482 rows** (3 × 747 × 2), from 14,940. `baseline_hash` and `baseline_rows` change;
  **`corpus_hash` does not** — `corpus/` is untouched — and `month_vocab` stays in the manifest,
  so `--check`'s key comparison is unchanged.
- **`parse_day_stem`, `_episode_month` and `episode_summary()["month"]` all stay.** Not because
  `kpis.month_of` needs them: that is `str(day)[:7]`, pure string slicing on the `day` column,
  and it would survive their removal. What needs them is the request block's `month_*` one-hot —
  10 of the 139 features, until P2.19 — plus `tools/corpus_sweep.py`'s report column and the test
  that pins the summary field. *(An earlier draft of this item gave `kpis.month_of` as the
  reason; it was wrong, and the reasons above are stronger. P2.19 removed the one-hot, so the
  report column and the summary field are the whole of what keeps them now — reporting, not
  observation.)*

**The checkpoint guard.** This item keeps **139 features and changes what 4 of them mean**, so a
pre-P2.18 checkpoint would load, run, and silently read `arrivals_expected_30/60` and
`arrivals_z_30/60` on a scale it never trained under — the same class of silent failure as
P2.16's shared statistics file, on the same path that produces the KPI table. `verify_corpus` and
`verify_baseline` do not cover it: they check that the two artifacts agree **with each other**,
not that they are the pair a checkpoint was trained against.

- **What is recorded**, in `run_metadata.json` as an `observation_contract` block at checkpoint
  time: `baseline_hash`; `obs_layout_fingerprint`, the SHA-256 of `<name>:<length>` lines over
  the observation layout in order; `observation_length`; `position_encoding`; and the **resolved**
  `wait_normalizer_s`. The last two change what features mean without changing any name or width,
  so a checkpoint trained with `latlon` cannot be evaluated with `relative`. `version`
  distinguishes "no record" from a future format change.
- **Scalars get their own fields; only the layout is hashed.** A hash cannot be reversed to say
  which component moved, and every refusal must name the field. The layout is the one thing that
  cannot be reported field by field — 44 names — which is why it alone is a hash, and why
  `observation_length` is recorded beside it so the commonest future refusal (P2.19's 139 → 129)
  names a number rather than two hashes. `K` is covered by both and is deliberately not a field
  of its own.
- **Which half catches what.** The layout fingerprint **does not move** in this item: same names,
  same widths. `baseline_hash` alone catches P2.18. The fingerprint earns its keep at P2.19. Both
  are recorded now, because recording them later makes P2.19's checkpoints the first that can be
  checked at all.
- **`observation_contract` is per run, not per checkpoint**, and that is not a repeat of P2.16's
  defect: unlike `VecNormalize` statistics these values cannot change within a run, and
  `--resume-from` is itself guarded. One file per folder is the right shape for a constant.
- **Every refusal names the field that differs, its recorded and current values, and the
  checkpoint path**, and distinguishes three cases: a mismatch; a checkpoint whose metadata
  carries no `observation_contract` (everything before this item), whose message says which
  features were redefined and why an old policy cannot be read against the new table; and no
  metadata file at all. **There is no escape hatch and no `--force`** — the same rule as P2.14's
  `write_seed_file` and P2.16's "never falls back". **`runs/p215/`, `runs/p215b/` and
  `runs/p216_gate/` therefore become unevaluable and unresumable under this code**, by decision,
  which is what the guard is for.
- **The pre-flight costs no workers.** `SDPDPAssignmentEnv.__init__` builds **no simulation** —
  measured at 67 ms, no routing engine, since `load_simulation_environment` is in `reset()` — so
  `verify_artifact_contract` constructs an env in process, reads the live values from the same
  code the workers run, and raises before any `SubprocVecEnv` exists. It sits beside
  `verify_statistics_pairing` in `evaluate.run_rl_pairs`, in `phase2_run`, and in `train()`'s
  `--resume-from` branch next to `check_resume_base_seed`. The values written at checkpoint time
  come off worker 0 through `venv.get_attr`, so they are the env the run actually used rather
  than a second derivation (trap 13).

**`kpi_report.txt` md5 `db34f5aea5f8cd59437fb2628c9534e0` is retired here.** §8 P2.15, P2.16 and
P2.17 pin it as a re-runnable check against `runs/p216_gate/checkpoints/model_ep00047.zip`; from
this item that command is **refused**. The number would have moved regardless — the policy sees
four re-defined features, so its actions and the KPI table change — so the guard is what turns a
silently different table into a refusal rather than what retires the check. **No replacement
figure is pinned in this item:** P2.19 changes the observation again, so a pin created now would
be retired immediately. New reference figures are produced and pinned once, after P2.19. *(It did
not work out that way. P2.19 ran the gate and **recorded** its md5, then found that the RL half of
the table does not reproduce run to run — three runs, three md5s. No reference figure exists yet;
one becomes possible after P2.20 fixes that; P2.20 has no entry here yet. See §8 P2.19.)*
*(P2.20 has its entry, and the reference: `kpi_report.txt` md5
`7f39b75e88e95f23b332b1ca24f7c170`, reproduced by three runs. See §8 P2.20.)*

**Figures, all measured over `corpus/` and `corpus_val/` only — `corpus_eval/` was not read:**

| | month (P2.6) | weekday (P2.18) |
|---|---|---|
| baseline rows | 14,940 | **4,482** |
| days per group | 9–12 per month | Tue 35, Wed 33, Thu 33 |
| sd mean over the grid, `W = 30` / `60` | 4.750 / 7.042 | **5.198 / 8.158** |
| sd max over the grid, `W = 30` / `60` | 10.148 / 13.616 | **9.192 / 12.796** |
| sd at t = 55440, `W = 30` | 10.148 | **7.620** |
| minutes with sd < 1.0, `W = 30` / `60` | 6 / 5 | **2 / 2** |
| standing z by group, `W = 30` | Tue −0.02, Wed +0.02, Thu +0.01 | Oct **+0.69** … Aug **−0.35** |
| validation rms residual, `W = 30` / `60` | 5.294 / 7.922 | 5.698 / 9.003 |
| observation length | 139 | **139** |

The sd < 1.0 counts are **grid minutes**, not CSV rows: one sd serves all three weekday rows of
a minute, so as rows it is 60 → 6 and 50 → 6. One sd is exactly 0, at t = 25200, in both tables
and both windows.

**How Ritun verifies:**
- the full suite, including the new re-centring test (sd at t = 55440, `W = 30` is 7.6205, not
  10.1478);
- `python -m src.rl_gym.offline.build_arrival_baseline --check` on the regenerated pair;
- the old `baseline_hash` no longer verifies against the new table;
- an unknown weekday — `None` and `Sat` — raises at `reset()`, not at the first decision;
- **the P1.10 gate, byte for byte.** The gate reads `thursday/2024-06-20.csv`, a Thursday, so it
  exercises the new lookup; greedy reads only `delta_cfv` and `is_valid`, so a passing gate is
  what says the redefined features perturbed no simulation output (trap 14);
- `python -m src.rl_gym.evaluate --verify`;
- `python train_sdpdp.py --verify-run`;
- the guard refusing `runs/p216_gate/checkpoints/model_ep00047.zip`, naming the field, both values
  and the path.

**Commit:** `RL-GYM: condition the arrival baseline on weekday`

---

### P2.19 — Remove the month one-hot from the observation

**Files:** `src/rl_gym/observers.py`, `src/rl_gym/corpus.py`,
`src/rl_gym/offline/build_arrival_baseline.py`, `src/rl_gym/gym_env.py`, `train_sdpdp.py`,
`src/rl_gym/rolling_stats.py` (docstring);
`data/rl_gym/example_network/corpus_manifest.json` (regenerated);
`tests/test_rl_gym_observers.py`, `tests/test_rl_gym_env.py`, `tests/test_rl_gym_baseline.py`,
`tests/test_rl_gym_train.py`; `docs/SDPDP_GYM_SPEC_v2.md`, `docs/RL_GYM_PROGRESS.md`,
`docs/RL_GYM_PHASE2_RESULTS.md`

**Month leaves the observation entirely.** The request block loses its 10-wide `month` one-hot,
so it goes **24 → 14** and the observation **139 → 129** at `K = 8`. The weekday one-hot (3)
stays. P2.18 had already moved the arrival baseline off month, so **after this item no feature
encodes the calendar month** — which is the point: P2.18's own reasoning (§8 P2.6, *"A
month-conditioned baseline is itself a month code"*) is that dropping the one-hot alone would
have left a month code in `arrivals_expected_30/60`. The two items are one change in two steps,
and this is the second.

- **`RequestObserver`** drops the one-hot, the `month_vocab` parameter, `self.month_vocab` and
  `self._month_index`. `set_episode_day` takes the **weekday only** and still raises there, i.e.
  at `reset()`. The name stays `set_episode_day`: it still fixes the episode's day, and it stays
  distinct from `GlobalStateObserver.set_episode_weekday`.
- **`month_vocab` leaves the manifest**, the builder (`MONTH_VOCAB`, the training-day month
  check, the `--check` key comparison) and `load_manifest`'s required keys. `--check` gains a
  **forbidden-key** test, because this item moves **neither hash**: `corpus/` is untouched, the
  baseline is byte-identical, and so `corpus_hash` (`6b232cf1…`) and `baseline_hash` (`a6f3c382…`)
  are the same in a P2.18 manifest as in a P2.19 one. The key is the only thing that tells them
  apart, so without that test a stale manifest passes silently. `days_per_month` stays as a
  printed build diagnostic — a description of the corpus, not an input.
- **What stays, and why it is reporting rather than observation:** `parse_day_stem` still returns
  the month; `_episode_month` and `episode_summary()["month"]` stay for `tools/corpus_sweep.py`'s
  report column; the KPI report's **"By month"** level stays, reading `kpis.month_of`, which
  slices the `day` string and never touched `_episode_month`.

**The guard.** A P2.18-era checkpoint is now refused by the observation contract, naming
`obs_layout_fingerprint` and `observation_length` (recorded 139, current 129). **`baseline_hash`
is deliberately not listed** — it does not change here, so naming it would send a reader to
rebuild an artifact that is already correct. This is the refusal P2.18 recorded the fingerprint
and the length for; `baseline_hash` alone caught P2.18, and these two alone catch P2.19. The
contract's `version` stays **1**: the fields are the same fields, and only two of their values
move. The two fingerprints were recorded off `c9438a6` **before any edit**, so a test can pin the
P2.18 values as the "before" — the code that produced a 139-long observation no longer exists in
the tree, and a recorded contract cannot be re-derived from live code:

| | P2.18 (`c9438a6`) | P2.19 |
|---|---|---|
| `obs_layout_fingerprint` | `353882d0…bae5` | **`1a9c1144…d96c`** |
| `observation_length` | 139 | **129** |
| named features | 44 | **43** |
| `baseline_hash` | `a6f3c382…` | `a6f3c382…` unchanged |
| request block | 24 | **14** |
| `arrival_baseline.csv` md5 | `3659dd90…` | `3659dd90…` byte-identical |

**No month dependency left, tested.** An episode on a corpus weekday in a month outside Jan–Oct
now resets and observes. Through P2.18 that case **raised at `reset()`**, by design: the month was
validated against the manifest vocabulary, and a November day had no column to light up. The test
copies a training-day file into a temp directory under a new date name — a Tuesday as
`2024-11-05.csv` — so the arrivals are a real corpus Tuesday's and only the filename says
November (§2.9: the filename is the only record of which day a file is). **No November data,
folder, seed file or flag is added.** *(Corrected 2026-12-30. This line named a later work item for
November data, first as P2.20 and then as P2.21. That item was never written, and P2.21 is now the
travel-time item. The Nov–Dec 2023 days that landed afterwards sit in `extra_demand/`, which
nothing reads; see §2.9.)*

**Figures, all measured over `corpus/` and `corpus_val/` only — `corpus_eval/` was not read:**
the eight figures of §8 P2.6's new known-limitation paragraphs, which this item added and which
are listed there rather than repeated here. `rolling_stats.py`'s scale note was a P2.18 leftover
(*"the busiest (month, minute) … 73.7 … about 115"*, of a table that no longer has month
buckets); re-measured against the committed weekday table it is the busiest **(weekday, minute)**,
Wednesday at t = 56640, **66.7** arrivals at `W = 60` and about **104** at +3 SD. The conclusion
it supports — roughly 200 events in a 60-minute window, so scanning beats indexing — is unchanged.

**`kpi_report.txt` md5 `bcd4904da181b5a0bbc4383ebaa62667`, from `runs/p219_gate/`** — 23/23
checks in 26.8 minutes. The harness days are **validation** days (P2.17) and nothing is tuned
from them.

**This is an observation of what one run produced. It is not a reference and not a check**, and
it does not replace the `db34f5ae…` that P2.18 retired — that slot stays empty until P2.20. **Do
not write a verification anywhere that asks this md5 to reproduce.** The reason: **the RL half of
this table does not reproduce.** Measured in P2.19, three runs of the same ten pairs against the
same checkpoint and the same statistics file gave **three different md5s**: `bcd4904d…` (inside
the gate),
`a2e2e9f3…` and `7f39b75e…` (two `--harness-only` runs). The command is

    caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p219_check \
        --harness-only --checkpoint runs/p219_gate/checkpoints/model_ep00047.zip

and it passes 3/3 checks every time while producing a different table. What varies is narrow and
repeatable in shape:

- **every stock-greedy row is byte-identical across all three runs**, so the demand, the
  simulation, the no-show and cancellation models and the KPI code are all reproducible;
- **8 of the 10 RL rows are identical across all three**; the two that move are
  (2024-01-11, 1186391) and (2024-03-19, 2483245), each by **two riders** who no-show in one run
  and are served in another — 273/271/273 served on the first of them;
- both are the **second** episode of their worker (env0 and env1, `ep2`). Run alone as a
  worker's *first* episode, (2024-01-11, 1186391) reproduces exactly — the same
  `1_user-stats.csv` md5 in three separate processes, equal to the gate's — so a worker's first
  episode is reproducible and its second is not.

So a `SubprocVecEnv` worker's second episode is not fully isolated from its first, and the leak
occasionally flips a rider-side draw. Per-episode reseeding (D7) is in force, and greedy running
the identical pairs in separate processes is stable, which is what narrows this to episode
sequencing inside a worker rather than to the demand or the models. **Diagnosed no further in
this item, and not treated as acceptable** (§0): a KPI table that moves between runs cannot pin
anything. **Ritun made it its own work item, P2.20**, and the gate is re-run after that fix —
which is when its md5 becomes a real reference. *(This also said the November-data item that was
to be P2.20 moved to P2.21. That item was never written; see "No month dependency left" above.)*

*(P2.20 found the cause, and it is not the one described above; see §8 P2.20. Nothing leaked
between episodes and no rider-side draw flipped. **`1_user-stats.csv` lost whole rows to the
OneDrive file provider**, which silently dropped a contiguous band of appended lines from a file
the repository's synced folder held -- the simulation was deterministic throughout. Rids 7 and 29
are not no-shows: `BasicRequest_no_show` is the `rq_type` of every row, the traveler class's name,
and both riders have `no_show_stat` False and were served; they were simply among the rows the
file lost. "The second episode of its worker" was a correlation -- exposure is the wall-clock time
spent appending on a synced path -- not the mechanism.)*

**How Ritun verifies:**
- the full suite, with the new count;
- **the P1.10 gate, byte for byte.** Greedy reads only `delta_cfv` and `is_valid`, both before
  the request block, so a passing gate says the narrower vector perturbed no simulation output;
- `python -m src.rl_gym.offline.build_arrival_baseline --check`; `arrival_baseline.csv`
  byte-identical; the manifest diff showing **only** `month_vocab` removed; and `--check` failing
  on a manifest with the key put back;
- observation length 129, request block 14, no layout name containing `month`, `delta_cfv` still
  at `obs[8:16]`;
- `python -m src.rl_gym.evaluate --verify`; `python train_sdpdp.py --verify-run`;
- the guard refusing a P2.18-contract checkpoint, naming both fields, both values and the path,
  and **not** naming `baseline_hash`; and still refusing
  `runs/p216_gate/checkpoints/model_ep00047.zip`;
- an episode on `2024-11-05` (a Tuesday, from a copied training day) resetting and observing;
- `caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p219_gate` passing its
  checks. **Do not expect its `kpi_report.txt` md5 to match the one recorded above, and do not
  treat a mismatch as a failure of this item** — the RL half of that table does not reproduce
  run to run, which is P2.20. The md5 above is an observation of one run, not a check.
  *(Since P2.20 the gate does reproduce, and its md5 is pinned as a check there:
  `7f39b75e88e95f23b332b1ca24f7c170`. `bcd4904d…` above stays what it was -- one run's output,
  from a file the sync client had shortened.)*

**Commit:** `RL-GYM: remove the month one-hot from the observation`

---

### P2.20 — Refuse cloud-synced output folders, check every run's output rows

**Files:** `src/rl_gym/output_integrity.py` (new), `src/rl_gym/sim_env_rl.py`,
`src/rl_gym/gym_env.py`, `src/rl_gym/evaluate.py`, `src/rl_gym/kpis.py`, `train_sdpdp.py`,
`src/rl_gym/tools/phase2_run.py`, `src/rl_gym/README.md`;
`tests/test_rl_gym_output_integrity.py` (new), `tests/test_rl_gym_kpis.py`,
`tests/test_rl_gym_env.py`; `docs/SDPDP_GYM_SPEC_v2.md`, `docs/RL_GYM_PROGRESS.md`,
`docs/RL_GYM_PHASE2_RESULTS.md`

**Why P2.19's KPI table did not reproduce: the repository was inside OneDrive.** Diagnosed in
two reports before this item began, made in the OneDrive copy; Ritun accepted the root cause.

- **The simulation is deterministic.** For (2024-01-11, 1186391), gate run against a check run:
  `2-0_op-stats.csv` and `final_state.csv` byte-identical, `3-0_op-dyn_atts.csv` differing only
  in its `perf_counter` columns, which the KPI script already ignores (P2.14).
- **`1_user-stats.csv` lost whole rows.** The short file is a clean subsequence of the whole
  one: complete, well-formed lines gone from consecutive positions, every remaining row of full
  width, no stray header, no duplicates, the file resuming exactly at the next row. A lost
  block is exactly one or more `save_user_stats` flushes -- one time step's records each, since
  `record_stats` runs at the end of every step with `force=True`. Losses of 2, 4, 6 and 56 rows
  were seen. The 56 were a contiguous band of flushes 36–85, with 0–35 and 86–385 present and
  each of the 50 having written correctly: a file that only ever receives sequential appends
  from one thread lost its middle, which needs an external agent rewriting it.
- **A storage test without FleetPy** -- 400 two-row appends 0.15 s apart, about 60 s, the same
  `isfile` / `to_csv(mode="a")` path, four in parallel -- lost **4, 0, 4 and 454** rows inside
  the repository, each as one contiguous band, and **0, 0, 0, 0** in `/private/tmp`. An earlier
  probe of 400 appends in about 2 s had lost nothing: exposure is the wall-clock time spent
  appending to a synced path. "The second episode of its worker" was a correlation with that
  exposure, not the mechanism.
- **Ruled out:** the policy, torch, `VecNormalize` and `SubprocVecEnv` (the loss reproduces with
  greedy-by-name in the main process); a second `Demand` instance (one per episode, each writing
  its own directory); `src/evaluation/standard.py` (it only reads); truncation by mode `"w"`
  (that would lose a prefix, not a middle band).
- **Training and rewards were not affected.** Training runs with `skip_output = True`, so the
  write is skipped entirely, and the reward comes from the `_exit_callback` inside `record_user`,
  which fires before any flush. The KPI table was the only victim.

**The fix is the move, by Ritun's decision.** The repository is now a fresh clone at
`~/code/FleetPy_stochasticity`, outside any synced folder, on the same branch. Results, `runs/`
(TensorBoard event files are appended to for hours), logs and `.git` were all exposed, and GitHub
is the backup. No `results_root` key was added and no "one write per episode" restructuring was
needed. **This item makes the move hold**, in three parts:

**1. The guard -- a run that would write inside a cloud-synced folder is refused before it
starts.** `output_integrity.refuse_synced_path` resolves the path (`realpath`, so a symlink is
judged by where the bytes go) and refuses it when, case-insensitively, two consecutive components
are `Library/CloudStorage` (the macOS File Provider root), a component contains `onedrive`,
`dropbox`, `google drive` or `googledrive`, or a component is `Mobile Documents` (iCloud Drive).
The message names the path as given, the resolved path, the rule that matched, and the fix.
There is no override. `~/Desktop` and `~/Documents`, which iCloud's "Desktop & Documents Folders"
option syncs with no marker in the path, are **not** refused, by Ritun's decision (trap 17).
Where it runs, each time before anything is created:

| Call site | Checks |
|---|---|
| `SDPDPAssignmentEnv.__init__`, output on only | the results directory -- every env path that writes: the harness's RL workers, `run_env_greedy_pair`, the P1.10 gate, `train_sdpdp.py --output`, `reward_trace --output` |
| `evaluate.run_greedy_pairs`, `run_rl_pairs` (first statement, ahead of the torch imports), `verify` | the results directory, in the parent, so a refusal orphans no worker |
| `evaluate.build_greedy_scenario_parameters` | each run's own directory: the backstop |
| `evaluate.main` | `--out`'s directory, before any run -- the report is written last |
| `train_sdpdp.train()`, first statement | `out_dir`: `--train`, `--verify-run --keep`, and `phase2_run`'s training |
| `phase2_run.main` | `--out-dir`, and the results directory unless `--skip-harness` |

`run_examples.py` launched directly is not covered: it is stock FleetPy, and this item edits no
FleetPy file.

**2. The check -- every finished run's two CSVs hold every row the simulation wrote.**
`RowCounter.attach(sim)` wraps `sim.demand.save_user_stats` and `sim.record_stats` **on the
simulation object**, the only write sites of `1_user-stats.csv` and `2-<op>_op-stats.csv`, and
counts each flush by its effect: a buffer non-empty before the call and empty after it. Every
flush reaches them through `self.`, `record_remaining_users`' trailing one included. When the run
ends, `check_episode_output` counts the data rows of each file with `csv.reader` -- refusing a
repeated header or a row of the wrong width as well -- raises `OutputIntegrityError` with the
path, the rows written, the rows found and the difference, and **only then** writes
`rl_output_rows.json`, the counts. It runs:

- **in the env** at both terminal paths, output on only, before the summary;
- **for stock greedy** in `run_greedy_pair`, which now constructs and runs the simulation itself
  instead of calling `run_examples.run_single_simulation`, so the counter can be attached; an
  exception in a greedy run now propagates instead of being swallowed (§8 P2.14's note).
  `Pool(maxtasksperchild=1)` stays.

`kpis.kpi_row` calls `verify_output_dir` before reading anything: it **refuses a directory with no
record** -- an abandoned auto-reset episode, a pre-P2.20 run, a run that stopped early -- and
**re-counts both files against the record**, refusing a mismatch. The re-count is not redundant:
P2.19's 56-row band went missing from flushes that had written correctly, so a file can pass at
the end of its run and be short when it is read. Both policies go through the same function, so
P2.14's "measured identically" holds.

**3. One simulation log per episode.** `RLImmediateDecisionsSimulation.__init__` clears P1.2's
`_logging_configured` before the base runs whenever the episode writes output (or a file handler
from an earlier output-on episode is still attached), so the base's own handler code gives each
episode its own `00_simulation.log`; it closes the handlers the base replaces, which the base
removes without closing. Output off after output off is untouched. `FleetSimulationBase` is not
edited and no parameter is added -- see §8 P1.2's note.

**4. Absolute paths into OneDrive in tracked files: none.** `git grep` over the tracked files,
`corpus_eval/` excluded, for `onedrive`, `cloudstorage`, `dropbox`, `google drive` and
`mobile documents`, found only two prose mentions of "~600 MB in(side) a OneDrive-synced folder":
§8 P2.14's, corrected there, and the progress log's P2.14 DONE entry, corrected in P2.20's DONE
entry. Unrelated and untouched: five old scripts hard-code a Windows interpreter path
`C:/Users/ritun_uci/.conda/...` (`MOBO_for_micro.py`, `SOBO_for_micro.py`, and two
`calibration_script_final_sc_3_claude_*.py`) -- not OneDrive, not RL code.

**5. Corrections, each an italic note in place:** §8 P2.19 (the cause); §8 P2.14 (the abandoned
auto-reset directory can hold a partial `1_user-stats.csv`; `standard_eval.csv` exists for env
runs because nothing reads the `evaluate` key; the 600 MB sync note; the greedy run no longer
going through `run_single_simulation`); §8 P1.2 and trap 3 (logging); and trap 17, new. The
progress log is append-only (§0), so its corrections are in P2.20's DONE entry, citing each line.

**Two checks that passed on nothing in a fresh clone.** `studies/example_study/results/` and
`runs/` are git-ignored, so the clone had neither. `evaluate --verify`'s "reference directory
byte-unchanged" compared only the files it found, and passed with none; it now **FAILs** when the
directory or either CSV is missing, naming `evaluate.REFERENCE_RERUN_COMMAND`, and so does the
byte-unchanged check (measured: 15/17 with the reference path pointed at a missing directory).
`test_the_committed_run_folders_are_refused` skipped past each missing folder and asserted
nothing; it now `skipTest`s, naming the three. The reference directory was **regenerated in the
clone** with that command -- not copied from the OneDrive copy, whose files were written by the
same sustained-append path -- and both CSVs came out byte-identical to the committed baselines
(`53879ea7…`, `ded74ef3…`).

**Byte-gate references and committed data: no new guard** (Ritun's decision). The P1.10 gate
re-proves its references on every run, `corpus_hash` covers `corpus/`, and request ids are
contiguous in every committed demand file outside `corpus_eval/`.

**Reference: `kpi_report.txt` md5 `7f39b75e88e95f23b332b1ca24f7c170`**, pinned. Three runs,
three identical files: `runs/p220_gate/` (the full gate, 23/23 checks in 22.4 min, final
checkpoint `model_ep00047.zip`) and `--harness-only` from that checkpoint into the fresh folders
`runs/p220_check1/` and `runs/p220_check2/` (3/3 each, 5.6 and 5.7 min). It fills the slot
P2.18 emptied by retiring `db34f5ae…`. The harness days are **validation** days (P2.17) and
nothing is tuned from them.

**It is also one of P2.19's three md5s** -- `7f39b75e…`, its second `--harness-only` run. Training
reproduced exactly across the move, and that run was the one whose files the sync client left
whole. The two pairs that moved in P2.19 now read **273** served for (2024-01-11, 1186391) and
**236** for (2024-03-19, 2483245) in every run; P2.19 had 273 / 271 / 273 and 235 / 236 / 236, so
each of its two bad tables was short in exactly one pair.

Measured on disk across the three runs: all 30 finished RL episode directories and all 10 greedy
directories carry their own `00_simulation.log` and an `rl_output_rows.json`; the 15 abandoned
auto-reset directories carry their own log and **no record**, holding partial `1_user-stats.csv`
files of 179, 271, 290 and 310 rows -- identical in every run -- and one with none.

**How Ritun verifies:**
- step 0, in a clone without `studies/example_study/results/`: run
  `evaluate.REFERENCE_RERUN_COMMAND` from the repository root, and confirm
  `1_user-stats.csv` and `2-0_op-stats.csv` byte-identical to `docs/baseline_user_stats.csv` and
  `docs/baseline_op_stats.csv`;
- the full suite: **699 tests, 1 skipped** (the run-folders test, in a clone without `runs/`);
- the P1.10 gate, byte for byte;
- `python -m src.rl_gym.evaluate --verify`: **17/17** -- its stock-greedy byte comparisons are the
  proof that the baseline, now run without `run_single_simulation`, is still stock FleetPy;
- `python train_sdpdp.py --verify-run`;
- `caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p220_gate`, then
  `caffeinate -i python -m src.rl_gym.tools.phase2_run --out-dir runs/p220_check1 --harness-only
  --checkpoint runs/p220_gate/checkpoints/model_ep00047.zip` and the same into
  `runs/p220_check2`: all three `kpi_report.txt` md5 **`7f39b75e88e95f23b332b1ca24f7c170`**.

**Commit:** `RL-GYM: refuse cloud-synced output folders and check every run's output rows`

---

### P2.21 — Keep a vehicle's travel-time draw until it leaves the edge

*Added by Ritun on 2026-12-18, after Phase 2. Not started.* It changes the stochastic travel-time
model, which §10 otherwise puts out of scope; Ritun made it a work item, so that line of §10 does
not apply to it.

**Files** (expected; confirm when starting): `src/routing/NetworkBasic.py`,
`tests/test_stochastic_tt_schedule.py`; `docs/SDPDP_GYM_SPEC_v2.md` (§2.5),
`docs/RL_GYM_PROGRESS.md`

**The problem: under a high CV the fleet drives faster than the travel times it draws.**
`NetworkBasic.move_along_route` reads the current edge's travel time from
`travel_infos_stochastic_to` on every call and drives the remaining fraction of the edge
(`1 − c_pos[2]`) at that value. When a redraw lands while a vehicle is on an edge, the rest of the
edge is driven at the new draw. A slow draw keeps the vehicle on the edge longer, so it is the one
most likely to be cut short by a redraw, and the new draw is on average faster. A fast draw is
rarely interrupted. On net, traversals are shorter than the draws they started on, and they vary
less than the configured CV, because a cut-short traversal averages two draws. *(Seen in the
stochastic travel-time check of 2026-11-01, uncommitted: on the reference day, seed 42, 602 of
14,046 edge traversals straddled a redraw, and each matched "old draw until the redraw, new draw
after" to 7e-12 s.)*

**Expected size.** A vehicle enters an edge on draw `d`, `τ` seconds before the next redraw. If
`τ < d`, it drives `τ` at `d` and the remaining fraction `1 − τ/d` at a fresh draw `d′`, so its
time differs from `d` by `(1 − τ/d)(d′ − d)`. Averaging over `d′` (mean `m`) and over `τ`, uniform
on the redraw interval `I` (600 s), for draws shorter than `I`:

    E[traversal] − m = E[(m − d) · d] / (2I) = −Var(d) / (2I) = −m² c² / (2I)

That is `m c² / (2I)` faster in relative terms: about **2.0%** for a 30 s edge at CV 0.9 and 1.2%
at CV 0.7, the two highest CVs in the network data of 2026-12-30 (§2.5). *(Drafted on the earlier
data: 2.4% at CV 0.99 and 0.4% at CV 0.4.)* It grows with the edge's mean time. Draws longer than `I` straddle
more than one redraw and are outside this approximation.

**Part 1 — measure it on the current code, before changing anything.**
- Run the reference day with every redraw recorded, over several seeds (only ~600 traversals a day
  straddle a redraw). Compare each traversal with the draw in force when the vehicle entered the
  edge. Report mean traversal ÷ mean entry draw per highway group and CV regime, against the
  formula, and the effect on whole driving legs per operator window.
- Cross-check the formula with a network-only Monte Carlo (no FleetPy run).
- Report the measurement and stop. Ritun decides whether Part 2 proceeds.

**Part 2 — the fix: a vehicle keeps the draw it entered the edge on.** When a vehicle starts an
edge, `move_along_route` records the draw in force for that edge, keyed by `sim_vid_id` and the
edge `(o, d)`, and uses it until the vehicle reaches `d`; the record is dropped at the node. A
vehicle entering after a redraw takes the new draw.
- **VERIFY:** `Vehicles._move` is the only caller of `move_along_route` and always passes
  `sim_vid_id = (op_id, vid)`. True on 2026-12-18.
- **VERIFY:** the network object is rebuilt with every simulation, including every env `reset()`,
  so the records cannot leak between episodes.
- The draws themselves do not change: every edge is redrawn on the same schedule from the same
  stream. Which draw a vehicle uses changes, and through timing, everything downstream.
- With `stochastic_tt` FALSE nothing changes: vehicles drive on `operator_exp_tt`.

**Decisions for Ritun before code:**
1. **Overtaking.** Two vehicles on one edge can move at different speeds -- one held on a slow draw,
   one that entered after a redraw on a fast one -- so the later one can overtake. Accept it, or
   not.
2. **Entry exactly at a redraw time** takes the new draw, as now.
3. **Where the records live:** on the network object (rebuilt per simulation) or on the vehicle.

**Verification:**
- Every traversal equals the draw in force when the vehicle entered the edge, to float precision,
  including those that straddle a redraw; Part 1's measurement repeated shows the bias gone.
- `stochastic_tt` FALSE: output byte-identical to before the change.
- Two runs on one seed: byte-identical, apart from the log and the timer columns of
  `3-0_op-dyn_atts.csv`.
- Env-driven greedy equals stock greedy on the new code.
- Unit tests in `tests/test_stochastic_tt_schedule.py`: a vehicle on an edge across a redraw keeps
  its draw; one entering after the redraw takes the new draw; the record is dropped at the node;
  two vehicles on one edge do not share a record.
- Not the byte gate: this changes simulation output, so it joins the one-time re-establishment
  (After Phase 2, step 1).

**Not in this item.** The other findings of the 2026-11-01 check are separate, each Ritun's
decision: the hour lookup's `int(round(t / 3600))`, the inclusive peak-window ends, the 10 s offset
and the skipped redraw at `end_time` in the post-`end_time` tail, the gap between `operator_exp_tt`
and the hourly means, and group_2's peak CV being lower than its off-peak CV. *(2026-12-30: the
new network data (§2.5) closes the gap between `operator_exp_tt` and the hourly means and replaces
every CV, so the group_2 finding no longer applies as written. With the operator now planning on
exact hourly means, the hour lookup matters more: `round` moves vehicles onto the next hour's
mean 20 or 30 minutes before the operator's folder changes. The hour lookup is now P2.22.)*

---

### P2.22 — Centre each travel-time draw on the current hour's mean

*Added on 2026-12-30 at Ritun's request, after Phase 2: a port of `calibration_project` commit
`2c3e598` (branch `hazard-recalibration`), the repository the network data of 2026-12-30 comes
from (§2.5).* It changes the stochastic travel-time model, which §10 otherwise puts out of scope;
Ritun made it a work item, so that line of §10 does not apply to it.

**Files:** `src/routing/NetworkBasic.py`, `tests/test_stochastic_tt_schedule.py`;
`docs/SDPDP_GYM_SPEC_v2.md` (§2.5, P2.21's note, After Phase 2, §10), `docs/RL_GYM_PROGRESS.md`

**The problem: vehicles switched to the next hour's mean before the operator did.** At each redraw
`update_network` centred the draw on `hr_{int(round(t / 3600))}`, clamped to 7–20. `round` picks
the nearest hour, not the current one, and Python rounds exact halves to even, so the switch to
`hr_(h+1)` fell at h:30 when h+1 is even and at h:40 when it is odd. The operator's folder
`time_{3600h}` holds `hr_h` and is in force from h:00 to (h+1):00, so for 20 or 30 minutes of every
hour vehicles drove on the next hour's mean while the operator planned on the current one: 300 of
the 747 minutes from 07:00 to `end_time`. Network-wide the largest gaps were +17.8% (07:30–08:00),
−13.7% (17:30–18:00), +11.1% (16:40–17:00) and −10.4% (08:40–09:00). The error is systematic, at
the same clock times every day, so a policy could learn it from the time features.

**The fix, as `2c3e598`:** the hour is `int(t // 3600)`, clamped to **6–20**, and the loader reads
`hr_6`–`hr_20` instead of `hr_7`–`hr_20`, so 06:00–07:00 matches the `time_21600` folder too.
- **VERIFY:** only `NetworkBasic` reads `hourly_tt_dict` and computes the hour, and the reference
  engine `NetworkBasicWithStore` reaches it through `super().update_network`. True on 2026-12-30.
- The draws, the schedule and the stream are unchanged; only which hourly mean a draw is centred
  on changes. The peak/off-peak CV choice reads `t` directly and is unaffected.
- With `stochastic_tt` FALSE nothing changes.

**How Ritun verifies:**
- Unit tests in `tests/test_stochastic_tt_schedule.py` (`TestHourLookup`): every redraw on the
  600 s grid uses the hour it falls in, including h:30 and h:40; before 06:00 it uses `hr_6` and
  from 20:00 `hr_20`; the loader reads `hr_6`–`hr_20`; on the reference schedule every redraw's
  hour equals the clock hour of the operator folder in force (the check `2c3e598` ran). All five
  fail on the previous code.
- Two runs on one seed: byte-identical, apart from the log and the timer columns of
  `3-0_op-dyn_atts.csv`. Env-driven greedy equals stock greedy on the new code.
- Not the byte gate: this changes simulation output, so it joins the one-time re-establishment
  (After Phase 2, step 1).

**Commit:** `RL-GYM: centre each travel-time draw on the current hour's mean`

---

### P2.23 — Turn the rider decline model off

*Added on 2026-12-31 at Ritun's request, after Phase 2. Not started.* The first of four items,
P2.23–P2.26, that redesign how riders cancel; they run in this order (P2.24 was later dropped).
Background is in the
progress log, in the entries "Open item: the rider decline model may have to be turned off" and
"Finding: the diffusion cancellation model's pattern under the committed config" (both
2026-12-31). It turns off a mechanism that §2.5 says not to disable. Ritun made it a work item, so
that rule does not apply to it.

**Files** (expected; confirm when starting):
`studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`,
`tests/test_rl_gym_rolling_stats.py`; `docs/SDPDP_GYM_SPEC_v2.md` (§2.3, §2.5, §2.8, §5.2, §6,
After Phase 2), `docs/RL_GYM_PROGRESS.md`

**Why.** Rider decline is not one of the four uncertainties the study is about: travel time,
service time at stops, no-shows and post-match cancellation. Under `logit` it removes about 91
riders a day on the reference day before they put any load on the fleet, and it screens out
the riders most likely to cancel later. With declines off, every "no" from a rider is a
post-match cancellation, which P2.25 and P2.26 redesign.

**The change.**
- Config: `rider_decline_model` goes from `logit` to `none`. The `logit` and `ramp` parameters
  stay in the file, unread. The file's CRLF line endings are kept.
- Code: none. `none` is already implemented, is the default, and takes no random draw.
- **The decline machinery stays in place, inert** (Ritun, 2026-12-31). The §5.2 features
  `declines_30/60` and `zone_declines_30/60` stay in the observation and read zero, so the
  observation length and contract do not change. `w_decline` stays in §6.1 and never fires.
  `ramp` and `logit` stay selectable.
- Spec:
  - §2.5: "Do not disable, seed-freeze, or short-circuit any of these" no longer covers rider
    decline, which is off by decision (P2.23).
  - §2.3: the reference config selects `none`. The paragraph on choosing the `logit` values stays
    as a record.
  - §2.8: `rider_decline_model` becomes `none` in the parameter table.
  - §5.2: the decline features read zero under the reference config.
  - §6: `w_decline` cannot fire under the reference config, so research question 2's implicit
    ETA threshold is no longer "partly set by `w_decline / w_reject`".
- **VERIFY:** `_check_rider_decline_config` accepts `none` while the `logit` and `ramp`
  parameters are still in the config.
- **VERIFY:** nothing besides `choose_offer` reads `rider_decline_model`, and nothing assumes
  that a decline happens. `kpis.py`'s decline rate is 0 / offers made, which is valid.
- The global random stream: `logit` draws on every offer and `none` on none, so every later draw
  shifts. Simulation output changes, so the change joins the one-time re-establishment.

**Decisions for Ritun before changing anything:**
1. **`test_all_four_streams_see_events`** asserts that declines are greater than 0 on the
   reference config. The test checks the tracker's decline stream, not the config. Recommended:
   its test class sets `logit` in memory, so the stream stays tested in case declines come back.
   The alternative is to assert 0 declines.
2. **The weight sweep** (After Phase 2, step 2) lists `w_decline`, which cannot fire with
   declines off. Drop it from the sweep, or leave the sweep's design until it is settled.

**Verification:**
- Reference day, seeds 42–51, stock greedy: 0 declines, and offers accepted equal offers made.
  The code and the rest of the config have not changed since the what-if of 2026-12-31, which
  set the same key in memory, so each run must be byte-identical to `whatif_no_decline_s42` …
  `_s51`, apart from the log and the timer columns of `3-0_op-dyn_atts.csv`.
- Env-driven greedy equals stock greedy.
- The test suite passes, `test_all_four_streams_see_events` as decided above.
- Not the byte gate: this changes simulation output, so it joins the one-time re-establishment
  (After Phase 2, step 1).

**Commit:** `RL-GYM: turn the rider decline model off in the reference config`

---

### P2.24 — Re-time every vehicle plan every ETA update — **DROPPED by Ritun; do not start**

**Dropped on 2026-12-31, before any code** (progress log: "P2.24 — PAUSED", its addenda, and
"P2.24 — DROPPED"). The text below is kept as a record and is not to be implemented.
- **Its VERIFY line on `update_plan` did not hold.** A forced update also locks the first stop
  and sets its start time. Through `update_tt_and_check_plan(keep_feasible=True)` it also sets
  `infeasible_locked` on every stop up to the last one that breaks a time limit. Over ten seeds
  that would have skipped about 31 pickup positions a day on plans that were on time, for about
  22 of 445 requests. Almost all of these locks come from the ride-time limit, not the wait limit.
- **Today's updates turned out to be fresh enough.** A waiting rider's stored pickup is re-timed
  at leg ends, boarding starts and insertions into the vehicle, every 62 s at the median. It is
  within 1 min of a fresh re-timing for 87% of waiting time and within 2 min for 96%.
- **The one gap is an overdue vehicle**, whose stored pickup is already past (3.4% of waiting
  time). P2.25 covers it with the overdue rule.

*Added on 2026-12-31 at Ritun's request, after Phase 2; the second of P2.23–P2.26. Not started.*
It changes the expected pickup time the diffusion cancellation model reads, which §10 otherwise
puts out of scope. Ritun made it a work item, so that line of §10 does not apply to it. It does
not reroute or reassign anything; §10's "rerouting or reassignment of already-committed plans"
stays out. Only planned times are recomputed.

**Files** (expected; confirm when starting): `src/FleetSimulationBase.py`, `src/misc/globals.py`,
`studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`, a new
`tests/test_plan_retiming.py`; `docs/SDPDP_GYM_SPEC_v2.md` (§2.2, §2.5, §2.8),
`docs/RL_GYM_PROGRESS.md`

**The problem: a waiting rider's ETA is re-timed only at events.** The ETA is the assigned
plan's `pax_info[0]` (`PoolingIRSOnly._return_expected_pickup_time`). The plan is re-timed by
`VehiclePlan.update_tt_and_check_plan` in two cases:
- when the vehicle finishes a leg or a stop (`receive_status_update` with passed legs);
- when a request is inserted into that vehicle.

Between those events the time stays fixed. A vehicle running late on a long leg keeps showing
its riders the old time until it arrives somewhere. `inform_network_travel_time_update` does
nothing for this operator, so the hourly change of `operator_exp_tt` does not re-time plans
either. Delays from travel time and stop durations therefore reach riders late and in jumps.

**The fix: switch on FleetPy's existing forced update.** `update_sim_state_fleets(last, next,
force_update_plan=True)` passes `force_update=True` to every vehicle's `receive_status_update`.
That calls `VehiclePlan.update_plan` with no passed legs, which re-times the plan from
`veh_obj.pos` at `sim_time` on the operator's travel times. `move_along_route` updates vehicle
positions mid-edge every step, so a vehicle behind its plan shows up as late at the next
re-timing. Nothing passes `True` today.
- A new key, `retime_plans_on_eta_update`, with a `G_` constant in `globals.py`. Absent means
  FALSE, which is today's behaviour. When TRUE, `FleetSimulationBase.update_sim_state_fleets`
  forces the update whenever `next_time` falls on the `ETA_update_interval` grid from
  `start_time`. Placing it there means both step loops (`ImmediateDecisionsSimulation.step` and
  `RLImmediateDecisionsSimulation.step`) and the post-`end_time` tail get it from one place.
- Reference config: `retime_plans_on_eta_update` TRUE, and `ETA_update_interval` from 20 to 10,
  i.e. every step (Ritun, 2026-12-31: "try 10 s").
- The step order (§2.2) is unchanged. The fleet update, now with re-timing, comes first and the
  cancellation check fourth, so riders read the re-timed plan in the same step.
- The rider, the operator and the agent see one ETA. The quotes for new riders and the §5.2
  features `lateness_pre`, `lateness_post` and `added_pickup_delay` come from the same plans, now
  up to date.
- **VERIFY:** `update_plan` with no passed legs changes only planned times and the feasibility
  flag, never stops, their order, locks or assignments. Its `keep_time_infeasible` defaults to
  TRUE (true on 2026-12-31), so a plan whose rider is already late stays assigned.
- **VERIFY:** on the forced path, `PoolingIRSOnly.receive_status_update` changes no state other
  than `pos_veh_dict`, which it already updates every step.
- **VERIFY:** re-timing draws no random number, so the global stream does not move.

**Effects to measure and report.** Reference day, seeds 42–51, stock greedy, against P2.23's
runs:
- runtime per episode;
- how ETAs move: per waiting rider, the number and size of ETA changes, and how many are seen
  before the vehicle's next stop;
- the operator's behaviour: offered waits, rejections and no-candidate requests, served riders,
  mean wait, fleet km. Insertions that would make a late vehicle later are expected to be
  refused sooner;
- cancellations under the current diffusion model. A small effect is expected, since it
  decides within about 40 s of the request.

**Decision for Ritun:** if runtime is too high, re-time every 20 or 30 s instead. That is config
only.

**Verification:**
- Unit tests in `tests/test_plan_retiming.py`. A vehicle held on an edge: with the switch on,
  its waiting riders' planned pickup rises at each re-timing; with it off, the time stays fixed
  until the leg ends. With the switch on, a plan's stops, order and assignments are unchanged.
- Switch absent or FALSE: output byte-identical to P2.23's code, in both step loops.
- Two runs on one seed: byte-identical, apart from the log and the timer columns of
  `3-0_op-dyn_atts.csv`. Env-driven greedy equals stock greedy.
- Not the byte gate (After Phase 2, step 1).

**Commit:** `RL-GYM: re-time every vehicle plan from its position at each ETA update`

---

### P2.25 — Diffusion model on the remaining wait, with a broken-promise term

*Added on 2026-12-31 at Ritun's request, after Phase 2; the third of P2.23–P2.26 (P2.24 was
dropped). Not started.*
It modifies the diffusion cancellation model, which §10 otherwise puts out of scope. Ritun made
it a work item, so that line of §10 does not apply to it.

**Files** (expected; confirm when starting): `src/demand/TravelerModels.py`
(`RequestBase.decision_model`, the per-rider record), `src/FleetSimulationBase.py`
(`_check_request_cancellations_diffusion_model`), `src/misc/globals.py`, a new
`tests/test_diffusion_model.py`; `docs/SDPDP_GYM_SPEC_v2.md` (§2.5), `docs/RL_GYM_PROGRESS.md`

**The model now** (progress log, 2026-12-31). The rider judges `w` = planned pickup − request
time, and each 0.05 s tick does `x ← ρx + q(w) + N(0, σ²)`. Reaching +80 keeps the ride for
good; reaching −80 cancels it. A deadline 30 s after the request cancels the ride if
`x < −7`. Every decision falls within 30–40 s of the request, nothing later in the wait can
cause a cancellation, and the result is in effect a cut-off at about 1,125 s.

**The revised model** (agreed with Ritun, 2026-12-31). It runs for each accepted rider who is
waiting and is not a no-show, from the request until boarding starts:

```
fixed at the quote:        P_q  = rq_time + quoted wait
read at each ETA update:   P(t) = planned pickup in the assigned plan
every tick of dt:
  E = max(P(t), t)              the rider's ETA: never in the past (overdue rule)
  R = E − t                     remaining wait, t being the tick's own time
  L = max(0, E − P_q)           lateness against the quote
  W = R + β·L                   effective wait
  q = q(W)                      +1 up to w1, linear to −1 at w2, −1 beyond (shape unchanged)
  x ← ρ·x + q + ε,  ε ~ N(0, σ²),  x = 0 at the request
  cancel when x ≤ θ
```

- **The ETA is today's plan time.** The operator re-times a plan at the vehicle's leg ends,
  boarding starts and insertions into it, as today; nothing re-times it in between (P2.24 was
  dropped). Measured on 2026-12-31: a stored pickup changes every 62 s at the median, and is
  within 1 min of a fresh re-timing for 87% of waiting time and within 2 min for 96%.
- **Overdue rule** (Ritun, 2026-12-31, when P2.24 was dropped). When the stored pickup time has
  passed and the vehicle has not arrived, which is 3.4% of waiting time, the rider's ETA is
  "now". The remaining wait is then 0 and the lateness grows with the clock, so a late vehicle
  that nothing has re-timed still makes the rider more likely to cancel, not less.
- **No credit for early pickups.** Below the quote, `L = 0` and only the shorter wait counts.
- **Lateness is current.** It is measured against the original quote at every tick, so a
  vehicle that makes up time also removes the penalty. Riders react to decreases as well as
  increases.
- **No final keep and no deadline.** The rider reconsiders until boarding starts, and
  `x ≤ θ` is the only way the walk ends early.
- Unchanged: the walk still computes the ticks of the coming step at the step's start, and the
  noise still draws from the global stream (Ritun, 2026-12-31).
- The quote is the rider's own offer, `t_wait` (`G_OFFER_WAIT`). **VERIFY:** for every accepted
  rider it equals the operator-side quote that `observers.quoted_pickup_time` reads
  (`prq.offer.offered_waiting_time`), so the rider and the agent's lateness features use one
  promise.

**Config.** New keys get `G_` constants. Absent, they reproduce today's model draw for draw:
- `gdm_wait_measure`: `total` (the default, today's `planned pickup − rq_time`, read as it is,
  without the overdue rule) or `remaining` (`R` above). The lateness `L` always uses the
  overdue-rule ETA `E`. It only counts when β > 0, so the defaults stay draw for draw.
- `gdm_broken_promise_weight` (β ≥ 0): defaults to 0.
- `decision_threshold_upper` and `max_decision_time`: absent or empty means off, i.e. no final
  keep and no deadline, so `max_dec_time_def_state_lower_bound` goes unread. When set, they
  behave as now.
- Refused at demand load, as `_check_rider_decline_config` does for declines: an unknown wait
  measure, and a β that is negative or not a number.

**Records.** Each rider's quoted pickup, largest lateness and effective wait at the decision are
added to `1_user-stats.csv`, so the fit can see what drove each cancellation.
- **VERIFY:** no reader of `1_user-stats.csv` (`kpis.py`, `output_integrity`, `evaluate.py`,
  `callbacks.py`) requires an exact set of columns.
- §5.2's rule stands: no observer reads these or any other diffusion-model attribute.

*(Until P2.24 was dropped, this item proposed refusing `gdm_wait_measure = remaining` unless
P2.24's re-timing was on, for the overdue case. The overdue rule above replaces that.)*

**Verification:**
- Unit tests in `tests/test_diffusion_model.py`. They call `decision_model` directly on scripted
  ETA paths with a fixed seed:
  - new keys absent: the same state path and decision as the previous code, draw for draw;
  - `remaining` with an unchanged ETA: `W` falls by `dt` per tick and is 0 at pickup;
  - an ETA above the quote adds `β·L`, one below the quote adds nothing, and a recovered delay
    lowers `W`;
  - an overdue vehicle (stored pickup in the past): `R` is 0, and `L` grows by `dt` per tick;
  - with no final keep, a rider whose state passed +80 still cancels after a large ETA rise;
    with no deadline, the walk continues past 30 s;
  - on paired seeds, a larger delay never lowers the chance of cancelling;
  - the config refusals.
- New keys absent: reference-day output byte-identical to P2.23's code. Two runs on one seed are
  byte-identical, and env-driven greedy equals stock greedy.
- The reference config does not switch to the new model in this item, because unfitted
  parameters mean nothing. P2.26 switches it.
- Not the byte gate (After Phase 2, step 1).

**Commit:** `RL-GYM: diffusion model on the remaining wait, with a broken-promise term`

---

### P2.26 — Fit the diffusion model to design targets, and test it across demand levels

*Added on 2026-12-31 at Ritun's request, after Phase 2; the last of P2.23–P2.26 (P2.24 was
dropped). Not started.*
It changes the diffusion cancellation model's parameters, which §10 otherwise puts out of scope.
Ritun made it a work item, so that line of §10 does not apply to it.

**Files** (expected; confirm when starting):
`studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`, a fitting script (see
decision 1); `docs/SDPDP_GYM_SPEC_v2.md` (§2.3, §2.5, §2.8, the stale references to the old wait
bounds), `docs/RL_GYM_PROGRESS.md`

**These are design targets, not a calibration** (Ritun, 2026-12-31). Ritun considers the real
cancellation data in `calibration_project` unreliable. The simulator need not match the real
service, but it must be reasonable, so that all four uncertainties show. The decision should
depend strongly on the wait and on changes in it, without becoming a fixed cut-off.

1. **ETA never changes**: the chance of cancelling before pickup.

   | Quoted wait (min) | 5 | 10 | 15 | 20 | 25 | 30 | 35 |
   |---|---|---|---|---|---|---|---|
   | Cancel | ≤ 1% | 3% | 10% | 30% | 65% | 90% | 97% |

2. **Timing, ETA never changes:** median 3–5 min from the quote to the cancellation; at most 10%
   of cancellations within the first minute; at most 5% in the last 2 minutes before pickup.
3. **Broken promise.** A rider quoted 10 min whose ETA rises 10 min at minute 3: about 55% cancel
   (against 30% for a 20-min quote), median 2–5 min after the rise. With a 5-min rise at minute
   3: about 13% (against 10% for a 15-min quote).
4. **Improvement.** A rider quoted 25 min whose ETA falls to 15 min at minute 2: at most 25%
   cancel, counting those who cancelled before the fall.

*(Relaxed by Ritun on 2026-12-31, option A, after step 1 found no parameter set meeting every
target: the 5-min rise was "about 20%", the reaction "2–4 min" and the improvement "at most 20%".
A broken-promise term proportional to the lateness cannot make a 5-min rise count relatively more
than a 10-min one. Faster reaction and the improvement case both need a shorter memory than the
constant-ETA curve allows. Progress log, "P2.26 — PAUSED".)*

*(Then lowered by Ritun, option 2, 2026-12-31. The fitted model gave 17.9% on the reference day
and 26.4% on the busiest training day, which is on the high side. Both wait bounds were moved
3 min later and every other fitted value kept. The design targets above therefore hold with every
wait 3 minutes later; for example, 10% at a quoted 18 min instead of 15. `dev/fit_diffusion_model.py
report --shift-min 3` checks that. Progress log, "P2.26 reopened".)*
5. **Whole system.** Reference day, declines off, stock greedy, 10 seeds: 10–20% of accepted
   riders cancel. As a check, at least a quarter of cancellations come after an ETA rise of 3 min
   or more since the quote.

A target is met within 3 percentage points, or 1 point where the target is 5% or less. If no
parameter set meets them all, report the closest set and which targets conflict; Ritun decides.

**Fitted:** `waiting_time_lower_bound` (w1), `waiting_time_upper_bound` (w2),
`decision_feedback_rate` (ρ), `random_term_variance` (σ²), `decision_threshold_lower` (θ) and
`gdm_broken_promise_weight` (β). **Fixed:** `diffusion_model_time_step` 1 s,
`gdm_wait_measure = remaining` with the overdue rule, and no upper threshold and no deadline.
Plans are re-timed at the vehicle's events, as today (P2.24 was dropped), so step 1's scripted
ETA paths should include the stepwise updates riders actually see: a stored pickup that changes
about every minute and sometimes falls into the past. `ETA_update_interval` is decision 3.
`waiting_time_upper_bound` becomes a fitted model parameter, no longer tied to
`op_max_wait_time`, which settles one of Ritun's two questions of 2026-12-30.

**Step 1, offline.** Run the walk alone, as P2.25 codes it, on scripted ETA paths for targets
1–4, with 20,000 paths per scenario. A vectorised copy is allowed if it is first shown to match
`decision_model` draw for draw on a sample.

**Step 2, reference day.** Switch the reference config to the fitted model. Run stock greedy
over 10 seeds and report:
- target 5;
- the chance of cancelling by offered wait in the simulation, against step 1's curve;
- the timing of cancellations;
- the share of cancellations that follow an ETA rise, and the share that follow a same-step push;
- served riders, mean wait and fleet km, against P2.23's runs.

**Step 3, demand variation** (Ritun, 2026-12-31: the final model is tested beyond the reference
day). Only training days are used, so the 12 validation and 14 test days (P2.17) stay untouched:

| Day | Weekday | Requests | In the training corpus |
|---|---|---|---|
| 2024-04-16 | Tue | 356 | quietest |
| 2024-01-09 | Tue | 406 | 10th percentile |
| 2024-09-18 | Wed | 456 | median |
| 2024-10-31 | Thu | 554 | 90th percentile |
| 2024-06-06 | Thu | 634 | busiest |

Run 10 seeds each, stock greedy, declines off. Per day, report:
- the cancellation share against demand;
- what drives the cancellations: the quoted wait, delays after the quote, or same-step pushes;
- served riders, mean wait and fleet km.

The model needs a change if the share runs away on busy days (well over 20%), almost vanishes
on quiet days, or does not rise with demand. Report and stop: Ritun decides whether the model
needs changes.
- **VERIFY:** how stock greedy loads a `corpus/` day (P2.4's sweep did it).

**Decisions for Ritun before starting:**
1. **The fitting script:** commit it under `dev/`, since it sets reference values, or keep it
   git-ignored with its data like P2.21 Part 1. Recommended: commit it.
2. **`wait_normalizer_s`** stays open (2026-12-30). It should be set before any training on the
   new behaviour, but this item does not need it.
3. **`ETA_update_interval`**, how often a rider reads the plan: **decided, 10 s** (every step;
   Ritun, 2026-12-31). The reference config moves from 20 s in this item. It costs nothing and
   removes up to 10 s of extra staleness.

**Verification:**
- The targets table, fitted against target, and the per-day table.
- Two runs on one seed: byte-identical. Env-driven greedy equals stock greedy.
- Not the byte gate (After Phase 2, step 1).

**Not in this item: rider-to-rider differences.** Each rider's own tolerance is on hold (progress
log, "Open item: rider-to-rider differences in the cancellation model, on hold", 2026-12-31).

**Commit:** `RL-GYM: fit the diffusion cancellation model to design targets`

---

### P2.27 — Correlated travel-time variability

*Added on 2027-01-01 at Ritun's request, after Phase 2, and rewritten the same day as a minimal
model: one shared factor per H3 cell with a short memory, one link-CV pair for every road, and
redraws every 5 minutes. DONE on 2027-01-01, in the reference config since then.* It changes the
stochastic travel-time model, which §10 otherwise puts out of scope. Ritun made it a work item, so
that line of §10 does not apply to it.

**Outcome** (progress log, "P2.27 — DONE", 2027-01-01):
- **All three targets are met** on the reference day, 10 seeds:
  - the 5–10-min leg CV is 0.248;
  - log F keeps an autocorrelation of 0.47 after 20 min;
  - the mean ratio is 0.996, against 0.987 before.
- **Recent slowness now predicts.** A vehicle's slowness over the last 10 min correlates 0.30
  with its next 10 min, against 0.00 before and 0.03 without the memory. A vehicle 30% slow is
  expected to run about 8% slow next.
- **More riders run late:** 14.1% are more than 5 min late, against 10.2%, and the SD of pickup
  minus quote is 183 s, against 149 s.
- **The cancellation level did not move:** +0.13 points over P2.26's six days. So there was no
  step 3.
- **Ritun's decisions:** c_F 0.31, keep the memory, no step 3.

Background is in four progress-log entries:
- "Check: do per-link travel-time draws average out over a route?" (2026-12-31);
- "Groundwork for P2.27…" (2027-01-01);
- "Peak windows moved…" (2027-01-01), which includes the real SV Hopper trips;
- "P2.27 rewritten as a minimal model" (2027-01-01).

**Files** (expected; confirm when starting): `src/routing/NetworkBasic.py`, `src/misc/globals.py`,
a new `tests/test_correlated_tt.py`, a calibration script under `dev/`,
`studies/example_study/scenarios/constant_config_depot_cali_sc_1.csv`; `docs/SDPDP_GYM_SPEC_v2.md`
(§2.5, §2.8), `docs/RL_GYM_PROGRESS.md`, and `docs/RL_GYM_TRAVEL_TIME_MODEL.md` (its status line
and the final values)

**The problem: per-link draws average out over a route.** `NetworkBasic.update_network` redraws
every edge from its own lognormal, independently of every other edge and of the previous window.
- **A leg's CV falls with its number of links:** 0.21 for 2–5-min legs, 0.15 for 5–10 min and
  0.12 for 10–20 min (reference day, committed config).
- **The real service varies about twice as much.** In the 2024 SV Hopper trips, the CV is 0.32
  for 5–10-min legs, and about 0.2 between rides of the same origin–destination pair. Both
  include boarding and button-press noise.
- **Travel time is the weakest of the four uncertainties.** Switching its randomness off moves the
  cancellation share by only 0.4 points.
- **Raising link CVs cannot fix this.** A 6.5-min leg at CV 0.3 would need link CVs near 1.3, and
  P2.21's redraw bias grows with CV².

**Ritun's frame** (2027-01-01):
- No variation per vehicle.
- Keep the travel-time model simple.
- A somewhat realistic model that is useful for the RL study; moving a little away from the real
  behaviour is fine.

**In the trips, little of the variation is shared** between vehicles, and it does not grow with
the hour or with congestion. This design departs from that on purpose: a network-level model can
lift the leg-level error to a realistic size only through a shared part.

**The model.** At each redraw window `w`, for edge `e` in H3 cell `z(e)` (its `mid_h3_id`,
resolution 7: the 37 cells of the RL zone features, §5.2 and P2.5), with `h` the redraw's hour
clamped to 6–20 (P2.22):

```
T_e,w  = m_e,h · F_z(e),w · ε_e,w

F_z,w  = exp(σ · Z_z,w − σ²/2),           σ² = ln(1 + c_F²)
Z_z,w  = φ · Z_z,w−1 + √(1 − φ²) · η_z,w,  η ~ N(0, 1); at the first redraw Z ~ N(0, 1)
φ      = 0.5 ^ (I / H)                     I = sto_tt_update_interval, H = the half-life
ε_e,w  lognormal, E[ε] = 1, CV c_L: the peak or off-peak link CV by the redraw time
```

- **`m_e,h · ε_e,w` is today's draw.** The only change to it is that one CV pair can replace the
  file's per-edge `peak_cv`/`offpeak_cv`.
- **Both factors have mean 1 and are independent**, so the hourly means are preserved. The
  operator keeps planning on `operator_exp_tt`, unchanged.
- **F is shared by every edge of a cell within a window.** So it does not average out along a
  route.
- **The memory is set as a half-life**, so φ follows the interval. At 5-min redraws with a
  20-min half-life, φ = 0.841 per redraw: a slow cell keeps half its slowness (in log terms) after
  20 min, a quarter after 40.
- **The peak windows** are those of §2.5 (08:00 up to 10:00 and 15:00 up to 18:00, since
  2027-01-01). With 5-min redraws, the peak draws run 08:00–09:55 and 15:00–17:55.
- **The draw order is part of the contract.** At each redraw, the 37 `η` come first, for the
  cells in sorted `mid_h3_id` order, then the edges as today. All draws use the global
  `np.random`. Without the shared factor there are no extra draws.

**Values** (in the reference config since 2027-01-01):

| setting | value |
|---|---|
| `sto_tt_update_interval` (existing key) | 600 → **300** s |
| shared factor | one per H3 cell |
| c_F | **0.31** (Ritun, after step 1 gave 0.313; the 2027-01-01 preview said 0.304), one value for all hours |
| half-life H | **1200** s (20 min) |
| link CV c_L, every road | **0.3** peak, **0.2** off-peak |

**How links correlate along a route.** Two traversals in one cell and one window correlate at
`c_F² / (c_i · c_j)`, where `1 + c² = (1 + c_F²)(1 + c_L²)`. Further apart in time, the shared part
keeps `0.5^(minutes / 20)` of that (in log space). In different cells they are independent.

| two links | peak | off-peak |
|---|---|---|
| same cell, same window | 0.49 | 0.69 |
| same cell, 10 min apart | 0.34 | 0.48 |
| same cell, 20 min apart | 0.24 | 0.34 |
| different cells | 0 | 0 |

- **A route splits into stretches, one per cell.** A typical 5–10-min leg has about 21 links in
  2 cells, and keeps 0.78 of c_F.
- **Consecutive legs in the same area stay linked through the memory.**
- **Two vehicles in one cell share its factor.** On the same edge in the same window they get
  the same time, as today.
- **Accepted simplifications:**
  - cell borders are hard;
  - both directions share a factor;
  - motorways and local streets in one cell share it;
  - the links' own noise, not shared congestion, carries the peak's extra variability, so links
    correlate less in the peak than off-peak.

**What still sets the road groups apart** with one CV pair:
- their hourly means, which give each group its own speed and its own timing of congestion;
- the size of the swing in seconds per km: at 17:00, 28 s on motorways, 42 s on arterials and
  50 s on residential streets;
- how much routes use them;
- through route geometry, how much their legs vary: 5–10-min legs run mostly on residential
  streets vary at 0.27, against 0.23 on motorways.

**5-min redraws, against 10:**
- **The memory is the same.** A slow area is equally predictable 10 min ahead, and the leg
  spread changes by about 1%.
- **The shared factor moves in smaller steps.** At a redraw it jumps by 0.56 × its spread,
  against 0.77.
- **Each link's own draw changes twice as often.** It has no memory, but it is under a tenth of a
  leg's variance.
- **P2.21's redraw bias**, by its formula −m c² / (2I) with the memory's partial regression, is
  about −0.48%. That is against −0.28% at 10 min and −0.84% measured for the old model. Measured
  in step 2, the mean ratio is 0.996, against 0.987.
- **Each redraw takes 34 ms,** so 150 redraws a day add about 2.5 s to a roughly 35 s episode.
- **The interval is a multiple of `time_step` (10 s)**, so no code change is needed for it.

**Why this is useful for RL:**
- With the memory, a vehicle's recent lateness predicts its next 10–20 min. The agent sees
  per-candidate `lateness_pre`/`lateness_post` and the fleet-wide `wait_gap_30/60`. Greedy,
  planning on hourly means, cannot use them.
- Without memory, the signal would end at the next redraw.
- This makes the environment more learnable than Cupertino: the trips show a shared part that is
  short-lived and at most about 0.1.
- **Measured in step 2:** the signal is moderate. Recent slowness correlates 0.30 with the next
  10 min, and a vehicle 30% slow is expected to run 8% slow next, about 50 s on a 10-min drive.

**Config.** New keys get `G_` constants. Absent, they reproduce today's model draw for draw (the
interval change itself is a config value):
- `sto_tt_shared_factor`: `none` (the default) or `cell`.
- `sto_tt_shared_cv`: c_F, ≥ 0.
- `sto_tt_shared_half_life`: H in seconds, ≥ 0. 0 means no memory (φ = 0).
- `sto_tt_link_cv_peak` and `sto_tt_link_cv_offpeak`: both or neither, ≥ 0. Set, they replace the
  file's per-edge CVs on every edge, with or without the shared factor. `edges.csv` is not edited;
  its per-group CVs stay as the network data from `calibration_project` gives them.
- Refused at load:
  - an unknown `sto_tt_shared_factor`;
  - a negative CV or half-life;
  - only one of the link-CV pair;
  - `sto_tt_shared_cv` or `sto_tt_shared_half_life` set with `none`;
  - `cell` without both of them.
- **VERIFY:** every edge has a `mid_h3_id` among the 37 cells (37 distinct on 2026-12-31).
- **VERIFY:** `update_network` is the only place the draws are made, and `NetworkBasicWithStore`
  reaches it through `super().update_network` (true in P2.22).
- The global random stream takes 37 more draws per redraw and twice as many redraws, so every
  later draw shifts. Simulation output changes.

**Switching back to the old model** is config only, with no code change:
- `sto_tt_shared_factor` absent or `none`, with `sto_tt_shared_cv` and `sto_tt_shared_half_life`
  absent;
- `sto_tt_link_cv_peak` and `sto_tt_link_cv_offpeak` absent, so the draws use `edges.csv`'s
  per-group CVs again;
- `sto_tt_update_interval` back to 600. The old draws every 300 s are not the old model;
- if step 3 shifted the wait bounds, `waiting_time_lower_bound` and `waiting_time_upper_bound`
  back to 256.4 and 1849.7;
- the peak windows stay at 28800–35999 and 54000–64799. The windows before 2027-01-01 were
  32400–43200 and 57600–68400.

**VERIFY:** P2.27 adds no observation features, so a checkpoint trained under either model runs
under the other. That is a useful robustness test, but its results are not comparable to its
training conditions.

**Targets:**
1. **Leg CV.** The actual time of a driven leg divided by its hourly-mean time, for 5–10-min legs:
   about **0.25**, in both periods (the preview gives 0.254 peak and 0.241 off-peak).
   - For a 10-min leg this means 1 in 10 takes over 13.3 min, and 1 in 10 under 7.1 min.
   - By length, the preview expects about 0.37 under 1 min, 0.34 for 1–2 min, 0.29 for 2–5 min,
     0.19 for 10–20 min and 0.15 for 20–60 min.
2. **Memory.** Each cell's log F has an autocorrelation of 0.5 after 20 min.
3. **Mean.** Actual divided by expected stays within 1% of today's (0.989). P2.21's bias should
   shrink.

**Step 1, offline.** No simulation is needed.
- Use the routes vehicles drove in the P2.26 reference-day runs.
- Draw the model along each traversal's actual times, with 5-min windows and the memory.
- Confirm c_F for target 1.

The 2027-01-01 previews computed the within-window variance only (the scripts are in
`results/cv_check_analysis/`).

**Step 2, simulation.** Reference day, stock greedy, seeds 42–51, against the committed model's
`peakwin` runs. Report:
- the leg CV by length and period, and the mean ratio;
- each cell's F autocorrelation;
- cancellation share, lateness and the spread of pickup times;
- `dev/p2_26_runs.py analyze`;
- **the predictability check:** how well a vehicle's lateness over the past 10 min predicts its
  next 10–20 min, with H = 1200 and H = 0.

Also run P2.26's five training days if the cancellation level moves.

**Step 3, the cancellation level.** More lateness will raise cancellations. If a day leaves
10–20%, follow the P2.26 recipe, shifting both wait bounds (progress log, "Record: how the
cancellation level was lowered…"). Ritun decides.

**Settled with Ritun** (2027-01-01):
- a factor per H3 cell;
- one c_F for all hours, with no congestion scaling;
- the 20-min half-life;
- one link-CV pair (0.3/0.2) on every road, through the config;
- 5-min redraws;
- the 0.25 target.

**Decided by Ritun after the steps** (2027-01-01):
- c_F 0.31 after step 1;
- keep the memory after step 2's predictability check;
- no step 3, because the cancellation level did not move.

**A finding of step 2: half-life 0 is not a neutral switch-off.**
- Without the memory (half-life 0, c_F 0.37 for the same leg CV), vehicles run 5–8% faster than
  planned at every leg length: a mean ratio of 0.93.
- The likely cause is that independent redraws of an area's factor in the middle of a leg let the
  vehicle cover more ground during fast draws. The size is not fully explained.
- So `sto_tt_shared_half_life = 0` is for tests only. Switching back to the old model removes the
  keys.

**Verification:**
- Unit tests in `tests/test_correlated_tt.py`:
  - keys absent: today's draws, draw for draw, with the same random-stream use;
  - the link-CV pair replaces every edge's CV, peak or off-peak by the redraw time;
  - F has mean 1 and CV c_F over many draws;
  - every edge of a cell gets the same F in a window;
  - cells are independent of each other;
  - the autocorrelation of log F over k redraws is φᵏ with φ = 0.5^(I/H), and is 0 for H = 0;
  - the draw order;
  - the refusals.
- `tests/test_stochastic_tt_schedule.py` still passes, with 300 s in the reference config.
- In the simulation: targets 1–3, two runs on one seed byte-identical, and env-driven greedy
  equal to stock greedy.
- **End to end, the switch-back:**
  - With the switch-back settings applied in memory (as `cv_check_analysis/run_tt_off.py` applied
    `stochastic_tt`), run the reference day on seed 42.
  - Its `1_user-stats.csv`, `2-0_op-stats.csv` and `final_state.csv` must be byte-identical to
    `results/peakwin_ref_s42`. That is stock greedy with the config of `ea57831`, made by
    `dev/p2_26_runs.py run --tag peakwin`.
  - If that folder is gone, remake it from the last commit before P2.27.
- Not the byte gate: this changes simulation output, so it joins the one-time re-establishment
  (After Phase 2, step 1).

**Not in this item:**
- P2.21 Part 2 (a vehicle keeps its draw until it leaves the edge).
- New observation features, such as a congestion feature per zone.
- Variation per vehicle (ruled out by Ritun).
- Considered on 2027-01-01 and dropped:
  - a CV scaled by congestion;
  - a motorway/other split of the unit;
  - link-CV modes;
  - correlation between neighbouring cells;
  - moving the peak/off-peak difference from the links to the shared factor. This would make peak
    links correlate more than off-peak ones (0.69 against 0.67, instead of 0.48 against 0.67,
    computed at c_F 0.30) at the same leg CVs.
- Editing `edges.csv`'s per-group CVs, which is for `calibration_project` (Ritun's).
- Checking c_F or the half-life against real traffic data.
- **Linking travel times to demand.** In the 2024 trips, busier periods run slightly slower, and
  autumn runs slower than the hourly means. The simulation uses the same hourly means every day.
  - An hour 27% busier than usual is about 2% slower.
  - A day 10% busier than its month's average is 1.3% slower.
  - September and October are 4–7% slower than the hourly means.

  This is kept as a known limitation (progress log, "Check: do busier periods have slower
  rides?", 2027-01-01). A day-level factor tied to demand could be its own item.

**Commit:** `RL-GYM: correlated travel-time variability (shared factor per H3 cell, 5-min redraws)`

---

### After Phase 2 — Ritun's steps, not work items

In this order:

1. **Stochastic travel-time routing fix** (§2.5): keep realized draws out of operator routing,
   regenerate **both** byte-gate baselines (`docs/baseline_user_stats.csv` and
   `docs/baseline_op_stats.csv`, §2.8) and the stock-greedy KPI baselines, re-run the gates and
   P2.4's sweep, and run a short training on the corrected simulator to size the weight sweep.
   *(The fix is done -- commit `c3a8f36`, followed by the uniform 600 s redraw schedule; §2.5.
   The rest of this step waits until the remaining simulation changes are in, so that the
   baselines, gates, sweep and short training are re-run once. P2.21–P2.23 and P2.25–P2.27 are
   among them; P2.24 was dropped.)*
2. **Reward weight sweep** over `w_pickup`, `w_wait`, `w_reject`, `w_cancel` and `w_decline`,
   with repositioning off, to set the weights for full-length training. Its design — the rule
   for choosing a winner, the validation days being `corpus_val/`'s 12 (P2.17), never the 14
   test days, the per-point budget from a short training run on the simulator as it will be trained, 
   since P2.15 is too short to size it — is settled then.
   *(Corrected in P2.17. This line said the validation days were "carved out of the training
   split (never the evaluation days)", which Ritun's P2.17 decision reverses: the validation
   days come out of the **held-out** 26, so the weight sweep is scored on days no policy has
   trained on. Training days could not serve: a weight setting chosen on days the policy
   trained on is chosen on memorised sample paths.)* Only ratios to `w_pickup` affect the optimal policy,
   and `VecNormalize` rescales rewards anyway. *(P2.23, Ritun 2026-12-31: `w_decline` is left out
   of the sweep while declines are off, since it cannot fire; it comes back if a decline model is
   selected again.)*
3. **Planner stop duration.** Ritun may change `op_const_boarding_time` from 300 s to 40–60 s.
   This is his decision; Claude Code does not touch it (§10).
4. **The arrival baseline's conditioning — settled in P2.18, and this step is closed.**
   *(Rewritten in P2.18. This step was "additive weekday-by-time term — an option to consider,
   not a decision taken", and it is no longer an open option: the conditioning moved, but not
   to the form named here.)*

   **What was done instead.** P2.18 **replaced** month with weekday — one mean per
   `(weekday, minute, window)`, and the `sd` re-centred on the weekday curve — rather than
   adding a weekday term on top of a month one. §8 P2.6's "Why weekday, not month" is the
   reasoning.

   **Why the additive form was rejected rather than adopted.** The form considered here was

       expected(m, wd, t, W) = mean(m, t, W) + δ(wd, t, W)

   with `δ(wd, t, W)` the mean over all 33–35 training days of that weekday of
   `c_d(t, W) − mean(month(d), t, W)`, pooled across months to keep the sample size usable. It
   predicts better than either single-factor baseline — by leave-one-training-day-out, refitting
   on the other 100 days, rms residual month-only → additive was 5.50 → **5.18** whole day and
   7.08 → **6.10** in the 14:00–17:00 band at `W = 30`; 8.15 → **7.72** and 10.69 → **9.32** at
   `W = 60`. **It keeps month in the expected curve**, and that is why it was not taken: a
   month-conditioned expectation is itself a month code in two continuous features, so P2.19's
   removal of the `month_*` one-hot would not have removed month from the observation. Prediction
   accuracy is not this feature's objective (§8 P2.6); it would have bought accuracy at the cost
   of the thing P2.18 and P2.19 exist to do.

   **The weaker variant, recorded so it is not re-proposed.** A **weekday shape scaled by month
   level** improves on month-only by the same leave-one-out rms (5.26 whole day, 6.38 in the band
   at `W = 30`) but by less than the additive term, and on the in-sample per-minute-SD metric it
   is *worse* than month-only (4.91 against 4.75). It also keeps month. **Those two metrics are
   not comparable to each other** — one is an rms over every day-minute residual, the other a
   per-minute SD averaged over the day — so do not read 5.18 against 4.75.

   P2.18 rebuilt `arrival_baseline.csv` and `corpus_manifest.json`, changed `baseline_hash`, and
   invalidated everything trained against the old baseline (trap 16) — which is why it was done
   before full-length training rather than during it, and why it carries the checkpoint guard
   that refuses an older policy outright.
5. **Turn on stock repositioning.** It needs a FleetPy zone system and forecast inputs.
6. **Regenerate both baselines**: the two byte-gate files — keeping the current ones under new names,
   so the repositioning-off configuration stays testable — and the stock-greedy KPI runs. A
   single training run at the swept weights then checks that they carry over.
7. **Per-episode timing in the training log — a diagnostic fix, not a simulation change.**
   `EpisodeLogCallback._log_episode` measures an episode's wall clock as the gap between
   consecutive episode completions on that worker, so **an evaluation or a PPO update landing
   inside an episode is charged to that episode**: `episode/wall_seconds` comes out inflated and
   `episode/steps_per_second` deflated for whichever episodes straddle a pause. Measured in
   P2.15: mean 87.7 s against a median of 65.5 s over 47 episodes with three evaluations, and
   **2.56 steps/s against a true 10.47** in a truncated run where nearly every episode straddled
   one.

   It touches only those two logged diagnostics — never the reward, the policy, the day rotation
   or any gate — which is why P2.15 left it in place and reported around it, deriving throughput
   from the pause-free rate instead (`src/rl_gym/tools/phase2_run.py` times its own callback
   gaps, and the two figures agreed to 0.3%). The fix is to measure an episode's own elapsed time
   **inside the env**, where its start and end are known, and surface it through
   `episode_summary()` rather than differencing completion times in the callback.

   Wanted **before step 8**, not after: a full-length run is the case where the artifact is
   worst, since evaluations recur throughout and the per-episode throughput log is what would be
   read to size later runs. Cheap, and independent of every other step here.

8. **Full-length training** (~7,000 episodes). **Requires P2.16.** Until each checkpoint carries
   its own statistics, every checkpoint but the newest is unusable for evaluation or resume —
   which is most of what a 7,000-episode run produces.

Steps 1, 3 and 5 change the simulation. They invalidate every earlier baseline comparison, and the
gates must be re-established against the new baselines. Step 4 changes no simulation output, but
it rebuilds an observation artifact and so invalidates any policy trained against the old
baseline; it is cheap to do before training and expensive to do during it. Step 7 changes neither:
it corrects what the training log records about itself.

---

## 8a. Environment note — import numpy first (temporary workaround)

**Every Phase 2 entry point — training and evaluation scripts, test files and notebooks — must
`import numpy` before importing `torch`, `stable_baselines3`, `sb3_contrib`, `ax` or anything
that pulls them in.** Otherwise the process dies immediately:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
Abort trap: 6
```

`torch` is pip-installed (`pypi_0`) while `numpy` and `scipy` come from conda-forge, so two
copies of `libomp` are linked and whichever loads second raises. Measured: `import torch` alone
aborts, `import stable_baselines3` alone aborts, `import torch, numpy` aborts;
`import numpy, torch` and `import numpy, stable_baselines3` are fine. The condition is present
in **both** `fleetpy_rl` and `fleetpy_Ax_client`, so it predates and is independent of the RL
work.

**Do not set `KMP_DUPLICATE_LIB_OK=TRUE`.** The OpenMP message itself warns it "may cause
crashes or silently produce incorrect results", and anything that perturbs the numeric stack
invalidates `baseline_user_stats.csv` and every byte-for-byte gate behind it. Import order
carries no such risk.

**This is a workaround, not the design, and it stays for all of Phase 2.** The proper fix —
installing `torch` from conda-forge so a single OpenMP runtime is linked — is P2.0, which Ritun
has deferred. If he revisits it, it is followed by **re-running the P1.10 gate**: if the gate
still matches, the import-order workaround comes out; if it does not, that is itself the
finding, and the current environment still works.

**How the ordering reaches the workers — via forkserver, not spawn.** `mp`'s default start
method on macOS is `spawn`, but `SubprocVecEnv` overrides it: it picks **`forkserver`** whenever
that is available, falling back to spawn only otherwise. Measured under P1.11:
`venv.processes[0]._start_method` is `forkserver`.

That changes the mechanism, though not the conclusion. `multiprocessing/forkserver.py` sets
`self._preload_modules = ['__main__']` by default and SB3 never overrides it, so the forkserver
process **imports the entry script once** — `forkserver.py` calls
`spawn.import_main_path(main_path)` — and every worker is then **forked from that image**.
Workers do not each re-import `__main__`. The numpy-first ordering is therefore established
exactly once, in the forkserver, and inherited by every worker.

The `if __name__ == "__main__":` guard is still required, for a reason specific to this path:
the preload *executes* the entry script top to bottom, under `run_name="__mp_main__"`
(`spawn.py`). Without the guard, `main()` would run inside the forkserver process itself.

**The "construct envs inside `_init()`" rule in P1.11 is unaffected and rests on something
else.** SB3 passes `CloudpickleWrapper(env_fn)` as a `Process` argument, so whatever crosses
the process boundary must pickle. A pre-constructed env holding a routing engine and open file
handles cannot, under forkserver or spawn alike. That requirement is about picklability, not
about how `__main__` is imported.

**A test module that spawns `SubprocVecEnv` must preload `numpy` by name, because the
`__main__` mechanism above does not work for it** (found in P2.12). Under
`python -m unittest …`, `__main__` is unittest's own `__main__.py`, so the default
`preload = ['__main__']` establishes no numpy-first ordering in the forkserver — and it would
execute `unittest.main()` inside the forkserver process, re-entering the suite. Measured: the
three wrapped-venv classes in `tests/test_rl_gym_train.py` died in `setUpClass` with
`OMP: Error #15 … Abort trap: 6` under `-m unittest` while passing when the same file was run
as a script. The fix is one line before any venv is built:

```
import multiprocessing as mp
mp.set_forkserver_preload(["numpy"])
```

The forkserver then has numpy loaded before any worker forks from it, and nothing re-enters the
test runner; both invocations pass. Keep that call, and its comment, at the top of any test
module that builds a `SubprocVecEnv`. **Scripts keep relying on the `__main__` preload** —
`train_sdpdp.py` is run as a script and needs no change.

**An alphabetising linter or `isort` run will reintroduce a hard crash.** The import site
carries a comment saying so; keep it.

---

## 9. Known traps

1. **`create_or_empty_dir` deletes results.** Two workers sharing a `scenario_name` silently
   erase each other. Covered by P1.9.

   **With `skip_output` on, the env's output directory *is* the reference run's.** P1.9's
   `_apply_episode_scenario_name` returns early when output is skipped, so
   `sim.dir_names["output"]` then points at
   `studies/example_study/results/example_depot_time_pool_irsonly_rs_42/` — the directory the
   two committed baselines came from. Nothing is *written* there in that mode, which is the
   whole point of the flag, and that is exactly what makes it easy to miss: any tool or test
   that tidies up after itself by removing `sim.dir_names["output"]` deletes the reference run
   whenever `skip_output` is on. **This happened once, in P2.14**, in a new test's
   `addCleanup`. Both baselines survived — being committed in `docs/` is why they exist — and
   §2.8's rerun restored the directory byte for byte, but the lesson is cheap to keep: clean up
   an episode's directory **only when `sim.scenario_name != scenario_parameters[G_SCENARIO_NAME]`**,
   which is true exactly when P1.9 made the name unique, and assert the equality case implies
   `skip_output` so a future variant fails loudly instead of deleting results.

   **P2.14 guards the other direction in code**: `evaluate.guard_output_dir` raises before a
   simulation is constructed if a run's `scenario_name`, or its resolved output directory, is
   the scenario row's own. The row's name *is* the reference run's, so a baseline run that
   forgot its override would otherwise hand that directory to `create_or_empty_dir`.
2. **Global RNG.** `random.seed` / `np.random.seed` in `__init__` are process-global. This is
   why `DummyVecEnv` is forbidden.
3. **Logging handler accumulation.** Covered by P1.2. *(And since P2.20, with output on, by
   `RLImmediateDecisionsSimulation.__init__`, which gives each episode its own log and closes
   the handler it replaces; see §8 P1.2.)*
4. **`record_boarding` does not call `record_user`.** Pickup needs its own callback. This is
   the single most likely thing to get wrong in P1.7.
5. **`user_request` returns `None`.** The offer comes from `get_current_offer(rid)`. Do not
   change the return type.
6. **Six paths reach `record_user`, one of them success.** Operator rejection, no-candidate
   rejection and rider decline all arrive via `FleetSimulationBase._rid_chooses_offer`
   calling `demand.record_user` directly — not via `Demand.user_cancels_request`, which is
   dead code (§2.4). Successful alighting arrives there too. §6.4 gives the classification
   order; there is no fallback to rider decline.
7. **`self._started` in `FleetSimulationBase.run()`.** Each episode needs a fresh simulation
   object. Never re-run an existing one.
8. **`op_max_wait_time` is 1500 in the reference scenario, not 4200.** The two constant
   config files in `studies/example_study/scenarios/` disagree on this and on fleet size,
   end time, and detour factor. Several normalizers depend on it. Read every such value from
   `scenario_parameters`; never hardcode one.
9. **Reservation requests bypass the decision point.** Count them, or P1.10's step-count
   sanity check will fail confusingly.
10. **Do not re-sort the candidate list.** It arrives sorted by `delta_cfv` from
    `insertion.py` line ~569. Re-sorting with any tie-break changes which vehicle wins on
    tied costs and breaks P1.3, P1.4 and P1.10.
11. **Generator finalisation.** `generator.close()` raises `GeneratorExit` inside the
    simulation. Make sure the `finally` block is safe when the episode did not run to
    completion.
12. **The action mask and the `is_valid` observation feature must come from one source.**
    Both answer the same question — which of the `K` candidate slots is occupied — so both read
    `spaces.candidate_slot_validity` (P1.5). Computing them independently lets them drift, and
    **nothing would raise**: the policy would either see a valid slot it cannot select, or be
    able to select a slot the observation labels as padding, and training would quietly
    optimise against a misreported action set. The likely way this gets reintroduced is a later
    "simplification" of `is_valid` to an inline `k < len(candidates)` in `CandidateObserver`
    (P1.6), which looks equivalent and is the same expression the shared function evaluates —
    until one side changes.
13. **One classifier for reward and statistics.** `RewardTracker` and `RollingStatsTracker`
    must label every exit — decline, post-match cancellation, no-show, rejection,
    no-candidates — with the same §6.4 ladder, from one function. Two copies drift and nothing
    raises: the reward would charge as a decline what the statistics count as a cancellation.
14. **Observation code never mutates simulation state.** Read `veh_plans[vid]`; never re-time,
    reassign or edit it — re-time copies only (§5.2). Never write a `PlanRequest` field, such as
    `t_pu_latest`, to compute a feature: that changes insertion feasibility for every later
    request. Leave no new entries in the routing cache either (§5.2, exception (b)): until the
    §2.5 defect is fixed, a cached route changes what later planning reads. The P1.10 gate re-run
    in each observation item is what catches a violation. *(The §2.5 defect is fixed since
    `c3a8f36`; the cache rule stays, harmlessly.)*
15. **`crs.info` carries no comment.** It is read raw into `self.crs` and handed to pyproj, so
    §0's `# RL-GYM:` rule cannot apply to it. The change is recorded in §2.10 and its commit
    message instead.
16. **Artifacts are tied to the frozen corpus.** P2.6's manifest stores `corpus_hash`, computed
    over the training files' names and contents, and from P2.9 on the env raises at construction
    when `corpus/` no longer matches. A baseline computed
    over a different set of days produces plausible-looking anomalies that are simply wrong.
    **From P2.11 the manifest's `baseline_hash` is verified too**, against the baseline's parsed
    rows, so the other half of the pair cannot drift either: a baseline rebuilt or hand-edited
    without its manifest, or a manifest restored over a newer baseline, stops the env instead of
    feeding the policy expectations the corpus never produced. Both checks live in
    `src/rl_gym/corpus.py` alongside the hash definitions the offline builder uses, so the
    runtime check and the builder cannot disagree about what either hash is.
17. **Never run inside a cloud-synced folder.** A sync client rewrites the files it syncs. In
    P2.19 the repository sat inside OneDrive, and the OneDrive file provider silently dropped a
    contiguous band of rows appended to `1_user-stats.csv` over a sustained period: no error,
    no log line, a file that simply came back shorter, and a KPI table that differed from run to
    run while the simulation was deterministic throughout. Every FleetPy output file is written
    by appends of this kind, and training appends to checkpoints' folders and TensorBoard event
    files for hours. **P2.20 refuses such a run before it starts** (`output_integrity.
    refuse_synced_path`) and **checks every run's two CSVs against the rows the simulation wrote**
    once it ends, refusing the KPI table any file that fails. The refusal looks at the resolved
    path for `Library/CloudStorage`, `OneDrive`, `Dropbox`, `Google Drive` and iCloud's
    `Mobile Documents`. **It cannot see iCloud's "Desktop & Documents Folders" option**, which
    syncs `~/Desktop` and `~/Documents` with nothing in the path, and by decision does not
    refuse those two folders: keep the repository out of them.

---

## 10. Out of scope

Do not implement, do not add config keys or spaces for. Do keep the code shaped so a second
decision point can be added without touching `SDPDPAssignmentEnv`.

- **Caching the routing engine or any simulation object across `reset()`.** Each episode
  constructs a fresh simulation; that is what keeps stochastic travel-time state, dynamic
  network state and RNG state from leaking between episodes, and `_started` makes a reused
  object unrunnable anyway (trap 7). Measured under P1.8, `reset()` takes **~0.46 s** (median
  over five; 1.07 s on the first, cold, then 0.43–0.47 s) against a ~38 s episode — **about 1.5%
  of episode wall clock.** Caching would trade a correctness risk for a saving that is
  invisible. Settled — do not implement it, do not make it config-switchable, and do not propose
  it when reporting wall-clock figures.
- Repositioning or rebalancing as an action
- Rerouting or reassignment of already-committed plans
- Dynamic pricing or fare as an action
- Multi-operator or broker settings
- Multi-agent formulations
- Charging and depot decisions
- Any modification to the diffusion cancellation, no-show, or stochastic travel time models
  *(except P2.21, P2.22 and P2.25–P2.27, which Ritun made work items; P2.24 was dropped)*
- **Anything touching service / PUDO durations.** The mechanism in `TravelerModels.py`,
  `PlanRequest.py`, and `insertion.py` -- boarding drawn per request from the gamma fit,
  alighting from the demand file, the planner on the constant `op_const_boarding_time` (§2.5)
  -- is the intended model of service duration uncertainty, and changes to it are Ritun's.
  Do not add further draws, do not add globals or config keys for them, do not change
  `insertion_with_heterogenous_PUDO_duration`, and do not raise it as a suggestion. This is
  settled. *(Updated after Phase 2: this named the empirical per-request mechanism, boarding
  from the demand file, and forbade stochastic draws. Ritun replaced the boarding column with
  the gamma draw himself, in commit `1bcccd1`.)*
- **Add no other reward term beyond what is mentioned in §6.1**. Specifically: no fleet-distance 
  or operating-cost term, no in-vehicle
  detour term at alighting, no planned-ride-time term charged at assignment or pickup, and
  no substitute for any of these under a different name. In-vehicle time and fleet
  kilometres are deliberately unpriced. Do not add them, do not make them
  config-switchable, and do not propose them.
- **Phase 2 observation exclusions**, settled with Ritun: infeasible-plan features, a
  rejection-rate anomaly, an availability fraction separate from `idle_fraction`,
  plan-independent proximity (distance or ETA to pickup), slack to a latest-pickup bound, H3
  centroid coordinates, an `"h3"` position encoding, an `is_idle` companion flag, the ETA gap
  for cancelled riders, the request's direct travel time. Do not add them and do not add config keys for them.
- **`h3` as a dependency of anything under `src/`.** Neighbour relations come from P2.5's table.
- **Registering H3 as a FleetPy zone system.** The zones are an RL-internal lookup. A FleetPy
  zone system becomes relevant only when repositioning goes on, after Phase 2.
- **Repositioning, `op_const_boarding_time`, and the reward weight sweep.** All three are
  Ritun's steps after Phase 2 (§8), not work items. Stock repositioning stays off throughout
  Phase 2.
- **The arrival baseline's conditioning is settled and is not open to variants.** It conditions
  on **weekday** (P2.18), one mean per `(weekday, minute, window)` with the `sd` re-centred on
  the weekday curve. Do not add a month term back, do not add an additive month+weekday form —
  rejected in P2.18 because it keeps month in the expected curve (§8, After Phase 2 step 4) —
  do not add weekday×month cells, do not add smoothing, and **do not make the conditioning a
  config key**: two baselines reachable from one config is two sets of trained policies that
  look alike. *(Through P2.17 this bullet said the opposite — "P2.6's baseline stays month-only
  — do not add the weekday term". P2.18 reversed the decision, on Ritun's direction, and
  rewrote both this bullet and step 4.)*
