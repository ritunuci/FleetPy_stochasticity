# RL Gym — the rider cancellation model (P2.23, P2.25, P2.26)

**Status.** In the reference config since 2026-12-31, in three steps:
- rider declines turned off (P2.23, `01167f6`);
- the revised diffusion model coded (P2.25, `9282ffb`);
- its parameters fitted to design targets (P2.26, `9ff770a`).

Section 1 describes the old model, and the config can still switch back to it (section 8). Since
P2.27 (2027-01-01) the reference config also uses the new travel-time model
(`docs/RL_GYM_TRAVEL_TIME_MODEL.md`); the cancellation level did not move with it.

**In short.** Before, a rider's decision to cancel was made within 30–40 seconds of booking,
almost entirely from the quoted wait, and it behaved like a cut-off at about 19 minutes. Nothing
that happened later in the wait could make a rider cancel. On top of that, a separate decline model
refused about one offer in five.

Now declines are off, and each accepted rider keeps reconsidering until the vehicle arrives.
- **What the rider judges:** the remaining wait, plus a penalty for being late against the quote.
- **How sensitive it is:** the response to the wait is steep but gradual.
- **Timing:** decisions take minutes, not seconds.
- **Reaction:** riders react to ETA rises and forgive recoveries.
- **Where the parameters come from:** they were fitted to design targets Ritun set, not to real
  data, and checked on six days of different demand.

Measured in the simulation on the current config, over six days of different demand with 10 seeds
each, against the old model on the same config (section 5):
- **The level.** 10.9–21.5% of accepted riders cancel, rising with demand; the old model gave
  13.0–26.5%.
- **The timing.** Decisions come a median 4.7 minutes after booking, against 10 seconds under the
  old model. The real records show a median of 4 minutes.
- **The causes.** 39–50% of cancellations follow an ETA rise of 3 minutes or more since the quote,
  and 16–32% follow a push in the booking step.
- **The service.** 7–27 more riders are served a day, with longer mean waits.

---

## 1. The old model, and what was wrong with it

### How it worked

A rider's choice came in two steps.
- **Decline at the offer** (`rider_decline_model = logit`, until P2.23). The rider refused the
  offer with a chance that grows with the offered wait: 0.4% at 0 s, 12% at 700 s and 50% at
  1,100 s (`rider_accept_w50` 1100, `rider_accept_scale` 200). On the reference day, 20.4% of offers
  were declined.
- **Cancellation after the match:** the diffusion model.
  - Every 0.05 s, a decision state moves: `x ← 0.99·x + q(w) + N(0, 5)`.
  - `w` is the total wait, the planned pickup minus the request time.
  - `q` is +1 up to 700 s, falls linearly to −1 at 1,500 s, and stays −1 beyond.
  - Reaching +80 kept the ride for good, and reaching −80 cancelled it.
  - A deadline 30 s after the request cancelled the ride if `x < −7`.
  - The rider read the ETA every 20 s.

### Problem 1: a cut-off, not a choice

With a memory of about 5 s and small noise, the state settled almost at once. The chance of
cancelling was:
- about 0 up to a 15-min quote;
- 2% at 16.7 min, 33% at 18.3 min and 87% at 20 min;
- about 100% from 22 min.

The band from 10% to 90% was only 17.5–20.2 min wide (section 4, figure 3).

### Problem 2: decided in seconds, and nothing later counted

Every decision fell within 30–40 s of the request: a median of 10.7 s, two thirds by reaching −80
and one third at the deadline. By the time the vehicle set off, the rider had decided. A vehicle
that then ran 10 minutes late, or made up time, could not change anything.

### Problem 3: pushes in the booking step

Demand arrives on a 60-s grid, so several requests often share a 10-s step. They are inserted one
by one before the cancellation check, and a later request inserted into an earlier rider's vehicle
moves that rider's planned pickup.
- Every one of the 293 accepted riders whose ETA jumped by more than 5 min between the quote and
  their first reaction had such a follower. The median jump was about 15 min.
- With declines off, 15 of 79 cancellations a day came from these pushes.
- This is a property of the insertion heuristic, not of the rider model, and it remains under the
  new model (section 5).

### Problem 4: two overlapping rider choices

The decline model and the cancellation model both expressed the rider's dislike of long waits.
Turning declines off (P2.23) on the reference day:
- accepted 91 more riders a day;
- served 36 more;
- added 55 more cancellations a day, all still within 40 s of booking.

Declines were turned off so that a single model, the cancellation model, carries the rider's
choice and can react to what happens after the booking.

---

## 2. What the new model should do: design targets

Ritun considers the real cancellation data in `calibration_project` unreliable. So the model is
**designed, not calibrated**: it must behave reasonably, depend strongly on the wait and on changes
in it, and not be a fixed cut-off (spec P2.26).
- **Relaxed once.** No parameter set met every original target, so Ritun relaxed three of them
  (option A).
- **Shifted once.** The fitted model gave 17.9% cancellations on the reference day, on the high
  side, so both wait bounds were moved 3 minutes later (option 2). Every target below therefore
  holds with its waits 3 minutes later.

The committed model, checked offline at 20,000 riders per scenario
(`dev/fit_diffusion_model.py report --shift-min 3`):

| target (moved 3 min later) | wanted | committed model |
|---|---|---|
| ETA never changes, quoted 8 / 13 / 18 / 23 min | ≤1 / 3 / 10 / 30 % | 0.7 / 2.6 / 10.6 / 31.1 % |
| ETA never changes, quoted 28 / 33 / 38 min | 65 / 90 / 97 % | 63.3 / 89.5 / 97.6 % |
| timing, reference-day quotes: median from quote to cancel | 3–5 min | 3.9 min |
| timing: share in the first minute / last 2 min before pickup | ≤10% / ≤5% | 1.9% / 0.5% |
| broken promise: quoted 13, ETA +10 min at minute 3 | about 55% | 55.9% |
| reaction to that rise (median after it) | 2–5 min | 4.8 min |
| broken promise: quoted 13, ETA +5 min at minute 3 | about 13% | 12.0% |
| improvement: quoted 28, ETA falls to 18 at minute 2 | ≤25% | 24.0% |
| whole system: reference day, 10 seeds | 10–20%, with ≥25% after an ETA rise ≥3 min | 14.0%, 43.7% (P2.26) |

**For context only:** the real SV Hopper records on the simulation's demand days (2024, Tuesday to
Thursday, January to October) show 8.3% of accepted rides cancelled. The median time from booking
to cancelling is 4 minutes, with 25% within a minute and 90% within 20 minutes. The designed level
is deliberately a little higher. The timing of the new model matches the records far better than
the old model's 30–40 s.

---

## 3. The new model

### In words

- **Each accepted rider carries a decision state** that starts at 0 when they book. Every second,
  it is pulled up when the wait they judge is short and down when it is long, and it is shaken by
  random noise.
- **The state has a memory of about 4.6 minutes.** Older impressions fade, so a rider's mood
  depends on the last few minutes.
- **What the rider judges:** the **remaining wait until their vehicle arrives**, plus 0.76 times
  **how late the vehicle now is against the original quote**. Being late by 10 minutes feels like
  7.6 more minutes of waiting. An early vehicle earns no credit. Lateness is measured afresh each
  second, so a vehicle that makes up time also removes the penalty.
- **If the state falls to the threshold, the rider cancels.** Nothing else ends the walk early:
  there is no final "keep" and no deadline. The rider reconsiders until boarding starts.

### The formula

For each accepted rider who is waiting and is not a no-show, from the request until boarding
starts:

```
fixed at the quote:        P_q  = request time + quoted wait
read at each ETA update:   P(t) = planned pickup in the assigned plan (every 10 s)
every tick of 1 s:
  E = max(P(t), t)              the rider's ETA: never in the past (the overdue rule)
  R = E − t                     remaining wait
  L = max(0, E − P_q)           lateness against the quote
  W = R + β·L                   the wait the rider judges
  q = q(W)                      +1 up to w1, linear to −1 at w2, −1 beyond
  x ← ρ·x + q + ε,  ε ~ N(0, σ²),  x = 0 at the request
  cancel when x ≤ θ
```

- **The ETA is the stored plan time.** The operator re-times a plan at a vehicle's leg ends,
  boarding starts and insertions. A stored pickup changes every 62 s at the median, and is within
  a minute of a fresh re-timing for 87% of waiting time.
- **The overdue rule.** When the stored pickup has passed and the vehicle has not arrived, the
  ETA is "now": no wait remains, but the lateness keeps growing with the clock.
- **The noise** comes from the global random stream, as before.

### The values

| setting | key | value | meaning |
|---|---|---|---|
| w1 | `waiting_time_lower_bound` | 256.4 s (4.3 min) | judged waits up to this pull the state fully up |
| w2 | `waiting_time_upper_bound` | 1849.7 s (30.8 min) | judged waits from this on pull it fully down |
| ρ | `decision_feedback_rate` | 0.996386 | memory 1/(1−ρ) = 277 s (4.6 min), half-life 3.2 min |
| σ² | `random_term_variance` | 103.13 | noise; the state's spread settles at an SD of about 120 |
| θ | `decision_threshold_lower` | −220.82 | the cancel threshold, 0.80 of the state's pull at a fully bad wait (−277) |
| β | `gdm_broken_promise_weight` | 0.76 | weight on lateness against the quote |
| tick | `diffusion_model_time_step` | 1 s | was 0.05 s |
| ETA reads | `ETA_update_interval` | 10 s | every simulation step; was 20 s |
| wait measure | `gdm_wait_measure` | `remaining` | with the overdue rule |
| final keep, deadline | `decision_threshold_upper`, `max_decision_time` | empty (off) | were 80 and 30 s |

### The drift

![The drift q against the judged wait, old and new model](figures/cancellation_model/fig1_drift.png)

*The push on the decision state each tick, against the wait the rider judges.*
- The old model judged the total wait and switched from +1 to −1 between 11.7 and 25 min.
- The new model judges the remaining wait plus lateness, and ramps more gently from 4.3 to
  30.8 min.
- With the state's memory of 277 ticks, a constant drift of q pulls the state towards 277·q. That
  average settles below the threshold of −221 only when q ≤ −0.8, a judged wait of about 28 min or
  more.
- Below that, cancellations come from the noise (the state's SD is about 120). That is why the
  response is gradual rather than a cut-off.

### How a decision unfolds

![Six riders' decision states over time, on time and with a 10-minute ETA rise at minute 3](figures/cancellation_model/fig2_example_walks.png)

*Six riders quoted 10 minutes, with the same random noise in both panels.*
- **On time (left):** the short wait pulls every state upward, and only one rider, unlucky early,
  cancels.
- **With a rise (right):** the ETA jumps from 10 to 20 minutes at minute 3. The judged wait becomes
  17 + 0.76 × 10 = 24.6 min, the pull turns negative, and two more riders cancel, at minutes 4.7
  and 15.4.
- **The pressure eases as pickup nears.** The remaining wait shrinks while the lateness stays, so
  the judged wait falls back towards neutral.

---

## 4. What the new model does: the rider's side

These figures run the model alone on scripted ETA paths, with 10,000–20,000 riders per point and
no simulation. The old model is simulated as coded (results/gdm_pattern_analysis), and the new one
with `dev/fit_diffusion_model.py`'s walk, which matched the simulator's code for 330 of 330 riders.

![Chance of cancelling against a constant quoted wait, old and new model, with the design targets](figures/cancellation_model/fig3_wait_curve.png)

*Wait sensitivity with the ETA never changing.*
- **The old model** jumps from 4% at a 17-min quote to 87% at 20 min.
- **The new model** rises steadily: 1.3% at 10 min, 4.8% at 15, 16.5% at 20, 43.7% at 25, 75.8%
  at 30 and 94.4% at 35.
- The circles are the design targets, moved 3 minutes later.

![Cumulative share of riders who have cancelled, by minute since booking, four situations, old and new model](figures/cancellation_model/fig4_timing_by_situation.png)

*When riders cancel.*
- **The old model** decides within 40 s: 88% at a 20-min quote and 100% at 30 min, all in the
  first seconds.
- **The new model** spreads decisions over minutes, with medians of 4.2 min (20-min quote) and
  4.1 min (30-min quote).
- **It also reacts after booking.** With a 10-min quote whose ETA rises by 10 min at minute 3, 32%
  cancel, at a median of 8.1 min after booking, about 5 min after the rise. The old model, having
  decided before the rise, cancels none of them.

![Chance of cancelling against the size of an ETA rise at minute 3, for a 10-minute quote](figures/cancellation_model/fig5_rise.png)

*A broken promise counts.*
- **Large rises count far more than the wait they add.** A rider quoted 10 min whose ETA rises by
  10 min at minute 3 cancels with 33% chance, against 17% for a rider quoted 20 min from the start.
  For a 15-min rise the chances are 87% against 44%.
- **Small rises do not.** Up to 5 minutes, a rise counts about as much as the longer wait itself.
  The lateness term is proportional, so it cannot make small delays count relatively more (the
  reason for the relaxed target).
- **The old model** cancels nobody after a rise, because it has decided by then.

## 5. What the new model does in the simulation

Both models ran on the current reference config: the P2.27 travel-time model, declines off, stock
greedy, P2.26's six days × seeds 42–51. The old model was set in memory with section 8's old values
(`dev/p2_26_runs.py run --set …`). Only the cancellation model differs between the two.

| day | requests | cancel share, old → new | served, old → new | mean wait, old → new | fleet km, old → new |
|---|---|---|---|---|---|
| 2024-04-16 | 356 | 13.0% → **10.9%** | 306.7 → 314.3 | 508 → 542 s | 2,071 → 2,151 |
| 2024-01-09 | 406 | 15.6% → **13.9%** | 338.5 → 345.4 | 542 → 575 s | 2,284 → 2,358 |
| 2024-06-20 (reference) | 445 | 18.1% → **15.0%** | 362.5 → 375.8 | 553 → 619 s | 2,519 → 2,699 |
| 2024-09-18 | 456 | 19.0% → **16.3%** | 364.2 → 376.7 | 540 → 605 s | 2,503 → 2,647 |
| 2024-10-31 | 554 | 22.1% → **18.9%** | 427.6 → 444.1 | 577 → 621 s | 2,732 → 2,905 |
| 2024-06-06 | 634 | 26.5% → **21.5%** | 461.9 → 489.2 | 622 → 711 s | 2,931 → 3,121 |

- **Fewer cancellations on every day:** 1.7 to 5.0 points fewer (SE about 0.4 per day and model).
  So 7–27 more riders a day are served, with longer mean waits (+33 to +89 s) and more fleet km,
  because more riders are carried.
- **The level differs less than the pattern.** The old model's cut-off at about 19 minutes sits in
  the middle of the offered waits, so its overall level is not far off. What changed is who cancels
  and when.

![Cancellation share by day against demand, old and new model](figures/cancellation_model/fig6_share_by_day.png)

*Both models cancel more as demand grows, because a busier service offers longer waits and pushes
more pickups. The new model stays within the design range of 10–20% on every day but the busiest
(21.5%). The rider's response is the same on every day: the rise comes from the service.*

![Chance of cancelling by offered wait in the simulation, old and new model, with the new model's constant-ETA curve](figures/cancellation_model/fig7_cancel_by_offered_wait.png)

*Who cancels.*
- **Short and middle offers:** the new model cancels more of these, for example 10.8% against 6.1%
  at offers of 10–15 minutes.
- **Long offers:** it cancels far fewer, for example 41% against 97% at 20–25 minutes.
- **The dashed line** is the new model with the ETA never changing. The gap between it and the
  simulation is what happens after the booking: pushes and delays.

![Cumulative share of cancellations by minutes after booking, old model, new model and the real records](figures/cancellation_model/fig8_timing_sim.png)

*When cancellations happen.*
- **The old model** decided every cancellation within a minute (median 10 s).
- **The new model** has a median of 4.7 minutes, and 90% within 12.3 minutes. Only 1.3% come in
  the first minute.
- **The real records** (whole minutes, context only) have a median of 4 minutes, with a longer
  tail.

![Share of each day's cancellations by what came before them, new model](figures/cancellation_model/fig9_causes.png)

*What came before each cancellation in the new model.* The categories are checked in order:
- **pushed back:** the planned pickup was pushed back by more than 5 minutes in the booking step,
  before the rider first reacted. These are 16–32% of cancellations.
- **ETA rose:** the ETA later rose 3 minutes or more above the quote. These are 16–24%.
- **The wait itself:** the rest, with no push and no rise of 3 minutes or more. These are 50–61%.

Counting pushes, 39–50% of cancellations follow an ETA rise of 3 minutes or more since the quote,
against P2.26's check of at least 25%.

**What this means for the RL study.** Cancellations now depend on what the operator does after the
booking:
- keeping promises, by not pushing a booked rider's pickup back with a later insertion;
- not letting vehicles run late.

Greedy plans without regard to either. The agent sees each candidate's lateness and the fleet-wide
wait gap, so it can learn to protect promises.

---

## 6. Limitations and deliberate simplifications

- **One set of parameters for every rider.** Two riders with the same ETA path differ only
  through the noise. Real data suggests riders differ: frequent cancellers, short trips and
  wheelchair users behave differently. Rider-to-rider differences are on hold (progress log,
  2026-12-31).
- **Designed, not calibrated.** The targets are Ritun's, and the real records were not used to
  fit. The simulated level, about 14–15% on the reference day, is above the real records' 8.3%.
- **Small delays count only as extra wait.** With a lateness term proportional to the delay, a
  5-min rise adds no more than a 5-min longer quote would. Only large delays add a broken-promise
  effect. A term that makes small delays count more (option C at the fit) was not taken.
- **Reactions take minutes, and recoveries are forgiven slowly.** The memory of 4.6 minutes
  favours the constant-wait curve and the timing targets. A rider quoted 28 minutes whose ETA falls
  to 18 still cancels with 24% chance, partly before the improvement arrives.
- **Same-step pushes remain a floor.** A rider whose pickup is pushed back by a later insertion in
  the same step usually cancels. These are 16–32% of cancellations, depending on the day. Only
  operator behaviour, such as an RL policy, reduces them.
- **The busiest days exceed 20%.** This comes from the service (longer offered waits and more
  pushes), not from the riders, whose response is the same on every day.
- **The ETA is the stored plan time,** re-timed at vehicle events rather than continuously. ETA
  re-timing every 10 s (P2.24) was measured and dropped.
- **Declines are off.** The decline features (`declines_30/60`, `zone_declines_30/60`) are
  constant zero, and the reward weight `w_decline` never fires.
- **The noise is on the global random stream.** Any change elsewhere shifts every later draw, so
  comparisons between settings are not paired draw for draw.

---

## 7. Alternatives considered, and why not

| alternative | why not |
|---|---|
| Keep the decline model alongside | it duplicated the rider's choice at the offer, where nothing after the booking can matter; with declines off, the cancellation model carries the choice and can react (P2.23) |
| Re-time every rider's ETA every 10 s (P2.24) | the stored ETA is within a minute of a fresh re-timing 87% of the time; forced updates also locked plan positions; dropped by Ritun |
| Keep the total wait as the measure | it cannot tell a rider near pickup from one just booked, and cannot react to delays |
| Refit favouring the three missed targets, or change the broken-promise term (options B and C at the fit) | Ritun chose to relax the targets instead (option A) |
| Accept the first fit's level (17.9% on the reference day, 26.4% on the busiest day) | on the high side; both wait bounds moved 3 min later instead (option 2) |
| Cap long quotes on the operator side (option 3) | a change to the operator, not the rider; not taken |
| Each rider's own tolerance | on hold: it flattens the population's response, adds noise the agent cannot see, and needs a new feature to be learnable |
| Calibrate to the real cancellation records | Ritun considers them unreliable |

---

## 8. Configuration, and switching back

| key | new model (reference config) | old model |
|---|---|---|
| `rider_decline_model` | `none` | `logit` (with `rider_accept_w50` 1100, `rider_accept_scale` 200) |
| `gdm_wait_measure` | `remaining` | absent or `total` |
| `gdm_broken_promise_weight` | 0.76 | absent or 0 |
| `waiting_time_lower_bound` / `_upper_bound` | 256.4 / 1849.7 | 700 / 1500 |
| `diffusion_model_time_step` | 1 | 0.05 |
| `decision_feedback_rate` | 0.996386 | 0.99 |
| `random_term_variance` | 103.13 | 5 |
| `decision_threshold_lower` | −220.82 | −80 |
| `decision_threshold_upper` | empty (off) | 80 |
| `max_decision_time` / `max_dec_time_def_state_lower_bound` | empty (off) | 30 / −7 |
| `ETA_update_interval` | 10 | 20 |

- **With `gdm_wait_measure` and `gdm_broken_promise_weight` absent** (or `total` and 0) and the old
  values set, the code runs the old model draw for draw. P2.25 checked this on 10 reference-day
  seeds.
- **The decline model** is a separate switch. The old system had it on.
- **The lever for the level: move both wait bounds by the same amount.** Moving them later by Δ
  makes every rider tolerate Δ more and changes nothing else. On most days each minute lowers the
  share by about 1.2–1.3 points. The progress log's "Record: how the cancellation level was
  lowered…" gives the recipe, and `dev/fit_diffusion_model.py report --shift-min S` is the
  offline check.

---

## 9. How it was checked

- **P2.25, the code.** 26 unit tests (`tests/test_diffusion_model.py`) on scripted ETA paths
  include:
  - the old model draw for draw against a verbatim copy;
  - the remaining wait and the overdue rule;
  - lateness and recovery;
  - no keep and no deadline;
  - a larger delay never lowering the chance of cancelling;
  - the refusals.

  With the new keys absent, 10 reference-day seeds were byte-identical to the code before. The
  rider's quote equals the quote the agent's features read for 445 of 445 riders per seed.
- **P2.26, the fit.**
  - The vectorised walk matched `decision_model` for 330 of 330 riders.
  - Every relaxed target is met at 20,000 riders per scenario, with the rounded config values and
    again after the 3-minute shift.
  - Steps 2 and 3: the reference day and five training days, 10 seeds each.
  - Env-driven greedy equals stock greedy.
- **P2.27.** After the travel-time model changed, the cancellation level over the six days moved by
  +0.13 points on average, within noise. No re-tuning was needed.
- **This document's simulation** (section 5): both models on the current config, six days × 10
  seeds each.

---

## Sources

- **Spec:** `docs/SDPDP_GYM_SPEC_v2.md` — §2.3 (declines), §2.5, §2.8, and §8 P2.23, P2.25 and
  P2.26.
- **Progress log:** `docs/RL_GYM_PROGRESS.md`:
  - "Open item: the rider decline model may have to be turned off";
  - "Finding: the diffusion cancellation model's pattern under the committed config";
  - "Open item: rider-to-rider differences in the cancellation model, on hold";
  - the P2.23, P2.25 and P2.26 entries;
  - "Record: how the cancellation level was lowered after the first fit, and how to lower it
    further" (2026-12-31).
- **Code and scripts in the repository:**
  - `src/demand/TravelerModels.py` (`gdm_config`, `gdm_effective_wait`, `decision_model`,
    `gdm_cancels`);
  - `src/FleetSimulationBase.py`;
  - `tests/test_diffusion_model.py`;
  - `dev/fit_diffusion_model.py`;
  - `dev/p2_26_runs.py`.
- **Figures:** `docs/figures/cancellation_model/` holds copies, drawn by
  `studies/example_study/results/cancellation_model_figures/make_figures.py` from the data beside
  it (`offline.py`, `in_sim.py`, `real_timing.py`). These, the fit outputs in `results/p2_26_analysis/`
  and the old-model analysis in `results/gdm_pattern_analysis/` are git-ignored and on the working
  machine only.
