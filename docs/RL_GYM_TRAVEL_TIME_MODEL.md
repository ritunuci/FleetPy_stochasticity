# RL Gym — the stochastic travel-time model (P2.27)

**Status.** Implemented as P2.27 (spec §8) and in the reference config since 2027-01-01, with
Ritun's values: shared CV 0.31, memory kept, no re-tuning of the cancellation level. Section 1
describes the old model, which the config can still switch back to (section 7). The peak windows
are 08:00–10:00 and 15:00–18:00.

**In short.** Before P2.27, every road link got its own independent random travel time every 10
minutes. Over a route those draws cancelled out, so vehicles arrived almost exactly when planned.
The ETA error was about half of what the real SV Hopper service shows, and there was nothing for a
learning agent to anticipate.

The new model keeps each link's own draw but multiplies it by a **congestion factor shared by the
whole H3 area** the link lies in. That factor does not cancel out along a route. It also **has a
memory**: a slow area stays slow for a while, losing half its slowness every 20 minutes. Redraws
happen every 5 minutes, and all roads get one CV pair (0.3 peak, 0.2 off-peak).

Measured on the reference day (section 4):
- **The ETA error is now of a realistic size.** 5–10-minute legs vary by 0.25, against 0.15
  before.
- **The hourly means the operator plans on stay right on average.**
- **A vehicle's recent slowness now predicts its next minutes.** This is a pattern an RL agent
  can learn and the greedy planner cannot use.
- **The cancellation level did not change.**

---

## 1. The old model, and what was wrong with it

### How it works

- **The draw.** Every 10 minutes (`sto_tt_update_interval` = 600 s),
  `NetworkBasic.update_network` draws a new travel time for each of the 9,602 edges. Every edge is
  drawn independently of every other edge and of its own previous draw. Each draw is lognormal.
  - Its **mean** is the current hour's mean travel time (`hr_h` in `edges.csv`).
  - Its **CV** (standard deviation ÷ mean) comes from `edges.csv`, set by road group and by
    period (peak or off-peak):

    | road group | roads | peak CV | off-peak CV |
    |---|---|---|---|
    | group_1 | motorway, motorway_link | 0.7 | 0.23 |
    | group_2 | trunk, primary, secondary (and their links) | 0.7 | 0.1 |
    | group_3 | tertiary, residential, unclassified (and their links) | 0.3 | 0.9 |

- **Planning against reality.** The operator plans on the hourly means (`operator_exp_tt`), and
  vehicles drive on the draws. The gap between the two is the travel-time uncertainty the
  simulation models.

### Problem 1: the draws average out over a route

A vehicle's leg between two stops crosses many links: the median leg is 6.5 minutes over 19
links. Because each link's draw is independent, some links come out slow and some fast, and they
cancel. With n similar links of CV c, a leg's CV is about c / √n.

I measured this on the reference day (2024-06-20, 10 seeds, 7,226 driven legs). The leg CV falls
with the number of links, exactly as independent draws predict:

| leg length | links (median) | old model | real service (2024 trips, section 2) |
|---|---|---|---|
| 2–5 min | 11 | 0.21 | 0.39 |
| 5–10 min | 21 | 0.15 | 0.32 |
| 10–20 min | 40 | 0.12 | 0.27 |
| 20–60 min | 69 | 0.09 | 0.22 |

Each link's CV is as configured, up to 0.9. But a typical 5–10-minute leg ends up within ±15% of
its plan. Real rides between the same two points vary by about 0.2, and by 0.32 overall.

### Problem 2: so travel-time randomness barely matters

Switching stochastic travel times off entirely, so vehicles drive exactly on the hourly means,
changed the reference day very little:

| | stochastic (old model) | hourly means only |
|---|---|---|
| cancellation share | 14.1% | 14.5% |
| served riders | 380.3 | 378.5 |
| mean wait | 621 s | 598 s |
| spread (SD) of pickup minus quote | 153 s | 129 s |

Of the simulation's sources of uncertainty (travel times, boarding times, no-shows and
cancellations), travel time had the weakest effect on the system.

### Problem 3: nothing for a learning agent to anticipate

Every draw is independent in space and in time. A vehicle that has just run late tells you
nothing about the next few minutes beyond the current 10-minute window. The only thing an agent
could learn is to leave general slack.

### Problem 4: the CVs do not fit the network's own congestion

- **They are set per road group only,** so they carry no information about place.
- **group_3 is inverted.** Residential streets get the network's highest CV (0.9) off-peak,
  exactly when their hourly means show them at their least congested.
- **group_2's peak CV is 7 times its off-peak CV.**
- **The peak windows missed the congestion.** Until 2027-01-01 the peak CV applied from 09:00
  to 12:00 and from 16:00 to 19:00, but the network's hourly means are slowest at 08:00 and at
  17:00. Ritun moved the windows to 08:00–10:00 and 15:00–18:00 on 2027-01-01. That change is in
  the config, and it did not move the cancellation level (60 runs: mean +0.06 points, within
  noise).

### Problem 5: raising the link CVs cannot fix it

To give a 6.5-minute leg a CV of 0.3 with independent draws, each link would need a CV of about
1.3. That is an implausibly heavy-tailed draw per link. It would also enlarge the redraw bias found
in P2.21: vehicles on an edge when it is redrawn switch to the new draw, which makes actual times
slightly shorter than planned on average (−0.84% of driving time under the old model). That bias grows with the
square of the CV.

---

## 2. What the real service shows

**The data.** Ritun provided SV Hopper's trip records (`docs/OUTPUT_file.csv`; local only and
git-ignored, because they contain rider-level records).
- **The days.** The analysis uses the days that match the simulation's demand: 2024, Tuesday to
  Thursday, January to October. That is 132 days and 38,399 completed rides.
- **The rides.** It keeps rides with no other passenger on board that drove close to the network's
  shortest path: 19,940 rides.
- **The comparison.** Each ride's pickup-to-drop-off time is compared with the network's
  fastest-path time on that hour's means.

What it shows:
- **The hourly means are right on average.** Actual ÷ expected has a median of 0.93–1.00 in every
  hour from 07:00 to 18:00.
- **Rides vary about twice as much as the old model gives** (the table above).
  - About 45% of the variance is fixed per origin–destination pair: places where the network's
    means are off, and snapping addresses to nodes.
  - Rides repeated between the same two points vary by about 0.2.
- **Little of the variation is shared between vehicles.**
  - Rides from the same area correlate at only about 0.07. They do so equally on the same day and
    on different days, so this is a fixed location effect, not congestion that comes and goes.
  - Pooling all years (2022–24) shows a small shared part that fades within 20–30 minutes.
- **The spread does not grow with the hour or with congestion.** The CV is 0.29–0.34 in every
  hour, and flat across routes from the least to the most congested.
- **Speeds by hour:** the slowest morning hour is 08:00 (25 km/h) and the slowest afternoon hour
  17:00 (23 km/h), against 32 km/h at 07:00. 15:00 and 16:00 are also slow (26 and 25 km/h). The
  new peak windows follow this.
- **Caveat.** Timestamps are in whole minutes, and the interval includes boarding and the noise of
  when the driver presses the button. So the ride spread is an upper bound for pure travel time.

**What the design takes from this:**
- the size of the error to aim for;
- the peak windows;
- no scaling of variability with congestion;
- a short memory (half after 20 minutes), matching the fade seen in the data.

**Where it departs from the data, on purpose.** In the real service the variation is mostly
specific to each ride: traffic lights, drivers and routes. FleetPy gives every vehicle on a link
the same travel time, and Ritun chose not to add variation per vehicle, to keep the model simple.
In a model at network level, the only way to lift the leg-level error to a realistic size is a
shared part. So the new model shares more variation between links (and vehicles) in an area than
Cupertino shows: a shared CV of 0.31, against at most about 0.1 in the data. The aim is a
somewhat realistic model that is useful for the RL study, not a replica of Cupertino traffic.

---

## 3. The new model

### In words

- **The link's own draw stays.** Every 5 minutes each link draws a random time around its hourly
  mean, as before, but with one CV pair for every road: 0.3 in the peak and 0.2 off-peak.
- **An area factor multiplies it.** Each of the 37 H3 cells (resolution 7, the same areas as the
  RL zone features) has one congestion factor. Every link in the cell is multiplied by it.
- **The factor averages 1**, so the hourly means, and the operator's plan, stay right on average.
- **The factor has a memory.** At each redraw, it keeps part of its previous value and adds a
  fresh random part. A slow area stays slow for a while, losing half its slowness (in log terms)
  every 20 minutes.

### The formula

For edge `e` in cell `z(e)`, at redraw window `w`, with `h` the current hour (clamped to 6–20):

```
T_e,w  = m_e,h · F_z(e),w · ε_e,w

F_z,w  = exp(σ · Z_z,w − σ²/2),            σ² = ln(1 + c_F²)
Z_z,w  = φ · Z_z,w−1 + √(1 − φ²) · η_z,w,   η ~ N(0, 1); at the first redraw Z ~ N(0, 1)
φ      = 0.5 ^ (I / H)                      I = redraw interval, H = half-life
ε_e,w  lognormal, mean 1, CV c_L (peak or off-peak, by the redraw time)
```

- `m_e,h` is the hourly mean, as before.
- `m_e,h · ε_e,w` is exactly the old draw, with the new CV pair.
- `F` and `ε` are independent, and both have mean 1.
- `Z` is a standard AR(1) process, so `F` has the same spread in every window.

### The values

| setting | value | why |
|---|---|---|
| redraw interval `I` | 5 min (was 10) | smoother congestion; see below |
| area unit | H3 cell (37 cells) | the RL zone features' areas; a typical 5–10-min leg crosses 2 |
| shared CV `c_F` | 0.31 (step 1 gave 0.313) | gives 5–10-min legs a CV of about 0.25 |
| half-life `H` | 20 min | the fade seen in the real data; gives RL something to learn |
| link CV `c_L`, every road | 0.3 peak, 0.2 off-peak | replaces the per-group CVs |
| peak windows | 08:00–10:00 and 15:00–18:00 | the network's and the trips' slowest hours |

### The memory, with an example

Say cell A comes out 30% slow at 08:00. With a 20-minute half-life it is typically about 20% slow
at 08:10, 14% at 08:20 and 7% at 08:40, fading back towards normal. Each 5-minute redraw adds a
fresh random nudge that can push it up or down.

Without memory, the same cell would be as likely fast as slow at the next redraw.

The simulation shows this. Below are the four areas with the most driving time on one simulated
day (reference day, seed 42):

![Congestion factor of four H3 areas over one simulated day, one panel each](figures/travel_time_model/fig2_area_congestion_seed42.png)

*Each area's factor, shown as % slower than the hourly mean and redrawn every 5 minutes.
Slowdowns build and fade over tens of minutes: area 1 is 90–135% slow around 11:10–11:25 and
15:55–16:25, area 2 peaks at +148% at 15:20, and area 4 at +158% at 07:45. Over the day each area
averages close to the hourly mean. Grey bands are the peak windows.*

![Autocorrelation of the log factor by lag, measured against the designed half-life curve](figures/travel_time_model/fig3_memory.png)

*How much of an area's slowness is left after a lag, measured over 37 areas and 10 seeds: 0.83
after 5 minutes, 0.69 after 10, 0.47 after 20 and 0.20 after 40. The design values are 0.84,
0.71, 0.50 and 0.25, and a finite day's path reads slightly low.*

### How congestion correlates along a route

Two links in the same cell share its factor, so they are slow or fast together. Links in
different cells move independently. The link's own draw is the uncorrelated remainder.

These are the correlations between the travel times of two links:

| two links | peak | off-peak |
|---|---|---|
| same cell, same window | 0.49 | 0.69 |
| same cell, 10 min apart | 0.34 | 0.48 |
| same cell, 20 min apart | 0.24 | 0.34 |
| different cells, however close | 0 | 0 |

- **A route splits into stretches, one per cell.** A typical 5–10-minute leg has about 21 links
  in 2 cells.
- **Consecutive legs of a vehicle that stays in the same area remain linked** through the memory.
- **Two vehicles in one cell share its factor.** On the same link in the same window they get the
  same time, as FleetPy already does.

### What still sets the road groups apart

With one CV pair, the groups no longer differ in how unpredictable each link is. They still
differ in four ways.

- **Speed and the timing of congestion**, from the hourly means (km/h):

  | group | speed limit (avg) | 07:00 | 08:00 | 12:00 | 15:00 | 17:00 | 19:00 |
  |---|---|---|---|---|---|---|---|
  | motorway | 92 | 49 | 40 | 48 | 44 | 38 | 54 |
  | arterial | 61 | 34 | 29 | 34 | 30 | 26 | 36 |
  | residential | 41 | 29 | 24 | 26 | 22 | 22 | 25 |

- **The size of the swings in seconds.** Slower roads swing more per km: at 17:00 the SD is 28 s
  per km on motorways, 42 on arterials and 50 on residential streets.
- **How much routes use them.** Arterials carry 58% of driving time, residential streets 30% and
  motorways 11%.
- **How variable their legs are, through geometry.** Residential legs stay within fewer cells, so
  they keep more of the shared factor. The CV of 5–10-minute legs is 0.27 when they run mostly on
  residential streets, 0.24 on arterials and 0.23 on motorways.

Giving each group its own link CVs was checked, and it changes leg CVs by at most 0.003 once the
shared factor is on.

### Why redraw every 5 minutes

- **The memory is unchanged.** It is set as a half-life, so a slow area is just as predictable 10
  minutes ahead, and the leg spread changes by only about 1%.
- **Congestion builds and fades in smaller steps.** At a redraw the factor jumps by 0.56 × its
  spread, against 0.77 at 10 minutes. Five minutes is also the usual step of traffic data (PeMS,
  for example).
- **The costs are small:**
  - Each link's own draw changes twice as often, but it is under a tenth of a leg's variance.
  - The redraw bias is about −0.48%, against −0.28% at 10 minutes and −0.84% for the old model.
  - 150 redraws a day at 34 ms each add about 2.5 s to a roughly 35 s episode.

---

## 4. How the new model helps

Measured in P2.27's step 2: the reference day, stock greedy, seeds 42–51, against the old model
with the new peak windows.

| | old model | new model |
|---|---|---|
| CV of a 5–10-min leg | 0.145 | **0.248** (real service 0.32; about 0.2 on repeated trips) |
| CV of a 2–5-min leg | 0.197 | 0.295 |
| CV of a 10–20-min leg | 0.104 | 0.179 |
| Does a vehicle's slowness over the last 10 min predict its next 10? (correlation) | no (0.00) | **yes (0.30)** |
| actual ÷ planned time on average (the operator's plan) | 0.987 | 0.996 |
| an area's factor after 20 min (log autocorrelation; 0.5 by design) | — | 0.47 |
| riders more than 5 min late at some point | 10.2% | 14.1% |
| spread of pickup minus quote (SD / 90th percentile) | 149 s / 165 s | 183 s / 262 s |
| cancellation share, reference day | 14.2% | 15.0% (six days: +0.13 points on average, within noise) |
| served riders, reference day | 379.8 | 375.8 |
| Link CVs | 6 per-group values, one group inverted | one pair, 0.3 / 0.2 |
| Redraws per day | 75 | 150 (+2.5 s per episode) |

![Leg-time CV by planned leg length for the old model, the new model and the real 2024 trips](figures/travel_time_model/fig1_leg_cv_by_length.png)

*How much a leg's travel time varies (CV of actual ÷ planned), by planned length. The new model
lies between the old model and the real 2024 SV Hopper trips at every length, and meets the 0.25
target on 5–10-minute legs. The real figures include boarding noise and fixed location effects,
so they are an upper bound for travel time.*

- **A realistic size of ETA error.** Riders now see pickup times that drift the way real ones do.
  That gives lateness, and with it the cancellation model, a real part in the system, instead of
  travel time being the weakest uncertainty.
- **Something for the RL agent to learn that greedy cannot.**
  - Greedy plans every insertion on the hourly means. Lateness a vehicle has already built up is
    in its plan, but the rest of the route is assumed to run at normal speed.
  - With the memory, a vehicle that has been running slow is probably in a slow area, and about
    half of that slowness is still there 10 minutes later.
  - The agent sees each candidate vehicle's lateness (`lateness_pre`/`lateness_post`) and the
    fleet-wide wait gap (`wait_gap_30/60`). So it can learn, for example, not to hand a new pickup
    to a vehicle stuck in a slow area.
  - **Measured, the signal is moderate.** A vehicle that ran 30% slow over the last 10 minutes ran
    on average 8% slow over the next 10, about 50 s on a 10-minute drive. Riders react to ETA rises
    of 3 minutes or more, so it matters most where it adds up over several legs or stops.
  - Without the memory there is almost none. With half-life 0, the correlation is 0.03.
- **The operator's plan stays unbiased.** Both factors average 1, so the hourly means remain the
  right plan on average. The measured ratio of actual to planned time is 0.996, against 0.987
  before: the redraw bias shrank with the lower link CVs and the memory.
- **Lateness now matters, but cancellations did not rise.** More riders run late and pickup times
  spread more widely. The cancellation level stayed where P2.26 set it, so it did not need
  re-tuning.
- **The CVs are simpler and no longer contradict the network.** One pair, with peak at or above
  off-peak, and peak windows that match the slow hours.
- **The change is small and can be switched off.** It adds a few config keys and one extra draw
  per cell per redraw. With the keys absent, the simulation reproduces the old model draw for
  draw.

### Figures from step 2

The figures below use the same runs as the table: the reference day, stock greedy, seeds 42–51,
against the old model with the same peak windows.

![Correlation of a vehicle's slowness over the last 10 minutes with its next 10 and 20 minutes](figures/travel_time_model/fig4_predictability.png)

*The learnable signal. A vehicle's slowness, log(actual ÷ planned), over its last 10 minutes
correlates 0.295 with its next 10 minutes and 0.253 with its next 20. Under the old model it
predicts nothing (0.004 and −0.005). Without the memory it is 0.03.*

![Leg-time CV by hour of day, old and new model](figures/travel_time_model/fig5_leg_cv_by_hour.png)

*How much legs of 3–15 minutes vary, by the hour they start. The new model averages 0.24 against
0.14, and both models peak at 15:00. The peak windows (grey) are a little more variable, because
the link CVs are higher there (0.3 against 0.2).*

![Mean actual over planned travel time by hour of day, old and new model](figures/travel_time_model/fig6_plan_accuracy_by_hour.png)

*Whether the operator's plan is right on average. The new model's actual ÷ planned time averages
1.000 over the day, against 0.987 before. Single hours wobble by about ±3% with no drift; the
19:00 point rests on few legs.*

![Percentiles of pickup time minus quoted time, old and new model](figures/travel_time_model/fig7_pickup_minus_quote.png)

*What riders see: pickup time minus the quoted time, over picked-up riders. Both tails widen. The
90th percentile moves from 2.8 to 4.5 minutes late and the 10th from 1.2 to 2.0 minutes early,
while the median moves from 2 s to 11 s late.*

---

## 5. Limitations and deliberate simplifications

- **More shared variation than Cupertino shows** (a shared CV of 0.31 against at most about
  0.1). This makes the environment more learnable than the real service, and studies using it
  should say so. A sensitivity run with a smaller shared CV, or no memory, is the natural check.
- **No variation per vehicle.** Real ride-to-ride variation from traffic lights, drivers and route
  choice is not represented. All vehicles on a link in a window get the same time.
- **Hard cell borders.** Two adjacent links on either side of a border are independent, and links
  far apart within one cell are tied.
- **One factor per cell for everything in it.** Both directions of a road, and motorways and
  local streets in the same cell, share it. Real commute congestion is often one-directional and
  follows a motorway corridor across cells.
- **The peak's extra variability is link noise, not shared congestion.** So links correlate less
  in the peak (0.49) than off-peak (0.69). In a real city, peak congestion is the more shared
  kind. An alternative was considered (section 6).
- **The variability does not scale with congestion.** That matches the trips, which show flat
  spread, but not the common finding elsewhere that more congested roads vary more.
- **The values are designed, not fitted to traffic data.** They are anchored to the network's
  hourly means and to the trips.
- **Switching off only the memory is not neutral.** With half-life 0, and a shared CV of 0.37 for
  the same leg spread, vehicles ran 5–8% faster than planned at every leg length: a mean ratio of
  0.93.
  - The likely cause is that independent redraws of an area's factor in the middle of a leg let
    vehicles cover more ground during fast draws.
  - The memory prevents this, because each draw resembles the previous one.
  - So half-life 0 is for tests only. Going back to the old model means removing the keys
    (section 7).
- **Travel times do not follow demand.** The simulation uses the same hourly means every day,
  whether it has 356 requests or 634. In the 2024 trips, busier periods run slightly slower:
  - an hour 27% busier than usual is about 2% slower;
  - a day 10% busier than its month's average is 1.3% slower;
  - September and October are 4–7% slower than the hourly means, against about 2% faster in
    January–April and June–July.

  SV Hopper's dozen vans do not cause congestion. The link comes from common causes such as the
  school calendar, weather and events, and possibly from more trips through congested spots on
  busy days. The day and hour effects are small next to the leg spread (about 25%). The seasonal
  gap means autumn days are slightly optimistic in the simulation. A day-level factor tied to
  demand would be a separate item.

---

## 6. Alternatives considered, and why not

| alternative | why not |
|---|---|
| Raise the link CVs | needs about 1.3 per link; heavy tails; redraw bias grows with CV² |
| A shared CV that scales with each area's congestion | the trips show no rise of spread with the hour or with route congestion; more machinery (an index per area and hour, a baseline, smoothing of jumpy hourly means) |
| A separate factor for motorways and other roads | only useful with congestion scaling; SV Hopper legs spend about 5% of their time on motorways |
| Correlation between neighbouring cells | softens the hard borders, but adds complexity; left for later if needed |
| Variation per vehicle (each vehicle's leg gets its own draw) | closest to the trips, but it needs changes where vehicles move and complicates the model; Ritun ruled it out |
| Moving the peak/off-peak difference from the links to the shared factor (links 0.2 in all hours, shared CV 0.31 peak / 0.30 off-peak) | gives the same leg CVs with peak links more correlated (0.69 against 0.67, computed at c_F 0.30); recommended, but the one pair was chosen |
| Keep 10-minute redraws | works, but congestion jumps in larger steps; 5 minutes costs little |
| A model without CVs: incidents, traffic states per area, replaying historical days, resampling the trips, simulated background traffic | each needs data we don't have (daily link speeds), harder tuning, or variation per vehicle; CVs give direct control of the spread, and the trips' spread looks roughly lognormal |

---

## 7. Configuration

New keys get `G_` constants. With them absent, the old model runs draw for draw.

| key | meaning | value in the reference config |
|---|---|---|
| `sto_tt_update_interval` (existing) | seconds between redraws | 300 (was 600) |
| `sto_tt_shared_factor` | `none` or `cell` | `cell` |
| `sto_tt_shared_cv` | the shared factor's CV | 0.31 |
| `sto_tt_shared_half_life` | the memory's half-life, in seconds (0 means no memory) | 1200 |
| `sto_tt_link_cv_peak`, `sto_tt_link_cv_offpeak` | one link-CV pair for every edge, replacing `edges.csv`'s CVs (both or neither) | 0.3, 0.2 |
| `morning_hr_start/end`, `evening_hr_start/end` (existing) | peak windows, both ends inclusive | 28800/35999, 54000/64799 |

- `edges.csv` is not edited. Its per-group CVs stay as `calibration_project` generates them.
- Each redraw makes 37 cell draws first, in sorted cell order, then the edge draws, all on the
  global `np.random`.

### Switching back to the old model

This is config only. The old model then runs draw for draw.

| setting | new model | back to the old model |
|---|---|---|
| `sto_tt_shared_factor` | `cell` | absent or `none` |
| `sto_tt_shared_cv`, `sto_tt_shared_half_life` | 0.31, 1200 | absent |
| `sto_tt_link_cv_peak`, `sto_tt_link_cv_offpeak` | 0.3, 0.2 | absent (the draws use `edges.csv`'s CVs) |
| `sto_tt_update_interval` | 300 | **600**: the old draws every 5 minutes are not the old model |
| `waiting_time_lower_bound`, `waiting_time_upper_bound` | 256.4, 1849.7 (P2.27 did not shift them) | unchanged |
| peak windows | 28800–35999, 54000–64799 | unchanged; the windows before 2027-01-01 were 32400–43200, 57600–68400 |

- **RL checkpoints.** P2.27 adds no observation features, so a policy trained under one model is
  expected to run under the other. That is a useful robustness test, but its results are not
  comparable to its training conditions.
- **Byte-gate baselines.** These are re-established once, with whichever model becomes standard,
  so runs of the other model will differ from them.

---

## 8. How it was checked

**Targets, all met:**
1. a CV of about 0.25 for 5–10-minute legs, in both periods. It is 0.248: 0.268 in the peak and
   0.232 off-peak. For a 10-minute leg, that means 1 in 10 takes over 13.3 minutes, and 1 in 10
   under 7.1;
2. each cell's factor correlates at 0.5 after 20 minutes. It is 0.47, and a single day's path
   reads slightly low;
3. actual ÷ expected stays within 1% of the old model's. It is 0.996, against 0.987.

**Steps:**
1. **Offline:** draw the model along the routes vehicles drove in the reference-day runs, and
   confirm the shared CV. This gave 0.313, and Ritun chose 0.31 (`dev/p2_27_calibrate.py`).
2. **Simulation:** the reference day, 10 seeds, against the old model's runs
   (`dev/p2_27_check.py`). It reports:
   - the leg CV by length and period;
   - the factor's memory;
   - cancellations, lateness and the spread of pickup times;
   - **the predictability check:** how well a vehicle's lateness over the past 10 minutes predicts
     its next 10–20 minutes, with the memory on and off. The correlation is 0.30 with the memory
     and 0.03 without it, so Ritun kept the memory.
3. **The cancellation level:** the level was to be re-tuned if a day left 10–20%, by shifting both
   wait bounds (the P2.26 recipe). Over P2.26's six days it changed by +0.13 points on average.
   The busiest day stays at 21.5%, as it was before P2.27 (22.3%), so Ritun decided no step 3.

**The switch-back check passed.** With the new keys absent and 600-s redraws, the reference day
on seed 42 reproduced the old model's run byte for byte: `1_user-stats.csv`, `2-0_op-stats.csv` and
`final_state.csv` against `results/peakwin_ref_s42`, made with the config of commit `ea57831`.

**Also checked:**
- the keys-absent draws against a verbatim copy of the old loop, in unit tests;
- env-driven greedy equals stock greedy;
- two runs on one seed are byte-identical.

---

## Sources

- **Spec:** `docs/SDPDP_GYM_SPEC_v2.md` — §8 P2.27 (the work item) and §2.5 (the travel-time
  model and the peak windows).
- **Progress log:** `docs/RL_GYM_PROGRESS.md`:
  - "Check: do per-link travel-time draws average out over a route?" (2026-12-31);
  - "Groundwork for P2.27…" (2027-01-01);
  - "Peak windows moved to Ritun's values; the real SV Hopper trips checked…" (2027-01-01);
  - "P2.27 rewritten as a minimal model" (2027-01-01);
  - "Check: do busier periods have slower rides?" (2027-01-01);
  - "P2.27 — STARTED", "PAUSED" (twice) and "DONE" (2027-01-01).
- **Scripts and outputs** (git-ignored, on the working machine only):
  - `studies/example_study/results/cv_check_analysis/` for the route CVs, the previews of the new
    model, link correlations, road groups and the redraw interval;
  - `studies/example_study/results/trip_data_analysis/` for the real trips, including
    `demand_vs_tt.py` for demand against travel times;
  - `studies/example_study/results/p2_27_analysis/` for step 1 and step 2's outputs.
- **Scripts in the repository:**
  - `dev/p2_27_calibrate.py` (step 1);
  - `dev/p2_27_check.py` (step 2);
  - `dev/p2_26_runs.py` (the runs, with `--set` and the factor record);
  - `tests/test_correlated_tt.py`.
- **Figures:** `docs/figures/travel_time_model/` holds copies. They were drawn by
  `studies/example_study/results/p2_27_analysis/figures/make_figures.py` from the step 2 data
  beside it, which `../figures.py` extracted from the runs. Those files are git-ignored and on the
  working machine only.
