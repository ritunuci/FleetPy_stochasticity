"""P2.26 step 1: fit the revised diffusion cancellation model to the design targets, offline.

The walk is the one `RequestBase.decision_model` runs since P2.25, vectorised over many riders at once:

    every tick of 1 s, t:   E = max(P, t)      (P = the planned pickup read at the 10 s step start)
                            R = E - t,  L = max(0, E - P_q),  W = R + beta * L
                            q = +1 up to w1, linear to -1 at w2, -1 beyond
                            x <- rho * x + q + N(0, sigma^2);   cancel when x <= theta
    the walk ends at boarding: no step starts at or after the pickup time.

No final keep, no deadline (`decision_threshold_upper`, `max_decision_time` empty). `check` shows, on a sample,
that this copy gives exactly what `decision_model` gives, draw for draw (spec §8, P2.26 step 1).

Design targets (Ritun, 2026-12-31; spec §8, P2.26), met within 3 points, or 1 point where the target is <= 5%:
  1. ETA never changes: P(cancel) at quoted 5/10/15/20/25/30/35 min = <=1 / 3 / 10 / 30 / 65 / 90 / 97 %.
  2. Timing, ETA never changes, riders quoted as in the decline-off reference day: median 3-5 min from the quote to
     the cancellation; <= 10% of cancellations within the first minute; <= 5% in the last 2 min before pickup.
  3. Quoted 10 min, ETA +10 min at minute 3 (pickup at 20 min): ~55%, median 2-5 min after the rise.
     Quoted 10 min, ETA +5 min at minute 3 (pickup at 15 min): ~13%.
  4. Quoted 25 min, ETA falls to 15 min at minute 2 (pickup at 15 min): <= 25% in total.
Target 5, the whole system, is step 2 (a simulation, not this script).

Three of these were relaxed by Ritun (option A, 2026-12-31) after the first fit showed they conflict with the rest under
this model: the 5-min rise was ~20%, the reaction 2-4 min, the improvement <= 20% (progress log, "P2.26 — PAUSED").

The reference config then moved both wait bounds 3 min later (Ritun, option 2, 2026-12-31: cancellations were on the
high side), keeping every other fitted value: the same behaviour, 3 minutes later. `report --shift-min 3` checks the
shifted values against these targets with every scripted wait moved 3 minutes later:

    python dev/fit_diffusion_model.py report --mix mix.csv --params shifted.json --shift-min 3

    python dev/fit_diffusion_model.py mix   --runs <dir> [<dir> ...] --out mix.csv   # offered waits for target 2
    python dev/fit_diffusion_model.py check --mix mix.csv                            # vectorised == decision_model
    python dev/fit_diffusion_model.py search --mix mix.csv --out starts.json         # random search for starts
    python dev/fit_diffusion_model.py fit   --mix mix.csv --out fit.json --start starts.json [--start-index 0]
    python dev/fit_diffusion_model.py report --mix mix.csv --params fit.json [--paths 20000]
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
STEP = 10           # simulation time_step, s
DT = 1              # diffusion_model_time_step, s (fixed in P2.26)
MIN = 60.0

T1_WAITS = (5, 10, 15, 20, 25, 30, 35)
T1_TARGETS = {5: ("<=", 1.0), 10: ("=", 3.0), 15: ("=", 10.0), 20: ("=", 30.0), 25: ("=", 65.0), 30: ("=", 90.0),
              35: ("=", 97.0)}
RISE10_TARGET = 55.0        # %, quoted 10 min, +10 min at minute 3
RISE5_TARGET = 13.0         # %, quoted 10 min, +5 min at minute 3 (relaxed from ~20, option A)
REACTION_MIN, REACTION_MAX = 2.0, 5.0   # median minutes from the +10 min rise to the cancellation (was 2-4)
IMPROVEMENT_MAX = 25.0      # %, quoted 25 min falling to 15 at minute 2 (relaxed from <= 20)


# ---------------------------------------------------------------------------------------------------------------- #
# parameters
# ---------------------------------------------------------------------------------------------------------------- #

def to_model(z):
    """Unconstrained search vector -> model parameters.

    z = (w1 / 60, log(w2 - w1), log(tau), logit(-theta / tau), log(noise_q), beta) where tau = 1 / (1 - rho) is the
    memory in ticks, theta / tau the threshold in units of the steady state (so it lies in (-1, 0)), and noise_q the
    stationary noise SD in the same units: sigma = noise_q * tau * sqrt(1 - rho^2).
    """
    w1 = max(0.0, z[0] * MIN)
    w2 = w1 + float(np.exp(z[1]))
    tau = float(np.exp(z[2]))
    rho = 1.0 - 1.0 / tau
    theta = -tau / (1.0 + np.exp(-z[3]))
    noise_q = float(np.exp(z[4]))
    sigma = noise_q * tau * np.sqrt(1.0 - rho ** 2)
    beta = max(0.0, z[5])
    return dict(waiting_time_lower_bound=w1, waiting_time_upper_bound=w2, decision_feedback_rate=rho,
                random_term_variance=sigma ** 2, decision_threshold_lower=theta, gdm_broken_promise_weight=beta)


def from_model(p):
    tau = 1.0 / (1.0 - p["decision_feedback_rate"])
    rho = p["decision_feedback_rate"]
    noise_q = np.sqrt(p["random_term_variance"]) / (tau * np.sqrt(1.0 - rho ** 2))
    frac = -p["decision_threshold_lower"] / tau
    return np.array([p["waiting_time_lower_bound"] / MIN,
                     np.log(p["waiting_time_upper_bound"] - p["waiting_time_lower_bound"]),
                     np.log(tau), np.log(frac / (1 - frac)), np.log(noise_q), p["gdm_broken_promise_weight"]])


def describe(p):
    tau = 1.0 / (1.0 - p["decision_feedback_rate"])
    return (f"w1 {p['waiting_time_lower_bound']:.0f} s, w2 {p['waiting_time_upper_bound']:.0f} s, "
            f"rho {p['decision_feedback_rate']:.6f} (memory {tau:.0f} s, half-life {tau * np.log(2) / 60:.1f} min), "
            f"sigma^2 {p['random_term_variance']:.4f}, theta {p['decision_threshold_lower']:.2f} "
            f"({p['decision_threshold_lower'] / tau:.3f} of the steady state), beta {p['gdm_broken_promise_weight']:.3f}")


# ---------------------------------------------------------------------------------------------------------------- #
# scenarios: per rider, the quote, one optional change of the planned pickup, and the pickup (boarding) time
# ---------------------------------------------------------------------------------------------------------------- #

def scenarios(mix, n, rng, shift_min=0):
    """name -> dict(quote, t_change, p_after, pickup) arrays of length n; all times in s from the request.

    `shift_min` moves every scripted wait later by that many minutes (targets 1, 3 and 4; the times of the ETA changes
    stay at minute 3 and 2). Target 2's quotes are the reference day's and are not moved. With the two wait bounds
    moved by the same amount this checks "the same behaviour, `shift_min` minutes later" (option 2, P2.26).
    """
    s = {}
    for w in T1_WAITS:
        q = np.full(n, (w + shift_min) * MIN)
        s[f"T1_{w}"] = dict(quote=q, t_change=np.full(n, np.inf), p_after=q, pickup=q)
    q = rng.choice(mix, size=n, replace=True)
    s["T2_mix"] = dict(quote=q, t_change=np.full(n, np.inf), p_after=q, pickup=q)
    for name, quote, t_c, after in (("T3_rise10", 10, 3, 20), ("T3_rise5", 10, 3, 15), ("T4_fall", 25, 2, 15)):
        quote, after = quote + shift_min, after + shift_min
        s[name] = dict(quote=np.full(n, quote * MIN), t_change=np.full(n, t_c * MIN), p_after=np.full(n, after * MIN),
                       pickup=np.full(n, after * MIN))
    return s


def walk(p, sc, noise):
    """Vectorised walk. `noise(j)` returns the standard-normal draws of tick j, one per rider.

    Returns (cancelled, t_cancel): t_cancel is the tick time of the cancellation (s from the request), NaN if kept.
    """
    w1, w2 = p["waiting_time_lower_bound"], p["waiting_time_upper_bound"]
    rho, theta, beta = p["decision_feedback_rate"], p["decision_threshold_lower"], p["gdm_broken_promise_weight"]
    sd = np.sqrt(p["random_term_variance"])
    quote, t_change, p_after, pickup = sc["quote"], sc["t_change"], sc["p_after"], sc["pickup"]
    n = quote.size
    last_tick = int(np.max(np.ceil(pickup / STEP) * STEP))     # ticks j with step start 10*(j//10) < pickup
    x = np.zeros(n)
    alive = np.ones(n, bool)
    t_cancel = np.full(n, np.nan)
    for j in range(0, last_tick, DT):
        step_start = (j // STEP) * STEP
        alive &= step_start < pickup
        if not alive.any():
            break
        planned = np.where(step_start < t_change, quote, p_after)
        eta = np.maximum(planned, j)
        w_eff = (eta - j) + beta * np.maximum(0.0, eta - quote)
        q = np.where(w_eff <= w1, 1.0, np.where(w_eff <= w2, 1 - 2 * ((w_eff - w1) / (w2 - w1)), -1.0))
        eps = noise(j) * sd
        x = np.where(alive, rho * x + q + eps, x)
        hit = alive & (x <= theta)
        t_cancel[hit] = j
        alive &= ~hit
    return ~np.isnan(t_cancel), t_cancel


def evaluate(p, mix, n, seed=20261231, shift_min=0):
    rng = np.random.default_rng(seed)
    sc_all = scenarios(mix, n, rng, shift_min)
    names = list(sc_all)
    cat = {k: np.concatenate([sc_all[nm][k] for nm in names]) for k in ("quote", "t_change", "p_after", "pickup")}
    noise_rng = np.random.default_rng(seed + 1)
    total = cat["quote"].size
    cancelled, t_cancel = walk(p, cat, lambda j: noise_rng.standard_normal(total))
    out = {}
    for i, nm in enumerate(names):
        sl = slice(i * n, (i + 1) * n)
        c, t = cancelled[sl], t_cancel[sl]
        r = dict(p_cancel=100.0 * c.mean())
        if c.any():
            r["median_min"] = float(np.median(t[c])) / MIN
            r["share_first_min"] = 100.0 * float(np.mean(t[c] < 60))
            r["share_last_2_min"] = 100.0 * float(np.mean((sc_all[nm]["pickup"][c] - t[c]) <= 120))
            if nm.startswith("T3"):
                r["median_after_rise_min"] = float(np.median(t[c] - sc_all[nm]["t_change"][c])) / MIN
        out[nm] = r
    return out


def loss(res):
    """Squared misses in units of each target's tolerance; ranges and one-sided bounds cost only outside."""
    def tol(target):
        return 1.0 if target <= 5 else 3.0
    total = 0.0
    for w, (kind, target) in T1_TARGETS.items():
        v = res[f"T1_{w}"]["p_cancel"]
        miss = max(0.0, v - target) if kind == "<=" else v - target
        total += (miss / tol(target)) ** 2
    m = res["T2_mix"]
    total += (max(0.0, 3.0 - m.get("median_min", 0.0)) + max(0.0, m.get("median_min", 99) - 5.0)) ** 2 / 0.25
    total += (max(0.0, m.get("share_first_min", 0.0) - 10.0) / 3.0) ** 2
    total += (max(0.0, m.get("share_last_2_min", 0.0) - 5.0) / 1.0) ** 2
    r10 = res["T3_rise10"]
    total += ((r10["p_cancel"] - RISE10_TARGET) / 3.0) ** 2
    mr = r10.get("median_after_rise_min", 0.0)
    total += (max(0.0, REACTION_MIN - mr) + max(0.0, mr - REACTION_MAX)) ** 2 / 0.25
    total += ((res["T3_rise5"]["p_cancel"] - RISE5_TARGET) / 3.0) ** 2
    total += (max(0.0, res["T4_fall"]["p_cancel"] - IMPROVEMENT_MAX) / 3.0) ** 2
    return total


def table(res):
    lines = ["target                                              achieved      target"]
    for w, (kind, target) in T1_TARGETS.items():
        lines.append(f"1  ETA never changes, quoted {w:2d} min: P(cancel)     {res[f'T1_{w}']['p_cancel']:6.1f} %   "
                     f"{'<= ' if kind == '<=' else ''}{target:g} %")
    m = res["T2_mix"]
    lines += [f"2  timing (reference-day quotes): P(cancel)          {m['p_cancel']:6.1f} %   (no target)",
              f"   median quote -> cancellation                     {m.get('median_min', float('nan')):6.1f} min 3-5 min",
              f"   share within the first minute                     {m.get('share_first_min', float('nan')):6.1f} %   <= 10 %",
              f"   share in the last 2 min before pickup             {m.get('share_last_2_min', float('nan')):6.1f} %   <= 5 %"]
    r10, r5, f = res["T3_rise10"], res["T3_rise5"], res["T4_fall"]
    lines += [f"3  quoted 10, +10 min at minute 3: P(cancel)         {r10['p_cancel']:6.1f} %   ~{RISE10_TARGET:g} % "
              f"(20-min quote: {res['T1_20']['p_cancel']:.1f} %)",
              f"   median after the rise                             {r10.get('median_after_rise_min', float('nan')):6.1f} min "
              f"{REACTION_MIN:g}-{REACTION_MAX:g} min",
              f"   quoted 10, +5 min at minute 3: P(cancel)          {r5['p_cancel']:6.1f} %   ~{RISE5_TARGET:g} % "
              f"(15-min quote: {res['T1_15']['p_cancel']:.1f} %)",
              f"4  quoted 25, falls to 15 at minute 2: P(cancel)     {f['p_cancel']:6.1f} %   <= {IMPROVEMENT_MAX:g} %"]
    return "\n".join(lines)


def met(res):
    ok = {}
    for w, (kind, target) in T1_TARGETS.items():
        v, t = res[f"T1_{w}"]["p_cancel"], (1.0 if target <= 5 else 3.0)
        ok[f"1: {w} min"] = bool(v <= target + (0 if kind == "<=" else t) and (kind == "<=" or v >= target - t))
    m = res["T2_mix"]
    ok["2: median 3-5 min"] = 3.0 <= m.get("median_min", -1) <= 5.0
    ok["2: <=10% in the first minute"] = m.get("share_first_min", 100) <= 10.0
    ok["2: <=5% in the last 2 min"] = m.get("share_last_2_min", 100) <= 5.0
    ok[f"3: +10 min ~{RISE10_TARGET:g}%"] = abs(res["T3_rise10"]["p_cancel"] - RISE10_TARGET) <= 3.0
    ok[f"3: median {REACTION_MIN:g}-{REACTION_MAX:g} min after the rise"] = \
        REACTION_MIN <= res["T3_rise10"].get("median_after_rise_min", -1) <= REACTION_MAX
    ok[f"3: +5 min ~{RISE5_TARGET:g}%"] = abs(res["T3_rise5"]["p_cancel"] - RISE5_TARGET) <= 3.0
    ok[f"4: <={IMPROVEMENT_MAX:g}%"] = res["T4_fall"]["p_cancel"] <= IMPROVEMENT_MAX
    return {k: bool(v) for k, v in ok.items()}


# ---------------------------------------------------------------------------------------------------------------- #
# commands
# ---------------------------------------------------------------------------------------------------------------- #

def cmd_mix(args):
    import pandas as pd
    waits = []
    for d in args.runs:
        u = pd.read_csv(os.path.join(d, "1_user-stats.csv"))
        acc = u[u.chosen_operator_id.notna()]
        w = acc["offers"].astype(str).str.extract(r"t_wait:([0-9.eE+-]+)")[0].astype(float)
        waits.append(w.dropna())
    w = pd.concat(waits)
    w.to_frame("offered_wait_s").to_csv(args.out, index=False)
    print(f"{len(w)} offered waits of accepted riders from {len(args.runs)} runs -> {args.out}; "
          f"median {w.median() / MIN:.1f} min, 90th percentile {w.quantile(0.9) / MIN:.1f} min")


def load_mix(path):
    import pandas as pd
    return pd.read_csv(path)["offered_wait_s"].to_numpy(float)


def cmd_check(args):
    """The vectorised walk against `RequestBase.decision_model` itself, draw for draw, on a sample of riders."""
    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from src.misc.globals import (G_DECISION_THRESHOLD_LOWER, G_DIFF_TIME_STEP, G_ETA_UPDATE_INTERVAL,
                                  G_FEEDBACK_RATE, G_GDM_BROKEN_PROMISE_WEIGHT, G_GDM_WAIT_MEASURE,
                                  G_RAND_TERM_VARIANCE, G_SIM_TIME_STEP, G_WAIT_LOWER_BOUND, G_WAIT_UPPER_BOUND)
    import test_diffusion_model as T
    p = dict(waiting_time_lower_bound=600.0, waiting_time_upper_bound=1800.0, decision_feedback_rate=0.995,
             random_term_variance=16.0, decision_threshold_lower=-100.0, gdm_broken_promise_weight=1.0)
    sc_params = {G_SIM_TIME_STEP: STEP, G_WAIT_LOWER_BOUND: p["waiting_time_lower_bound"],
                 G_WAIT_UPPER_BOUND: p["waiting_time_upper_bound"], G_DIFF_TIME_STEP: DT,
                 G_FEEDBACK_RATE: p["decision_feedback_rate"], G_RAND_TERM_VARIANCE: p["random_term_variance"],
                 G_DECISION_THRESHOLD_LOWER: p["decision_threshold_lower"], G_ETA_UPDATE_INTERVAL: STEP,
                 G_GDM_WAIT_MEASURE: "remaining", G_GDM_BROKEN_PROMISE_WEIGHT: p["gdm_broken_promise_weight"]}
    mix = load_mix(args.mix)
    sc = scenarios(mix, args.n, np.random.default_rng(3))
    n_same = n_total = n_cancel = 0
    for name, s in sc.items():
        for i in range(args.n):
            one = {k: s[k][i:i + 1] for k in s}
            seed = 1000 * len(name) + i
            ticks = int(np.ceil(one["pickup"][0] / STEP) * STEP) + STEP
            draws = np.random.RandomState(seed).standard_normal(ticks)
            c_vec, t_vec = walk(p, one, lambda j: draws[j:j + 1])
            rq = T.make_rider(sc_params, quoted_wait=float(one["quote"][0]))
            t_c, after = T.RQ_TIME + one["t_change"][0], T.RQ_TIME + one["p_after"][0]
            eta = (lambda t, q=T.RQ_TIME + float(one["quote"][0]), tc=t_c, a=after: q if t < tc else a)
            np.random.seed(seed)
            c_ref, t_ref, _ = T.run_walk(rq, sc_params, eta, T.RQ_TIME + one["pickup"][0])
            same = bool(c_vec[0]) == bool(c_ref) and (not c_ref or t_vec[0] == t_ref - T.RQ_TIME)
            n_same += same
            n_total += 1
            n_cancel += bool(c_ref)
            if not same:
                print(f"DIFFERS {name} #{i}: vectorised {c_vec[0]} at {t_vec[0]}, decision_model {c_ref} at {t_ref}")
    print(f"check: {n_same} of {n_total} riders identical (outcome and cancellation tick); "
          f"{n_cancel} of them cancelled")
    return n_same == n_total


def cmd_search(args):
    """Random search over wide ranges, to find starting points for `fit`. Writes the best `--keep` to `--out`."""
    mix = load_mix(args.mix)
    rng = np.random.default_rng(args.seed)
    found = []
    t0 = time.time()
    for i in range(args.samples):
        tau = float(np.exp(rng.uniform(np.log(30), np.log(900))))
        frac = float(rng.uniform(0.05, 0.95))
        z = np.array([rng.uniform(0, 20), rng.uniform(np.log(120), np.log(2400)), np.log(tau),
                      np.log(frac / (1 - frac)), rng.uniform(np.log(0.02), np.log(1.0)), rng.uniform(0, 3)])
        p = to_model(z)
        val = loss(evaluate(p, mix, args.paths))
        found.append((val, p))
        if (i + 1) % 25 == 0:
            best = min(found, key=lambda t: t[0])
            print(f"[{i + 1:4d}, {time.time() - t0:6.0f} s] best loss {best[0]:9.2f} | {describe(best[1])}", flush=True)
    found.sort(key=lambda t: t[0])
    json.dump([dict(loss=v, params=p) for v, p in found[:args.keep]], open(args.out, "w"), indent=1)
    for v, p in found[:args.keep]:
        print(f"loss {v:9.2f} | {describe(p)}")


def cmd_fit(args):
    from scipy.optimize import minimize
    mix = load_mix(args.mix)
    z0 = from_model(dict(waiting_time_lower_bound=600.0, waiting_time_upper_bound=2100.0, decision_feedback_rate=1 - 1 / 200,
                         random_term_variance=(0.15 * 200 * np.sqrt(1 - (1 - 1 / 200) ** 2)) ** 2,
                         decision_threshold_lower=-100.0, gdm_broken_promise_weight=1.0))
    if args.start:
        start = json.load(open(args.start))
        start = start[args.start_index] if isinstance(start, list) else start
        z0 = from_model(start["params"])
    log = []
    t0 = time.time()

    def f(z):
        p = to_model(z)
        res = evaluate(p, mix, args.paths)
        val = loss(res)
        log.append(val)
        if len(log) % 10 == 1:
            print(f"[{len(log):4d}, {time.time() - t0:6.0f} s] loss {val:9.3f} best {min(log):9.3f} | {describe(p)}",
                  flush=True)
        return val

    r = minimize(f, z0, method="Nelder-Mead",
                 options=dict(maxfev=args.maxfev, xatol=1e-3, fatol=1e-3, initial_simplex=None, adaptive=True))
    p = to_model(r.x)
    res = evaluate(p, mix, args.paths)
    json.dump(dict(params=p, loss=loss(res), paths=args.paths, evaluations=len(log), results=res), open(args.out, "w"),
              indent=1)
    print(f"done: {len(log)} evaluations, loss {loss(res):.3f}\n{describe(p)}\n{table(res)}")


def cmd_report(args):
    mix = load_mix(args.mix)
    p = json.load(open(args.params))["params"]
    res = evaluate(p, mix, args.paths, seed=args.seed, shift_min=args.shift_min)
    ok = met(res)
    print(describe(p))
    print(f"{args.paths} paths per scenario, seed {args.seed}; loss {loss(res):.3f}")
    if args.shift_min:
        print(f"every scripted wait moved {args.shift_min:g} min later (targets 1, 3, 4; target 2's quotes unmoved): "
              f"the rows below read as 'quoted {args.shift_min:g} min longer'")
    print(table(res))
    print("targets met: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in ok.items()))
    if args.out:
        json.dump(dict(params=p, paths=args.paths, seed=args.seed, shift_min=args.shift_min, loss=loss(res),
                       results=res, met=ok), open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("mix"); a.add_argument("--runs", nargs="+", required=True); a.add_argument("--out", required=True)
    a = sub.add_parser("check"); a.add_argument("--mix", required=True); a.add_argument("--n", type=int, default=30)
    a = sub.add_parser("search"); a.add_argument("--mix", required=True); a.add_argument("--out", required=True)
    a.add_argument("--samples", type=int, default=400); a.add_argument("--paths", type=int, default=2000)
    a.add_argument("--keep", type=int, default=5); a.add_argument("--seed", type=int, default=1)
    a = sub.add_parser("fit"); a.add_argument("--mix", required=True); a.add_argument("--out", required=True)
    a.add_argument("--paths", type=int, default=4000); a.add_argument("--maxfev", type=int, default=600)
    a.add_argument("--start", default=None); a.add_argument("--start-index", type=int, default=0)
    a = sub.add_parser("report"); a.add_argument("--mix", required=True); a.add_argument("--params", required=True)
    a.add_argument("--paths", type=int, default=20000); a.add_argument("--seed", type=int, default=20270101)
    a.add_argument("--out", default=None); a.add_argument("--shift-min", type=float, default=0)
    args = ap.parse_args()
    if args.cmd == "check":
        sys.exit(0 if cmd_check(args) else 1)
    {"mix": cmd_mix, "search": cmd_search, "fit": cmd_fit, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
