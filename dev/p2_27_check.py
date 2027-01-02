"""P2.27 step 2: the new travel-time model in the simulation, against another setting (spec §8, P2.27).

Reads reference-day runs made with `dev/p2_26_runs.py run --tag T` (folders `T_ref_s42` ... `T_ref_s51`) and prints,
per tag, side by side:

- legs: a driven leg's actual time / expected time, where expected is the hourly mean of the redraw in force when the
  vehicle entered each link (the run's own `sto_tt_update_interval`, read from its `00_config.json`). The CV by leg
  length and, for 5-10-min legs, by period (peak by the redraw's start: 08:00-10:00 and 15:00-18:00, inclusive ends),
  and the mean ratio weighted by expected time (targets 1 and 3). Also the per-link CV by road group and period.
- factors: from `p2_27_factors.json` (written by the run script with sto_tt_shared_factor "cell"), the factor's mean
  and CV, and the autocorrelation of log F by lag in minutes, against 0.5 ** (lag / 20) (target 2).
- predictability: per vehicle and 5-min grid time t, the log of actual / expected over the links entered in
  [t - 10 min, t) against that over [t, t + 10 min) and [t, t + 20 min), each window with at least 3 min of expected
  driving. The correlation is how much of a vehicle's coming slowness its recent slowness foretells.
- system: accepted, the cancellation share, served, mean wait, fleet km; riders never late against the quote and
  riders late by more than 5 min at some point (`gdm_max_lateness`, accepted riders); pickup minus quote for picked-up
  riders (median, 90th percentile, SD). All means over seeds.

    python dev/p2_27_check.py peakwin p2_27 p2_27_nomem

Reads only; the run folders are git-ignored and stay on the working machine.
"""
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(REPO, "studies", "example_study", "results")
EDGES = os.path.join(REPO, "data", "networks", "example_network", "base", "edges.csv")
START = 25200
PEAK = ((28800, 35999), (54000, 64799))
BINS = [0, 1, 2, 5, 10, 20, 60]


def is_peak(t):
    return any(a <= t <= b for a, b in PEAK)


def run_dirs(tag):
    dirs = sorted(glob.glob(os.path.join(RESULTS, f"{tag}_ref_s*")))
    if not dirs:
        raise SystemExit(f"no runs {tag}_ref_s* in {RESULTS}")
    return dirs


def interval_of(d):
    with open(os.path.join(d, "00_config.json")) as fh:
        return int(json.load(fh)["scenario_parameters"]["sto_tt_update_interval"])


def traversals(tag, edges):
    """One row per link traversal: run, vehicle, leg, entry time, actual s, expected s, group, period."""
    key = list(zip(edges.from_node, edges.to_node))
    hr = {h: dict(zip(key, edges[f"hr_{h}"])) for h in range(6, 21)}
    grp = dict(zip(key, edges.highway_group))
    rows = []
    for d in run_dirs(tag):
        interval = interval_of(d)
        o = pd.read_csv(os.path.join(d, "2-0_op-stats.csv"))
        o = o[(o.status == "route") & o.trajectory.notna() & o.start_pos.astype(str).str.endswith(";-1;-1")]
        for leg_no, (vid, traj) in enumerate(zip(o.vehicle_id, o.trajectory)):
            pts = [p.split(":") for p in str(traj).split(";") if ":" in p]
            nodes = [int(float(a)) for a, _ in pts]
            times = [float(b) for _, b in pts]
            cur = []
            for a, b, ta, tb in zip(nodes, nodes[1:], times, times[1:]):
                k = (a, b)
                if k not in grp:
                    cur = None
                    break
                r = START + interval * math.floor((ta - START) / interval)
                cur.append((os.path.basename(d), vid, leg_no, ta, tb - ta, hr[min(max(int(r // 3600), 6), 20)][k],
                            grp[k], is_peak(r)))
            if cur:
                rows += cur
    return pd.DataFrame(rows, columns=["run", "vid", "leg", "t", "act", "exp", "grp", "peak"])


def legs_table(T):
    g = T.groupby(["run", "leg"])
    L = pd.DataFrame({"act": g.act.sum(), "exp": g.exp.sum(), "peak": g.peak.first()})
    L["ratio"] = L.act / L.exp
    L["bin"] = pd.cut(L.exp / 60, BINS, right=False)
    out = {f"{b.left}-{b.right} min": float(x.ratio.std()) for b, x in L.groupby("bin", observed=True)}
    m510 = (L.exp >= 300) & (L.exp < 600)
    out["5-10 peak"] = float(L.ratio[m510 & L.peak].std())
    out["5-10 off-peak"] = float(L.ratio[m510 & ~L.peak].std())
    out["mean ratio"] = float(np.average(L.ratio, weights=L.exp))
    out["legs"] = int(len(L))
    link = T.assign(r=T.act / T.exp).groupby(["grp", "peak"]).r.agg(["mean", "std"])
    return out, link


def factors_table(tag):
    logs, n = [], 0
    for d in run_dirs(tag):
        f = os.path.join(d, "p2_27_factors.json")
        if not os.path.isfile(f):
            return None
        with open(f) as fh:
            data = json.load(fh)
        F = np.array(data["factors"])
        logs.append((np.log(F), float(np.diff(data["times"]).min())))
        n += 1
    interval = logs[0][1]
    allF = np.exp(np.concatenate([x for x, _ in logs]))
    out = {"runs": n, "F mean": float(allF.mean()), "F CV": float(allF.std() / allF.mean())}
    for lag_min in (5, 10, 20, 30, 40):
        k = int(round(lag_min * 60 / interval))
        if k < 1:
            continue
        xs, ys = [], []
        for x, _ in logs:
            x = x - x.mean(axis=0)                # centre each cell's path of this run
            xs.append(x[:-k].ravel()); ys.append(x[k:].ravel())
        out[f"autocorr {lag_min} min"] = float(np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1])
        out[f"design {lag_min} min"] = 0.5 ** (lag_min / 20)
    return out


def predictability(T):
    out = {}
    for horizon in (600, 1200):
        xs, ys = [], []
        for (_run, _vid), v in T.groupby(["run", "vid"]):
            t, a, e = v.t.to_numpy(), v.act.to_numpy(), v.exp.to_numpy()
            order = np.argsort(t); t, a, e = t[order], a[order], e[order]
            ca, ce = np.concatenate([[0], np.cumsum(a)]), np.concatenate([[0], np.cumsum(e)])
            def window(lo, hi):
                i, j = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "left")
                return ca[j] - ca[i], ce[j] - ce[i]
            for g in range(START + 600, 70000 - horizon + 1, 300):
                pa, pe = window(g - 600, g)
                na, ne = window(g, g + horizon)
                if pe >= 180 and ne >= 180:
                    xs.append(math.log(pa / pe)); ys.append(math.log(na / ne))
        xs, ys = np.array(xs), np.array(ys)
        out[f"next {horizon // 60} min: corr"] = float(np.corrcoef(xs, ys)[0, 1])
        out[f"next {horizon // 60} min: samples"] = int(len(xs))
    return out


def system_table(tag):
    sys.path.insert(0, REPO)
    from src.rl_gym import kpis
    rows = []
    for d in run_dirs(tag):
        seed = int(d.rsplit("_s", 1)[1])
        u = pd.read_csv(os.path.join(d, "1_user-stats.csv"))
        k = kpis.kpi_row(d, policy="greedy", day="2024-06-20", seed=seed)
        acc = u[u.chosen_operator_id.notna()]
        canc = acc.diffusion_cancelled.astype(str).str.lower().eq("true")
        late = acc.gdm_max_lateness.dropna()
        picked = acc[acc.pickup_time.notna() & acc.gdm_quoted_pickup_time.notna()]
        pq = picked.pickup_time - picked.gdm_quoted_pickup_time
        rows.append({"accepted": len(acc), "cancel share %": 100 * canc.mean(), "served": k["served"],
                     "mean wait s": k.get("mean_wait_s", np.nan), "fleet km": k.get("fleet_vkt_km", np.nan),
                     "never late %": 100 * (late <= 0).mean(), "late > 5 min %": 100 * (late > 300).mean(),
                     "pickup-quote median s": pq.median(), "pickup-quote p90 s": pq.quantile(0.9),
                     "pickup-quote SD s": pq.std()})
    df = pd.DataFrame(rows)
    out = df.mean().to_dict()
    out["cancel share SD %"] = float(df["cancel share %"].std())
    return out


def main():
    tags = sys.argv[1:] or ["peakwin", "p2_27", "p2_27_nomem"]
    edges = pd.read_csv(EDGES)
    legs, links, facs, preds, systems = {}, {}, {}, {}, {}
    for tag in tags:
        T = traversals(tag, edges)
        legs[tag], links[tag] = legs_table(T)
        facs[tag] = factors_table(tag)
        preds[tag] = predictability(T)
        systems[tag] = system_table(tag)
    pd.set_option("display.width", 200)
    print("=== legs: actual / expected (targets 1 and 3) ===")
    print(pd.DataFrame(legs).round(3).to_string())
    print("\n=== links: actual / expected, mean and CV (std) by road group and period (True = peak) ===")
    print(pd.concat(links, axis=1).round(3).to_string())
    print("\n=== shared factors (target 2) ===")
    print(pd.DataFrame({t: f for t, f in facs.items() if f}).round(3).to_string())
    print("\n=== predictability: a vehicle's slowness over the last 10 min against its next 10 / 20 min ===")
    print(pd.DataFrame(preds).round(3).to_string())
    print("\n=== system, reference day, means over seeds ===")
    print(pd.DataFrame(systems).round(2).to_string())


if __name__ == "__main__":
    main()
