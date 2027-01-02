"""P2.27 step 1: confirm the shared CV c_F offline, on the routes vehicles drove (spec §8, P2.27).

For every driven leg of a set of reference-day runs (op-stats `trajectory` = node:time pairs, as
`results/cv_check_analysis/route_cv.py` reads them), the model's exact variance of the leg's travel time is computed,
with each link in the redraw window it was entered in:

    T = sum_i m_i F_{u_i, w_i} eps_i
    Var T = (1 + c_F^2) sum_g c_g^2 S_g^2  +  sum_u sum_{w, w'} M_{u,w} M_{u,w'} (exp(phi^|w - w'| sigma^2) - 1)

g runs over (edge, window) groups with S_g their summed hourly means (a link's own draw is shared only by repeats of
the same edge in the same window), u over cells, M_{u,w} is the summed hourly mean of the leg's links in cell u and
window w, sigma^2 = ln(1 + c_F^2), phi = 0.5 ** (interval / half-life). m is the hourly mean of the window's hour
(clamped 6-20, P2.22), c the link CV of the window's period (peak by the window's start, inclusive ends). The switch
of a draw at a redraw in the middle of an edge (P2.21) is ignored. The leg CV is sqrt(Var T) / sum m, and the
reported figure for a group of legs is the root mean square over them.

    python dev/p2_27_calibrate.py                        # P2.26's reference-day runs, the settled design
    python dev/p2_27_calibrate.py --tag peakwin          # the runs with the new peak windows
    python dev/p2_27_calibrate.py --out results.json     # also write the numbers

Reads only; the run folders are git-ignored and stay on the working machine.
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(REPO, "studies", "example_study", "results")
EDGES = os.path.join(REPO, "data", "networks", "example_network", "base", "edges.csv")
START = 25200
PEAK = ((28800, 35999), (54000, 64799))          # spec §2.5, since 2027-01-01
BINS = [0, 1, 2, 5, 10, 20, 60]                  # minutes of expected leg time
TARGET = 0.25                                    # spec P2.27 target 1, 5-10-min legs


def is_peak(t):
    return any(a <= t <= b for a, b in PEAK)


def load_legs(tag):
    e = pd.read_csv(EDGES)
    key = list(zip(e.from_node, e.to_node))
    cell = dict(zip(key, e.mid_h3_id))
    hr = {h: dict(zip(key, e[f"hr_{h}"])) for h in range(6, 21)}
    legs = []
    dirs = sorted(glob.glob(os.path.join(RESULTS, f"{tag}_ref_s*")))
    if not dirs:
        raise SystemExit(f"no runs {tag}_ref_s* in {RESULTS}")
    for d in dirs:
        o = pd.read_csv(os.path.join(d, "2-0_op-stats.csv"))
        o = o[(o.status == "route") & o.trajectory.notna() & o.start_pos.astype(str).str.endswith(";-1;-1")]
        for traj in o.trajectory:
            pts = [p.split(":") for p in str(traj).split(";") if ":" in p]
            nodes = [int(float(a)) for a, _ in pts]
            times = [float(b) for _, b in pts]
            rows, ok = [], True
            for a, b, ta in zip(nodes, nodes[1:], times):
                k = (a, b)
                if k not in cell:
                    ok = False
                    break
                rows.append((k, cell[k], ta))
            if ok and rows:
                legs.append(rows)
    return legs, hr, len(dirs)


def prepare(legs, hr, interval):
    """Per leg: arrays of hourly mean, peak flag, cell, window, edge; its expected minutes and period."""
    out = []
    for rows in legs:
        w = np.array([int((ta - START) // interval) for _k, _c, ta in rows])
        wstart = START + interval * w
        m = np.array([hr[min(max(int(s // 3600), 6), 20)][k] for (k, _c, _t), s in zip(rows, wstart)])
        pk = np.array([is_peak(s) for s in wstart])
        cells = np.array([c for _k, c, _t in rows])
        edges = [k for k, _c, _t in rows]
        out.append(dict(m=m, peak=pk, cell=cells, w=w, edge=edges, minutes=m.sum() / 60, leg_peak=bool(pk[0])))
    return out


def leg_cv(leg, c_peak, c_off, c_f, half_life, interval):
    m, w = leg["m"], leg["w"]
    c = np.where(leg["peak"], c_peak, c_off)
    s2 = math.log(1 + c_f ** 2)
    phi = 0.0 if half_life == 0 else 0.5 ** (interval / half_life)
    # a link's own draw: shared only by repeats of the same edge in the same window
    own = {}
    for k, wi, mi, ci in zip(leg["edge"], w, m, c):
        g = own.setdefault((k, wi), [0.0, ci])
        g[0] += mi
    var = (1 + c_f ** 2) * sum(ci ** 2 * si ** 2 for si, ci in own.values())
    # the shared factor: same cell, any windows, decaying with phi
    if c_f > 0:
        df = pd.DataFrame({"cell": leg["cell"], "w": w, "m": m}).groupby(["cell", "w"]).m.sum()
        for _cell, block in df.groupby(level=0):
            ws = block.index.get_level_values(1).to_numpy()
            ms = block.to_numpy()
            lag = np.abs(ws[:, None] - ws[None, :])
            var += float(ms @ (np.expm1((phi ** lag) * s2)) @ ms)
    return math.sqrt(var) / m.sum()


def summarize(prepared, c_peak, c_off, c_f, half_life, interval):
    cv = np.array([leg_cv(L, c_peak, c_off, c_f, half_life, interval) for L in prepared])
    mins = np.array([L["minutes"] for L in prepared])
    pk = np.array([L["leg_peak"] for L in prepared])
    rms = lambda mask: float(np.sqrt(np.mean(cv[mask] ** 2))) if mask.any() else float("nan")
    row = {}
    for lo, hi in zip(BINS, BINS[1:]):
        row[f"{lo}-{hi} min"] = rms((mins >= lo) & (mins < hi))
    m510 = (mins >= 5) & (mins < 10)
    row["5-10 peak"], row["5-10 off-peak"] = rms(m510 & pk), rms(m510 & ~pk)
    return row


def solve(prepared, c_peak, c_off, half_life, interval):
    sel = [L for L in prepared if 5 <= L["minutes"] < 10]
    f = lambda c_f: float(np.sqrt(np.mean([leg_cv(L, c_peak, c_off, c_f, half_life, interval) ** 2 for L in sel]))) - TARGET
    return brentq(f, 0.0, 1.0, xtol=1e-4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="p2_26_shift3", help="run-name prefix of the reference-day runs")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    legs, hr, n_runs = load_legs(args.tag)
    print(f"{len(legs)} driven legs from {n_runs} runs tagged {args.tag!r}")
    link = (0.3, 0.2)
    results = {"tag": args.tag, "legs": len(legs), "runs": n_runs, "link_cvs": link, "target": TARGET, "cases": []}
    cases = [("settled: 5-min redraws, half-life 20 min", 300, 1200),
             ("5-min redraws, no memory", 300, 0),
             ("10-min redraws, half-life 20 min", 600, 1200)]
    prepared_by_interval = {}
    for name, interval, half in cases:
        if interval not in prepared_by_interval:
            prepared_by_interval[interval] = prepare(legs, hr, interval)
        prepared = prepared_by_interval[interval]
        c_f = solve(prepared, *link, half, interval)
        row = summarize(prepared, *link, c_f, half, interval)
        results["cases"].append({"case": name, "interval": interval, "half_life": half, "c_F": c_f, "leg_cv": row})
        print(f"\n{name}: c_F = {c_f:.3f} gives {TARGET} on 5-10-min legs")
        print("  " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()))
    prepared = prepared_by_interval[300]
    print("\nsettled design, leg CV for c_F around the solution (5-min redraws, half-life 20 min):")
    for c_f in (0.25, 0.28, 0.30, 0.32, 0.35):
        row = summarize(prepared, *link, c_f, 1200, 300)
        print(f"  c_F {c_f:.2f}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()))
    base = summarize(prepared, *link, 0.0, 1200, 300)
    print("  no shared factor (links 0.3/0.2 only): " + ", ".join(f"{k} {v:.3f}" for k, v in base.items()))
    results["no_shared_factor"] = base
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwritten {args.out}")


if __name__ == "__main__":
    main()
