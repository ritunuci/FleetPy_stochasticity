"""P2.26 steps 2 and 3: stock greedy with the committed config, and the analysis of those runs.

Used to check the diffusion cancellation model in the whole system: the reference day (step 2) and five training
days across demand levels (step 3), seeds 42-51. The progress log's "Record: how the cancellation level was lowered
after the first fit, and how to lower it further" gives the full recipe; `--tag` names the runs of one setting, so
that two settings can sit side by side (P2.26's final runs are `p2_26_shift3`).

    python dev/p2_26_runs.py pairs                                          # the 60 "day seed" pairs, for xargs
    python dev/p2_26_runs.py run --tag T --day 2024-06-20 --seed 42         # one stock-greedy run
    python dev/p2_26_runs.py env --tag T --day 2024-04-16 --seed 42         # env-driven greedy on that pair, compared
    python dev/p2_26_runs.py analyze --tag T [--fit curve_report.json]      # the per-day tables

All 60 runs, six at a time, with the Mac kept awake (about 25 minutes):

    caffeinate -i sh -c 'python dev/p2_26_runs.py pairs | xargs -n 2 -P 6 sh -c \\
        "python dev/p2_26_runs.py run --tag T --day \\$0 --seed \\$1 > /dev/null 2>&1; echo \\$0 \\$1 \\$?"'

`--fit` takes a `dev/fit_diffusion_model.py report --out` JSON evaluated at the real waits (no `--shift-min`). Its
constant-ETA curve is printed beside the simulation's chance of cancelling by offered wait.

How the runs are made. Stock FleetPy: `_base_scenario_parameters()` with, for a training day,
`day_dir_name = corpus` and the day's file set directly. `evaluate.build_greedy_scenario_parameters` cannot be used,
because its `day_dir_for` resolves held-out days only, by design (G2/G3). P2.26 showed this equals env-driven greedy
on a training day (`env`). A read-only hook records, for every accepted rider, the planned pickup the cancellation
walk reads first, so that same-step pushes (a pickup moved before the first read) can be counted; it changes nothing
in the simulation. A run refuses to overwrite an existing folder of the same name unless `--overwrite` is given.

P2.27 additions. `run --set key=value` (repeatable) overrides a scenario parameter in memory only, for example
`--set sto_tt_shared_half_life=0 --set sto_tt_shared_cv=0.37`. Values are read as numbers where they parse, and as
text otherwise. With `sto_tt_shared_factor` "cell", a second read-only hook writes each redraw's time and shared factors
to `p2_27_factors.json` in the run folder.
"""
import argparse
import glob
import json
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(REPO, "studies", "example_study", "results")
CORPUS = os.path.join(REPO, "data", "demand", "example_demand", "matched", "example_network", "corpus")
REF_DAY = "2024-06-20"
#: training days across demand levels: quietest, 10th percentile, median, 90th percentile, busiest (P2.26 step 3)
DAYS = ("2024-04-16", "2024-01-09", "2024-09-18", "2024-10-31", "2024-06-06")
SEEDS = range(42, 52)
#: P2.23's reference-day runs (old diffusion model, declines off), printed for comparison when they exist
BASELINE = "p2_23_s{}"


def name_of(tag, day, seed):
    return f"{tag}_ref_s{seed}" if day in (None, REF_DAY) else f"{tag}_{day}_s{seed}"


def pairs():
    for day in (REF_DAY,) + DAYS:
        for seed in SEEDS:
            print(day, seed)


def run(tag, seed, day, overwrite=False, overrides=None):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import numpy as np  # noqa: F401  (spec §8a: numpy first)
    from src import FleetSimulationBase as FSB
    from src.misc.globals import G_DAY_DIR, G_RANDOM_SEED, G_RQ_FILE, G_SCENARIO_NAME
    from src.misc.init_modules import load_simulation_environment
    from src.rl_gym.evaluate import _base_scenario_parameters, guard_output_dir
    from src.rl_gym.output_integrity import RowCounter, check_episode_output, refuse_synced_path

    first_read = {}
    orig = FSB.FleetSimulationBase._check_request_cancellations_diffusion_model

    def hook(self, sim_time):
        for rid, rq in self.demand.waiting_rq.items():
            op_id = rq.get_chosen_operator()
            if op_id is None or rid in first_read or rq.no_show:
                continue
            first_read[rid] = self.operators[op_id]._return_expected_pickup_time(rid)
        return orig(self, sim_time)
    FSB.FleetSimulationBase._check_request_cancellations_diffusion_model = hook

    params = _base_scenario_parameters()
    row = params[G_SCENARIO_NAME]
    if day not in (None, REF_DAY):
        if not os.path.isfile(os.path.join(CORPUS, f"{day}.csv")):
            raise FileNotFoundError(f"{day} is not a training day in corpus/")
        params[G_DAY_DIR] = "corpus"
        params[G_RQ_FILE] = f"{day}.csv"
    params[G_RANDOM_SEED] = int(seed)
    for key, value in (overrides or {}).items():          # P2.27: in memory only
        params[key] = value
    params[G_SCENARIO_NAME] = name_of(tag, day, seed)
    out = guard_output_dir(params, row)
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise FileExistsError(f"{out} exists; FleetPy would empty it. Use another --tag, or --overwrite.")
    refuse_synced_path(out, "P2.26 output")
    sim = load_simulation_environment(params)
    net = sim.routing_engine
    factors = {"cells": list(getattr(net, "sto_tt_cells", [])), "times": [], "factors": []}
    correlated = getattr(net, "sto_tt_correlated", None)
    if correlated is not None and correlated.mode == "cell":
        advance = net._advance_shared_factors

        def record():                                        # read-only: returns what the network drew
            f = advance()
            factors["times"].append(float(net.sim_time))
            factors["factors"].append(list(f))
            return f
        net._advance_shared_factors = record
    counter = RowCounter.attach(sim)
    sim.run()
    check_episode_output(out, counter)
    with open(os.path.join(out, "p2_26_first_read.json"), "w") as fh:
        json.dump({str(k): (None if v is None else float(v)) for k, v in first_read.items()}, fh)
    if factors["times"]:
        with open(os.path.join(out, "p2_27_factors.json"), "w") as fh:
            json.dump(factors, fh)
    print(out)


def env_run(tag, seed, day):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import filecmp
    import numpy as np  # noqa: F401
    from src.rl_gym.evaluate import DEFAULT_CONSTANT_CFG, DEFAULT_SCENARIO_CFG, output_dir_for
    from src.rl_gym.gym_env import SDPDPAssignmentEnv
    from src.rl_gym.policies import greedy_action
    env = SDPDPAssignmentEnv({"constant_cfg_path": DEFAULT_CONSTANT_CFG, "scenario_cfg_path": DEFAULT_SCENARIO_CFG,
                              "K": 8, "skip_output": False, "env_id": 0, "day_dir": "corpus", "day": day,
                              "episode_seed": int(seed)})
    obs, _ = env.reset()
    done = False
    while not done:
        obs, _r, done, _t, _i = env.step(greedy_action(obs, env.action_masks(), env.observation_layout))
    out = output_dir_for(env.sim.scenario_name)
    env.close()
    stock = os.path.join(RESULTS, name_of(tag, day, seed))
    for f in ("1_user-stats.csv", "2-0_op-stats.csv", "final_state.csv"):
        same = filecmp.cmp(os.path.join(out, f), os.path.join(stock, f), shallow=False)
        print(f, "byte-identical" if same else "DIFFERS")
    print("env output:", out)


def analyze(tag, fit_report):
    import numpy as np
    import pandas as pd
    sys.path.insert(0, REPO)
    from src.rl_gym import kpis

    def one(d, day, seed, hook=True):
        u = pd.read_csv(os.path.join(d, "1_user-stats.csv"))
        k = kpis.kpi_row(d, policy="greedy", day=day, seed=seed)
        acc = u[u.chosen_operator_id.notna()].copy()
        acc["cancelled"] = acc.diffusion_cancelled.astype(str).str.lower().eq("true")
        acc["offered"] = acc.offers.astype(str).str.extract(r"t_wait:([0-9.eE+-]+)")[0].astype(float)
        row = dict(day=day, seed=seed, requests=k["requests"], accepted=len(acc), cancelled=int(acc.cancelled.sum()),
                   served=k["served"], mean_wait=k.get("mean_wait_s", np.nan), km=k.get("fleet_vkt_km", np.nan))
        if hook and "gdm_max_lateness" in acc:
            with open(os.path.join(d, "p2_26_first_read.json")) as fh:
                fr = json.load(fh)
            acc["first_read"] = acc.request_id.astype(str).map(fr).astype(float)
            acc["push"] = acc.first_read - (acc.rq_time + acc.offered)
            c = acc[acc.cancelled]
            delay = c.diffusion_decision_time - c.rq_time
            row.update(cancel_after_rise_3min=int((c.gdm_max_lateness >= 180).sum()),
                       cancel_after_push_5min=int((c.push > 300).sum()),
                       pushed_riders=int((acc.push > 300).sum()),
                       delay_median_min=float(delay.median() / 60) if len(c) else np.nan,
                       delay_first_min=int((delay < 60).sum()),
                       last_2_min=int(((c.rq_time + c.last_wait_time) - c.diffusion_decision_time <= 120).sum()))
        return row, acc

    rows, accs = [], []
    for d in sorted(glob.glob(os.path.join(RESULTS, f"{tag}_*_s*"))):
        m = re.match(re.escape(tag) + r"_(ref|\d{4}-\d{2}-\d{2})_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        day = REF_DAY if m.group(1) == "ref" else m.group(1)
        r, a = one(d, day, int(m.group(2)))
        rows.append(r)
        a["day"] = day
        accs.append(a)
    if not rows:
        raise SystemExit(f"no runs tagged {tag!r} in {RESULTS}")
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    g = df.groupby("day")
    agg = g[["requests", "accepted", "cancelled", "served", "mean_wait", "km"]].mean()
    agg["cancel_share_%"] = 100 * g.cancelled.sum() / g.accepted.sum()
    for col in ("cancel_after_rise_3min", "cancel_after_push_5min", "pushed_riders", "delay_first_min", "last_2_min"):
        if col in df:
            agg[col + "_per_day"] = g[col].mean()
    if "cancel_after_rise_3min" in df:
        agg["share_after_rise_%"] = 100 * g.cancel_after_rise_3min.sum() / g.cancelled.sum()
        agg["share_after_push_%"] = 100 * g.cancel_after_push_5min.sum() / g.cancelled.sum()
        agg["delay_median_min"] = g.delay_median_min.mean()
        agg["first_min_%"] = 100 * g.delay_first_min.sum() / g.cancelled.sum()
        agg["last_2_min_%"] = 100 * g.last_2_min.sum() / g.cancelled.sum()
    agg = agg.sort_values("requests")
    print("=== per day, mean over seeds ===")
    print(agg.round(2).to_string())
    base_dirs = [os.path.join(RESULTS, BASELINE.format(s)) for s in SEEDS]
    if all(os.path.isdir(d) for d in base_dirs):
        b = pd.DataFrame([one(d, REF_DAY, s, hook=False)[0] for d, s in zip(base_dirs, SEEDS)])
        print("\n=== P2.23 reference day (old model, declines off), mean over seeds ===")
        print(b[["accepted", "cancelled", "served", "mean_wait", "km"]].mean().round(2).to_string())
    else:
        print(f"\n(P2.23's reference-day runs {BASELINE.format('42..51')} are not in {RESULTS}; comparison skipped)")
    acc = pd.concat(accs)
    acc["bin"] = (acc.offered // 300 * 5).astype(int)
    curve = acc.groupby(["day", "bin"]).agg(n=("cancelled", "size"), p=("cancelled", "mean")).reset_index()
    pivot = curve.pivot(index="bin", columns="day", values="p").mul(100).round(1)
    pivot["n_all_days"] = curve.groupby("bin").n.sum()
    if fit_report:
        with open(fit_report) as fh:
            res = json.load(fh)["results"]
        pivot["offline_T1_at_bin_end"] = [res.get(f"T1_{b + 5}", {}).get("p_cancel", np.nan) for b in pivot.index]
    print("\n=== P(cancel | offered wait bin, min), % ===")
    print(pivot.to_string())


def parse_overrides(items, ap):
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            ap.error(f"--set takes KEY=VALUE, not {item!r}")
        value = value.strip()
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        out[key.strip()] = value
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("pairs", "run", "env", "analyze"))
    ap.add_argument("--tag", help="run-name prefix, e.g. p2_26_shift3 (required except for pairs)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--day", default=None)
    ap.add_argument("--fit", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="run: override a scenario parameter in memory (repeatable)")
    a = ap.parse_args()
    if a.what == "pairs":
        return pairs()
    if not a.tag:
        ap.error("--tag is required")
    if a.what == "run":
        run(a.tag, a.seed, a.day, a.overwrite, parse_overrides(a.set, ap))
    elif a.what == "env":
        env_run(a.tag, a.seed, a.day)
    else:
        analyze(a.tag, a.fit)


if __name__ == "__main__":
    main()
