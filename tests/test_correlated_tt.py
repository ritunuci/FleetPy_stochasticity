"""P2.27: correlated travel-time variability in `NetworkBasic` (spec §8, P2.27; docs/RL_GYM_TRAVEL_TIME_MODEL.md).

A redraw gives edge e in H3 cell z(e) the time m_e,h * F_z * eps_e: eps_e is today's lognormal draw (optionally with
one CV pair for every edge), F_z a lognormal factor with mean 1 shared by the cell's edges, whose log is a standard
AR(1) across redraws with phi = 0.5 ** (interval / half-life). With the new keys absent the draws must be today's,
draw for draw, using the global random stream exactly as before.

No real network is loaded except in the loader tests (a three-edge network in a temporary folder) and the check of
the reference edges' cells. The statistical tests use fixed seeds and tolerances of several standard errors.

Run just these with:
    python -m unittest tests.test_correlated_tt
"""

import contextlib
import io
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from src.misc.globals import (  # noqa: E402
    G_EVENING_HR_END,
    G_EVENING_HR_START,
    G_MORNING_HR_END,
    G_MORNING_HR_START,
    G_SIM_START_TIME,
    G_SIM_TIME_STEP,
    G_STO_TT_LINK_CV_OFFPEAK,
    G_STO_TT_LINK_CV_PEAK,
    G_STO_TT_SHARED_CV,
    G_STO_TT_SHARED_FACTOR,
    G_STO_TT_SHARED_HALF_LIFE,
    G_STO_TT_UPDATE_INTERVAL,
)
from src.routing.NetworkBasic import NetworkBasic, correlated_tt_config  # noqa: E402

START, STEP, INTERVAL = 25200, 10, 300
BASE = {G_STO_TT_UPDATE_INTERVAL: INTERVAL, G_SIM_START_TIME: START, G_SIM_TIME_STEP: STEP,
        G_MORNING_HR_START: 28800, G_MORNING_HR_END: 35999, G_EVENING_HR_START: 54000, G_EVENING_HR_END: 64799}
CELL = {G_STO_TT_SHARED_FACTOR: "cell", G_STO_TT_SHARED_CV: 0.3, G_STO_TT_SHARED_HALF_LIFE: 1200}
TIMES = [25200, 25500, 28800, 30000, 36000, 54000, 64800]        # off-peak, peak and both boundaries
REFERENCE_EDGES = os.path.join(REPO, "data", "networks", "example_network", "base", "edges.csv")


def legacy_redraw(net, simulation_time):
    """Today's redraw loop in `update_network` (before P2.27), verbatim but returning the draws."""
    simulation_hr = int(simulation_time // 3600)
    clamped_hr = min(max(simulation_hr, 6), 20)
    out = []
    for key, value in net.cv_dict.items():
        from_node, to_node = key
        mean_tt = net.hourly_tt_dict[(from_node, to_node, f"hr_{clamped_hr}")]
        peak_cv, off_peak_cv = value
        out.append((from_node, to_node, net._draw_stochastic_tt_new(simulation_time, mean_tt, peak_cv, off_peak_cv)))
    return out


def synthetic_network(extra=None, n_edges=60, n_cells=5, mean=None, seed=0):
    """A bare `NetworkBasic` with `n_edges` edges spread over `n_cells` cells, configured like the loader does."""
    rng = np.random.default_rng(seed)
    net = NetworkBasic.__new__(NetworkBasic)
    net.stochastic_tt = True
    net.travel_time_file_folders = {}
    net.cv_dict, net.hourly_tt_dict, net.sto_tt_edge_cell_raw = {}, {}, {}
    for i in range(n_edges):
        key = (i, i + 1)
        net.cv_dict[key] = (float(rng.uniform(0.1, 0.9)), float(rng.uniform(0.1, 0.9)))
        for h in range(6, 21):
            net.hourly_tt_dict[(i, i + 1, f"hr_{h}")] = float(mean if mean is not None else rng.uniform(5, 60))
        net.sto_tt_edge_cell_raw[key] = f"8728347{i % n_cells:02d}ffffff"
    params = dict(BASE)
    params.update(extra or {})
    net.scenario_parameters = params
    net._configure_stochastic_tt_schedule(params)
    return net


def redraw(net, times):
    """[(from, to, draw)] of every `_set_stoch_edge_tt` call while `update_network` runs at `times`."""
    recorded = []
    with mock.patch.object(net, "_set_stoch_edge_tt", side_effect=lambda o, d, tt: recorded.append((o, d, tt))):
        for t in times:
            net.update_network(t)
    return recorded


def stream_position():
    state = np.random.get_state()
    return state[1].tobytes(), state[2], state[3], state[4]


def factor_network(n_cells, extra=None):
    """Only what `_advance_shared_factors` reads, for the statistical tests of the factor itself."""
    net = NetworkBasic.__new__(NetworkBasic)
    params = dict(CELL)
    params.update(extra or {})
    net.sto_tt_correlated = correlated_tt_config(params, INTERVAL)
    net.sto_tt_cells = list(range(n_cells))
    net.sto_tt_shared_z = None
    return net


class TestConfig(unittest.TestCase):

    def test_absent_or_empty_keys_mean_off(self):
        for params in ({}, {G_STO_TT_SHARED_FACTOR: None, G_STO_TT_SHARED_CV: None, G_STO_TT_SHARED_HALF_LIFE: None,
                            G_STO_TT_LINK_CV_PEAK: None, G_STO_TT_LINK_CV_OFFPEAK: None}):
            with self.subTest(params=params):
                cfg = correlated_tt_config(params, INTERVAL)
                self.assertEqual((cfg.mode, cfg.shared_cv, cfg.phi, cfg.link_cvs), ("none", None, None, None))

    def test_cell_settings(self):
        cfg = correlated_tt_config(CELL, INTERVAL)
        self.assertEqual(cfg.mode, "cell")
        self.assertAlmostEqual(cfg.sigma, math.sqrt(math.log(1.09)))
        self.assertAlmostEqual(cfg.phi, 0.5 ** (300 / 1200))
        self.assertAlmostEqual(cfg.phi ** 4, 0.5)                        # half left after the half-life
        self.assertEqual(correlated_tt_config(dict(CELL, **{G_STO_TT_SHARED_HALF_LIFE: 0}), INTERVAL).phi, 0.0)
        self.assertAlmostEqual(correlated_tt_config(CELL, 600).phi, 0.5 ** 0.5)   # phi follows the interval

    def test_mode_is_read_case_and_space_insensitively(self):
        self.assertEqual(correlated_tt_config(dict(CELL, **{G_STO_TT_SHARED_FACTOR: " Cell "}), INTERVAL).mode, "cell")
        self.assertEqual(correlated_tt_config({G_STO_TT_SHARED_FACTOR: "NONE"}, INTERVAL).mode, "none")

    def test_the_link_cv_pair(self):
        cfg = correlated_tt_config({G_STO_TT_LINK_CV_PEAK: 0.3, G_STO_TT_LINK_CV_OFFPEAK: 0.2}, INTERVAL)
        self.assertEqual((cfg.mode, cfg.link_cvs), ("none", (0.3, 0.2)))
        self.assertEqual(correlated_tt_config(dict(CELL, **{G_STO_TT_LINK_CV_PEAK: 0, G_STO_TT_LINK_CV_OFFPEAK: 0}),
                                              INTERVAL).link_cvs, (0.0, 0.0))

    def test_refusals_name_the_key(self):
        cases = [
            ({G_STO_TT_SHARED_FACTOR: "area"}, G_STO_TT_SHARED_FACTOR),
            ({G_STO_TT_SHARED_CV: 0.3}, G_STO_TT_SHARED_CV),                                # "none" with a CV
            ({G_STO_TT_SHARED_HALF_LIFE: 1200}, G_STO_TT_SHARED_HALF_LIFE),                 # "none" with a half-life
            (dict(CELL, **{G_STO_TT_SHARED_CV: None}), G_STO_TT_SHARED_CV),
            (dict(CELL, **{G_STO_TT_SHARED_HALF_LIFE: None}), G_STO_TT_SHARED_HALF_LIFE),
            (dict(CELL, **{G_STO_TT_SHARED_CV: -0.1}), G_STO_TT_SHARED_CV),
            (dict(CELL, **{G_STO_TT_SHARED_CV: float("nan")}), G_STO_TT_SHARED_CV),
            (dict(CELL, **{G_STO_TT_SHARED_CV: "0.3"}), G_STO_TT_SHARED_CV),
            (dict(CELL, **{G_STO_TT_SHARED_CV: True}), G_STO_TT_SHARED_CV),
            (dict(CELL, **{G_STO_TT_SHARED_HALF_LIFE: -1}), G_STO_TT_SHARED_HALF_LIFE),
            (dict(CELL, **{G_STO_TT_SHARED_HALF_LIFE: float("inf")}), G_STO_TT_SHARED_HALF_LIFE),
            ({G_STO_TT_LINK_CV_PEAK: 0.3}, G_STO_TT_LINK_CV_OFFPEAK),                       # one of the pair
            ({G_STO_TT_LINK_CV_OFFPEAK: 0.2}, G_STO_TT_LINK_CV_PEAK),
            ({G_STO_TT_LINK_CV_PEAK: -0.3, G_STO_TT_LINK_CV_OFFPEAK: 0.2}, G_STO_TT_LINK_CV_PEAK),
            ({G_STO_TT_LINK_CV_PEAK: 0.3, G_STO_TT_LINK_CV_OFFPEAK: "low"}, G_STO_TT_LINK_CV_OFFPEAK),
        ]
        for params, key in cases:
            with self.subTest(params=params):
                with self.assertRaises(ValueError) as cm:
                    correlated_tt_config(params, INTERVAL)
                self.assertIn(key, str(cm.exception))


class TestKeysAbsent(unittest.TestCase):
    """Absent keys: today's draws, draw for draw, and the same use of the global random stream."""

    def test_today_draws_draw_for_draw(self):
        net = synthetic_network()
        np.random.seed(7)
        new = redraw(net, TIMES)
        after_new = stream_position()
        np.random.seed(7)
        old = [row for t in TIMES for row in legacy_redraw(net, t)]
        self.assertEqual(new, old)
        self.assertEqual(after_new, stream_position())

    def test_the_link_cv_pair_alone_draws_no_extra_numbers(self):
        net = synthetic_network({G_STO_TT_LINK_CV_PEAK: 0.3, G_STO_TT_LINK_CV_OFFPEAK: 0.2})
        np.random.seed(7)
        redraw(net, TIMES)
        after_new = stream_position()
        np.random.seed(7)
        for t in TIMES:
            legacy_redraw(net, t)
        self.assertEqual(after_new, stream_position())


class TestLinkCVPair(unittest.TestCase):

    def test_the_pair_replaces_every_edge_cv(self):
        net = synthetic_network({G_STO_TT_LINK_CV_PEAK: 0.3, G_STO_TT_LINK_CV_OFFPEAK: 0.2})
        with mock.patch.object(net, "_draw_stochastic_tt_new", return_value=10.0) as draw, \
                mock.patch.object(net, "_set_stoch_edge_tt"):
            net.update_network(30000)
        self.assertEqual(draw.call_count, len(net.cv_dict))
        self.assertEqual({call.args[2:] for call in draw.call_args_list}, {(0.3, 0.2)})

    def test_peak_or_offpeak_by_the_redraw_time(self):
        net = synthetic_network({G_STO_TT_LINK_CV_PEAK: 0.3, G_STO_TT_LINK_CV_OFFPEAK: 0.2}, n_edges=20000, mean=10.0)
        np.random.seed(11)
        # times on the 5-min grid from 25200: the peak windows are 28800-35999 and 54000-64799
        for t, want in ((30000, 0.3), (35700, 0.3), (36000, 0.2), (40200, 0.2), (64500, 0.3), (64800, 0.2)):
            with self.subTest(t=t):
                x = np.array([tt for _o, _d, tt in redraw(net, [t])])
                self.assertAlmostEqual(x.mean(), 10.0, delta=0.08)
                self.assertAlmostEqual(x.std() / x.mean(), want, delta=0.01)


class TestSharedFactor(unittest.TestCase):

    def test_mean_one_and_the_configured_cv_in_every_window(self):
        net = factor_network(200000)
        np.random.seed(3)
        for step in range(4):                                             # the first draw and three AR steps
            with self.subTest(step=step):
                f = np.array(net._advance_shared_factors())
                self.assertAlmostEqual(f.mean(), 1.0, delta=0.003)
                self.assertAlmostEqual(f.std() / f.mean(), 0.3, delta=0.003)
                self.assertAlmostEqual(net.sto_tt_shared_z.var(), 1.0, delta=0.015)  # stationary

    def test_every_edge_of_a_cell_gets_the_same_factor_in_a_window(self):
        net = synthetic_network(CELL)
        np.random.seed(5)
        with mock.patch.object(net, "_draw_stochastic_tt_new", return_value=10.0):
            for t in (25200, 25500):
                rows = redraw(net, [t])
                by_cell = {}
                for o, d, tt in rows:
                    by_cell.setdefault(net.sto_tt_edge_cell_index[(o, d)], set()).add(tt)
                with self.subTest(t=t):
                    self.assertEqual(len(by_cell), 5)
                    for i, values in by_cell.items():
                        self.assertEqual(values, {10.0 * net.sto_tt_shared_factors[i]})
                    self.assertEqual(len({v for values in by_cell.values() for v in values}), 5)

    def test_cells_are_independent(self):
        for half_life in (0, 1200):
            with self.subTest(half_life=half_life):
                net = factor_network(2, {G_STO_TT_SHARED_HALF_LIFE: half_life})
                np.random.seed(17)
                z = []
                for _ in range(50000):
                    net._advance_shared_factors()
                    z.append(net.sto_tt_shared_z.copy())
                z = np.array(z)
                self.assertLess(abs(np.corrcoef(z[:, 0], z[:, 1])[0, 1]), 0.04)

    def test_the_memory_is_phi_per_redraw(self):
        phi = 0.5 ** (INTERVAL / 1200)
        net = factor_network(100000)
        np.random.seed(19)
        net._advance_shared_factors()
        z0 = net.sto_tt_shared_z.copy()
        for k in range(1, 5):
            net._advance_shared_factors()
            with self.subTest(k=k):
                self.assertAlmostEqual(np.corrcoef(z0, net.sto_tt_shared_z)[0, 1], phi ** k, delta=0.01)
        self.assertAlmostEqual(np.corrcoef(z0, net.sto_tt_shared_z)[0, 1], 0.5, delta=0.01)   # after 20 min

    def test_no_memory_with_a_zero_half_life(self):
        net = factor_network(100000, {G_STO_TT_SHARED_HALF_LIFE: 0})
        np.random.seed(23)
        net._advance_shared_factors()
        z0 = net.sto_tt_shared_z.copy()
        net._advance_shared_factors()
        self.assertLess(abs(np.corrcoef(z0, net.sto_tt_shared_z)[0, 1]), 0.015)

    def test_a_zero_cv_gives_factor_one(self):
        net = factor_network(10, {G_STO_TT_SHARED_CV: 0})
        self.assertEqual(net._advance_shared_factors(), [1.0] * 10)

    def test_the_draw_order(self):
        """At each redraw: one standard normal per cell in sorted-cell order, then the edges as today."""
        net = synthetic_network(CELL)
        cfg = net.sto_tt_correlated
        np.random.seed(29)
        got = redraw(net, [25200, 25500])
        np.random.seed(29)
        want, z = [], None
        for t in (25200, 25500):
            eta = np.random.standard_normal(len(net.sto_tt_cells))
            z = eta if z is None else cfg.phi * z + math.sqrt(1 - cfg.phi ** 2) * eta
            factors = [float(f) for f in np.exp(cfg.sigma * z - cfg.sigma ** 2 / 2)]
            want += [(o, d, tt * factors[net.sto_tt_edge_cell_index[(o, d)]]) for o, d, tt in legacy_redraw(net, t)]
        self.assertEqual(got, want)
        self.assertEqual(net.sto_tt_cells, sorted(net.sto_tt_cells))


class TestLoader(unittest.TestCase):
    """The loader reads each edge's `mid_h3_id`; "cell" refuses a network without it."""

    def load(self, with_cells, params):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "base")
            os.makedirs(base)
            with open(os.path.join(base, "nodes.csv"), "w") as f:
                f.write("node_index,is_stop_only,pos_x,pos_y\n0,False,0.0,0.0\n1,False,100.0,0.0\n2,False,200.0,0.0\n")
            hour_cols = ",".join(f"hr_{h}" for h in range(24))
            hour_vals = ",".join(str(100.0 + h) for h in range(24))
            cell_col = ",mid_h3_id" if with_cells else ""
            rows = [(0, 1, "872834729ffffff"), (1, 2, "87283470cffffff"), (1, 0, "872834729ffffff")]
            with open(os.path.join(base, "edges.csv"), "w") as f:
                f.write(f"from_node,to_node,distance,travel_time,peak_cv,offpeak_cv,{hour_cols}{cell_col}\n")
                for o, dd, cell in rows:
                    f.write(f"{o},{dd},100.0,10.0,0.3,0.2,{hour_vals}" + (f",{cell}" if with_cells else "") + "\n")
            with open(os.path.join(base, "crs.info"), "w") as f:
                f.write("EPSG:32610")
            with contextlib.redirect_stdout(io.StringIO()):          # the loader prints its progress
                return NetworkBasic(d, stochastic_tt=True, scenario_parameters=dict(BASE, **params))

    def test_cell_mode_reads_the_cells(self):
        net = self.load(True, CELL)
        self.assertEqual(net.sto_tt_cells, ["87283470cffffff", "872834729ffffff"])
        self.assertEqual(net.sto_tt_edge_cell_index, {(0, 1): 1, (1, 2): 0, (1, 0): 1})

    def test_cell_mode_refuses_edges_without_a_cell(self):
        with self.assertRaises(ValueError) as cm:
            self.load(False, CELL)
        self.assertIn("mid_h3_id", str(cm.exception))

    def test_none_needs_no_cell_column(self):
        net = self.load(False, {})
        self.assertEqual((net.sto_tt_correlated.mode, net.sto_tt_cells), ("none", []))


class TestReferenceEdges(unittest.TestCase):

    def test_every_reference_edge_has_one_of_the_37_cells(self):
        """Spec P2.27 VERIFY: the cells are the RL zone features' 37 H3 cells (resolution 7)."""
        cells = pd.read_csv(REFERENCE_EDGES, usecols=["mid_h3_id"]).mid_h3_id
        self.assertFalse(cells.isna().any())
        self.assertTrue(cells.astype(str).str.fullmatch(r"[0-9a-f]{15}").all())
        self.assertEqual(cells.nunique(), 37)


if __name__ == "__main__":
    unittest.main(verbosity=2)
