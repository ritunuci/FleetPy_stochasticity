"""The stochastic travel-time redraw schedule in `NetworkBasic`.

Travel times are redrawn at `start_time` and every `sto_tt_update_interval` seconds after it, with no
end, so the post-`end_time` tail keeps being redrawn. This replaced the explicit `sto_time_stamps` list.
Whether vehicles move on the realized draws is `stochastic_tt`'s decision alone, no longer the
schedule's.

Each redraw is centred on the current hour's mean, `hr_{t // 3600}` clamped to 6..20, which is the
hour of the operator folder in force (P2.22); it used to be the nearest hour's (`round`).

No real network is loaded: the tests work on a bare `NetworkBasic` with only the attributes the
method under test reads, apart from the loader test, which builds a two-node network in a temporary
folder, and the reference-schedule test, which reads the reference config and its
`network_dynamics.csv`. The module runs in well under a second.

Run just these with:
    python -m unittest tests.test_stochastic_tt_schedule
"""

import bisect
import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from src.misc.globals import (  # noqa: E402
    G_NETWORK_NAME,
    G_NW_DYNAMIC_F,
    G_SIM_START_TIME,
    G_SIM_TIME_STEP,
    G_STO_TIME_STAMPS,
    G_STO_TT_UPDATE_INTERVAL,
)
from src.routing.NetworkBasic import Edge, NetworkBasic, Node  # noqa: E402

START = 25200
STEP = 10
CONSTANT_CFG = os.path.join(REPO, "studies", "example_study", "scenarios",
                            "constant_config_depot_cali_sc_1.csv")


def bare_network(**attributes):
    net = NetworkBasic.__new__(NetworkBasic)
    for name, value in attributes.items():
        setattr(net, name, value)
    return net


def configured(interval=600, start=START, step=STEP):
    net = bare_network()
    net._configure_stochastic_tt_schedule(
        {G_STO_TT_UPDATE_INTERVAL: interval, G_SIM_START_TIME: start, G_SIM_TIME_STEP: step})
    return net


class TestSchedule(unittest.TestCase):

    def test_redraws_at_start_and_every_interval_after_it(self):
        net = configured()
        on_the_grid = [t for t in range(START - 1200, 90000 + 1, STEP) if net._is_stochastic_tt_update_time(t)]
        self.assertEqual(on_the_grid, list(range(START, 90000 + 1, 600)))

    def test_it_is_open_ended_through_the_tail(self):
        net = configured()
        for t in (70200, 72000, 84000):          # past end_time 70000, inside the tail cap
            with self.subTest(t=t):
                self.assertTrue(net._is_stochastic_tt_update_time(t))

    def test_the_old_two_minute_offset_is_gone(self):
        net = configured()
        for t in (25320, 25920, 69720):
            with self.subTest(t=t):
                self.assertFalse(net._is_stochastic_tt_update_time(t))

    def test_nothing_before_start_time(self):
        net = configured()
        self.assertFalse(net._is_stochastic_tt_update_time(START - 600))

    def test_a_whole_float_interval_is_accepted(self):
        self.assertEqual(configured(interval=600.0).sto_tt_update_interval, 600)


class TestValidation(unittest.TestCase):

    def test_a_missing_interval_names_the_key_and_the_retired_list(self):
        with self.assertRaises(IOError) as cm:
            bare_network()._configure_stochastic_tt_schedule({G_SIM_START_TIME: START, G_SIM_TIME_STEP: STEP})
        self.assertIn(G_STO_TT_UPDATE_INTERVAL, str(cm.exception))
        self.assertIn(G_STO_TIME_STAMPS, str(cm.exception))

    def test_an_invalid_interval_is_refused(self):
        for bad in (0, -600, 605, 600.5, "ten minutes"):     # 605: off the 10 s time grid
            with self.subTest(interval=bad):
                with self.assertRaises(ValueError) as cm:
                    configured(interval=bad)
                self.assertIn(G_STO_TT_UPDATE_INTERVAL, str(cm.exception))


class TestUpdateNetwork(unittest.TestCase):
    """`update_network` redraws exactly on the schedule, and only with `stochastic_tt` on."""

    def network(self, stochastic_tt):
        net = configured() if stochastic_tt else bare_network()
        net.stochastic_tt = stochastic_tt
        net.travel_time_file_folders = {}
        net.cv_dict = {(0, 1): (0.3, 0.2), (1, 0): (0.3, 0.2)}
        net.hourly_tt_dict = {(o, d, f"hr_{h}"): 10.0 for (o, d) in net.cv_dict for h in range(7, 21)}
        return net

    def redraws(self, net, times):
        with mock.patch.object(net, "_draw_stochastic_tt_new", return_value=12.0), \
                mock.patch.object(net, "_set_stoch_edge_tt") as set_edge:
            for t in times:
                net.update_network(t)
        return set_edge.call_count

    def test_every_edge_is_redrawn_at_each_scheduled_time_only(self):
        net = self.network(stochastic_tt=True)
        self.assertEqual(self.redraws(net, range(START, START + 1200 + 1, STEP)), 3 * 2)   # 3 times x 2 edges

    def test_nothing_is_redrawn_with_stochastic_tt_off(self):
        self.assertEqual(self.redraws(self.network(stochastic_tt=False), [START, START + 600]), 0)


class TestHourLookup(unittest.TestCase):
    """P2.22: a redraw at `t` is centred on `hr_{t // 3600}`, clamped to 6..20 -- the hour of the
    operator folder in force -- not on the nearest hour, which `round` gave."""

    HOURS = range(6, 21)

    def network(self, start=START, interval=600):
        net = configured(interval=interval, start=start)
        net.stochastic_tt = True
        net.travel_time_file_folders = {}
        net.cv_dict = {(0, 1): (0.3, 0.2)}
        # every hour's mean is its own number, so the mean a draw receives names the hour it used
        net.hourly_tt_dict = {(0, 1, f"hr_{h}"): float(h) for h in self.HOURS}
        return net

    def hours_used(self, net, times):
        """{t: the hour whose mean the redraw at t was centred on}, through `update_network` itself."""
        used = {}
        with mock.patch.object(net, "_draw_stochastic_tt_new", return_value=12.0) as draw, \
                mock.patch.object(net, "_set_stoch_edge_tt"):
            for t in times:
                draw.reset_mock()
                net.update_network(t)
                if draw.called:
                    used[t] = int(draw.call_args.args[1])      # (simulation_time, mean_tt, peak, off-peak)
        return used

    def test_every_redraw_uses_the_hour_it_falls_in(self):
        times = range(START, 72000 + 1, 600)
        used = self.hours_used(self.network(), times)
        self.assertEqual(sorted(used), list(times))
        for t, hour in used.items():
            with self.subTest(t=t):
                self.assertEqual(hour, t // 3600)

    def test_half_past_and_twenty_to_stay_on_the_current_hour(self):
        # round() gave hr_8 from 07:30, and hr_9 from 08:40 (8.5 rounds to even, so 08:30 kept hr_8)
        used = self.hours_used(self.network(), [27000, 28200, 30600, 31200, 32400])
        self.assertEqual(used, {27000: 7, 28200: 7, 30600: 8, 31200: 8, 32400: 9})

    def test_before_06_00_uses_hr_6_and_from_20_00_hr_20(self):
        used = self.hours_used(self.network(start=18000), [18000, 21000, 21600, 72000, 75600, 86400])
        self.assertEqual(used, {18000: 6, 21000: 6, 21600: 6, 72000: 20, 75600: 20, 86400: 20})

    def test_the_loader_reads_hr_6_to_hr_20(self):
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "base")
            os.makedirs(base)
            with open(os.path.join(base, "nodes.csv"), "w") as f:
                f.write("node_index,is_stop_only,pos_x,pos_y\n0,False,0.0,0.0\n1,False,100.0,0.0\n")
            hour_cols = ",".join(f"hr_{h}" for h in range(24))
            hour_vals = ",".join(str(100.0 + h) for h in range(24))
            with open(os.path.join(base, "edges.csv"), "w") as f:
                f.write(f"from_node,to_node,distance,travel_time,peak_cv,offpeak_cv,{hour_cols}\n"
                        f"0,1,100.0,10.0,0.3,0.2,{hour_vals}\n")
            with open(os.path.join(base, "crs.info"), "w") as f:
                f.write("EPSG:32610")
            with contextlib.redirect_stdout(io.StringIO()):          # the loader prints its progress
                net = NetworkBasic(d, stochastic_tt=True, scenario_parameters={
                    G_STO_TT_UPDATE_INTERVAL: 600, G_SIM_START_TIME: START, G_SIM_TIME_STEP: STEP})
        self.assertEqual({h for (_o, _d, h) in net.hourly_tt_dict}, {f"hr_{h}" for h in self.HOURS})
        self.assertEqual(net.hourly_tt_dict[(0, 1, "hr_6")], 106.0)

    def test_on_the_reference_schedule_every_redraw_uses_the_operator_folders_hour(self):
        """The check `calibration_project` 2c3e598 ran: at every redraw of the reference day and its
        tail, the hour of the mean equals the clock hour of the operator folder in force."""
        cfg = pd.read_csv(CONSTANT_CFG, index_col=0)["Parameter_Value"]
        start = int(float(cfg[G_SIM_START_TIME]))
        interval = int(float(cfg[G_STO_TT_UPDATE_INTERVAL]))
        network_dir = os.path.join(REPO, "data", "networks", str(cfg[G_NETWORK_NAME]))
        dynamics = pd.read_csv(os.path.join(network_dir, str(cfg[G_NW_DYNAMIC_F])))
        folder_times = sorted(int(t) for t in dynamics["simulation_time"])
        used = self.hours_used(self.network(start=start, interval=interval), range(start, 86400 + 1, interval))
        self.assertTrue(used)
        for t, hour in used.items():
            with self.subTest(t=t):
                self.assertGreaterEqual(t, folder_times[0], "a redraw before the first operator folder")
                in_force = folder_times[bisect.bisect_right(folder_times, t) - 1]
                self.assertEqual(hour, in_force // 3600)


class TestMovementSource(unittest.TestCase):
    """`move_along_route` reads the realized draws when `stochastic_tt` is on, the edge's own travel
    time when it is off -- one edge of 10 s planned and 50 s realized, crossed in a 20 s step."""

    def network(self, stochastic_tt):
        origin, target = Node(0, 0, 0.0, 0.0), Node(1, 0, 1.0, 0.0)
        origin.add_next_edge_to(target, Edge((origin, target), 100.0, 10.0))
        origin.travel_infos_stochastic_to[1] = (50.0, 100.0)
        return bare_network(nodes=[origin, target], sim_time=0, stochastic_tt=stochastic_tt)

    def test_off_moves_on_the_planned_travel_time(self):
        pos, _dist, arrival, _passed, _times = self.network(False).move_along_route([1], (0, None, None), 20)
        self.assertEqual((pos, arrival), ((1, None, None), 10.0))

    def test_on_moves_on_the_realized_draw(self):
        pos, _dist, arrival, _passed, _times = self.network(True).move_along_route([1], (0, None, None), 20)
        self.assertEqual(arrival, -1)
        self.assertAlmostEqual(pos[2], 20.0 / 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
