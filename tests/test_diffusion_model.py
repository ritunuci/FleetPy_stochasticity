"""The diffusion cancellation model in `RequestBase.decision_model` and its P2.25 revision.

The revision judges, at every tick, an effective wait W = R + beta * L: R is the remaining wait (or today's total wait,
the default), L the lateness against the quote, and the rider's ETA follows the overdue rule `max(planned pickup, now)`.
`decision_threshold_upper` and `max_decision_time` absent mean no final keep and no deadline. With the new keys absent
the model must be today's, draw for draw: `legacy_decision_model` below is a verbatim copy of the method before P2.25
and is the reference for that.

No network or simulation is built: the riders are `BasicRequest`s on a one-line demand row and a stub routing engine,
and `run_walk` plays the part of `FleetSimulationBase._check_request_cancellations_diffusion_model` on a scripted ETA.

Run just these with:
    python -m unittest tests.test_diffusion_model
"""

import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.demand.TravelerModels import (  # noqa: E402
    BasicRequest,
    gdm_config,
    gdm_effective_wait,
    gdm_offer_quality,
)
from src.misc.globals import (  # noqa: E402
    G_DECISION_THRESHOLD_LOWER,
    G_DECISION_THRESHOLD_UPPER,
    G_DIFF_TIME_STEP,
    G_ETA_UPDATE_INTERVAL,
    G_FEEDBACK_RATE,
    G_GDM_BROKEN_PROMISE_WEIGHT,
    G_GDM_WAIT_MEASURE,
    G_MAX_DEC_TIME,
    G_MAX_DEC_TIME_DEF_LOWER_BOUND,
    G_RAND_TERM_VARIANCE,
    G_RQ_DESTINATION,
    G_RQ_GDM_EFFECTIVE_WAIT_AT_DECISION,
    G_RQ_GDM_MAX_LATENESS,
    G_RQ_GDM_QUOTED_PICKUP,
    G_RQ_ID,
    G_RQ_LDT,
    G_RQ_ORIGIN,
    G_RQ_TIME,
    G_SIM_TIME_STEP,
    G_WAIT_LOWER_BOUND,
    G_WAIT_UPPER_BOUND,
)
from src.simulation.Offers import TravellerOffer  # noqa: E402

RQ_TIME = 30000
STEP = 10

#: the diffusion parameters of the reference config before P2.25 (constant_config_depot_cali_sc_1.csv, 01167f6)
REFERENCE = {
    G_SIM_TIME_STEP: STEP, G_WAIT_LOWER_BOUND: 700, G_WAIT_UPPER_BOUND: 1500, G_DIFF_TIME_STEP: 0.05,
    G_MAX_DEC_TIME: 30, G_FEEDBACK_RATE: 0.99, G_RAND_TERM_VARIANCE: 5, G_DECISION_THRESHOLD_UPPER: 80,
    G_DECISION_THRESHOLD_LOWER: -80, G_MAX_DEC_TIME_DEF_LOWER_BOUND: -7, G_ETA_UPDATE_INTERVAL: 20,
}

#: an illustrative revised configuration (not fitted): 1 s ticks, a memory of about 3 min, no final keep, no deadline
REVISED = {
    G_SIM_TIME_STEP: STEP, G_WAIT_LOWER_BOUND: 600, G_WAIT_UPPER_BOUND: 1800, G_DIFF_TIME_STEP: 1,
    G_FEEDBACK_RATE: 0.995, G_RAND_TERM_VARIANCE: 1.0, G_DECISION_THRESHOLD_LOWER: -100,
    G_ETA_UPDATE_INTERVAL: 10, G_GDM_WAIT_MEASURE: "remaining", G_GDM_BROKEN_PROMISE_WEIGHT: 1.0,
}


class StubRouting:
    """Only what `RequestBase.__init__` asks of the routing engine."""

    @staticmethod
    def return_node_position(node):
        return (int(node), None, None)


def make_rider(sc, quoted_wait=600.0, rid=1):
    """A `BasicRequest` that has accepted an offer quoting `quoted_wait` from operator 0."""
    row = pd.Series({G_RQ_ID: rid, G_RQ_TIME: RQ_TIME, G_RQ_ORIGIN: 1, G_RQ_DESTINATION: 2, G_RQ_LDT: None})
    rq = BasicRequest(row, StubRouting(), STEP, sc)
    rq.offer = {0: TravellerOffer(rid, 0, quoted_wait, 900.0, 0)}
    rq.chosen_operator_id = 0
    return rq


def legacy_decision_model(self, expected_wait_time, scenario_parameters, sim_time):
    """`RequestBase.decision_model` as it was before P2.25 (01167f6), verbatim apart from this docstring and `self`
    being passed explicitly. The reference for "new keys absent: today's model, draw for draw"."""
    from src.misc.globals import (G_WAIT_LOWER_BOUND, G_WAIT_UPPER_BOUND, G_SIM_TIME_STEP, G_DIFF_TIME_STEP,
                                  G_MAX_DEC_TIME, G_FEEDBACK_RATE, G_RAND_TERM_VARIANCE,
                                  G_DECISION_THRESHOLD_UPPER, G_DECISION_THRESHOLD_LOWER)
    t_w_1 = scenario_parameters[G_WAIT_LOWER_BOUND]
    t_w_2 = scenario_parameters[G_WAIT_UPPER_BOUND]
    t_w = expected_wait_time
    sim_time_step = scenario_parameters[G_SIM_TIME_STEP]
    diffusion_model_time_step = scenario_parameters[G_DIFF_TIME_STEP]
    max_diffusion_decision_time = scenario_parameters[G_MAX_DEC_TIME]
    feed_back_rate = scenario_parameters[G_FEEDBACK_RATE]
    random_term_variance = scenario_parameters[G_RAND_TERM_VARIANCE]
    decision_threshold_upper = scenario_parameters[G_DECISION_THRESHOLD_UPPER]
    decision_threshold_lower = scenario_parameters[G_DECISION_THRESHOLD_LOWER]

    if t_w <= t_w_1:
        offer_quality = 1
    elif t_w > t_w_1 and t_w <= t_w_2:
        offer_quality = 1-2*((t_w - t_w_1)/(t_w_2 - t_w_1))
    else:
        offer_quality = -1
    if self.diffusion_time_stamp < self.rq_time + max_diffusion_decision_time:
        while self.diffusion_time_stamp < sim_time + sim_time_step:
            rand_term = np.random.normal(loc=0.0, scale=np.sqrt(float(random_term_variance)))
            self.diffusion_state_t = feed_back_rate * self.diffusion_state_t + offer_quality + rand_term
            if self.diffusion_state_t >= decision_threshold_upper or self.diffusion_state_t <= decision_threshold_lower:
                self.cancellation_decision_in_progress = False
                self.diffusion_decision_time = self.diffusion_time_stamp
                break
            else:
                self.diffusion_time_stamp += diffusion_model_time_step
    else:
        self.cancellation_decision_in_progress = False
        self.max_diffusion_decision_time_reached = True
        self.diffusion_decision_time = self.rq_time + max_diffusion_decision_time

    return self.diffusion_state_t


def legacy_cancels(rq, sc):
    """`_check_request_cancellations_diffusion_model`'s test before P2.25."""
    return rq.diffusion_state_t < sc.get(G_MAX_DEC_TIME_DEF_LOWER_BOUND, 0)


def run_walk(rq, sc, eta_of, pickup_time, decide=None, legacy=False, trace=None):
    """Drive one rider step by step the way `_check_request_cancellations_diffusion_model` does.

    `eta_of(sim_time)` is the planned pickup the plan holds at that step; it is read every `ETA_update_interval`. The
    rider boards at `pickup_time` (the walk stops, kept). Returns `(cancelled, decision_time, states)`, `states` being
    the state after every call. `trace`, if given, collects `(sim_time, effective wait)` after every call.
    """
    states = []
    sim_time = rq.rq_time
    while sim_time < pickup_time:
        if rq.cancellation_decision_in_progress:
            if sim_time >= rq.ETA_update_time_stamp:
                rq.expected_pickup_time = eta_of(sim_time)
                rq.ETA_update_time_stamp = sim_time + sc.get(G_ETA_UPDATE_INTERVAL, 60)
            wait = rq.expected_pickup_time - rq.rq_time
            if legacy:
                legacy_decision_model(rq, wait, sc, sim_time)
            else:
                rq.decision_model(wait, sc, sim_time)
            states.append(rq.diffusion_state_t)
            if trace is not None:
                trace.append((sim_time, rq.gdm_effective_wait))
        if not rq.cancellation_decision_in_progress:
            cancelled = legacy_cancels(rq, sc) if legacy else rq.gdm_cancels(sc)
            return cancelled, rq.diffusion_decision_time, states
        sim_time += STEP
    return False, None, states


def constant(pickup):
    return lambda _t: pickup


def rise_at(t_change, before, after):
    return lambda t: before if t < t_change else after


class TestConfig(unittest.TestCase):

    def test_absent_or_empty_keys_give_todays_model(self):
        for sc in ({}, {G_GDM_WAIT_MEASURE: None, G_GDM_BROKEN_PROMISE_WEIGHT: None}):
            with self.subTest(sc=sc):
                self.assertEqual(gdm_config(sc), ("total", 0))

    def test_the_wait_measures(self):
        self.assertEqual(gdm_config({G_GDM_WAIT_MEASURE: "remaining"})[0], "remaining")
        self.assertEqual(gdm_config({G_GDM_WAIT_MEASURE: " Remaining "})[0], "remaining")
        self.assertEqual(gdm_config({G_GDM_WAIT_MEASURE: "total"})[0], "total")

    def test_an_unknown_wait_measure_is_refused(self):
        with self.assertRaises(ValueError) as cm:
            gdm_config({G_GDM_WAIT_MEASURE: "elapsed"})
        self.assertIn(G_GDM_WAIT_MEASURE, str(cm.exception))

    def test_the_weight_must_be_a_finite_number_not_below_zero(self):
        for bad in (-0.1, float("nan"), float("inf"), "1.0", True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as cm:
                    gdm_config({G_GDM_BROKEN_PROMISE_WEIGHT: bad})
                self.assertIn(G_GDM_BROKEN_PROMISE_WEIGHT, str(cm.exception))
        for good in (0, 0.0, 1, 2.5):
            self.assertEqual(gdm_config({G_GDM_BROKEN_PROMISE_WEIGHT: good})[1], good)

    def test_a_bad_configuration_is_refused_when_the_rider_is_built(self):
        with self.assertRaises(ValueError):
            make_rider({**REFERENCE, G_GDM_WAIT_MEASURE: "elapsed"})

    def test_revised_is_set_only_by_the_new_keys(self):
        self.assertFalse(make_rider(REFERENCE).gdm_revised)
        self.assertFalse(make_rider({**REFERENCE, G_GDM_WAIT_MEASURE: "total"}).gdm_revised)
        self.assertTrue(make_rider({**REFERENCE, G_GDM_WAIT_MEASURE: "remaining"}).gdm_revised)
        self.assertTrue(make_rider({**REFERENCE, G_GDM_BROKEN_PROMISE_WEIGHT: 0.5}).gdm_revised)


class TestEffectiveWait(unittest.TestCase):

    def test_total_with_no_weight_is_the_total_wait_and_reads_nothing_else(self):
        self.assertEqual(gdm_effective_wait("total", 0, None, 812.5, None, None), (812.5, None))

    def test_remaining_falls_by_the_tick_and_is_zero_at_pickup(self):
        pickup, quote = RQ_TIME + 600, RQ_TIME + 600
        waits = [gdm_effective_wait("remaining", 1.0, RQ_TIME + k, 600.0, pickup, quote)[0] for k in range(601)]
        self.assertEqual(waits[0], 600)
        self.assertTrue(all(math.isclose(a - b, 1.0) for a, b in zip(waits, waits[1:])))
        self.assertEqual(waits[-1], 0)

    def test_an_eta_above_the_quote_adds_beta_times_the_lateness(self):
        t, quote = RQ_TIME + 180, RQ_TIME + 600
        w, late = gdm_effective_wait("remaining", 1.5, t, None, quote + 600, quote)
        self.assertEqual(late, 600)
        self.assertEqual(w, (quote + 600 - t) + 1.5 * 600)

    def test_an_eta_below_the_quote_adds_nothing(self):
        t, quote = RQ_TIME + 180, RQ_TIME + 1500
        w, late = gdm_effective_wait("remaining", 2.0, t, None, quote - 600, quote)
        self.assertEqual(late, 0)
        self.assertEqual(w, quote - 600 - t)

    def test_a_recovered_delay_lowers_the_effective_wait(self):
        t, quote = RQ_TIME + 300, RQ_TIME + 600
        late10 = gdm_effective_wait("remaining", 1.0, t, None, quote + 600, quote)
        late5 = gdm_effective_wait("remaining", 1.0, t, None, quote + 300, quote)
        self.assertLess(late5[0], late10[0])
        self.assertEqual(late10[0] - late5[0], 2 * 300)       # (1 + beta) per second recovered

    def test_an_overdue_vehicle_shows_no_wait_left_and_growing_lateness(self):
        stored, quote = RQ_TIME + 900, RQ_TIME + 600          # planned pickup 5 min late, then passed
        rows = [gdm_effective_wait("remaining", 1.0, stored + k, None, stored, quote) for k in (0, 1, 60, 61)]
        self.assertEqual([r[0] - r[1] for r in rows], [0, 0, 0, 0])   # remaining wait 0: W is the lateness alone
        self.assertEqual([r[1] for r in rows], [300, 301, 360, 361])  # lateness grows by the tick

    def test_total_with_a_weight_adds_the_lateness_to_the_total_wait(self):
        t, quote = RQ_TIME + 200, RQ_TIME + 600
        w, late = gdm_effective_wait("total", 0.5, t, 1000.0, RQ_TIME + 1000, quote)
        self.assertEqual(late, 400)
        self.assertEqual(w, 1000.0 + 0.5 * 400)


class TestOfferQuality(unittest.TestCase):

    def test_it_is_the_pre_p2_25_expression_exactly(self):
        lo, hi = 700, 1500
        for w in (0, 699.9, 700, 700.1, 911.37, 1100, 1499.99, 1500, 1500.01, 5000):
            if w <= lo:
                old = 1
            elif w > lo and w <= hi:
                old = 1-2*((w - lo)/(hi - lo))
            else:
                old = -1
            with self.subTest(w=w):
                new = gdm_offer_quality(w, lo, hi)
                self.assertEqual(new, old)
                self.assertIs(type(new), type(old))


class TestTodaysModelDrawForDraw(unittest.TestCase):
    """New keys absent: the same state after every call, the same decision and time, the same random stream."""

    def compare(self, sc, eta_of, pickup_time, seed):
        a, b = make_rider(sc), make_rider(sc)
        np.random.seed(seed)
        legacy = run_walk(a, sc, eta_of, pickup_time, legacy=True)
        state_a = np.random.get_state()
        np.random.seed(seed)
        new = run_walk(b, sc, eta_of, pickup_time)
        state_b = np.random.get_state()
        self.assertEqual(legacy, new)
        self.assertEqual(a.diffusion_time_stamp, b.diffusion_time_stamp)
        self.assertEqual(a.max_diffusion_decision_time_reached, b.max_diffusion_decision_time_reached)
        self.assertEqual(state_a[2], state_b[2])
        self.assertTrue(np.array_equal(state_a[1], state_b[1]))
        return new

    def test_constant_etas_around_the_cut_off(self):
        outcomes = set()
        for wait in (300, 900, 1050, 1100, 1125, 1150, 1200, 1400, 2000):
            for seed in range(25):
                with self.subTest(wait=wait, seed=seed):
                    outcomes.add(self.compare(REFERENCE, constant(RQ_TIME + wait), RQ_TIME + wait, seed)[0])
        self.assertEqual(outcomes, {True, False})              # both outcomes were exercised

    def test_an_eta_that_jumps_within_the_decision(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                self.compare(REFERENCE, rise_at(RQ_TIME + 20, RQ_TIME + 600, RQ_TIME + 1500), RQ_TIME + 1500, seed)

    def test_the_deadline_is_reached(self):
        sc = {**REFERENCE, G_RAND_TERM_VARIANCE: 0.01}     # little noise: the walk sits near 100 q, short of +-80
        cancelled, t, _ = self.compare(sc, constant(RQ_TIME + 1150), RQ_TIME + 1150, 3)
        self.assertGreaterEqual(t, RQ_TIME + 30)


class TestRevisedWalk(unittest.TestCase):

    def test_no_final_keep_a_content_rider_still_cancels_after_a_large_rise(self):
        rq = make_rider(REVISED, quoted_wait=300.0)
        peak = []
        np.random.seed(1)
        eta = rise_at(RQ_TIME + 240, RQ_TIME + 300, RQ_TIME + 300 + 2400)   # quoted 5 min, +40 min at minute 4
        cancelled, t, states = run_walk(rq, REVISED, eta, RQ_TIME + 2700)
        peak = max(states[:24])
        self.assertGreater(peak, 80)        # past the old final-keep threshold before the rise
        self.assertTrue(cancelled)
        self.assertGreater(t, RQ_TIME + 240)
        self.assertEqual(rq.gdm_end_reason, "lower")

    def test_with_the_old_upper_threshold_the_same_rider_would_be_kept(self):
        sc = {**REVISED, G_DECISION_THRESHOLD_UPPER: 80}
        rq = make_rider(sc, quoted_wait=300.0)
        np.random.seed(1)
        eta = rise_at(RQ_TIME + 240, RQ_TIME + 300, RQ_TIME + 300 + 2400)
        cancelled, _, _ = run_walk(rq, sc, eta, RQ_TIME + 2700)
        self.assertFalse(cancelled)
        self.assertEqual(rq.gdm_end_reason, "upper")

    def test_with_no_deadline_the_walk_continues_past_thirty_seconds(self):
        rq = make_rider(REVISED, quoted_wait=1500.0)
        np.random.seed(2)
        run_walk(rq, REVISED, constant(RQ_TIME + 1500), RQ_TIME + 120)     # board after 2 min, whatever happens
        if rq.cancellation_decision_in_progress:
            self.assertGreaterEqual(rq.diffusion_time_stamp, RQ_TIME + 110)
        self.assertFalse(rq.max_diffusion_decision_time_reached)
        self.assertNotEqual(rq.gdm_end_reason, "deadline")

    def test_the_effective_wait_falls_between_plan_reads(self):
        rq = make_rider(REVISED, quoted_wait=900.0)
        trace = []
        np.random.seed(5)
        run_walk(rq, {**REVISED, G_RAND_TERM_VARIANCE: 0.0}, constant(RQ_TIME + 900), RQ_TIME + 300, trace=trace)
        # the last tick of each step is at sim_time + 9 s: W = 900 - (sim_time - rq_time) - 9
        for sim_time, w in trace:
            self.assertEqual(w, 900 - (sim_time - RQ_TIME) - 9)

    def test_an_overdue_vehicle_raises_the_recorded_lateness_with_the_clock(self):
        sc = {**REVISED, G_DECISION_THRESHOLD_LOWER: -1e9}  # never cancels: watch the lateness only
        rq = make_rider(sc, quoted_wait=300.0)
        np.random.seed(7)
        run_walk(rq, sc, constant(RQ_TIME + 300), RQ_TIME + 900)   # the plan never moves; the vehicle comes at 15 min
        # stored pickup 5 min, rider still waiting at 15 min: lateness ~ 10 min by the last tick (RQ_TIME + 899)
        self.assertEqual(rq.gdm_max_lateness, 599)

    def test_a_larger_delay_never_lowers_the_chance_of_cancelling(self):
        # Paired seeds: up to the first cancellation both walks draw the same noise, and the larger delay has the
        # larger W, so the lower q, at every tick. A 10-min quote with a 10-min rise at minute 3 cancels about a
        # quarter of these riders and a 15-min rise all of them, so the comparison bites in both directions.
        sc = {**REVISED, G_RAND_TERM_VARIANCE: 16.0}
        n_both = n_only_large = 0
        for seed in range(150):
            out = []
            for delay in (600, 900):
                rq = make_rider(sc, quoted_wait=600.0)
                np.random.seed(seed)
                eta = rise_at(RQ_TIME + 180, RQ_TIME + 600, RQ_TIME + 600 + delay)
                out.append(run_walk(rq, sc, eta, RQ_TIME + 600 + delay))
            (c_small, t_small, _), (c_large, t_large, _) = out
            with self.subTest(seed=seed):
                if c_small:
                    self.assertTrue(c_large)
                    self.assertLessEqual(t_large, t_small)
                    n_both += 1
                elif c_large:
                    n_only_large += 1
        self.assertGreater(n_both, 0)                       # the comparison was exercised
        self.assertGreater(n_only_large, 0)                 # and the larger delay did make a difference

    def test_gdm_cancels_with_and_without_a_deadline(self):
        rq = make_rider(REFERENCE)
        rq.diffusion_state_t, rq.gdm_end_reason = -10.0, "deadline"
        self.assertTrue(rq.gdm_cancels(REFERENCE))          # today's test: -10 < -7
        rq.diffusion_state_t = -5.0
        self.assertFalse(rq.gdm_cancels(REFERENCE))
        rq.gdm_end_reason = "lower"
        self.assertTrue(rq.gdm_cancels(REVISED))            # no deadline: the end reason decides
        rq.gdm_end_reason = "upper"
        self.assertFalse(rq.gdm_cancels(REVISED))


class TestRecords(unittest.TestCase):

    def test_todays_model_writes_todays_columns(self):
        rec = make_rider(REFERENCE).record_data()
        for key in (G_RQ_GDM_QUOTED_PICKUP, G_RQ_GDM_MAX_LATENESS, G_RQ_GDM_EFFECTIVE_WAIT_AT_DECISION):
            self.assertNotIn(key, rec)

    def test_the_revised_model_records_the_promise_the_lateness_and_the_wait_at_the_decision(self):
        rq = make_rider(REVISED, quoted_wait=300.0)
        np.random.seed(1)
        run_walk(rq, REVISED, rise_at(RQ_TIME + 240, RQ_TIME + 300, RQ_TIME + 2700), RQ_TIME + 2700)
        rec = rq.record_data()
        self.assertEqual(rec[G_RQ_GDM_QUOTED_PICKUP], RQ_TIME + 300)
        self.assertEqual(rec[G_RQ_GDM_MAX_LATENESS], 2400)
        self.assertIsNotNone(rec[G_RQ_GDM_EFFECTIVE_WAIT_AT_DECISION])


if __name__ == "__main__":
    unittest.main()
