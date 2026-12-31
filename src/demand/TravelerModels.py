# -------------------------------------------------------------------------------------------------------------------- #
# standard distribution imports
# -----------------------------
import logging
import os
from copy import deepcopy
from abc import abstractmethod, ABCMeta

# additional module imports (> requirements)
# ------------------------------------------
import numpy as np
import pandas as pd
import json
from scipy.stats import gamma
from scipy.special import expit

pd.options.mode.chained_assignment = None  # TODO # disables warning when overwriting Dataframes

# src imports
# -----------
from src.misc.functions import PiecewiseContinuousLinearFunction
from src.routing.NetworkBase import return_position_str
# -------------------------------------------------------------------------------------------------------------------- #
# global variables
# ----------------
from src.misc.globals import *

LOG = logging.getLogger(__name__)
LARGE_INT = 100000


# -------------------------------------------------------------------------------------------------------------------- #


def offer_str(rq_offer):
    """ this function converts the offer_dict of travelers to a string for debugging """
    return ", ".join(["{}:{}".format(k, str(v)) for k, v in rq_offer.items()])


# RL-GYM: P2.25 -- the revised diffusion cancellation model (spec §8, P2.25). The three helpers are module-level and
# pure, so they can be tested without a request or a simulation.
#: values of G_GDM_WAIT_MEASURE. "total" (the default) is today's planned pickup minus request time, read as it is;
#: "remaining" is the rider's ETA minus now, under the overdue rule
GDM_WAIT_MEASURES = ("total", "remaining")


def gdm_config(scenario_parameters):
    """The revised diffusion model's settings, `(wait measure, broken-promise weight)`, checked.

    Absent or empty keys give `("total", 0)`: today's model, draw for draw. Refused, with the key named: an unknown
    wait measure, and a weight that is not a finite number or is negative. Called from `RequestBase.__init__`, so a
    bad configuration fails while the demand is loaded rather than at the first cancellation check.
    """
    measure = scenario_parameters.get(G_GDM_WAIT_MEASURE)
    measure = "total" if measure is None else str(measure).strip().lower()
    if measure not in GDM_WAIT_MEASURES:
        raise ValueError(f"ERROR: {G_GDM_WAIT_MEASURE} is {scenario_parameters.get(G_GDM_WAIT_MEASURE)!r}, but it "
                         f"has to be one of {GDM_WAIT_MEASURES}!")
    beta = scenario_parameters.get(G_GDM_BROKEN_PROMISE_WEIGHT)
    if beta is None:
        beta = 0
    elif not _is_real_number(beta) or not np.isfinite(beta) or beta < 0:
        raise ValueError(f"ERROR: {G_GDM_BROKEN_PROMISE_WEIGHT} has to be a number >= 0, but it is {beta!r}!")
    return measure, beta


def gdm_effective_wait(measure, beta, tick_time, total_wait, planned_pickup, quoted_pickup):
    """The wait a rider judges at `tick_time`, and their lateness against the quote: `(effective wait, lateness)`.

    - The rider's ETA is `max(planned_pickup, tick_time)`, the overdue rule. A stored pickup that has already passed
      reads as "now": no wait left, but the lateness keeps growing with the clock.
    - lateness = `max(0, ETA - quoted_pickup)`: no credit for an early pickup, and current, so a vehicle that makes up
      time also removes the penalty.
    - wait = `ETA - tick_time` under "remaining"; under "total", `total_wait` as it is (planned pickup - request time).
    - effective wait = wait + beta * lateness.

    Under "total" with beta 0 this returns `(total_wait, None)` and reads nothing else: today's model.
    """
    if measure == "total" and not beta:
        return total_wait, None
    eta = max(planned_pickup, tick_time)
    lateness = max(0.0, eta - quoted_pickup)
    wait = eta - tick_time if measure == "remaining" else total_wait
    return wait + beta * lateness, lateness


def gdm_offer_quality(wait, lower_bound, upper_bound):
    """+1 up to `lower_bound`, linear to -1 at `upper_bound`, -1 beyond.

    Exactly the expression `decision_model` has always used, moved here unchanged, so that the quality can be
    evaluated at every tick.
    """
    if wait <= lower_bound:
        return 1
    elif wait > lower_bound and wait <= upper_bound:
        return 1-2*((wait - lower_bound)/(upper_bound - lower_bound))
    else:
        return -1


# -------------------------------------------------------------------------------------------------------------------- #
# Traveler Model Classes
# ----------------------
INPUT_PARAMETERS_RequestBase = {
    "doc": "this is the base simulation class used for all traveler classes within FleetPy",
    "inherit": None,
    "input_parameters_mandatory": [],
    "input_parameters_optional": [
        G_AR_MIN_WT
    ],
    "mandatory_modules": [],
    "optional_modules": []
}


class RequestBase(metaclass=ABCMeta):
    """Base class for customer requests."""
    type = "RequestBase"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        # input
        self.rid = int(rq_row.get(G_RQ_ID, rq_row.name))  # request id is index of dataframe
        self.sub_rid_struct = None
        self.is_parcel = False  # requests are usually persons
        self.rq_time = rq_row[G_RQ_TIME] - rq_row[G_RQ_TIME] % simulation_time_step
        self.rq_actual_show_time = None         # Ritun added
        self.latest_decision_time = rq_row[G_RQ_LDT]
        self.earliest_start_time = self.rq_time
        self.no_show = False                        # Ritun change no_show
        # self.no_show_detected = False           # Ritun added    #
        # self.op_removed_no_show = False         # Ritun added
        # self.cancel_later_timestamp = None      # Ritun: This is associated with the two stage binary logit model for cancellation
        # self.cancel_prob_calculated = False     # Ritun: This is associated with the two stage binary logit model for cancellation
        # self.cancel_later_flag = False          # Ritun: This is associated with the two stage binary logit model for cancellation
        self.initial_exp_wait_time_calculated = False          # Ritun added
        self.initial_exp_wait_time = None          # Ritun added
        self.expected_wait_time = None          # Ritun added
        # self.cancellation_type = None           # Ritun: This is associated with the two stage binary logit model for cancellation
        # self.expected_wait_time_for_cancel_later_rq = None    # Ritun: This is associated with the two stage binary logit model for cancellation
        self.cancellation_decision_in_progress = True  # Ritun added for diffusion model
        self.diffusion_time_stamp = self.rq_time  # Ritun added for diffusion model
        self.diffusion_state_t = 0.0          # Ritun added for diffusion model
        self.diffusion_cancelled = False        # Ritun added for diffusion model
        self.diffusion_state_values = []        # Ritun added for diffusion model
        self.diffusion_decision_time = None        # Ritun added for diffusion model
        self.max_diffusion_decision_time_reached = False    # Ritun added for diffusion model
        self.last_diffusion_state_t = None        # Ritun added for diffusion model
        self.expected_pickup_time = None    # Ritun added for diffusion model
        self.expected_pickup_time_list = []    # Ritun added for diffusion model
        self.expected_pickup_time_calculated = False    # Ritun added for diffusion model
        self.ETA_update_time_stamp = self.rq_time    # Ritun added for diffusion model
        self.ETA_update_flag = False            # Ritun added for diffusion model
        # RL-GYM: P2.25 -- the revised diffusion model: its settings (checked here, at demand load) and its records.
        # gdm_revised is False under the defaults, which then write exactly today's columns.
        self.gdm_wait_measure, self.gdm_broken_promise_weight = gdm_config(scenario_parameters)
        self.gdm_revised = self.gdm_wait_measure == "remaining" or self.gdm_broken_promise_weight > 0
        self.gdm_quoted_pickup_time = None          # rq_time + the quoted wait, fixed at the first walk step
        self.gdm_max_lateness = None                # largest lateness against the quote seen while waiting
        self.gdm_effective_wait = None              # at the latest tick
        self.gdm_effective_wait_at_decision = None  # at the tick the walk ended
        self.gdm_end_reason = None                  # "lower", "upper" or "deadline" once the walk has ended
        self.rider_declined = False            # Ritun added to capture if rider declined an offer
        if rq_row.get(G_RQ_EPT):
            self.earliest_start_time = rq_row.get(G_RQ_EPT)
        elif scenario_parameters.get(
                G_AR_MIN_WT):  # TODO RPP : auslagern in ParcelBase + definieren neuer global variable (parcel_min_wait_time)
            self.earliest_start_time = self.rq_time + scenario_parameters.get(G_AR_MIN_WT)
        self.latest_start_time = None
        self.max_trip_time = None
        self.nr_pax = rq_row.get(G_RQ_PAX, 1)  # TODO RPP: neue attribute für größe/menge/gewicht
        #
        self.o_node = int(rq_row[G_RQ_ORIGIN])
        self.o_pos = routing_engine.return_node_position(self.o_node)
        self.d_node = int(rq_row[G_RQ_DESTINATION])
        self.d_pos = routing_engine.return_node_position(self.d_node)
        # store miscellaneous custom values from demand file
        for param, value in rq_row.drop([G_RQ_TIME, G_RQ_ID, G_RQ_ORIGIN, G_RQ_DESTINATION]).items():   # Ritun changed: Pandas error
        # for param, value in rq_row.drop([G_RQ_TIME, G_RQ_ID, G_RQ_ORIGIN, G_RQ_DESTINATION]).iteritems():
            setattr(self, str(param), value)
        # offer: operator_id > offer class entity
        self.offer = {}
        # decision/output
        self.leave_system_time = None
        self.chosen_operator_id = None
        self.service_opid = None
        self.service_vid = None
        self.service_vid_cancel_rq = None   # Ritun added: To capture the veh id in which the request is cancelled
        self.pu_time = None
        self.pu_pos = None
        self.t_access = None
        self.do_time = None
        self.do_pos = None
        self.t_egress = None
        self.fare = None
        # direct_route_infos
        self.direct_route_travel_time = None
        self.direct_route_travel_distance = None
        # 
        self.modal_state = G_RQ_STATE_MONOMODAL  # mono-modal trip by default

    def get_rid(self):
        return self.rid

    def get_rid_struct(self):
        if self.sub_rid_struct is None:
            return self.rid
        else:
            return self.sub_rid_struct

    def get_origin_pos(self):
        return self.o_pos

    def get_destination_pos(self):
        return self.d_pos

    def get_origin_node(self):
        return self.o_node

    def get_destination_node(self):
        return self.d_node

    def return_offer(self, op_id):
        return self.offer.get(op_id)

    def get_chosen_operator(self):
        return self.chosen_operator_id

    def record_data(self):
        record_dict = {}
        # input
        if self.sub_rid_struct is not None:
            rid_str = f"{self.sub_rid_struct}"
        else:
            rid_str = f"{self.rid}"
        record_dict[G_RQ_ID] = rid_str
        record_dict[G_RQ_TYPE] = self.type
        record_dict[G_RQ_PAX] = self.nr_pax
        record_dict[G_RQ_TIME] = self.rq_time
        record_dict[G_RQ_EPT] = self.earliest_start_time
        # # node output
        # record_dict[G_RQ_ORIGIN] = self.o_node
        # record_dict[G_RQ_DESTINATION] = self.d_node
        # position output
        record_dict[G_RQ_ORIGIN] = return_position_str(self.o_pos)
        record_dict[G_RQ_DESTINATION] = return_position_str(self.d_pos)
        if self.pu_pos is None or self.pu_pos == self.o_pos:
            record_dict[G_RQ_PUL] = ""
        else:
            record_dict[G_RQ_PUL] = return_position_str(self.pu_pos)
        if self.do_pos is None or self.do_pos == self.d_pos:
            record_dict[G_RQ_DOL] = ""
        else:
            record_dict[G_RQ_DOL] = return_position_str(self.do_pos)
        if self.t_access is None:
            record_dict[G_RQ_ACCESS] = ""
        else:
            record_dict[G_RQ_ACCESS] = self.t_access
        if self.t_egress is None:
            record_dict[G_RQ_EGRESS] = ""
        else:
            record_dict[G_RQ_EGRESS] = self.t_egress
        if self.direct_route_travel_time is not None:
            record_dict[G_RQ_DRT] = self.direct_route_travel_time
        if self.direct_route_travel_distance is not None:
            record_dict[G_RQ_DRD] = self.direct_route_travel_distance
        # offers
        all_offer_info = []
        for op_id, operator_offer in self.offer.items():
            all_offer_info.append(f"{op_id}:" + operator_offer.to_output_str())
        record_dict[G_RQ_OFFERS] = "|".join(all_offer_info)
        record_dict[G_RQ_DECLINED] = self.rider_declined
        # decision-dependent
        record_dict[G_RQ_LEAVE_TIME] = self.leave_system_time  # TODO # when only adding stuff conditionally there will
        record_dict[G_RQ_CHOSEN_OP_ID] = self.chosen_operator_id  # TODO # be errors when evaluating
        record_dict[G_RQ_OP_ID] = self.service_opid
        record_dict[G_RQ_VID] = self.service_vid
        record_dict[G_RQ_VID_CANCEL_RQ] = self.service_vid_cancel_rq
        record_dict[G_RQ_PU] = self.pu_time
        record_dict[G_RQ_DO] = self.do_time
        record_dict[G_RQ_FARE] = self.fare
        record_dict[G_RQ_MODAL_STATE] = self.modal_state
        # record_dict[G_RQ_CANCELLATION_TYPE] = self.cancellation_type    # Ritun: This is associated with the two stage binary logit model for cancellation
        record_dict[G_RQ_INITIAL_EXPECTED_WAIT_TIME] = self.initial_exp_wait_time
        record_dict[G_RQ_EXPECTED_WAIT_TIME] = self.expected_wait_time
        record_dict[G_RQ_DIFFUSION_CANCELLED] = self.diffusion_cancelled
        record_dict[G_RQ_DIFFUSION_DECISION_TIME] = self.diffusion_decision_time
        record_dict[G_RQ_MAX_DIFF_DEC_TIME_REACHED] = self.max_diffusion_decision_time_reached
        record_dict[G_RQ_LAST_DIFFUSION_STATE_T] = self.last_diffusion_state_t
        # record_dict[G_RQ_EXPECTED_PICKUP_TIME_LIST] = self.expected_pickup_time_list
        # record_dict[G_RQ_CANCEL_LATER_TIMESTAMP] = self.cancel_later_timestamp    # Ritun: This is associated with the two stage binary logit model for cancellation
        record_dict[G_RQ_NO_SHOW_OUTPUT] = self.no_show
        record_dict[G_RQ_DIFFUSION_STATE_VALUES] = self.diffusion_state_values
        # RL-GYM: P2.25 -- only with the revised diffusion model, so that today's model writes today's columns
        if getattr(self, "gdm_revised", False):
            record_dict[G_RQ_GDM_QUOTED_PICKUP] = self.gdm_quoted_pickup_time
            record_dict[G_RQ_GDM_MAX_LATENESS] = self.gdm_max_lateness
            record_dict[G_RQ_GDM_EFFECTIVE_WAIT_AT_DECISION] = self.gdm_effective_wait_at_decision

        return self._add_record(record_dict)

    def receive_offer(self, operator_id, operator_offer, simulation_time,
                      sc_parameters=None):  # TODO remove sc_parameters here
        """ this function is used when a traveller recieves an offer from an operator
        :param operator_id: id of the corresponding operator
        :type operator_id: int
        :param operator_offer: entity of class TravelerOffer corresponding to the offer to the traveller
        :type operator_offer: TravelerOffer
        :param simulation_time: current simulation time
        :type simulation_time: int
        :param sc_parameters: scenario_parameter dict
        :type sc_parameters: dict
        """
        self.offer[operator_id] = operator_offer

    def retract_offer(self, operator_id):
        """ this function can be used to remove the offer of a specific operator
        :param operator_id: corresponding operator id
        :type operator_id: int
        """
        try:
            self.offer.pop(operator_id)
        except KeyError:
            LOG.warning("Attempting to retract non-existent offer!")

    def retract_all_offers(self):
        """ this function can be used to remove all earlier offers from a traveller
        """
        self.offer = {}

    def user_boards_vehicle(self, simulation_time, op_id, vid, pu_pos, t_access):
        self.pu_time = simulation_time
        self.service_opid = op_id
        self.service_vid = vid
        self.pu_pos = pu_pos
        self.t_access = t_access

    # def user_no_show(self):
    #     self.pu_time = None
    #     self.service_vid = None
    #     self.pu_pos = None
    #     self.t_access = None

    def user_leaves_vehicle(self, simulation_time, do_pos, t_egress):
        self.do_time = simulation_time
        self.do_pos = do_pos
        self.t_egress = t_egress

    def create_SubTripRequest(self, subtrip_id, mod_o_node=None, mod_d_node=None, mod_start_time=None,
                              modal_state=None):
        """ this function creates subtriprequests (i.e. a customer sends multiple requests) based on a attributes of itself. different subtrip-customers
        can vary in start and target node, earlest start time and modal_state (monomodal, firstmile, lastmile, firstlastmile)
        :param subtrip_id: identifier of the subtrip (this is not the customer id!)
        :type subtrip_id: int
        :param mod_o_node: new origin node index of subtrip
        :type mod_o_node: int
        :param mod_d_node: new destination node index of subtrip
        :type mod_d_node: int
        :param mod_start_time: new earliest start time of the trip
        :type mod_start_time: int
        :param modal_state: indicator of modality (indicator if monomodal, first, last or firstlast mile trip)
        :type modal_state: int in G_RQ_STATE_MONOMODAL, G_RQ_STATE_FIRSTMILE, G_RQ_STATE_LASTMILE, G_RQ_STATE_FIRSTLASTMILE (globals)
        :return: new traveler with specified attributes
        :rtype: same as called from
        """
        sub_rq_obj = deepcopy(self)
        old_rid = sub_rq_obj.get_rid()
        sub_rq_obj.sub_rid_struct = f"{old_rid}_{subtrip_id}"
        if mod_o_node is not None:
            sub_rq_obj.o_node = mod_o_node
        if mod_d_node is not None:
            sub_rq_obj.d_node = mod_d_node
        if mod_start_time is not None:
            sub_rq_obj.earliest_start_time = mod_start_time
        if modal_state is not None:
            sub_rq_obj.modal_state = modal_state
        return sub_rq_obj

    def set_direct_route_travel_infos(self, routing_engine):
        """ this function set the current direct route travel time and distance for the later output
        should be called in time, when the request enters the system
        :param routing_engine: network object
        """
        _, tt, dis = routing_engine.return_travel_costs_1to1(self.o_pos, self.d_pos)
        self.direct_route_travel_distance = dis
        self.direct_route_travel_time = tt

    def _add_record(self, record_dict):
        """This method enables the output of Traveler Model specific output

        :param record_dict: standard record output
        :return: extended record output
        """
        return record_dict

    def get_service_vehicle(self):
        """ returns the vehicle the traveller is served in
        :return: tuple (op_id, vid) if traveller is on board of a mod vehicle, None else
        """
        if self.service_vid is not None:
            return (self.service_opid, self.service_vid)
        else:
            return None

    @abstractmethod
    def choose_offer(self, scenario_parameters, simulation_time):
        """This method returns the operator id of the chosen mode.
        0..n: MoD fleet provider
        None: not decided yet
        <0: decline all MoD
        :param scenario_parameters: scenario parameter dictionary
        :param simulation_time: current simulation time
        :return: operator_id of chosen offer; or -1 if all MoD offers are declined; None if decision not defined yet
        """
        declines = [offer_id for offer_id, operator_offer in self.offer.items() if operator_offer.service_declined()]
        if len(declines) == scenario_parameters[G_NR_OPERATORS]:
            return -1
        return None

    def leaves_system(self, sim_time):
        """This method can be used to model customers waiting for offers and request retries etc.

        :param sim_time: current simulation time
        :return: True/False
        """
        if sim_time >= self.latest_decision_time:
            self.leave_system_time = sim_time
            return True
        else:
            return False

    # def calculate_cancellation_prob(self, rq_obj, request_time, expected_wait_time, scenario_parameters, sim_time):  # Ritun added
    #     """This method can be used to model customer cancellations after they already accepted an offer once. Remember
    #     to adapt self.leave_system_time if users are allowed to cancel a booking.

    #     :param sim_time: current simulation time
    #     :return: True/False
    #     """
    #     # # Import estimated logit model parameters from scenario file
    #     # value = scenario_parameters[G_LOGIT_MODEL_PARAMS]
    #     # # x, y = value.split(';')
    #     # x, y = value
    #     # beta_1 = float(x)
    #     # beta_0 = float(y)
    #     # # Get estimated wait time for that request
    #     # eta = expected_wait_time
    #     # # Canelled = 1, Not cancelled = 0
    #     # # Calculate probability of cancelling
    #     # logit = beta_0 + beta_1 * eta
    #     # prob_cancel = 1 / (1 + np.exp(-logit))
    #     # random_draw = np.random.rand()
    #     # if random_draw < prob_cancel:
    #     #     self.leave_system_time = sim_time
    #     #     return True
    #     # else:
    #     #     return False

    #     # Import estimated logit model parameters from scenario file
    #     # Get the distribution parameters for the cancel later timestamp from scenario params
    #     value_one = scenario_parameters[G_LOGIT_MODEL_PARAMS_STAGE_ONE]
    #     value_two = scenario_parameters[G_LOGIT_MODEL_PARAMS_STAGE_TWO]

    #     # Stage one
    #     x_1, y_1 = value_one
    #     beta_1 = float(x_1)
    #     beta_0 = float(y_1)

    #     # Stage two
    #     x_2, y_2 = value_two
    #     alpha_1 = float(x_2)
    #     alpha_0 = float(y_2)
    #     # Get estimated wait time for that request
    #     eta = expected_wait_time

    #     # For first stage modeling (cancel right away)
    #     p_cancel_ra = self.logistic_model(beta_0 + beta_1*eta)
    #     u1 = np.random.uniform(0, 1)
    #     if u1 < p_cancel_ra:
    #         self.cancellation_type = "Cancelled RA"
    #         self.expected_wait_time = eta
    #         LOG.info("CANCELLED RIGHT AWAY")
    #         return "Cancel_RA"
    #     else:
    #         # For second stage modeling (not cancel right away/not cancelling at all)
    #         p_cancel_later = self.logistic_model(alpha_0 + alpha_1*eta)
    #         u2 = np.random.uniform(0, 1)
    #         if u2 < p_cancel_later:
    #             self.cancellation_type = "Cancelled Later"
    #             self.expected_wait_time = eta
    #             LOG.info("CANCELLED LATER")
    #             return "Cancel_Later"
    #         else:
    #             return "Not_Cancelled"


    # def logistic_model(self, x):
    #     return 1 / (1 + np.exp(-x))


    # def decision_model(self, expected_wait_time, scenario_parameters, sim_time):      # With ETA update feature (Not being used anymore, but keeping it for reference)
    #     """
    #     This method is the used to model the diffusion process for the request cancellation from the passenger side.
    #     """
    #     t_w_1 = scenario_parameters[G_WAIT_LOWER_BOUND]
    #     t_w_2 = scenario_parameters[G_OP_MAX_WT]
    #     t_w = expected_wait_time
    #     sim_time_step = scenario_parameters[G_SIM_TIME_STEP]
    #     diffusion_model_time_step = scenario_parameters[G_DIFF_TIME_STEP]
    #     max_diffusion_decision_time = scenario_parameters[G_MAX_DEC_TIME]
    #     feed_back_rate = scenario_parameters[G_FEEDBACK_RATE]
    #     random_term_variance = scenario_parameters[G_RAND_TERM_VARIANCE]
    #     decision_threshold_upper = scenario_parameters[G_DECISION_THRESHOLD_UPPER]
    #     decision_threshold_lower = scenario_parameters[G_DECISION_THRESHOLD_LOWER]

    #     if t_w <= t_w_1:
    #         offer_quality = 1
    #     elif t_w > t_w_1 and t_w <= t_w_2:
    #         offer_quality = 1-2*((t_w - t_w_1)/(t_w_2 - t_w_1))
    #     else:
    #         offer_quality = -1
    #     # if self.ETA_update_flag:
    #     #     self.diffusion_state_t = 0.0
    #     #     self.ETA_update_flag = False
    #     if self.diffusion_time_stamp < self.rq_time + max_diffusion_decision_time:
    #         while self.diffusion_time_stamp < sim_time + sim_time_step:
    #             # Here insert the decision state function
    #             rand_term = np.random.normal(loc=0.0, scale=np.sqrt(float(random_term_variance)))
    #             self.diffusion_state_t = feed_back_rate * self.diffusion_state_t + offer_quality + rand_term
    #             # self.diffusion_state_values.append((self.diffusion_time_stamp, self.diffusion_state_t))   # For data collecttion and analysis, TBD
    #             if self.diffusion_state_t >= decision_threshold_upper or self.diffusion_state_t <= decision_threshold_lower:
    #                 self.cancellation_decision_in_progress = False
    #                 self.diffusion_decision_time = self.diffusion_time_stamp
    #                 break
    #             else:
    #                 self.diffusion_time_stamp += diffusion_model_time_step      # For example 0.01
    #     else:
    #         self.cancellation_decision_in_progress = False

    #     return self.diffusion_state_t


    def decision_model(self, expected_wait_time, scenario_parameters, sim_time):      # With ETA update feature
        """
        This method is the used to model the diffusion process for the request cancellation from the passenger side.

        RL-GYM: P2.25 -- the wait is judged at every tick, as `gdm_effective_wait` gives it: under the defaults
        (`gdm_wait_measure` total, `gdm_broken_promise_weight` 0) that is `expected_wait_time` at every tick, today's
        model draw for draw. `decision_threshold_upper` and `max_decision_time` absent or empty mean off: no final
        keep, no deadline, so the walk ends only at the lower threshold (a cancellation) or at boarding.
        `gdm_end_reason` records how it ended.
        """
        t_w_1 = scenario_parameters[G_WAIT_LOWER_BOUND]
        t_w_2 = scenario_parameters[G_WAIT_UPPER_BOUND]
        t_w = expected_wait_time
        sim_time_step = scenario_parameters[G_SIM_TIME_STEP]
        diffusion_model_time_step = scenario_parameters[G_DIFF_TIME_STEP]
        # RL-GYM: P2.25 -- absent or empty (None) means off
        max_diffusion_decision_time = scenario_parameters.get(G_MAX_DEC_TIME)
        feed_back_rate = scenario_parameters[G_FEEDBACK_RATE]
        random_term_variance = scenario_parameters[G_RAND_TERM_VARIANCE]
        # RL-GYM: P2.25 -- absent or empty (None) means off
        decision_threshold_upper = scenario_parameters.get(G_DECISION_THRESHOLD_UPPER)
        decision_threshold_lower = scenario_parameters[G_DECISION_THRESHOLD_LOWER]
        # RL-GYM: P2.25 -- the promise, fixed at the first walk step: the rider's own offer
        if self.gdm_revised and self.gdm_quoted_pickup_time is None:
            self.gdm_quoted_pickup_time = self.rq_time + self.offer[self.chosen_operator_id][G_OFFER_WAIT]

        # if self.ETA_update_flag:
        #     self.diffusion_state_t = 0.0
        #     self.ETA_update_flag = False
        # RL-GYM: P2.25 -- the deadline test only when there is a deadline
        if max_diffusion_decision_time is None or \
                self.diffusion_time_stamp < self.rq_time + max_diffusion_decision_time:
            while self.diffusion_time_stamp < sim_time + sim_time_step:
                # RL-GYM: P2.25 -- the quality was computed once per call; now per tick, from the effective wait at
                # the tick's own time (the remaining wait falls between plan reads, lateness grows when overdue)
                w_eff, lateness = gdm_effective_wait(self.gdm_wait_measure, self.gdm_broken_promise_weight,
                                                     self.diffusion_time_stamp, t_w, self.expected_pickup_time,
                                                     self.gdm_quoted_pickup_time)
                if lateness is not None and (self.gdm_max_lateness is None or lateness > self.gdm_max_lateness):
                    self.gdm_max_lateness = lateness
                self.gdm_effective_wait = w_eff
                offer_quality = gdm_offer_quality(w_eff, t_w_1, t_w_2)
                # Here insert the decision state function
                rand_term = np.random.normal(loc=0.0, scale=np.sqrt(float(random_term_variance)))
                self.diffusion_state_t = feed_back_rate * self.diffusion_state_t + offer_quality + rand_term
                # self.diffusion_state_values.append((self.diffusion_time_stamp, self.diffusion_state_t))   # For data collecttion and analysis, TBD
                # RL-GYM: P2.25 -- the upper threshold only when there is one
                hit_upper = decision_threshold_upper is not None and \
                    self.diffusion_state_t >= decision_threshold_upper
                if hit_upper or self.diffusion_state_t <= decision_threshold_lower:
                    self.cancellation_decision_in_progress = False
                    self.diffusion_decision_time = self.diffusion_time_stamp
                    self.gdm_end_reason = "upper" if hit_upper else "lower"  # RL-GYM: P2.25
                    self.gdm_effective_wait_at_decision = w_eff  # RL-GYM: P2.25
                    break
                else:
                    self.diffusion_time_stamp += diffusion_model_time_step      # For example 0.01
        else:
            self.cancellation_decision_in_progress = False
            self.max_diffusion_decision_time_reached = True
            self.diffusion_decision_time = self.rq_time + max_diffusion_decision_time
            self.gdm_end_reason = "deadline"  # RL-GYM: P2.25
            self.gdm_effective_wait_at_decision = self.gdm_effective_wait  # RL-GYM: P2.25

        return self.diffusion_state_t

    def gdm_cancels(self, scenario_parameters):
        """RL-GYM: P2.25 -- whether a rider whose walk has ended cancels.

        With a deadline (`max_decision_time` set) this is today's test, unchanged: the state below
        `max_dec_time_def_state_lower_bound`. Without one the walk ends only at a threshold, so reaching the lower one
        is the cancellation, and that bound goes unread.
        """
        if scenario_parameters.get(G_MAX_DEC_TIME) is None:
            return self.gdm_end_reason == "lower"
        return self.diffusion_state_t < scenario_parameters.get(G_MAX_DEC_TIME_DEF_LOWER_BOUND, 0)

# -------------------------------------------------------------------------------------------------------------------- #
INPUT_PARAMETERS_BasicRequest = {
    "doc": "This request only performs a mode choice based on if it recieved an offer or not. if an offer is recieved, it accepts the offer. if multiple offers are recieved an error is thrown",
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class BasicRequest(RequestBase):
    """This request only performs a mode choice based on if it recieved an offer or not.
    if an offer is recieved, it accepts the offer
    if multiple offers are recieved an error is thrown"""
    type = "BasicRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)

    def choose_offer(self, sc_parameters, simulation_time):
        test_all_decline = super().choose_offer(sc_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:
            return -1
        if len(self.offer) == 0:
            return None
        opts = [offer_id for offer_id, operator_offer in self.offer.items() if
                operator_offer is not None and not operator_offer.service_declined()]
        LOG.debug(f"Basic request choose offer: {self.rid} : {offer_str(self.offer)} | {opts}")
        if len(opts) == 0:
            return None
        elif len(opts) == 1:
            self.fare = self.offer[opts[0]].get(G_OFFER_FARE, 0)
            self.chosen_operator_id = opts[0]
            return opts[0]
        else:
            LOG.error(f"not implemented {offer_str(self.offer)}")


# -------------------------------------------------------------------------------------------------------------------- #
#: values of G_RIDER_DECLINE_MODEL; "none" (the default) means every rider accepts a single offer
RIDER_DECLINE_MODELS = ("none", "ramp", "logit")
#: the earlier on/off switches, replaced by G_RIDER_DECLINE_MODEL. Refused when set, so a config still using one
#: cannot silently fall back to "none"
RETIRED_RIDER_DECLINE_KEYS = ("stochastic_rider_service_decline", "stochastic_rider_service_decline_ramp_model",
                              "stochastic_rider_service_decline_logit_model")


def _is_real_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


class BasicRequest_no_show(RequestBase):
    """This is a subclass of BasicRequest class to to take care of the requests who do not/will not show up.
                # Ritun added"""
    type = "BasicRequest_no_show"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        if scenario_parameters.get(G_OP_NO_SHOW_FEATURE, False):
            self.no_show = rq_row[G_RQ_NO_SHOW_STATUS]       # Add new column in request file True/False for each request
        else:
            self.no_show = False
        # self.no_show_processing(rq_row)
        self.no_show_processing()
        self._check_rider_decline_config(scenario_parameters)

        column_boarding_name = scenario_parameters.get("column_PUDO_duration_boarding")
        column_alighting_name = scenario_parameters.get("column_PUDO_duration_alighting")
        self.insertion_with_heterogenous_PUDO_duration = scenario_parameters.get(
            "insertion_with_heterogenous_PUDO_duration",
            False)  # Not used in this file, but necessary to access this variable in insertion.py
        self.max_rel_error_black_box_PUDO_duration = scenario_parameters.get("max_rel_error_black_box_PUDO_duration",
                                                                             False)  # Not used in this file, but necessary to access this variable in insertion.py
        # TODO: instead of having 3 variables for the black box, join them into one that is "parameters_black_box" -> dict with all the parameters
        self.lower_bound_black_box_PUDO_dur = scenario_parameters.get("lower_bound_black_box_PUDO_dur",
                                                                      False)  # Not used in this file, but necessary to access this variable in insertion.py
        self.upper_bound_black_box_PUDO_dur = scenario_parameters.get("upper_bound_black_box_PUDO_dur",
                                                                      False)  # Not used in this file, but necessary to access this variable in insertion.py

        if column_boarding_name is not None:
            self.duration_pudo_boarding = rq_row.get(column_boarding_name)
            if self.duration_pudo_boarding is None:
                raise IOError(f'ERROR: {column_boarding_name} column is not specified in the input demand data!')
        
        elif scenario_parameters.get("draw_stochastic_PU"):
            self.duration_pudo_boarding = self.sample_PU_duration(scenario_parameters)

        else:
            self.duration_pudo_boarding = scenario_parameters.get(G_OP_CONST_BT, 0)

        if column_alighting_name is not None:
            self.duration_pudo_alighting = rq_row.get(column_alighting_name)

            if self.duration_pudo_alighting is None:
                raise IOError(f'ERROR: {column_alighting_name} column is not specified in the input demand data!')

        else:
            self.duration_pudo_alighting = scenario_parameters.get(G_OP_CONST_BT, 0)

        if self.insertion_with_heterogenous_PUDO_duration:
            if self.max_rel_error_black_box_PUDO_duration is False:
                # error missing value
                raise IOError(
                    f'ERROR: max_rel_error_black_box_PUDO_duration column is not specified in the input demand data '
                    f'(neither in constant_config nor in scenario_config!')
            else:
                try:
                    self.max_rel_error_black_box_PUDO_duration = float(self.max_rel_error_black_box_PUDO_duration)

                    if self.max_rel_error_black_box_PUDO_duration > 100 or self.max_rel_error_black_box_PUDO_duration < 0:
                        raise ValueError(
                            f'ERROR: max_rel_error_black_box_PUDO_duration is '
                            f'{self.max_rel_error_black_box_PUDO_duration}, but it has to be a value between 0 and 100!')
                except:
                    raise TypeError(
                        f'ERROR: max_rel_error_black_box_PUDO_duration is {type(self.max_rel_error_black_box_PUDO_duration)} '
                        f'type, but it has to be a float or integer value between 0 and 100!')

                if self.lower_bound_black_box_PUDO_dur is False:
                    # error missing value
                    raise IOError(
                        f'ERROR: lower_bound_black_box_PUDO_dur column is not specified in the input demand data '
                        f'(neither in constant_config nor in scenario_config!')
                if self.upper_bound_black_box_PUDO_dur is False:
                    # error missing value
                    raise IOError(
                        f'ERROR: upper_bound_black_box_PUDO_dur column is not specified in the input demand data '
                        f'(neither in constant_config nor in scenario_config!')

                try:
                    self.lower_bound_black_box_PUDO_dur = float(self.lower_bound_black_box_PUDO_dur)
                    self.upper_bound_black_box_PUDO_dur = float(self.upper_bound_black_box_PUDO_dur)
                except:
                    raise TypeError(
                        f'ERROR: lower_bound_black_box_PUDO_dur is {type(self.lower_bound_black_box_PUDO_dur)} '
                        f'and upper_bound_black_box_PUDO_dur is {type(self.upper_bound_black_box_PUDO_dur)} '
                        f'type, but they have to be a float or integer value!')

                if self.lower_bound_black_box_PUDO_dur >= self.upper_bound_black_box_PUDO_dur:
                    raise ValueError(
                        f'ERROR: lower_bound_black_box_PUDO_dur is {self.lower_bound_black_box_PUDO_dur}, '
                        f'but it has to be smaller than upper_bound_black_box_PUDO_dur {self.upper_bound_black_box_PUDO_dur}!')

                if self.lower_bound_black_box_PUDO_dur < 0:
                    raise ValueError(
                        f'ERROR: lower_bound_black_box_PUDO_dur is {self.lower_bound_black_box_PUDO_dur}, '
                        f'but it has to be a positive value!')

    def sample_PU_duration(self, scenario_parameters):
        shape = scenario_parameters.get("PU_gamma_dist_shape")
        loc = scenario_parameters.get("PU_gamma_dist_loc")
        scale = scenario_parameters.get("PU_gamma_dist_scale")
        pu_time = gamma.rvs(a=shape, loc=loc, scale=scale) * 60 # convert to seconds
        return pu_time
    
    def no_show_processing(self):
        if self.no_show:
            self.rq_actual_show_time = self.rq_time + LARGE_INT
        else:
            self.rq_actual_show_time = self.rq_time

    @staticmethod
    def _rider_decline_model(sc_parameters):
        """The configured rider decline model, "none" when G_RIDER_DECLINE_MODEL is not set."""
        model = sc_parameters.get(G_RIDER_DECLINE_MODEL)
        if model is None:
            return "none"
        model = str(model).strip().lower()
        if model not in RIDER_DECLINE_MODELS:
            raise ValueError(f"ERROR: {G_RIDER_DECLINE_MODEL} is {sc_parameters.get(G_RIDER_DECLINE_MODEL)!r}, but it "
                             f"has to be one of {RIDER_DECLINE_MODELS}!")
        return model

    @staticmethod
    def _check_rider_decline_config(sc_parameters):
        """Refuse a rider decline configuration that could not be applied, with the key named.

        Checked at construction, so a bad configuration fails while the demand is loaded rather than at the
        first offer.
        """
        retired = [key for key in RETIRED_RIDER_DECLINE_KEYS if sc_parameters.get(key)]
        if retired:
            raise IOError(f"ERROR: {retired} no longer select the rider decline model. Set {G_RIDER_DECLINE_MODEL} "
                          f"to one of {RIDER_DECLINE_MODELS} instead.")
        model = BasicRequest_no_show._rider_decline_model(sc_parameters)
        if model == "ramp":
            lower, upper = sc_parameters.get(G_WAIT_LOWER_BOUND), sc_parameters.get(G_RIDER_MAX_WT)
            if not (_is_real_number(lower) and _is_real_number(upper)) or upper <= lower:
                raise ValueError(f"ERROR: the ramp decline model needs {G_WAIT_LOWER_BOUND} < {G_RIDER_MAX_WT}, both "
                                 f"in seconds, but they are {lower!r} and {upper!r}!")
        elif model == "logit":
            w50, scale = sc_parameters.get(G_RIDER_ACCEPT_W50), sc_parameters.get(G_RIDER_ACCEPT_SCALE)
            if not (_is_real_number(w50) and _is_real_number(scale)) or scale <= 0:
                raise ValueError(f"ERROR: the logit decline model needs {G_RIDER_ACCEPT_W50} and a positive "
                                 f"{G_RIDER_ACCEPT_SCALE}, both in seconds, but they are {w50!r} and {scale!r}!")

    @staticmethod
    def _rider_decline_probability(offered_wait_time, sc_parameters):
        """The probability that the rider declines a single offer, or None to accept without a random draw.

        - "ramp": no draw up to G_WAIT_LOWER_BOUND, then a decline probability rising linearly to 1 at
          G_RIDER_MAX_WT (above it, beyond 1: a certain decline).
        - "logit": expit((offered_wait - w50) / scale), i.e. 1 - 1 / (1 + exp((offered_wait - w50) / scale)): one half
          at w50, falling as the wait shortens; a draw on every offer. expit is the numerically stable form.
        - "none": every rider accepts, without a draw.
        Which offers take a draw is part of the model: it decides how far the global random stream advances.
        """
        model = BasicRequest_no_show._rider_decline_model(sc_parameters)
        if model == "ramp":
            lower, upper = sc_parameters[G_WAIT_LOWER_BOUND], sc_parameters[G_RIDER_MAX_WT]
            if offered_wait_time <= lower:
                return None
            return 1 - (upper - offered_wait_time) / (upper - lower)
        if model == "logit":
            return expit((offered_wait_time - sc_parameters[G_RIDER_ACCEPT_W50]) / sc_parameters[G_RIDER_ACCEPT_SCALE])
        return None

    def choose_offer(self, sc_parameters, simulation_time):
        test_all_decline = super().choose_offer(sc_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:
            return -1
        if len(self.offer) == 0:
            return None
        opts = [offer_id for offer_id, operator_offer in self.offer.items() if
                operator_offer is not None and not operator_offer.service_declined()]
        LOG.debug(f"Basic request choose offer: {self.rid} : {offer_str(self.offer)} | {opts}")
        if len(opts) == 0:
            return None
        elif len(opts) == 1:
            # -------------- Stochastic rider decline (G_RIDER_DECLINE_MODEL) ---------------
            # a rider who will not show up books regardless: the no-show is the uncertainty they carry
            if not self.no_show:
                prob_decline = self._rider_decline_probability(self.offer[opts[0]][G_OFFER_WAIT], sc_parameters)
                if prob_decline is not None and np.random.random() < prob_decline:
                    LOG.debug(f" -> decline")
                    self.rider_declined = True
                    return -1
            LOG.debug(f" -> accept")
            self.fare = self.offer[opts[0]].get(G_OFFER_FARE, 0)
            self.chosen_operator_id = opts[0]
            return opts[0]
        else:
            LOG.error(f"not implemented {offer_str(self.offer)}")

# -------------------------------------------------------------------------------------------------------------------- #

INPUT_PARAMETERS_IndividualConstraintRequest = {
    "doc": """This request class makes decisions based on hard constraints; individual constraints can be read from demand file columns. If an operator offer
    satisfies these, it will be accepted. Moreover, it can be used to communicate earliest and latest pick-up time to the operators.""",
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [G_AR_MAX_WT, G_AR_MAX_DTF],
    "mandatory_modules": [],
    "optional_modules": []
}


class IndividualConstraintRequest(RequestBase):
    """This request class makes decisions based on hard constraints; individual constraints can be read from demand file columns. If an operator offer
    satisfies these, it will be accepted. Moreover, it can be used to communicate earliest and latest pick-up time to the operators."""
    type = "IndividualConstraintRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        # columns for heterogeneous parameters from rq_file > scenario parameters for homogeneous parameters
        if rq_row.get(G_RQ_LPT):
            self.latest_start_time = rq_row.get(G_RQ_LPT)
        elif scenario_parameters.get(G_AR_MAX_WT):
            self.latest_start_time = self.earliest_start_time + scenario_parameters.get(G_AR_MAX_WT)
        self.set_direct_route_travel_infos(routing_engine)
        if rq_row.get(G_RQ_MRD):
            rel_dt_f = rq_row[G_RQ_MRD]
        elif not pd.isnull(scenario_parameters.get(G_AR_MAX_DTF)):
            rel_dt_f = scenario_parameters.get(G_AR_MAX_DTF)
        else:
            rel_dt_f = None
        if rel_dt_f is None:
            self.max_trip_time = None
        else:
            self.max_trip_time = (100 + rel_dt_f) * (self.direct_route_travel_time +
                                                     scenario_parameters.get(G_OP_CONST_BT, 0)) / 100

    def choose_offer(self, sc_parameters, simulation_time):
        test_all_decline = super().choose_offer(sc_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:  # all operators declined service
            return -1
        # simple sort by amod operator id
        sorted_amod_offer_ops = sorted([op_id for op_id in self.offer.keys() if op_id >= 0])
        if len(sorted_amod_offer_ops) == 0:
            return None
        else:
            # assume that there is only one operator -> decline if offer is not fitting
            for op in sorted_amod_offer_ops:
                offered_pu_t = self.rq_time + self.offer[op][G_OFFER_WAIT]
                if offered_pu_t < self.earliest_start_time:
                    LOG.debug(f" -> decline. too early pick-up {offered_pu_t} < {self.earliest_start_time}")
                    return -1
                if offered_pu_t > self.latest_start_time:
                    LOG.debug(f" -> decline. too late pick-up {offered_pu_t} > {self.latest_start_time}")
                    return -1
                if self.max_trip_time and self.offer[op][G_OFFER_DRIVE] > self.max_trip_time:
                    LOG.debug(F" -> decline. too much detour {self.offer[op][G_OFFER_DRIVE]} > {self.max_trip_time}")
                    return -1
                LOG.debug(f" -> accept")
                self.fare = self.offer[op].get(G_OFFER_FARE, 0)
                return op


INPUT_PARAMETERS_PriceSensitiveIndividualConstraintRequest = {
    "doc": """This request class can be used to communicate earliest and latest pick-up time to the operators.
    Moreover, the requests have a maximum price they are willing to pay.""",
    "inherit": "IndividualConstraintRequest",
    "input_parameters_mandatory": [G_RQ_MAX_FARE],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


# -------------------------------------------------------------------------------------------------------------------- #
class PriceSensitiveIndividualConstraintRequest(IndividualConstraintRequest):
    """This request class can be used to communicate earliest and latest pick-up time to the operators.
    Moreover, the requests have a maximum price they are willing to pay."""
    type = "PriceSensitiveIndividualConstraintRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        # read max price column -> Throw error if it is not available!
        self.max_fare = rq_row[G_RQ_MAX_FARE]

    def choose_offer(self, sc_parameters, simulation_time):
        declines = [offer_id for offer_id, operator_offer in self.offer.items() if operator_offer.service_declined()]
        if len(declines) == sc_parameters[G_NR_OPERATORS]:
            return -1
        # simple sort by amod operator id
        sorted_amod_offer_ops = sorted([op_id for op_id in self.offer.keys() if op_id >= 0])
        if len(sorted_amod_offer_ops) == 0:
            return None
        else:
            # assume that there is only one operator -> decline if offer is not fitting
            for op in sorted_amod_offer_ops:
                offered_fare = self.offer[op].get(G_OFFER_FARE)
                if offered_fare is not None and offered_fare > self.max_fare:
                    LOG.debug(f" -> decline. too expensive offer {offered_fare} > {self.max_fare}")
                    return -1
                offered_pu_t = self.rq_time + self.offer[op][G_OFFER_WAIT]
                if offered_pu_t < self.earliest_start_time:
                    LOG.debug(f" -> decline. too early pick-up {offered_pu_t} < {self.earliest_start_time}")

                    return -1
                if offered_pu_t > self.latest_start_time:
                    LOG.debug(f" -> decline. too late pick-up {offered_pu_t} > {self.latest_start_time}")
                    return -1
                if self.max_trip_time and self.offer[op][G_OFFER_DRIVE] > self.max_trip_time:
                    LOG.debug(F" -> decline. too much detour {self.offer[op][G_OFFER_DRIVE]} > {self.max_trip_time}")
                    return -1
                LOG.debug(f" -> accept")
                self.fare = self.offer[op].get(G_OFFER_FARE, 0)
                return op


# -------------------------------------------------------------------------------------------------------------------- #

INPUT_PARAMETERS_WaitingTimeSensitiveLinearDeclineRequest = {
    "doc": """This request is sensitive to waiting_times:
    - all offers are accepted if waiting time is below G_AR_MAX_WT
    - all offers are decline if waiting time is higher than G_AR_MAX_WT_2
    - linear decrease of probability of acceptance between G_AR_MAX_WT and G_AR_MAX_WT_2
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [G_AR_MAX_WT, G_AR_MAX_WT_2],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class WaitingTimeSensitiveLinearDeclineRequest(RequestBase):
    """This request is sensitive to waiting_times:
    - all offers are accepted if waiting time is below G_AR_MAX_WT
    - all offers are decline if waiting time is higher than G_AR_MAX_WT_2
    - linear decrease of probability of acceptance between G_AR_MAX_WT and G_AR_MAX_WT_2
    """
    type = "WaitingTimeSensitiveLinearDeclineRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        self.max_wt_1 = scenario_parameters[G_AR_MAX_WT]
        self.max_wt_2 = scenario_parameters[G_AR_MAX_WT_2]

    def choose_offer(self, sc_parameters, simulation_time):
        LOG.debug("choose offer {}".format(offer_str(self.offer)))
        test_all_decline = super().choose_offer(sc_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:
            return -1
        if len(self.offer) == 0:
            return None
        elif len(self.offer) == 1:
            op = list(self.offer.keys())[0]
            if self.offer[op].service_declined():
                LOG.debug(" -> no offer!")
                return -1
            wt = self.offer[op][G_OFFER_WAIT]
            if wt <= self.max_wt_1:
                LOG.debug(f" -> accept {wt} <= {self.max_wt_1}")
                self.fare = self.offer[op].get(G_OFFER_FARE, 0)
                return op
            elif wt > self.max_wt_2:
                LOG.debug(f" -> decline. too long?? {wt} > {self.max_wt_2}")
                return -1
            else:
                acc_prob = (self.max_wt_2 - wt) / (
                        self.max_wt_2 - self.max_wt_1)
                r = np.random.random()
                LOG.debug(f" -> random prob {acc_prob}")
                if r < acc_prob:
                    LOG.debug(f" -> accept")
                    self.fare = self.offer[op].get(G_OFFER_FARE, 0)
                    return op
                else:
                    LOG.debug(f" -> decline")
                    return -1
        else:
            LOG.error(f"not implemented {offer_str(self.offer)}")
            raise NotImplementedError


# -------------------------------------------------------------------------------------------------------------------- #
# Broker Requests

INPUT_PARAMETERS_PreferredOperatorRequest = {
    "doc": """this request is used for the broker scenarios as base case of (quasi) independent operators 
    rid chooses:
    - self.preferred op, if an offer is recieved from this op
    - declines else
    this is used to meassure if the unpreferred op was able to create an offer
    requires simulation class PreferredOperatorSimulation !
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class PreferredOperatorRequest(RequestBase):
    """ this request is used for the broker scenarios as base case of (quasi) independent operators 
    rid chooses:
    - self.preferred op, if an offer is recieved from this op
    - declines else
    this is used to meassure if the unpreferred op was able to create an offer
    requires simulation class PreferredOperatorSimulation"""
    type = "PreferredOperatorRequest"

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        self.preferred_operator = None  # will be set in the simulation class

    def choose_offer(self, scenario_parameters, simulation_time):
        list_options = [i for i, off in self.offer.items() if not off.service_declined()]
        if self.preferred_operator in list_options:
            self.fare = self.offer[self.preferred_operator].get(G_OFFER_FARE, 0)
            return self.preferred_operator
        else:
            return None


INPUT_PARAMETERS_BrokerDecisionRequest = {
    "doc": """    
    This request class is used for the broker decision simulation where a broker instead of the customer decides on which offer to take.
    The broker marks offers, that it has been chosen by the flag G_OFFER_BROKER_FLAG which is unique.
    This request class will only accept these marked offers.
    Requires simulation class BrokerDecisionSimulation !
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class BrokerDecisionRequest(RequestBase):
    """
    This request class is used for the broker decision simulation where a broker instead of the customer decides on which offer to take.
    The broker marks offers, that it has been chosen by the flag G_OFFER_BROKER_FLAG which is unique.
    This request class will only accept these marked offers.
    Requires simulation class BrokerDecisionSimulation !
    """
    type = "BrokerDecisionRequest"

    def choose_offer(self, scenario_parameters, simulation_time):
        selected_offer = None
        selected_op = None
        for op_id, offer in self.offer.items():
            if offer.get(G_OFFER_BROKER_FLAG):
                selected_offer = offer
                selected_op = op_id
                break
        if selected_offer is not None:
            self.fare = selected_offer.get(G_OFFER_FARE, 0)
        return selected_op


INPUT_PARAMETERS_UserDecisionRequest = {
    "doc": """This request class chooses the offer with the lowest overall travel time
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class UserDecisionRequest(RequestBase):
    """
    This request class is used for the easyride user decision simulation.
    The user chooses the offer with the lowest overall travel time
    """
    type = "UserDecisionRequest"

    def choose_offer(self, scenario_parameters, simulation_time):
        selected_offer = None
        selected_op = None
        best_overall_tt = float("inf")
        for op_id, offer in self.offer.items():
            if not offer.service_declined():
                tt = offer[G_OFFER_WAIT] + offer[G_OFFER_DRIVE]
                if tt < best_overall_tt:
                    best_overall_tt = tt
                    selected_offer = offer
                    selected_op = op_id
                elif tt == best_overall_tt:
                    r = np.random.randint(2)
                    if r == 0:
                        best_overall_tt = tt
                        selected_offer = offer
                        selected_op = op_id
        if selected_offer is not None:
            self.fare = selected_offer.get(G_OFFER_FARE, 0)
        return selected_op


# ----------------------------------------------------------------------------#

INPUT_PARAMETERS_MasterRandomChoiceRequest = {
    "doc": """This request class randomly chooses between options.
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class MasterRandomChoiceRequest(RequestBase):
    """This request class randomly chooses between options."""
    type = "MasterRandomChoiceRequest"

    def choose_offer(self, scenario_parameters, simulation_time):
        test_all_decline = super().choose_offer(scenario_parameters, simulation_time)
        if test_all_decline is not None and test_all_decline < 0:
            return -1
        list_options = [i for i, off in self.offer.items() if not off.service_declined()]
        if -1 not in list_options:
            list_options.append(-1)
        choice = np.random.choice(list_options)
        self.fare = self.offer[choice].get(G_OFFER_FARE, 0)
        LOG.debug(
            f"{self.get_rid_struct()} chooses offer {choice} from options {list_options} | offers {offer_str(self.offer)}")
        return choice


# -------------------------------------------------------------------------------------------------------------------- #

INPUT_PARAMETERS_SlaveRequest = {
    "doc": """This request class does not have any choice functionality.
    (i.e. is used when mode choice is performed outside of FleetPy)
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class SlaveRequest(RequestBase):
    """This request class does not have any choice functionality."""
    type = "SlaveRequest"

    def choose_offer(self, scenario_parameters, simulation_time):
        # method is not used
        raise AssertionError(f"Request class {self.type} cannot be used for choice decisions!")

    def user_boards_vehicle(self, simulation_time, op_id, vid, pu_pos, t_access):
        # LOG.info(f"user boards vehicle: {self.rid} | {self.sub_rid_struct} | {self.offer}")
        self.fare = self.offer[op_id].get(G_OFFER_FARE, 0)
        return super().user_boards_vehicle(simulation_time, op_id, vid, pu_pos, t_access)


# -------------------------------------------------------------------------------------------------------------------- #
# Parcel Requests #
# -------------------------------------------------------------------------------------------------------------------- #

INPUT_PARAMETERS_ParcelRequestBase = {
    "doc": """This request class is the base class for parcel 'travelers'. Here specific attributes for parcels are defined (i.e. ID) or type
    """,
    "inherit": "RequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class ParcelRequestBase(RequestBase):
    type = "ParcelRequestBase"
    """ here specific attributes for parcels are defined (i.e. ID) or type """

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        # TODO RPP: Definiere globale Variablen für parcels
        self.parcel_size = None
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)
        self.is_parcel = True
        self.rid = f"p_{self.rid}"
        self.parcel_size = rq_row.get(G_RQ_PA_SIZE, 1)
        self.earliest_start_time = rq_row.get(G_RQ_PA_EPT, None)
        self.latest_start_time = rq_row.get(G_RQ_PA_LPT, None)
        self.earliest_drop_off_time = rq_row.get(G_RQ_PA_EDT, None)
        self.latest_drop_off_time = rq_row.get(G_RQ_PA_LDT, None)


INPUT_PARAMETERS_BasicParcelRequest = {
    "doc": """ This parcel request can be used only for a single operator. It always accepts an offer coming from this operator.
    """,
    "inherit": "ParcelRequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class BasicParcelRequest(ParcelRequestBase):  # TODO
    type = "BasicParcelRequest"
    "This parcel request can be used only for a single operator. It always accepts an offer coming from this operator."

    def __init__(self, rq_row, routing_engine, simulation_time_step, scenario_parameters):
        # TODO RPP : für CL: zugehörige person request id
        # initialisierung für verschiedene globals
        super().__init__(rq_row, routing_engine, simulation_time_step, scenario_parameters)

    def choose_offer(self, scenario_parameters, simulation_time):
        """This method returns the operator id of the chosen mode.
        0..n: MoD fleet provider
        None: not decided yet
        <0: decline all MoD
        :param scenario_parameters: scenario parameter dictionary
        :param simulation_time: current simulation time
        :return: operator_id of chosen offer; or -1 if all MoD offers are declined; None if decision not defined yet
        """
        declines = [offer_id for offer_id, operator_offer in self.offer.items() if operator_offer.service_declined()]
        if len(declines) == scenario_parameters[G_NR_OPERATORS]:
            return -1
        elif len(self.offer) > 1:
            raise NotImplementedError("More than one offer?")
        else:
            return list(self.offer.keys())[0]
        return None


INPUT_PARAMETERS_SlaveParcelRequest = {
    "doc": """This parcel request class does not have any choice functionality. For coupled frameworks only!
    """,
    "inherit": "ParcelRequestBase",
    "input_parameters_mandatory": [],
    "input_parameters_optional": [],
    "mandatory_modules": [],
    "optional_modules": []
}


class SlaveParcelRequest(ParcelRequestBase):
    """This parcel request class does not have any choice functionality. For coupled frameworks only!"""
    type = "SlaveParcelRequest"

    def choose_offer(self, scenario_parameters, simulation_time):
        # method is not used
        raise AssertionError(f"Request class {self.type} cannot be used for choice decisions!")

    def user_boards_vehicle(self, simulation_time, op_id, vid, pu_pos, t_access):
        # LOG.info(f"user boards vehicle: {self.rid} | {self.sub_rid_struct} | {self.offer}")
        self.fare = self.offer[op_id].get(G_OFFER_FARE, 0)
        return super().user_boards_vehicle(simulation_time, op_id, vid, pu_pos, t_access)
