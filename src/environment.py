import numpy as np


class TrafficIntersectionEnv:
    """
    Repeated intersection environment.

    Arrivals follow the intersection rates. A green direction discharges vehicles.
    Conflicts and mutual yielding leave most of the queue in place, so wait
    statistics stay tied to actual congestion rather than a hard clamp.
    """

    SERVICE_CAPACITY = 6
    CONFLICT_CAPACITY = 1

    def __init__(
        self,
        payoff_model,
        ns_arrival_rate: float = 0.60,
        ew_arrival_rate: float = 0.50,
        seed: int = 42,
        initial_ns_queue: int = 5,
        initial_ew_queue: int = 5,
    ):
        self.payoff_model = payoff_model
        self.actions, self.u1, self.u2 = payoff_model.get_2x2_matrices()
        self.ns_arrival_rate = float(ns_arrival_rate)
        self.ew_arrival_rate = float(ew_arrival_rate)
        self.rng = np.random.default_rng(seed)
        self.initial_ns_queue = int(initial_ns_queue)
        self.initial_ew_queue = int(initial_ew_queue)
        self.period = "Unknown"
        self.emergency_priority = 0
        self.reset()

    def reset(self, ns_queue=None, ew_queue=None, period="Unknown", emergency_priority=0):
        self.ns_queue = int(self.initial_ns_queue if ns_queue is None else ns_queue)
        self.ew_queue = int(self.initial_ew_queue if ew_queue is None else ew_queue)
        self.period = period
        self.emergency_priority = int(emergency_priority)
        self.step_count = 0

    def set_demand(self, ns_queue: int, ew_queue: int, period: str, emergency_priority: int):
        """Apply a traffic-data time slot as a demand shock."""
        self.ns_queue = int(ns_queue)
        self.ew_queue = int(ew_queue)
        self.period = period
        self.emergency_priority = int(emergency_priority)

    def get_observations(self):
        shared = {
            "round": self.step_count + 1,
            "period": self.period,
            "emergency_priority": self.emergency_priority,
        }
        ns_obs = {"my_queue": self.ns_queue, "opp_queue": self.ew_queue, **shared}
        ew_obs = {"my_queue": self.ew_queue, "opp_queue": self.ns_queue, **shared}
        return ns_obs, ew_obs

    def _serve(self, queue: int, capacity: int) -> tuple[int, int]:
        served = min(queue, capacity)
        return queue - served, served

    def step(self, ns_action: str, ew_action: str):
        self.step_count += 1
        i = self.actions.index(ns_action)
        j = self.actions.index(ew_action)

        ns_payoff = float(self.u1[i, j])
        ew_payoff = float(self.u2[i, j])

        ns_arrivals = int(self.rng.poisson(self.ns_arrival_rate * 4.0))
        ew_arrivals = int(self.rng.poisson(self.ew_arrival_rate * 4.0))
        self.ns_queue += ns_arrivals
        self.ew_queue += ew_arrivals

        collision = 0
        ns_served = 0
        ew_served = 0

        if ns_action == "Go" and ew_action == "Go":
            collision = 1
            self.ns_queue, ns_served = self._serve(self.ns_queue, self.CONFLICT_CAPACITY)
            self.ew_queue, ew_served = self._serve(self.ew_queue, self.CONFLICT_CAPACITY)
        elif ns_action == "Go" and ew_action == "Yield":
            self.ns_queue, ns_served = self._serve(self.ns_queue, self.SERVICE_CAPACITY)
        elif ns_action == "Yield" and ew_action == "Go":
            self.ew_queue, ew_served = self._serve(self.ew_queue, self.SERVICE_CAPACITY)

        if self.emergency_priority and ns_action == "Go" and ew_action == "Yield":
            ns_payoff += 2.0
        elif self.emergency_priority and ew_action == "Go" and ns_action == "Yield":
            ew_payoff -= 1.0

        throughput = ns_served + ew_served
        avg_queue = (self.ns_queue + self.ew_queue) / 2.0

        return {
            "round": self.step_count,
            "ns_action": ns_action,
            "ew_action": ew_action,
            "ns_payoff": ns_payoff,
            "ew_payoff": ew_payoff,
            "collision": collision,
            "ns_queue": self.ns_queue,
            "ew_queue": self.ew_queue,
            "avg_wait_time": avg_queue,
            "throughput": throughput,
            "ns_served": ns_served,
            "ew_served": ew_served,
            "period": self.period,
            "emergency_priority": self.emergency_priority,
        }
