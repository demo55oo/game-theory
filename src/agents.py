import numpy as np


class BaseTrafficAgent:
    def __init__(self, name: str, actions: list):
        self.name = name
        self.actions = list(actions)

    def select_action(self, observation: dict = None) -> str:
        raise NotImplementedError

    def update(self, my_action: str, opponent_action: str, payoff: float):
        pass


class GreedyAgent(BaseTrafficAgent):
    def select_action(self, observation: dict = None) -> str:
        return "Go"


class RandomAgent(BaseTrafficAgent):
    def __init__(self, name: str, actions: list, seed: int = 42):
        super().__init__(name, actions)
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation: dict = None) -> str:
        return str(self.rng.choice(self.actions))


class NashEquilibriumAgent(BaseTrafficAgent):
    def __init__(self, name: str, actions: list, mixed_probs: np.ndarray, seed: int = 42):
        super().__init__(name, actions)
        self.mixed_probs = np.asarray(mixed_probs, dtype=float)
        self.rng = np.random.default_rng(seed)

    def select_action(self, observation: dict = None) -> str:
        return str(self.rng.choice(self.actions, p=self.mixed_probs))


class AdaptiveBeliefAgent(BaseTrafficAgent):
    """
    Fictitious-play learner: beliefs are opponent action frequencies.
    Best response uses those beliefs. A queue-priority rule then coordinates
    the two pure Nash outcomes so one direction does not keep the green forever.
    """

    def __init__(
        self,
        name: str,
        actions: list,
        payoff_matrix: np.ndarray,
        is_player1: bool = True,
        seed: int = 42,
        coordinate: bool = True,
    ):
        super().__init__(name, actions)
        self.payoff_matrix = np.array(payoff_matrix, dtype=float)
        self.is_player1 = is_player1
        self.opponent_counts = np.ones(len(actions), dtype=float)
        self.rng = np.random.default_rng(seed)
        self.coordinate = coordinate

    def get_belief(self) -> np.ndarray:
        return self.opponent_counts / np.sum(self.opponent_counts)

    def _best_response(self, belief: np.ndarray) -> str:
        expected_u = (
            self.payoff_matrix @ belief if self.is_player1 else belief @ self.payoff_matrix
        )
        return self.actions[int(np.argmax(expected_u))]

    def _priority_action(self, observation: dict, belief: np.ndarray, best_response: str) -> str:
        my_q = float(observation.get("my_queue", 0))
        opp_q = float(observation.get("opp_queue", 0))
        round_id = int(observation.get("round", 1))
        emergency = int(observation.get("emergency_priority", 0))
        belief_opp_go = float(belief[0])

        if emergency:
            return "Go" if self.is_player1 else "Yield"

        if my_q >= opp_q + 3:
            return "Go"
        if opp_q >= my_q + 3:
            return "Yield"

        # Queues are close: avoid a likely collision, then alternate turns.
        if best_response == "Go" and belief_opp_go >= 0.45:
            ns_turn = (round_id % 2 == 1)
            if self.is_player1:
                return "Go" if ns_turn else "Yield"
            return "Yield" if ns_turn else "Go"
        return best_response

    def select_action(self, observation: dict = None) -> str:
        belief = self.get_belief()
        best_response = self._best_response(belief)

        if self.coordinate and observation is not None:
            action = self._priority_action(observation, belief, best_response)
        else:
            action = best_response

        if self.rng.random() < 0.03:
            return str(self.rng.choice(self.actions))
        return action

    def update(self, my_action: str, opponent_action: str, payoff: float):
        if opponent_action in self.actions:
            self.opponent_counts[self.actions.index(opponent_action)] += 1.0
