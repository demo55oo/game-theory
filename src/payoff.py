import numpy as np

class TrafficPayoffModel:
    """
    Defines payoff matrices for two competing intelligent traffic signal agents:
    Player 1: North-South (NS) Controller
    Player 2: East-West (EW) Controller
    """

    def __init__(
        self,
        green_reward: float = 6.0,
        wait_penalty: float = -2.0,
        collision_penalty: float = -12.0,
        gridlock_penalty: float = -5.0,
    ):
        self.green_reward = float(green_reward)
        self.wait_penalty = float(wait_penalty)
        self.collision_penalty = float(collision_penalty)
        self.gridlock_penalty = float(gridlock_penalty)

    def get_2x2_matrices(self):
        """
        Actions: ['Go', 'Yield']
        - (Go, Go)       -> Collision (-12, -12)
        - (Go, Yield)    -> NS flows (+6), EW waits (-2)
        - (Yield, Go)    -> NS waits (-2), EW flows (+6)
        - (Yield, Yield) -> Mutual idle/gridlock (-5, -5)
        """
        actions = ["Go", "Yield"]
        u1 = np.array([
            [self.collision_penalty, self.green_reward],
            [self.wait_penalty, self.gridlock_penalty],
        ], dtype=float)

        u2 = np.array([
            [self.collision_penalty, self.wait_penalty],
            [self.green_reward, self.gridlock_penalty],
        ], dtype=float)

        return actions, u1, u2

    def get_3x3_dominance_matrices(self):
        """
        Actions: ['Go', 'Yield', 'Reckless_Rush']
        'Reckless_Rush' is strictly dominated by 'Go' for both players.
        """
        actions = ["Go", "Yield", "Reckless_Rush"]
        u1 = np.array([
            [self.collision_penalty, self.green_reward, -14.0],
            [self.wait_penalty, self.gridlock_penalty, -4.0],
            [self.collision_penalty - 4.0, self.green_reward - 3.0, -20.0],
        ], dtype=float)

        u2 = np.array([
            [self.collision_penalty, self.wait_penalty, self.collision_penalty - 4.0],
            [self.green_reward, self.gridlock_penalty, self.green_reward - 3.0],
            [-14.0, -4.0, -20.0],
        ], dtype=float)

        return actions, u1, u2