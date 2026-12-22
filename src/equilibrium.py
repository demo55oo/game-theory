import numpy as np


def find_pure_nash_equilibria(actions_p1: list, actions_p2: list, u1: np.ndarray, u2: np.ndarray):
    equilibria = []
    n_rows, n_cols = u1.shape
    for i in range(n_rows):
        for j in range(n_cols):
            p1_best = np.isclose(u1[i, j], np.max(u1[:, j]))
            p2_best = np.isclose(u2[i, j], np.max(u2[i, :]))
            if p1_best and p2_best:
                equilibria.append({
                    "profile": (actions_p1[i], actions_p2[j]),
                    "indices": (i, j),
                    "payoffs": (float(u1[i, j]), float(u2[i, j])),
                })
    return equilibria


def solve_2x2_mixed_nash(actions_p1: list, actions_p2: list, u1: np.ndarray, u2: np.ndarray):
    """
    Mixed Nash for a 2x2 game by mutual indifference.

    Player 1 mixes with probability p on action 0 so that player 2 is indifferent.
    Player 2 mixes with probability q on action 0 so that player 1 is indifferent.
    """
    u1 = np.asarray(u1, dtype=float)
    u2 = np.asarray(u2, dtype=float)

    denom_q = (u1[0, 0] - u1[0, 1]) - (u1[1, 0] - u1[1, 1])
    q = (u1[1, 1] - u1[0, 1]) / denom_q if not np.isclose(denom_q, 0.0) else 0.5

    denom_p = (u2[0, 0] - u2[1, 0]) - (u2[0, 1] - u2[1, 1])
    p = (u2[1, 1] - u2[1, 0]) / denom_p if not np.isclose(denom_p, 0.0) else 0.5

    p_raw, q_raw = float(p), float(q)
    interior = (0.0 < p_raw < 1.0) and (0.0 < q_raw < 1.0)
    p = float(np.clip(p_raw, 0.0, 1.0))
    q = float(np.clip(q_raw, 0.0, 1.0))

    sigma1 = np.array([p, 1.0 - p])
    sigma2 = np.array([q, 1.0 - q])

    eu1_a0 = float(u1[0, :] @ sigma2)
    eu1_a1 = float(u1[1, :] @ sigma2)
    eu2_a0 = float(sigma1 @ u2[:, 0])
    eu2_a1 = float(sigma1 @ u2[:, 1])
    indifferent_p1 = bool(np.isclose(eu1_a0, eu1_a1, atol=1e-8))
    indifferent_p2 = bool(np.isclose(eu2_a0, eu2_a1, atol=1e-8))

    return {
        "p1_mixed_strategy": {actions_p1[0]: round(p, 4), actions_p1[1]: round(1.0 - p, 4)},
        "p2_mixed_strategy": {actions_p2[0]: round(q, 4), actions_p2[1]: round(1.0 - q, 4)},
        "sigma1": sigma1,
        "sigma2": sigma2,
        "expected_payoffs": (
            round(float(sigma1 @ u1 @ sigma2), 4),
            round(float(sigma1 @ u2 @ sigma2), 4),
        ),
        "verification": {
            "interior": interior,
            "p_raw": round(p_raw, 6),
            "q_raw": round(q_raw, 6),
            "p1_expected_by_action": {
                actions_p1[0]: round(eu1_a0, 6),
                actions_p1[1]: round(eu1_a1, 6),
            },
            "p2_expected_by_action": {
                actions_p2[0]: round(eu2_a0, 6),
                actions_p2[1]: round(eu2_a1, 6),
            },
            "p1_indifferent": indifferent_p1,
            "p2_indifferent": indifferent_p2,
            "is_mixed_nash": bool(interior and indifferent_p1 and indifferent_p2),
        },
    }
