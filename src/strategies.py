import numpy as np


def find_strictly_dominated_p1(u1: np.ndarray, actions_p1: list):
    dominated = []
    n_rows = u1.shape[0]
    for i in range(n_rows):
        for k in range(n_rows):
            if i != k and np.all(u1[k, :] > u1[i, :]):
                dominated.append((i, actions_p1[i], actions_p1[k]))
                break
    return dominated


def find_strictly_dominated_p2(u2: np.ndarray, actions_p2: list):
    dominated = []
    n_cols = u2.shape[1]
    for j in range(n_cols):
        for k in range(n_cols):
            if j != k and np.all(u2[:, k] > u2[:, j]):
                dominated.append((j, actions_p2[j], actions_p2[k]))
                break
    return dominated


def list_dominated_strategies(actions_p1: list, actions_p2: list, u1: np.ndarray, u2: np.ndarray):
    """Return strictly dominated pure strategies for both players before elimination."""
    p1 = [
        {"dominated": weak, "dominator": strong}
        for _, weak, strong in find_strictly_dominated_p1(u1, actions_p1)
    ]
    p2 = [
        {"dominated": weak, "dominator": strong}
        for _, weak, strong in find_strictly_dominated_p2(u2, actions_p2)
    ]
    return {"player1": p1, "player2": p2}


def iesds(actions_p1: list, actions_p2: list, u1: np.ndarray, u2: np.ndarray):
    rem_a1 = list(actions_p1)
    rem_a2 = list(actions_p2)
    cur_u1 = np.array(u1, dtype=float)
    cur_u2 = np.array(u2, dtype=float)
    history = []

    while True:
        changed = False
        dom1 = find_strictly_dominated_p1(cur_u1, rem_a1)
        if dom1:
            idx, weak_name, strong_name = dom1[0]
            history.append(
                f"Player 1 (NS) eliminates '{weak_name}' (strictly dominated by '{strong_name}')"
            )
            rem_a1.pop(idx)
            cur_u1 = np.delete(cur_u1, idx, axis=0)
            cur_u2 = np.delete(cur_u2, idx, axis=0)
            changed = True
            continue

        dom2 = find_strictly_dominated_p2(cur_u2, rem_a2)
        if dom2:
            idx, weak_name, strong_name = dom2[0]
            history.append(
                f"Player 2 (EW) eliminates '{weak_name}' (strictly dominated by '{strong_name}')"
            )
            rem_a2.pop(idx)
            cur_u1 = np.delete(cur_u1, idx, axis=1)
            cur_u2 = np.delete(cur_u2, idx, axis=1)
            changed = True

        if not changed:
            break

    return {
        "rationalizable_p1": rem_a1,
        "rationalizable_p2": rem_a2,
        "reduced_u1": cur_u1,
        "reduced_u2": cur_u2,
        "elimination_steps": history,
    }


def best_response_p1(u1: np.ndarray, actions_p1: list, belief_theta2: np.ndarray):
    expected_payoffs = u1 @ np.asarray(belief_theta2, dtype=float)
    max_val = np.max(expected_payoffs)
    best_indices = [i for i, val in enumerate(expected_payoffs) if np.isclose(val, max_val)]
    return [actions_p1[i] for i in best_indices], expected_payoffs


def best_response_p2(u2: np.ndarray, actions_p2: list, belief_theta1: np.ndarray):
    expected_payoffs = np.asarray(belief_theta1, dtype=float) @ u2
    max_val = np.max(expected_payoffs)
    best_indices = [j for j, val in enumerate(expected_payoffs) if np.isclose(val, max_val)]
    return [actions_p2[j] for j in best_indices], expected_payoffs
