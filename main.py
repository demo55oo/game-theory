import numpy as np
import pandas as pd

from src.payoff import TrafficPayoffModel
from src.normal_form import NormalFormGame
from src.extensive_form import ExtensiveFormIntersectionGame
from src.strategies import iesds, best_response_p1, best_response_p2, list_dominated_strategies
from src.equilibrium import find_pure_nash_equilibria, solve_2x2_mixed_nash
from src.simulation import run_all_simulations
from src.analysis import analyze_and_plot


def analyze_intersection(primary) -> dict:
    print(f"Loaded Intersection: {primary['name']} ({primary['intersection_id']})")

    model = TrafficPayoffModel(
        green_reward=primary["green_reward"],
        wait_penalty=primary["wait_penalty"],
        collision_penalty=primary["collision_penalty"],
        gridlock_penalty=primary["gridlock_penalty"],
    )

    actions_2x2, u1_2x2, u2_2x2 = model.get_2x2_matrices()
    NormalFormGame(actions_2x2, actions_2x2, u1_2x2, u2_2x2).display_matrix(
        "2x2 Normal Form Intersection Game (simultaneous)"
    )

    actions_3x3, u1_3x3, u2_3x3 = model.get_3x3_dominance_matrices()
    NormalFormGame(actions_3x3, actions_3x3, u1_3x3, u2_3x3).display_matrix(
        "3x3 Expanded Game (Before IESDS)"
    )

    dominated = list_dominated_strategies(actions_3x3, actions_3x3, u1_3x3, u2_3x3)
    print("\n=== Strict Dominance ===")
    for side, rows in (("NS", dominated["player1"]), ("EW", dominated["player2"])):
        if not rows:
            print(f" - {side}: no strictly dominated strategy")
        for row in rows:
            print(f" - {side}: '{row['dominated']}' is strictly dominated by '{row['dominator']}'")

    iesds_res = iesds(actions_3x3, actions_3x3, u1_3x3, u2_3x3)
    print("\n=== Dominance & IESDS Reduction ===")
    for step in iesds_res["elimination_steps"]:
        print(" -", step)
    print("Rationalizable strategies remaining for NS:", iesds_res["rationalizable_p1"])
    print("Rationalizable strategies remaining for EW:", iesds_res["rationalizable_p2"])

    belief_ew = np.array([0.4, 0.6])
    belief_ns = np.array([0.7, 0.3])
    br_ns, exp_ns = best_response_p1(u1_2x2, actions_2x2, belief_ew)
    br_ew, exp_ew = best_response_p2(u2_2x2, actions_2x2, belief_ns)
    print("\n=== Beliefs & Best Response ===")
    print(f"NS belief about EW, theta_EW = {belief_ew}")
    print(f"NS expected payoffs = {exp_ns} -> Best Response: {br_ns}")
    print(f"EW belief about NS, theta_NS = {belief_ns}")
    print(f"EW expected payoffs = {exp_ew} -> Best Response: {br_ew}")

    pure_ne = find_pure_nash_equilibria(actions_2x2, actions_2x2, u1_2x2, u2_2x2)
    print("\n=== Pure Strategy Nash Equilibria ===")
    for eq in pure_ne:
        print(f" - Profile {eq['profile']} -> Payoffs {eq['payoffs']}")

    msne = solve_2x2_mixed_nash(actions_2x2, actions_2x2, u1_2x2, u2_2x2)
    verify = msne["verification"]
    print("\n=== Mixed Strategy Nash Equilibrium (MSNE) ===")
    print(" - NS Mixed Strategy:", msne["p1_mixed_strategy"])
    print(" - EW Mixed Strategy:", msne["p2_mixed_strategy"])
    print(" - Expected Equilibrium Payoffs:", msne["expected_payoffs"])
    print(" - Interior mixed profile:", verify["interior"])
    print(" - NS expected payoff by action:", verify["p1_expected_by_action"])
    print(" - EW expected payoff by action:", verify["p2_expected_by_action"])
    print(" - NS indifferent:", verify["p1_indifferent"], "| EW indifferent:", verify["p2_indifferent"])
    print(" - Mixed Nash verified:", verify["is_mixed_nash"])

    ext_game = ExtensiveFormIntersectionGame(
        green_reward=float(primary["green_reward"]),
        wait_penalty=float(primary["wait_penalty"]),
        collision_penalty=float(primary["collision_penalty"]),
        gridlock_penalty=float(primary["gridlock_penalty"]),
    )
    print("\nThe extensive form is sequential and perfect-information.")
    print("The normal form above is simultaneous: neither controller observes the other first.")
    ext_sol = ext_game.display_tree()

    return {
        "model": model,
        "msne": msne,
        "pure_ne": pure_ne,
        "iesds": iesds_res,
        "extensive": ext_sol,
        "best_response_ns": br_ns,
        "best_response_ew": br_ew,
    }


def main():
    print("=================================================================")
    print("  INTELLIGENT SMART TRAFFIC CONTROL USING GAME THEORY (PYTHON)   ")
    print("=================================================================")

    intersections = pd.read_csv("data/intersections.csv")
    traffic_df = pd.read_csv("data/traffic_data.csv")
    primary = intersections.iloc[0]
    analyze_intersection(primary)

    print("\n=== Multi-Intersection Simulation ===")
    print(
        f"Using {len(intersections)} intersections and {len(traffic_df)} traffic-data time slots."
    )
    run_all_simulations(intersections, traffic_df, rounds=500, output_csv="data/agent_decisions.csv")
    analyze_and_plot(csv_path="data/agent_decisions.csv", results_dir="results")


if __name__ == "__main__":
    main()
