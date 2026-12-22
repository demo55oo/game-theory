import os
import pandas as pd
from src.environment import TrafficIntersectionEnv
from src.agents import GreedyAgent, RandomAgent, NashEquilibriumAgent, AdaptiveBeliefAgent
from src.payoff import TrafficPayoffModel
from src.equilibrium import solve_2x2_mixed_nash


def _period_for_round(traffic_df: pd.DataFrame, round_idx: int, rounds: int):
    n_slots = len(traffic_df)
    slot_len = max(1, rounds // n_slots)
    slot_idx = min(n_slots - 1, (round_idx - 1) // slot_len)
    return traffic_df.iloc[slot_idx]


def run_scenario(
    payoff_model,
    msne_result: dict,
    intersection_row,
    traffic_df: pd.DataFrame,
    scenario_name: str,
    rounds: int,
    seed: int,
):
    actions, u1, u2 = payoff_model.get_2x2_matrices()
    builders = {
        "1_Greedy_Baseline": lambda: (
            GreedyAgent("NS_Greedy", actions),
            GreedyAgent("EW_Greedy", actions),
        ),
        "2_Random_Baseline": lambda: (
            RandomAgent("NS_Random", actions, seed=seed + 10),
            RandomAgent("EW_Random", actions, seed=seed + 20),
        ),
        "3_Static_MSNE": lambda: (
            NashEquilibriumAgent("NS_MSNE", actions, msne_result["sigma1"], seed=seed + 30),
            NashEquilibriumAgent("EW_MSNE", actions, msne_result["sigma2"], seed=seed + 40),
        ),
        "4_Adaptive_Belief_BR": lambda: (
            AdaptiveBeliefAgent("NS_Adaptive", actions, u1, is_player1=True, seed=seed + 50),
            AdaptiveBeliefAgent("EW_Adaptive", actions, u2, is_player1=False, seed=seed + 60),
        ),
    }
    agent_ns, agent_ew = builders[scenario_name]()

    first_slot = traffic_df.iloc[0]
    env = TrafficIntersectionEnv(
        payoff_model,
        ns_arrival_rate=float(intersection_row["ns_arrival_rate"]),
        ew_arrival_rate=float(intersection_row["ew_arrival_rate"]),
        seed=seed,
        initial_ns_queue=int(first_slot["ns_queue_length"]),
        initial_ew_queue=int(first_slot["ew_queue_length"]),
    )
    env.reset(
        ns_queue=int(first_slot["ns_queue_length"]),
        ew_queue=int(first_slot["ew_queue_length"]),
        period=str(first_slot["period"]),
        emergency_priority=int(first_slot["emergency_priority"]),
    )

    records = []
    last_slot_idx = 0
    slot_len = max(1, rounds // len(traffic_df))

    for round_idx in range(1, rounds + 1):
        slot_idx = min(len(traffic_df) - 1, (round_idx - 1) // slot_len)
        slot = traffic_df.iloc[slot_idx]
        if slot_idx != last_slot_idx:
            env.set_demand(
                ns_queue=int(slot["ns_queue_length"]),
                ew_queue=int(slot["ew_queue_length"]),
                period=str(slot["period"]),
                emergency_priority=int(slot["emergency_priority"]),
            )
            last_slot_idx = slot_idx
        else:
            env.period = str(slot["period"])
            env.emergency_priority = int(slot["emergency_priority"])

        obs_ns, obs_ew = env.get_observations()
        act_ns = agent_ns.select_action(obs_ns)
        act_ew = agent_ew.select_action(obs_ew)
        step_info = env.step(act_ns, act_ew)

        agent_ns.update(act_ns, act_ew, step_info["ns_payoff"])
        agent_ew.update(act_ew, act_ns, step_info["ew_payoff"])

        ns_belief_go = agent_ns.get_belief()[0] if hasattr(agent_ns, "get_belief") else 0.5
        ew_belief_go = agent_ew.get_belief()[0] if hasattr(agent_ew, "get_belief") else 0.5

        records.append({
            "intersection_id": intersection_row["intersection_id"],
            "intersection_name": intersection_row["name"],
            "scenario": scenario_name,
            "round": step_info["round"],
            "period": step_info["period"],
            "emergency_priority": step_info["emergency_priority"],
            "ns_action": act_ns,
            "ew_action": act_ew,
            "ns_payoff": step_info["ns_payoff"],
            "ew_payoff": step_info["ew_payoff"],
            "total_payoff": step_info["ns_payoff"] + step_info["ew_payoff"],
            "ns_belief_ew_go": round(float(ns_belief_go), 4),
            "ew_belief_ns_go": round(float(ew_belief_go), 4),
            "collision": step_info["collision"],
            "ns_queue": step_info["ns_queue"],
            "ew_queue": step_info["ew_queue"],
            "avg_wait_time": step_info["avg_wait_time"],
            "throughput": step_info["throughput"],
        })
    return records


def run_all_simulations(
    intersections: pd.DataFrame,
    traffic_df: pd.DataFrame,
    rounds: int = 500,
    output_csv: str = "data/agent_decisions.csv",
):
    records = []
    scenario_names = [
        "1_Greedy_Baseline",
        "2_Random_Baseline",
        "3_Static_MSNE",
        "4_Adaptive_Belief_BR",
    ]

    for idx, intersection in intersections.iterrows():
        model = TrafficPayoffModel(
            green_reward=intersection["green_reward"],
            wait_penalty=intersection["wait_penalty"],
            collision_penalty=intersection["collision_penalty"],
            gridlock_penalty=intersection["gridlock_penalty"],
        )
        actions, u1, u2 = model.get_2x2_matrices()
        msne = solve_2x2_mixed_nash(actions, actions, u1, u2)
        print(
            f"Simulating {intersection['intersection_id']} {intersection['name']} "
            f"| MSNE verified={msne['verification']['is_mixed_nash']}"
        )
        for scenario_name in scenario_names:
            records.extend(
                run_scenario(
                    model,
                    msne,
                    intersection,
                    traffic_df,
                    scenario_name,
                    rounds=rounds,
                    seed=100 + int(idx) * 17,
                )
            )

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved {len(df)} simulation records to '{output_csv}'.")
    return df
