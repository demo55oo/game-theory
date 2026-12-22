import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SCENARIO_COLORS = {
    "1_Greedy_Baseline": "#d9534f",
    "2_Random_Baseline": "#f0ad4e",
    "3_Static_MSNE": "#5bc0de",
    "4_Adaptive_Belief_BR": "#5cb85c",
}


def analyze_and_plot(csv_path: str = "data/agent_decisions.csv", results_dir: str = "results"):
    os.makedirs(results_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    summary = (
        df.groupby("scenario")
        .agg(
            avg_total_payoff=("total_payoff", "mean"),
            cumulative_payoff=("total_payoff", "sum"),
            collision_rate_pct=("collision", lambda x: x.mean() * 100.0),
            avg_queue_wait=("avg_wait_time", "mean"),
            avg_throughput=("throughput", "mean"),
            ns_avg_payoff=("ns_payoff", "mean"),
            ew_avg_payoff=("ew_payoff", "mean"),
        )
        .reset_index()
    )

    by_intersection = (
        df.groupby(["intersection_id", "scenario"])
        .agg(
            avg_total_payoff=("total_payoff", "mean"),
            collision_rate_pct=("collision", lambda x: x.mean() * 100.0),
            avg_queue_wait=("avg_wait_time", "mean"),
            avg_throughput=("throughput", "mean"),
        )
        .reset_index()
    )

    print("\n=== Simulation Performance Summary (all intersections) ===")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(results_dir, "performance_summary.csv"), index=False)
    by_intersection.to_csv(os.path.join(results_dir, "performance_by_intersection.csv"), index=False)

    colors = [SCENARIO_COLORS.get(name, "#777777") for name in summary["scenario"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(summary["scenario"], summary["collision_rate_pct"], color=colors)
    axes[0].set_title("Collision Rate (%) by Strategy")
    axes[0].set_ylabel("Collision Percentage (%)")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(summary["scenario"], summary["avg_queue_wait"], color=colors)
    axes[1].set_title("Average Queue Length")
    axes[1].set_ylabel("Avg Vehicles Waiting")
    axes[1].tick_params(axis="x", rotation=20)

    axes[2].bar(summary["scenario"], summary["avg_throughput"], color=colors)
    axes[2].set_title("Average Throughput")
    axes[2].set_ylabel("Vehicles Served per Round")
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "1_safety_and_wait_comparison.png"), dpi=300)
    plt.close()

    primary_id = df["intersection_id"].iloc[0]
    primary = df[df["intersection_id"] == primary_id]
    plt.figure(figsize=(10, 5))
    for scenario_name, group in primary.groupby("scenario"):
        cum_payoff = group["total_payoff"].cumsum()
        plt.plot(group["round"], cum_payoff, label=scenario_name, linewidth=2)
    plt.title(f"Cumulative System Payoff Across 500 Rounds ({primary_id})")
    plt.xlabel("Simulation Round")
    plt.ylabel("Cumulative Payoff (NS + EW)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "2_cumulative_payoff.png"), dpi=300)
    plt.close()

    adaptive_df = primary[primary["scenario"] == "4_Adaptive_Belief_BR"]
    plt.figure(figsize=(10, 5))
    plt.plot(adaptive_df["round"], adaptive_df["ns_belief_ew_go"], label="NS Belief: P(EW = Go)", linewidth=2)
    plt.plot(adaptive_df["round"], adaptive_df["ew_belief_ns_go"], label="EW Belief: P(NS = Go)", linewidth=2)
    plt.title(f"Agent Belief Evolution ({primary_id}, Adaptive Belief + Best Response)")
    plt.xlabel("Simulation Round")
    plt.ylabel("Estimated Opponent 'Go' Probability")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "3_belief_convergence.png"), dpi=300)
    plt.close()

    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = by_intersection.pivot(index="intersection_id", columns="scenario", values="avg_total_payoff")
    pivot.plot(kind="bar", ax=ax, color=[SCENARIO_COLORS[c] for c in pivot.columns])
    ax.set_title("Mean System Payoff by Intersection and Strategy")
    ax.set_ylabel("Average Total Payoff")
    ax.set_xlabel("Intersection")
    ax.legend(title="Scenario")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "4_payoff_by_intersection.png"), dpi=300)
    plt.close()

    print(f"Charts saved inside '{results_dir}/'.")
    return summary, by_intersection
