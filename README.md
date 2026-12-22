# Game Theory Applications in Intelligent Systems

Team **T11** — Smart Traffic Control using a multi-agent game-theory model in Python.

Two intelligent signal controllers, North-South (NS) and East-West (EW), choose `Go` or `Yield` at a shared intersection. The project models that interaction in normal form and extensive form, solves dominance and equilibrium, then simulates learning agents against the provided traffic data.

## Team

| Name | ID |
| --- | --- |
| Omar Mohamed Mahmoud | 23012020 |
| Eyad Amr Moftah | 23012021 |
| Anas Ahmed Fekry | 23012094 |
| Abdelrahman Fayez | 23012105 |
| Hamza Mohamed Yasser | 21012014 |
| Adham Mansour | 23012143 |

Slot: 12:30

## Setup

```bash
python -m pip install -r requirements.txt
python main.py
```

Optional live intersection view:

```bash
python visual_sim.py
```

Press `1`–`4` to switch Greedy, Random, Mixed Nash, and Adaptive Belief strategies.

Rebuild the PDF report after a successful run:

```bash
python report/build_report.py
```

## Assignment map

| Required topic | Where it is applied |
| --- | --- |
| Normal form / payoff matrix | `src/normal_form.py`, `src/payoff.py` |
| Extensive form | `src/extensive_form.py` |
| Beliefs | `src/agents.py` (`AdaptiveBeliefAgent`), `main.py` |
| Mixed strategies | `src/equilibrium.py`, `NashEquilibriumAgent` |
| Dominance | `src/strategies.py` |
| Best response | `src/strategies.py`, adaptive agents |
| IESDS | `src/strategies.py` |
| Pure Nash equilibrium | `src/equilibrium.py` |
| Mixed-strategy Nash equilibrium | `src/equilibrium.py` |
| Intelligent agents | `src/agents.py` |
| Environment interaction | `src/environment.py` |
| Learning / adaptation | fictitious-play beliefs in `AdaptiveBeliefAgent` |
| Data analysis | `src/analysis.py`, `results/` |

## Data

- `data/intersections.csv` — three Alexandria intersections with arrival rates and payoff parameters
- `data/traffic_data.csv` — time-of-day queues and an evening emergency-priority flag
- `data/agent_decisions.csv` — simulated decisions written by `main.py`

## Outputs

- `results/performance_summary.csv`
- `results/performance_by_intersection.csv`
- `results/1_safety_and_wait_comparison.png`
- `results/2_cumulative_payoff.png`
- `results/3_belief_convergence.png`
- `results/4_payoff_by_intersection.png`
- `results/analysis.md`
- `report/Game_Theory_Final_Project_T11.pdf`

## Scenarios

1. **Greedy** — both controllers always choose `Go`
2. **Random** — uniform random actions
3. **Static MSNE** — each controller samples the mixed Nash strategy
4. **Adaptive Belief + Best Response** — each controller updates beliefs from observed opponent actions, then coordinates with a queue-priority rule
