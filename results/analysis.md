# Performance Analysis

This note records the equilibrium calculations and the simulation comparison produced by `python main.py`.

## Primary intersection: Corniche Sidi Gaber (INT_01)

Simultaneous 2x2 payoffs for (NS, EW):

| NS \ EW | Go | Yield |
| --- | --- | --- |
| Go | (-12, -12) | (6, -2) |
| Yield | (-2, 6) | (-5, -5) |

- Strict dominance: `Reckless_Rush` is strictly dominated by `Go` for both controllers.
- IESDS removes `Reckless_Rush` and leaves `{Go, Yield}` for NS and EW.
- Belief example: if NS believes EW plays Go with probability 0.4, expected payoffs are Go = -1.2 and Yield = -3.8, so the best response is Go.
- Pure Nash equilibria: `(Go, Yield)` and `(Yield, Go)`.
- Mixed Nash equilibrium: each controller plays Go with probability 0.5238 and Yield with probability 0.4762. Both players are indifferent, expected payoff -3.4286.
- Extensive form (NS moves first, EW observes): backward induction selects `NS: Go -> EW: Yield` with payoffs (6, -2). This sequential first-mover result differs from the simultaneous game, where both pure equilibria are stable.

The same IESDS reduction holds at Smouha and Raml Station. Mixed Nash Go probabilities are 0.5294 at INT_02 and 0.5200 at INT_03.

## Simulation design

Each of the three intersections is simulated for 500 rounds. Arrival rates and payoff parameters come from `data/intersections.csv`. Initial and period queues come from `data/traffic_data.csv`. The evening-rush slot sets `emergency_priority = 1`, which gives NS a temporary service bonus.

Four strategies are compared:

1. Greedy: both agents always Go
2. Random: independent uniform actions
3. Static mixed Nash: each agent samples its mixed equilibrium
4. Adaptive belief + best response: fictitious-play beliefs plus queue-priority coordination

## Results across all intersections

| Scenario | Mean system payoff | Collision rate | Mean queue | Mean throughput | NS mean payoff | EW mean payoff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | -24.667 | 100.0% | 44.357 | 2.000 | -12.333 | -12.333 |
| Random | -6.691 | 25.0% | 26.370 | 3.437 | -3.450 | -3.241 |
| Static MSNE | -7.109 | 27.533% | 25.678 | 3.506 | -3.340 | -3.769 |
| Adaptive Belief BR | 3.215 | 1.6% | 7.742 | 4.657 | 3.023 | 0.191 |

Adaptive control is the only policy with a positive mean system payoff. Collision rate falls from 100% under greedy play to 1.6%. Mean queue length falls from 44.36 to 7.74 vehicles, and throughput rises from 2.00 to 4.66 vehicles per round.

Static mixed Nash behaves like the random baseline because the mixed equilibrium still places substantial probability on Go for both controllers. Independent mixing therefore creates frequent `(Go, Go)` conflicts. The adaptive agents learn opponent frequencies and then use observed queues to alternate the two pure equilibria, which is why beliefs settle near 0.38 and 0.61 rather than collapsing to a single permanent winner.

## Intersection comparison

Adaptive mean system payoff is 3.212 at INT_01, 2.600 at INT_02, and 3.832 at INT_03. The ranking matches the payoff parameters: Raml Station has the highest green reward, while Smouha has milder collision penalties and lower adaptive payoff. Adaptive collision rates stay at or below 2% at every intersection.

Greedy play is worst at Raml Station (-30.0) because that junction has the most severe collision penalty (-15).

## Interpretation

The traffic problem is a Chicken / Hawk-Dove game. The socially useful outcomes are the two pure Nash profiles in which one direction proceeds and the other yields. Mixed Nash reduces collisions relative to greedy play but does not coordinate. Belief learning alone can lock onto one pure equilibrium. Adding a queue-priority rule keeps the learned best response while restoring alternation, which is the policy that performs best on safety, delay, and payoff.
