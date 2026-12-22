class ExtensiveFormIntersectionGame:
    """
    Perfect-information sequential game: NS moves first, EW observes that move,
    then chooses Go or Yield. This is a different information structure from the
    simultaneous normal-form game used in the repeated simulation.
    """

    def __init__(self, green_reward=6.0, wait_penalty=-2.0, collision_penalty=-12.0, gridlock_penalty=-5.0):
        self.tree = {
            "player": "Player 1 (North-South)",
            "node": "Node_A (Root)",
            "actions": {
                "Go": {
                    "player": "Player 2 (East-West)",
                    "node": "Node_B (Observes NS=Go)",
                    "actions": {
                        "Go": {"terminal": "T1 (Collision)", "payoffs": (collision_penalty, collision_penalty)},
                        "Yield": {"terminal": "T2 (NS Flows)", "payoffs": (green_reward, wait_penalty)},
                    },
                },
                "Yield": {
                    "player": "Player 2 (East-West)",
                    "node": "Node_C (Observes NS=Yield)",
                    "actions": {
                        "Go": {"terminal": "T3 (EW Flows)", "payoffs": (wait_penalty, green_reward)},
                        "Yield": {"terminal": "T4 (Gridlock)", "payoffs": (gridlock_penalty, gridlock_penalty)},
                    },
                },
            },
        }

    def solve_backward_induction(self):
        node_b = self.tree["actions"]["Go"]["actions"]
        best_p2_after_go = max(node_b.items(), key=lambda item: item[1]["payoffs"][1])

        node_c = self.tree["actions"]["Yield"]["actions"]
        best_p2_after_yield = max(node_c.items(), key=lambda item: item[1]["payoffs"][1])

        if best_p2_after_go[1]["payoffs"][0] >= best_p2_after_yield[1]["payoffs"][0]:
            p1_choice = "Go"
            outcome = best_p2_after_go[1]
            p2_choice = best_p2_after_go[0]
        else:
            p1_choice = "Yield"
            outcome = best_p2_after_yield[1]
            p2_choice = best_p2_after_yield[0]

        return {
            "p1_optimal_move": p1_choice,
            "p2_best_after_go": best_p2_after_go[0],
            "p2_best_after_yield": best_p2_after_yield[0],
            "equilibrium_path": f"NS:{p1_choice} -> EW:{p2_choice}",
            "terminal_node": outcome["terminal"],
            "payoffs": outcome["payoffs"],
        }

    def display_tree(self):
        print("\n=== Extensive Form Game Tree (Perfect Information) ===")
        print("NS chooses first. EW observes the NS action, then replies.")
        print(f"Root [{self.tree['node']}] - {self.tree['player']}")
        for a1, branch1 in self.tree["actions"].items():
            print(f"  |-- {a1} ---> [{branch1['node']}] - {branch1['player']}")
            for a2, leaf in branch1["actions"].items():
                print(f"  |     +-- {a2} ---> {leaf['terminal']} : Payoffs {leaf['payoffs']}")
        sol = self.solve_backward_induction()
        print(f"EW best reply after NS Go: {sol['p2_best_after_go']}")
        print(f"EW best reply after NS Yield: {sol['p2_best_after_yield']}")
        print(f"Backward Induction Result: {sol['equilibrium_path']} with payoffs {sol['payoffs']}")
        return sol
