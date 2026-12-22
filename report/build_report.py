"""Build the T11 final project PDF from the latest simulation outputs."""

import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_PATH = os.path.join(ROOT, "report", "Game_Theory_Final_Project_T11.pdf")
RESULTS = os.path.join(ROOT, "results")


def styles():
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="CoverTitle", parent=base["Title"], fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=8))
    base.add(ParagraphStyle(name="CoverSub", parent=base["Normal"], fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=4))
    base.add(ParagraphStyle(name="BodyJust", parent=base["Normal"], fontSize=10.5, leading=14.5, alignment=TA_JUSTIFY, spaceAfter=8))
    base.add(ParagraphStyle(name="H1", parent=base["Heading1"], fontSize=14, leading=18, spaceBefore=10, spaceAfter=8))
    base.add(ParagraphStyle(name="H2", parent=base["Heading2"], fontSize=12, leading=15, spaceBefore=8, spaceAfter=6))
    base.add(ParagraphStyle(name="Caption", parent=base["Normal"], fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#333333"), spaceAfter=10))
    base.add(ParagraphStyle(name="Cell", parent=base["Normal"], fontSize=8.5, leading=11, alignment=TA_LEFT))
    base.add(ParagraphStyle(name="HeaderCell", parent=base["Normal"], fontSize=8.5, leading=11, alignment=TA_LEFT, textColor=colors.white))
    return base


def table(data, col_widths):
    styled = []
    cell = styles()["Cell"]
    header = styles()["HeaderCell"]
    for r, row in enumerate(data):
        style = header if r == 0 else cell
        styled.append([Paragraph(str(c), style) for c in row])
    t = Table(styled, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f4f7fb")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9bb0c7")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def figure(path, caption, width=16.2 * cm, height=None):
    img = Image(path, width=width, height=height or width * 0.46)
    img.hAlign = "CENTER"
    return [img, Paragraph(caption, styles()["Caption"])]


def add_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(2 * cm, 1.2 * cm, "T11  |  Game Theory Applications in Intelligent Systems")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    s = styles()
    story = []

    story.append(Spacer(1, 2.4 * cm))
    story.append(Paragraph("Game Theory Applications in Intelligent Systems", s["CoverTitle"]))
    story.append(Paragraph("Smart Traffic Control Using Multi-Agent Decision Making", s["CoverSub"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph("Final Project Report", s["CoverSub"]))
    story.append(Paragraph("Team T11  |  Slot 12:30", s["CoverSub"]))
    story.append(Spacer(1, 0.8 * cm))
    story.append(table(
        [
            ["Name", "Student ID"],
            ["Omar Mohamed Mahmoud", "23012020"],
            ["Eyad Amr Moftah", "23012021"],
            ["Anas Ahmed Fekry", "23012094"],
            ["Abdelrahman Fayez", "23012105"],
            ["Hamza Mohamed Yasser", "21012014"],
            ["Adham Mansour", "23012143"],
        ],
        [10 * cm, 5 * cm],
    ))
    story.append(PageBreak())

    story.append(Paragraph("1. Introduction", s["H1"]))
    story.append(Paragraph(
        "This project applies game theory to an intelligent multi-agent traffic-control system. "
        "Two software agents operate the North-South and East-West signals of a shared intersection. "
        "Each agent chooses Go or Yield. The joint action determines whether traffic flows, the intersection gridlocks, or a collision occurs. "
        "The implementation models the agents, the environment, and the strategic interaction, then evaluates equilibrium behaviour with Python simulation and data analysis.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "The selected application is Smart Traffic Control. Three Alexandria intersections are used: Corniche Sidi Gaber, Smouha Main Square, and Raml Station Junction. "
        "Arrival rates and payoff parameters are read from the intersection dataset. Time-of-day queues and an evening emergency flag are read from the traffic dataset.",
        s["BodyJust"],
    ))

    story.append(Paragraph("2. Intelligent System Design", s["H1"]))
    story.append(Paragraph("2.1 Agents and decision making", s["H2"]))
    story.append(Paragraph(
        "Four agent types are implemented. The greedy agent always selects Go. The random agent samples actions uniformly. "
        "The mixed-Nash agent samples the mixed equilibrium of the current intersection. "
        "The adaptive agent maintains beliefs about the opponent from observed action frequencies, computes a best response to those beliefs, and then applies a queue-priority coordination rule.",
        s["BodyJust"],
    ))
    story.append(Paragraph("2.2 Environment", s["H2"]))
    story.append(Paragraph(
        "The environment stores NS and EW queues, draws Poisson arrivals from the intersection rates, and discharges vehicles according to the joint action. "
        "If one controller chooses Go and the other Yields, the green direction serves up to six vehicles. "
        "If both choose Go, a collision is recorded and only one vehicle per direction can pass. "
        "If both Yield, no vehicles are served. Every 50 rounds the simulator loads the next traffic-data slot, so morning rush, midday, peak, evening emergency, night, weekend, and school dismissal all appear in the run.",
        s["BodyJust"],
    ))
    story.append(Paragraph("2.3 Learning and adaptation", s["H2"]))
    story.append(Paragraph(
        "The adaptive agent starts with a uniform prior and updates opponent Go/Yield counts after every round. "
        "Beliefs therefore change with experience. Best response uses the current belief. "
        "When one queue is at least three vehicles longer, that direction receives priority. When queues are close, the agents alternate turns if a collision is likely. "
        "A 3 percent exploration rate keeps the learner from freezing.",
        s["BodyJust"],
    ))

    story.append(Paragraph("3. Game Theory Models", s["H1"]))
    story.append(Paragraph("3.1 Normal form", s["H2"]))
    story.append(Paragraph(
        "The simultaneous stage game for Corniche Sidi Gaber is the following payoff matrix. Rows are NS actions and columns are EW actions.",
        s["BodyJust"],
    ))
    story.append(table(
        [
            ["NS / EW", "Go", "Yield"],
            ["Go", "(-12, -12)", "(6, -2)"],
            ["Yield", "(-2, 6)", "(-5, -5)"],
        ],
        [4 * cm, 5.5 * cm, 5.5 * cm],
    ))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(
        "This is a Chicken / Hawk-Dove game. Mutual Go is disastrous, mutual Yield wastes a cycle, and the two coordinated outcomes split the green.",
        s["BodyJust"],
    ))

    story.append(Paragraph("3.2 Dominance and IESDS", s["H2"]))
    story.append(Paragraph(
        "A third action, Reckless_Rush, is added for the dominance exercise. For both players it is strictly worse than Go against every opponent action. "
        "Iterated elimination of strictly dominated strategies therefore deletes Reckless_Rush for NS and then for EW. The surviving rationalizable set is {Go, Yield} for both controllers.",
        s["BodyJust"],
    ))

    story.append(Paragraph("3.3 Beliefs and best response", s["H2"]))
    story.append(Paragraph(
        "If NS believes EW plays Go with probability 0.4 and Yield with probability 0.6, the expected payoffs are -1.2 for Go and -3.8 for Yield. The best response is Go. "
        "If EW believes NS plays Go with probability 0.7, the expected payoffs are -6.6 for Go and -2.9 for Yield. The best response is Yield. "
        "These calculations are the decision rule used by the adaptive agents once beliefs have been estimated from play.",
        s["BodyJust"],
    ))

    story.append(Paragraph("3.4 Pure and mixed Nash equilibria", s["H2"]))
    story.append(Paragraph(
        "The simultaneous game has two pure Nash equilibria: (Go, Yield) with payoffs (6, -2) and (Yield, Go) with payoffs (-2, 6). "
        "Neither (Go, Go) nor (Yield, Yield) is stable, because a unilateral deviation improves the deviating player's payoff.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "The mixed equilibrium makes each player indifferent. At INT_01 both controllers play Go with probability 0.5238 and Yield with probability 0.4762. "
        "The verified expected payoff is -3.4286 for each player. The mixed Go probability is 0.5294 at Smouha and 0.5200 at Raml Station. "
        "In every case the solver confirms that both pure actions have equal expected payoff under the opponent's mixture.",
        s["BodyJust"],
    ))

    story.append(Paragraph("3.5 Extensive form", s["H2"]))
    story.append(Paragraph(
        "The extensive-form model is sequential and perfect-information: NS moves first, EW observes that move, then chooses. "
        "Backward induction gives EW Yield after NS Go, and EW Go after NS Yield. NS then prefers Go, because 6 is greater than -2. "
        "The subgame-perfect path is NS Go followed by EW Yield, with payoffs (6, -2). "
        "This first-mover advantage does not appear in the simultaneous normal form, where both pure equilibria are Nash. The report therefore treats the two models as different information structures.",
        s["BodyJust"],
    ))

    story.append(PageBreak())
    story.append(Paragraph("4. Simulation Results", s["H1"]))
    story.append(Paragraph(
        "Each intersection was simulated for 500 rounds under the four strategies, giving 6,000 recorded decisions. "
        "The table reports averages across all three intersections.",
        s["BodyJust"],
    ))
    story.append(table(
        [
            ["Scenario", "Mean payoff", "Collision %", "Mean queue", "Throughput"],
            ["Greedy", "-24.667", "100.0", "44.357", "2.000"],
            ["Random", "-6.691", "25.0", "26.370", "3.437"],
            ["Static MSNE", "-7.109", "27.533", "25.678", "3.506"],
            ["Adaptive Belief BR", "3.215", "1.6", "7.742", "4.657"],
        ],
        [4.2 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 2.8 * cm],
    ))
    story.append(Spacer(1, 0.35 * cm))
    story.extend(figure(
        os.path.join(RESULTS, "1_safety_and_wait_comparison.png"),
        "Figure 1. Collision rate, queue length, and throughput by strategy.",
        width=16.4 * cm,
        height=6.2 * cm,
    ))
    story.extend(figure(
        os.path.join(RESULTS, "2_cumulative_payoff.png"),
        "Figure 2. Cumulative system payoff at Corniche Sidi Gaber.",
        width=15.2 * cm,
    ))
    story.extend(figure(
        os.path.join(RESULTS, "3_belief_convergence.png"),
        "Figure 3. Adaptive beliefs at Corniche Sidi Gaber. NS estimates P(EW = Go); EW estimates P(NS = Go).",
        width=15.2 * cm,
    ))
    story.extend(figure(
        os.path.join(RESULTS, "4_payoff_by_intersection.png"),
        "Figure 4. Mean system payoff by intersection and strategy.",
        width=15.2 * cm,
    ))

    story.append(Paragraph("5. Performance Analysis", s["H1"]))
    story.append(Paragraph(
        "Greedy control is unsafe and inefficient. Both agents always take the green, every round is a collision, throughput stays at 2 vehicles, and queues remain long. "
        "The mean system payoff is -24.667, and Raml Station is the worst site because its collision penalty is -15.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "Random play and static mixed Nash reduce collisions to about 25-28 percent, but they still leave average queues above 25 vehicles and negative payoffs. "
        "The mixed equilibrium is close to a fair coin flip, so independent sampling continues to produce frequent mutual Go outcomes. Mixing without coordination is not enough.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "The adaptive policy is the only strategy with a positive mean system payoff, 3.215. Collision rate falls to 1.6 percent, mean queue length falls to 7.742, and throughput rises to 4.657. "
        "On INT_01 the adaptive agents alternate (Go, Yield) and (Yield, Go) rather than locking one direction on green. Beliefs settle near 0.38 and 0.61, which matches that alternation. "
        "NS mean payoff is 3.023 and EW mean payoff is 0.191. The remaining gap is explained by higher NS arrival rates at two intersections and by the evening emergency rule that temporarily favours NS.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "Adaptive mean payoff is 3.212 at Corniche, 2.600 at Smouha, and 3.832 at Raml Station. Adaptive collision rates stay at or below 2 percent at every intersection. "
        "The ranking follows the green rewards and penalties in the intersection file, which shows that the same strategic policy remains effective when the local payoff model changes.",
        s["BodyJust"],
    ))

    story.append(Paragraph("6. Conclusion", s["H1"]))
    story.append(Paragraph(
        "The project models intelligent traffic agents, builds normal-form and extensive-form games, applies beliefs, mixed strategies, dominance, best response, IESDS, and both pure and mixed Nash equilibrium, and evaluates the resulting policies by simulation. "
        "The equilibrium analysis identifies the two coordinated pure outcomes as the useful solutions of the stage game. "
        "The experiments show that learning beliefs and coordinating on queues outperforms greedy, random, and uncoordinated mixed-Nash play on safety, delay, throughput, and payoff.",
        s["BodyJust"],
    ))
    story.append(Paragraph(
        "A remaining limitation is that the two controllers still act independently; the queue-priority rule is a shared convention rather than an explicit communication channel. "
        "A later extension could add a correlated signal or a central coordinator while keeping the same payoff model.",
        s["BodyJust"],
    ))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    doc = SimpleDocTemplate(
        OUT_PATH,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
        title="Game Theory Final Project T11",
        author="Team T11",
    )
    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    build()
