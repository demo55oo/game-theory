import random
import pygame
import numpy as np
from src.payoff import TrafficPayoffModel
from src.equilibrium import solve_2x2_mixed_nash
from src.agents import GreedyAgent, RandomAgent, NashEquilibriumAgent, AdaptiveBeliefAgent

# Window & Road Geometry
WIDTH, HEIGHT = 1100, 720
FPS = 60
ROAD_W = 180
CX, CY = WIDTH // 2, HEIGHT // 2

# Colors
GRASS = (58, 107, 53)
GRASS_STRIPE = (50, 96, 46)
ASPHALT = (68, 70, 74)
YELLOW_LINE = (240, 195, 40)
WHITE = (245, 245, 245)
BLACK = (20, 20, 20)
SIGNAL_BOX = (28, 28, 30)
RED_ON = (235, 45, 45)
RED_OFF = (75, 25, 25)
YELLOW_ON = (245, 200, 35)
YELLOW_OFF = (75, 65, 20)
GREEN_ON = (40, 220, 85)
GREEN_OFF = (20, 70, 35)

VEHICLE_TYPES = [
    {"name": "car", "w": 22, "h": 38, "speed": 2.4, "colors": [(215, 50, 45), (230, 230, 235), (45, 115, 210)]},
    {"name": "bus", "w": 26, "h": 62, "speed": 1.8, "colors": [(245, 180, 25)]},
    {"name": "truck", "w": 25, "h": 52, "speed": 2.0, "colors": [(65, 155, 205), (190, 195, 200)]},
    {"name": "bike", "w": 12, "h": 22, "speed": 3.0, "colors": [(40, 60, 180), (220, 70, 40)]},
]


class Vehicle:
    def __init__(self, direction: str):
        self.direction = direction  # 'N', 'S', 'E', 'W'
        vtype = random.choices(VEHICLE_TYPES, weights=[50, 18, 17, 15])[0]
        self.color = random.choice(vtype["colors"])
        self.speed = vtype["speed"]

        # Orient width/height based on travel direction
        if direction in ("N", "S"):
            self.w, self.h = vtype["w"], vtype["h"]
        else:
            self.w, self.h = vtype["h"], vtype["w"]

        # Spawn coordinates in right-hand traffic lanes
        if direction == "S":      # Top -> Bottom (left side of vertical road)
            self.x = CX - ROAD_W // 4 - self.w // 2
            self.y = -self.h - random.randint(10, 80)
        elif direction == "N":    # Bottom -> Top (right side of vertical road)
            self.x = CX + ROAD_W // 4 - self.w // 2
            self.y = HEIGHT + random.randint(10, 80)
        elif direction == "E":    # Left -> Right (bottom side of horizontal road)
            self.x = -self.w - random.randint(10, 80)
            self.y = CY + ROAD_W // 4 - self.h // 2
        elif direction == "W":    # Right -> Left (top side of horizontal road)
            self.x = WIDTH + random.randint(10, 80)
            self.y = CY - ROAD_W // 4 - self.h // 2

    def rect(self) -> pygame.Rect:
        return pygame.Rect(int(self.x), int(self.y), self.w, self.h)

    def has_crossed_stop_line(self) -> bool:
        if self.direction == "S":
            return self.y + self.h > CY - ROAD_W // 2 - 14
        if self.direction == "N":
            return self.y < CY + ROAD_W // 2 + 14
        if self.direction == "E":
            return self.x + self.w > CX - ROAD_W // 2 - 14
        if self.direction == "W":
            return self.x < CX + ROAD_W // 2 + 14
        return False

    def is_waiting(self) -> bool:
        if self.direction == "S":
            return 0 <= self.y + self.h <= CY - ROAD_W // 2 - 10
        if self.direction == "N":
            return CY + ROAD_W // 2 + 10 <= self.y <= HEIGHT
        if self.direction == "E":
            return 0 <= self.x + self.w <= CX - ROAD_W // 2 - 10
        if self.direction == "W":
            return CX + ROAD_W // 2 + 10 <= self.x <= WIDTH
        return False

    def update(self, signal_state: str, vehicles: list):
        # Check stop line if signal is RED or YELLOW and vehicle hasn't entered intersection yet
        stop_for_light = False
        if signal_state != "GREEN" and not self.has_crossed_stop_line():
            if self.direction == "S" and (CY - ROAD_W // 2 - 22) <= (self.y + self.h) <= (CY - ROAD_W // 2 - 14):
                stop_for_light = True
            elif self.direction == "N" and (CY + ROAD_W // 2 + 14) <= self.y <= (CY + ROAD_W // 2 + 22):
                stop_for_light = True
            elif self.direction == "E" and (CX - ROAD_W // 2 - 22) <= (self.x + self.w) <= (CX - ROAD_W // 2 - 14):
                stop_for_light = True
            elif self.direction == "W" and (CX + ROAD_W // 2 + 14) <= self.x <= (CX + ROAD_W // 2 + 22):
                stop_for_light = True

        # Check safe following distance behind vehicle ahead in the same lane
        blocked_by_car = False
        gap = 12
        for other in vehicles:
            if other is self or other.direction != self.direction:
                continue
            if self.direction == "S" and 0 < (other.y - (self.y + self.h)) < gap:
                blocked_by_car = True
            elif self.direction == "N" and 0 < (self.y - (other.y + other.h)) < gap:
                blocked_by_car = True
            elif self.direction == "E" and 0 < (other.x - (self.x + self.w)) < gap:
                blocked_by_car = True
            elif self.direction == "W" and 0 < (self.x - (other.x + other.w)) < gap:
                blocked_by_car = True

        if not stop_for_light and not blocked_by_car:
            if self.direction == "S":
                self.y += self.speed
            elif self.direction == "N":
                self.y -= self.speed
            elif self.direction == "E":
                self.x += self.speed
            elif self.direction == "W":
                self.x -= self.speed

    def offscreen(self) -> bool:
        return self.x < -120 or self.x > WIDTH + 120 or self.y < -120 or self.y > HEIGHT + 120

    def draw(self, surface):
        r = self.rect()
        pygame.draw.rect(surface, self.color, r, border_radius=4)
        pygame.draw.rect(surface, BLACK, r, width=1, border_radius=4)
        # Windshield detail
        if self.direction in ("N", "S"):
            ws_y = r.y + 6 if self.direction == "N" else r.bottom - 12
            pygame.draw.rect(surface, (180, 225, 245), (r.x + 3, ws_y, r.w - 6, 6), border_radius=2)
        else:
            ws_x = r.x + 6 if self.direction == "W" else r.right - 12
            pygame.draw.rect(surface, (180, 225, 245), (ws_x, r.y + 3, 6, r.h - 6), border_radius=2)


def draw_environment(surface):
    # Grass background with mowed stripes matching layout
    surface.fill(GRASS)
    for y in range(0, HEIGHT, 36):
        pygame.draw.rect(surface, GRASS_STRIPE, (0, y, WIDTH, 18))

    # Asphalt roads
    pygame.draw.rect(surface, ASPHALT, (CX - ROAD_W // 2, 0, ROAD_W, HEIGHT))
    pygame.draw.rect(surface, ASPHALT, (0, CY - ROAD_W // 2, WIDTH, ROAD_W))

    # White outer road shoulders
    pygame.draw.line(surface, WHITE, (CX - ROAD_W // 2 + 4, 0), (CX - ROAD_W // 2 + 4, CY - ROAD_W // 2), 3)
    pygame.draw.line(surface, WHITE, (CX + ROAD_W // 2 - 4, 0), (CX + ROAD_W // 2 - 4, CY - ROAD_W // 2), 3)
    pygame.draw.line(surface, WHITE, (CX - ROAD_W // 2 + 4, CY + ROAD_W // 2), (CX - ROAD_W // 2 + 4, HEIGHT), 3)
    pygame.draw.line(surface, WHITE, (CX + ROAD_W // 2 - 4, CY + ROAD_W // 2), (CX + ROAD_W // 2 - 4, HEIGHT), 3)

    pygame.draw.line(surface, WHITE, (0, CY - ROAD_W // 2 + 4), (CX - ROAD_W // 2, CY - ROAD_W // 2 + 4), 3)
    pygame.draw.line(surface, WHITE, (0, CY + ROAD_W // 2 - 4), (CX - ROAD_W // 2, CY + ROAD_W // 2 - 4), 3)
    pygame.draw.line(surface, WHITE, (CX + ROAD_W // 2, CY - ROAD_W // 2 + 4), (WIDTH, CY - ROAD_W // 2 + 4), 3)
    pygame.draw.line(surface, WHITE, (CX + ROAD_W // 2, CY + ROAD_W // 2 - 4), (WIDTH, CY + ROAD_W // 2 - 4), 3)

    # Double yellow center lines
    for offset in (-3, 3):
        pygame.draw.line(surface, YELLOW_LINE, (CX + offset, 0), (CX + offset, CY - ROAD_W // 2 - 16), 2)
        pygame.draw.line(surface, YELLOW_LINE, (CX + offset, CY + ROAD_W // 2 + 16), (CX + offset, HEIGHT), 2)
        pygame.draw.line(surface, YELLOW_LINE, (0, CY + offset), (CX - ROAD_W // 2 - 16, CY + offset), 2)
        pygame.draw.line(surface, YELLOW_LINE, (CX + ROAD_W // 2 + 16, CY + offset), (WIDTH, CY + offset), 2)

    # Zebra crosswalks around the 4 intersection sides
    for x in range(CX - ROAD_W // 2 + 10, CX + ROAD_W // 2 - 10, 14):
        pygame.draw.rect(surface, WHITE, (x, CY - ROAD_W // 2 - 12, 8, 12))
        pygame.draw.rect(surface, WHITE, (x, CY + ROAD_W // 2, 8, 12))
    for y in range(CY - ROAD_W // 2 + 10, CY + ROAD_W // 2 - 10, 14):
        pygame.draw.rect(surface, WHITE, (CX - ROAD_W // 2 - 12, y, 12, 8))
        pygame.draw.rect(surface, WHITE, (CX + ROAD_W // 2, y, 12, 8))


def draw_traffic_signal(surface, x: int, y: int, state: str, timer_text: str, font):
    # Signal housing + timer box on top (matching reference image)
    pygame.draw.rect(surface, SIGNAL_BOX, (x, y - 22, 32, 20), border_radius=3)
    pygame.draw.rect(surface, WHITE, (x, y - 22, 32, 20), width=1, border_radius=3)
    txt = font.render(timer_text, True, WHITE)
    surface.blit(txt, (x + 16 - txt.get_width() // 2, y - 20))

    pygame.draw.rect(surface, SIGNAL_BOX, (x, y, 32, 86), border_radius=5)
    pygame.draw.rect(surface, BLACK, (x, y, 32, 86), width=2, border_radius=5)

    r_col = RED_ON if state == "RED" else RED_OFF
    y_col = YELLOW_ON if state == "YELLOW" else YELLOW_OFF
    g_col = GREEN_ON if state == "GREEN" else GREEN_OFF

    pygame.draw.circle(surface, r_col, (x + 16, y + 16), 10)
    pygame.draw.circle(surface, y_col, (x + 16, y + 43), 10)
    pygame.draw.circle(surface, g_col, (x + 16, y + 70), 10)


def create_agents(mode_idx: int, model: TrafficPayoffModel, msne: dict):
    actions, u1, u2 = model.get_2x2_matrices()
    if mode_idx == 1:
        return "1: Greedy Baseline", GreedyAgent("NS", actions), GreedyAgent("EW", actions)
    elif mode_idx == 2:
        return "2: Random Baseline", RandomAgent("NS", actions, seed=10), RandomAgent("EW", actions, seed=20)
    elif mode_idx == 3:
        return "3: Static Mixed Nash (MSNE)", NashEquilibriumAgent("NS", actions, msne["sigma1"]), NashEquilibriumAgent("EW", actions, msne["sigma2"])
    else:
        return "4: Adaptive Belief + Best Response", AdaptiveBeliefAgent("NS", actions, u1, True), AdaptiveBeliefAgent("EW", actions, u2, False)


def run_visual_simulation():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("SIMULATION - Smart Traffic Control (Game Theory)")
    clock = pygame.time.Clock()
    font_sm = pygame.font.SysFont("consolas", 14, bold=True)
    font_md = pygame.font.SysFont("consolas", 16, bold=True)

    model = TrafficPayoffModel(green_reward=6.0, wait_penalty=-2.0, collision_penalty=-12.0, gridlock_penalty=-5.0)
    actions, u1, u2 = model.get_2x2_matrices()
    msne = solve_2x2_mixed_nash(actions, actions, u1, u2)

    mode_idx = 4
    mode_name, agent_ns, agent_ew = create_agents(mode_idx, model, msne)

    vehicles = [Vehicle(d) for d in ("N", "S", "E", "W") for _ in range(3)]
    spawn_timer = 0

    # Game-theoretic decision cycle (4 seconds per strategic round)
    CYCLE_SECONDS = 4
    cycle_frames = CYCLE_SECONDS * FPS
    frame_counter = cycle_frames

    ns_action, ew_action = "Go", "Yield"
    ns_score, ew_score = 0.0, 0.0
    collisions = 0
    round_num = 0

    running = True
    while running:
        clock.tick(FPS)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                mode_idx = int(event.unicode)
                mode_name, agent_ns, agent_ew = create_agents(mode_idx, model, msne)
                ns_score, ew_score, collisions, round_num = 0.0, 0.0, 0, 0
                frame_counter = cycle_frames

        # Spawn incoming vehicles periodically
        spawn_timer += 1
        if spawn_timer >= 42:
            spawn_timer = 0
            direction = random.choice(["N", "S", "E", "W"])
            if sum(1 for v in vehicles if v.direction == direction) < 10:
                vehicles.append(Vehicle(direction))

        # Trigger a new Game Theory strategic decision at the end of each countdown
        frame_counter += 1
        if frame_counter >= cycle_frames:
            frame_counter = 0
            round_num += 1
            ns_q = sum(1 for v in vehicles if v.direction in ("N", "S") and v.is_waiting())
            ew_q = sum(1 for v in vehicles if v.direction in ("E", "W") and v.is_waiting())

            ns_action = agent_ns.select_action(
                {"my_queue": ns_q, "opp_queue": ew_q, "round": round_num, "emergency_priority": 0}
            )
            ew_action = agent_ew.select_action(
                {"my_queue": ew_q, "opp_queue": ns_q, "round": round_num, "emergency_priority": 0}
            )

            i, j = actions.index(ns_action), actions.index(ew_action)
            p1_pay, p2_pay = float(u1[i, j]), float(u2[i, j])
            ns_score += p1_pay
            ew_score += p2_pay
            if ns_action == "Go" and ew_action == "Go":
                collisions += 1

            agent_ns.update(ns_action, ew_action, p1_pay)
            agent_ew.update(ew_action, ns_action, p2_pay)

        secs_left = max(1, CYCLE_SECONDS - (frame_counter // FPS))

        # Map Game Theory actions ('Go' / 'Yield') to traffic light colors
        ns_light = "GREEN" if ns_action == "Go" else "RED"
        ew_light = "GREEN" if ew_action == "Go" else "RED"
        if ns_light == "GREEN" and secs_left == 1:
            ns_light = "YELLOW"
        if ew_light == "GREEN" and secs_left == 1:
            ew_light = "YELLOW"

        for v in vehicles:
            sig = ns_light if v.direction in ("N", "S") else ew_light
            v.update(sig, vehicles)
        vehicles = [v for v in vehicles if not v.offscreen()]

        # Render scene
        draw_environment(screen)
        for v in vehicles:
            v.draw(screen)

        # 4 Corner Traffic Lights matching your reference screenshot
        ns_timer_str = str(secs_left) if ns_action == "Go" else "---"
        ew_timer_str = str(secs_left) if ew_action == "Go" else "---"
        draw_traffic_signal(screen, CX - ROAD_W // 2 - 48, CY - ROAD_W // 2 - 105, ns_light, ns_timer_str, font_sm)
        draw_traffic_signal(screen, CX + ROAD_W // 2 + 16, CY + ROAD_W // 2 + 32, ns_light, ns_timer_str, font_sm)
        draw_traffic_signal(screen, CX - ROAD_W // 2 - 48, CY + ROAD_W // 2 + 32, ew_light, ew_timer_str, font_sm)
        draw_traffic_signal(screen, CX + ROAD_W // 2 + 16, CY - ROAD_W // 2 - 105, ew_light, ew_timer_str, font_sm)

        # Live Game Theory HUD Panel (Top-Left)
        hud = pygame.Surface((385, 165), pygame.SRCALPHA)
        hud.fill((15, 18, 22, 210))
        screen.blit(hud, (14, 14))

        ns_bel = f"{agent_ns.get_belief()[0]:.2f}" if hasattr(agent_ns, "get_belief") else "N/A"
        ew_bel = f"{agent_ew.get_belief()[0]:.2f}" if hasattr(agent_ew, "get_belief") else "N/A"

        lines = [
            f"MODE: {mode_name}",
            f"Round: {round_num} | Press [1-4] to Switch Strategy",
            f"NS Action: {ns_action:<5} | EW Action: {ew_action:<5}",
            f"Beliefs: P(EW=Go)={ns_bel} | P(NS=Go)={ew_bel}",
            f"Cumulative Payoffs -> NS: {ns_score:+.0f} | EW: {ew_score:+.0f}",
            f"Collisions: {collisions}" + ("  [CONFLICT!]" if ns_action == "Go" and ew_action == "Go" else ""),
        ]
        for idx, line in enumerate(lines):
            col = (255, 90, 90) if ("CONFLICT" in line) else (240, 245, 250)
            screen.blit(font_md.render(line, True, col), (24, 22 + idx * 24))

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run_visual_simulation()
