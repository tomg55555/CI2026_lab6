"""Lab 5 navigation and risk policy, with interchangeable hazard inference."""

from collections import Counter, deque
from dataclasses import dataclass

from .cave import BOARD, DIRECTIONS, EFFECTORS, START, Cave, advance, neighbors

Cell = tuple[int, int]


@dataclass(frozen=True)
class Hazards:
    possible_pits: frozenset[Cell]
    possible_wumpus: frozenset[Cell]
    confirmed_pits: frozenset[Cell]
    certain_danger: frozenset[Cell]

    @property
    def safe(self):
        return BOARD - self.possible_pits - self.possible_wumpus


class Memory:
    """Track the agent and apply Lab 5's local hazard deductions."""

    def __init__(self):
        self.pos, self.heading = START, 0
        self.seen = {}
        self.flags = set()
        self.arrow, self.wumpus_dead = True, False

    def observe(self, signals, previous=None):
        if previous == "turn_l":
            self.heading = (self.heading + 1) % 4
        elif previous == "turn_r":
            self.heading = (self.heading - 1) % 4
        elif previous == "fwd" and "bump" not in signals:
            self.pos = advance(self.pos, self.heading)
        elif previous == "grab":  # The grab rule requires glitter.
            self.flags.add("has_gold")
        elif previous == "shoot":
            self.arrow = False
        if "scream" in signals:
            self.wumpus_dead = True
        self.seen[self.pos] = signals & {"breeze", "stench"}

    def hazards(self):
        pits = set(BOARD - self.seen.keys())
        wumpus = set(pits)
        breeze_clues = []
        for cell, signals in self.seen.items():
            adjacent = set(neighbors(cell))
            if "breeze" in signals:
                breeze_clues.append(adjacent)
            else:
                pits -= adjacent
            if "stench" in signals:
                wumpus &= adjacent
            else:
                wumpus -= adjacent

        if self.wumpus_dead:
            wumpus.clear()
        confirmed_pits = {
            pit
            for adjacent in breeze_clues
            if len(candidates := adjacent & pits) == 1
            for pit in candidates
        }
        certain_danger = confirmed_pits | (wumpus if len(wumpus) == 1 else set())
        return Hazards(*map(frozenset, (pits, wumpus, confirmed_pits, certain_danger)))


def route(start, goals, allowed):
    """Return a shortest path in grid moves, excluding the start."""
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        cell, path = queue.popleft()
        if cell in goals:
            return path
        for dest in neighbors(cell):
            if dest in allowed and dest not in visited:
                visited.add(dest)
                queue.append((dest, path + [dest]))
    return None


def toward(cell, heading, target, aligned="fwd"):
    x, y = cell
    tx, ty = target
    dx, dy = (tx > x) - (tx < x), (ty > y) - (ty < y)
    turns = (DIRECTIONS.index((dx, dy)) - heading) % 4
    if turns == 0:
        return aligned
    return "turn_r" if turns == 3 else "turn_l"


def proposals(memory):
    pos, heading = memory.pos, memory.heading
    home = route(pos, {START}, memory.seen)
    options = {"home": toward(pos, heading, home[0]) if home else "climb"}

    hazards = memory.hazards()
    safe = hazards.safe
    explore = route(pos, safe - memory.seen.keys(), safe)
    if explore:
        options["explore"] = toward(pos, heading, explore[0])
        return options

    wumpus = hazards.possible_wumpus
    if memory.arrow and len(wumpus) == 1:
        (target,) = wumpus
        firing_cells = {c for c in safe if c[0] == target[0] or c[1] == target[1]}
        aim = route(pos, firing_cells, safe)
        if aim is not None:
            options["hunt"] = toward(
                pos,
                heading,
                aim[0] if aim else target,
                aligned="fwd" if aim else "shoot",
            )
            return options

    uncertain = BOARD - safe - hazards.certain_danger
    # BFS stops at the first uncertain square; only the final step is risky.
    risk = route(pos, uncertain, safe | uncertain)
    if risk:
        options["risk"] = toward(pos, heading, risk[0])
    return options


@dataclass(frozen=True)
class Classifier:
    condition: frozenset[str]
    action: frozenset[str]

    def matches(self, messages):
        return self.condition <= messages


def rule(condition, action):
    return Classifier(frozenset(condition.split()), frozenset(action.split()))


PRIORITY = [
    rule("has_gold at_start", "climb"),
    rule("has_gold", "home"),
    rule("return_empty", "home"),
    rule("glitter", "grab"),
    rule("can_explore", "explore"),
    rule("can_hunt", "hunt"),
    rule("risk_mode can_risk", "risk"),
]
RETREAT = rule("", "home return_empty")
RISK_EARLY = rule("can_risk early", "risk risk_mode")
RISK_LATE = rule("can_risk late", "risk risk_mode")


class RuleValues:
    def __init__(self):
        self.count = Counter()
        self.mean = {r: 0.0 for r in (RETREAT, RISK_EARLY, RISK_LATE)}

    def choose(self, choices, rng, epsilon):
        if epsilon and rng.random() < epsilon:
            return rng.choice(choices)
        return max(choices, key=self.mean.get)  # Retreat wins ties.

    def update(self, chosen, episode_return):
        self.count[chosen] += 1
        self.mean[chosen] += (episode_return - self.mean[chosen]) / self.count[chosen]


def decide(signals, memory, values, rng, epsilon):
    options = proposals(memory)
    messages = signals | memory.flags | {f"can_{goal}" for goal in options}
    messages.add("late" if len(memory.seen) >= len(BOARD) // 2 else "early")
    selected = next((r for r in PRIORITY if r.matches(messages)), None)
    learned_choice = None
    if selected is None:
        choices = [r for r in (RETREAT, RISK_EARLY, RISK_LATE) if r.matches(messages)]
        selected = values.choose(choices, rng, epsilon)
        if len(choices) > 1:
            learned_choice = selected

    memory.flags.update(selected.action & {"return_empty", "risk_mode"})
    effectors = selected.action & EFFECTORS
    if effectors:
        (command,) = effectors
    else:
        (goal,) = selected.action & options.keys()
        command = options[goal]
    return command, learned_choice


def play(
    layout,
    values,
    rng=None,
    epsilon=0,
    learn=False,
    max_steps=120,
    *,
    memory_factory=Memory,
):
    """Run an episode; agent code sees percepts, never the hidden layout."""
    cave, memory = Cave(*layout), memory_factory()
    signals = cave.perceive()
    memory.observe(signals)
    score, credit, trace = 0, None, []
    outcome = None
    for _ in range(max_steps):
        action, choice = decide(signals, memory, values, rng, epsilon)
        if choice is not None:
            credit = choice, score
        trace.append((memory.pos, tuple(sorted(signals)), action))
        signals, reward, outcome = cave.step(action)
        score += reward
        if outcome is not None:
            break
        memory.observe(signals, action)

    if learn and outcome is not None and credit is not None:
        chosen, score_before_choice = credit
        values.update(chosen, score - score_before_choice)
    return outcome or "timeout", score, trace
