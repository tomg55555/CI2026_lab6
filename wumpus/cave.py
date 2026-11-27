"""Lab 5 world rules. Only the episode runner accesses the simulator."""

START = (1, 1)
CELLS = tuple((x, y) for x in range(1, 5) for y in range(1, 5))
BOARD = frozenset(CELLS)
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # east, north, west, south
EFFECTORS = {"fwd", "turn_l", "turn_r", "grab", "shoot", "climb"}
PIT_COUNT = 3


def advance(cell, heading):
    x, y = cell
    dx, dy = DIRECTIONS[heading]
    return x + dx, y + dy


def neighbors(cell):
    return [dest for h in range(4) if (dest := advance(cell, h)) in BOARD]


def ray(cell, heading):
    dest = advance(cell, heading)
    while dest in BOARD:
        yield dest
        dest = advance(dest, heading)


class Cave:
    def __init__(self, gold, wumpus, pits):
        self.gold, self.wumpus, self.pits = gold, wumpus, set(pits)
        self.pos, self.heading = START, 0
        self.has_gold, self.arrow = False, True
        self.outcome = None

    def perceive(self, event=None):
        adjacent = set(neighbors(self.pos))
        signals = set()
        if adjacent & self.pits:
            signals.add("breeze")
        if self.wumpus in adjacent | {self.pos}:
            signals.add("stench")
        if self.pos == self.gold:
            signals.add("glitter")
        if self.pos == START:
            signals.add("at_start")
        if event:
            signals.add(event)
        return signals

    def step(self, action):
        if self.outcome is not None or action not in EFFECTORS:
            raise ValueError("Invalid action or episode already ended")

        reward, event = -1, None
        if action == "turn_l":
            self.heading = (self.heading + 1) % 4
        elif action == "turn_r":
            self.heading = (self.heading - 1) % 4
        elif action == "fwd":
            dest = advance(self.pos, self.heading)
            if dest in BOARD:
                self.pos = dest
                if dest in self.pits or dest == self.wumpus:
                    self.outcome = "death"
                    reward -= 1000
            else:
                event = "bump"
        elif action == "grab" and self.pos == self.gold:
            self.has_gold, self.gold = True, None
        elif action == "shoot" and self.arrow:
            self.arrow = False
            reward -= 10
            if self.wumpus in ray(self.pos, self.heading):
                self.wumpus, event = None, "scream"
        elif action == "climb" and self.pos == START:
            self.outcome = "gold" if self.has_gold else "retreat"
            reward += 1000 if self.has_gold else 0

        return self.perceive(event), reward, self.outcome


EXAMPLE = ((2, 3), (1, 3), ((3, 1), (3, 3), (4, 4)))


def random_layout(rng):
    gold, wumpus, *pits = rng.sample([c for c in CELLS if c != START], 2 + PIT_COUNT)
    return gold, wumpus, tuple(sorted(pits))
