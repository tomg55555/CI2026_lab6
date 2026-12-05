"""Incremental Z3 knowledge base for the Lab 5 grid and percepts."""

from z3 import And, Bool, Not, Or, PbEq, Solver, sat, unknown

from .agent import Hazards, Memory
from .cave import CELLS, PIT_COUNT, START, neighbors, ray


class Z3Memory(Memory):
    """Keep pose tracking from Lab 5, replacing local deductions with Z3."""

    def __init__(self, pit_count=PIT_COUNT):
        super().__init__()
        self._solver = Solver()
        self._pits = {c: Bool(f"pit_{c[0]}_{c[1]}") for c in CELLS}
        # This is the original location, which does not change after a kill.
        self._wumpus = {c: Bool(f"wumpus_{c[0]}_{c[1]}") for c in CELLS}
        # pit_count=None: the agent does not know how many pits the cave has.
        if pit_count is not None:
            self._solver.add(PbEq([(p, 1) for p in self._pits.values()], pit_count))
        self._solver.add(
            PbEq([(w, 1) for w in self._wumpus.values()], 1),
            Not(self._pits[START]),
            Not(self._wumpus[START]),
            *(Not(And(self._pits[c], self._wumpus[c])) for c in CELLS),
        )
        self._breeze_facts = set()
        self._stench_facts = set()
        self._hazards = None

    def observe(self, signals, previous=None):
        had_arrow = self.arrow
        super().observe(signals, previous)
        cell = self.pos
        adjacent = neighbors(cell)
        constraints = []

        breeze = "breeze" in signals
        breeze_fact = cell, breeze
        if breeze_fact not in self._breeze_facts:
            self._breeze_facts.add(breeze_fact)
            has_neighboring_pit = Or(*(self._pits[c] for c in adjacent))
            # observe() is only called if the agent survived.
            constraints.extend(
                (
                    Not(self._pits[cell]),
                    has_neighboring_pit if breeze else Not(has_neighboring_pit),
                )
            )

        if previous == "shoot" and had_arrow:
            on_ray = Or(*(self._wumpus[c] for c in ray(cell, self.heading)))
            constraints.append(on_ray if "scream" in signals else Not(on_ray))

        # A post-kill absence of stench says nothing about the original location.
        stench = "stench" in signals
        stench_fact = cell, stench
        if not self.wumpus_dead and stench_fact not in self._stench_facts:
            self._stench_facts.add(stench_fact)
            has_neighboring_wumpus = Or(*(self._wumpus[c] for c in adjacent))
            # The simulator also checks the current square for stench, but
            # survival lets us rule out a live Wumpus on that square.
            constraints.extend(
                (
                    Not(self._wumpus[cell]),
                    has_neighboring_wumpus if stench else Not(has_neighboring_wumpus),
                )
            )

        if constraints:
            self._solver.add(*constraints)
            self._hazards = None

    def _possible(self, *assumptions):
        result = self._solver.check(*assumptions)
        if result == unknown:
            raise RuntimeError(
                f"Z3 could not classify the cave: {self._solver.reason_unknown()}"
            )
        return result == sat

    def hazards(self):
        if self._hazards is not None:
            return self._hazards
        if not self._possible():
            raise ValueError("Cave rules and observations are inconsistent")

        pits, wumpus, confirmed_pits, certain_danger = set(), set(), set(), set()
        for cell in CELLS:
            if cell == START or cell in self.seen:
                continue
            p, w = self._pits[cell], self._wumpus[cell]
            can_be_pit = self._possible(p)
            can_be_wumpus = not self.wumpus_dead and self._possible(w)
            if can_be_pit:
                pits.add(cell)
                if not self._possible(Not(p)):
                    confirmed_pits.add(cell)
                    certain_danger.add(cell)
            if can_be_wumpus:
                wumpus.add(cell)
            # A cell can be certainly dangerous even if the hazard type is not known.
            if can_be_pit and can_be_wumpus and not self._possible(Not(Or(p, w))):
                certain_danger.add(cell)

        # With exactly one Wumpus, the last remaining candidate is entailed.
        if len(wumpus) == 1:
            certain_danger.update(wumpus)

        self._hazards = Hazards(
            *map(frozenset, (pits, wumpus, confirmed_pits, certain_danger))
        )
        return self._hazards
