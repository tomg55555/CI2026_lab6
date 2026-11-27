import unittest

from wumpus.agent import Memory, RuleValues, play
from wumpus.cave import EXAMPLE, START, Cave
from wumpus.inference import Z3Memory


def observe_actions(cave, memories, actions):
    for memory in memories:
        memory.observe(cave.perceive())
    for action in actions:
        signals, _, outcome = cave.step(action)
        if outcome is not None:
            raise AssertionError(f"Unexpected episode outcome: {outcome}")
        for memory in memories:
            memory.observe(signals, action)


class InferenceTests(unittest.TestCase):
    def test_no_breeze_or_stench_makes_start_neighbors_safe(self):
        memory = Z3Memory()
        memory.observe(Cave(*EXAMPLE).perceive())
        self.assertTrue({START, (2, 1), (1, 2)} <= memory.hazards().safe)
        self.assertNotIn((2, 2), memory.hazards().safe)

    def test_percepts_pinpoint_a_pit_and_the_wumpus(self):
        memory = Z3Memory()
        observe_actions(
            Cave(*EXAMPLE),
            [memory],
            ["fwd", "turn_l", "turn_l", "fwd", "turn_r", "fwd"],
        )
        hazards = memory.hazards()
        self.assertIn((3, 1), hazards.confirmed_pits)
        self.assertEqual(hazards.possible_wumpus, {(1, 3)})
        self.assertIn((1, 3), hazards.certain_danger)
        self.assertIn((2, 2), hazards.safe)

    def test_global_constraints_can_prove_extra_safe_cells(self):
        local, symbolic = Memory(), Z3Memory()
        cave = Cave((2, 4), (4, 1), ((1, 3), (3, 4), (4, 4)))
        observe_actions(
            cave,
            [local, symbolic],
            [
                "fwd",
                "fwd",
                "turn_l",
                "turn_l",
                "fwd",
                "turn_r",
                "fwd",
                "turn_r",
                "fwd",
                "fwd",
                "turn_l",
                "fwd",
                "turn_l",
                "fwd",
                "fwd",
            ],
        )
        self.assertEqual(symbolic.pos, (2, 3))
        self.assertIn((1, 4), local.hazards().possible_pits)
        self.assertIn((1, 4), symbolic.hazards().safe)

    def test_missed_shot_rules_out_the_firing_ray(self):
        memory = Z3Memory()
        cave = Cave((4, 4), (1, 2), ((2, 4), (3, 4), (4, 3)))
        memory.observe(cave.perceive())
        self.assertEqual(memory.hazards().possible_wumpus, {(1, 2), (2, 1)})
        signals, _, _ = cave.step("shoot")
        self.assertNotIn("scream", signals)
        memory.observe(signals, "shoot")
        self.assertEqual(memory.hazards().possible_wumpus, {(1, 2)})

    def test_scream_removes_live_hazard_but_preserves_old_evidence(self):
        memory = Z3Memory()
        cave = Cave((2, 1), (1, 2), ((2, 4), (3, 4), (4, 3)))
        observe_actions(cave, [memory], ["turn_l", "shoot", "fwd"])
        self.assertEqual(memory.pos, (1, 2))
        self.assertTrue(memory.wumpus_dead)
        self.assertEqual(memory.hazards().possible_wumpus, set())
        self.assertIn((1, 2), memory.hazards().safe)

    def test_bump_does_not_move_the_agent(self):
        memory = Z3Memory()
        observe_actions(Cave(*EXAMPLE), [memory], ["turn_r", "fwd"])
        self.assertEqual(memory.pos, START)
        self.assertEqual(set(memory.seen), {START})

    def test_inconsistent_observations_do_not_prove_safety(self):
        memory = Z3Memory()
        memory.observe({"breeze"})
        memory.observe(set())
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            memory.hazards()


class EpisodeTests(unittest.TestCase):
    def test_textbook_cave_returns_gold(self):
        outcome, score, trace = play(EXAMPLE, RuleValues(), memory_factory=Z3Memory)
        self.assertEqual((outcome, score, len(trace)), ("gold", 977, 23))
        self.assertEqual(trace[-1][0], START)
        self.assertEqual(trace[-1][2], "climb")

    def test_cautious_agent_retreats_when_no_safe_move_or_shot_is_known(self):
        cave = ((4, 4), (3, 1), ((1, 2), (2, 2), (3, 3)))
        outcome, score, _ = play(cave, RuleValues(), memory_factory=Z3Memory)
        self.assertEqual((outcome, score), ("retreat", -1))
