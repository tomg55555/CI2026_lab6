"""Run the textbook cave or compare inference backends on the Lab 5 split."""

import argparse
from collections import Counter
from random import Random

from .agent import Memory, RuleValues, play
from .cave import EXAMPLE, random_layout
from .inference import Z3Memory


def demo():
    outcome, score, trace = play(EXAMPLE, RuleValues(), memory_factory=Z3Memory)
    for i, (cell, signals, action) in enumerate(trace, 1):
        print(f"{i:2d}  {cell}  {', '.join(signals) or '—':24s} → {action}")
    print(f"\nOutcome: {outcome} | score: {score} | actions: {len(trace)}")


def benchmark():
    training_rng, test_rng = Random(5), Random(50)
    train = [random_layout(training_rng) for _ in range(1600)]
    used = set(train)
    test = []
    while len(test) < 500:
        layout = random_layout(test_rng)
        if layout not in used:
            test.append(layout)
            used.add(layout)

    print(
        f"{'Inference':12s} {'Policy':9s} {'Mean':>8s} {'Gold':>6s} "
        f"{'Deaths':>6s} {'Retreats':>9s} {'Timeouts':>8s}",
        flush=True,
    )
    backends = [
        ("Lab 5 local", Memory),
        ("Z3 no count", lambda: Z3Memory(pit_count=None)),
        ("Z3", Z3Memory),
    ]
    for label, memory_factory in backends:
        learned, action_rng = RuleValues(), Random(19)
        for layout in train:
            play(
                layout,
                learned,
                action_rng,
                epsilon=0.4,
                learn=True,
                memory_factory=memory_factory,
            )
        for policy, values in [("Cautious", RuleValues()), ("Learned", learned)]:
            results = [
                play(layout, values, memory_factory=memory_factory) for layout in test
            ]
            counts = Counter(outcome for outcome, _, _ in results)
            mean = sum(score for _, score, _ in results) / len(test)
            print(
                f"{label:12s} {policy:9s} {mean:8.1f} {counts['gold']:6d} "
                f"{counts['death']:6d} {counts['retreat']:9d} {counts['timeout']:8d}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", nargs="?", choices=("demo", "benchmark"), default="demo"
    )
    if parser.parse_args().command == "benchmark":
        benchmark()
    else:
        demo()


if __name__ == "__main__":
    main()
