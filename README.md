# Lab 06 — Wumpus World with Z3

This lab keeps the [Lab 5](https://github.com/tomg55555/CI2026_lab5/tree/6b19ce0) simulator, breadth-first search, and learning classifier system (LCS). It replaces the local hazard deductions with an incremental Z3 solver. The agent still receives only percepts and tracks its own position from actions and `bump`: it never sees the hidden map.

## Run

From this directory (macOS/Linux, Python 3.10+):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m wumpus demo
python -m unittest discover -s tests -v
python -m wumpus benchmark
```

[Wumpus_World.ipynb](Wumpus_World.ipynb) follows the Lab 5 sections and demonstrates the deductions step by step. To run it interactively, open it in a Jupyter environment using the `.venv` Python interpreter.

## What Z3 proves

- Each square has Boolean variables for a pit and for the Wumpus's **original** position. The lab's layout generator places exactly three pits and one Wumpus, all distinct and away from the entrance.
- A breeze means at least one orthogonal neighbor is a pit; no breeze rules out every neighboring pit. Stench is handled similarly while the Wumpus is alive, since surviving a visit rules out a live Wumpus on that square.
- A missed shot rules out the firing ray; `scream` places the original Wumpus on the ray and removes it as a live threat. Prior stench observations stay valid for its original location.
- A cell is **safe** if no model consistent with the observations puts a pit or a live Wumpus there. It is **certainly dangerous** if no consistent model makes it safe. Otherwise the cell is uncertain, not guaranteed safe. BFS and the LCS still decide what to do with this information.

The [course Z3 example](https://github.com/squillero/computational-intelligence/blob/master/2026-27/z3-wumpus_test.py) illustrates possibility versus entailment. This lab applies the same distinction to the Lab 5 grid, percepts, and actions.

## Reproducible comparison

Both backends use the same 1,600 training draws, 500 distinct test caves excluded from training, and 120-action cap as Lab 5. The learned policy is trained separately for each backend; neither policy learns during testing. The cautious rows compare inference without any learned risk-taking.

| Inference | Policy | Mean score | Gold returned | Deaths | Retreats | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| Lab 5 local | Cautious | 296.2 | 154 | 0 | 346 | 0 |
| Z3 | Cautious | 315.7 | 164 | 0 | 336 | 0 |
| Lab 5 local | Learned | 306.0 | 168 | 9 | 323 | 0 |
| Z3 | Learned | 327.5 | 177 | 7 | 316 | 0 |

On this split, Z3 lets the cautious agent return gold in 10 more caves without any deaths. The solver cannot guarantee finding the gold: the available percepts may not prove a way forward, and some layouts have no traversable path to it.
