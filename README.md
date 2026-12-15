# bughouse: a bughouse bot on top of Fairy-Stockfish

Fairy-Stockfish searches one bughouse board. This package adds the layer that
sees both boards and all four clocks and decides, before searching:

* whether to move or sit (stall when lost, wait when one piece from mate),
* how much to search (real-time mode) or search freely (uniform 1 s/move mode),
* which of the top candidate moves is best for the team, counting where every
  captured piece will go (lets it sacrifice here to win the partner's board).

## Setup

    git clone --depth 1 https://github.com/fairy-stockfish/Fairy-Stockfish.git
    make -C Fairy-Stockfish/src -j build ARCH=x86-64-modern
    pip install pyffish

## Run a match (planner team vs plain Fairy-Stockfish team)

    # real-time clocks: search cost is charged at 150k nodes per simulated second
    python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 40 --minutes 1

    # uniform clocks: every move costs exactly 1 s, think as long as you like
    BH_UNIFORM_MS=1000 BH_THINK_NODES=100000 BH_PLANNER='{"team_eval": true}' \
        python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 40 --minutes 1

`BH_PLANNER` takes any `PlannerConfig` field as JSON (see `bughouse_bot/planner.py`).
`BH_DEBUG=1` prints every planner decision.

Fairy-Stockfish is GPL-3.0; this code only talks to it over UCI.

## Results so far

All numbers are planner team vs a plain Fairy-Stockfish team, uniform 1 s/move
clocks, 1-minute games, each opening played from both sides.

| Setup | Games | Planner - plain FSF |
| --- | --- | --- |
| Everything off (control) | 80 | 40 - 40 |
| Stalling only | 80 | 40 - 40 |
| One brain, default settings | 80 | 28 - 52 |
| One brain, default + own-board fix | 80 | 29 - 51 |
| One brain, SPSA-tuned overnight | 80 | 31 - 49 |
| Two engines + signals | 40 | 16 - 24 |

Nothing beats plain Fairy-Stockfish yet. The team layers lose games because
their small partner-board searches are too noisy to overrule the engine's own
move; the overnight tuning pushed the brain towards overruling less (2
candidates, partner weight 0.26), which helped but not enough. See
`results/` (V_* = the 80-game checks, spsa/ = the tuning log).

## Tuning

    python3 train/spsa.py --engine Fairy-Stockfish/src/stockfish --hours 8 --out results/spsa
