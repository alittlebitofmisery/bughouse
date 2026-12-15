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

`results/` holds 8 setups x 40 one-minute games against a plain Fairy-Stockfish
team (`U*` = uniform 1 s/move clocks, `R*` = real-time clocks). None of the
setups clearly beats the plain team yet; see the design doc for the breakdown.
