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

## Recommended setting

Uniform 1 s/move clocks, stalling on, and the anchored team chooser with the
piece-value judge:

    BH_UNIFORM_MS=1000 BH_PLANNER='{"brain": true, "brain_cfg": {"version": 2, "judge": "material"}}' \
        python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 80

The anchored chooser plays the engine's own move (a normal single-PV search)
unless one of its top 5 candidates sends pieces to the partner's hand whose
value, at fixed bughouse hand values (P 1, N 2, B 2, R 2, Q 4; 0.04 win chance
per pawn unit), beats what the move costs on this board by more than 0.05.

## Results so far

Planner team vs a plain Fairy-Stockfish team, uniform 1 s/move clocks,
1-minute games, each opening played from both sides. Openings A = seed 2000,
B = seed 3000.

| Setup | Openings | Planner - plain FSF |
| --- | --- | --- |
| **Anchored + piece values + stalling** | A | **47 - 33** |
| **Anchored + piece values + stalling** | B | **48 - 32** |
| Anchored + values N7 Q9 R3 B2 P1 + stalling | A | 47 - 33 |
| Anchored + piece values, no stalling | B | 42 - 38 |
| Anchored + search judge + stalling | A | 41 - 39 |
| Everything off (control) | A | 40 - 40 |
| Stalling only | A | 40 - 40 |
| Old one brain, never overriding | A | 36 - 44 |
| Old one brain, SPSA-tuned | A | 31 - 49 |
| Old one brain, default | A | 28 - 52 |

The recommended setting scores 95 - 65 over 160 games (59%). See `results/round3/`
for this round, `results/V_*` and `results/spsa/` for the previous one.

## Value net (experimental)

`bughouse_bot/valuenet.py` is a small numpy value net (778 inputs: pieces +
both hands -> 256 -> 32 -> 1) that predicts the side to move's chance to win
the match. Generate data and train:

    BH_ALL_BASELINE=1 BH_RANDOM_PLIES=4 BH_LOG_DIR=data BH_UNIFORM_MS=1000 BH_THINK_NODES=20000 \
        python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 3000 --seed 100000
    python3 train/train_value.py --data data --out models/value.npz

Use it with `"judge": "net"`. Trained on 2,150 self-play games it scored
84 - 76 over the 160 test openings, behind the fixed piece values (95 - 65).
An explicit trade rule (`trade_k`) scored 83 - 77.

## Tuning

    python3 train/spsa.py --engine Fairy-Stockfish/src/stockfish --hours 8 --out results/spsa

## Real games (chess.com)

`train/chesscom_import.py` turns chess.com bughouse game records (public API,
one board per game, no clocks) into training rows; the hand is only known when
a piece is dropped. `train/human_piece_values.py DATA` scores the net on them
and fits piece values by logistic regression.

On 941 games from three players (about 1,050 rating), the self-play net is
worse than a coin flip (BCE 0.82 vs 0.69): it is overconfident about human
games. A plain material fit does better (0.65 on the last 20 plies). Values
in pawns in hand, last 20 plies: P 1, N 1.9, B 1.2, R 1.9, Q 4.3, close to
the fixed judge's P1 N2 B2 R2 Q4 and far above the net's queen (2.6).
Fine-tuning the net on these games overfit within two epochs; 941 games is
too few. See `results/human/piece_values.txt`.
