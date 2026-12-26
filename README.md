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

    BH_UNIFORM_MS=1000 BH_THINK_NODES=100000 BH_PLANNER='{"brain": true, "brain_cfg": {"version": 2, "judge": "material", "exposure_k": {"Q": 0.7}, "budget": 300000, "need_bonus": 0.3}, "use_signals": true, "broadcast_need": true, "need_sit_ms": 3000, "need_probe_nodes": 15000, "need_order": "PNBRQ"}' \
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

## Elo leaderboard

`ratings/LEADERBOARD.md` rates every bot version on one Elo scale, with plain
Fairy-Stockfish fixed at 1500. A team's rating is the average of its two
players, so mixed teams fit too. Ratings are the maximum-likelihood fit to all
games at once (Bradley-Terry on the Elo curve, draws half), with 95% intervals.

    # play registered bots against each other (ratings/bots.json), appends to ratings/games.jsonl
    python3 -I sim/ladder.py --engine Fairy-Stockfish/src/stockfish \
        --bots fsf,piece-values,queen-sharp,x3 --games-per-pair 20 --seed 9000
    # refit and rewrite ratings/LEADERBOARD.md and ratings/leaderboard.json
    python3 ratings/rate.py

Earlier matches against plain Fairy-Stockfish are imported from `results/`
(`ratings/history.json`); runs at 300k engine nodes are left out, since that
engine is a different player. Games from 1.e4 e5 are a separate pool. To add
a bot, give it a name and its `BH_PLANNER` flags in `ratings/bots.json`.

First head-to-head ladder (fresh openings, seeds 9000-9109): x3 beat
piece-values 26-14 and queen-sharp 23-17; queen-sharp beat piece-values
25-15. From 1.e4 e5, x3 beat the f7 plan 12-8 (20 games).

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

### Bigger set: 39,420 public games, both players 1000+

Crawled from the chess.com bughouse leaderboard players and their 1600+
opponents (40,537 games, 1.6M positions after the 1000 rating floor). Piece
values fit on the last 20 plies, in pawns in hand: P 1, N 1.7, B 0.8, R 2.5,
Q 4.1 (`results/human/piece_values_39k.txt`). A net fine-tuned on these games,
endgames first, then all positions (`models/value_human.npz`), predicts them
better than a material fit (0.633 vs 0.648 BCE on endgames) but plays worse.

Match results, 160 games over openings A and B, plain engine at 100k nodes:

| Judge | Score |
|---|---|
| Fixed piece values P1 N2 B2 R2 Q4 (recommended) | 95 - 65 |
| Human-fitted piece values P1 N1.7 B0.8 R2.5 Q4.1 | 85 - 75 |
| Self-play net | 84 - 76 |
| Net fine-tuned on human games | 68 - 92 |

All earlier match results used `BH_THINK_NODES=100000`. With the default
300k nodes the plain engine searches three times deeper than the chooser's
100k-node anchor, and the recommended setting falls to 34 - 46 on opening A
(`results/round5/at_300k/`). Scale `anchor_nodes` with `BH_THINK_NODES`.

## Round 6: deeper search where it matters

New `BrainConfig` options, all in `bughouse_bot/team.py`:

- `budget` (set from `BH_THINK_NODES`): every chooser search scales with the
  plain engine's node count. At 300k nodes the old fixed 100k anchor lost
  34 - 46 on opening A; scaled it scores 40 - 40.
- `exposure_k`: a piece in hand is worth more when the king it will be dropped
  against has empty squares around it. Real games show this strongly for the
  queen (a queen in hand is worth little next to a closed king and about 5
  pawns next to an open one).
- `sharp_mult`: when I hold pieces and the enemy king has 3+ empty squares
  around it, or a king is in check, the anchor searches 3x deeper.
- `need_bonus` with `use_signals`: hunt the piece the partner is sitting for.
  It rarely fires (1 override in 80 games).

Openings A, B, C = seeds 2000, 3000, 4000, 80 games each, 100k nodes:

| Setting | A | B | C | Total |
|---|---|---|---|---|
| Queen bonus + sharp search (recommended) | 54 - 26 | 48 - 32 | 49 - 31 | 151 - 89 |
| Sharp search only | | 49 - 31 | 50 - 30 | |
| Queen bonus only | 48 - 32 | 53 - 27 | 39 - 41 | 140 - 100 |
| Old recommended (piece values) | 47 - 33 | 48 - 32 | 40 - 40 | 135 - 105 |

Results in `results/round6/`. The sharp search spends extra nodes, which the
1 s/move setting allows: thinking time is free there.

## Round 7: overnight sweep

Openings A, B, C (seeds 2000-4000, 240 games), plain engine at 100k nodes.
Current setting = queen bonus + sharp search.

| Change | A+B+C |
|---|---|
| 3x search everywhere (`budget: 300000`) | 153 |
| Sharp search triggers at 2 empty squares | 152 |
| Current setting | 151 |
| Sharp search 5x | 151 |
| Stall earlier (`losing_cp: -400`) | 151 (no stall fired: needs a clock lead) |
| Knight exposure bonus too | 149 |
| Override margin 0.03 | 147 |
| Sit while partner is winning (`sit_when_partner_wins`) | 147 |
| Sit while partner has a forced mate, no lead needed | 32 (leave off) |

Fresh openings D (seed 5000): old setting 46 - 34, current 43 - 37,
3x search everywhere 60 - 20. Over A-D (320 games): 3x search 213, current
194, old 181. The sharp-search gain was mostly just extra search, so the
recommended setting now gives every chooser search 3x the plain engine's
nodes, which 1 s/move clocks allow. Results in `results/round7/`.

Later checks: at equal search (both sides 300k nodes, queen bonus on) the bot
scores 128 - 112 over openings B-D. 6x search on D: 53 - 27, no better than 3x.
Stalling down to 4 s instead of 2 s: 152 vs 153. Fresh openings E (seed 6000):
old 48 - 32, 3x setting 47 - 33. Over A-E (400 games): 3x setting 260 (65%),
old setting 229 (57%).

## Round 8: the f7 plan (1.e4 e5 Bc4, Bxf7+)

In 33k human games with 1.e4 e5, white wins 55% of games decided on that
board after an early Bxf7 sac, against 49% with Bc4 and no sac (62% when a
knight is later dropped on g5, 44 games). `bughouse_bot/opening.py` plays
Bc4 and Bxf7+ when the engine rates them within `tol_cp` of its best move,
then signals TRADE so the partner's chooser favours lines that send pieces
over (`trade_request_bonus`). `pressure: true` adds P@f7 and checking knight
drops (within `pressure_tol_cp`).

Bot's white board starts from 1.e4 e5 (`BH_START_LINE`), 3x setting,
160 games each (seeds 7000 and 8000, run in 20-game chunks):

| Setting | Score | Sacs played |
|---|---|---|
| Current (no plan) | 116 - 44 | |
| Plan, sac within 1.5 pawns | 122 - 38 | 60 |
| Plan, sac within 3 pawns | 121 - 39 | 66 |
| Plan + f7 pressure | 119 - 41 | 59 |

The plan adds about 6 wins in 160, inside the noise (about +-6), so it is
safe to use but not proven better. The pressure version drops knights with
check all over the board, not only around f7, and needs a tighter rule.

## Round 9: engine-labelled nets, "mate if I get piece X"

Nets: 441k positions from 39k chess.com games scored with a 40k-node search
(`train/label_positions.py`), 2000+ games weighted 2x, target 0.3 result +
0.7 engine score. As judges (3x search, openings A-C, 240 games): human +
self-play net 148 - 92, human-only net 129 - 111. The fixed piece values
(153 - 87) still win. The nets' queen in hand rose to about 3 pawns.

Mate if I get piece X (`need_order: "PNBRQ"`, `need_sit_ms: 3000`,
`broadcast_need`, brain `need_bonus: 0.3`, `use_signals`): each move the bot
checks which piece in hand would give it a forced mate. It waits up to 3 s
for that piece even without a clock lead, and tells the partner, whose
chooser then favours lines that win that piece.

| Setting | A-C (240) | D+E (160) |
|---|---|---|
| Wait + signal | 169 - 71 | 112 - 48 |
| Wait only | 167 - 73 | |
| Signal only | 160 - 80 | |
| Previous best (3x search) | 153 - 87 | 107 - 53 |

Most of the gain comes from waiting for the piece; telling the partner adds
a little. Over all 400 games: 281 - 119 (70%), previous best 260 - 140.

Wait time (`need_sit_ms`, openings A-C): 1.5 s 166 - 74, 3 s 169 - 71,
6 s 162 - 78. The differences are inside the noise; 3 s stays.

Mate-with-X check depth (`need_probe_nodes`): 2k (default probe) 169 - 71 on
A-C, 15k 180 - 60, 50k 170 - 70. With 15k over all 400 games (A-E):
301 - 99 (75%), against 281 - 119 at 2k and 260 - 140 for round 7's best.
15k is now in the recommended setting.

## Round 10: search settings around the round-9 best

Each variant changes one setting of the recommended command and plays the same
games as the round-9 best (sets A–C, 100k-node Fairy-Stockfish opponent). Weak
variants were stopped early, so game counts differ. `results/round10/cmp.py`
compares each with the best on exactly the same games.

| Variant | Wins | Round-9 best, same games |
|---|---|---|
| `settle_plies` 10 (follow trades further) | 181-59 | 180-60 |
| `sharp_mult` 2 (deeper search near an open king) | 173-67 | 180-60 |
| `margin` 0.10 (stricter about leaving the board-best move) | 83-37 | 90-30 |
| `my_candidates` 8, `partner_candidates` 5 | 81-39 | 90-30 |
| `margin` 0.02 (looser) | 76-44 | 90-30 |
| `budget` 600k (2x search) | 64-36 | 75-25 |
| `budget` 200k | 58-42 | 75-25 |

None beat the current settings, so the recommended command is unchanged. The
300k budget looks like a real optimum: both less and more search lose.

## Round 11: piece-in-hand values and time reserve

Same method as round 10 (one change to the recommended command, same games as
the round-9 best; `results/round11/cmp.py`).

| Variant | Wins | Round-9 best, same games |
|---|---|---|
| Hand values Q5 (P1 N2 B2 R2 Q5) | 105-35 | 105-35 |
| Hand values measured from human games (P1 N1.7 B1 R2.5 Q4.1) | 102-38 | 105-35 |
| Hand values R3 (P1 N2 B2 R3 Q4) | 87-33 | 90-30 |
| `piece_wp` 0.03 (hand counts less) | 73-27 | 75-25 |
| `piece_wp` 0.06 (hand counts more) | 35-25 | 45-15 |
| `mated_sit_floor_ms` 8000 | 56-24 | 57-23 |
| `mated_sit_floor_ms` 15000 | 55-25 | 57-23 |

34 of the best setting's 99 losses over 400 games are on time: when mated it
stalls down to 2 s. Keeping 8 s or 15 s in reserve turns those into mates
instead, with the same score, so those boards were lost anyway. The material
judge is flat around its current values: no change to the recommended command.

## Round 12: self-play net

`BH_OPP_PLANNER` (new) puts a planner on the other team too. 641 games of the
recommended bot against itself (`train/selfplay_gen.sh`, random first 4 plies)
gave 74k positions. Every second one was scored at 40k nodes with
`train/label_positions.py`, then `models/value_selfplay.npz` was fine-tuned from
`value_engine_mix.npz` on those (weight 3) plus the 441k labelled human
positions (lam 0.5, best of 2 epochs).

Recommended command with `"judge": "net"`, same games as the round-9 best:

| Judge | Wins |
|---|---|
| material (recommended) | 180-60 |
| net, self-play (`value_selfplay.npz`) | 163-77 |
| net, round 9 (`value_engine_mix.npz`) | 158-82 |

Self-play data helps the net, but it still trails the plain material judge, so
the recommended command is unchanged.

## Round 13: longer self-play run

3,527 self-play games (5.5x round 12), 205k positions scored at 40k nodes,
weight 1.5, plus the 441k labelled human positions.

| Judge | Wins | Round-9 best, same games |
|---|---|---|
| net, fine-tuned from `value_engine_mix.npz` (`value_selfplay2_ft.npz`) | 167-73 | 180-60 |
| net, trained from scratch (stopped early) | 53-27 | 57-23 |
| net, round 12 (641 games) | 163-77 | 180-60 |

More self-play nudges the net up (163 → 167 wins) but the plain material
judge is still clearly ahead, so the recommended command is unchanged.

## Round 14: two-board net

`valuenet.featurize2` adds the other board (seen from the partner's side) and
its hands, 1557 inputs. Game logs now carry `pfen`, the other board. 3,353
self-play games (`train/selfplay_gen2.sh`), 192k positions scored at 40k nodes,
`train_value.py --two-board`, 25 epochs from scratch: `models/value_twoboard.npz`.
Judge `"net2"` values pieces sent to the partner with both boards in view.

| | Result prediction error (BCE, coin flip 0.69) | Wins vs Fairy-Stockfish | Round-9 best, same games |
|---|---|---|---|
| one-board net (round 13) | 0.64 | 167-73 | 180-60 |
| two-board net | 0.32 | 157-83 | 180-60 |

The two-board net predicts results far better, mostly because it can see who
is winning on the other board, but that does not make it better at valuing a
piece in hand, which is the only question the team chooser asks it. The plain
material judge stays the recommendation.

## Round 15: training the two-board net on piece values

`train/perturb_hands.py` copies 60,000 self-play positions and drops one extra
piece into a hand; they are scored at 40k nodes and used with the engine score
as the target. Fine-tuning `value_twoboard.npz` on them plus the round-14 data
gives `models/value_twoboard_hand.npz`, which values pieces in hand about 2.5x
more strongly (win-chance gain P 0.085, N 0.19, B 0.19, R 0.26, Q 0.29).

New option: `ctx_net` scales the material judge's piece gains by 4p(1-p),
p = the two-board net's win chance for the partner (pieces matter less when the
partner's game is already decided).

| Variant | Wins | Round-9 best, same games |
|---|---|---|
| material + `ctx_net` (scale 1.0) | 174-66 | 180-60 |
| material + `ctx_net` (scale 1.5, stopped early) | 78-42 | 90-30 |
| net2 judge, `value_twoboard_hand.npz` (stopped at 200) | 131-69 | 153-47 |

Neither beats the plain material judge, which stays the recommendation.

## Round 16: "one mind" anticipation across boards

New option `anticipate` (weight a, with `anticipate_nodes`): before choosing a
move, the brain looks at the expected line on the other board. If it will
capture pieces, each of this board's top candidates is also searched with those
pieces already in hand, and candidates are ranked by (1-a)·now + a·with-pieces
(plus the usual partner gain); the engine's move is kept unless another beats
it by the margin. It overrides about 7% of moves.

| Variant | Wins | Round-9 best, same games |
|---|---|---|
| `anticipate` 0.5, 100k nodes (stopped at 160) | 108-52 | 122-38 |
| `anticipate` 0.25, 100k nodes (stopped at 140) | 99-41 | 108-32 |

Both lose ground. Expected pieces often don't arrive when predicted, and the
moves it picks to prepare for them cost real value on this board. Off by default.

## One-mind net (pilot)

One network reads both of a team's boards, suggests a move for each board and
judges who will win; `bughouse_bot/onemind_player.py` searches both boards in
one tree with it. It learns by copying recorded moves (no self-play yet).

    python3 train/fsf_gen.py --engine Fairy-Stockfish/src/stockfish --out /tmp/gen --seed 7000000 --games 5000 --nodes 10000
    python3 train/onemind_data.py --data /tmp/gen --out training_data/new.npz
    python3 train/train_onemind.py --data training_data/*.npz --out runs/pilot --value-weight 0.25
    BH_UNIFORM_MS=1000 BH_THINK_NODES=100000 BH_PLANNER='{"onemind": {"net": "models/onemind_pilot.pt", "sims": 200}}' \
        python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 40 --seed 2000

Needs torch for training and play. Build pyffish with `tools/pyffish-fast.patch`
first: the stock version sets up its tables again on every call (2.4 ms against 0.03 ms).

Self-play logs from the same bot on both teams hold every game twice
(`game_SEED_0` and `game_SEED_1` are identical), so rounds 12-15 had half the
distinct games stated, and round 14's result error (0.32) was measured partly
on games the net had trained on. `onemind_data.py` keeps one copy.

### Bigger net and clock version

`models/onemind_big.pt` is a 96-channel, 10-block version, also trained by copying recorded moves. `models/onemind_clock.pt`
continues from its pass 8 on 1.8 million positions with real, uneven clocks. It reads all
four clocks, and `bughouse_bot/timed.py` lets it move instantly, think longer or sit.

Results against Fairy-Stockfish (`results/onemind/big_and_clock_matches.json`):

| Net | Rule | Won-lost |
|---|---|---|
| Small net | 1 s per move | 9-31 |
| Bigger net, last pass | 1 s per move | 16-24 |
| Clock net, pass 2 | 1 s per move | 10-20 |
| Clock net, pass 2 / 4 / 8 | real clocks | 7-23 / 10-20 / 9-21 |
| Clock net, pass 2 / 4, never sits | real clocks | 11-19 / 7-23 |
| Bigger net, pass 8, no clock training, never sits | real clocks | 7-23 |

With 30 to 40 games a row, none of these gaps is large enough to be sure of. Pooled, sitting made no
difference (17-43 with, 18-42 without), and training on clocks shows no clear gain in play.
Pass 2 is kept because its held-out winner prediction is the best; later passes overfit it.

Real clocks: 1-minute games, each seat starting with 40-100% of its time
(`BH_CLOCK_SPREAD=0.6`), Fairy-Stockfish at `BH_NPS=150000`, the net charged for 200
simulations a second. That rate is an assumption: one CPU core here manages about 120.

    BH_NPS=150000 BH_CLOCK_SPREAD=0.6 BH_PLANNER='{"onemind": {"net": "models/onemind_clock.pt", "timed": true}}' \
        python3 sim/match.py --engine Fairy-Stockfish/src/stockfish --games 30 --seed 2000

### Self-play

`cpp/` plays many two-board games at once with real clocks; the GPU answers one position
from every game per batch. `tests/test_cpp.py` checks that it matches the Python version.
`train/selfplay_loop.py` repeats four steps: play, learn, test against the previous net and
Fairy-Stockfish, save.

    bash cloud/speed_test.sh          # about 20-30 minutes on a rented NVIDIA GPU
    HOURS=3 bash cloud/selfplay.sh    # the real run; run it again to carry on, touch runs/selfplay/stop to stop

The first real run (27 rounds, 11 million positions, one RTX 4090, $2.41) gave `models/onemind_selfplay.pt`:

| Test | Won-lost | Starting net |
|---|---|---|
| Against the starting net, after round 15 | 623-377 | |
| Fairy-Stockfish, real clocks | 37-63 | 28-72 |
| Fairy-Stockfish, 1 s per move | 42-58 | 35-65 |
| Itself without sitting, real clocks | 45-75 | |

The gain over the starting net is clear; the gains against Fairy-Stockfish could still be luck.

**Sitting.** The net learned to sit more and more (0.48 to 0.81 sits per move) and lost 18 of the 120
games in the last row on time. Two causes: partners sat at the same time, which burns both clocks while
nothing changes, and the share of looks spent on sitting was the learning target, so where every choice was
equally bad the net's own guess fed itself. Now a player can't sit while the partner, also to move, sits, and
sitting must look `sit_gain` (0.02) better than the best move, both to be chosen and to be learned.
`train/think_head.py` relearned only the time guesses, from 256 games by these rules
(`models/onemind_selfplay_sit.pt`): the guess for sitting fell from 15% to 2%.

| 240 games each, 30 looks a second | Won-lost |
|---|---|
| New rules, old net, against never sitting | 103-137 |
| New rules, relearned net, against itself never sitting | 109-131 |
| New rules, relearned net, against the old net never sitting | 120-120 |
| Old rules, Fairy-Stockfish on real clocks, never sitting (100 games) | 32-68 |

Time losses are nearly gone, but sitting has not yet been shown to help. For play, use `"sit": false`.

**Second run**, from that net with the new sitting rules (34 rounds, 13.6 million positions, $2.51):
`models/onemind_selfplay2.pt`.

| Test | Won-lost | First run's net |
|---|---|---|
| Against the net it started from, after round 15 / at the end | 575-425 / 580-420 | |
| Fairy-Stockfish, real clocks, same openings | 53-47 | 37-63 |
| Fairy-Stockfish, real clocks, 100 more games on new openings | 46-54 | |
| Fairy-Stockfish, 1 s per move, same openings | 54-46 | 42-58 |

So it is about level with Fairy-Stockfish under these settings: 200 looks a second for the net against
150,000 nodes a second (one CPU core manages about 120 looks). Sitting faded to 0.012 sits per move, and
0.1% of games ended on time. Most of the gain came in the first 10 rounds, after which it went flat.

**Is the net full?** Not yet, it seems. The second run's net against itself, 1 second a move, by looks per move:

| More looks | Fewer looks | Won-lost for more |
|---|---|---|
| 55 | 0 (the net's first guess) | 318-82 |
| 110 | 55 | 133-67 |
| 220 | 55 | 160-40 |

Self-play taught it from about 55 looks a move, so deeper searches still have much to teach. This doesn't
measure what a bigger net would add.

**Clock gap.** While a player sits, their clock runs all the time, but that of the opponent on the other board
only on the opponent's own moves. So the sitter's clock minus that opponent's is the time the partner can
still spend on the other board. The net now gets this gap for each board, for both teams, and roughly how many
moves it is worth (`gaps` in `train/onemind_net.py`; no effect until a net is trained with it). Even from the
raw clocks, the second run's net leans the right way: in losing positions its guess for sitting is 11% with a gap of
+15 s, 4% with none and 2% with -15 s. A stand-in rule that sat when losing with a gap over 2 s
scored 242-238 against never sitting, so well-timed sitting does no harm but has shown no clear gain.

**Third run**, from that net with the gap inputs and deeper searches (400 looks on 3 in 10 positions, moves
learned only from those; 31 rounds, 6.2 million positions, $2.54): `models/onemind_selfplay3.pt`, the strongest one-mind
net so far. It needs the `gap_in` layer.

| Test | Won-lost | Second run's net |
|---|---|---|
| Against the net it started from, after round 14 / at the end | 575-425 / 627-373 | |
| Fairy-Stockfish, real clocks, 200 games | 104-96 | 99-101 |
| Fairy-Stockfish, 1 s per move, 100 games | 56-44 | 54-46 |
| Itself never sitting, 60 looks a second | 205-195 | |

It clearly beats its predecessor, but the small gain against Fairy-Stockfish could be luck. It sat in only 20 of
the 400 games in the last row (won 8), so sitting is rare and does no measurable harm. In losing positions its
guess for sitting is 14% with a gap of +15 s, 8% with none and 2% with -15 s.

**How the third net loses to Fairy-Stockfish** (160 real-clock games, 82-78; every decision checked with 200k nodes,
which sees only one board, so it can't credit captures made for the partner):

- 159 games ended in mate, and the net's players had about 22 s left when they lost.
- It takes material when it should defend: 39% of its moves are captures (27% of the engine's choices), and so are 47% of
  its bad moves, where the engine takes in 16%. The rate of bad moves rises from 3 to 12 per 100 as the enemy hand
  grows from nothing to five pieces or more.
- These are partly blind spots. Of 76 worst mistakes, 58 were still bad with 200 looks and 41 with 1,000.
- A slower pace helps: with `"moves_to_go": 18` instead of 35 it scored 213-147, against 186-174 on the same openings.
  Against itself (60 looks a second) the slower pace made no difference: 98-102.

**Training on games against Fairy-Stockfish** (a small trial; not used). 960 games at the slower pace gave 3,718 blunders,
each relabelled with the engine's move. Copies of the third net trained on them, mixed with self-play positions:

| Copy | Against the third net | Fairy-Stockfish, same openings |
|---|---|---|
| Third net, untrained | | 213-147 |
| Many corrections (1 position in 5) | 176-224 | 177-183 |
| The same games, without the engine's moves | 177-223 | |
| Few corrections (1 position in 25), gentler training | 205-195 | 198-162 |

The first copy picked the blunder less often in games it hadn't seen (32% of its first guess, from 45%), but its ordinary
play got worse. The gentle one did no harm and showed no gain. `models/onemind_selfplay3.pt` stays the best net.

**What to target next** (`results/onemind/weak_spots.json`), from those 960 games (433-527, at 80 looks a second rather than 200). The engine confirmed 2,663 of the 3,718 blunders at 300k nodes;
2,405 of them came from positions that weren't already lost. In 396 of the 527 lost games one move turned a playable position
into a losing one. "Below usual" is how much less often the net won than in other positions it rated the same.

| Kind (they overlap) | Mistakes | Turning points | Won below usual | Still wrong at 400 looks |
|---|---|---|---|---|
| Walks into a forced mate | 80 | 63 | 30 points (±5) | 54% |
| Misses a drop away from its own king, often an attack | 763 | 137 | 8 points (±2) | 80% |
| Enemy holds 5+ pieces | 172 | 44 | 13 points (±4) | 77% |

- Leaving a piece to be taken (751) and letting the enemy attack its king (723) are as common but cost no clear win rate, so
  the one-board engine may be marking some moves that are fine in bughouse. Near-instant moves aren't worse in general
  (4.2 mistakes per 100, 4.9 for longer thinks), but 72% of the walks into mate were near-instant.
- A 400-look search repeats the same move about 70% of the time outside the mates. More random tries don't help; trusting
  the net's first guess less helps slightly at most (80% to 67% on 48 missed drops). So deeper searches alone would mostly
  repeat these mistakes: the results of games started from such positions have to teach the net what they're worth.

`tools/selfplay_games.py` turns self-play records back into whole games.

## Play against the net

`play/` is a web page for playing the one-mind net by hand: both boards, four clocks, its choices, and best-move
hints from the round-9 bot, plain Fairy-Stockfish or the net. The net, its search (`cpp/selfplay.cpp`) and
Fairy-Stockfish run in the browser as WebAssembly.

    python3 play/export_net.py models/onemind_selfplay3.pt play/net.txt    # any one-mind net with the same inputs
    python3 -m http.server -d play 8000                                    # then open http://localhost:8000

`play/build.sh` rebuilds the engines (needs Emscripten). `play/src/net.h` is the net without PyTorch: if the net's
inputs or layers change, change it and `export_net.py` too. Checks, in `play/test/`: `check_net.js` (same looks as the
original), `check_rules_and_bot.js` (rules, and hints against the Python bot), `controls.js` and `play_page.js` (the page).

`play/fairy.wasm` is Fairy-Stockfish (GPL-3.0) at the commit named in `build.sh` with `play/src/fairy-stockfish-web.patch`.
