# Bughouse bot leaderboard

Elo fitted to every recorded game, `fsf` (plain Fairy-Stockfish) fixed at 1500.
A team's rating is the average of its two players. +- is a 95% interval.
Regenerate with `python3 ratings/rate.py`; add head-to-head games with `sim/ladder.py`.

## Standard openings

1-minute games, uniform 1 s/move clocks, plain engine at 100k nodes, 2 random plies per board, each opening played from both sides.

| # | Bot | Elo | +- | Games | Score | Opponents | What it is |
|---|---|---|---|---|---|---|---|
| 1 | x6 | 1616 | 80 | 80 | 66.2% | fsf | Every chooser search 6x |
| 2 | x3 | 1607 | 32 | 500 | 63.6% | fsf, piece-values, queen-sharp | Queen bonus, every chooser search 3x the engine's nodes (current recommended) |
| 3 | queen-sharp-exp2 | 1595 | 45 | 240 | 63.3% | fsf | Queen-sharp, sharp search at 2 empty squares |
| 4 | x3-floor4 | 1595 | 45 | 240 | 63.3% | fsf | x3, stalling down to 4 s |
| 5 | queen-sharp-stall400 | 1591 | 45 | 240 | 62.9% | fsf | Queen-sharp, stall earlier (losing_cp -400) |
| 6 | queen-sharp-x5 | 1591 | 45 | 240 | 62.9% | fsf | Queen-sharp, sharp search 5x |
| 7 | queen-sharp-knight | 1585 | 45 | 240 | 62.1% | fsf | Queen-sharp + knight exposure bonus |
| 8 | sharp-only | 1584 | 55 | 160 | 61.9% | fsf | Piece values + 3x search in sharp positions |
| 9 | queen-sharp | 1580 | 34 | 420 | 59.3% | fsf, piece-values, x3 | Queen bonus + sharp search (round 6 recommended) |
| 10 | queen-sharp-margin03 | 1579 | 45 | 240 | 61.2% | fsf | Queen-sharp, override margin 0.03 |
| 11 | queen-sharp-pwins70 | 1579 | 45 | 240 | 61.2% | fsf | Queen-sharp, sit while partner is winning (0.70) |
| 12 | queen-sharp-pwins85 | 1579 | 45 | 240 | 61.2% | fsf | Queen-sharp, sit while partner is winning (0.85) |
| 13 | user-values | 1561 | 77 | 80 | 58.8% | fsf | Piece values N7 Q9 R3 B2 P1 |
| 14 | queen-bonus | 1558 | 44 | 240 | 58.3% | fsf | Piece values + queen exposure bonus |
| 15 | piece-values | 1544 | 31 | 500 | 54.2% | fsf, queen-sharp, x3 | Anchored chooser, piece values P1 N2 B2 R2 Q4 (round 3 recommended) |
| 16 | human-values | 1522 | 54 | 160 | 53.1% | fsf | Human-fitted piece values P1 N1.7 B0.8 R2.5 Q4.1 |
| 17 | net-judge | 1517 | 54 | 160 | 52.5% | fsf | Self-play value net judge |
| 18 | piece-values-nostall | 1517 | 76 | 80 | 52.5% | fsf | Piece values, stalling off |
| 19 | trade-rule | 1513 | 54 | 160 | 51.9% | fsf | Piece values + explicit trade rule |
| 20 | search-judge | 1509 | 76 | 80 | 51.2% | fsf | Anchored chooser, search judge |
| 21 | fsf | 1500 |  | 5180 | 44.2% | brain-v1, brain-v1-fix, brain-v1-never, brain-v1-spsa, human-values, net-human, net-judge, piece-values, piece-values-nostall, planner-off, queen-bonus, queen-sharp, queen-sharp-exp2, queen-sharp-knight, queen-sharp-margin03, queen-sharp-pmate, queen-sharp-pwins70, queen-sharp-pwins85, queen-sharp-stall400, queen-sharp-x5, search-judge, sharp-only, stall-only, trade-rule, user-values, x3, x3-floor4, x6 | Plain Fairy-Stockfish, 100k nodes/move, never sits (anchor) |
| 22 | planner-off | 1500 | 76 | 80 | 50.0% | fsf | Planner with every layer off (control) |
| 23 | stall-only | 1500 | 76 | 80 | 50.0% | fsf | Stalling only |
| 24 | brain-v1-never | 1466 | 76 | 80 | 45.0% | fsf | Old one-brain, never overriding |
| 25 | net-human | 1448 | 54 | 160 | 42.5% | fsf | Value net fine-tuned on human games |
| 26 | brain-v1-spsa | 1421 | 78 | 80 | 38.8% | fsf | Old one-brain, SPSA-tuned overnight |
| 27 | brain-v1-fix | 1403 | 79 | 80 | 36.2% | fsf | Old one-brain, default + own-board fix |
| 28 | brain-v1 | 1394 | 79 | 80 | 35.0% | fsf | Old one-brain team mode, default settings |
| 29 | queen-sharp-pmate | 1177 | 64 | 240 | 13.3% | fsf | Queen-sharp, sit while partner has a forced mate |

## 1.e4 e5 starts

Same clocks, but the bot team's white board starts from 1.e4 e5 (round 8). Not comparable with the standard pool.

| # | Bot | Elo | +- | Games | Score | Opponents | What it is |
|---|---|---|---|---|---|---|---|
| 1 | f7-plan-300 | 1695 | 62 | 160 | 75.6% | fsf | x3 + f7 plan, sac within 3 pawns |
| 2 | f7-plan | 1688 | 58 | 180 | 72.2% | fsf, x3 | x3 + f7 plan, sac within 1.5 pawns |
| 3 | f7-pressure | 1684 | 61 | 160 | 74.4% | fsf | x3 + f7 plan + P@f7 and knight checks |
| 4 | x3 | 1679 | 57 | 180 | 71.1% | f7-plan, fsf | Queen bonus, every chooser search 3x the engine's nodes (current recommended) |
| 5 | fsf | 1500 |  | 640 | 25.3% | f7-plan, f7-plan-300, f7-pressure, x3 | Plain Fairy-Stockfish, 100k nodes/move, never sits (anchor) |
