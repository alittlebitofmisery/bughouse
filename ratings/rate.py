"""Elo ratings for bughouse bots from every recorded match.

Each bot gets one rating. A team's rating is the average of its two players,
so mixed teams (bot A + bot B on one side) fit the same model. The expected
score of team T against team U is the usual Elo curve

    E = 1 / (1 + 10 ** ((R_U - R_T) / 400))

and ratings are the maximum-likelihood fit to all games at once (Bradley-Terry,
draws count half), with plain Fairy-Stockfish pinned at 1500. Unlike
game-by-game Elo updates, the result does not depend on the order games were
played. Each bot also gets one virtual draw against the anchor, which keeps
a bot that has only won (or only lost) at a finite rating. Error bars are
95% intervals from the curvature of the likelihood.

Sources:
  ratings/history.json  earlier matches against plain Fairy-Stockfish
  ratings/games.jsonl   head-to-head games played by sim/ladder.py

Usage: python3 ratings/rate.py            (writes ratings/LEADERBOARD.md and leaderboard.json)
"""
from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
K = math.log(10) / 400          # Elo points -> natural log-odds
PRIOR_DRAWS = 1.0


def team(x):
    return tuple(x) if isinstance(x, list) else (x, x)


def load_records(pool):
    """Aggregate results as {(team_a, team_b): [score_a, games]}."""
    agg = defaultdict(lambda: [0.0, 0])
    hist = json.load(open(os.path.join(HERE, "history.json")))
    for r in hist["records"]:
        if r["pool"] != pool:
            continue
        files = r.get("files") or sorted(glob.glob(os.path.join(ROOT, r["glob"])))
        for f in files:
            d = json.load(open(os.path.join(ROOT, f)))
            t = d["tally"]
            w, l, dr = t.get("planner", 0), t.get("baseline", 0), t.get("draw", 0)
            key = (team(r["bot"]), team(r.get("vs", "fsf")))
            agg[key][0] += w + dr / 2
            agg[key][1] += w + l + dr
    path = os.path.join(HERE, "games.jsonl")
    if os.path.exists(path):
        for line in open(path):
            g = json.loads(line)
            if g["pool"] != pool:
                continue
            key = (team(g["a"]), team(g["b"]))
            agg[key][0] += {"a": 1.0, "b": 0.0}.get(g["winner"], 0.5)
            agg[key][1] += 1
    return agg


def fit(agg, anchor, anchor_elo):
    players = sorted({p for (a, b) in agg for p in a + b} | {anchor})
    free = [p for p in players if p != anchor]
    idx = {p: i for i, p in enumerate(free)}
    rows = []   # (coef vector as dict, score, games)
    for (a, b), (s, n) in agg.items():
        c = defaultdict(float)
        for p in a:
            c[p] += 0.5
        for p in b:
            c[p] -= 0.5
        rows.append((c, s, n))
    for p in free:   # virtual draw vs the anchor
        rows.append(({p: 1.0, anchor: -1.0}, PRIOR_DRAWS / 2, PRIOR_DRAWS))
    m = len(free)
    r = [0.0] * m    # Elo relative to anchor
    for _ in range(100):
        g = [0.0] * m
        h = [[0.0] * m for _ in range(m)]
        for c, s, n in rows:
            x = sum(v * (r[idx[p]] if p in idx else 0.0) for p, v in c.items())
            e = 1 / (1 + math.exp(-K * x))
            for p, v in c.items():
                if p not in idx:
                    continue
                i = idx[p]
                g[i] += K * v * (s - n * e)
                for q, w in c.items():
                    if q in idx:
                        h[i][idx[q]] += K * K * v * w * n * e * (1 - e)
        step = solve(h, g)
        r = [ri + si for ri, si in zip(r, step)]
        if max(abs(x) for x in step) < 1e-6:
            break
    cov = invert(h)
    out = {anchor: (anchor_elo, 0.0)}
    for p in free:
        out[p] = (anchor_elo + r[idx[p]], 1.96 * math.sqrt(cov[idx[p]][idx[p]]))
    return out


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda i: abs(m[i][c]))
        m[c], m[piv] = m[piv], m[c]
        for i in range(n):
            if i != c and m[i][c]:
                f = m[i][c] / m[c][c]
                m[i] = [x - f * y for x, y in zip(m[i], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def invert(a):
    n = len(a)
    cols = [solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def main():
    reg = json.load(open(os.path.join(HERE, "bots.json")))
    anchor, anchor_elo = reg["anchor"], reg["anchor_elo"]
    board = {"anchor": anchor, "anchor_elo": anchor_elo, "pools": []}
    md = ["# Bughouse bot leaderboard", "",
          f"Elo fitted to every recorded game, `{anchor}` (plain Fairy-Stockfish) fixed at {anchor_elo}.",
          "A team's rating is the average of its two players. +- is a 95% interval.",
          "Regenerate with `python3 ratings/rate.py`; add head-to-head games with `sim/ladder.py`.", ""]
    for pool, pinfo in reg["pools"].items():
        agg = load_records(pool)
        if not agg:
            continue
        ratings = fit(agg, anchor, anchor_elo)
        stats = defaultdict(lambda: {"score": 0.0, "games": 0, "opponents": set()})
        for (a, b), (s, n) in agg.items():
            for side, mine, them, sc in ((a, a, b, s), (b, b, a, n - s)):
                for p in set(mine):
                    stats[p]["score"] += sc
                    stats[p]["games"] += n
                    stats[p]["opponents"].update(x for x in them if x != p)
        rows = []
        for p, (elo, ci) in sorted(ratings.items(), key=lambda kv: -kv[1][0]):
            st = stats[p]
            rows.append({"bot": p, "elo": round(elo), "ci95": round(ci), "games": st["games"],
                         "score_pct": round(100 * st["score"] / st["games"], 1) if st["games"] else None,
                         "opponents": sorted(st["opponents"]),
                         "desc": reg["bots"].get(p, {}).get("desc", "")})
        h2h = [{"a": "+".join(sorted(set(a))), "b": "+".join(sorted(set(b))), "score_a": s, "games": n}
               for (a, b), (s, n) in sorted(agg.items())]
        board["pools"].append({"pool": pool, "title": pinfo["title"], "about": pinfo["about"], "rows": rows, "matches": h2h})
        md += [f"## {pinfo['title']}", "", pinfo["about"], "",
               "| # | Bot | Elo | +- | Games | Score | Opponents | What it is |",
               "|---|---|---|---|---|---|---|---|"]
        for i, row in enumerate(rows, 1):
            opp = ", ".join(row["opponents"])
            sc = "" if row["score_pct"] is None else f"{row['score_pct']}%"
            md.append(f"| {i} | {row['bot']} | {row['elo']} | {row['ci95'] or ''} | {row['games']} | {sc} | {opp} | {row['desc']} |")
        md.append("")
    open(os.path.join(HERE, "LEADERBOARD.md"), "w").write("\n".join(md))
    json.dump(board, open(os.path.join(HERE, "leaderboard.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
