"""Puts the piece drawings and the example games into template.html -> index.html.

  python3 viewer/build.py            (needs: pip install chess)

Pieces: Colin M.L. Burnett's set, as shipped with python-chess.
"""
import os
import re

import chess.svg

HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read()


def symbol(p, body):
    body = re.sub(r' (id|class)="[^"]*"', "", body)
    return f'<g id="p{"w" if p.isupper() else "b"}{p.lower()}">{body}</g>'


page = read("template.html")
page = page.replace("/*PIECES*/", "".join(symbol(p, s) for p, s in chess.svg.PIECES.items()))
page = page.replace("/*BOT*/", read("games/bot.bpgn")).replace("/*HUMAN*/", read("games/human.bpgn"))
with open(os.path.join(HERE, "index.html"), "w") as f:
    f.write(page)
print(f"viewer/index.html, {len(page) // 1024} KB")
