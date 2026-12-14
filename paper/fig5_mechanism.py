"""Optional half-width figure: why I2 works and I1 does not (exploratory, from tool-call arguments only).

  -> paper/out/fig_i12_mechanism.{pdf,png}

Both candidate lists contain every truth flip (trace_i12_<model>.json, list_quality recall), yet only I2 makes the
agent look at the flip room: share of route_2hop (episode, truth flip) pairs in which some tool call's arguments
name the flip room (trace_breadth_<model>.json; one flip per route_2hop episode, so this is an episode share).
One stacked panel per model with data (Qwen first); a model without its trace files is skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import sys
from pathlib import Path

import common as C

NAME = "fig_i12_mechanism"
CELL = "route_2hop"


def load(model):
    br = json.loads(C.MODELS[model]["breadth"].read_text(encoding="utf-8"))["arms"]
    lq = json.loads(C.summary(f"trace_i12_{model}.json").read_text(encoding="utf-8"))["list_quality"]
    return br, lq


def panel(ax, model, br, lq, letter):
    arms = [a for a in ("A0", "I1", "I2") if a in br]
    ys = list(range(len(arms)))[::-1]
    for y, a in zip(ys, arms):
        v = br[a][CELL]["flip_room_named"]
        col = C.A0_COL if a == "A0" else C.ARM[a][0]
        ax.barh(y, v["share"], height=0.6, color=col, zorder=3)
        ax.text(v["share"] + 0.02, y, f"{C.pct_txt(v['share'])}  ({v['n']}/{v['of']})", va="center", ha="left", fontsize=6.5,
                color=C.INK)
    ax.set_yticks(ys, arms)
    ax.set_xlim(0, 1.25)
    ax.set_xticks([0, 0.5, 1])
    C.frame(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=C.GRID, lw=0.6)
    C.pct(ax, "x")
    ax.set_xlabel("route_2hop episodes that query the flip room", fontsize=7)
    rec = {a: lq[a]["primary"]["recall"] for a in ("I1", "I2") if a in lq}
    ax.set_title((f"{letter} {C.MODELS[model]['label']}\n" if letter else "")
                 + "Lists cover every flip (recall " + ", ".join(f"{a} {r:.2f}" for a, r in rec.items()) + ")",
                 loc="left", fontsize=7, color=C.INK2)
    return arms, rec


def main():
    C.style()
    # one stacked half-width panel per model with data and trace files (Qwen first, as before)
    models = [m for m in C.MODELS if C.available(m) and C.MODELS[m]["breadth"].exists()
              and C.summary(f"trace_i12_{m}.json").exists()]
    one = len(models) == 1
    fig, axes = C.plt.subplots(len(models), 1, figsize=(C.HALF, 1.55 if one else 1.6 * len(models) + 0.1),
                               squeeze=False)
    if one:
        fig.subplots_adjust(left=0.14, right=0.97, bottom=0.27, top=0.83)
    else:
        fig.subplots_adjust(left=0.14, right=0.97, bottom=0.12, top=0.9, hspace=1.15)
    letters = iter("abcdefgh")
    for ax, model in zip(axes[:, 0], models):
        br, lq = load(model)
        arms, rec = panel(ax, model, br, lq, None if one else f"({next(letters)})")
        print(model, {a: br[a][CELL]["flip_room_named"] for a in arms}, rec,
              {a: lq[a]["primary"]["size_mean"] for a in ("I1", "I2") if a in lq})
    C.save(fig, NAME, "fig_i12_mechanism.py")


if __name__ == "__main__":
    main()
