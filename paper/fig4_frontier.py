"""Figure 4 (main result): interventions against the equal-token re-sampling frontier, MR48, one row per model.

  -> paper/out/fig4_main_frontier.{pdf,png}

(a) primary outcome (ITT share of beyond-1-hop damaging episodes with >= 1 genuine miss) against mean tokens per
episode (log); A1 = union of k A0 re-samples, k = 1..5, averaged over all C(5, k) subsets (frontier.py); one point per
arm with 95% item-cluster bootstrap intervals both ways; filled = supported vs A0 after Holm (compare_<model>.json).
(b) control false positives of every arm and of the A1 union at each k.
A model without data yet (Sonnet) keeps a slim "pending" row; rerun when compare_sonnet.json exists.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sys
from pathlib import Path

from matplotlib.lines import Line2D

import common as C

NAME = "fig4_main_frontier"
GATE = 0.05   # over-reporting gate
LABEL_OFF = {  # (dx, dy) in points for the direct labels of panel (a)
    "P1": (14, 10), "P2": (-16, -9), "P4": (12, 9), "M2": (10, 9), "I1": (-17, 5), "I2": (-14, -8)}
# per-model overrides. Sonnet: P2 sits up and right of I1, so P2 is labelled to its right and I1 to its left (the
# panel (a) offsets put each label beside the other marker); M2's label goes below right, off the dashed A1 line.
LABEL_OFF_MODEL = {"sonnet": {"P2": (18, 5), "I1": (-18, -5), "M2": (14, -10)}}


def draw_row(fig, gs_row, model, pts, front, letters):
    ax = fig.add_subplot(gs_row[0])
    axb = fig.add_subplot(gs_row[1])
    xs = [v for p in pts.values() for v in p["tok_ci"]] + [f["xhi"] for f in front] + [f["xlo"] for f in front]
    lo, hi = min(xs) / 1.12, max(xs) * 1.12
    for a in (ax, axb):
        C.frame(a)
        C.log_tokens(a, lo, hi)
        a.grid(True, axis="x", which="major", color=C.GRID, lw=0.6)
        C.pct(a)
    ax.set_xlabel("Mean tokens per episode (log)")
    axb.set_xlabel("Tokens per episode (log)")
    axb.xaxis.set_major_locator(C.LogLocator(base=10, subs=(2, 5)))
    a0 = pts["A0"]
    # (a) primary outcome
    ax.axhline(a0["miss"], color=C.A0_COL, ls=(0, (1.5, 2)), lw=0.8, zorder=2)
    ax.plot([f["x"] for f in front], [f["y"] for f in front], ls=(0, (4, 2)), color=C.A1_COL, lw=1.2, zorder=3)
    for f in front:
        C.dot(ax, f["x"], f["y"], C.A1_COL, "o", *f["ci"], ms=3.2, z=4)
        if f["k"] > 1:
            ax.annotate(f"k={f['k']}", (f["x"], f["y"]), xytext=(4, 3), textcoords="offset points", fontsize=6.5,
                        color=C.INK2, ha="left", va="bottom")
    ax.plot([a0["tokens"]], [a0["miss"]], "o", ms=5.2, mfc=C.A0_COL, mec=C.INK, mew=1.1, zorder=6)
    ax.annotate("A0", (a0["tokens"], a0["miss"]), xytext=(-13, 15), textcoords="offset points",
                fontsize=7, color=C.INK2, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color="#9A9A9A", lw=0.5, shrinkA=0, shrinkB=3))
    for arm in MODELS_ARMS(model):
        p = pts[arm]
        col, mk = C.ARM[arm]
        C.dot(ax, p["tokens"], p["miss"], col, mk, *p["miss_ci"], *p["tok_ci"], hollow=not p["supported"], ms=4.8, z=5)
        ax.annotate(arm, (p["tokens"], p["miss"]), xytext=LABEL_OFF_MODEL.get(model, {}).get(arm, LABEL_OFF[arm]), textcoords="offset points", fontsize=7,
                    color=C.INK, ha="center", va="center", fontweight="bold" if p["supported"] else "normal",
                    arrowprops=dict(arrowstyle="-", color="#9A9A9A", lw=0.5, shrinkA=0, shrinkB=3))
    top = max(max(p["miss_ci"][1] for p in pts.values()), max(f["ci"][1] for f in front))
    ax.set_ylim(0, min(1.0, top + 0.08))
    ax.set_ylabel("Beyond-1-hop episodes\nwith \u2265 1 miss (ITT)")
    ax.set_title(f"{letters[0]} {C.MODELS[model]['label']}: primary outcome (n = {a0['n_primary']} items)",
                 loc="left")
    handles = [Line2D([], [], color=C.A1_COL, ls=(0, (4, 2)), marker="o", ms=3.2, lw=1.2,
                      label="A1: union of k A0 runs"),
               Line2D([], [], color=C.A0_COL, ls=(0, (1.5, 2)), lw=0.8, marker="o", ms=5.2, mfc=C.A0_COL, mec=C.INK,
                      mew=1.1, label="A0 (reference) and its level"),
               Line2D([], [], color=C.INK2, marker="s", ls="none", ms=4.3, label="arm, Holm-supported vs A0"),
               Line2D([], [], color=C.INK2, marker="s", ls="none", ms=4.3, mfc="white", label="arm, not supported")]
    if letters[0] == "(a)":     # the key is the same for every model: only the first row carries it
        ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6.5, handlelength=2.2,
                  handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
    for j, (arm, why) in enumerate(C.MODELS[model]["not_run"].items()):
        ax.text(0.985, 0.03 + 0.07 * j, f"{arm}: {why}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=6.5, color=C.INK2, style="italic")
    # (b) control false positives
    axb.plot([f["x"] for f in front], [f["fp"] for f in front], ls=(0, (4, 2)), color=C.A1_COL, lw=1.0, zorder=3)
    for f in front:
        C.dot(axb, f["x"], f["fp"], C.A1_COL, "o", *f["fp_ci"], ms=3.0, z=4)
    for arm in ("A0",) + MODELS_ARMS(model):
        p = pts[arm]
        col, mk = (C.A0_COL, "o") if arm == "A0" else C.ARM[arm]
        C.dot(axb, p["tokens"], p["fp"], col, mk, *p["fp_ci"], ms=4.2, z=5)
    fptop = max([p["fp_ci"][1] for p in pts.values()] + [f["fp_ci"][1] for f in front])
    axb.set_ylim(-0.01, max(0.12, fptop + 0.05))
    # the over-reporting gate: a thin line at 5%, keyed in the empty upper-left corner (a label on the
    # line would cross the arms' FP intervals)
    axb.axhline(GATE, color=C.MISS, lw=0.6, zorder=2)
    axb.legend(handles=[Line2D([], [], color=C.MISS, lw=0.6, label="gate (5%)")], loc="upper left", frameon=False,
               fontsize=6, handlelength=1.6, handletextpad=0.4, borderaxespad=0.3)
    axb.set_ylabel("Control episodes\nwith \u2265 1 FP")
    axb.set_title(f"{letters[1]} Control FP ({a0['n_ctl']} items)", loc="left")
    if fptop == 0:
        axb.text(0.5, 0.68, "0 in every arm\nand every A1 k", transform=axb.transAxes, ha="center", va="center",
                 fontsize=6.5, color=C.INK2)
    return ax, axb


def MODELS_ARMS(model):
    return tuple(a for a in C.ARMS if a in C.MODELS[model]["arms"])


def pending_row(fig, gs_row, model, letter):
    ax = fig.add_subplot(gs_row)
    ax.axis("off")
    ax.text(0.0, 0.5, f"{letter} {C.MODELS[model]['label']}: {C.pending_note(model)}.", transform=ax.transAxes, ha="left",
            va="center", fontsize=7.5, color=C.INK2, style="italic")


def main():
    C.style()
    models = list(C.MODELS)
    have = [m for m in models if C.available(m)]
    heights = [2.45 if m in have else 0.22 for m in models]
    fig = C.plt.figure(figsize=(C.WIDTH, sum(heights) + 0.15))
    gs = fig.add_gridspec(len(models), 2, height_ratios=heights, width_ratios=[2.35, 1], left=0.115, right=0.985,
                          bottom=0.04 if len(have) == 1 else 0.07, top=0.93, wspace=0.38, hspace=0.62)
    letters = iter("abcdefgh")
    for r, model in enumerate(models):
        if model in have:
            pts, a0_items, cmp = C.points(model)
            front = C.frontier(a0_items)
            draw_row(fig, gs[r, :].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.38), model, pts, front,
                     (f"({next(letters)})", f"({next(letters)})"))
            print(model, {a: (round(p["tokens"]), round(p["miss"], 3), p.get("supported")) for a, p in pts.items()})
        else:
            pending_row(fig, gs[r, :], model, f"({next(letters)})")
    C.save(fig, NAME, "fig_main_frontier.py")


if __name__ == "__main__":
    main()
