"""Figure 3 (baseline): where the A0 agent misses, by propagation distance, MR48, one panel group per model.

  -> paper/out/fig3_baseline.{pdf,png}

episodes with >= 1 genuine miss per cell, ordered by distance from the moved wall: within 1 hop (route_1hop,
area_1hop, width_1hop), 1 hop connected (opening_conn, secondary), 2 hops across the corridor (route_2hop, primary)
and remote (route_far, primary). Side panel: control FP and the share of damaging episodes whose answer was empty
(an unscoreable attempt counts as empty under ITT; an empty answer on a control is correct, so it is not drawn).
95% item-cluster bootstrap intervals (frontier.boot). A model without data yet keeps a "pending" panel.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import statistics as st
import sys
from pathlib import Path

import common as C

F = C.F
NAME = "fig3_baseline"
CELLS = (("Within\n1 hop", "1-hop", False), ("1 hop,\nconnected", "1-hop connected", False),
         ("2 hops,\ncorridor", "2-hop across corridor", True), ("Remote", "remote", True))


def data(model):
    items = C.load(model, "A0", subset=False)
    s = F.summarize(items, 1)
    # a cell the model's A0 has no items in (Sonnet ran only the 64-item arm subset: no 1-hop damaging items) is kept
    # as an empty slot (y None), so the distance axis and the primary band stay where they are
    cells = [(lab, s[g]["miss_episode_rate"], s[g]["ci95"], s[g]["n_items"], prim) if g in s else
             (lab, None, None, 0, prim) for lab, g, prim in CELLS]
    dam = [i for i in items.values() if i["role"] == "damaging"]
    prim = [i for i in dam if i["kind"] in F.BEYOND]
    empty = [st.mean(not v["pred"] for v in F.usable_reps(i)) for i in dam]
    c = s["controls"]
    side = [("Control\nFP", c["fp_episode_rate"], c["ci95"], c["n_items"]),
            ("Empty,\ndamaging", st.mean(empty), F.boot(empty), len(empty))]
    # how many primary misses are empty answers (ITT: unscoreable = empty)
    miss_eps = [v for i in prim for v in F.usable_reps(i) if i["truth"] - v["pred"]]
    n_empty_miss = sum(not v["pred"] for v in miss_eps)
    n_eps = sum(len(i["reps"]) for i in items.values())
    reps = sorted({len(i["reps"]) for i in items.values()})
    return dict(cells=cells, side=side, n_items=len(items), n_eps=n_eps, reps=reps, n_miss_eps=len(miss_eps),
                n_empty_miss=n_empty_miss, n_unscoreable=sum(not v["scoreable"] for i in items.values()
                                                             for v in i["reps"].values()))


def draw(fig, gs, model, d, letter):
    ax = fig.add_subplot(gs[0])
    axs = fig.add_subplot(gs[1], sharey=ax)
    for j, (lab, y, ci, n, prim) in enumerate(d["cells"]):
        if y is None:
            ax.text(j, 0.5, "not run", ha="center", va="center", fontsize=6.5, color=C.INK2, style="italic")
            continue
        C.dot(ax, j, y, C.MISS if prim else C.A0_COL, "o", *ci, ms=5)
        ax.annotate(C.pct_txt(y), (j, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7,
                    color=C.INK)
    ax.set_xticks(range(len(d["cells"])), [f"{lab}\nn = {n}" for lab, y, ci, n, prim in d["cells"]], fontsize=6.8)
    for j, (lab, y, ci, n) in enumerate(d["side"]):
        C.dot(axs, j, y, C.A0_COL, "o" if j == 0 else "s", *ci, ms=5)
        axs.annotate(C.pct_txt(y), (j, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7,
                     color=C.INK)
    axs.set_xticks(range(len(d["side"])), [f"{lab}\nn = {n}" for lab, y, ci, n in d["side"]], fontsize=6.8)
    for a, n in ((ax, len(d["cells"])), (axs, len(d["side"]))):
        C.frame(a)
        a.set_ylim(-0.03, 1.03)
        a.set_xlim(-0.5, n - 0.35)
        C.pct(a)
    C.plt.setp(axs.get_yticklabels(), visible=False)
    axs.tick_params(axis="y", length=0)
    ax.axvspan(1.5, 3.65, color="#F4E3E3", zorder=0, lw=0)
    ax.text(2.5, 1.0, "primary outcome", ha="center", va="top", fontsize=6.5, color=C.MISS)
    ax.set_ylabel("Damaging episodes\nwith \u2265 1 miss (ITT)")
    ax.set_title(f"{letter} {C.MODELS[model]['label']} A0, by distance", loc="left")
    axs.set_title("FP and empty answers", loc="left", fontsize=7, color=C.INK2)


def pending(fig, gs, model, letter):
    ax = fig.add_subplot(gs)
    C.frame(ax)
    ax.set_xticks([])
    ax.set_yticks([0, 0.5, 1], [])
    ax.set_ylim(-0.03, 1.03)
    ax.text(0.5, 0.5, f"{C.MODELS[model]['label']}\n(runs in progress)", transform=ax.transAxes, ha="center",
            va="center", fontsize=8, color=C.INK2, style="italic")
    ax.set_title(f"{letter} {C.MODELS[model]['label']} A0", loc="left")


def main():
    C.style()
    models = list(C.MODELS)
    have = [m for m in models if C.available(m)]
    if len(have) > 1:
        return main_rows(models, have)
    fig = C.plt.figure(figsize=(C.WIDTH, 2.5))
    ratios = []
    for m in models:
        ratios += [2.3, 0.85, 0.18] if m in have else [1.5, 0.18]
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios[:-1] + [0.001], left=0.125, right=0.99,
                          bottom=0.27, top=0.89, wspace=0.08)
    col, letters = 0, iter("abcdefgh")
    for m in models:
        if m in have:
            d = data(m)
            draw(fig, (gs[col], gs[col + 1]), m, d, f"({next(letters)})")
            print(m, [(c[0].replace("\n", " "), c[1], c[2], c[3]) for c in d["cells"]], d["side"],
                  d["n_empty_miss"], "/", d["n_miss_eps"])
            col += 3
        else:
            pending(fig, gs[col], m, f"({next(letters)})")
            col += 2
    C.save(fig, NAME, "fig_baseline.py")


def main_rows(models, have):
    """every model with data: one row per model (the side-by-side layout is too narrow for two full panel groups)"""
    fig = C.plt.figure(figsize=(C.WIDTH, 2.35 * len(models)))
    gs = fig.add_gridspec(len(models), 2, width_ratios=[2.3, 0.85], left=0.125, right=0.99, bottom=0.12, top=0.95,
                          wspace=0.08, hspace=0.75)
    letters = iter("abcdefgh")
    for r, m in enumerate(models):
        if m in have:
            d = data(m)
            draw(fig, (gs[r, 0], gs[r, 1]), m, d, f"({next(letters)})")
            print(m, [(c[0].replace("\n", " "), c[1], c[2], c[3]) for c in d["cells"]], d["side"],
                  d["n_empty_miss"], "/", d["n_miss_eps"])
        else:
            pending(fig, gs[r, :], m, f"({next(letters)})")
    C.save(fig, NAME, "fig_baseline.py")


if __name__ == "__main__":
    main()
