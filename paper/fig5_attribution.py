"""Figure 5 (why misses happen): acquisition vs post-acquisition, per arm, MR48, one row per model.

  -> paper/out/fig5_attribution.{pdf,png}

(a) One horizontal bar per arm on the 32 primary items of the 64-item subset (ITT). Bar length = missed truth flips /
truth flips over all scheduled episodes (not normalised to 100%). Segments split the missed flips by scoring.score's
automatic attribution in scores.csv (miss_attribution): not acquired under all three definitions (strict, lenient
and field), not acquired under strict and field but acquired under lenient, acquired yet missed (post-acquisition),
and no scoreable answer (ITT: every truth flip of an unscoreable episode is a miss, with no attribution). These four
are disjoint; the three definitions themselves are nested tags, not separate groups, and the combinations that occur
in the data are the first three segments.
(b) Exploratory: "pointer in hand" (trace_pointer.py): share of primary miss episodes in which a delivered tool call
had already returned the flip room's id or the id of the wall hosting its egress door (from tool results only).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json
import sys
from pathlib import Path

import common as C

F = C.F
NAME = "fig5_attribution"
SEG = (  # key, label, colour, hatch
    ("SLF", "not acquired (all 3 definitions)", "#B64342", None),
    ("S-F", "not acquired (strict, field; lenient: acquired)", "#E2A3A2", None),
    ("S--", "not acquired (strict only; lenient, field: acquired)", "#F3D3D2", None),   # Sonnet only (4 flips)
    ("post", "acquired, still missed", "#2F5F8A", "////"),
    ("none", "no scoreable answer", "#D0D0D0", "...."),
)


def tally(model, arm):
    items = C.load(model, arm)
    truth = {i: it["truth"] for i, it in C.primary(items).items()}
    seg = dict.fromkeys((k for k, *_ in SEG), 0)
    n_truth = 0
    for r in C.scores_rows(model, arm):
        if r["item_episode_id"] not in truth:
            continue
        t = truth[r["item_episode_id"]]
        n_truth += len(t)
        if r["scoreable"] != "True":
            seg["none"] += len(t)
            continue
        att = json.loads(r["miss_attribution"] or "{}")
        for m in r["missed_ids"].split() if r["missed_ids"] else []:
            a = att[m]
            key = "post" if not a["strict_acquisition"] else (
                "SLF" if a["lenient_acquisition"] and a["field_acquisition"] else
                "S-F" if a["field_acquisition"] else "S--")
            assert key != "S--" or not a["lenient_acquisition"], (arm, m, a)   # the two partial combinations seen
            seg[key] += 1
    # cross-check against frontier's ITT view of the same episodes
    n_missed = sum(len(it["truth"] - v["pred"]) for it in C.primary(items).values() for v in F.usable_reps(it))
    assert n_missed == sum(seg.values()), (arm, n_missed, seg)
    return dict(seg=seg, n_truth=n_truth, n_missed=n_missed, rate=n_missed / n_truth)


def pointer(model):
    out = {}
    for p in C.MODELS[model]["pointer"]:
        if p.exists():
            for arm, v in json.loads(p.read_text(encoding="utf-8"))["pointer_in_hand"].items():
                out[arm] = v["primary"]["pointer"]
    return out


def draw(fig, gs, model, rows, ptr, letters):
    ax, axp = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharey=None)
    arms = list(rows)
    ys = list(range(len(arms)))[::-1]
    for y, arm in zip(ys, arms):
        r = rows[arm]
        if r is None:                                  # an arm that never runs on this model
            ax.text(0.004, y, C.MODELS[model]["not_run"][arm], ha="left", va="center", fontsize=6.5, color=C.INK2,
                    style="italic")
            continue
        left = 0.0
        for key, lab, col, hatch in SEG:
            w = r["seg"][key] / r["n_truth"]
            if w:
                ax.barh(y, w, left=left, height=0.62, color=col, hatch=hatch, edgecolor="white", lw=0.6, zorder=3)
                if w >= 0.045:
                    ax.text(left + w / 2, y, str(r["seg"][key]), ha="center", va="center", fontsize=6.3, zorder=4,
                            color="white" if key in ("SLF", "post") else C.INK)
            left += w
        ax.text(left + 0.008, y, f"{C.pct_txt(r['rate'])}  ({r['n_missed']}/{r['n_truth']})", ha="left",
                va="center", fontsize=6.5, color=C.INK)
    ax.set_yticks(ys, [("A0" if a == "A0" else a) for a in arms])
    ax.set_xlim(0, max(r["rate"] for r in rows.values() if r) * 1.42)
    ax.set_xlabel("Missed flips / truth flips (primary items, ITT)")
    C.frame(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=C.GRID, lw=0.6)
    C.pct(ax, "x")
    ax.set_title(f"{letters[0]} {C.MODELS[model]['label']}: what was missing", loc="left")
    handles = [C.plt.Rectangle((0, 0), 1, 1, fc=col, hatch=hatch, ec="white", lw=0.5, label=lab)
               for key, lab, col, hatch in SEG
               if key != "S--" or any(r and r["seg"]["S--"] for r in rows.values())]   # only where it occurs
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, -0.25), ncol=2, frameon=False, fontsize=6.4,
              handlelength=1.6, handleheight=0.9, labelspacing=0.3, columnspacing=1.2, borderaxespad=0.0)
    # (b) pointer in hand
    for y, arm in zip(ys, arms):
        v = ptr.get(arm)
        if not v:
            continue
        col = C.A0_COL if arm == "A0" else C.ARM[arm][0]
        axp.barh(y, v["rate"], height=0.62, color=col, zorder=3)
        axp.text(v["rate"] + 0.02, y, f"{v['n']}/{v['of']}", ha="left", va="center", fontsize=6.5, color=C.INK)
    if not ptr:
        axp.text(0.5, 0.5, "trace analysis\nnot run yet", transform=axp.transAxes, ha="center", va="center",
                 fontsize=6.5, color=C.INK2, style="italic")
    axp.set_yticks(ys, [])
    axp.set_ylim(ax.get_ylim())
    axp.set_xlim(0, 1.18)
    axp.set_xticks([0, 0.5, 1])
    C.frame(axp)
    axp.grid(False, axis="y")
    axp.grid(True, axis="x", color=C.GRID, lw=0.6)
    C.pct(axp, "x")
    axp.set_xlabel("Miss episodes, pointer in hand")
    axp.set_title(f"{letters[1]} Pointer in hand", loc="left")


def pending_row(fig, gs, model, letter):
    ax = fig.add_subplot(gs)
    ax.axis("off")
    ax.text(0.0, 0.5, f"{letter} {C.MODELS[model]['label']}: {C.pending_note(model)}.", transform=ax.transAxes,
            ha="left", va="center", fontsize=7.5, color=C.INK2, style="italic")


def main():
    C.style()
    models = list(C.MODELS)
    have = [m for m in models if C.available(m)]
    heights = [2.75 if m in have else 0.22 for m in models]
    # each row's legend sits below its bar panel: when the last row has data, room for its legend at the bottom
    foot = 0.75 if models[-1] in have else 0.0
    fig = C.plt.figure(figsize=(C.WIDTH, sum(heights) + 0.15 + foot))
    gs = fig.add_gridspec(len(models), 2, height_ratios=heights, width_ratios=[2.5, 1], left=0.06, right=0.985,
                          bottom=0.04 + foot / (sum(heights) + 0.15 + foot), top=0.93, wspace=0.08, hspace=0.95)
    letters = iter("abcdefgh")
    for r, model in enumerate(models):
        if model in have:
            mm = C.MODELS[model]
            arms = ("A0",) + tuple(a for a in C.ARMS if a in mm["arms"] or a in mm["not_run"])
            rows = {a: (None if a in mm["not_run"] else tally(model, a)) for a in arms}
            ptr = pointer(model)
            sub = gs[r, :].subgridspec(1, 2, width_ratios=[2.5, 1], wspace=0.08)
            draw(fig, (sub[0], sub[1]), model, rows, ptr, (f"({next(letters)})", f"({next(letters)})"))
            print(model, {a: (v["seg"], v["n_missed"], v["n_truth"], round(v["rate"], 3)) for a, v in rows.items() if v},
                  {a: (v["n"], v["of"]) for a, v in ptr.items()})
        else:
            pending_row(fig, gs[r, :], model, f"({next(letters)})")
    C.save(fig, NAME, "fig_attribution.py")


if __name__ == "__main__":
    main()
