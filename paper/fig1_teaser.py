"""Figure 1 (teaser): one MR48 edit (H02) and the agent traces on it, at the paper's page size.

  python paper/fig1_teaser.py      (writes paper/out/fig1_teaser.pdf and paper/out/fig1_teaser.png)

Every shape, colour, line width, dash pattern, line cap and join, text position, font and size is fixed below; the page
size is 402.48 x 187.13 pt (300 dpi PNG 1677 x 779 px). Coordinates are PDF points from the lower-left corner of the
page. Panel (b) holds one box per condition on this edit, and each badge carries the whole-study miss rate over the 32
beyond-one-hop items (Qwen / Sonnet), read from compare_{qwen,sonnet}.json (paper/out/, else results/summary/) and
printed as Table 4 prints it (two decimals). The box texts follow the H02 bank records, the H02 A0 / I1 / I2 traces of
both models, the I1 / I2 candidate lists and fp_gate.json (I2 control FP, ITT, is 0 on both models). Panel (b) is laid
out by draw_panel_b(), which wraps each box text to the box width and asserts that no text runs past its box or into
its badge.
"""
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

HERE = Path(__file__).resolve().parent
W, H = 402.48, 187.126875                       # page size in points (unchanged)
CAP = {0: "butt", 1: "round", 2: "projecting"}
JOIN = {0: "miter", 1: "round", 2: "bevel"}

# (op, stroke, fill, line width, dash [on, off] or None, cap, join, stroke alpha, segments); op: S stroke, f fill,
# B fill + stroke. Panel (a), drawn in the original's order.
PATHS = [
    ('B', '#B64342', '#FBEAEA', 1.4, None, 0, 0, 1.0, [('m', 15.419, 43.012), ('l', 74.8, 43.012), ('l', 74.8, 91.739), ('l', 15.419, 91.739), ('h',)]),
    ('B', '#BDBDBD', '#F7F7F7', 0.7, None, 0, 0, 1.0, [('m', 77.266, 43.012), ('l', 132.332, 43.012), ('l', 132.332, 91.739), ('l', 77.266, 91.739), ('h',)]),
    ('B', '#BDBDBD', '#F7F7F7', 0.7, None, 0, 0, 1.0, [('m', 134.798, 43.012), ('l', 197.261, 43.012), ('l', 197.261, 91.739), ('l', 134.798, 91.739), ('h',)]),
    ('B', '#BDBDBD', '#F7F7F7', 0.7, None, 0, 0, 1.0, [('m', 15.419, 115.222), ('l', 79.937, 115.222), ('l', 79.937, 163.216), ('l', 15.419, 163.216), ('h',)]),
    ('B', '#BDBDBD', '#F7F7F7', 0.7, None, 0, 0, 1.0, [('m', 82.403, 115.222), ('l', 136.853, 115.222), ('l', 136.853, 163.216), ('l', 82.403, 163.216), ('h',)]),
    ('B', '#BDBDBD', '#F7F7F7', 0.7, None, 0, 0, 1.0, [('m', 139.318, 115.222), ('l', 197.261, 115.222), ('l', 197.261, 163.216), ('l', 139.318, 163.216), ('h',)]),
    ('B', '#9BB7D4', '#EEF4FA', 0.8, None, 0, 0, 1.0, [('m', 15.419, 93.5), ('l', 197.261, 93.5), ('l', 197.261, 113.461), ('l', 15.419, 113.461), ('h',)]),
    ('S', '#7B9EB8', '#FFFFFF', 0.85, [0.85, 1.4025], 0, 1, 1.0, [('m', 15.419, 103.481), ('l', 197.261, 103.481)]),
    ('S', '#3A3A3A', '#FFFFFF', 1.9, None, 2, 1, 1.0, [('m', 12.337, 92.62), ('l', 200.343, 92.62)]),
    ('S', '#D97706', '#FFFFFF', 1.5, [5.55, 2.4], 0, 1, 0.85, [('m', 12.337, 114.342), ('l', 200.343, 114.342)]),
    ('S', '#B64342', '#FFFFFF', 1.0, [3.7, 1.6], 0, 1, 1.0, [('m', 15.419, 107.443), ('l', 197.261, 107.443)]),
    ('S', '#D97706', '#FFFFFF', 2.1, None, 2, 1, 1.0, [('m', 12.337, 121.24), ('l', 200.343, 121.24)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 39.254, 92.62), ('l', 59.801, 92.62)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 101.101, 92.62), ('l', 119.593, 92.62)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 154.112, 92.62), ('l', 172.605, 92.62)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 49.116, 114.342), ('l', 69.663, 114.342)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 98.018, 114.342), ('l', 118.566, 114.342)]),
    ('S', '#FFFFFF', '#FFFFFF', 2.8, None, 2, 1, 1.0, [('m', 156.989, 114.342), ('l', 175.276, 114.342)]),
    ('S', '#D97706', '#555555', 1.3, None, 1, 1, 1.0, [('m', 106.854, 115.903), ('c', 106.854, 117.162, 106.854, 117.936, 106.854, 118.227)]),
    ('B', '#D97706', '#D97706', 1.3, None, 1, 1, 1.0, [('m', 105.354, 115.227), ('l', 106.854, 118.227), ('l', 108.354, 115.227), ('h',)]),
    ('S', '#B64342', '#FFFFFF', 1.7, None, 2, 1, 1.0, [('m', 39.254, 92.62), ('l', 59.801, 92.62)]),
    ('S', '#666666', '#FFFFFF', 1.1, None, 2, 1, 1.0, [('m', 101.101, 92.62), ('l', 119.593, 92.62)]),
    ('S', '#666666', '#FFFFFF', 1.1, None, 2, 1, 1.0, [('m', 154.112, 92.62), ('l', 172.605, 92.62)]),
    ('S', '#666666', '#FFFFFF', 1.1, None, 2, 1, 1.0, [('m', 49.116, 114.342), ('l', 69.663, 114.342)]),
    ('S', '#666666', '#FFFFFF', 1.1, None, 2, 1, 1.0, [('m', 98.018, 114.342), ('l', 118.566, 114.342)]),
    ('S', '#666666', '#FFFFFF', 1.1, None, 2, 1, 1.0, [('m', 156.989, 114.342), ('l', 175.276, 114.342)]),
    ('S', '#B64342', '#FFFFFF', 1.6, None, 2, 1, 1.0, [('m', 49.527, 92.62), ('l', 49.527, 107.443), ('l', 196.234, 107.443)]),
    ('B', '#D97706', '#FFFFFF', 0.7, None, 0, 0, 1.0, [('m', 60.498, 123.591), ('l', 155.264, 123.591), ('c', 155.947, 123.591, 156.288, 123.933, 156.288, 124.615), ('l', 156.288, 131.015), ('c', 156.288, 131.698, 155.947, 132.039, 155.264, 132.039), ('l', 60.498, 132.039), ('c', 59.816, 132.039, 59.474, 131.698, 59.474, 131.015), ('l', 59.474, 124.615), ('c', 59.474, 123.933, 59.816, 123.591, 60.498, 123.591), ('h',)]),
    ('B', '#B64342', '#B64342', 1.0, None, 0, 1, 1.0, [('m', 49.527, 90.62), ('c', 50.058, 90.62, 50.566, 90.83, 50.941, 91.205), ('c', 51.316, 91.581, 51.527, 92.089, 51.527, 92.62), ('c', 51.527, 93.15, 51.316, 93.659, 50.941, 94.034), ('c', 50.566, 94.409, 50.058, 94.62, 49.527, 94.62), ('c', 48.997, 94.62, 48.488, 94.409, 48.113, 94.034), ('c', 47.738, 93.659, 47.527, 93.15, 47.527, 92.62), ('c', 47.527, 92.089, 47.738, 91.581, 48.113, 91.205), ('c', 48.488, 90.83, 48.997, 90.62, 49.527, 90.62), ('h',)]),
    ('B', '#B64342', '#B64342', 1.0, None, 0, 1, 1.0, [('m', 199.711, 107.443), ('l', 194.812, 109.893), ('l', 194.812, 104.994), ('h',)]),
    ('S', '#B64342', '#FFFFFF', 0.95, None, 1, 1, 1.0, [('m', 104.986, 32.677), ('c', 91.976, 54.925, 85.408, 78.826, 85.282, 104.38)]),
    ('B', '#B64342', '#B64342', 0.95, None, 1, 1, 1.0, [('m', 84.054, 101.894), ('l', 85.282, 104.38), ('l', 86.534, 101.907), ('h',)]),
    ('B', '#B64342', '#FFF7F7', 0.75, None, 0, 0, 1.0, [('m', 65.983, 12.969), ('l', 157.998, 12.969), ('c', 158.908, 12.969, 159.362, 13.424, 159.362, 14.333), ('l', 159.362, 29.215), ('c', 159.362, 30.125, 158.908, 30.579, 157.998, 30.579), ('l', 65.983, 30.579), ('c', 65.073, 30.579, 64.619, 30.125, 64.619, 29.215), ('l', 64.619, 14.333), ('c', 64.619, 13.424, 65.073, 12.969, 65.983, 12.969), ('h',)]),
]

# (x, y, bold, size, colour, text, align): x is the left end of the baseline in the original PDF; a centred label
# is drawn centred on the same point (x + its unhinted width / 2), as the original laid it out
TEXTS = [
    (198.91, 109.45, True, 5.9, '#B64342', 'Exit', 'left'),
    (198.91, 102.37, True, 5.9, '#B64342', 'anchor', 'left'),
    (7.2, 174.38, True, 7.3, '#1E1E1E', '(a) Real MR48 edit (H02): 2-hop corridor flip', 'left'),
    (37.71, 68.0, True, 7.0, '#B64342', 'S37', 'center'),
    (28.21, 59.6, True, 7.0, '#B64342', '(flipped)', 'center'),
    (98.6, 65.69, False, 6.5, '#555555', 'S49', 'center'),
    (159.83, 65.69, False, 6.5, '#555555', 'S21', 'center'),
    (41.47, 141.2, False, 6.5, '#555555', 'S22', 'center'),
    (103.42, 141.2, False, 6.5, '#555555', 'S26', 'center'),
    (162.09, 141.2, False, 6.5, '#555555', 'S56', 'center'),
    (108.12, 96.27, True, 6.3, '#2B5B84', 'Corridor S50', 'center'),
    (148.93, 84.54, False, 5.8, '#555555', 'W33 (unmoved)', 'right'),
    (60.5, 126.15, True, 6.4, '#D97706', 'Edit: move W49 (+0.20 m)', 'center'),
    (42.76, 82.85, True, 6.1, '#B64342', 'D15', 'center'),
    (78.26, 23.88, True, 6.2, '#B64342', 'Centreline +0.10 m', 'center'),
    (65.98, 16.44, True, 6.2, '#B64342', '(7.93 m → 8.03 m > 8.0 m)', 'center'),
]

OUT = Path(os.environ.get("BIMFORESIGHT_PAPER_OUT") or HERE / "out")   # make_all.py --out

# panel (b): one box per condition, top to bottom. (title, title colour, box edge, box fill, badge colour, badge, body)
# badge "MISS {arm}" = the arm's ITT miss rate over the 32 beyond-one-hop items, Qwen / Sonnet (compare_*.json)
PANEL_B_TITLE = "(b) What each condition gives the agent"
PANEL_B_TITLE_X = 234.5                          # 2.4 pt left of the old title so the longer title fits the page
PANEL_B = [
    ("A0 (REL-Query)", "#B64342", "#B64342", "#FFF8F8", "#B64342", "MISS A0",
     "Usually gets W33's ID but stops before its doors."),
    ("I1 (2-hop struct. list)", "#42949E", "#42949E", "#F4FAFB", "#42949E", "MISS I1",
     "Lists 146 checks within two hops, incl. S37's route check; the agent often skips it."),
    ("I2 (rule dependencies)", "#3D8B3D", "#3D8B3D", "#F3FAF3", "#3D8B3D", "MISS I2",
     "Lists checks its compiled rules reach, incl. S37's route check; the agent queries S37 and D15."),
    ("Control (H02_ctrl_route_2hop)", "#555555", "#767676", "#F7F7F7", "#767676", "0 FP",
     "W39 +0.20 m: 7.97 m \u2264 8.0 m, nothing flips."),
]
LEGEND = "Badges: miss rate over all 32 beyond-one-hop items, Qwen / Sonnet."
BOX_X0, BOX_X1, BOX_TOP, BOX_BOTTOM, BOX_GAP = 238.56, 393.6, 168.44, 11.6, 2.7
TEXT_X, TITLE_DY, BODY_DY, LINE_DY = 245.26, 10.96, 20.75, 9.13     # offsets below the box top, as in the original
TITLE_SIZE, BODY_SIZE, LEGEND_SIZE = 6.4, 5.9, 5.5
BODY_PAD = 7.0                                   # last body baseline to the box bottom, before the shared spare height
BADGE_TEXT_RIGHT, BADGE_PAD, BADGE_SIZE = 386.91, 1.02, 5.7


def path_patch(op, stroke, fill, lw, dash, cap, join, alpha, segs):
    verts, codes = [], []
    for s in segs:
        if s[0] == "m":
            verts.append(s[1:3]); codes.append(MPath.MOVETO)
        elif s[0] == "l":
            verts.append(s[1:3]); codes.append(MPath.LINETO)
        elif s[0] == "c":
            verts += [s[1:3], s[3:5], s[5:7]]; codes += [MPath.CURVE4] * 3
        elif s[0] == "h":
            verts.append(verts[0]); codes.append(MPath.CLOSEPOLY)
    stroked, filled = op in ("S", "B"), op in ("f", "B")
    return PathPatch(MPath(verts, codes), facecolor=fill if filled else "none",
                     edgecolor=stroke if stroked and alpha > 0 else "none", lw=lw if stroked else 0,
                     linestyle=(0, dash) if dash else "solid", capstyle=CAP[cap], joinstyle=JOIN[join],
                     alpha=None, zorder=1)


def pdf_width(s, size, bold):
    """advance width in points from the font metrics (unhinted, as the PDF backend lays text out)"""
    prop = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
    return TextToPath().get_text_width_height_descent(s, prop, ismath=False)[0]


def badge(ax, y, color, s):
    """-> the badge box's left edge (points)"""
    ax.text(BADGE_TEXT_RIGHT, y, s, fontsize=BADGE_SIZE, fontweight="bold", color="white", ha="right",
            va="baseline", bbox=dict(boxstyle=f"round,pad={BADGE_PAD / BADGE_SIZE}", facecolor=color,
                                     edgecolor="none"))
    return BADGE_TEXT_RIGHT - pdf_width(s, BADGE_SIZE, True) - BADGE_PAD


def miss_badges():
    """{"MISS A0": "MISS 53% / 73%", ...}: the ITT miss rate over the 32 primary items, two decimals as in Table 4"""
    rates = {}
    for model in ("qwen", "sonnet"):
        src = OUT / f"compare_{model}.json"
        src = src if src.exists() else HERE.parent / "results" / "summary" / f"compare_{model}.json"
        c = json.loads(src.read_text(encoding="utf-8"))["contrasts"]
        assert c["I2 vs A0"]["n_items"] == 32, c["I2 vs A0"]["n_items"]
        rates[model] = {"A0": c["I2 vs A0"]["ref"], "I1": c["I1 vs A0"]["arm"], "I2": c["I2 vs A0"]["arm"]}
    pct = lambda v: f"{round(float(f'{v:.2f}') * 100)}%"  # noqa: E731  (0.525 -> 0.53 -> 53%, 0.125 -> 0.12 -> 12%)
    return {f"MISS {a}": f"MISS {pct(rates['qwen'][a])} / {pct(rates['sonnet'][a])}" for a in ("A0", "I1", "I2")}


def wrap(s, size, width):
    lines, cur = [], ""
    for w in s.split():
        t = f"{cur} {w}".strip()
        if cur and pdf_width(t, size, False) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + [cur]


def draw_panel_b(ax):
    ax.text(PANEL_B_TITLE_X, 174.38, PANEL_B_TITLE, fontsize=7.3, fontweight="bold", color="#1E1E1E", ha="left",
            va="baseline")
    assert PANEL_B_TITLE_X + pdf_width(PANEL_B_TITLE, 7.3, True) < W - 2, "panel (b) title runs off the page"
    assert PANEL_B_TITLE_X > 7.2 + pdf_width("(a) Real MR48 edit (H02): 2-hop corridor flip", 7.3, True) + 8
    badges = miss_badges()
    body_w = BOX_X1 - 4.3 - TEXT_X                   # 4.3 pt right margin, as wide as the original's text column
    wrapped = [wrap(body, BODY_SIZE, body_w) for *_, body in PANEL_B]
    for (*_, body), lines in zip(PANEL_B, wrapped):
        assert len(lines) <= 2, ("body needs more than two lines", body, lines)
    # each box fits its own text (title, body lines, bottom padding); the spare height is shared equally
    need = [BODY_DY + (len(lines) - 1) * LINE_DY + BODY_PAD for lines in wrapped]
    spare = (BOX_TOP - BOX_BOTTOM - (len(PANEL_B) - 1) * BOX_GAP - sum(need)) / len(PANEL_B)
    assert spare >= 0, ("panel (b) boxes do not fit", spare)
    top = BOX_TOP
    for (title, tcol, edge, fill, bcol, badge_key, body), lines, nd in zip(PANEL_B, wrapped, need):
        h = nd + spare
        ax.add_patch(FancyBboxPatch((BOX_X0, top - h), BOX_X1 - BOX_X0, h, boxstyle="round,pad=0,rounding_size=3.35",
                                    facecolor=fill, edgecolor=edge, lw=0.95, zorder=1))
        ax.text(TEXT_X, top - TITLE_DY, title, fontsize=TITLE_SIZE, fontweight="bold", color=tcol, ha="left",
                va="baseline")
        left = badge(ax, top - TITLE_DY + 0.18, bcol, badges.get(badge_key, badge_key))
        assert TEXT_X + pdf_width(title, TITLE_SIZE, True) < left - 4, ("title runs into its badge", title)
        for j, line in enumerate(lines):
            y = top - BODY_DY - j * LINE_DY
            assert y - 0.24 * BODY_SIZE > top - h + 1.5, ("body runs below its box", body)
            assert TEXT_X + pdf_width(line, BODY_SIZE, False) < BOX_X1 - 2, ("body runs past its box", line)
            ax.text(TEXT_X, y, line, fontsize=BODY_SIZE, color="#1E1E1E", ha="left", va="baseline")
        top -= h + BOX_GAP
    ax.text(BOX_X1, 3.9, LEGEND, fontsize=LEGEND_SIZE, color="#555555", ha="right", va="baseline")
    assert 3.9 + 0.76 * LEGEND_SIZE < BOX_BOTTOM - 1, "legend touches the last box"
    assert BOX_X1 - pdf_width(LEGEND, LEGEND_SIZE, False) > 0, "legend runs off the page"


def main():
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "lines.scale_dashes": False,
                                "patch.antialiased": True})
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=300)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    for p in PATHS:
        ax.add_patch(path_patch(*p))
    for x, y, bold, size, color, s, align in TEXTS:
        if align != "left":
            x += pdf_width(s, size, bold) / (2 if align == "center" else 1)
        ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=color, ha=align,
                va="baseline")
    draw_panel_b(ax)
    meta = {"Creator": "paper/fig1_teaser.py"}
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "fig1_teaser.pdf", metadata=dict(meta, CreationDate=None, ModDate=None))
    fig.savefig(OUT / "fig1_teaser.png", dpi=300, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    main()
