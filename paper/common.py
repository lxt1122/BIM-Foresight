"""Shared data access and style of the paper figures and tables (CPU only, no model calls).

Every number comes from results/ (per-episode scores) and the summary JSONs; nothing is typed by hand.
  - per-episode outcomes: results/<suite>/<model>/<arm>/scores.csv through stats.frontier.load (ITT, the primary
    policy: an unscoreable attempt is an empty answer, its tokens count);
  - significance: compare_<model>.json (Holm family, support flags, matched budget) is the source of truth; every arm
    point is recomputed here and asserted equal to it;
  - x-axis tokens: Qwen = scores.csv tokens_total (all requests and roles, prompt + completion incl. cached prompt
    tokens); Sonnet = token_axes.csv main_loop_total (the main-loop model only).
"""
import csv
import json
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from bimforesight.stats import frontier as F  # noqa: E402

DATA = ROOT / "data"
BANKS = f"{DATA / 'mr48' / 'bank'},{DATA / 'hx' / 'bank'}"
ITEMS_JSON = DATA / "items" / "mr48_subset64.json"   # the 64-item intervention subset
OUT = Path(os.environ.get("BIMFORESIGHT_PAPER_OUT") or HERE / "out")   # make_all.py --out
WIDTH, HALF = 5.5, 2.7
RESULTS = ROOT / "results"


def run_dir(name):
    """results folder of a run"""
    return RESULTS / name


def summary(name):
    """a summary JSON: the one make_all.py regenerated in OUT, else the shipped results/summary/ copy"""
    p = OUT / name
    return p if p.exists() else RESULTS / "summary" / name


def trace_index(trace_dir):
    """{episode_id: trace path} under a traces folder (infrastructure archives and voided attempts skipped)"""
    return {p.stem: p for p in Path(trace_dir).rglob("*.json")
            if not ({"infra_failed", "quota_held"} & set(p.parts)) and p.stem.count("__") >= 2}


# ----------------------------------------------------------------------------- style
INK, INK2, GRID = "#191919", "#5A5A5A", "#E3E3E3"
A0_COL, A1_COL, MISS, OVER = "#767676", "#272727", "#B64342", "#B5B5B5"
STYLE1 = dict(name="agent-benchmark", family="sans-serif", font=["Arial", "Helvetica", "DejaVu Sans"], grid="major",
              panel_bg="white", legend="none", direct_labels=True, sig="star", ms=4.5, frontier_label="along",
              letters="plain")


def style():
    """rc at final print size: sans serif, 7-9 pt text, thin lines"""
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11,
        "text.color": "#191919", "axes.labelcolor": "#191919", "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8,
        "axes.titlesize": 11.5, "axes.titleweight": "semibold", "axes.titlecolor": "#191919",
        "axes.titlelocation": "left", "axes.titlepad": 8, "xtick.color": "#666666", "ytick.color": "#666666",
        "xtick.labelcolor": "#666666", "ytick.labelcolor": "#191919", "xtick.labelsize": 10, "ytick.labelsize": 10.5,
        "legend.frameon": False, "legend.fontsize": 10, "svg.fonttype": "none", "svg.hashsalt": "probe-h",
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})
    s = STYLE1
    matplotlib.rcParams.update({
        "font.family": s["family"], f"font.{s['family']}": s["font"], "mathtext.fontset": "dejavusans",
        "font.size": 8, "axes.titlesize": 8, "axes.titleweight": "normal",
        "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.linewidth": 0.8, "axes.edgecolor": "#8C8C8C",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.titlepad": 4, "axes.labelpad": 3, "lines.linewidth": 1.3, "savefig.dpi": 300, "pdf.fonttype": 42,
        "svg.fonttype": "none"})
    return s


def frame(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_facecolor("white")
    ax.grid(True, axis="y", which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def letter(ax, txt, s=None, title=""):
    ax.set_title(f"{txt} {title}".strip(), loc="left")


def pct(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1.0, decimals=0))


def dot(ax, x, y, color, marker="o", lo=None, hi=None, xlo=None, xhi=None, hollow=False, ms=4.5, edge=None, z=4):
    """a point with 95% whiskers (vertical, optionally horizontal); hollow = white face"""
    if lo is not None:
        ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=0.9, capsize=1.8,
                    capthick=0.9, zorder=z - 1)
    if xlo is not None:
        ax.errorbar([x], [y], xerr=[[x - xlo], [xhi - x]], fmt="none", ecolor=color, elinewidth=0.9, capsize=1.8,
                    capthick=0.9, zorder=z - 1)
    ax.plot([x], [y], marker, ms=ms, mfc="white" if hollow else color, mec=edge or color,
            mew=1.0 if hollow else 0.6, zorder=z)


ARMS = ("P1", "P2", "P4", "M2", "I1", "I2")
MODELS = {
    "qwen": dict(label="Qwen3.8-27B", compare=summary("compare_qwen.json"),
                 a0=("mr48/qwen/a0", "hx/qwen/a0"),
                 arms={"P1": "mr48/qwen/p1_p2", "P2": "mr48/qwen/p1_p2", "P4": "mr48/qwen/p4_m2", "M2": "mr48/qwen/p4_m2",
                       "I1": "mr48/qwen/i1_i2", "I2": "mr48/qwen/i1_i2"},
                 pointer=(summary("trace_pointer_qwen.json"), summary("trace_pointer_qwen_i12.json")),
                 breadth=summary("trace_breadth_qwen.json"), i2_compile_tokens=167161,
                 tokens="scores", not_run={}),
    # P1 does not run on Sonnet: the API's reasoning-extraction safeguard refused the P1 prompt, so the

    "sonnet": dict(label="Claude Sonnet 5.5", compare=summary("compare_sonnet.json"),
                   a0=("mr48/sonnet/a0",),
                   arms={"P2": "mr48/sonnet/p2", "P4": "mr48/sonnet/p4_m2", "M2": "mr48/sonnet/p4_m2",
                         "I1": "mr48/sonnet/i1_i2", "I2": "mr48/sonnet/i1_i2"},
                   pointer=(summary("trace_pointer_sonnet.json"), summary("trace_pointer_sonnet_i12.json")),
                   breadth=summary("trace_breadth_sonnet.json"), i2_compile_tokens=95252,
                   # x-axis = main-model tokens only, from claude_sdk.stages.export_tokens
                   # (<run>/merged/token_axes.csv, column main_loop_total), never scores.csv tokens_total
                   tokens="token_axes:main_loop_total", not_run={"P1": "not run (API safeguard)"}),
}

# ----------------------------------------------------------------------------- colours and shapes
ARM = {"P1": ("#0F4D92", "o"), "P2": ("#3775BA", "^"), "P4": ("#6E9FD6", "v"),
       "M2": ("#9A4D8E", "s"), "I1": ("#42949E", "D"), "I2": ("#3D8B3D", "D")}
ARM_NAME = {"A0": "A0 baseline", "P1": "P1", "P2": "P2", "P4": "P4", "M2": "M2", "I1": "I1", "I2": "I2"}




def tok_fmt(v, _):
    return f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"


def log_tokens(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=()))
    ax.xaxis.set_major_formatter(FuncFormatter(tok_fmt))
    ax.xaxis.set_minor_formatter(NullFormatter())


def save(fig, name, script):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"Creator": f"paper/{script}"}
    fig.savefig(OUT / f"{name}.png", dpi=300, metadata=meta)
    fig.savefig(OUT / f"{name}.pdf", metadata=dict(meta, CreationDate=None, ModDate=None))
    plt.close(fig)


def write_text(name, text):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------- data
def runs_of(model):
    m = MODELS[model]
    return list(m["a0"]) + sorted(set(m["arms"].values()))


def available(model):
    m = MODELS[model]
    need = ["scores.csv"] + (["token_axes.csv"] if m["tokens"] != "scores" else [])
    return m["compare"].exists() and all((run_dir(r) / f).exists() for r in runs_of(model) for f in need)


def pending_note(model):
    """the text a model without data shows; arms that will never run are named as such"""
    nr = MODELS[model]["not_run"]
    return "runs in progress" + "".join(f"; {a}: {why}" for a, why in nr.items())


def scores_of(runs):
    return ",".join(str(run_dir(r) / "scores.csv") for r in runs)


def main_model_tokens(model, runs):
    """{(arm, item_episode_id, arm_repeat): tokens} from the runs' token_axes.csv (claude_sdk.stages.export_tokens), joined
    to scores.csv by episode_id; a blank value (incomplete usage) is unknown (NaN), never 0"""
    col = MODELS[model]["tokens"].split(":", 1)[1]
    by_ep = {}
    for r in runs:
        with open(run_dir(r) / "token_axes.csv", encoding="utf-8", newline="") as f:
            for x in csv.DictReader(f):
                assert x["episode_id"] not in by_ep, ("duplicate token_axes row", r, x["episode_id"])
                by_ep[x["episode_id"]] = float(x[col]) if x[col] not in ("", "None") else float("nan")
    out = {}
    for r in runs:
        with open(run_dir(r) / "scores.csv", encoding="utf-8", newline="") as f:
            for x in csv.DictReader(f):
                out[(x["arm"], x["item_episode_id"], int(x["arm_repeat"]))] = by_ep[x["episode_id"]]
    return out


def load(model, arm, subset=True):
    """{item_episode_id: item} of one arm under ITT; subset=True keeps the 64-item arm subset. Token values follow
    the model's token source (MODELS[model]["tokens"])."""
    m = MODELS[model]
    F.ITT = True
    F.ITEMS = {e["episode_id"] for e in json.loads(ITEMS_JSON.read_text(encoding="utf-8"))} if subset else None
    runs = m["a0"] if arm == "A0" else (m["arms"][arm],)
    items = {iid: it for (_, iid), it in F.load(scores_of(runs), BANKS, arms=(arm,))[0].items()}
    F.ITEMS = None
    if m["tokens"] != "scores":
        # Sonnet: the x-axis is main-model tokens (token_axes.csv), never scores.csv tokens_total. The token values
        # that frontier.load put in from tokens_total are replaced here; compare_sonnet.json's matched budget uses
        # the same axis, which points() asserts.
        tok = main_model_tokens(model, runs)
        for iid, it in items.items():
            for rep, v in it["reps"].items():
                v["tokens"] = tok[(arm, iid, rep)]
    return items


def compare(model):
    """compare_<model>.json, after checking that its I2 compile spread is the model's i2_compile_tokens"""
    cmp = json.loads(MODELS[model]["compare"].read_text(encoding="utf-8"))
    check_spread(model, cmp)
    return cmp


def check_spread(model, cmp):
    """fail loudly when compare_<model>.json's I2 matched_budget_spread (compare_arms --spread=I2:<tokens>) is not
    MODELS[model]["i2_compile_tokens"], so Figure 4, Table 4 and the compare file cannot disagree on the compile cost"""
    want = MODELS[model]["i2_compile_tokens"]
    got = cmp.get("matched_budget_spread", {}).get("I2", {}).get("spread_tokens")
    if got != want:
        raise SystemExit(f"{model}: compare file I2 matched_budget_spread spread_tokens = {got}, "
                         f"fig_common i2_compile_tokens = {want}: they must be equal")


def primary(items):
    return {i: it for i, it in items.items() if it["role"] == "damaging" and it["kind"] in F.BEYOND}


def point(items):
    """one arm on the arm subset: ITT primary miss, control FP, tokens per episode (all items), unscoreable counts,
    each with a 95% item-cluster bootstrap CI (frontier.boot)"""
    prim = primary(items)
    ctl = [it for it in items.values() if it["role"] == "control"]
    miss = [F.item_values(it, 1)[0] for it in prim.values()]
    fp = [F.item_values(it, 1)[2] for it in ctl]
    tok = [F.item_tokens(it) for it in items.values()]
    eps = [v for it in items.values() for v in it["reps"].values()]
    peps = [v for it in prim.values() for v in it["reps"].values()]
    return dict(miss=st.mean(miss), miss_ci=F.boot(miss), n_primary=len(prim),
                fp=st.mean(fp), fp_ci=F.boot(fp), n_ctl=len(ctl),
                tokens=st.mean(tok), tok_ci=F.boot(tok),
                n_eps=len(eps), n_unscoreable=sum(not v["scoreable"] for v in eps),
                n_primary_eps=len(peps), n_unscoreable_primary=sum(not v["scoreable"] for v in peps))


def points(model):
    """A0 and every arm of the model, checked against compare_<model>.json"""
    cmp = compare(model)
    a0 = load(model, "A0")
    pts = {"A0": point(a0)}
    for arm in MODELS[model]["arms"]:
        p = point(load(model, arm))
        c = cmp["contrasts"][f"{arm} vs A0"]
        mb = cmp["matched_budget"][arm]
        assert round(p["miss"], 3) == c["arm"], (arm, p["miss"], c["arm"])
        assert round(pts["A0"]["miss"], 3) == c["ref"], (arm, pts["A0"]["miss"], c["ref"])
        assert round(p["tokens"]) == mb["arm_tokens"], (arm, p["tokens"], mb["arm_tokens"])
        assert round(pts["A0"]["tokens"]) == mb["a0_tokens"], (arm, pts["A0"]["tokens"], mb["a0_tokens"])
        pts[arm] = dict(p, supported=c["supported"], diff=c["diff"], diff_ci=c["ci95"], p=c["p"], p_holm=c["p_holm"],
                        mb=mb)
    return pts, a0, cmp


def frontier(a0):
    """A1 re-sampling frontier on the arm subset: k = 1..5, x = k x the A0 mean tokens per episode"""
    tok = [F.item_tokens(i) for i in a0.values()]
    t_lo, t_hi = F.boot(tok)
    out = []
    for k in F.KS:
        s = F.summarize(a0, k)
        p, c = s[F.PRIMARY], s["controls"]
        out.append(dict(k=k, x=k * st.mean(tok), xlo=k * t_lo, xhi=k * t_hi, y=p["miss_episode_rate"],
                        ci=p["ci95"], fp=c["fp_episode_rate"], fp_ci=c["ci95"]))
    return out


def scores_rows(model, arm, subset=True):
    """raw scores.csv rows of one arm (for the attribution fields frontier.load does not keep)"""
    m = MODELS[model]
    runs = m["a0"] if arm == "A0" else (m["arms"][arm],)
    ids = {e["episode_id"] for e in json.loads(ITEMS_JSON.read_text(encoding="utf-8"))} if subset else None
    rows = []
    for r in runs:
        with open(run_dir(r) / "scores.csv", encoding="utf-8", newline="") as f:
            rows += [x for x in csv.DictReader(f) if x["arm"] == arm and (ids is None or x["item_episode_id"] in ids)]
    return rows


def pct_txt(v):
    return f"{100 * v:.0f}%"
