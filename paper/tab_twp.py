"""Table A3 (TU Wien probe) from compare_twp_qwen.json and compare_twp_sonnet.json: ITT misses per cell, unscoreable
and genuine misses per arm, control false positives. The .tex file is the table body as the paper prints it.

  python paper/tab_twp.py      -> paper/out/tableA3_twp.tex
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("BIMFORESIGHT_PAPER_OUT") or HERE / "out")   # make_all.py --out
CELLS = (("corridor_width d<=1", r"\texttt{corridor\_width} ($d\le 1$)"),
         ("route_distance d<=1", r"\texttt{route\_distance} ($d\le 1$)"),
         ("served_area d=2", r"\texttt{served\_area} ($d=2$)"), ("served_area d>=3", r"\texttt{served\_area} ($d\ge 3$)"))


def summary(name):
    p = OUT / name
    return json.loads((p if p.exists() else HERE.parent / "results" / "summary" / name).read_text(encoding="utf-8"))


def frac(c, digits=2):
    return f"{c['misses']}/{c['n_episodes']} ({c['rate']:.{digits}f})"


def main():
    q = summary("compare_twp_qwen.json")["arms"]
    s = summary("compare_twp_sonnet.json")["sonnet"]
    lines = []
    for key, label in CELLS:
        a, m, so = q["A0"]["miss_by_cell"][key], q["M2"]["miss_by_cell"][key], s["miss_by_cell"][key]
        lines.append(f"{label} & {a['n_episodes']} & {frac(a)} & {a['of_which_unscoreable']} & {a['genuine_misses']} & "
                     f"{frac(m)} & {m['of_which_unscoreable']} & {m['genuine_misses']} & {frac(so)} \\\\")
    lines.append(r"\midrule")
    tot = lambda arm: dict(arm["miss_damaging_all"], **{k: sum(arm["miss_by_cell"][c][k] for c, _ in CELLS)  # noqa: E731
                                                       for k in ("of_which_unscoreable", "genuine_misses")})
    a, m, so = tot(q["A0"]), tot(q["M2"]), tot(s)
    lines.append(rf"\textbf{{All damaging}} & \textbf{{{a['n_episodes']}}} & \textbf{{{frac(a, 3)}}} & "
                 rf"\textbf{{{a['of_which_unscoreable']}}} & \textbf{{{a['genuine_misses']}}} & \textbf{{{frac(m, 3)}}} & "
                 rf"\textbf{{{m['of_which_unscoreable']}}} & \textbf{{{m['genuine_misses']}}} & \textbf{{{frac(so, 3)}}} \\")
    fp = {arm: q[arm]["control_fp"] for arm in ("A0", "M2")}
    sf = s["control_fp"]
    c = lambda d, k: f"{d['near_miss'][k]}/{d['near_miss']['n_episodes']} / {d['zero_shift'][k]}/{d['zero_shift']['n_episodes']}"  # noqa: E731
    u = lambda d: f"{d['near_miss']['unscoreable']} / {d['zero_shift']['unscoreable']}$^\\ast$"  # noqa: E731
    g = lambda d: f"{d['near_miss']['fp']} / {d['zero_shift']['fp']}"  # noqa: E731
    lines.append(f"Near-miss / zero-shift controls (FP) & {fp['A0']['near_miss']['n_episodes']} / "
                 f"{fp['A0']['zero_shift']['n_episodes']} & {c(fp['A0'], 'fp')} & {u(fp['A0'])} & {g(fp['A0'])} & "
                 f"{c(fp['M2'], 'fp')} & {u(fp['M2'])} & {g(fp['M2'])} & {c(sf, 'fp')} \\\\")
    OUT.mkdir(exist_ok=True)
    (OUT / "tableA3_twp.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
