"""Table 2 (benchmark suites) from the bank records: buildings, elements, checks, damaging edits by hop cell,
controls and flips per suite. The .tex file is the table body as the paper prints it (rows and rules); TWP's damaging
edits are split by circulation distance d (<= 1 / conn / 2 / >= 3, conn is 0) and its rule count and footnote marks
are the paper's (R2 omitted, R8 added).

  python paper/tab_benchmark.py      -> paper/out/table2_benchmark.{tex,json}
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = Path(os.environ.get("BIMFORESIGHT_PAPER_OUT") or HERE / "out")   # make_all.py --out
CELL = {"route_1hop": "le1", "area_1hop": "le1", "width_1hop": "le1", "opening_conn": "conn", "route_2hop": "2h",
        "route_far": "rem"}


def bank(suite):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((DATA / suite / "bank").glob("*.json"))]


def items_of(name):
    return {e["episode_id"].split("__")[0] for e in json.loads((DATA / "items" / name).read_text(encoding="utf-8"))}


def row(name, recs, role_text):
    dmg = [r for r in recs if r["role"] == "damaging"]
    cnt = {k: sum(CELL.get(r["kind"]) == k for r in dmg) for k in ("le1", "conn", "2h", "rem")}
    flips = sum(r["n_flips_truth"] for r in dmg)
    return dict(suite=name, buildings=len({r["building"] for r in recs}),
                elements=sorted({r["n_elements"] for r in recs}), checks=sorted({r["n_checks"] for r in recs}),
                damaging=len(dmg), cells=cnt, controls=len(recs) - len(dmg), flips=flips,
                flips_mean=round(flips / len(dmg), 2), role=role_text)


def twp_row():
    recs = bank("twp")
    dmg = [r for r in recs if r["role"] == "damaging"]
    hops = {h: sum(r["cell"]["hop_class"] == h for r in dmg) for h in sorted({r["cell"]["hop_class"] for r in dmg})}
    return dict(suite="TU Wien (TWP)", buildings=1, elements=sorted({r.get("n_elements") for r in recs}),
                checks=sorted({r.get("n_checks") for r in recs}), damaging=len(dmg), controls=len(recs) - len(dmg),
                flips=sum(len(r["status_changes"]) for r in dmg), cells_d=hops, role="Boundary probe")


def main():
    mr, hx = bank("mr48"), bank("hx")
    sub = items_of("mr48_subset64.json")
    rows = [row("MR48 (Probe H)", mr, "QOD diagnosis"), row("MR48 (Extension)", hx, "Power for 2-hop"),
            row("MR48 (intervention subset)", [r for r in mr + hx if r["id"] in sub], "Intervention study"),
            twp_row()]
    OUT.mkdir(exist_ok=True)
    (OUT / "table2_benchmark.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    lines = []
    for k, r in enumerate(rows[:3]):
        c = r["cells"]
        cells = [r["suite"], r["buildings"], r["elements"][0], 7, r["checks"][0],
                 f"{r['damaging']} ({c['le1']} / {c['conn']} / {c['2h']} / {c['rem']})", r["controls"],
                 f"{r['flips']} ({r['flips_mean']:.2f})", r["role"]]
        bold = k == 2                                    # the intervention subset
        lines.append(" & ".join(rf"\textbf{{{x}}}" if bold else str(x) for x in cells) + r" \\")
    t = rows[3]
    d = t["cells_d"]
    lines.append(r"\midrule")
    lines.append(rf"TU Wien (\texttt{{TWP}}) & 1 (real) & {t['elements'][0]} & 7$^\ast$ & {t['checks'][0]} & "
                 rf"{t['damaging']} ({d.get('d<=1', 0)} / 0 / {d.get('d=2', 0)} / {d.get('d>=3', 0)}$^\dagger$) & "
                 rf"{t['controls']} & {t['flips']} ({t['flips'] / t['damaging']:.2f}) & {t['role']} \\")
    (OUT / "table2_benchmark.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
