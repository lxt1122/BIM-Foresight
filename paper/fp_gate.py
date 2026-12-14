"""Over-reporting gate, per model and arm (A0 and every intervention arm), MR48 arm subset.

  -> paper/fp_gate.json; paper/out/tableA_fp_gate.{csv,tex}

From paper/common.load (the episodes Table 4 and Figure 4 use; Sonnet tokens are not needed here):
1. control FP: share of control episodes whose prediction lists >= 1 status change (pred - truth, truth is empty on
   controls). ITT (primary): an unscoreable episode is an empty prediction. Worst case: an unscoreable control
   episode counts as FP.
2. damaging over-reporting: share of primary damaging episodes (route_2hop + route_far, the 32 items of the miss
   rate) whose prediction lists >= 1 check that does not truly flip (ITT: unscoreable = empty, so no extra); and the
   micro precision of the listed checks on those episodes, hits / (hits + extra), over all of them.
3. pass: the point estimates of (1, ITT), (1, worst case) and (2) are each <= 0.05. The CIs are reported, not
   compared; no test against A0.
Rates: x / n episodes; 95% item-cluster bootstrap CI of the per-item episode shares (frontier.boot, 2000 draws, seed
7); precision CI: item-cluster bootstrap of the ratio (frontier.boot_ratio, same settings). A model without its
merged inputs stops the script (no partial file).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
import json
import statistics as st
import sys
from pathlib import Path

import common as C

F = C.F
GATE = 0.05
OUT = C.OUT / "fp_gate.json"


def rate(per_item):
    """per_item: [(x, n)] episode counts per item -> dict(x, n, rate, ci95)"""
    x, n = sum(a for a, _ in per_item), sum(b for _, b in per_item)
    return dict(x=x, n=n, rate=round(x / n, 4) if n else None, ci95=list(F.boot([a / b for a, b in per_item if b])))


def arm_gate(items):
    ctl = [it for it in items.values() if it["role"] == "control"]
    prim = list(C.primary(items).values())
    itt, worst, over, prec = [], [], [], []
    for it in ctl:
        reps = list(it["reps"].values())
        fp = [bool(v["pred"] - it["truth"]) for v in F.usable_reps(it)]          # ITT: unscoreable = empty
        itt.append((sum(fp), len(reps)))
        worst.append((sum(f or not v["scoreable"] for f, v in zip(fp, reps)), len(reps)))
    for it in prim:
        reps = F.usable_reps(it)
        over.append((sum(bool(v["pred"] - it["truth"]) for v in reps), len(reps)))
        prec.append((sum(len(v["pred"] & it["truth"]) for v in reps), sum(len(v["pred"]) for v in reps)))
    hits, listed = sum(a for a, _ in prec), sum(b for _, b in prec)
    out = dict(control_fp_itt=rate(itt), control_fp_worst=rate(worst), damaging_over=rate(over),
               precision=dict(hits=hits, extra=listed - hits, listed=listed,
                              value=round(hits / listed, 4) if listed else None,
                              ci95=list(F.boot_ratio(prec)) if listed else [None, None]),
               n_control_items=len(ctl), n_primary_items=len(prim))
    out["pass"] = all(out[k]["rate"] <= GATE for k in ("control_fp_itt", "control_fp_worst", "damaging_over"))
    return out


TAB = "tableA_fp_gate"
TAB_COLS = ["model", "arm", "gate"] + [f"{k}_{f}" for k in ("control_fp_itt", "control_fp_worst", "damaging_over")
                                       for f in ("x", "n", "rate", "lo", "hi")] + \
           ["precision_hits", "precision_listed", "precision", "precision_lo", "precision_hi"]


def cell(r):
    return f"{r['x']}/{r['n']} = {r['rate']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"


def write_tables(res):
    """Appendix Table A: every number of the gate, per model and arm (csv and tex in paper/out/)"""
    rows, blocks = [], []
    for model, arms in res["models"].items():
        lines = [f"\\midrule\n\\multicolumn{{6}}{{l}}{{\\textit{{{C.MODELS[model]['label']}}}}} \\\\"]
        for arm, g in arms.items():
            r = dict(model=model, arm=arm, gate="pass" if g["pass"] else "fail")
            for k in ("control_fp_itt", "control_fp_worst", "damaging_over"):
                v = g[k]
                r.update({f"{k}_x": v["x"], f"{k}_n": v["n"], f"{k}_rate": v["rate"], f"{k}_lo": v["ci95"][0],
                          f"{k}_hi": v["ci95"][1]})
            pr = g["precision"]
            r.update(precision_hits=pr["hits"], precision_listed=pr["listed"], precision=pr["value"],
                     precision_lo=pr["ci95"][0], precision_hi=pr["ci95"][1])
            rows.append(r)
            prec = (f"{pr['hits']}/{pr['listed']} = {pr['value']:.3f} [{pr['ci95'][0]:.3f}, {pr['ci95'][1]:.3f}]"
                    if pr["listed"] else "--")
            lines.append(f"{arm} & {cell(g['control_fp_itt'])} & {cell(g['control_fp_worst'])} & "
                         f"{cell(g['damaging_over'])} & {prec} & {r['gate']} \\\\")
        blocks.append("\n".join(lines))
    C.OUT.mkdir(parents=True, exist_ok=True)
    with open(C.OUT / f"{TAB}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TAB_COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tex = ("\\toprule\n"
           "Arm & Control FP (ITT) & Control FP (worst case) & Damaging over-reporting & Precision & Gate \\\\\n"
           + "\n".join(blocks) + "\n\\bottomrule\n")
    C.write_text(f"{TAB}.tex", tex)


def main():
    res = dict(gate=GATE, rule="pass if control FP (ITT), control FP (worst case) and damaging over-reporting are "
                               "each <= 0.05 (point estimates; CIs reported, not compared)", models={})
    for model in C.MODELS:
        if not C.available(model):
            raise SystemExit(f"fp_gate: {model}: merged inputs missing ({', '.join(C.runs_of(model))})")
        arms = ["A0"] + [a for a in C.ARMS if a in C.MODELS[model]["arms"]]
        res["models"][model] = {arm: arm_gate(C.load(model, arm)) for arm in arms}
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    write_tables(res)
    for model, arms in res["models"].items():
        for arm, g in arms.items():
            c, w, d, p = g["control_fp_itt"], g["control_fp_worst"], g["damaging_over"], g["precision"]
            print(f"{model:6s} {arm:3s} ctlITT {c['x']}/{c['n']} {c['ci95']} | worst {w['x']}/{w['n']} {w['ci95']} | "
                  f"over {d['x']}/{d['n']} {d['ci95']} | prec {p['value']} {p['ci95']} | "
                  f"{'pass' if g['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
