"""Table 4 (main results), MR48: one block per model, one row per arm, plus M2 vs P4 and I2 vs I1 (descriptive).

  -> paper/out/table4_main_results.{tex,csv}      (.tex: the table body as the paper prints it, toprule to bottomrule)

Numbers: arm points recomputed by paper/common.points (asserted equal to compare_<model>.json); contrasts, Holm values,
support flags and matched-budget differences read from compare_<model>.json. Rates and differences have two
decimals; an interval bound that excludes 0 but would print as 0.00 keeps three. p values have three decimals,
except a value that would print as 0.050, which keeps six so the threshold case (M2 vs P4) stays visible. The I2 row
is set in bold. A model without data yet gets a "runs in progress" row.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv
import json
import sys
from pathlib import Path

import common as C

NAME = "table4_main_results"
COLS = ["model", "row", "itt_miss", "itt_miss_lo", "itt_miss_hi", "n_unscoreable", "n_episodes", "control_fp",
        "control_fp_lo", "control_fp_hi", "tokens_per_episode", "diff", "diff_lo", "diff_hi", "p_raw", "p_holm",
        "supported", "matched_diff", "matched_lo", "matched_hi", "matched_ratio_to_a0_tokens", "gate", "note"]
GATE = C.summary("fp_gate.json")   # fp_gate.py: the over-reporting gate, pass / fail per model and arm


def f2(v):
    return f"{v:.2f}".replace("-0.00", "0.00")


def sd(v):
    s = f"{v:+.2f}".replace("+0.00", "0.00").replace("-0.00", "0.00")
    return s.replace("-", "$-$")


def ci(c, signed=False):
    g = sd if signed else f2

    def b(v):
        if signed and v and round(v, 2) == 0 and c[0] * c[1] > 0:      # excludes 0: do not print it as 0.00
            return f"{v:+.3f}".replace("-", "$-$")
        return g(v)
    return f"[{b(c[0])}, {b(c[1])}]"


def num(n):
    return f"{n:,}"


NOT_RUN_TEXT = {"P1": "not run (blocked by API reasoning-extraction safeguard)"}   # the table's wording
BOLD = ("I2",)


def pv(p):
    if p is None:
        return ""
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.6f}" if round(p, 3) == 0.05 else f"{p:.3f}"


def gate_of(model):
    if not GATE.exists():
        raise SystemExit(f"{GATE.name} missing: run fp_gate.py first")
    g = json.loads(GATE.read_text(encoding="utf-8"))["models"]
    if model not in g:
        raise SystemExit(f"{GATE.name} has no {model}: re-run fp_gate.py")
    return {arm: "pass" if v["pass"] else "fail" for arm, v in g[model].items()}


def rows_of(model):
    pts, a0, cmp = C.points(model)
    gate = gate_of(model)
    out = []
    for arm in ("A0",) + tuple(a for a in C.ARMS if a in C.MODELS[model]["arms"]):
        p = pts[arm]
        r = dict(model=model, row=arm, itt_miss=p["miss"], itt_miss_lo=p["miss_ci"][0], itt_miss_hi=p["miss_ci"][1],
                 n_unscoreable=p["n_unscoreable"], n_episodes=p["n_eps"], control_fp=p["fp"],
                 control_fp_lo=p["fp_ci"][0], control_fp_hi=p["fp_ci"][1], tokens_per_episode=round(p["tokens"]),
                 gate=gate[arm], note="")
        if arm != "A0":
            mb = p["mb"]
            r.update(diff=p["diff"], diff_lo=p["diff_ci"][0], diff_hi=p["diff_ci"][1], p_raw=p["p"],
                     p_holm=p["p_holm"], supported=p["supported"], matched_diff=mb["diff"],
                     matched_lo=mb["ci95"][0], matched_hi=mb["ci95"][1], matched_ratio_to_a0_tokens=mb["ratio"])
        out.append(r)
    for name, src, note in (("M2 vs P4", cmp["contrasts"].get("M2 vs P4"), "Holm family"),
                            ("I2 vs I1", cmp.get("descriptive", {}).get("I2 vs I1"), "descriptive, outside the family")):
        if src:
            out.append(dict(model=model, row=name, diff=src["diff"], diff_lo=src["ci95"][0], diff_hi=src["ci95"][1],
                            p_raw=src["p"], p_holm=src.get("p_holm"), supported=src.get("supported"), note=note))
    sp = cmp.get("matched_budget_spread", {}).get("I2")
    return out, pts, cmp, sp


def tex_row(r):
    if r["row"] in ("M2 vs P4", "I2 vs I1"):
        lab = r["row"].replace(" vs ", " vs.\\ ") + (" (descr.)" if r["row"] == "I2 vs I1" else "")
        sup = "$^\\dagger$" if r.get("supported") else ""
        return (f"\\quad {lab} & & & & & {sd(r['diff'])} {ci((r['diff_lo'], r['diff_hi']), True)}{sup} & "
                f"{pv(r['p_raw'])} & {pv(r.get('p_holm')) or '--'} & & \\\\")
    bf = (lambda x: f"\\textbf{{{x}}}") if r["row"] in BOLD else (lambda x: x)  # noqa: E731
    base = (f"{bf(r['row'])} & {bf(f2(r['itt_miss']) + ' ' + ci((r['itt_miss_lo'], r['itt_miss_hi'])))} & "
            f"{r['n_unscoreable']}/{r['n_episodes']} & {bf(f2(r['control_fp']))} & {bf(num(r['tokens_per_episode']))}")
    if r["row"] == "A0":
        return base + f" & -- & -- & -- & -- & {r['gate']} \\\\"
    sup = "$^\\dagger$" if r["supported"] else ""
    return (base + f" & {bf(sd(r['diff']) + ' ' + ci((r['diff_lo'], r['diff_hi']), True) + sup)} & {pv(r['p_raw'])} & "
            f"{pv(r['p_holm'])} & {bf(sd(r['matched_diff']) + ' ' + ci((r['matched_lo'], r['matched_hi']), True))} & "
            f"{r['gate']} \\\\")


def main():
    blocks, all_rows = [], []
    for model in C.MODELS:
        label = C.MODELS[model]["label"]
        not_run = C.MODELS[model]["not_run"]
        if not C.available(model):
            lines = [f"\\midrule\n\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{label}}}}} \\\\"]
            lines += [f"{a} & \\multicolumn{{9}}{{l}}{{\\textit{{{not_run.get(a, 'runs in progress')}}}}} \\\\"
                      for a in ("A0",) + C.ARMS if a == "A0" or a in not_run or a in C.MODELS[model]["arms"]]
            blocks.append("\n".join(lines))
            continue
        rows, pts, cmp, _ = rows_of(model)
        all_rows += rows
        a0 = pts["A0"]
        head = (f"\\midrule\n\\multicolumn{{10}}{{@{{}}l}}{{\\textit{{{label}}} (MR48; {a0['n_primary']} primary items, "
                f"{a0['n_ctl']} controls; A0 $k=5$, arms $k=2$)}} \\\\")
        main_rows = {r["row"]: r for r in rows if r["row"] not in ("M2 vs P4", "I2 vs I1")}
        all_rows += [dict(model=model, row=a, note=why) for a, why in not_run.items()]
        body = "\n".join(tex_row(main_rows[a]) if a in main_rows else
                         f"{a} & \\multicolumn{{9}}{{l}}{{\\textit{{{NOT_RUN_TEXT.get(a, not_run[a])}}}}} \\\\"
                         for a in ("A0",) + C.ARMS if a in main_rows or a in not_run)
        extra = "\n".join(tex_row(r) for r in rows if r["row"] in ("M2 vs P4", "I2 vs I1"))
        blocks.append(head + "\n" + body + "\n" + extra)
    tex = ("\\toprule\n"
           "Arm & ITT miss $\\downarrow$ & Unscoreable & Ctrl FP $\\downarrow$ & Tokens/ep. & $\\Delta$ vs.\\ A0 & $p$ & "
           "Holm $p$ & $\\Delta$ vs.\\ A1 (matched) & Gate \\\\\n"
           + "\n".join(blocks) + "\n\\bottomrule\n")
    C.write_text(f"{NAME}.tex", tex)
    C.OUT.mkdir(parents=True, exist_ok=True)
    with open(C.OUT / f"{NAME}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in COLS})
    print(tex)


if __name__ == "__main__":
    main()
