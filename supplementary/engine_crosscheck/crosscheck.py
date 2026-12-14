"""Do the MR48 truths change if IfcOpenShell's own wall engine regenerates the buildings instead of the kernel?

  python supplementary/engine_crosscheck/crosscheck.py [--suite mr48|hx|both] [--procs N] [--out DIR] [--check]

Single-process runtime is over an hour; --procs 16 takes a few minutes.

For every bank item of the 64 Probe H edits (data/mr48/bank) and the 32 extension edits (data/hx/bank):
  (a) kernel path: kernel.truth.edit_truth must reproduce the record's flipped checks, flip margins and control
      margins exactly (asserted);
  (b) engine path: engine.engine_state before and after the edit (augment, regenerate_wall_representation,
      edit_object_placement with hosted openings following, rooms re-derived from interior layer faces), then the
      same kernel.rules formulas. Writeback source: the regenerated axis and, as a sensitivity, the regenerated body.
An item agrees when, under both sources, the engine flips the same checks and every watched margin (flips and control
targets) moves by < 1e-6 m.

Outputs (with --out): truth_diff.csv and truth_diff_summary.json (Probe H items: flipped-set changes, controls that
start flipping or leave the 0.01-0.08 margin window, margin shifts per kind, baseline and post-edit criterion
differences per family) and hx_engine.json (extension items). --check compares both summaries with the shipped files.
Paper number: the engine gives the same flips and margins on all 96 MR48 items (64 + 32).
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import engine as E  # noqa: E402
import same_numbers  # noqa: E402

WINDOW = (0.01, 0.08)
SOURCES = ("axis", "body")


def crit_diff(ra, rb):
    """per family: max |criterion value difference| between two check result sets with the same ids"""
    out = {}
    for cid in ra:
        a, b = ra[cid]["criteria_raw"], rb[cid]["criteria_raw"]
        d = max(abs(a[n]["value"] - b[n]["value"]) for n in a)
        fam = ra[cid]["family"]
        out[fam] = max(out.get(fam, 0.0), d)
        if ra[cid]["passed"] != rb[cid]["passed"]:
            out[f"{fam}_status_differs"] = out.get(f"{fam}_status_differs", 0) + 1
    return out


def bank(suite):
    return [E.T.load(p) for p in sorted((E.T.DATA / suite / "bank").glob("*.json"))]


def kernel_path(rec):
    """kernel truth of one record, asserted equal to the shipped record"""
    ex = E.tv.edit_truth(E.T.at(rec["baseline"]), rec["actions"], [])
    sc = E.tv.status_changes(ex["trans"])
    alias = {f["check"]: f["check_alias"] for f in rec["flips"]}
    fm = {alias[c]: round(E.margin(ex["res_after"][c]), 6) for c in sc if c in alias}
    cm = {c: round(E.margin(ex["res_after"][c]), 6) for c in rec["target_checks"]}
    if sc != rec["status_changes"] or fm != rec["flip_margins"] or cm != rec["control_margins"]:
        raise SystemExit(f"{rec['id']}: the kernel path does not reproduce the bank record")
    return ex, sc, alias, cm


def h_item(rec):
    """one Probe H item -> (row, baseline criterion diffs, post-edit criterion diffs) under both writeback sources"""
    path, act = E.T.at(rec["baseline"]), rec["actions"][0]
    ex, sc_a, alias, cm = kernel_path(rec)
    row = dict(item=rec["id"], kind=rec["kind"], role=rec["role"], bank_flips=" ".join(sorted(alias.values())))
    watched = sorted(set(sc_a) | set(rec["target_checks"]))
    base_diff, fam_after = {}, {}
    for s in SOURCES:
        rb = E.engine_state(path, source=s)[1]
        base_diff[s] = crit_diff(ex["res_before"], rb)
        _, ra = E.engine_state(path, act, source=s)
        sc_b = sorted(c for c, t in E.tv.transitions(rb, ra, set()).items() if t["changed"])
        fam_after[s] = crit_diff(ex["res_after"], ra)
        shifts = [abs(E.margin(ra[c]) - E.margin(ex["res_after"][c])) for c in watched + sc_b]
        ctrl_m = [E.margin(ra[c]) for c in rec["target_checks"]]
        row.update({f"{s}_flips_same": sc_b == sc_a, f"{s}_n_flips": len(sc_b),
                    f"{s}_lost_flips": len(set(sc_a) - set(sc_b)), f"{s}_new_flips": len(set(sc_b) - set(sc_a)),
                    f"{s}_max_margin_shift": round(max(shifts, default=0.0), 9),
                    f"{s}_median_margin_shift": round(st.median(shifts), 9) if shifts else 0.0,
                    f"{s}_control_margins": " ".join(f"{m:.6f}" for m in ctrl_m),
                    f"{s}_control_outside_window": sum(not (WINDOW[0] < m <= WINDOW[1]) for m in ctrl_m)})
    row["bank_control_margins"] = " ".join(f"{v:.6f}" for v in cm.values())
    row["agree"] = all(row[f"{s}_flips_same"] and row[f"{s}_max_margin_shift"] < 1e-6 for s in SOURCES)
    print(f"{rec['id']:26s} kernel={len(sc_a)} axis_same={row['axis_flips_same']} "
          f"body_same={row['body_flips_same']} max_shift axis={row['axis_max_margin_shift']:.2e} "
          f"body={row['body_max_margin_shift']:.2e}", flush=True)
    return row, base_diff, fam_after


def run_items(fn, recs, procs):
    if procs <= 1:
        return [fn(r) for r in recs]
    with multiprocessing.Pool(procs) as pool:
        return pool.map(fn, recs, chunksize=1)


def probe_h(procs=1):
    """-> (rows, summary) for the 64 Probe H items"""
    rows, fam_after = [], {s: {} for s in SOURCES}
    base_diff = {s: {} for s in SOURCES}
    for row, bd, fa in run_items(h_item, bank("mr48"), procs):
        rows.append(row)
        for s in SOURCES:
            for acc, d in ((base_diff[s], bd[s]), (fam_after[s], fa[s])):
                for k, v in d.items():
                    acc[k] = max(acc.get(k, 0), v)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], dict(items=0, role=r["role"], **{f"{s}_{x}": 0 for s in SOURCES for x in (
            "flipset_changed", "damaging_stop_flipping", "controls_start_flipping", "controls_leave_window")},
            **{f"{s}_max_margin_shift": 0.0 for s in SOURCES}))
        k["items"] += 1
        for s in SOURCES:
            k[f"{s}_flipset_changed"] += not r[f"{s}_flips_same"]
            k[f"{s}_damaging_stop_flipping"] += r["role"] == "damaging" and r[f"{s}_n_flips"] == 0
            k[f"{s}_controls_start_flipping"] += r["role"] == "control" and r[f"{s}_n_flips"] > 0
            k[f"{s}_controls_leave_window"] += r[f"{s}_control_outside_window"] > 0
            k[f"{s}_max_margin_shift"] = max(k[f"{s}_max_margin_shift"], r[f"{s}_max_margin_shift"])
    summ = dict(items=len(rows), bank_path_reproduced=len(rows), by_kind=by_kind,
                all_shifts={s: dict(median=st.median(r[f"{s}_median_margin_shift"] for r in rows),
                                    max=max(r[f"{s}_max_margin_shift"] for r in rows)) for s in SOURCES},
                baseline_max_criterion_diff_by_family=base_diff, after_max_criterion_diff_by_family=fam_after)
    return rows, summ


def hx_item(rec):
    """one extension item -> its row: flipped set and watched margins under both writeback sources"""
    path, act = E.T.at(rec["baseline"]), rec["actions"][0]
    ex, _, _, _ = kernel_path(rec)
    watched = sorted(set(rec["status_changes"]) | set(rec["target_checks"]))
    row = dict(item=rec["id"], kind=rec["kind"], kernel_flips=rec["status_changes"])
    for s in SOURCES:
        _, rb = E.engine_state(path, source=s)
        _, ra = E.engine_state(path, act, source=s)
        sc = sorted(c for c, t in E.tv.transitions(rb, ra, set()).items() if t["changed"])
        shift = max(abs(E.margin(ra[c]) - E.margin(ex["res_after"][c])) for c in sorted(set(watched) | set(sc)))
        row[s] = dict(flips=sc, flips_same=sc == rec["status_changes"], max_margin_shift=round(shift, 9),
                      margins={c: round(E.margin(ra[c]), 6) for c in watched})
    row["agree"] = all(row[s]["flips_same"] and row[s]["max_margin_shift"] < 1e-6 for s in SOURCES)
    print(f"{rec['id']:22s} axis same={row['axis']['flips_same']} shift={row['axis']['max_margin_shift']:.1e}"
          f"  body same={row['body']['flips_same']} shift={row['body']['max_margin_shift']:.1e}", flush=True)
    return row


def hx(procs=1):
    """-> report for the 32 extension items"""
    rows = run_items(hx_item, bank("hx"), procs)
    return dict(n=len(rows), n_agree=sum(r["agree"] for r in rows), differ=[r["item"] for r in rows if not r["agree"]],
                items=rows)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", choices=("mr48", "hx", "both"), default="both")
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else None
    n_bad, agree = 0, []
    if a.suite in ("mr48", "both"):
        rows, summ = probe_h(a.procs)
        agree.append((sum(r["agree"] for r in rows), len(rows)))
        if out:
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "truth_diff.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            (out / "truth_diff_summary.json").write_text(json.dumps(summ, indent=1) + "\n", encoding="utf-8")
        if a.check:
            n_bad += same_numbers.check(summ, HERE / "truth_diff_summary.json")
    if a.suite in ("hx", "both"):
        rep = hx(a.procs)
        agree.append((rep["n_agree"], rep["n"]))
        if out:
            out.mkdir(parents=True, exist_ok=True)
            (out / "hx_engine.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        if a.check:
            n_bad += same_numbers.check(rep, HERE / "hx_engine.json")
    print(f"engine agrees on {sum(k for k, _ in agree)}/{sum(n for _, n in agree)} items "
          f"({' + '.join(f'{k}/{n}' for k, n in agree)})")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
