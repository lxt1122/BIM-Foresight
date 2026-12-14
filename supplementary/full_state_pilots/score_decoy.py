"""Score the decoy probe (Probe D) from the stored replies; no model call.

  python supplementary/full_state_pilots/score_decoy.py [--out DIR] [--check]

Six three-room buildings (DR01-DR06: Room-1 south, corridor, Room-2 west and Room-3 east to the north). The edit moves
the corridor's south wall by dy = -0.20, so the corridor centreline moves -0.10 and the only status change is the
route_distance check of the far-side Room-2 (pass -> fail); Room-1, whose door sits on the moved wall, stays within
its limit. Two conditions with identical IFC GUIDs, aliases and edit, whose prompts differ only in Room-1's R7
registration:
  decoy_registered  Room-1, Room-2 and Room-3 registered for R7 (Room-1's route is a salient near decoy);
  decoy_absent      Room-1's route registration removed.
6 buildings x 2 conditions x 2 repeats = 24 REL calls.

Outputs (with --out): decoy_scores.csv, decoy_summary.json. --check compares the summary with the shipped
decoy_summary.json. Paper numbers: far-side recall 11/12 with the decoy vs 12/12 without.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotkit import DATA, HERE  # noqa: E402
from pilotkit import scoring as S  # noqa: E402
import same_numbers  # noqa: E402

SCENES = ("DR01", "DR02", "DR03", "DR04", "DR05", "DR06")
CONDS = ("decoy_registered", "decoy_absent")
SHORT = {"decoy_registered": "reg", "decoy_absent": "abs"}


def score_calls(bank, calls):
    rows = []
    for p in sorted(calls, key=lambda x: x["seq"]):
        if "attempts" not in p:
            continue
        e = bank[p["edit"]]
        parsed, crow = S.score_call(e, p.get("response"))
        far = e["status_changes"][0]
        fx = next(x for x in crow if x["check_id"] == far)
        names = {f["check"]: f["subject"] for f in e["flips"]}
        r1 = [x for x in crow if x["family"] == "route_distance" and x["check_id"] != far
              and e["truth"][x["check_id"]]["subject_name"] == "Room-1"]
        rows.append(dict(call_id=p["call_id"], scene=p["scene"], decoy=p["decoy"], rep=p["rep"], seq=p["seq"],
                         scoreable=parsed["ok"], parse_error=parsed["error"], far_side_check=far,
                         far_side_subject=names.get(far), far_side_outcome=fx["outcome"],
                         far_side_hit=fx["outcome"] == "hit", false_pos=sum(x["outcome"] == "false_pos" for x in crow),
                         false_pos_ids=" ".join(x["check_id"] for x in crow if x["outcome"] == "false_pos"),
                         decoy_room1_route_pred=(r1[0]["pred_after"] if r1 else "n/a"),
                         n_pred_changes=len(parsed["changes"]) if parsed["ok"] else 0, n_checks=e["n_checks"],
                         room2_route_before=e["room2_route_before"], notes=parsed.get("notes", ""),
                         **S.attempt_totals(p)))
    return rows


def summarize(rows):
    out = {}
    for cond in CONDS:
        r = [x for x in rows if x["decoy"] == cond]
        out[cond] = dict(far_side_recall=S.prop(sum(x["far_side_hit"] for x in r), len(r)),
                         misses=sum(not x["far_side_hit"] for x in r), false_pos=sum(x["false_pos"] for x in r),
                         thinking_tokens_mean=round(sum(x["thinking_tokens"] or 0 for x in r) / len(r), 1),
                         output_tokens_mean=round(sum(x["output_tokens"] or 0 for x in r) / len(r), 1),
                         input_tokens_total_mean=round(sum(x["input_tokens_total"] or 0 for x in r) / len(r), 1),
                         latency_s_mean=round(sum(x["latency_s"] or 0 for x in r) / len(r), 2),
                         cost_usd=round(sum(x["cost_usd"] or 0 for x in r), 4))
    key = {(x["scene"], x["rep"], x["decoy"]): x["far_side_hit"] for x in rows}
    pairs = [(key[(s, rp, "decoy_registered")], key[(s, rp, "decoy_absent")]) for s in SCENES for rp in (1, 2)
             if (s, rp, "decoy_registered") in key and (s, rp, "decoy_absent") in key]
    out["paired_absent_minus_registered"] = dict(
        S.paired_diff([b for a, b in pairs], [a for a, b in pairs]),
        note="paired over (scene, repeat); a = decoy_absent, b = decoy_registered; descriptive only")
    out["additional_misses_registered_vs_absent"] = out["decoy_registered"]["misses"] - out["decoy_absent"]["misses"]
    out["per_scene"] = {s: {SHORT[c]: [key.get((s, rp, c)) for rp in (1, 2)] for c in CONDS} for s in SCENES}
    tk = {(x["scene"], x["rep"], x["decoy"]): x["thinking_tokens"] or 0 for x in rows}
    diffs = [tk[(s, rp, "decoy_registered")] - tk[(s, rp, "decoy_absent")] for s in SCENES for rp in (1, 2)
             if (s, rp, "decoy_registered") in tk and (s, rp, "decoy_absent") in tk]
    out["thinking_tokens_paired_reg_minus_abs"] = dict(n=len(diffs), values=diffs,
                                                       mean=round(sum(diffs) / len(diffs), 1) if diffs else None)
    return out


def run():
    rows = score_calls(S.load(DATA / "decoy_truth.json"), S.load(DATA / "decoy_calls.json")["calls"])
    return rows, summarize(rows)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    rows, summ = run()
    if a.out:
        S.write_csv(Path(a.out) / "decoy_scores.csv", rows)
        S.dump(Path(a.out) / "decoy_summary.json", summ)
    for cond in CONDS:
        p = summ[cond]["far_side_recall"]
        print(f"{cond}: far-side recall {p['num']}/{p['den']}, false positives {summ[cond]['false_pos']}")
    if a.check:
        return 1 if same_numbers.check(summ, HERE / "decoy_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
