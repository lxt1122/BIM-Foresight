"""Score the scale probe (Probe S) from the stored replies; no model call.

  python supplementary/full_state_pilots/score_scale.py [--out DIR] [--check]

Four procedural buildings of 3, 6, 12 and 18 rooms (MR03, MR06, MR12, MR18; every check passes at baseline, R7
registered on every room), four edits each, scored under GEO and REL (32 calls):
  fan_end   damaging  Wall-Ext-E dx +0.20: every corridor's exit anchor moves east -> route_distance flips on the west
                      room of every room band (2 / 2 / 4 / 6 flips);
  fan_side  damaging  north wall of one corridor dy +0.20: the corridor centreline moves 0.10 -> both west rooms of that
                      corridor flip route_distance, plus the tight north room's room_area (3 flips);
  join_cut  damaging  partition between the west and middle room dx -0.10 -> the west room's window loses its edge
                      clearance (opening_fit, 1 flip);
  near_miss control   Wall-Ext-E dx +0.05: every near-threshold route rises to 7.962-7.988 m (< 8.0) -> 0 flips.

Outputs (with --out): scale_scores.csv, scale_check_scores.csv, scale_summary.json. --check compares the summary
with the shipped scale_summary.json. Paper numbers: 22/24 damaging edits with every flip found (edit-level recall over
the four scales x GEO and REL) and 0/8 near-miss control calls with a false positive.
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

SCALES = (3, 6, 12, 18)
CONDS = ("GEO", "REL")


def score_calls(bank, calls):
    rows, checks = [], []
    for p in sorted(calls, key=lambda x: x["seq"]):
        if "attempts" not in p:
            continue
        e = bank[p["edit"]]
        parsed, crow = S.score_call(e, p.get("response"))
        ch = [x for x in crow if x["truth_changed"]]
        hits = sum(x["outcome"] == "hit" for x in ch)
        fp = sum(x["outcome"] == "false_pos" for x in crow)
        rows.append(dict(call_id=p["call_id"], edit=e["id"], scale=e.get("scale"), kind=e.get("kind"),
                         role=e.get("role"), cond=p["cond"], scene=e["scene"], n_checks=e["n_checks"],
                         n_flips_truth=len(ch), scoreable=parsed["ok"], parse_error=parsed["error"],
                         n_entry_errors=len(parsed["entry_errors"]), hits=hits,
                         misses=sum(x["outcome"] == "miss" for x in ch),
                         wrong_status=sum(x["outcome"] == "wrong_status" for x in ch),
                         false_pos=fp, n_pred_changes=len(parsed["changes"]) if parsed["ok"] else 0,
                         edit_full_recall=(parsed["ok"] and len(ch) > 0 and hits == len(ch)) if ch else None,
                         control_clean=(parsed["ok"] and fp == 0) if not ch else None,
                         missed=" ".join(x["check_id"] for x in ch if x["outcome"] != "hit"),
                         false_pos_ids=" ".join(x["check_id"] for x in crow if x["outcome"] == "false_pos"),
                         notes=parsed.get("notes", ""), **S.attempt_totals(p)))
        flips = {f["check"]: f for f in e.get("flips", [])}
        for x in crow:
            if x["truth_changed"] or x["outcome"] != "correct_unchanged":
                checks.append(dict(call_id=p["call_id"], edit=e["id"], scale=e.get("scale"), kind=e.get("kind"),
                                   cond=p["cond"], check_id=x["check_id"], family=x["family"],
                                   subject=flips.get(x["check_id"], {}).get("subject", ""),
                                   mechanism=flips.get(x["check_id"], {}).get("mechanism", ""),
                                   truth_before=x["truth_before"], truth_after=x["truth_after"],
                                   pred_after=x["pred_after"], outcome=x["outcome"], error_tag=x["error_tag"]))
    return rows, checks


def summarize(rows, checks):
    out = {}
    for n in SCALES:
        for cond in CONDS:
            r = [x for x in rows if x["scale"] == n and x["cond"] == cond]
            d = [x for x in r if x["role"] == "damaging"]
            cl = [x for x in r if x["role"] == "control"]
            n_fl = sum(x["n_flips_truth"] for x in d)
            out[f"{n}/{cond}"] = dict(
                calls=len(r), unscoreable=sum(not x["scoreable"] for x in r), n_checks=r[0]["n_checks"] if r else None,
                check_level_recall=S.prop(sum(x["hits"] for x in d), n_fl),
                edit_level_recall=S.prop(sum(bool(x["edit_full_recall"]) for x in d), len(d)),
                fp_on_damaging=sum(x["false_pos"] for x in d),
                near_miss_fp_checks=sum(x["false_pos"] for x in cl),
                near_miss_calls_with_fp=sum(x["false_pos"] > 0 for x in cl),
                input_tokens_total_mean=round(sum(x["input_tokens_total"] or 0 for x in r) / len(r), 1) if r else None,
                output_tokens_sum=sum(x["output_tokens"] or 0 for x in r),
                thinking_tokens_mean=round(sum(x["thinking_tokens"] or 0 for x in r) / len(r), 1) if r else None,
                latency_s_mean=round(sum(x["latency_s"] or 0 for x in r) / len(r), 2) if r else None,
                cost_usd=round(sum(x["cost_usd"] or 0 for x in r), 4))
            if n == 18:
                out[f"{n}/{cond}"]["by_kind"] = {x["kind"]: f"{x['hits']}/{x['n_flips_truth']} fp={x['false_pos']}"
                                                 for x in r}
    for n in SCALES:
        g, rl = out.get(f"{n}/GEO"), out.get(f"{n}/REL")
        if g and rl and g["check_level_recall"]["den"] and rl["check_level_recall"]["den"]:
            out[f"{n}/REL-GEO"] = dict(
                check=round(rl["check_level_recall"]["value"] - g["check_level_recall"]["value"], 4),
                edit=round(rl["edit_level_recall"]["value"] - g["edit_level_recall"]["value"], 4))
    out["mechanism_recall"] = {}
    for cond in CONDS:
        for mech in sorted({x["mechanism"] for x in checks if x["mechanism"]}):
            sub = [x for x in checks if x["cond"] == cond and x["mechanism"] == mech
                   and x["truth_before"] != x["truth_after"]]
            out["mechanism_recall"][f"{cond}/{mech}"] = S.prop(sum(x["outcome"] == "hit" for x in sub), len(sub))
    out["totals"] = dict(calls=len(rows), cost_usd=round(sum(x["cost_usd"] or 0 for x in rows), 4),
                         latency_s=round(sum(x["latency_s"] or 0 for x in rows), 1))
    return out


def run():
    bank = S.load(DATA / "scale_truth.json")
    rows, checks = score_calls(bank, S.load(DATA / "scale_calls.json")["calls"])
    return rows, checks, summarize(rows, checks)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    rows, checks, summ = run()
    if a.out:
        S.write_csv(Path(a.out) / "scale_scores.csv", rows)
        S.write_csv(Path(a.out) / "scale_check_scores.csv", checks)
        S.dump(Path(a.out) / "scale_summary.json", summ)
    cells = [summ[f"{n}/{c}"] for n in SCALES for c in CONDS]
    ctl = [x for x in rows if x["role"] == "control"]
    print(f"3-18 rooms, GEO and REL: {sum(g['edit_level_recall']['num'] for g in cells)}/"
          f"{sum(g['edit_level_recall']['den'] for g in cells)} damaging edits fully found; "
          f"{sum(x['false_pos'] > 0 for x in ctl)}/{len(ctl)} near-miss controls with a false positive")
    if a.check:
        return 1 if same_numbers.check(summ, HERE / "scale_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
