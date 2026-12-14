"""Score the multi-layer probe (Probe M) from the stored replies; no model call.

  python supplementary/full_state_pilots/score_multilayer.py [--out DIR] [--check]

Probe M uses its own 3D kernel (walls, slabs, beams, columns, ducts, air terminals and plenum bays on several storeys);
its truth is stored in data/multilayer_truth.json. The scoring universe of a call is every pre-edit check instance
of the edit (no Probe M edit creates or removes a check); a check the reply does not list is predicted unchanged.
Strata are never pooled:
  primary   8 matched pairs x {3D multi-layer item, 2D single-layer twin}; exactly 1 flip per edit, so check-level
            recall equals edit-level recall; paired 3D - 2D difference over the 8 pairs;
  control   6 harmless edits (0 flips): false-positive rate = calls with >= 1 predicted change / 6, also split into the
            plan-overlap / z-separated configurations (3) and the near misses (3);
  cascade   2 edits with 3 flips each (descriptive, own denominator).
The stored replies are the 24 GEO calls (the REL calls were planned but not run); REL cells are empty.

Outputs (with --out): multilayer_scores.csv, multilayer_check_scores.csv, multilayer_summary.json. --check compares the
summary with the shipped multilayer_summary.json. Paper numbers: GEO edit recall 3D 7/8, 2D 8/8, and 0/6 control
calls with a false positive.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotkit import DATA, HERE  # noqa: E402
from pilotkit import parse as pr  # noqa: E402
from pilotkit import scoring as S  # noqa: E402
import same_numbers  # noqa: E402

CONDS = ("GEO", "REL")
PAIR_IDS = tuple(f"P{i}" for i in range(1, 9))


def responses(calls):
    """{call_id: dict(response, telemetry)} for every call with a stored reply. Raises ValueError when a stored
    prompt does not match its sha256."""
    out = {}
    for c in calls:
        if hashlib.sha256(c["prompt"].encode("utf-8")).hexdigest() != c["prompt_sha256"]:
            raise ValueError(f"{c['call_id']}: prompt does not match its sha256")
        if "attempts" not in c:
            continue
        att = c["attempts"]
        last = att[-1] if att else {}
        out[c["call_id"]] = dict(
            response=c.get("response"), interface_failure=None if c.get("response") is not None else "no_response",
            input_tokens_total=last.get("input_tokens_total"), output_tokens=last.get("output_tokens"),
            thinking_tokens=last.get("thinking_tokens"),
            latency_s=sum(float(a.get("latency_s") or 0) for a in att) if att else None,
            cost_usd=sum(float(a.get("cost_usd") or 0) for a in att) if att else None)
    return out


def score_call(rec, response, interface_failure=None):
    """-> (parsed, rows); one row per pre-edit check instance always"""
    truth = rec["truth"]
    parsed = pr.parse_3d(response or "", list(truth))
    if response is None:
        parsed = dict(parsed, ok=False, error=interface_failure or "no_response")
    rows = []
    for cid, t in sorted(truth.items()):
        base = dict(check_id=cid, family=t["family"], truth_before=t["before"], truth_after=t["after"],
                    truth_changed=t["changed"], rel_relevant=t["rel_relevant"])
        if not parsed["ok"]:
            rows.append(dict(base, pred_after="", before_field_mismatch=False, outcome="unparseable", correct=False))
            continue
        pb = parsed["changes"].get(cid)
        pred_after = pb[1] if pb else t["before"]
        p_changed = pred_after != t["before"]
        if t["changed"] and pred_after == t["after"]:
            outcome = "hit"
        elif t["changed"] and not p_changed:
            outcome = "miss"
        elif t["changed"]:
            outcome = "wrong_status"
        elif p_changed:
            outcome = "false_pos"
        else:
            outcome = "correct_unchanged"
        rows.append(dict(base, pred_after=pred_after, before_field_mismatch=bool(pb and pb[0] != t["before"]),
                         outcome=outcome, correct=outcome not in S.ERR))
    return parsed, rows


def call_summary(parsed, rows):
    ok = parsed["ok"]
    flips = [x for x in rows if x["truth_changed"]]
    r = dict(scoreable=ok, parse_error=parsed["error"], n_entry_errors=len(parsed["entry_errors"]),
             n_pred_changes=len(parsed["changes"]) if ok else 0, n_universe=len(rows),
             n_flips=len(flips), flips_hit=sum(x["outcome"] == "hit" for x in flips),
             all_flips_hit=bool(flips) and all(x["outcome"] == "hit" for x in flips),
             false_pos=sum(x["outcome"] == "false_pos" for x in rows),
             any_false_pos=any(x["outcome"] == "false_pos" for x in rows),
             exact=ok and all(x["correct"] for x in rows),
             before_field_mismatches=sum(x["before_field_mismatch"] for x in rows),
             all_unchanged=ok and not parsed["changes"])
    r["strict_exact"] = r["exact"] and r["n_entry_errors"] == 0 and r["before_field_mismatches"] == 0
    return r


def collect(bank, calls, resp):
    call_rows, check_rows = [], []
    for c in calls:
        if c["call_id"] not in resp:
            continue
        rec = bank[c["edit"]]
        x = resp[c["call_id"]]
        parsed, rows = score_call(rec, x.get("response"), x.get("interface_failure"))
        base = dict(call_id=c["call_id"], edit=rec["id"], stratum=rec["stratum"], dim=rec["dim"], pair=rec["pair"],
                    control_type=rec.get("control_type"), cond=c["cond"], scene=rec["scene"],
                    **{k: x.get(k) for k in ("input_tokens_total", "output_tokens", "thinking_tokens", "latency_s",
                                             "cost_usd")})
        call_rows.append(dict(base, **call_summary(parsed, rows)))
        for y in rows:
            check_rows.append(dict(call_id=c["call_id"], edit=rec["id"], stratum=rec["stratum"], dim=rec["dim"],
                                   pair=rec["pair"], cond=c["cond"], **y))
    return call_rows, check_rows


def paired_diff(xs, ys):
    """paired a - b, Newcombe (1998b) method 10, without the plain-phi column"""
    out = S.paired_diff(xs, ys, uncorrected=False)
    if not out["n_pairs"]:
        out.pop("rho")
    return out


def summarize(call_rows, check_rows):
    out = dict(note="strata are never pooled; unparseable replies = 0 detections, never substantive errors; all "
                    "intervals descriptive (small N)")
    calls = {(r["edit"], r["cond"]): r for r in call_rows}

    def dist(vals):
        return S.dist(vals, digits=2, with_sum=False)
    out["primary"] = {}
    for cond in CONDS:
        for dim in (3, 2):
            rs = [r for r in call_rows if r["stratum"] == "primary" and r["dim"] == dim and r["cond"] == cond]
            out["primary"][f"{dim}D/{cond}"] = dict(
                edit_recall=S.prop(sum(r["all_flips_hit"] for r in rs), len(rs)),
                check_recall=S.prop(sum(r["flips_hit"] for r in rs), sum(r["n_flips"] for r in rs)),
                strict_exact=S.prop(sum(r["strict_exact"] for r in rs), len(rs)),
                substantive_misses=sum(r["scoreable"] and not r["all_flips_hit"] for r in rs),
                calls_with_false_pos=sum(r["any_false_pos"] for r in rs),
                false_pos_checks=sum(r["false_pos"] for r in rs),
                unscoreable=sum(not r["scoreable"] for r in rs), parseable=sum(r["scoreable"] for r in rs),
                calls=len(rs))
    out["twin_gap"] = {}
    for cond in CONDS:
        keys = [p for p in PAIR_IDS if (f"{p}_3D", cond) in calls and (f"{p}_2D", cond) in calls]
        out["twin_gap"][cond] = dict(
            paired_diff([calls[(f"{p}_3D", cond)]["all_flips_hit"] for p in keys],
                        [calls[(f"{p}_2D", cond)]["all_flips_hit"] for p in keys]),
            direction="3D minus 2D twin (negative = multi-layer edits recalled less often)", pairs=keys,
            per_pair={p: dict(hit_3d=calls[(f"{p}_3D", cond)]["all_flips_hit"],
                              hit_2d=calls[(f"{p}_2D", cond)]["all_flips_hit"]) for p in keys})
    out["controls"] = {}
    for cond in CONDS:
        rs = [r for r in call_rows if r["stratum"] == "control" and r["cond"] == cond]
        c1 = [r for r in rs if r["control_type"] == "C1_plan_overlap_z_separated"]
        nm = [r for r in rs if r["control_type"] == "near_miss"]
        out["controls"][cond] = dict(
            fp_rate=S.prop(sum(r["any_false_pos"] for r in rs), len(rs)),
            c1_plan_overlap_fp_rate=S.prop(sum(r["any_false_pos"] for r in c1), len(c1)),
            near_miss_fp_rate=S.prop(sum(r["any_false_pos"] for r in nm), len(nm)),
            false_pos_checks=sum(r["false_pos"] for r in rs), unscoreable=sum(not r["scoreable"] for r in rs),
            per_edit={r["edit"]: r["any_false_pos"] for r in rs})
    out["cascade"] = {}
    for cond in CONDS:
        rs = [r for r in call_rows if r["stratum"] == "cascade" and r["cond"] == cond]
        out["cascade"][cond] = dict(check_recall=S.prop(sum(r["flips_hit"] for r in rs), sum(r["n_flips"] for r in rs)),
                                    edit_recall=S.prop(sum(r["all_flips_hit"] for r in rs), len(rs)),
                                    false_pos_checks=sum(r["false_pos"] for r in rs),
                                    note="descriptive stratum, separate denominator")
    flips = {}
    for x in check_rows:
        if x["truth_changed"]:
            flips.setdefault((x["edit"], x["check_id"]), {})[x["cond"]] = x
    out["rel_minus_geo"] = {}
    for name, pred in (("legit_relation_subset", lambda x: x["rel_relevant"]),
                       ("geometric_subset", lambda x: not x["rel_relevant"]),
                       ("all_primary_3D", lambda x: x["stratum"] == "primary" and x["dim"] == 3),
                       ("all_primary_2D", lambda x: x["stratum"] == "primary" and x["dim"] == 2)):
        keys = sorted(k for k, v in flips.items() if set(v) == set(CONDS) and pred(v["GEO"]))
        out["rel_minus_geo"][name] = dict(
            paired_diff([flips[k]["REL"]["outcome"] == "hit" for k in keys],
                        [flips[k]["GEO"]["outcome"] == "hit" for k in keys]),
            direction="REL minus GEO", items=[f"{e}|{c}" for e, c in keys])
    out["rel_minus_geo"]["note"] = ("only legit_relation_subset is an interface-lift estimate; geometric_subset has no "
                                    "relation-encoded decision (REL lists no intersection output)")
    out["telemetry"] = {cond: dict(input_tokens_total=dist(r["input_tokens_total"] for r in call_rows if r["cond"] == cond),
                                   thinking_tokens=dist(r["thinking_tokens"] for r in call_rows if r["cond"] == cond),
                                   output_tokens=dist(r["output_tokens"] for r in call_rows if r["cond"] == cond),
                                   latency_s=dist(r["latency_s"] for r in call_rows if r["cond"] == cond))
                        for cond in CONDS}
    out["telemetry_by_dim_geo"] = {f"{d}D": dist(r["thinking_tokens"] for r in call_rows if r["stratum"] == "primary"
                                                 and r["dim"] == d and r["cond"] == "GEO") for d in (3, 2)}
    out["substantive_errors_for_review"] = [
        {k: x[k] for k in ("call_id", "edit", "stratum", "dim", "cond", "check_id", "family", "truth_before",
                           "truth_after", "pred_after", "outcome")}
        for x in check_rows if x["outcome"] in S.ERR]
    return out


def run():
    calls = S.load(DATA / "multilayer_calls.json")["calls"]
    call_rows, check_rows = collect(S.load(DATA / "multilayer_truth.json"), calls, responses(calls))
    return call_rows, check_rows, summarize(call_rows, check_rows)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    call_rows, check_rows, summ = run()
    if a.out:
        S.write_csv(Path(a.out) / "multilayer_scores.csv", call_rows)
        S.write_csv(Path(a.out) / "multilayer_check_scores.csv", check_rows)
        S.dump(Path(a.out) / "multilayer_summary.json", summ)
    for k in ("3D/GEO", "2D/GEO"):
        p = summ["primary"][k]["edit_recall"]
        print(f"{k}: edit recall {p['num']}/{p['den']}")
    c = summ["controls"]["GEO"]["fp_rate"]
    print(f"GEO controls with a false positive: {c['num']}/{c['den']}")
    if a.check:
        return 1 if same_numbers.check(summ, HERE / "multilayer_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
