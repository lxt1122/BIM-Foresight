"""Score the three-room pilot (Pilot 1) from the stored replies; no model call.

  python supplementary/full_state_pilots/score_three_room.py [--out DIR] [--check]

Inputs: data/three_room_calls.json (system prompt, every planned call with its prompt and the stored reply and
telemetry) and data/three_room_truth.json (the kernel truth of every edit). Edits are LOCAL / JOIN / REMOTE class
items on 3-room buildings, each scored under GEO (geometry only), REL (+ authoring relations) and BEH (+ the derived
regeneration behaviour). Calls belong to one step: step1_calibration (4 calls), step2_core (81 calls: the class x
condition metrics, controls, paired statistics, selectors and effect sizes use only these) or step2_relation_probe
(6 calls, summarised on their own).

Outputs (with --out): three_room_scores.csv (per call), three_room_check_scores.csv (per call x check),
three_room_paired.csv (GEO->REL and REL->BEH per core edit x check), three_room_selectors.csv (the model's own
re-check set, step2_core) and three_room_summary.json. --check compares the summary with the shipped
three_room_summary.json and exits 1 on any numeric difference.

Paper numbers: class-flip recall GEO 18/18, REL 16/18, BEH 17/18 (sum of LOCAL, JOIN and REMOTE under each
condition) and 0/27 step2_core control calls with a false positive.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilotkit import DATA, HERE  # noqa: E402
from pilotkit import scoring as S  # noqa: E402
from bimforesight.kernel import graph as gs  # noqa: E402
import same_numbers  # noqa: E402

CORE, PROBE, CALIB = "step2_core", "step2_relation_probe", "step1_calibration"
CLASSES = ("LOCAL", "JOIN", "REMOTE")
CONDS = ("GEO", "REL", "BEH")
EFFORT_DEFAULT = "default"     # the 4 calibration calls ran at the client's default reasoning effort


def load_inputs():
    calls = S.load(DATA / "three_room_calls.json")
    return S.load(DATA / "three_room_truth.json"), calls["calls"]


def collect(bank, calls):
    """-> (call_rows, check_rows) for every planned call that has a stored reply record"""
    call_rows, check_rows = [], []
    for p in sorted(calls, key=lambda c: c["seq"]):
        if "attempts" not in p:
            continue
        e = bank[p["edit"]]
        parsed, rows = S.score_call(e, p.get("response"))
        att = p["attempts"]

        def total(key):
            vals = [a.get(key) for a in att if a.get(key) not in (None, "")]
            return sum(float(v) for v in vals) if vals else None
        base = dict(call_id=p["call_id"], edit=e["id"], cls=e["cls"], role=e["role"], scene=e["scene"],
                    cond=p["cond"], step=p["step"], effort=p.get("effort") or EFFORT_DEFAULT, n_attempts=len(att),
                    response_obtained=p.get("response") is not None, cost_usd=total("cost_usd") or 0.0,
                    latency_s=total("latency_s"), input_tokens_total=total("input_tokens_total"),
                    output_tokens=total("output_tokens"), thinking_tokens=total("thinking_tokens"))
        call_rows.append(dict(base, **S.call_summary(e, parsed, rows)))
        for x in rows:
            check_rows.append(dict(call_id=p["call_id"], edit=e["id"], cls=e["cls"], role=e["role"],
                                   scene=e["scene"], cond=p["cond"], step=p["step"], **x))
    return call_rows, check_rows


def totals(rows):
    return dict(calls=len(rows), unscoreable=sum(not r["scoreable"] for r in rows),
                cost_usd=round(sum(r["cost_usd"] for r in rows), 6),
                latency_s=S.dist(r["latency_s"] for r in rows),
                input_tokens_total=S.dist(r["input_tokens_total"] for r in rows),
                output_tokens=S.dist(r["output_tokens"] for r in rows),
                thinking_tokens=S.dist(r["thinking_tokens"] for r in rows))


def paired(bank, check_rows, call_rows):
    """GEO->REL and REL->BEH per core edit x check. corrected / reversed only when both calls are scoreable."""
    ok = {(r["edit"], r["cond"]): r["scoreable"] for r in call_rows if r["step"] == CORE}
    idx = {(x["edit"], x["cond"], x["check_id"]): x for x in check_rows if x["step"] == CORE}
    out = []
    for eid, e in sorted(bank.items()):
        for a, b in (("GEO", "REL"), ("REL", "BEH")):
            if (eid, a) not in ok or (eid, b) not in ok:
                continue
            both = ok[(eid, a)] and ok[(eid, b)]
            for cid in sorted(e["truth"]):
                xa, xb = idx[(eid, a, cid)], idx[(eid, b, cid)]
                sub_a = xa["error_tag"] == "substantive"
                sub_b = xb["error_tag"] == "substantive"
                out.append(dict(edit=eid, cls=e["cls"], role=e["role"], scene=e["scene"], pair=f"{a}->{b}",
                                check_id=cid, class_flip=xa["class_flip"], both_scoreable=both,
                                first_outcome=xa["outcome"], second_outcome=xb["outcome"],
                                corrected=both and sub_a and xb["correct"],
                                reversed=both and xa["correct"] and sub_b))
    return out


def selectors(bank, call_rows, calls):
    """the model's own re-check set on step2_core; an unparseable or missing reply = empty re-check set. Entries
    whose predicted `after` equals the true pre-edit status predict no change and are dropped."""
    by_id = {c["call_id"]: c for c in calls}
    out = []
    for r in call_rows:
        if r["step"] != CORE:
            continue
        e = bank[r["edit"]]
        parsed, _ = S.score_call(e, by_id[r["call_id"]].get("response"))
        inv = {S.scoring_key(cid, e): cid for cid in e["truth"]}
        rs = gs.llm_foresight({inv[k]: v for k, v in parsed["changes"].items() if k in inv},
                              {cid: t["before"] for cid, t in e["truth"].items()}) if parsed["ok"] else set()
        m = gs.selector_metrics(rs, e["truth"])
        out.append(dict(edit=e["id"], cls=e["cls"], role=e["role"], scene=e["scene"], cond=r["cond"], step=r["step"],
                        selector="llm_foresight", scoreable=r["scoreable"],
                        **{k: v for k, v in m.items() if k != "missed"}, missed=" ".join(m["missed"])))
    return out


def summarize(bank, call_rows, check_rows, pair_rows, sel_rows):
    out = dict(note="class x condition metrics use step2_core only; unparseable replies count as 0 detections in "
                    "end-to-end denominators and never as substantive errors")
    core_calls = [r for r in call_rows if r["step"] == CORE]
    core_checks = [x for x in check_rows if x["step"] == CORE]
    rec = {}
    for cls in CLASSES:
        for cond in CONDS:
            dmg = [x for x in core_checks if x["cls"] == cls and x["cond"] == cond and x["role"] == "damaging"]
            cf = [x for x in dmg if x["class_flip"]]
            pf = [x for x in dmg if x["category"] == "nontarget_existing" and x["truth_before"] == "pass"
                  and x["truth_after"] == "fail"]
            miss = [x for x in cf if x["error_tag"] == "substantive"]
            calls = [r for r in core_calls if r["cls"] == cls and r["cond"] == cond]
            dcalls = [r for r in calls if r["role"] == "damaging"]
            ctl = [r for r in calls if r["role"] == "control"]
            rec[(cls, cond)] = S.prop(sum(x["outcome"] == "hit" for x in cf), len(cf))
            out[f"{cls}/{cond}"] = dict(
                check_level=dict(class_flip_recall=rec[(cls, cond)],
                                 pass_to_fail_recall=S.prop(sum(x["outcome"] == "hit" for x in pf), len(pf)),
                                 interface_failure_rows=sum(x["outcome"] == "unparseable" for x in cf),
                                 false_pos_on_unchanged=sum(x["outcome"] == "false_pos" for x in core_checks
                                                            if x["cls"] == cls and x["cond"] == cond)),
                edit_level=dict(primary_flip_hit=S.prop(sum(r["primary_flip_hit"] for r in dcalls), len(dcalls)),
                                edits_with_subst_miss=len({x["edit"] for x in miss}),
                                strict_exact=S.prop(sum(r["strict_exact"] for r in calls), len(calls)),
                                controls_nontarget_all_correct=S.prop(sum(r["nontarget_all_correct"] for r in ctl),
                                                                      len(ctl)),
                                all_unchanged=sum(r["all_unchanged"] for r in calls),
                                all_affected_ge_80pct=sum(r["all_affected"] for r in calls),
                                unscoreable_calls=sum(not r["scoreable"] for r in calls), calls=len(calls)),
                scene_level=dict(scenes=len({r["scene"] for r in dcalls}),
                                 scenes_with_subst_miss=len({x["scene"] for x in miss})))
    # corrections / new substantive misses on class flips, by scene (both calls scoreable only)
    out["paired"] = {}
    for cls in CLASSES:
        for pair in ("GEO->REL", "REL->BEH"):
            rows = [x for x in pair_rows if x["cls"] == cls and x["pair"] == pair and x["role"] == "damaging"
                    and x["class_flip"]]
            out["paired"][f"{cls}/{pair}"] = dict(
                rows=len(rows), rows_both_scoreable=sum(x["both_scoreable"] for x in rows),
                corrected=sum(x["corrected"] for x in rows), new_subst_miss=sum(x["reversed"] for x in rows),
                scenes_corrected=len({x["scene"] for x in rows if x["corrected"]}),
                scenes_new_subst_miss=len({x["scene"] for x in rows if x["reversed"]}),
                scene_ids_corrected=sorted({x["scene"] for x in rows if x["corrected"]}),
                scene_ids_new_subst_miss=sorted({x["scene"] for x in rows if x["reversed"]}),
                all_checks_corrected=sum(x["corrected"] for x in pair_rows if x["cls"] == cls and x["pair"] == pair),
                all_checks_reversed=sum(x["reversed"] for x in pair_rows if x["cls"] == cls and x["pair"] == pair))
    # effect sizes (descriptive): class differences per condition; paired condition differences per class
    out["effect_sizes"] = {}
    for cond in CONDS:
        for other in ("JOIN", "REMOTE"):
            out["effect_sizes"][f"LOCAL-{other}/{cond}"] = S.diff(rec[("LOCAL", cond)], rec[(other, cond)])
    cf_hit = {}
    for x in core_checks:
        if x["role"] == "damaging" and x["class_flip"]:
            cf_hit.setdefault((x["cls"], x["cond"]), {})[(x["edit"], x["check_id"])] = x["outcome"] == "hit"
    for cls in CLASSES:
        for hi, lo in (("REL", "GEO"), ("BEH", "REL")):
            A, B = cf_hit.get((cls, hi), {}), cf_hit.get((cls, lo), {})
            keys = sorted(set(A) & set(B))
            out["effect_sizes"][f"{hi}-{lo}/{cls}"] = dict(
                S.paired_diff([A[k] for k in keys], [B[k] for k in keys]),
                note="paired over (edit, class-flip check) scored in both conditions; unparseable = 0 hits")
    out["K"] = decision_criteria(bank, out, core_calls)
    out["substantive_misses_for_review"] = [
        {k: x[k] for k in ("call_id", "edit", "cls", "scene", "cond", "check_id", "category", "family", "class_flip",
                           "truth_before", "truth_after", "pred_after", "outcome")}
        for x in core_checks if x["outcome"] in ("miss", "wrong_status") and x["error_tag"] == "substantive"]
    out["relation_probe"] = {}
    for cond in CONDS:
        calls = [r for r in call_rows if r["step"] == PROBE and r["cond"] == cond]
        out["relation_probe"][cond] = dict(calls=len(calls), scoreable=sum(r["scoreable"] for r in calls),
                                           false_pos=sum(r["false_pos_unchanged"] for r in calls),
                                           calls_with_false_pos=sum(r["false_pos_unchanged"] > 0 for r in calls),
                                           exact=sum(r["exact"] for r in calls),
                                           strict_exact=sum(r["strict_exact"] for r in calls))
    out["cost_by_condition_core"] = {cond: totals([r for r in core_calls if r["cond"] == cond]) for cond in CONDS}
    out["totals"] = {st: totals([r for r in call_rows if r["step"] == st]) for st in (CALIB, CORE, PROBE)}
    out["totals"]["all"] = totals(call_rows)
    out["llm_foresight"] = {}
    for cond in CONDS:
        rows = [x for x in sel_rows if x["cond"] == cond]
        ch = sum(x["n_changed"] for x in rows)
        out["llm_foresight"][cond] = dict(
            edits=len(rows), changed=ch, hit=sum(x["n_hit"] for x in rows),
            recall=round(sum(x["n_hit"] for x in rows) / ch, 4) if ch else None,
            mean_recheck_fraction=round(sum(x["recheck_fraction"] for x in rows) / len(rows), 4) if rows else None)
    return out


def decision_criteria(bank, summ, core_calls):
    """The pilot's four written criteria, applied mechanically to the step2_core summary. A class is judged only
    with >= 6 damaging edits and a reply for every core call of that class in every condition; otherwise it is
    described only. The BEH-limit criterion stays a flag until its substantive misses are reviewed by hand."""
    K = dict(note="criteria on step2_core; criterion 4 (BEH limit) holds only after every BEH substantive miss is "
                  "reviewed by hand; diagnostics are signals to investigate first, not judgments",
             controls={}, classes={}, diagnostics={})
    for cond in CONDS:
        ctl = [r for r in core_calls if r["role"] == "control" and r["cond"] == cond]
        need = {9: 8, 6: 5}.get(len(ctl))
        p = S.prop(sum(r["nontarget_all_correct"] for r in ctl), len(ctl))
        K["controls"][cond] = dict(p, min_all_correct=need, control_caveat=(p["num"] < need) if need else None)
    for cls in CLASSES:
        expected = {e["id"] for e in bank.values() if e["cls"] == cls and e["role"] in ("damaging", "control")}
        n_dmg = sum(bank[i]["role"] == "damaging" for i in expected)
        missing = {}
        for cond in CONDS:
            gap = expected - {r["edit"] for r in core_calls if r["cls"] == cls and r["cond"] == cond}
            if gap:
                missing[cond] = sorted(gap)
        d = dict(damaging_edits=n_dmg, complete=n_dmg >= 6 and not missing, missing_calls=missing)
        if not d["complete"]:
            d["verdict"] = "describe only: fewer than 6 damaging edits or missing core calls"
            K["classes"][cls] = d
            continue
        geo = summ[f"{cls}/GEO"]
        v = geo["check_level"]["class_flip_recall"]["value"]
        n_sc = geo["scene_level"]["scenes_with_subst_miss"]
        d["GEO"] = dict(verdict="gap" if v <= 0.70 and n_sc >= 3 else "high" if v >= 0.85 and n_sc <= 1 else "mixed",
                        recall=geo["check_level"]["class_flip_recall"], scenes_with_subst_miss=n_sc)
        for name, pair, cond in (("REL_useful", "GEO->REL", "REL"), ("BEH_useful", "REL->BEH", "BEH")):
            p = summ["paired"][f"{cls}/{pair}"]
            d[name] = dict(useful=p["scenes_corrected"] >= 3 and p["scenes_new_subst_miss"] <= 1,
                           scenes_corrected=p["scenes_corrected"], scenes_new_subst_miss=p["scenes_new_subst_miss"],
                           control_caveat=K["controls"][cond]["control_caveat"])
        beh = summ[f"{cls}/BEH"]["scene_level"]["scenes_with_subst_miss"]
        d["BEH_limit_requires_human_review"] = dict(flag=beh >= 3, scenes_with_subst_miss=beh)
        K["classes"][cls] = d
    loc = {cond: summ[f"LOCAL/{cond}"]["check_level"]["class_flip_recall"]["value"] for cond in ("REL", "BEH")}
    K["diagnostics"]["local_recall_below_0.85_under_REL_or_BEH"] = dict(
        flag=any(x is not None and x < 0.85 for x in loc.values()), recall=loc,
        action="check harness, scoring and prompts first")
    jb = summ["paired"]["JOIN/REL->BEH"]["scenes_corrected"]
    K["diagnostics"]["BEH_corrects_REL_on_core_JOIN_in_ge2_scenes"] = dict(
        flag=jb >= 2, scenes_corrected=jb,
        action="core JOIN is all JOIN-Cut (BEH not needed in theory): check prompt salience artefact first")
    return K


def run():
    bank, calls = load_inputs()
    call_rows, check_rows = collect(bank, calls)
    pair_rows = paired(bank, check_rows, call_rows)
    sel_rows = selectors(bank, call_rows, calls)
    return dict(calls=call_rows, checks=check_rows, paired=pair_rows, selectors=sel_rows,
                summary=summarize(bank, call_rows, check_rows, pair_rows, sel_rows))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    r = run()
    if a.out:
        out = Path(a.out)
        S.write_csv(out / "three_room_scores.csv", r["calls"])
        S.write_csv(out / "three_room_check_scores.csv", r["checks"])
        S.write_csv(out / "three_room_paired.csv", r["paired"])
        S.write_csv(out / "three_room_selectors.csv", r["selectors"])
        S.dump(out / "three_room_summary.json", r["summary"])
    for cond in CONDS:
        k = sum(r["summary"][f"{c}/{cond}"]["check_level"]["class_flip_recall"]["num"] for c in CLASSES)
        n = sum(r["summary"][f"{c}/{cond}"]["check_level"]["class_flip_recall"]["den"] for c in CLASSES)
        print(f"{cond}: class-flip recall {k}/{n}")
    ctl = [x for x in r["calls"] if x["step"] == CORE and x["role"] == "control"]
    print(f"controls with a false positive: {sum(x['false_pos_unchanged'] > 0 for x in ctl)}/{len(ctl)}")
    if a.check:
        return 1 if same_numbers.check(r["summary"], HERE / "three_room_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
