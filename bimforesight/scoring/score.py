"""Episode scorer (no model calls): one bank record + one trace -> one scores.csv row.

Per episode:
  status       completed | max_turns | truncated | content_filter | malformed_response | error; a completed episode
               whose final answer does not parse is a parse failure; a Sonnet episode with an assistant turn from
               another model is a model_mismatch failure. A failure is reported separately; under ITT (the paper's
               primary policy) an unscoreable episode is an empty prediction.
  answer       the last top-level JSON object with changed_checks (agent.prompts.parse_answer; duplicate keys reject
               it). Intervention runs first apply the extraction rule (agent.prompts.scoring_view). Entries are
               validated against the edit's check universe (the bank record's full truth); invalid entries are false
               positives with a type: malformed, unknown_subject or native_guid (a GlobalId instead of the tool id).
               A listed check whose status does not change is a false positive, whatever its direction.
  evidence     only DELIVERED tool results count (attribution.py).
  inspected    ids returned by delivered get_elements calls; inspected_fraction = |inspected| / n_elements;
               excess_inspection_ratio = |inspected| / |transitive_cone|; dump_flag = inspected_fraction > 0.50
               (localized edits only).
Intervals are Wilson 95% (episode level) and paired Newcombe (method 10); they are descriptive.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter

from bimforesight import common as T
from bimforesight.agent import prompts as PQ
from bimforesight.scoring.attribution import acquisition_sets, attribute

_UNIVERSE = {}

DUMP_FRACTION = 0.50


SIGNAL_MIN = 2


COST_CUT = 0.25


COST_EDITS_MIN = 2


DEGENERATE_SHARE = 0.50


MAX_EPISODE_FAILURES = 4          # of the 28 T-sonnet episodes; more -> low-validity


FAILURE_OF = {"max_turns": "turn_ceiling", "truncated": "truncated", "content_filter": "content_filter",
              "malformed_response": "malformed_response", "delivery_unverified": "delivery_instrumentation",
              "error": "error", "budget_abort": "budget_abort",
              "excluded": "excluded"}      # Probe H: provenance does not match the arm's identity (reported apart)


FAILURES = ("turn_ceiling", "truncated", "content_filter", "malformed_response", "delivery_instrumentation", "parse",
            "unverified_init", "model_mismatch", "error", "budget_abort")


NATIVE_GUID_POLICY = "invalid"


GUID_RE = re.compile(r"^[0-9A-Za-z_$]{22}$")


def wilson(k, n, z=1.959963984540054):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def prop(k, n):
    return dict(num=k, den=n, value=round(k / n, 4) if n else None, wilson95=wilson(k, n))


def check_universe(rec, guid_to_alias=None):
    """check universe of the edit's scene in tool-id space: {"<family>:<alias>"} from the full truth"""
    key = (rec["id"], rec["alias_file"])
    if key not in _UNIVERSE:
        g2a = guid_to_alias or T.load_aliases(rec["alias_file"])
        _UNIVERSE[key] = ({f"{t['family']}:{g2a.get(t['subject'], t['subject'])}" for t in rec["truth"].values()},
                          set(g2a))
    return _UNIVERSE[key]


def classify_entries(changed, rec, guid_to_alias=None):
    """-> (valid predictions, [(entry, type)]) under the check universe and NATIVE_GUID_POLICY"""
    universe, guids = check_universe(rec, guid_to_alias)
    valid, bad = [], []
    for cid in changed:
        sid = cid.split(":", 1)[1]
        if cid in universe:
            valid.append(cid)
        elif sid in guids or GUID_RE.match(sid):
            bad.append((cid, "native_guid"))
        else:
            bad.append((cid, "unknown_subject"))
    return valid, bad


def score_episode(rec, trace, guid_to_alias=None, field_witness=None, families=None):
    status = trace.get("status") or "error"
    if status == "completed":
        parsed = PQ.parse_answer(trace.get("final_text"), families)
        failure = None if parsed["ok"] else "parse"
    else:
        parsed = dict(ok=False, error=status, changed=[], entry_errors=[])
        failure = FAILURE_OF.get(status, "error")
    if failure is None and trace.get("runner") == "T-sonnet" and trace.get("delivery_tracking"):
        # a live T-sonnet result is scoreable only with a verified init frame and every assistant turn from the
        # requested model (claude-sonnet-5-5)
        if not trace.get("init_verified"):
            failure = "unverified_init"
        elif trace.get("delivery_problems"):          # an incomplete delivery chain never decides miss attribution
            failure = "delivery_instrumentation"
        elif trace.get("foreground_model_ok") is not True or \
                trace.get("foreground_models") != [trace.get("model_requested")]:
            failure = "model_mismatch"
    if failure is None and trace.get("foreground_model_ok") is False:
        failure = "model_mismatch"
    scoreable = failure is None
    damaging = rec["role"] == "damaging"
    truth = list(rec["status_changes_alias"])
    valid, invalid = classify_entries(parsed["changed"], rec, guid_to_alias) if scoreable else ([], [])
    malformed = [tuple(e) if isinstance(e, (list, tuple)) else (e, "malformed")
                 for e in (parsed.get("entry_errors") or [])] if scoreable else []
    invalid = malformed + invalid
    pred = valid
    hits = [c for c in truth if c in pred]
    missed = [c for c in truth if c not in pred] if scoreable else []
    fps = [c for c in pred if c not in truth]
    n_fp = len(fps) + len(invalid)
    fetched, observed, related, records = acquisition_sets(trace)
    attrib = attribute(missed, rec, trace, field_witness)
    cone = rec["transitive_cone_size"]
    n_el = rec["n_elements"]
    frac = len(fetched) / n_el if n_el else None
    localized = rec["scope"] == "localized"
    tokens = trace.get("tokens_total")
    if tokens is None and "tokens_total" not in trace:          # a runner's explicit None (unknown) stays unknown
        u = trace.get("usage_total") or {}
        tokens = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens",
                                                   "cache_read_input_tokens", "output_tokens", "prompt_tokens",
                                                   "completion_tokens"))
    flags = sorted({f["flag"] for f in trace.get("turn_flags") or []})
    u = trace.get("usage") if isinstance(trace.get("usage"), dict) else None      # Probe H contract traces only
    calls = trace.get("tool_calls") or []
    return dict(
        episode_id=trace.get("episode_id"), runner=trace.get("runner"), edit=rec["id"], scene=rec["scene"],
        kind=rec["kind"], role=rec["role"], scope=rec["scope"], cond=trace.get("cond"), repeat=trace.get("repeat"),
        status=status, failure=failure, scoreable=scoreable,
        parse_error=parsed.get("error", "") if not scoreable else "",
        n_entry_errors=len(invalid), entry_errors=" ".join(f"{e}[{t}]" for e, t in invalid),
        entry_error_types=sorted({t for _, t in invalid}), n_truth=len(truth), n_pred=len(pred),
        hits=len(hits), misses=len(missed), false_pos=n_fp,
        recall=(len(hits) / len(truth)) if (truth and scoreable) else None,
        edit_full_recall=(len(hits) == len(truth)) if (truth and damaging and scoreable) else None,
        control_fp=n_fp if (not damaging and scoreable) else None,
        control_clean=(n_fp == 0) if (not damaging and scoreable) else None,
        genuine_miss=bool(scoreable and damaging and missed),
        n_strict_acq_miss=sum(a["strict_acquisition"] for a in attrib.values()),
        n_lenient_acq_miss=sum(a["lenient_acquisition"] for a in attrib.values()),
        n_field_acq_miss=sum(a["field_acquisition"] for a in attrib.values()),
        n_post_acq_miss=sum(a["post_acquisition"] for a in attrib.values()),
        missed_ids=" ".join(missed), false_pos_ids=" ".join(fps), miss_attribution=attrib,
        n_inspected=len(fetched), n_observed=len(observed), n_related_ids=len(related), n_elements=n_el,
        inspected_fraction=round(frac, 4) if frac is not None else None, cone_size=cone,
        excess_inspection_ratio=round(len(fetched) / cone, 4) if cone else None,
        dump_flag=(frac > DUMP_FRACTION) if localized else None, n_tool_calls=len(calls),
        n_undelivered_calls=sum(1 for c in calls if trace.get("delivery_tracking") and not c.get("delivered")),
        num_turns=trace.get("num_turns"), tokens_total=tokens,
        cost_usd=float(trace["cost_usd"]) if trace.get("cost_usd") is not None else None,
        cost_missing=bool(trace.get("cost_missing")), billing=trace.get("billing"), flags=flags,
        n_flags=len(trace.get("turn_flags") or []), validated_pinned=bool(scoreable and not flags),
        inspected=sorted(fetched), **({f"tok_{k}": u.get(k) for k in ("new_input", "cache_read", "output", "thinking",
                                                                      "thinking_in_output")} if u else {}))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _cut(geo, rel):
    return round(1 - rel / geo, 4) if (geo and rel is not None) else None


def matched_pairs(rows, edits=None):
    """(edit, repeat) -> {GEO-Query: row, REL-Query: row} for pairs where BOTH episodes are scoreable;
    also returns the dropped (unpaired / unscoreable) pair keys"""
    by = {}
    for r in rows:
        if edits is None or r["edit"] in edits:
            d = by.setdefault((r["edit"], r["repeat"]), {})
            if r["cond"] in d:
                raise ValueError(f"duplicate episode {r['edit']} {r['repeat']} {r['cond']}")
            d[r["cond"]] = r
    ok, dropped = {}, []
    for k, d in sorted(by.items()):
        if all(c in d and d[c]["scoreable"] for c in T.CONDS):
            ok[k] = d
        else:
            dropped.append(dict(edit=k[0], repeat=k[1], present=sorted(d),
                                scoreable=sorted(c for c in d if d[c]["scoreable"])))
    return ok, dropped


def paired_newcombe(rows):
    """REL-Query - GEO-Query, paired over matched scoreable damaging (edit, repeat) pairs (edit level) and over
    (edit, repeat, check) (check level; pools related flips of one edit: descriptive); Newcombe 1998b method 10"""
    pairs, _ = matched_pairs([r for r in rows if r["role"] == "damaging"])
    keys = sorted(pairs)
    g_miss = [int(pairs[k]["GEO-Query"]["genuine_miss"]) for k in keys]
    r_miss = [int(pairs[k]["REL-Query"]["genuine_miss"]) for k in keys]
    gh, rh = [], []
    for k in keys:
        g, r = pairs[k]["GEO-Query"], pairs[k]["REL-Query"]
        mg, mr_ = set(g["missed_ids"].split()), set(r["missed_ids"].split())
        either = sorted(mg | mr_)
        n_both_hit = g["n_truth"] - len(either)
        gh += [1] * n_both_hit + [int(c not in mg) for c in either]
        rh += [1] * n_both_hit + [int(c not in mr_) for c in either]
    return dict(n_pairs=len(keys), note="descriptive; check level pools related flips and repeats of one edit",
                genuine_miss_rel_minus_geo=paired_diff(r_miss, g_miss) if keys else None,
                check_recall_rel_minus_geo=paired_diff(rh, gh) if gh else None)


def witness_disagreement(rows):
    """per missed flip: the strict / lenient / field acquisition labels side by side, and where they disagree"""
    labels = [a for r in rows for a in (r.get("miss_attribution") or {}).values()]
    combos = {}
    for a in labels:
        k = "".join(x[0].upper() if a[f"{x}_acquisition"] else "-" for x in ("strict", "lenient", "field"))
        combos[k] = combos.get(k, 0) + 1
    pair = lambda x, y: sum(a[f"{x}_acquisition"] != a[f"{y}_acquisition"] for a in labels)  # noqa: E731
    return dict(n_missed_flips=len(labels), strict=sum(a["strict_acquisition"] for a in labels),
                lenient=sum(a["lenient_acquisition"] for a in labels), field=sum(a["field_acquisition"] for a in labels),
                post_acquisition_strict=sum(a["post_acquisition"] for a in labels),
                disagree_strict_vs_lenient=pair("strict", "lenient"), disagree_strict_vs_field=pair("strict", "field"),
                disagree_lenient_vs_field=pair("lenient", "field"), label_combinations_SLF=combos)


def describe(rows):
    """descriptive per-condition block (any arm)"""
    S = {}
    dmg = [r for r in rows if r["role"] == "damaging"]
    ctl = [r for r in rows if r["role"] == "control"]
    for cond in T.CONDS:
        d = [r for r in dmg if r["cond"] == cond]
        c = [r for r in ctl if r["cond"] == cond]
        ok = [r for r in d + c if r["scoreable"]]
        S[cond] = dict(
            damaging_episodes=len(d), scoreable_damaging=sum(r["scoreable"] for r in d),
            genuine_miss_episodes=prop(sum(r["genuine_miss"] for r in d), sum(r["scoreable"] for r in d)),
            check_level_recall=prop(sum(r["hits"] for r in d if r["scoreable"]),
                                    sum(r["n_truth"] for r in d if r["scoreable"])),
            edit_level_recall=prop(sum(bool(r["edit_full_recall"]) for r in d if r["scoreable"]),
                                   sum(r["scoreable"] for r in d)),
            strict_acq_misses=sum(r["n_strict_acq_miss"] for r in d),
            lenient_acq_misses=sum(r["n_lenient_acq_miss"] for r in d),
            field_acq_misses=sum(r["n_field_acq_miss"] for r in d),
            post_acq_misses=sum(r["n_post_acq_miss"] for r in d),
            control_episodes=len(c), control_clean_scoreable=prop(sum(bool(r["control_clean"]) for r in c),
                                                                    sum(r["scoreable"] for r in c)),
            control_fp_checks=sum(r["control_fp"] or 0 for r in c),
            control_episodes_with_fp=sum(bool(r["control_fp"]) for r in c),
            failures={k: sum(r["failure"] == k for r in d + c) for k in FAILURES},
            mean_inspected_fraction_localized=_mean([r["inspected_fraction"] for r in ok if r["scope"] == "localized"]),
            mean_tokens=_mean([r["tokens_total"] for r in ok]),
            cost_usd=round(sum(r["cost_usd"] or 0 for r in d + c), 4),
            cost_missing_episodes=sum(r["cost_missing"] for r in d + c),
            flagged_episodes=sum(bool(r["flags"]) for r in d + c))
    S["witnesses"] = witness_disagreement(rows)
    return S


def summarize(rows, run_status=None, n_scheduled=None, unreconciled=None, decision=None):
    """Probe decision summary with the plan's denominators; INCOMPLETE (no verdict) unless every
    scheduled episode has a final trace and every run record reconciles. `run_status` = {episode_id: status} and
    `unreconciled` = problems, both from arm_snapshot. `decision` = the plan's decision parameters."""
    dp = dict(decision)
    SIGNAL_MIN, COST_EDITS_MIN, MAX_EPISODE_FAILURES = dp["signal_min"], dp["cost_edits_min"], \
        dp["max_episode_failures"]
    LOCALIZED_DAMAGING_MR48 = dp["localized_damaging"]
    son = [r for r in rows if r["runner"] == dp["runner"]]
    S = describe(son)
    dmg = [r for r in son if r["role"] == "damaging"]
    ctl = [r for r in son if r["role"] == "control"]
    loc48 = [r for r in son if r["scene"] in dp["localized_scenes"] and r["scope"] == "localized"]
    D = dp["denominators"]
    counts = dict(total=len(son), damaging=len(dmg), control=len(ctl), localized_mr48=len(loc48))
    complete = counts == D and not unreconciled and (run_status is None or all(v.startswith(("scored", "failure"))
                                                                               for v in run_status.values()))
    n_fail = sum(r["failure"] is not None for r in son)
    n_gm = sum(r["genuine_miss"] for r in dmg)
    n_dmg_failed = sum(not r["scoreable"] for r in dmg)
    n_dump = sum(bool(r["dump_flag"]) for r in loc48)
    n_cfp = sum(bool(r["control_fp"]) for r in ctl)
    n_cclean = sum(bool(r["control_clean"]) for r in ctl)
    pairs, dropped = matched_pairs(son, LOCALIZED_DAMAGING_MR48)
    cuts = {}
    for eid in LOCALIZED_DAMAGING_MR48:
        ps = [p for k, p in pairs.items() if k[0] == eid]
        ig = _mean([p["GEO-Query"]["n_inspected"] for p in ps])
        ir = _mean([p["REL-Query"]["n_inspected"] for p in ps])
        tg = _mean([p["GEO-Query"]["tokens_total"] for p in ps])
        tr_ = _mean([p["REL-Query"]["tokens_total"] for p in ps])
        ug = _mean([p["GEO-Query"]["cost_usd"] for p in ps])
        ur = _mean([p["REL-Query"]["cost_usd"] for p in ps])
        cuts[eid] = dict(n_matched_pairs=len(ps), inspected_geo=ig, inspected_rel=ir, inspected_cut=_cut(ig, ir),
                         tokens_geo=tg, tokens_rel=tr_, token_cut=_cut(tg, tr_), usd_geo=ug, usd_rel=ur,
                         usd_cut=_cut(ug, ur))
    n_cut = sum(v["inspected_cut"] is not None and v["inspected_cut"] >= COST_CUT for v in cuts.values())
    observed = dict(
        episode_counts=dict(observed=counts, planned=D),
        genuine_miss_episodes=prop(n_gm, D["damaging"]), failed_damaging_episodes=n_dmg_failed,
        episode_failures=dict(total=n_fail, max_allowed=MAX_EPISODE_FAILURES, of=D["total"],
                              **{k: sum(r["failure"] == k for r in son) for k in FAILURES}),
        dump_episodes=prop(n_dump, D["localized_mr48"]), control_clean_scoreable=prop(n_cclean, D["control"]),
        control_episodes_with_fp=n_cfp, cost_axis_per_edit=cuts, cost_axis_dropped_unpaired=dropped,
        intervals="Wilson 95% / paired Newcombe: descriptive (episodes of one edit are correlated across repeats)")
    if not complete:
        missing = sorted(k for k, v in (run_status or {}).items() if not v.startswith(("scored", "failure")))
        n_missing = len(missing) if run_status else D['total'] - counts['total']
        reason = f"{n_missing} of the {D['total']} scheduled T-sonnet episodes have no final trace"
        if unreconciled:
            reason = (f"{len(unreconciled)} run records do not reconcile (journal, traces, infra archives, ledger, "
                      f"settled costs)" + (f"; {reason}" if n_missing else ""))
        S["decision"] = dict(outcome="INCOMPLETE", outcome_core="INCOMPLETE", verdict_withheld=True, reason=reason,
                             missing_or_unfinished=missing, run_status=run_status, observed=observed)
        if unreconciled:
            S["decision"]["unreconciled"] = unreconciled
        S["totals"] = dict(episodes=len(rows), t_sonnet=len(son),
                           cost_usd=round(sum(r["cost_usd"] or 0 for r in son), 4),
                           cost_missing_episodes=sum(r["cost_missing"] for r in son))
        return S
    low_validity = n_fail > MAX_EPISODE_FAILURES
    signal = dict(rule=f">= {SIGNAL_MIN} genuine-miss episodes among the {D['damaging']} damaging T-sonnet episodes",
                  genuine_miss_episodes=prop(n_gm, D["damaging"]), failed_damaging_episodes=n_dmg_failed,
                  met=n_gm >= SIGNAL_MIN)
    cost = dict(rule=f"REL-Query cuts mean inspected elements by >= {COST_CUT:.0%} vs GEO-Query on >= "
                     f"{COST_EDITS_MIN}/{len(LOCALIZED_DAMAGING_MR48)} localized damaging MR48 edits, over matched scoreable GEO/REL repeat "
                     "pairs (tokens_total and USD cuts reported alongside)", per_edit=cuts,
                dropped_unpaired=dropped, n_edits_cut=n_cut, met=n_cut >= COST_EDITS_MIN)
    degenerate = dict(rule=f"dump_flag (inspected_fraction > {DUMP_FRACTION}) on >= {DEGENERATE_SHARE:.0%} of the "
                           f"{D['localized_mr48']} localized MR48 T-sonnet episodes",
                      dump_episodes=prop(n_dump, D["localized_mr48"]),
                      met=n_dump >= DEGENERATE_SHARE * D["localized_mr48"])
    control = dict(rule="0 false-positive predictions on every control episode, every control episode scoreable",
                   control_episodes=D["control"], control_clean_scoreable=prop(n_cclean, D["control"]),
                   control_episodes_with_fp=n_cfp, unscoreable_controls=sum(not r["scoreable"] for r in ctl),
                   met=n_cclean == D["control"])
    saturated = (not signal["met"]) and control["met"] and not low_validity and n_gm + n_dmg_failed < SIGNAL_MIN
    if degenerate["met"]:
        outcome = "DEGENERATE"
    elif signal["met"]:
        outcome = "SIGNAL"
    elif saturated:
        outcome = "SATURATED"
    else:
        outcome = "INCONCLUSIVE"
    reading = None
    if outcome == "SATURATED":
        reading = (f"{dp['reporting_identity']}, querying through these primitives, had {n_gm}/{D['damaging']} "
                   f"genuine-miss episodes and {n_cclean}/{D['control']} clean controls on {dp['reading_scope']} "
                   "(a boundary calibration only)")
    S["decision"] = dict(outcome=outcome + (" (low-validity)" if low_validity else ""), outcome_core=outcome,
                         verdict_withheld=False, low_validity=low_validity, episode_failures=observed["episode_failures"],
                         signal=signal, cost_axis=cost, degenerate=degenerate, control=control, saturated=saturated,
                         narrow_reading=reading, paired_rel_minus_geo=paired_newcombe(son), run_status=run_status,
                         intervals=observed["intervals"])
    S["totals"] = dict(episodes=len(rows), t_sonnet=len(son), cost_usd=round(sum(r["cost_usd"] or 0 for r in son), 4),
                       cost_missing_episodes=sum(r["cost_missing"] for r in son))
    return S


def _boot(units, stat, n_boot, rng):
    """percentile 95% interval of stat(resampled units) over n_boot cluster resamples (None if stat is undefined)"""
    vals = sorted(v for v in (stat([units[rng.randrange(len(units))] for _ in units]) for _ in range(n_boot))
                  if v is not None)
    return [round(vals[int(0.025 * (len(vals) - 1))], 4), round(vals[int(0.975 * (len(vals) - 1))], 4)] if vals else None


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


# episode-level measures of the Probe H analysis (damaging episodes); miss_fraction = missed flips / flips (H-R4)
MEASURES = dict(genuine_miss=lambda r: float(bool(r["genuine_miss"])),
                acq_strict=lambda r: float(r["n_strict_acq_miss"] > 0),
                acq_lenient=lambda r: float(r["n_lenient_acq_miss"] > 0),
                acq_field=lambda r: float(r["n_field_acq_miss"] > 0),
                post_acq=lambda r: float(r["n_post_acq_miss"] > 0),
                miss_fraction=lambda r: r["misses"] / r["n_truth"] if r["n_truth"] else None,
                recall=lambda r: r["recall"])


def eligible_pairs(rows, cells):
    """paired eligibility: same runner, edit and repeat slot; both conditions present, scoreable and
    validated (validated_pinned, provenance not excluded). -> ({(runner, edit, repeat): {cond: row}}, omitted list)"""
    slots, pairs, omitted = {}, {}, []
    for r in rows:
        if r["role"] == "damaging" and r["edit"] in cells:
            slots.setdefault((r["runner"], r["edit"], r["repeat"]), {})[r["cond"]] = r
    for k, v in sorted(slots.items()):
        why = [f"{c}: missing" if c not in v else f"{c}: {v[c].get('excluded') or v[c]['failure'] or 'flags ' + ','.join(v[c]['flags'])}"
               for c in T.CONDS if c not in v or not (v[c]["scoreable"] and v[c].get("validated_pinned", True)
                                                      and not v[c].get("excluded"))]
        if why:
            omitted.append(dict(runner=k[0], edit=k[1], repeat=k[2], reason="; ".join(why)))
        else:
            pairs[k] = v
    return pairs, omitted


def _edit_value(slots, m, cond=None):
    """one edit: the mean over its eligible repeat slots of REL - GEO (or of one condition's level)"""
    f = MEASURES[m]
    vals = [(f(p[cond]) if cond else (f(p["REL-Query"]) - f(p["GEO-Query"])
                                      if None not in (f(p["REL-Query"]), f(p["GEO-Query"])) else None)) for p in slots]
    return _avg(vals)


def breakdown(rows, cells, n_boot=1000, seed=0):
    """Probe H estimands on eligible pairs (eligible_pairs; omissions listed before resampling). cells = {edit id:
    dict(mechanism, family, building)} from the scheduled bank records. Per runner: the paired REL - GEO contrast of
    every MEASURE, the route_distance mechanism slices (levels per condition and contrasts), pass^2 and between-repeat
    disagreement; with two runners the model x interface interaction on shared eligible pairs (second runner minus
    first, edits run by both in the same repeat slot). 95% intervals: cluster bootstrap by edit (primary) and by
    building (sensitivity), duplicated clusters counted twice."""
    import random
    pairs, omitted = eligible_pairs(rows, cells)
    runners = sorted({r["runner"] for r in rows if r["edit"] in cells})
    edits = {}                                           # edit -> runner -> [pairs]
    for (run, e, rep_), v in sorted(pairs.items()):
        edits.setdefault(e, {}).setdefault(run, []).append(dict(v, repeat=rep_))

    def ci(stat, keep=lambda e: True):
        out = dict(value=stat([{e: v} for e, v in edits.items() if keep(e)]))
        for name, key in (("edit", lambda e: e), ("building", lambda e: cells[e]["building"])):
            groups = {}
            for e, v in edits.items():
                if keep(e):
                    groups.setdefault(key(e), {})[e] = v
            units = list(groups.values())
            out[f"ci95_by_{name}"] = _boot(units, stat, n_boot, random.Random(seed)) if units else None
        return out

    def contrast(run, m):
        return lambda units: _avg([_edit_value(v[run], m) for u in units for v in u.values() if run in v])

    def level(run, m, cond):
        return lambda units: _avg([_edit_value(v[run], m, cond) for u in units for v in u.values() if run in v])
    out = {}
    for run in runners:
        mech = sorted({c["mechanism"] for c in cells.values() if c["family"] == "route_distance"})
        route = lambda mc: (lambda e: cells[e]["family"] == "route_distance" and cells[e]["mechanism"] == mc)  # noqa: E731
        stab = {}
        for c in T.CONDS:
            per = {}
            for r in rows:
                if r["runner"] == run and r["cond"] == c and r["role"] == "damaging" and r["edit"] in cells \
                        and r["scoreable"] and r.get("validated_pinned", True) and not r.get("excluded"):
                    per.setdefault(r["edit"], []).append(bool(r["genuine_miss"]))
            two = [v for v in per.values() if len(v) == 2]
            stab[c] = dict(n_edits=len(two), pass2=_avg([float(not any(v)) for v in two]),
                           disagreement=_avg([float(v[0] != v[1]) for v in two]))
        out[run] = dict(n_pairs=sum(1 for k in pairs if k[0] == run),
                        omitted_pairs=[o for o in omitted if o["runner"] == run],
                        contrasts={m: ci(contrast(run, m)) for m in MEASURES},
                        route_mechanisms={mc: dict(n_edits=sum(1 for e in edits if route(mc)(e) and run in edits[e]),
                                                   levels={c: ci(level(run, "miss_fraction", c), route(mc)) for c in T.CONDS},
                                                   contrasts={m: ci(contrast(run, m), route(mc)) for m in MEASURES})
                                          for mc in mech},
                        repeat_stability=stab)
    if len(runners) == 2:
        a, b = runners

        def inter(m):
            def stat(units):
                ds = []
                for u in units:
                    for v in u.values():
                        shared = {p["repeat"] for p in v.get(a, [])} & {p["repeat"] for p in v.get(b, [])}
                        if shared:
                            va = _edit_value([p for p in v[a] if p["repeat"] in shared], m)
                            vb = _edit_value([p for p in v[b] if p["repeat"] in shared], m)
                            ds.append(None if None in (va, vb) else vb - va)
                return _avg(ds)
            return stat
        out["interaction"] = dict(runners=[a, b], difference=f"{b} - {a} of the paired REL - GEO contrast",
                                  contrasts={m: ci(inter(m)) for m in MEASURES})
    return out


# ----------------------------------------------------------------------------- episode contract (Probe H)
# The canonical trace every transport adapter emits and every imported trace must carry (validate_trace). Usage is
# split four ways (int, or None = unknown); thinking_in_output declares that output already contains thinking.
TRACE_CONTRACT = dict(
    required=dict(episode_id=str, runner=str, edit=str, cond=str, repeat=str, status=str, turns=list, tool_calls=list,
                  final_text=(str, type(None)), usage=dict, provenance=dict),
    usage=("new_input", "cache_read", "output", "thinking"),
    provenance=dict(transport=str, served_models=list, provider=(str, list), revision=(str, type(None)),
                    declared_precision=(str, type(None)), adapter=dict),
    tool_call=("name", "args", "result"))


def validate_trace(tr):
    """-> schema problems of one canonical trace (empty = valid)"""
    C = TRACE_CONTRACT
    bad = [f"{k} missing or of the wrong type" for k, t in C["required"].items() if not isinstance(tr.get(k), t)]
    u, pv = tr.get("usage") or {}, tr.get("provenance") or {}
    bad += [f"usage.{k}" for k in C["usage"] if not (u.get(k) is None or (type(u.get(k)) is int and u[k] >= 0))]
    bad += ["usage.thinking_in_output"] if not isinstance(u.get("thinking_in_output"), bool) else []
    bad += [f"provenance.{k}" for k, t in C["provenance"].items() if not isinstance(pv.get(k), t)]
    bad += ["provenance.adapter"] if not all(isinstance((pv.get("adapter") or {}).get(k), str)
                                             for k in ("module", "sha256")) else []
    bad += [f"tool_calls[{i}]" for i, c in enumerate(tr.get("tool_calls") or [])
            if not isinstance(c, dict) or any(k not in c for k in C["tool_call"])]
    return bad


def identity_problems(tr, identity):
    """-> why a trace does not match the arm's identity (excluded from that arm): its provenance, the served
    model / provider recorded on EVERY turn, and the effort the adapter actually passed (where the arm fixes one)"""
    pv = tr.get("provenance") or {}
    tp = identity.get("turn_provider", identity["provider"])     # self-hosted vLLM turns carry no provider: None
    bad = [f"turn {k}: {t.get('model')} / {t.get('provider')}" for k, t in enumerate(tr.get("turns") or [], 1)
           if t.get("model") != identity["model"] or t.get("provider", tp) != tp]
    bad += [f"effort {tr.get('effort')!r} != {identity['effort']!r}"] if identity.get("effort", tr.get("effort")) != \
        tr.get("effort") else []
    prov = pv.get("provider") if isinstance(pv.get("provider"), list) else [pv.get("provider")]
    bad += [f"served model {pv.get('served_models')} != [{identity['model']}]"] \
        if pv.get("served_models") != [identity["model"]] else []
    return bad + ([f"provider {prov} != [{identity['provider']}]"] if prov != [identity["provider"]] else [])


# ----------------------------------------------------------------------------- schedule join (H2)
TRACE_KEYS = ("runner", "edit", "cond", "repeat", "scene", "prompt_sha256", "system_prompt_sha256", "tools")


def write_csv(path, rows):
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in rows]
    with open(path, "w", newline="", encoding="utf-8") as fh:        # empty pass: header only, no stale rows
        w = csv.DictWriter(fh, restval="", fieldnames=list(dict.fromkeys(k for r in flat for k in r)) or ["episode_id"])
        w.writeheader()
        w.writerows(flat)


# ---------------------------------------------------------- paired Newcombe
Z = 1.959963984540054


# ----------------------------------------------------------------------------- statistics helpers
def _wilson_raw(k, n):
    """unrounded Wilson 95% score interval, clipped to [0, 1]; used for every derived interval"""
    if not n:
        return None
    p = k / n
    d = 1 + Z * Z / n
    mid = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [max(0.0, mid - h), min(1.0, mid + h)]


def _newcombe10(ka, na, kb, nb, rho=0.0):
    """a - b with Newcombe's method-10 hybrid score interval from the UNROUNDED Wilson limits; rho = phi correlation
    of the paired indicators (0 for independent samples, which is Newcombe 1998a method 10). Clipped to [-1, 1]."""
    pa, pb = ka / na, kb / nb
    (la, ua), (lb, ub) = _wilson_raw(ka, na), _wilson_raw(kb, nb)
    d = pa - pb

    def radius(x, y):
        return math.sqrt(max(0.0, x * x + y * y - 2 * rho * x * y))
    lo = d - radius(pa - la, ub - pb)
    hi = d + radius(ua - pa, pb - lb)
    return d, [max(-1.0, lo), min(1.0, hi)]


def phi(e, f, g, h, cc=True):
    """correlation term of Newcombe (1998b) for the paired 2x2 table e=(1,1), f=(1,0), g=(0,1), h=(0,0).
    cc=False: plain phi = (eh-fg)/sqrt((e+f)(g+h)(e+g)(f+h))  (paper's method 8);
    cc=True : method 10, numerator replaced by max(eh-fg-n/2, 0) when eh > fg.
    0 when the denominator is 0 (any zero marginal), as in the paper."""
    den = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    if den == 0:
        return 0.0
    num = e * h - f * g
    if cc and num > 0:
        num = max(num - (e + f + g + h) / 2, 0.0)
    return num / den


def paired_diff(xs, ys):
    """paired a - b on aligned 0/1 indicators (same edit x check in both conditions), Newcombe (1998b) METHOD 10:
    unrounded Wilson limits of each marginal combined with the continuity-corrected phi (see `phi`), clipped to
    [-1, 1]; descriptive only. `rho_uncorrected` (= the paper's method 8 / plain Pearson phi) is reported alongside."""
    assert len(xs) == len(ys)
    xs, ys = [int(bool(x)) for x in xs], [int(bool(y)) for y in ys]
    n = len(xs)
    a, b = prop(sum(xs), n), prop(sum(ys), n)
    if not n:
        return dict(a=a, b=b, n_pairs=0, diff=None, rho=None, newcombe95=None, method="newcombe10_paired")
    e = sum(x and y for x, y in zip(xs, ys))
    f = sum(x and not y for x, y in zip(xs, ys))
    g = sum(y and not x for x, y in zip(xs, ys))
    h = n - e - f - g
    r = phi(e, f, g, h)
    d, ci = _newcombe10(sum(xs), n, sum(ys), n, rho=r)
    return dict(a=a, b=b, n_pairs=n, discordant=dict(a_only=f, b_only=g), diff=round(d, 4), rho=round(r, 4),
                rho_uncorrected=round(phi(e, f, g, h, cc=False), 4), newcombe95=[round(x, 4) for x in ci],
                method="newcombe10_paired")


# ----------------------------------------------------------- stage-2 arms (P4, M2)
def first_answer_view(tr):
    """the trace as it stood at the first answer (final_text = that answer as the extraction rule extracts it, only the calls
    dispatched before it), or None without a stage 2"""
    f = tr.get("first_answer")
    if not f or not (tr.get("stage2") or {}).get("ran"):
        return None
    return dict(tr, status="completed", final_text=PQ.extract_answer(f["text"]), num_turns=f["turn"],
                tool_calls=[c for c in tr.get("tool_calls") or [] if c["turn_at_dispatch"] < f["turn"]],
                turn_flags=[x for x in tr.get("turn_flags") or [] if x["turn"] <= f["turn"]])


def agent_view(tr):
    """the trace with the agent's own tool calls only (acquisition attribution for the agent alone)"""
    return dict(tr, tool_calls=[c for c in tr.get("tool_calls") or [] if c.get("role", "agent") == "agent"])


FIRST_FIELDS = ["first_scoreable", "first_hits", "first_misses", "first_false_pos", "first_recall",
                "first_edit_full_recall", "first_control_clean", "first_missed_ids", "first_false_pos_ids",
                "n_fixed_by_review", "n_broken_by_review", "fp_removed_by_review", "fp_added_by_review",
                "answer_changed_by_review"]


ATTRIBUTION_FIELDS = ("n_strict_acq_miss", "n_lenient_acq_miss", "n_field_acq_miss", "n_post_acq_miss",
                      "miss_attribution")


def score_row(rec, tr, field_witness=None, families=None):
    """-> the scores.csv row: scoring.score.score_episode on the trace, plus the first-answer columns. After a stage-2
    fallback the final answer IS the stage-1 answer, but the trace's tool calls include the stage-2 and critic
    fetches made after it; its miss attribution is therefore the first-answer view's (calls before that answer,
    attribution_from = first_answer). Cost, tokens and inspection counts stay the full episode's.
    Every arm: the final text is scored as the extraction rule extracts it (agent.prompts.extract_answer); answer_extracted is True when
    that differs from the raw final text beyond whitespace, answer_recovered when only the extraction makes it parse."""
    tr, info = PQ.scoring_view(tr, families)
    row = score_episode(rec, tr, field_witness=field_witness, families=families)
    v = first_answer_view(tr)
    f = score_episode(rec, v, field_witness=field_witness, families=families) if v is not None else None
    row.update(info, attribution_from="episode")
    if f is not None and (tr.get("stage2") or {}).get("fallback"):
        row.update({k: f[k] for k in ATTRIBUTION_FIELDS}, attribution_from="first_answer")
    return dict(row, **first_columns(rec, tr, row, f, field_witness, families))


def scored_entries(rec, text, families=None):
    """-> (valid predictions as a set, false-positive entries as a multiset) of an answer text that parses, built
    exactly as scoring.score.score_episode counts them (false_pos = valid IDs outside the truth + every invalid entry:
    malformed entries one by one, then unknown-subject / native-GUID IDs), from the structured entries, never from
    the formatted strings of a scores row"""
    pa = PQ.parse_answer(text, families)
    valid, invalid = classify_entries(pa["changed"], rec)
    malformed = [tuple(e) if isinstance(e, (list, tuple)) else (e, "malformed") for e in pa.get("entry_errors") or []]
    truth = set(rec["status_changes_alias"])
    fp = Counter([("fp", c) for c in valid if c not in truth] + [("invalid",) + tuple(e) for e in malformed + invalid])
    return set(valid), fp


def first_columns(rec, tr, final_row, first_row=None, field_witness=None, families=None):
    """scores.csv columns for the first answer and what stage 2 changed: truth checks missed first and hit finally
    (fixed) or the reverse (broken); false-positive entries removed / added (scored_entries); whether the
    score-relevant answer (valid predictions and invalid entries) changed. Blank for arms without stage 2. For a
    P4 / M2 attempt whose stage 1 ended without a parseable answer (stage 2 skipped), the first_* columns are that
    stage-1 outcome (first_scoreable False; ITT) and the review deltas stay blank: no review ran."""
    s2 = tr.get("stage2")
    if s2 is None:
        return {k: None for k in FIRST_FIELDS}
    v = first_answer_view(tr)
    f = first_row or (score_episode(rec, v, field_witness=field_witness, families=families) if v is not None else final_row)   # skipped: the trace IS stage 1
    out = {f"first_{k}": f[k] for k in ("scoreable", "hits", "misses", "false_pos", "recall", "edit_full_recall",
                                         "control_clean", "missed_ids", "false_pos_ids")}
    out.update({k: None for k in FIRST_FIELDS if not k.startswith("first_")})
    if v is None or not (f["scoreable"] and final_row["scoreable"]):
        return out
    m1, m2 = set(f["missed_ids"].split()), set(final_row["missed_ids"].split())
    (pred1, fp1), (pred2, fp2) = scored_entries(rec, v["final_text"], families), \
        scored_entries(rec, PQ.extract_answer(tr["final_text"]), families)
    out.update(n_fixed_by_review=len(m1 - m2), n_broken_by_review=len(m2 - m1),
               fp_removed_by_review=sum((fp1 - fp2).values()), fp_added_by_review=sum((fp2 - fp1).values()),
               answer_changed_by_review=pred1 != pred2 or fp1 != fp2)
    return out


# field witness of the TU Wien probe: the fields of a get_elements record the generalized checks read, per class
TWP_FIELD_WITNESS = {
    "IfcSpace": (("polygon_xy",), ("centroid_xy",)),
    "IfcDoor": (("centre_xy",), ("width",)),
    "IfcWindow": (("centre_xy",), ("width",)),
    "IfcWall": (("axis_start",), ("axis_end",), ("normal_xy",), ("thickness",)),
    "IfcVirtualElement": (("segment_xy", "polygon_xy"),),
}


# answer families of the TU Wien probe: rule set TWP adds served_area (R8) and omits opening_fit (R2)
TWP_FAMILIES = (set(PQ.FAMILIES) | {"served_area"}) - {"opening_fit"}
TWP_PROFILE = dict(field_witness=TWP_FIELD_WITNESS, families=TWP_FAMILIES)


def profile_of(rec):
    """scoring parameters of a bank record: the TU Wien profile for TWP records, the defaults otherwise"""
    return TWP_PROFILE if str(rec.get("id", "")).startswith("TWP") else {}


def csv_value(v):
    """a row value as write_csv stores it"""
    return json.dumps(v) if isinstance(v, (dict, list)) else v