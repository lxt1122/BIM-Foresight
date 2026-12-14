"""Ground truth for one edit: transactional execution, status transitions, margins and mechanism labels.

An edit runs on a disposable in-memory copy opened from the baseline file (the file on disk is never written); all
operations are applied first and regen() runs once; an edit with any failed operation is discarded as a whole.
No-ops are detected from the actual attribute diff. Validity is checked on signed authoritative quantities
(Qto Length, Pilot_SpaceExtents, OverallWidth). Truth covers the union of pre- and post-edit check ids and labels
each check target / nontarget_existing / new / disappeared.

Regeneration contract: truth is computed with `model.regen`, which compensates hosted-opening offsets when a wall's
START point is moved by a join. The contract stated to the agent is the raw, uncompensated placement. The two agree
exactly iff no wall that hosts a door/window has its start point moved by the edit; `contract_divergence` lists such
walls and is empty for every bank item.
"""
from __future__ import annotations

import ifcopenshell

from bimforesight.kernel import graph as gs
from bimforesight.kernel import model, rules

STATUSES = ("absent", "pass", "fail")


# validity bounds (modelling envelope of this experiment, not building code)
DOOR_W = (0.60, 1.20)


WIN_W = (0.30, 2.40)


MIN_SPACE_DIM = 0.5


EPS = 1e-6


def status(r):
    if r is None:
        return "absent"
    return "pass" if r["passed"] else "fail"


def open_copy(path):
    """Disposable in-memory copy of a baseline IFC (the file on disk is never written)."""
    return ifcopenshell.open(str(path))


def execute(baseline_path, actions):
    """Apply an action list to a fresh copy of the baseline: all ops first, ONE regen().
    -> dict(f_before, f_after, oplog, alias{NEW_i: fill_guid}, ok, error)"""
    fb = open_copy(baseline_path)
    fa = open_copy(baseline_path)
    new_names, oplog, alias = [], [], {}
    for op in actions:
        rec = model.apply_op(fa, dict(op), new_names)
        oplog.append(rec)
        if rec["status"] != "ok":
            return dict(f_before=fb, f_after=None, oplog=oplog, alias=alias, ok=False,
                        error=f"op failed: {rec['note']}")
        if op.get("op") == "create_opening":
            alias[f"NEW_{len(alias) + 1}"] = rec["new_guid"]
    model.regen(fa)
    return dict(f_before=fb, f_after=fa, oplog=oplog, alias=alias, ok=True, error="")


def actual_diff(fb, fa):
    return model.diff(model.snapshot(fb), model.snapshot(fa))


def is_noop(d):
    return not (d["created"] or d["deleted"] or d["changed_attrs"] or d["changed_rels"])


def validity(fa, edited=None):
    """-> (list of rejection reasons, list of flags). Signed authoritative quantities only.
    The door/window width envelope is applied to the fills the edit created or re-dimensioned (`edited`);
    a baseline fill that is already outside the envelope  is only flagged, so a
    candidate is never rejected for a property it did not touch."""
    reasons, flags = [], []
    v = rules.View(fa)
    for g, w in v.walls.items():
        L = float(model.psets(fa.by_guid(g)).get("Qto_WallBaseQuantities", {}).get("Length", 0))
        if L <= EPS:
            reasons.append(f"wall_length_nonpositive:{w['name']}")
    for g, s in v.spaces.items():
        if s["xmax"] - s["xmin"] < MIN_SPACE_DIM - EPS or s["ymax"] - s["ymin"] < MIN_SPACE_DIM - EPS:
            reasons.append(f"space_dim_below_{MIN_SPACE_DIM}:{s['name']}")
    for g, d in v.fills.items():
        lo_b, hi_b = DOOR_W if d["kind"] == "door" else WIN_W
        if not (lo_b - EPS <= d["w"] <= hi_b + EPS):
            if edited is None or g in edited:
                reasons.append(f"{d['kind']}_width_out_of_bounds:{d['name']}")
            else:
                flags.append(f"baseline_{d['kind']}_width_outside_envelope:{d['name']}")
        w = v.walls[d["host"]]
        if d["lo"] < w["start"] - EPS or d["hi"] > w["end"] + EPS:
            reasons.append(f"opening_outside_host:{d['name']}")
        for og in w["fills"]:
            if og <= g or og not in v.fills:
                continue
            o = v.fills[og]
            if min(d["hi"], o["hi"]) - max(d["lo"], o["lo"]) > EPS:
                flags.append(f"overlapping_openings:{d['name']}|{o['name']}")
    return reasons, flags


def transitions(res_b, res_a, targets):
    """Truth over the union of pre/post check ids.
    -> {cid: dict(before, after, changed, category, family, value_before, value_after, threshold)}
    category: target | nontarget_existing | new | disappeared (new/disappeared regardless of target)."""
    out = {}
    for cid in sorted(set(res_b) | set(res_a)):
        rb, ra = res_b.get(cid), res_a.get(cid)
        b, a = status(rb), status(ra)
        if rb is None:
            cat = "new"
        elif ra is None:
            cat = "disappeared"
        elif cid in targets:
            cat = "target"
        else:
            cat = "nontarget_existing"
        r = ra or rb
        out[cid] = dict(before=b, after=a, changed=b != a, category=cat, family=r["family"],
                        subject=r["subject"], value_before=rb["value"] if rb else None,
                        value_after=ra["value"] if ra else None, threshold=r["threshold"],
                        criteria_before=rb.get("criteria") if rb else None,
                        criteria_after=ra.get("criteria") if ra else None,
                        msg_after=ra["msg"] if ra else "")
    return out


def near_threshold(t):
    """True if ANY deciding criterion of the post-edit (or, for disappeared, pre-edit) result is within
    tolerance of its threshold. Covers secondary criteria such as opening_fit's lintel headroom; falls
    back to the primary value/threshold for results without a `criteria` field."""
    if t["family"] == "egress":
        return False
    crit = t.get("criteria_after") or t.get("criteria_before")
    if crit:
        return any(abs(float(v) - float(thr)) <= rules.NEAR_CRITERION.get(name, rules.NEAR.get(t["family"], 0))
                   for name, (v, thr, _sense) in crit.items())
    val = t["value_after"] if t["value_after"] is not None else t["value_before"]
    if val is None:
        return False
    return abs(float(val) - float(t["threshold"])) <= rules.NEAR.get(t["family"], 0)


def alias_back(cid, alias):
    """real check id -> aliased id (family:NEW_i) for new fills"""
    fam, g = cid.split(":", 1)
    inv = {v: k for k, v in alias.items()}
    return f"{fam}:{inv[g]}" if g in inv else cid


def summarize_flips(trans):
    c = {"target": 0, "nontarget_existing": 0, "new": 0, "disappeared": 0}
    for t in trans.values():
        if t["category"] in ("new", "disappeared") or t["changed"]:
            c[t["category"]] += 1
    return c


EPS_VAL = 1e-9


def _crit_changed(cb, ca):
    names = set(cb) | set(ca)
    return any(n not in cb or n not in ca or abs(cb[n]["value"] - ca[n]["value"]) > EPS_VAL for n in names)


def margin_report(trans):
    """bilateral strict margins on (checks whose criterion values changed) U (flipped checks)."""
    scope, viol = [], []
    for cid, t in trans.items():
        cb, ca = t["criteria_raw_before"], t["criteria_raw_after"]
        if cb is None or ca is None:
            if t["changed"]:
                scope.append(cid)
            continue
        if not (_crit_changed(cb, ca) or t["changed"]):
            continue
        scope.append(cid)
        for side, crit in (("before", cb), ("after", ca)):
            for n, cr in crit.items():
                m = rules.margin_of(cr["unit"])
                if m is None:
                    continue
                d = abs(cr["value"] - float(cr["threshold"]))
                if d < m:
                    viol.append(dict(check=cid, criterion=n, side=side, distance=d, required=m))
    return scope, viol


def contract_divergence(fb, fa):
    vb, va = rules.View(fb), rules.View(fa)
    return sorted(vb.walls[g]["name"] for g in vb.walls
                  if vb.walls[g]["fills"] and abs(vb.walls[g]["start"] - va.walls[g]["start"]) > EPS_VAL)


def edit_truth(baseline_path, actions, targets):
    ex = execute(baseline_path, actions)
    if not ex["ok"]:
        return ex
    fb, fa = ex["f_before"], ex["f_after"]
    rb, ra = rules.run_checks(fb), rules.run_checks(fa)
    ex["res_before"], ex["res_after"] = rb, ra
    ex["diff"] = actual_diff(fb, fa)
    ex["noop"] = is_noop(ex["diff"])
    d = ex["diff"]
    edited_w = set(d["created"]) | {g for g, ks in d["changed_attrs"].items() if "OverallWidth" in ks}
    ex["invalid"], ex["flags"] = validity(fa, edited_w)
    trans = transitions(rb, ra, set(targets))
    G = gs.build_graph(fb, rb)
    changed_el = gs.changed_elements(d)
    edited = gs.edited_elements(actions)
    names = {e.GlobalId: e.Name for e in fb.by_type("IfcRoot") if getattr(e, "Name", None)}
    for cid, t in trans.items():
        rbc, rac = rb.get(cid), ra.get(cid)
        t["criteria_raw_before"] = rbc["criteria_raw"] if rbc else None
        t["criteria_raw_after"] = rac["criteria_raw"] if rac else None
        t["subject_name"] = names.get(t["subject"], "")
        if rbc is not None:
            lab, sub, chain = gs.classify(fb, G, actions, cid, rbc)
        else:
            lab, sub, chain = "UNCLASSIFIED", "new_check", []
        t["label"], t["label_sub"], t["chain"] = lab, sub, chain
        t["chain_names"] = [names.get(x, x) for x in chain]
        # REMOTE chain must be realised: the intermediate element actually changed, the door did not
        if lab == "REMOTE":
            doors = [x for x in rbc["direct_inputs"] if G["nodes"].get(x) == "door"]
            t["chain_verified"] = chain[1] in changed_el and not (set(doors) & changed_el)
        else:
            t["chain_verified"] = True
        plen, nreg, path = gs.causal_features(G, edited, cid)
        t["path_len"], t["path_regen_edges"], t["path"] = plen, nreg, [names.get(x, x) for x in (path or [])]
    ex["trans"] = trans
    ex["margin_scope"], ex["margin_violations"] = margin_report(trans)
    ex["contract_divergence"] = contract_divergence(fb, fa)
    ex["graph"] = G
    ex["edited"] = edited
    ex["edited_ifc_degree"] = {g: G["ifc_degree"].get(g, 0) for g in edited}
    ex["changed_elements"] = sorted(changed_el)
    return ex


def class_flips(trans, cls):
    """non-target existing pass->fail checks labelled `cls`"""
    return sorted(cid for cid, t in trans.items() if t["category"] == "nontarget_existing" and t["changed"]
                  and t["before"] == "pass" and t["after"] == "fail" and t["label"] == cls)


def status_changes(trans, category=None):
    return sorted(cid for cid, t in trans.items() if t["changed"] and (category is None or t["category"] == category))


def truth_table(trans):
    """JSON-serialisable truth table stored in the bank record"""
    keep = ("before", "after", "changed", "category", "family", "subject", "subject_name", "value_before",
            "value_after", "threshold", "criteria_raw_before", "criteria_raw_after", "label", "label_sub",
            "chain_names", "chain_verified", "path_len", "path_regen_edges", "path")
    return {cid: {k: t[k] for k in keep} for cid, t in sorted(trans.items())}
