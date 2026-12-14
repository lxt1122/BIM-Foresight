"""Bank records: one item = one edit on one building, its exact truth, decisive inputs and rendered prompts.

A bank record holds the action list, the truth over the building's whole check universe (kernel.truth), the flipped
checks with their aliases, the decisive (direct / transitive) inputs of every flip, the transitive cone of the edit,
and the sha256 of the baseline IFC and of the rendered prompts. A `Suite` names the folders of one benchmark suite
(scenes, aliases, bank, prompts and the regenerated full-state prompts of the determinability gate).
"""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import prompts as PQ
from bimforesight.agent import tools as P
from bimforesight.benchmark import determinability as PR
from bimforesight.benchmark import mr48 as mr
from bimforesight.kernel import rules
from bimforesight.kernel import truth as tv


@dataclass
class Suite:
    """folders of one suite; h_spec = render task prompts with the Probe H wording (batched REL call)"""
    root: Path
    h_spec: bool = True

    @property
    def scenes(self):
        return self.root / "scenes"

    @property
    def bank(self):
        return self.root / "bank"

    @property
    def aliases(self):
        return self.root / "aliases"

    @property
    def prompts(self):
        return self.root / "prompts"

    @property
    def geo_full(self):
        return self.root / "prompts_geo_full"


def user_prompt(suite, actions, cond, aliases):
    txt = PQ.build_user_prompt(actions, cond, aliases, True) if suite.h_spec else \
        PQ.build_user_prompt(actions, cond, aliases)
    return PQ.h_spec(txt) if suite.h_spec else txt


def full_state_prompt(suite, fb, rb, actions, aliases):
    txt = PR.build_prompt(fb, rb, actions, "GEO", aliases)
    return PQ.h_spec(txt) if suite.h_spec else txt


# ----------------------------------------------------------------------------- one record
def flip_mechanism(fb, ex, cid, edited):
    """realised mechanism of one status change: the graph label + a geometric description for UNCLASSIFIED route
    flips"""
    t = ex["trans"][cid]
    v = rules.View(fb)
    if t["label"] != "UNCLASSIFIED":
        return t["label"] + (f"/{t['label_sub']}" if t["label_sub"] else "")
    if t["family"] == "route_distance":
        door, corr = rules.route_registrations(fb)[t["subject"]]
        bounded = edited in v.spaces[t["subject"]]["bnd"].values()
        ch = set(ex["changed_elements"])
        if not bounded and corr in ch and door not in ch:
            return "REMOTE-anchor/corridor_exit_moved"
    return "UNCLASSIFIED"


def edit_problems(rec, expected):
    bad = []
    if rec["noop"]:
        bad.append("noop")
    if rec["invalid"]:
        bad.append(f"invalid:{rec['invalid']}")
    if rec["contract_divergence"]:
        bad.append(f"contract_divergence:{rec['contract_divergence']}")
    if rec["margin_violations"]:
        bad.append(f"margin:{[(m['check'], m['criterion'], m['side'], round(m['distance'], 4)) for m in rec['margin_violations']]}")
    if any(t["category"] in ("new", "disappeared") for t in rec["truth"].values()):
        bad.append("created_or_removed")
    if sorted(rec["status_changes"]) != sorted(expected):
        bad.append(f"status_changes {rec['status_changes']} != expected {sorted(expected)}")
    if any(not (f["before"] == "pass" and f["after"] == "fail") for f in rec["flips"]):
        bad.append("non pass->fail flip")
    return bad


def transitive_cone(ex, actions, uni):
    """-> (cone guids sorted, components dict)"""
    uset = set(uni)
    edited = [g for a in actions for g in (a.get("guid"), a.get("host")) if g]
    changed = sorted(set(ex["changed_elements"]) & uset)
    rb, ra = ex["res_before"], ex["res_after"]
    inputs = set()
    for cid in ex["margin_scope"]:
        for r in (rb.get(cid), ra.get(cid)):
            if r:
                inputs |= set(r["transitive_inputs"])
    cone = sorted((set(edited) | set(changed) | inputs) & uset)
    return cone, dict(edited=sorted(set(edited) & uset), changed=changed, affected_checks=sorted(ex["margin_scope"]),
                      affected_inputs=sorted(inputs & uset))


def edit_record(eid, path, actions, aliases, extra, probe="Probe T"):
    ex = tv.edit_truth(path, actions, [])
    if not ex["ok"]:
        raise RuntimeError(f"{eid}: op failed {ex['error']}")
    fb, rb = ex["f_before"], ex["res_before"]
    uni = T.universe(fb)
    sc = tv.status_changes(ex["trans"])
    edited = actions[0]["guid"]
    names = {e.GlobalId: e.Name for e in fb.by_type("IfcRoot") if getattr(e, "Name", None)}
    al = lambda g: aliases.get(g, g)  # noqa: E731
    flips = [dict(check=x, check_alias=f"{ex['trans'][x]['family']}:{al(ex['trans'][x]['subject'])}",
                  family=ex["trans"][x]["family"], subject=names.get(ex["trans"][x]["subject"]),
                  before=ex["trans"][x]["before"], after=ex["trans"][x]["after"],
                  mechanism=flip_mechanism(fb, ex, x, edited)) for x in sc]
    decisive = {}
    for x in sc:
        r = rb[x]
        decisive[x] = dict(check_alias=f"{r['family']}:{al(r['subject'])}",
                           direct_inputs=r["direct_inputs"], transitive_inputs=r["transitive_inputs"],
                           direct_inputs_alias=sorted(al(g) for g in r["direct_inputs"]),
                           transitive_inputs_alias=sorted(al(g) for g in r["transitive_inputs"]))
    cone, comp = transitive_cone(ex, actions, uni)
    rec = dict(id=eid, probe=probe, baseline=T.rel(path), baseline_sha256=T.sha_file(path), actions=actions,
               actions_alias=[{("element" if k == "guid" else k): (al(v) if k in ("guid", "host") else v)
                               for k, v in a.items()} for a in actions],
               targets=[], status_changes=sc, status_changes_alias=[f["check_alias"] for f in flips], flips=flips,
               noop=ex["noop"], invalid=ex["invalid"], validity_flags=ex["flags"],
               contract_divergence=ex["contract_divergence"], margin_scope=ex["margin_scope"],
               margin_violations=ex["margin_violations"], changed_elements=ex["changed_elements"],
               n_checks=len(rb), n_elements=len(uni), n_flips_truth=len(sc), decisive_inputs=decisive,
               transitive_cone=cone, transitive_cone_alias=sorted(al(g) for g in cone),
               transitive_cone_size=len(cone), transitive_cone_fraction=round(len(cone) / len(uni), 6),
               cone_components={k: (v if k == "affected_checks" else sorted(al(g) for g in v))
                                for k, v in comp.items()},
               truth=tv.truth_table(ex["trans"]), **extra)
    return rec, ex


def truth_problems(ref_truth, new_truth):
    """exact truth comparison: categorical fields equal, criteria_raw |diff| <= 1e-12"""
    bad = []
    if set(ref_truth) != set(new_truth):
        bad.append("universe")
    for cid, t in ref_truth.items():
        n = new_truth.get(cid)
        if n is None:
            continue
        for k in ("before", "after", "changed", "category", "family", "label", "label_sub"):
            if n[k] != t[k]:
                bad.append(f"{cid}:{k}")
        for side in ("before", "after"):
            a, b = t[f"criteria_raw_{side}"] or {}, n[f"criteria_raw_{side}"] or {}
            if set(a) != set(b) or any(abs(a[x]["value"] - b[x]["value"]) > 1e-12 for x in a):
                bad.append(f"{cid}:criteria_raw_{side}")
    return bad


# ----------------------------------------------------------------------------- scenes and prompts
def build_scene(suite, sid, n, tag=None, **opts):
    tag = tag or T.T_TAG
    f, spec, design, res, con, k = mr.make_scene(sid, n, (), tag=tag, **opts)
    path = suite.scenes / f"{sid}.ifc"
    path.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(path))
    fb = tv.open_copy(path)                       # everything below is computed from the file on disk
    rb = rules.run_checks(fb)
    ok, con2 = mr.verify_scene(fb, spec, design, rb)
    if not ok:
        raise RuntimeError(f"{sid}: constraints fail after re-open: {con2}")
    aliases = PR.make_aliases(fb, sid)
    T.dump(suite.aliases / f"{sid}.json", PR.alias_table(fb, aliases))
    n_el = len(T.universe(fb))
    if n_el != mr.n_queryable(n):
        raise RuntimeError(f"{sid}: {n_el} queryable elements != {mr.n_queryable(n)}")
    T.dump(suite.scenes / f"{sid}.json", dict(id=sid, layout=n, n_checks=len(rb), n_elements=n_el, attempts=k,
                                              rng=f"stable_int(SEED={T.SEED},'{tag}',{sid})", constraints=con2,
                                              failing_checks=sorted(c for c, r in rb.items() if not r["passed"]),
                                              design=design, spec=spec, sha256=T.sha_file(path)))
    print(f"{sid}: elements={n_el} checks={len(rb)} attempts={k} band_tries={design.get('band_tries')}", flush=True)
    return path, fb, rb, spec, design, aliases


def write_system_prompt(suite):
    p = suite.prompts / "SYSTEM.txt"
    T.write_text(p, PQ.SYSTEM_PROMPT)
    return dict(file=T.rel(p), sha256=T.sha(PQ.SYSTEM_PROMPT))


def render_prompts(suite, rec, fb, sid, aliases):
    secrets = PQ.scene_secrets(fb, sid)
    out = {}
    for cond in T.CONDS:
        txt = user_prompt(suite, rec["actions"], cond, aliases)
        bad = PQ.leakage_check_prompt(txt, cond, secrets)
        if bad:
            raise RuntimeError(f"prompt leakage {rec['id']} {cond}: {bad}")
        p = suite.prompts / f"{rec['id']}_{cond}.txt"
        T.write_text(p, txt)
        out[cond] = dict(file=T.rel(p), sha256=T.sha(txt), n_chars=len(txt))
    return out


def render_geo_full(suite, rec, fb, rb, sid, aliases):
    txt = full_state_prompt(suite, fb, rb, rec["actions"], aliases)
    bad = PR.leakage_check(txt, fb, sid, "GEO", rb)
    if bad:
        raise RuntimeError(f"full-state prompt leakage {rec['id']}: {bad}")
    g = PR.gate(txt, rec["truth"])
    p = suite.geo_full / f"{rec['id']}_GEO.txt"
    T.write_text(p, txt)
    return dict(file=T.rel(p), sha256=T.sha(txt), n_chars=len(txt), solver_gate_ok=bool(g["ok"]),
                solver_changes=g["solver_changes"])


# ----------------------------------------------------------------------------- verification
def tool_output_suite(path, alias_file, sid):
    """run every primitive over the whole scene in both conditions; leakage + GEO/REL get_elements byte identity"""
    aliases = T.load_aliases(alias_file)
    fb = tv.open_copy(path)
    secrets = PQ.scene_secrets(fb, sid)
    eng = {c: P.QueryEngine(path, c, aliases=aliases) for c in T.CONDS}
    R, n_out = [], 0
    ids = sorted(eng["GEO-Query"].elements)
    for c, e in eng.items():
        outs = [("get_building_summary", e.call("get_building_summary"))]
        off = 0
        while off is not None:
            s = e.call("list_elements", {"offset": off})
            outs.append(("list_elements", s))
            off = json.loads(s)["nextOffset"]
        for cls in P.PROCEDURAL_CLASSES:
            outs.append(("list_elements", e.call("list_elements", {"ifc_class": cls})))
        outs.append(("query_spatial_box", e.call("query_spatial_box", dict(xmin=-1e3, ymin=-1e3, zmin=-1e3, xmax=1e3,
                                                                           ymax=1e3, zmax=1e3))))
        outs.append(("query_spatial_box", e.call("query_spatial_box", dict(xmin=2, ymin=5, zmin=0, xmax=4, ymax=9,
                                                                           zmax=1))))
        for k in range(0, len(ids), P.GET_MAX):
            outs.append(("get_elements", e.call("get_elements", {"element_ids": ids[k:k + P.GET_MAX]})))
        if c == "REL-Query":
            for i in ids:
                outs.append(("get_related_elements", e.call("get_related_elements", {"element_id": i})))
        else:
            gr = e.call("get_related_elements", {"element_id": ids[0]})
            R.append((f"{sid} GEO-Query has no get_related_elements", "error" in json.loads(gr), gr[:80]))
        bad = []
        for tool, s in outs:
            bad += PQ.leakage_check_output(s, tool, secrets)
            if len(s) > T.CHAR_CAP:
                bad.append(f"char_cap:{tool}:{len(s)}")
        n_out += len(outs)
        R.append((f"{sid} {c}: 0 leakage violations over {len(outs)} tool outputs", not bad, bad[:5]))
    ge = [eng[c].call("get_elements", {"element_ids": ids[k:k + P.GET_MAX]}) for c in T.CONDS
          for k in range(0, len(ids), P.GET_MAX)]
    half = len(ge) // 2
    R.append((f"{sid} get_elements byte-identical GEO-Query vs REL-Query ({len(ids)} elements)", ge[:half] == ge[half:],
              ""))
    return R, n_out


def replay(suite, rec):
    """recompute one record from its baseline and actions and compare it with the stored record"""
    bad = []
    path = T.at(rec["baseline"])
    if T.sha_file(path) != rec["baseline_sha256"]:
        bad.append("baseline_sha256")
    aliases = T.load_aliases(rec["alias_file"])
    try:
        new, ex = edit_record(rec["id"], path, rec["actions"], aliases, {})
    except RuntimeError as e:
        return [f"op_failed:{e}"]
    bad += truth_problems(rec["truth"], new["truth"])
    for k in ("status_changes", "status_changes_alias", "margin_scope", "decisive_inputs", "transitive_cone",
              "transitive_cone_alias", "transitive_cone_fraction", "n_elements", "n_checks"):
        if new[k] != rec[k]:
            bad.append(k)
    if new["margin_violations"] or rec["margin_violations"]:
        bad.append("margin_violations")
    if new["contract_divergence"] or rec["contract_divergence"]:
        bad.append("contract_divergence")
    if T.sha(PQ.SYSTEM_PROMPT) != rec["system_prompt"]["sha256"] or \
            T.sha_file(T.at(rec["system_prompt"]["file"])) != rec["system_prompt"]["sha256"]:
        bad.append("system_prompt")
    for cond, meta in rec["prompts"].items():
        txt = user_prompt(suite, rec["actions"], cond, aliases)
        if T.sha(txt) != meta["sha256"]:
            bad.append(f"prompt_render:{cond}")
        if T.sha_file(T.at(meta["file"])) != meta["sha256"]:
            bad.append(f"prompt_file:{cond}")
    if "geo_full_prompt" in rec:
        fb = tv.open_copy(path)
        txt = full_state_prompt(suite, fb, rules.run_checks(fb), rec["actions"], aliases)
        if T.sha(txt) != rec["geo_full_prompt"]["sha256"]:
            bad.append("geo_full_render")
    return bad


def run_sub(args):
    p = subprocess.run([sys.executable, "-I", *map(str, args)], capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def load_bank(suite):
    return [T.load(p) for p in sorted(suite.bank.glob("*.json"))]
