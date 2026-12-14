"""Directed dependency graph on the pre-edit model, mechanism labels and offline re-check selectors.

G = (V_elem U V_check, E_IFC U E_regen U E_check), built on the PRE-edit model:
  E_IFC   (static structure, what REL-Query discloses): host (fill -> wall), join (wall <-> wall, with end types),
          boundary (space -> wall, side), route (room -> door, room -> corridor; only R7-registered rooms).
  E_regen (regeneration, directed source -> derived): wall A -> wall B if B's ATSTART/ATEND is joined to A (B's end
          point is re-solved from A's centreline); wall -> each hosted door/window (moves with the wall perpendicular
          to its axis); wall -> each space it bounds (clear extent / area recomputed).
  E_check (what a checker reads directly): element -> check for every element in the check's `direct_inputs`.

Mechanism classes per (edit, check), decided from the pre-edit graph, in priority order:
  LOCAL(a) check subject is the edited element;
  LOCAL(b) subject is a door/window on the edited wall, or on the same host wall as the edited door/window;
  LOCAL(c) subject is a space directly bounded by the edited wall or by the edited opening's host wall;
  JOIN     subject is an opening (opening_fit) on another wall joined (IfcRelConnectsPathElements) to the edited
           wall; subtype JOIN-Cut if the edited wall meets the host mid-span, JOIN-Trim if at the host's end;
  REMOTE   route_distance on a room NOT bounded by the edited wall, where a DIFFERENT intermediate element in the
           check's direct inputs is an E_regen successor of the edited wall and actually changed, and the room's door
           did not change. The chain [edited, intermediate, check] is recorded;
  UNCLASSIFIED otherwise.

Selectors (recall vs re-check fraction against the truth): Pre-edit Direct (checks whose pre-edit direct inputs
intersect the edited elements), Post-edit Diff (execute first, re-check checks whose direct inputs intersect the
elements that changed) and the closure self-check over E_regen* o E_check.
"""
from __future__ import annotations

from collections import deque

from bimforesight.kernel import model, rules

CLASSES = ("LOCAL", "JOIN", "REMOTE")


# ----------------------------------------------------------------------------- graph
def build_graph(f, res):
    v = rules.View(f)
    ends, joined = model.wall_ends(f)
    G = dict(nodes={}, ifc=[], regen=[], check=[])
    for g, w in v.walls.items():
        G["nodes"][g] = "wall"
    for g, d in v.fills.items():
        G["nodes"][g] = d["kind"]
        G["ifc"].append(("host", g, d["host"]))
        G["regen"].append((d["host"], g, "hosted_position"))
    for g, s in v.spaces.items():
        G["nodes"][g] = s["kind"].lower()
        for side, wg in s["bnd"].items():
            G["ifc"].append(("boundary", g, wg))
            G["regen"].append((wg, g, "space_extent"))
    for r in f.by_type("IfcRelConnectsPathElements"):
        a, b = r.RelatingElement.GlobalId, r.RelatedElement.GlobalId
        G["ifc"].append(("join", a, b))
    for g in v.walls:  # B's end re-solved from A  =>  A -> B
        for end in ("ATSTART", "ATEND"):
            a = ends[g][end]
            if a is not None:
                G["regen"].append((a, g, f"endpoint_{end}"))
    for room, (door, corr) in _routes(f).items():
        G["ifc"].append(("route", room, door))
        G["ifc"].append(("route", room, corr))
    for cid, r in res.items():
        G["nodes"][cid] = "check"
        for x in r["direct_inputs"]:
            G["check"].append((x, cid, r["family"]))
    G["regen_succ"] = {}
    for a, b, _ in G["regen"]:
        G["regen_succ"].setdefault(a, set()).add(b)
    G["ifc_degree"] = {}
    for _, a, b in G["ifc"]:
        G["ifc_degree"][a] = G["ifc_degree"].get(a, 0) + 1
        G["ifc_degree"][b] = G["ifc_degree"].get(b, 0) + 1
    G["joined"] = joined
    G["ends"] = ends
    return G


def _routes(f):
    return rules.route_registrations(f)


def regen_reach(G, sources):
    """E_regen* successors of `sources` (including the sources)"""
    seen, dq = set(sources), deque(sources)
    while dq:
        x = dq.popleft()
        for y in G["regen_succ"].get(x, ()):
            if y not in seen:
                seen.add(y)
                dq.append(y)
    return seen


def causal_features(G, edited, cid):
    """shortest edited -> check path over E_regen U E_check: (path length, #E_regen edges on it, path)"""
    adj = {}
    for a, b, _ in G["regen"]:
        adj.setdefault(a, []).append((b, 1))
    for a, b, _ in G["check"]:
        adj.setdefault(a, []).append((b, 0))
    best = None
    for e in edited:
        prev = {e: None}
        dq = deque([e])
        while dq:
            x = dq.popleft()
            if x == cid:
                break
            for y, _ in adj.get(x, ()):
                if y not in prev:
                    prev[y] = x
                    dq.append(y)
        if cid in prev:
            path, x = [], cid
            while x is not None:
                path.append(x)
                x = prev[x]
            path.reverse()
            n_regen = sum(1 for a, b in zip(path, path[1:]) if b in G["regen_succ"].get(a, ()))
            if best is None or len(path) < len(best[2]):
                best = (len(path) - 1, n_regen, path)
    return best or (None, None, None)


# ----------------------------------------------------------------------------- edited / changed element sets
def edited_elements(actions):
    out = []
    for a in actions:
        for k in ("guid", "host"):
            if a.get(k) and a[k] not in out:
                out.append(a[k])
    return out


def changed_elements(diff):
    return set(diff["created"]) | set(diff["deleted"]) | set(diff["changed_attrs"]) | set(diff["changed_rels"])


# ----------------------------------------------------------------------------- classifier
def classify(f_before, G, actions, cid, r_before):
    """-> (class, subtype, chain) for one (edit, check) pair, decided on the PRE-edit graph only (before the
    candidate is executed). Single-op edits only. For REMOTE the realised chain (intermediate actually changed) is
    verified after execution by kernel.truth (`chain_verified`)."""
    edited = edited_elements(actions)
    assert len(edited) == 1, "the bank uses single-operation edits"
    E = edited[0]
    v = rules.View(f_before)
    subj, fam = r_before["subject"], r_before["family"]
    if E in v.walls:
        walls_w, e_is_wall = {E}, True
    elif E in v.fills:
        walls_w, e_is_wall = {v.fills[E]["host"]}, False
    else:
        return "UNCLASSIFIED", "edited_not_wall_or_fill", []
    if subj == E:
        return "LOCAL", "a", [E, cid]
    if subj in v.fills and v.fills[subj]["host"] in walls_w:
        return "LOCAL", "b", [E, v.fills[subj]["host"], cid] if not e_is_wall else [E, cid]
    if subj in v.spaces and set(v.spaces[subj]["bnd"].values()) & walls_w:
        return "LOCAL", "c", [E, subj, cid]
    if e_is_wall and subj in v.fills and fam == "opening_fit":
        host = v.fills[subj]["host"]
        if host in G["joined"].get(E, set()):
            sub = "JOIN-Trim" if E in G["ends"][host].values() else "JOIN-Cut"
            return "JOIN", sub, [E, host, cid]
    if e_is_wall and subj in v.spaces and fam == "route_distance":
        door = [x for x in r_before["direct_inputs"] if x in v.fills]
        reach = regen_reach(G, [E])
        mids = [x for x in r_before["direct_inputs"]
                if x not in (subj, *door) and x in G["regen_succ"].get(E, ())]
        if mids and not (set(door) & reach):
            return "REMOTE", "corridor_centreline", [E, mids[0], cid]
    return "UNCLASSIFIED", "", []


# ----------------------------------------------------------------------------- selectors
def _union_universe(res_b, res_a):
    return sorted(set(res_b) | set(res_a))


def _direct(res_b, res_a, cid):
    s = set()
    for r in (res_b.get(cid), res_a.get(cid)):
        if r:
            s |= set(r["direct_inputs"])
    return s


def pre_edit_direct(res_b, res_a, actions):
    ed = set(edited_elements(actions))
    out = set()
    for cid in _union_universe(res_b, res_a):
        r = res_b.get(cid) or res_a.get(cid)   # new checks (none in the bank) fall back to their post-edit inputs
        if set(r["direct_inputs"]) & ed:
            out.add(cid)
    return out


def post_edit_diff(res_b, res_a, diff):
    ch = changed_elements(diff)
    return {cid for cid in _union_universe(res_b, res_a) if _direct(res_b, res_a, cid) & ch}


def llm_foresight(parsed_changes, truth_before=None):
    """-> the model's predicted re-check set (check ids).
    parsed_changes: {check_id: (pred_before, pred_after)} (prompts.parse(...)['changes'] keyed by real check id), or
    a plain iterable of check ids. With `truth_before` ({check_id: pre-edit status}) an entry whose pred_after equals
    the true pre-edit status is a no-change prediction (the scorer reads it as UNCHANGED) and is dropped."""
    if truth_before is None or not isinstance(parsed_changes, dict):
        return set(parsed_changes)
    return {cid for cid, (_, after) in parsed_changes.items() if after != truth_before.get(cid)}


def closure_declared(res_b, res_a, actions):
    ed = set(edited_elements(actions))
    out = set()
    for cid in _union_universe(res_b, res_a):
        r = res_b.get(cid) or res_a.get(cid)
        if set(r["transitive_inputs"]) & ed:
            out.add(cid)
    return out


def closure_graph(G, res_b, res_a, actions):
    reach = regen_reach(G, edited_elements(actions))
    return {cid for cid in _union_universe(res_b, res_a) if _direct(res_b, res_a, cid) & reach}


def selector_metrics(recheck, trans):
    changed = {c for c, t in trans.items() if t["before"] != t["after"]}
    universe = set(trans)
    hit = recheck & changed
    return dict(n_universe=len(universe), n_changed=len(changed), n_recheck=len(recheck & universe),
                n_hit=len(hit), recall=(len(hit) / len(changed)) if changed else None,
                recheck_fraction=len(recheck & universe) / len(universe) if universe else None,
                missed=sorted(changed - recheck))


# ----------------------------------------------------------------------------- relation inferability (REL meta)
def relation_inferability(f):
    """Which E_IFC relations are implied by geometry alone (section F: record what REL adds)."""
    v = rules.View(f)
    joined = {tuple(sorted((r.RelatingElement.GlobalId, r.RelatedElement.GlobalId)))
              for r in f.by_type("IfcRelConnectsPathElements")}
    rows = []
    ws = list(v.walls.items())
    for i, (a, wa) in enumerate(ws):
        for b, wb in ws[i + 1:]:
            if wa["orient"] == wb["orient"]:
                continue
            # contact: an end of one wall lies on the other's centreline, inside its span
            touch = any(abs(e - wb["perp"]) < 1e-6 and wb["start"] - 1e-6 <= wa["perp"] <= wb["end"] + 1e-6
                        for e in (wa["start"], wa["end"])) or \
                any(abs(e - wa["perp"]) < 1e-6 and wa["start"] - 1e-6 <= wb["perp"] <= wa["end"] + 1e-6
                    for e in (wb["start"], wb["end"]))
            j = tuple(sorted((a, b))) in joined
            if touch or j:
                rows.append(dict(relation="join", a=a, b=b, geometric_contact=touch, declared=j,
                                 inferable_from_geometry=touch == j))
    for g, d in v.fills.items():
        h = v.walls[d["host"]]
        # unique wall whose centreline carries the opening span (GEO gives the opening's world centre + axis)
        cands = [wg for wg, w in v.walls.items() if w["orient"] == h["orient"] and abs(w["perp"] - h["perp"]) < 1e-6
                 and w["start"] - 1e-6 <= d["lo"] and d["hi"] <= w["end"] + 1e-6]
        rows.append(dict(relation="host", a=g, b=d["host"], geometric_contact=d["host"] in cands, declared=True,
                         inferable_from_geometry=cands == [d["host"]]))
    face = {"W": ("xmin", 1), "E": ("xmax", -1), "S": ("ymin", 1), "N": ("ymax", -1)}
    for g, s in v.spaces.items():
        for side, wg in s["bnd"].items():
            k, sg = face[side]
            w = v.walls[wg]
            touch = abs(s[k] - (w["perp"] + sg * w["t"] / 2)) < 1e-6
            rows.append(dict(relation="boundary", a=g, b=wg, geometric_contact=touch, declared=True,
                             inferable_from_geometry=touch))
    for room, (door, corr) in _routes(f).items():
        rows.append(dict(relation="route", a=room, b=f"{door}|{corr}", geometric_contact=True, declared=True,
                         inferable_from_geometry=True))
    return rows
