"""Full-state rendering, opaque aliases and the independent determinability gate.

Every bank item must be uniquely determinable from queryable inputs. The check renders the whole pre-edit building
as one GEO-only text (rule text R1-R7, the edit, the pre-edit check inventory with status only for PASS and value +
threshold for FAIL, 4-decimal geometry, no relations) and runs an independent solver on that text alone. The
solver shares no code with the kernel; it infers relations from geometry as an engineer would:
  host of an opening  = the wall with the same axis whose centreline carries the opening centre and whose span
                        contains the opening span;
  wall contact        = an end of wall A lies on the centreline of a perpendicular wall B (within B's span); A's
                        end is then re-solved onto B's centreline after B moves; B's faces cut A's clear segments;
  space boundary      = the wall whose inner face coincides with a clear-extent edge and whose span covers it;
  route (R7)          = the room's door in a boundary wall shared with a corridor (centre inside the room's clear
                        extent), and that corridor.
An edit is determinable iff the solver's predicted change set equals the truth and its pre-edit statuses reproduce
the inventory exactly.

Renderer conditions: GEO (geometry only: openings carry centre_x, centre_y, axis, spans, width, height, sill), REL
(GEO + scene-wide relations: joins with end types, hosts, space boundaries, route registrations) and BEH (REL + the
regeneration contract). Opaque names W01.., D01.., G01.., S01.. are assigned per scene by a seeded shuffle and are
used in rendered text only; IFC files and internal check ids keep GlobalIds.
"""
from __future__ import annotations

import json
import random
import re

from bimforesight.common import stable_int
from bimforesight.kernel import rules

ALIAS_SEED = 20261112        # seed of the per-scene alias shuffle
FULL_STATE_CONDS = ("GEO", "REL", "BEH")
EDIT_HEADER = "EDIT (frozen action list, applied in this order):"   # verbatim wording of the prompts the models saw

SYSTEM_PROMPT = ("You are a BIM model analysis assistant. You predict how the results of automated model checks "
                 "change when a given edit is applied to an IFC building model. You do not edit the model. "
                 "Reply with a single JSON object only.")


OUTPUT_TEXT = """OUTPUT: reply with ONE JSON object and nothing else:
{"notes": "<at most 3 short sentences>",
 "changes": [{"check_id": "<family>:<GUID or NEW_i>", "before": "pass|fail|absent", "after": "pass|fail|absent"}]}
List EVERY check instance whose status after the edit differs from its status before the edit, including instances
that will be created (before = absent) or removed (after = absent). Check instances you do not list are taken as
UNCHANGED. If you predict that nothing changes, return "changes": []. The i-th create_opening operation in the
action list creates the element NEW_i (NEW_1, NEW_2, ...); refer to its checks as e.g. "opening_fit:NEW_1"."""


def _action_lines(actions):
    out, n = [], 0
    for a in actions:
        a = dict(a)
        tag = ""
        if a.get("op") == "create_opening":
            n += 1
            tag = f"   -> creates NEW_{n}"
        out.append(json.dumps(a) + tag)
    return "\n".join(out)


R4 = lambda x: round(float(x), 4)  # noqa: E731


OPS_SEMANTICS = """OPERATION SEMANTICS (all coordinates in metres, world frame):
  move_element(guid, dx, dy): a wall moves only perpendicular to its axis (the along-axis component is ignored).
      A door/window moves only along the axis of the wall it sits in (the perpendicular component is ignored).
  set_dimension(guid, name, value): door/window width, height, or (windows only) sill. When the width changes the
      opening's start coordinate (its lower end along the wall axis) stays fixed and the opening grows or shrinks at
      its upper end. Walls: thickness or height.
  create_opening(host, kind, start, width, height, sill): adds a door or window to wall `host`; `start` is the
      WORLD coordinate along that wall's axis where the new opening begins.
  delete_opening(guid): removes the door/window and its opening.
All operations of the edit are applied first, in the listed order; the model is then regenerated once."""


TOOL_CONTRACT = """TOOL CONTRACT (derived behaviour of the modelling tool, applied in the single regeneration after all operations):
  - Wall end points are re-solved from the wall joins: a wall whose ATSTART / ATEND end is joined to another wall
    starts / ends on that wall's centreline (its axis coordinate = the other wall's centreline position), so when a
    wall moves perpendicular to its axis, every wall joined to it at an end stretches or shrinks. A join at ATPATH
    (meeting the other wall mid-span) never shortens or lengthens the wall that is met mid-span.
  - Hosted doors/windows use raw IFC relative placement and are NOT compensated: each door/window sits at a fixed
    offset from its host wall's START point. When a wall's start point moves because of a join, its doors/windows
    keep that offset and therefore shift along the wall axis together with the start point.
  - Doors/windows move with their host wall when the wall moves perpendicular to its axis (their position along the
    wall axis is unchanged by such a move).
  - Every room/corridor clear extent is recomputed from its four bounding walls (clear extent = from the inner face
    of one bounding wall to the inner face of the opposite one); net floor area = clear x-extent * clear y-extent.
    The corridor centreline and the corridor's east-end inner face used by route_distance therefore follow the
    recomputed corridor extent."""


GEO_NOTE = ("Relations between elements (wall joins, which wall hosts each door/window, which walls bound each space, "
            "route registrations) are not listed in this task.")


REL_NOTE = ("Relations are listed for the WHOLE model: wall joins with end types (ATSTART / ATEND / ATPATH; a wall "
            "with an empty joins list is joined to nothing), hosted doors/windows and their host wall, the four "
            "bounding walls of every space, and for every room registered for route checking its egress door and "
            "corridor.")


# ----------------------------------------------------------------------------- aliases
def make_aliases(f, sid):
    """{guid: alias}; walls W, doors D, windows G, spaces S; seeded per-scene shuffle (independent of creation order)"""
    rng = random.Random(stable_int(ALIAS_SEED, "alias", sid))
    out = {}
    for cls, pre in (("IfcWall", "W"), ("IfcDoor", "D"), ("IfcWindow", "G"), ("IfcSpace", "S")):
        gs = sorted(e.GlobalId for e in f.by_type(cls))
        rng.shuffle(gs)
        for i, g in enumerate(gs, 1):
            out[g] = f"{pre}{i:02d}"
    return out


def alias_table(f, aliases):
    by = {e.GlobalId: e for e in f.by_type("IfcRoot")}
    return {a: dict(guid=g, name=by[g].Name, ifc_class=by[g].is_a()) for g, a in sorted(aliases.items(), key=lambda x: x[1])}


# ----------------------------------------------------------------------------- records
def _joins(f, aliases):
    out = {g: [] for g in aliases}
    for r in f.by_type("IfcRelConnectsPathElements"):
        a, b = r.RelatingElement.GlobalId, r.RelatedElement.GlobalId
        out[a].append({"other": aliases[b], "this_end": r.RelatingConnectionType, "other_end": r.RelatedConnectionType})
        out[b].append({"other": aliases[a], "this_end": r.RelatedConnectionType, "other_end": r.RelatingConnectionType})
    for g in out:
        out[g].sort(key=lambda d: d["other"])
    return out


def wall_rec(v, g, aliases, rel, joins):
    w = v.walls[g]
    ax = w["orient"]
    other = "y" if ax == "x" else "x"
    d = {"alias": aliases[g], "guid": g, "ifc_class": "IfcWall", "IsExternal": bool(w["ext"]), "axis": ax,
         f"centreline_{other}": R4(w["perp"]), f"spans_{ax}": [R4(w["start"]), R4(w["end"])],
         "thickness": R4(w["t"]), "height": R4(w["h"])}
    if rel:
        d["joins"] = joins.get(g, [])
        d["hosts"] = sorted(aliases[x] for x in w["fills"] if x in v.fills)
    return d


def fill_rec(v, g, aliases, rel):
    d = v.fills[g]
    w = v.walls[d["host"]]
    ax = w["orient"]
    mid = (d["lo"] + d["hi"]) / 2
    cx, cy = (mid, w["perp"]) if ax == "x" else (w["perp"], mid)
    r = {"alias": aliases[g], "guid": g, "ifc_class": "IfcDoor" if d["kind"] == "door" else "IfcWindow",
         "axis": ax, "centre_x": R4(cx), "centre_y": R4(cy), f"spans_{ax}": [R4(d["lo"]), R4(d["hi"])],
         "width": R4(d["w"]), "height": R4(d["h"]), "sill": R4(d["sill"])}
    if rel:
        r["host_wall"] = aliases[d["host"]]
    return r


def space_rec(v, g, aliases, rel, routes):
    s = v.spaces[g]
    r = {"alias": aliases[g], "guid": g, "ifc_class": "IfcSpace", "ObjectType": s["kind"],
         "clear_x": [R4(s["xmin"]), R4(s["xmax"])], "clear_y": [R4(s["ymin"]), R4(s["ymax"])],
         "net_floor_area_m2": R4(s["area"])}
    if rel:
        r["bounded_by"] = {side: aliases[s["bnd"][side]] for side in ("S", "N", "W", "E") if side in s["bnd"]}
        if g in routes:
            door, corr = routes[g]
            r["route"] = {"door": aliases[door], "corridor": aliases[corr]}
    return r


def model_state(f, aliases, rel):
    v = rules.View(f)
    j = _joins(f, aliases) if rel else {}
    routes = rules.route_registrations(f)
    key = lambda x: x["alias"]  # noqa: E731
    return {"walls": sorted((wall_rec(v, g, aliases, rel, j) for g in v.walls), key=key),
            "doors_windows": sorted((fill_rec(v, g, aliases, rel) for g in v.fills), key=key),
            "spaces": sorted((space_rec(v, g, aliases, rel, routes) for g in v.spaces), key=key)}


def inventory_text(res, aliases):
    rows = []
    for cid, r in res.items():
        a = aliases.get(r["subject"], "?")
        line = f"- {cid} | {r['family']} | subject {a} | {'PASS' if r['passed'] else 'FAIL'}"
        if not r["passed"]:
            line += f" | value {r['value']} | threshold {r['threshold']}"
        rows.append(((a, r["family"]), line))
    return "\n".join(x for _, x in sorted(rows))


def action_text(actions):
    return _action_lines(actions)


def build_prompt(f_before, res_before, actions, cond, aliases):
    assert cond in FULL_STATE_CONDS, cond
    rel = cond in ("REL", "BEH")
    parts = ["TASK: The edit below will be applied to the IFC model described here. Predict which automated check "
             "instances change status because of the edit (pass -> fail, fail -> pass, created, removed).", "",
             "RULES CHECKED:", rules.REQUIREMENTS_TEXT, "", rules.CHECK_DEFS, "", OPS_SEMANTICS, "",
             EDIT_HEADER, action_text(actions), "",
             "PRE-EDIT CHECK INVENTORY (every check instance that exists before the edit; current values are shown "
             "only for failing instances):", inventory_text(res_before, aliases), "",
             "PRE-EDIT MODEL STATE (all walls, doors/windows and spaces; element labels such as W01 are arbitrary "
             "identifiers; coordinates in metres, world frame, 4 decimals). " + (REL_NOTE if rel else GEO_NOTE),
             json.dumps(model_state(f_before, aliases, rel), indent=1), ""]
    if cond == "BEH":
        parts += [TOOL_CONTRACT, ""]
    parts += [OUTPUT_TEXT]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- leakage check
ELEMENT_CLASSES = ("IfcWall", "IfcDoor", "IfcWindow", "IfcSpace", "IfcOpeningElement")


FORBIDDEN_ALWAYS = ["Clear segments of a wall are bounded by", "pred_value", "seeded", "probe", "control edit",
                    "LOCAL", "REMOTE", "JOIN-Cut", "JOIN-Trim", "uninferable", "B-R"]


REL_MARKERS = ['"joins"', '"hosts"', '"host_wall"', '"bounded_by"']


def original_names(f, sid):
    names = {e.Name for cls in ELEMENT_CLASSES for e in f.by_type(cls) if e.Name}
    return sorted(names | {sid})


def leakage_check(prompt, f, sid, cond, res_before):
    """-> list of violations (empty = clean)"""
    bad = []
    for nm in original_names(f, sid):
        if re.search(r"(?<![A-Za-z0-9_$\-])" + re.escape(nm) + r"(?![A-Za-z0-9_$\-])", prompt):
            bad.append(f"original_name:{nm}")
    for s in FORBIDDEN_ALWAYS:
        if s in prompt:
            bad.append(f"forbidden:{s}")
    if '"IsExternal"' not in prompt:
        bad.append("missing:IsExternal")
    kinds = {r.ObjectType for r in f.by_type("IfcSpace")}
    for k in kinds:
        if f'"ObjectType": "{k}"' not in prompt:
            bad.append(f"missing:ObjectType {k}")
    has_rel = [m for m in REL_MARKERS if m in prompt]
    if cond == "GEO" and has_rel:
        bad.append(f"GEO_has_relations:{has_rel}")
    if cond == "GEO" and '"route"' in prompt:
        bad.append("GEO_has_route")
    if cond in ("REL", "BEH") and len(has_rel) != len(REL_MARKERS):
        bad.append("REL_missing_relations")
    if cond in ("REL", "BEH") and rules.route_registrations(f) and '"route"' not in prompt:
        bad.append("REL_missing_route")
    if (cond == "BEH") != ("TOOL CONTRACT" in prompt):
        bad.append("tool_contract_condition_mismatch")
    for line in prompt.splitlines():
        if line.startswith("- ") and "| PASS" in line and ("value" in line or "threshold" in line):
            bad.append("PASS_value_shown")
            break
    for key in ('"x":', '"y":'):
        if key in prompt:
            bad.append(f"bare_key:{key}")
    n_inv = sum(1 for line in prompt.splitlines() if line.startswith("- ") and " | subject " in line)
    if n_inv != len(res_before):
        bad.append(f"inventory_count:{n_inv}!={len(res_before)}")
    return bad


# ----------------------------------------------------------------------------- independent solver
SOLVER_EPS = 1e-3


SOLVER_RULE = dict(door_width=0.85, edge_clear=0.10, lintel=0.20, corridor_width=1.12, room_area=6.5, window_ratio=0.08,
            route=8.0)


def parse_prompt(txt):
    lines = txt.splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(EDIT_HEADER.split(",")[0]))
    actions = []
    for ln in lines[i + 1:]:
        if not ln.strip():
            break
        actions.append(json.loads(ln.split("   -> creates")[0]))
    inv = {}
    for ln in lines:
        m = re.match(r"- (\S+) \| (\w+) \| subject (\S+) \| (PASS|FAIL)", ln)
        if m:
            inv[m.group(1)] = dict(family=m.group(2), alias=m.group(3), status=m.group(4).lower())
    k = txt.index("PRE-EDIT MODEL STATE")
    state, _ = json.JSONDecoder().raw_decode(txt[txt.index("{", k):])
    return actions, inv, state


class Model:
    def __init__(self, state):
        self.walls, self.fills, self.spaces = {}, {}, {}
        for w in state["walls"]:
            ax = w["axis"]
            other = "y" if ax == "x" else "x"
            s, e = w[f"spans_{ax}"]
            self.walls[w["guid"]] = dict(axis=ax, perp=w[f"centreline_{other}"], start=s, end=e, t=w["thickness"],
                                         h=w["height"], ext=w["IsExternal"])
        for d in state["doors_windows"]:
            ax = d["axis"]
            lo, hi = d[f"spans_{ax}"]
            cross = d["centre_y"] if ax == "x" else d["centre_x"]
            self.fills[d["guid"]] = dict(kind="door" if d["ifc_class"] == "IfcDoor" else "window", axis=ax, lo=lo,
                                         hi=hi, cross=cross, w=d["width"], h=d["height"], sill=d["sill"])
        for s in state["spaces"]:
            self.spaces[s["guid"]] = dict(kind=s["ObjectType"], xmin=s["clear_x"][0], xmax=s["clear_x"][1],
                                          ymin=s["clear_y"][0], ymax=s["clear_y"][1])
        self.infer()

    # ------------------------------------------------------------------ relations from geometry (pre-edit)
    def infer(self):
        W = self.walls
        for g, d in self.fills.items():
            c = [wg for wg, w in W.items() if w["axis"] == d["axis"] and abs(w["perp"] - d["cross"]) < SOLVER_EPS
                 and w["start"] - SOLVER_EPS <= d["lo"] and d["hi"] <= w["end"] + SOLVER_EPS]
            assert len(c) == 1, f"host of {g} not unique: {c}"
            d["host"] = c[0]
        self.end_on = {}      # (wall, 'start'|'end') -> wall whose centreline it ends on
        self.contact = {g: set() for g in W}
        for a, wa in W.items():
            for b, wb in W.items():
                if a == b or wa["axis"] == wb["axis"]:
                    continue
                for end in ("start", "end"):
                    if abs(wa[end] - wb["perp"]) < SOLVER_EPS and wb["start"] - SOLVER_EPS <= wa["perp"] <= wb["end"] + SOLVER_EPS:
                        self.end_on[(a, end)] = b
                        self.contact[a].add(b)
                        self.contact[b].add(a)
        for g, s in self.spaces.items():
            bnd = {}
            for wg, w in W.items():
                if w["axis"] == "y" and w["start"] - SOLVER_EPS <= s["ymin"] and s["ymax"] <= w["end"] + SOLVER_EPS:
                    if abs(w["perp"] + w["t"] / 2 - s["xmin"]) < SOLVER_EPS:
                        bnd["W"] = wg
                    if abs(w["perp"] - w["t"] / 2 - s["xmax"]) < SOLVER_EPS:
                        bnd["E"] = wg
                if w["axis"] == "x" and w["start"] - SOLVER_EPS <= s["xmin"] and s["xmax"] <= w["end"] + SOLVER_EPS:
                    if abs(w["perp"] + w["t"] / 2 - s["ymin"]) < SOLVER_EPS:
                        bnd["S"] = wg
                    if abs(w["perp"] - w["t"] / 2 - s["ymax"]) < SOLVER_EPS:
                        bnd["N"] = wg
            assert len(bnd) == 4, f"space {g} boundaries not inferable: {bnd}"
            s["bnd"] = bnd

    # ------------------------------------------------------------------ edit
    def apply(self, actions):
        for a in actions:
            if a["op"] == "move_element" and a["guid"] in self.walls:
                w = self.walls[a["guid"]]
                d = float(a.get("dy", 0) or 0) if w["axis"] == "x" else float(a.get("dx", 0) or 0)
                w["perp"] += d
                for f in self.fills.values():
                    if f["host"] == a["guid"]:
                        f["cross"] += d
            elif a["op"] == "move_element" and a["guid"] in self.fills:
                f = self.fills[a["guid"]]
                d = float(a.get("dx", 0) or 0) if f["axis"] == "x" else float(a.get("dy", 0) or 0)
                f["lo"] += d
                f["hi"] += d
            elif a["op"] == "set_dimension" and a["guid"] in self.fills and a["name"] == "width":
                f = self.fills[a["guid"]]
                f["w"] = float(a["value"])
                f["hi"] = f["lo"] + f["w"]
            else:
                raise NotImplementedError(a)
        for (g, end), b in self.end_on.items():      # end points re-solved onto the (moved) centreline
            self.walls[g][end] = self.walls[b]["perp"]
        for s in self.spaces.values():
            b = s["bnd"]
            s["xmin"] = self.walls[b["W"]]["perp"] + self.walls[b["W"]]["t"] / 2
            s["xmax"] = self.walls[b["E"]]["perp"] - self.walls[b["E"]]["t"] / 2
            s["ymin"] = self.walls[b["S"]]["perp"] + self.walls[b["S"]]["t"] / 2
            s["ymax"] = self.walls[b["N"]]["perp"] - self.walls[b["N"]]["t"] / 2

    # ------------------------------------------------------------------ rules
    def segments(self, wg):
        w = self.walls[wg]
        cuts = sorted((self.walls[j]["perp"] - self.walls[j]["t"] / 2, self.walls[j]["perp"] + self.walls[j]["t"] / 2)
                      for j in self.contact[wg])
        segs, cur = [], w["start"]
        for a, b in cuts:
            if a > cur:
                segs.append((cur, min(a, w["end"])))
            cur = max(cur, b)
        if cur < w["end"]:
            segs.append((cur, w["end"]))
        return segs

    def _in_extent(self, s, f):
        lo, hi = (s["xmin"], s["xmax"]) if f["axis"] == "x" else (s["ymin"], s["ymax"])
        return lo <= (f["lo"] + f["hi"]) / 2 <= hi

    def corridor_doors(self, room):
        s = self.spaces[room]
        out = []
        for wg in s["bnd"].values():
            corrs = [cg for cg, c in self.spaces.items() if c["kind"] == "CORRIDOR" and wg in c["bnd"].values()]
            for fg, f in self.fills.items():
                if f["kind"] == "door" and f["host"] == wg and corrs and self._in_extent(s, f):
                    out.append((fg, corrs[0]))
        return out

    def checks(self, inv):
        """-> {check_id: (value, pass)} for every inventory instance"""
        out = {}
        for cid, meta in inv.items():
            fam, g = cid.split(":", 1)
            if fam == "door_width":
                v = self.fills[g]["w"]
                out[cid] = (v, v >= SOLVER_RULE["door_width"] - 1e-9)
            elif fam == "opening_fit":
                f = self.fills[g]
                c = (f["lo"] + f["hi"]) / 2
                seg = next((s for s in self.segments(f["host"]) if s[0] <= c <= s[1]), None)
                m = -1.0 if seg is None else min(f["lo"] - seg[0], seg[1] - f["hi"])
                for og, o in self.fills.items():
                    if og != g and o["host"] == f["host"]:
                        m = min(m, max(o["lo"] - f["hi"], f["lo"] - o["hi"]))
                top = self.walls[f["host"]]["h"] - SOLVER_RULE["lintel"] - (f["sill"] + f["h"])
                out[cid] = (m, m >= SOLVER_RULE["edge_clear"] - 1e-9 and top >= -1e-9)
            else:
                s = self.spaces[g]
                dx, dy = s["xmax"] - s["xmin"], s["ymax"] - s["ymin"]
                area = max(0.0, dx) * max(0.0, dy)
                if fam == "corridor_width":
                    v = min(dx, dy)
                    out[cid] = (v, v >= SOLVER_RULE["corridor_width"] - 1e-9)
                elif fam == "room_area":
                    out[cid] = (area, area >= SOLVER_RULE["room_area"] - 1e-9)
                elif fam == "window_ratio":
                    glaz = sum(f["w"] * f["h"] for f in self.fills.values() if f["kind"] == "window"
                               and f["host"] in s["bnd"].values() and self.walls[f["host"]]["ext"]
                               and self._in_extent(s, f))
                    v = glaz / area if area > 1e-9 else 0.0
                    out[cid] = (v, v >= SOLVER_RULE["window_ratio"] - 1e-9)
                elif fam == "egress":
                    n = len(self.corridor_doors(g))
                    out[cid] = (n, n >= 1)
                elif fam == "route_distance":
                    cd = self.corridor_doors(g)
                    assert len(cd) == 1, f"route door of {g} not unique: {cd}"
                    fg, cg = cd[0]
                    f, C = self.fills[fg], self.spaces[cg]
                    mid = (f["lo"] + f["hi"]) / 2
                    px, py = (mid, f["cross"]) if f["axis"] == "x" else (f["cross"], mid)
                    L = abs(py - (C["ymin"] + C["ymax"]) / 2) + abs(C["xmax"] - px)
                    out[cid] = (L, L <= SOLVER_RULE["route"] + 1e-9)
                else:
                    raise NotImplementedError(fam)
        return out


def solve(prompt_txt):
    """-> dict(pre_matches_inventory, pre_mismatches, predicted_changes{cid: (before, after)}, values)"""
    actions, inv, state = parse_prompt(prompt_txt)
    m = Model(state)
    pre = m.checks(inv)
    mism = sorted(cid for cid, (_, ok) in pre.items() if ("pass" if ok else "fail") != inv[cid]["status"])
    m.apply(actions)
    post = m.checks(inv)
    changes = {cid: (inv[cid]["status"], "pass" if post[cid][1] else "fail") for cid in inv
               if ("pass" if post[cid][1] else "fail") != inv[cid]["status"]}
    return dict(pre_matches_inventory=not mism, pre_mismatches=mism, predicted_changes=changes,
                post_values={cid: post[cid][0] for cid in inv}, pre_values={cid: pre[cid][0] for cid in inv})


def gate(prompt_txt, truth):
    """compare solver vs the truth ({cid: {before, after}}) -> dict(ok, ...)"""
    s = solve(prompt_txt)
    true_changes = {cid: (t["before"], t["after"]) for cid, t in truth.items() if t["before"] != t["after"]}
    ok = s["pre_matches_inventory"] and s["predicted_changes"] == true_changes
    return dict(ok=ok, pre_matches_inventory=s["pre_matches_inventory"], pre_mismatches=s["pre_mismatches"],
                solver_changes=sorted(s["predicted_changes"]), truth_changes=sorted(true_changes))
