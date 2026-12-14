"""TU Wien probe bank, episode schedule, prompts and episode materialization.

Rule text for every item = TU Wien rule set TWP (R1, R3-R7 with the circulation-distance limits, no R2 opening_fit)
plus the storey-exit served-area rule R8. Items: damaging edits by circulation distance d and rule family, each with a
near-miss or (served_area) zero-shift control where one exists. The tool layer is engine.RealQueryEngine on the
prepared IFC (sha256-bound) with the checker's own space polygons; TWP records are scored with the real-model field
witness and the TWP answer families (scoring.score.TWP_PROFILE)."""
from __future__ import annotations

import contextlib
import json
import random
import re
import sys
from pathlib import Path

from bimforesight import common as T
from bimforesight.benchmark.determinability import EDIT_HEADER
from bimforesight.agent import prompts as PQ
from bimforesight.agent import tools as P

TWP = T.DATA / "twp"
BANK, PROMPTS = TWP / "bank", TWP / "prompts"
PLAN = TWP / "plan.json"
ITEMS = T.DATA / "items" / "twp23.json"
ARMS = T.DATA / "arms" / "qwen_twp.json"
POLYS = TWP / "space_polygons.json"
CAND = T.DATA / "twp" / "preparation" / "probe_tw_candidates.json"
ALIAS_FILE = "data/twp/aliases/TUW.json"
ROOMS_FILE = "data/twp/preparation/tuwien_rooms.json"        # engine_tw.space_roles reads it at every materialize
PREPARED = "models/tuwien/prepared/tuwien_prepared.ifc"
PREPARED_SHA256 = "ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4"
CONTRACT = "tuwien_probe"
SCENE = "TUW"
COND = "REL-Query"
KIND = {("served_area", "d=2"): "served_area_d2", ("served_area", "d>=3"): "served_area_d3",
        ("route_distance", "d<=1"): "route_d1", ("corridor_width", "d<=1"): "corridor_d1"}
GERMAN = ("Zimmer", "Wohnk", "Vorr", "Gang", "Treppen", "Bad", "Abst", "Keller", "Kinder", "Schlaf", "Flur", "Stiege")
NATIVE_STOREYS = ("UG1", "EG", "OG1", "DG1", "DG2")


# ----------------------------------------------------------------------------- rule text (identical for every item)
RULES = """All coordinates are world x, y in metres (the plan is rotated: nothing is axis-aligned). Every rule passes when
its value is on the right side of its limit; equality passes. Definitions used by the rules:
- Space polygon = get_elements polygon_xy (the clear floor polygon at 1.0 m above the storey floor, bounded only by the
  room-side faces of walls and by vertical virtual boundaries); area = net_floor_area_m2; centroid = centroid_xy.
- Wall centre line = axis_start -> axis_end (the wall body's ends); t = thickness. Door / window position =
  centre_xy (on the host wall's centre line), width, height, sill (above the host wall's base).
- An opening O LINKS a space S when the distance from O's centre_xy to S's polygon is <= t_host / 2 + 0.10 m. A door
  that links two spaces CONNECTS them. The rules cover the spaces with object_type ROOM, CIRCULATION or STAIR and the
  doors / windows that link at least one of them.
- A door's PASSAGE is the rectangle width x (t_host + 0.20 m) centred on its centre_xy, aligned with the host wall.
- STOREY EXIT: on storey {eg}, the door {main_door} (its centre_xy); on every other storey, any point of the virtual
  boundary between its CIRCULATION lobby and its STAIR space (listed under MODEL DATA; the truth samples these
  boundaries at points 0.02 m apart).
R1 door_width (each door): width >= {door_width} m.
R3 corridor_width (each CIRCULATION space with at least two portals): portals = the point of the space polygon's
  boundary nearest to each door that links the space, and the segments of each virtual boundary of the space. Let
  E(r) be the polygon eroded by r; a portal is attached to every connected piece of E(r) within r + 0.30 m of it.
  The value is the walking-path bottleneck 2r*: the smallest 2r at which some pair of portals no longer shares a
  piece (a recess up to 0.30 m deep never narrows the path; this is not the largest inscribed circle). Pass iff
  2r* >= {corridor_width} m.
R4 room_area (each HABITABLE room): area >= {room_area} m^2.
R5 window_ratio (each HABITABLE room): (sum of width x height of the windows that link the room through an external
  wall (is_external), plus the GLAZED DOORS listed under MODEL DATA that do so) / area >= {window_ratio}.
R6 egress (each ROOM; value 1 or 0): a room of a flat must be reachable from one of its flat's entrance doors through
  doors that connect spaces of that flat; a room outside the flats must be reachable through doors from a COMMON
  CIRCULATION space, or have its own door in an external wall. Pass iff the value >= 1.
R7 route_distance (each ROOM that has a route): a network whose nodes are the centre_xy of every door that connects
  two covered spaces plus the storey exits, and whose edges are, inside each ROOM or CIRCULATION space (never a STAIR),
  the shortest path between two of its nodes that stays inside its polygon or a door passage (bending only at
  polygon corners). The route length of room S = the minimum over S's doors d of [the shortest path inside S from S's
  centroid to d] + [the shortest network path from d to an exit of S's storey]. After leaving S the route may cross
  rooms and circulation spaces. Pass iff the length <= the room's limit in the LIMIT TABLE.
R8 served_area (each storey EXIT ELEMENT listed in the LIMIT TABLE): a room's R7 route ends at one exit element: the
  storey {eg} exit door, or the virtual boundary element (one of the lobby's virtual boundaries to the STAIR space) that
  contains the route's end point (the nearest exit point). The value is the sum of the areas of the HABITABLE rooms
  whose R7 route ends at that element (continuous m^2, no rounding). Pass iff the sum <= the element's limit in the
  LIMIT TABLE."""

CHECKS = """CHECK INSTANCES: one door_width instance per covered door; one corridor_width instance per CIRCULATION space
with at least two portals; one room_area and one window_ratio instance per HABITABLE room; one egress and one
route_distance instance per ROOM (route_distance only if the room has a route); one served_area instance per storey
exit listed in the LIMIT TABLE. A check id is "<family>:<subject id>" (subject =
the door for door_width, the exit (a door or a virtual boundary) for served_area, the space for all other families;
subject id = the element id used by the query tools).
There is no check inventory in this task: every check instance currently passes (get_building_summary lists no
failing check)."""

OPS = """OPERATION SEMANTICS (all coordinates in metres, world frame):
  move_element(element, dx, dy): a wall moves rigidly by (dx, dy), which is perpendicular to its centre line (along
      its normal_xy).
All operations of the edit are applied first, in the listed order; the model is then regenerated once.
REGENERATION (the single regeneration after all operations):
  - The doors / windows hosted in the moved wall move with it by (dx, dy).
  - Wall ends are re-solved from the wall connections (get_related_elements, IfcRelConnectsPathElements with
      this_end / other_end): a wall joined at its start or end to the moved wall stretches or shrinks to meet it; its
      own doors / windows keep their world position.
  - Every space polygon is re-derived from the new wall faces and the (unchanged) virtual boundaries, so the spaces
      on both sides of the moved wall change shape and area; every rule is then evaluated again on the new model.
  - Nothing else moves; in particular no door / window is shifted to stay inside a space or a wall segment."""

TOOLS = """QUERY TOOLS (every tool returns the PRE-EDIT model as JSON; element ids such as W001 are arbitrary labels; coordinates in metres, world frame, 4 decimals):
  - get_building_summary(): storeys, element counts per IFC class, pre-existing FAILING check issues
  - list_elements(ifc_class=None, storey=None, limit=50, offset=0): paged element ids, optional IFC class / storey filter
  - query_spatial_box(xmin, ymin, zmin, xmax, ymax, zmax, ifc_class=None, limit=50, offset=0): paged element ids whose bounding box intersects a 3D box
  - get_elements(element_ids): full geometry and attributes of up to 50 elements (walls: axis_start, axis_end, normal_xy, thickness, height, is_external; doors / windows: centre_xy, width, height, sill; spaces: object_type, polygon_xy, centroid_xy, net_floor_area_m2; virtual boundaries: segment_xy)
  - get_related_elements(element_ids, rel_types=None, limit=50, offset=0): native IFC relationships (one hop) of up to 50 elements, grouped by source element: space boundaries (physical and virtual), the openings filling a wall, and wall connections (this_end / other_end)"""


def model_data(D):
    """the model facts the rules need that the query tools do not expose (property sets), as tool ids"""
    L = ["MODEL DATA (from the model's property sets; not reported by the query tools):",
         f"- HABITABLE rooms: {', '.join(D['habitable'])}.",
         f"- COMMON CIRCULATION spaces: {', '.join(D['common'])}.",
         f"- GLAZED DOORS counted as windows by R5: {', '.join(D['glazed']) or 'none'}.",
         "- Flats (spaces of the flat; entrance doors):"]
    L += [f"    {f}: spaces {', '.join(v['spaces'])}; entrance doors {', '.join(v['entrance'])}"
          for f, v in D["flats"].items()]
    L.append("- Storey exits: " + "; ".join(f"storey {st}: {x}" for st, x in D["exits"].items()) + ".")
    return "\n".join(L)


def limit_table(D):
    L = ["LIMIT TABLE (per instance; the unedited model passes every instance):",
         "- route_distance (R7), per room, in m (each flat's rooms share the flat's limit):"]
    for z, v in D["route_limits"].items():
        L.append(f"    {', '.join(v['rooms'])}: <= {v['limit']:.4f}")
    L.append("- served_area (R8), per storey exit, in m^2:")
    for x, v in D["served_limits"].items():
        L.append(f"    served_area:{x} <= {v:.4f}")
    return "\n".join(L)


def rule_text(D):
    r = RULES
    for k, v in dict(eg=D["eg"], main_door=D["main_door"], door_width=D["thr"]["door_width"],
                     corridor_width=D["thr"]["corridor_width"], room_area=D["thr"]["room_area"],
                     window_ratio=D["thr"]["window_ratio"]).items():
        r = r.replace("{" + k + "}", str(v))
    return "\n\n".join([r, CHECKS, model_data(D), limit_table(D)])


def user_prompt(rec, D):
    parts = ["TASK: The edit below will be applied to the IFC building model behind the query tools. Predict which "
             "automated check instances change status because of the edit (pass -> fail, fail -> pass). The model "
             "itself is not shown here: inspect the pre-edit model with the query tools.", "",
             "RULES CHECKED:", rule_text(D), "", OPS, "",
             EDIT_HEADER,
             "\n".join(json.dumps(a) for a in rec["actions_alias"]), "", TOOLS, "", PQ.OUTPUT_TEXT]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- build


def model_facts(cand, base, g2a):
    """rule-text data and truth inputs from the checker's own base state (rule set TWP + the limit table)"""
    cfg, snap = base.cfg, base.snap
    a = lambda g: g2a[g]  # noqa: E731
    roles = cfg.roles
    sa, da = cfg.space_attr, cfg.door_attr
    hab = sorted((g for g, r in roles.items() if r == "room" and sa.get(g, {}).get("habitable")), key=a)
    common = sorted((g for g, r in roles.items() if r == "circulation"
                     and sa.get(g, {}).get("category") != "Flat"), key=a)
    glazed = sorted((g for g, x in da.items() if x.get("main_window") and g in g2a), key=a)
    from bimforesight.benchmark.twp import rules as RT
    lk = RT.links(snap, cfg)
    units = sorted({sa[g]["unit"] for g in roles if sa.get(g, {}).get("unit") and sa[g].get("category") == "Flat"})
    flats = {}
    for i, u in enumerate(units, 1):
        sp = sorted((g for g in roles if sa.get(g, {}).get("unit") == u and sa[g].get("category") == "Flat"), key=a)
        flats[f"F{i}"] = dict(spaces=[a(g) for g in sp], entrance=[a(g) for g in RT.entrance_doors(snap, cfg, lk, u)],
                              unit=u)
    flat_of = {g: f for f, v in flats.items() for g in v["spaces"]}
    from bimforesight.benchmark.twp import engine as RE
    lab = RE.storey_labels(base.f)                  # the tools' neutral storey labels (L-2 .. L4), never native names
    lab = {s.Name: lab[s.GlobalId][0] for s in base.f.by_type("IfcBuildingStorey") if s.GlobalId in lab}
    exits = {}
    for st, lst in sorted(cfg.exits.items(), key=lambda kv: lab[kv[0]]):
        if any(x.get("kind") == "door" for x in lst):
            exits[lab[st]] = "door " + ", ".join(a(x["guid"]) for x in lst if x.get("kind") == "door")
        else:
            vs = sorted({g for g, v in snap.virtuals.items() if v.storey == st and any(roles.get(s) == "circulation"
                                                                                     for s in v.spaces)
                         and any(roles.get(s) == "stair" for s in v.spaces)}, key=a)
            exits[lab[st]] = "virtual boundary " + ", ".join(a(g) for g in vs)
    eg = next(st for st, lst in cfg.exits.items() if any(x.get("kind") == "door" for x in lst))
    main = next(x["guid"] for x in cfg.exits[eg] if x.get("kind") == "door")
    route = {}
    for c, (_, L) in sorted(cand["limits"].items()):
        if c.startswith("route_distance:"):
            g = c.split(":", 1)[1]
            z = flat_of.get(a(g)) or f"storey {lab[base.snap.spaces[g].storey]} (no flat)"
            route.setdefault((round(L, 6), z), []).append(a(g))
    route_limits = {f"{z} {i}": dict(rooms=sorted(v), limit=L) for i, ((L, z), v) in enumerate(sorted(
        route.items(), key=lambda kv: (kv[0][1], kv[0][0])))}
    served = {a(c.split(":", 1)[1]): L for c, (_, L) in sorted(cand["limits"].items(), key=lambda kv: a(
        kv[0].split(":", 1)[1])) if c.startswith("served_area:")}
    if any(c.startswith("opening_fit:") for c in [*cand["limits"], *base.res]) or cfg.ruleset.get("opening_fit", 1):
        raise SystemExit("rule set TWP has no opening_fit (R2): rebuild probe_tw_candidates.json")
    rs = cfg.ruleset
    thr = dict(door_width=rs["door_width"], corridor_width=rs["corridor_width"]["common"], room_area=rs["room_area"],
               window_ratio=rs["window_ratio"])
    for c, (_, L) in cand["limits"].items():
        fam = c.split(":")[0]
        if fam in ("door_width", "room_area", "window_ratio") and abs(L - thr[fam]) > 1e-9 or \
                fam == "corridor_width" and abs(L - thr["corridor_width"]) > 1e-9:
            raise SystemExit(f"{c}: limit {L} is not the family value {thr.get(fam)}")
    return dict(habitable=[a(g) for g in hab], common=[a(g) for g in common], glazed=[a(g) for g in glazed],
                flats={f: dict(spaces=v["spaces"], entrance=v["entrance"]) for f, v in flats.items()},
                exits=exits, eg=lab[eg], main_door=a(main), route_limits=route_limits, served_limits=served, thr=thr)


def _alias_check(g2a, c):
    fam, s = c.split(":", 1)
    return f"{fam}:{g2a[s]}"


def bank_record(it, base, g2a, n_el, D):
    """Probe H bank format from a probe_tw_candidates item (truth: every rule instance of the building; the edited
    storey from the trial, the others unchanged at rest)"""
    aa = lambda g: g2a[g]  # noqa: E731
    act = it["action"]
    truth = {}
    for c, r in sorted(base.res.items()):
        truth[c] = dict(family=r["family"], subject=r["subject"], before="pass" if r["passed"] else "fail",
                        after="pass" if r["passed"] else "fail", changed=False, value_before=r["value"],
                        value_after=r["value"], threshold=r["threshold"])
    for c, t in it["truth"].items():
        truth[c] = dict(t)
    ch = sorted(c for c, t in truth.items() if t["changed"])
    if ch != sorted(it["status_changes"]):
        raise SystemExit(f"{it['id']}: truth changes {ch} != status_changes {it['status_changes']}")
    fam, hc = it["cell"]["family"], it["cell"]["hop_class"]

    def dec(src):
        return {c: dict(check_alias=_alias_check(g2a, c), direct_inputs=v["direct"], transitive_inputs=v["transitive"],
                        direct_inputs_alias=sorted({aa(g) for g in v["direct"] if g in g2a}),
                        transitive_inputs_alias=sorted({aa(g) for g in v["transitive"] if g in g2a}))
                for c, v in src.items()}
    keys = list(it["decisive_inputs_strict"])
    strict, narrow = dec(it["decisive_inputs_strict"]), dec(it["decisive_inputs_narrow"])
    cone = sorted({g for v in strict.values() for g in v["transitive_inputs"]} | set(it["changed_elements"]))
    cone_a = sorted({aa(g) for g in cone if g in g2a})
    role = it["role"]
    kind = KIND[(fam, hc)] if role == "damaging" else "ctrl_" + KIND[(fam, hc)]
    flips = [dict(check=f["check"], check_alias=_alias_check(g2a, f["check"]), family=f["family"],
                  subject=aa(f["subject"]), before="pass", after="fail", mechanism=it["cell"]["mechanism"],
                  value_before=f["value_before"], value_after=f["value_after"], threshold=f["threshold"])
             for f in it["flips"]]
    return dict(
        id=it["id"], probe="TU Wien real-building probe (TWP)", baseline=PREPARED, baseline_sha256=PREPARED_SHA256,
        actions=[dict(op="move_element", guid=act["guid"], dx=act["dx"], dy=act["dy"])],
        actions_alias=[dict(op="move_element", element=aa(act["guid"]), dx=act["dx"], dy=act["dy"])],
        targets=[], status_changes=ch, status_changes_alias=[_alias_check(g2a, c) for c in ch], flips=flips,
        noop=False, invalid=[], validity_flags=[], contract_divergence=[], margin_scope=[], margin_violations=[],
        changed_elements=it["changed_elements"], n_checks=len(truth), n_elements=n_el,
        decisive_inputs=strict, decisive_inputs_narrow=narrow, transitive_cone=cone, transitive_cone_alias=cone_a,
        transitive_cone_size=len(cone_a), transitive_cone_fraction=round(len(cone_a) / n_el, 6),
        truth=truth, scene=SCENE, building=SCENE, kind=kind, role=role, scope="localized", element=aa(act["guid"]),
        element_class="IfcWall", delta=act["delta_m"] * act["sign"], paired_with=it["paired_with"],
        zero_shift=it.get("zero_shift", False), control_hop=it.get("control_hop"),
        note=f"{aa(act['guid'])} {act['sign'] * act['delta_m']:+.2f} m along its normal ({hc}, {fam})",
        alias_file=ALIAS_FILE, system_prompt=dict(file=None, sha256=T.sha(PQ.SYSTEM_PROMPT)),
        cell=dict(it["cell"], building=SCENE),
        target_checks=[_alias_check(g2a, c) for c in it["target_checks"]],
        flip_labels={_alias_check(g2a, c): v for c, v in it["flip_labels"].items()},
        flip_margins={_alias_check(g2a, c): v for c, v in it["flip_margins"].items()},
        control_margins={_alias_check(g2a, c): v for c, v in it["control_margins"].items()},
        native_hops={_alias_check(g2a, c): v for c, v in it["native_hops"].items()},
        circulation_hops={_alias_check(g2a, c): v for c, v in it["circulation_hops"].items()},
        gate_audit=it["gate_audit"], hop_paths={_alias_check(g2a, f["check"]): [aa(s) for s in f["hop_path"]]
                                                for f in it["flips"] if f.get("hop_path")})


def make_plan(bank, D):
    rng = random.Random(20261211)                     # fixed seed: episode order of the plan
    order = list(bank)
    rng.shuffle(order)
    eps = []
    for i, rec in enumerate(order, 1):
        p = PROMPTS / f"{rec['id']}_{COND}.txt"
        eps.append(dict(runner="T-qwen", episode_id=f"{rec['id']}__{COND}__R1", edit=rec["id"], scene=SCENE,
                        cond=COND, repeat="R1", block="R1", pair=f"{rec['id']}__R1", kind=rec["kind"], role=rec["role"],
                        scope=rec["scope"], prompt=T.rel(p), prompt_sha256=T.sha(p.read_text(encoding="utf-8")),
                        system_prompt_sha256=T.sha(PQ.SYSTEM_PROMPT), tools=P.tool_names(COND),
                        max_turns=T.MAX_TURNS, baseline=PREPARED, baseline_sha256=PREPARED_SHA256,
                        alias_file=ALIAS_FILE, alias_sha256=T.sha_file(T.at(ALIAS_FILE)),
                        bank_record=T.rel(BANK / f"{rec['id']}.json"), batched_rel=True, building=SCENE,
                        contract=CONTRACT, real_model="tuwien", space_polygons=T.rel(POLYS),
                        space_polygons_sha256=T.sha_file(POLYS), seq=i))
    cells = {}
    for r in bank:
        k = f"{r['role']} {r['cell']['family']} {r['cell']['hop_class']}"
        cells[k] = cells.get(k, 0) + 1
    return dict(probe="TU Wien real-building probe (TWP)", built_from=T.rel(CAND),
                candidates_sha256=T.sha_file(CAND), prepared_ifc=PREPARED, prepared_sha256=PREPARED_SHA256,
                ruleset="rules_tw RULESETS['TWP'] (rule set A + served_area) with the per-instance limit table",
                max_turns=T.MAX_TURNS, char_cap=T.CHAR_CAP, page_max=T.PAGE_MAX, conds=[COND], cells=cells,
                rule_data=D, schedule_rule="R1 only (k = 1 per item and arm); the cluster runner adds arms and repeats",
                qwen=dict(runner="T-qwen", n_episodes=len(eps), episodes=eps))






MAX_TOKENS = 98304          # TWP only; MR48 arms keep 65,536


def arms(repeats, note=""):
    """A0 and M2 (M2: the stage-2 keys of conditions.stage_arms), both with request max_tokens = MAX_TOKENS;
    agent.qwen_vllm clamps it to the context left"""
    from bimforesight.conditions import stage_arms as p4m2_arms
    req = dict(request=dict(max_tokens=MAX_TOKENS))
    m2 = dict(arm="M2", repeats=repeats, note=note + p4m2_arms.NOTES["M2"], **req, **p4m2_arms.approved()["M2"])
    return [dict(arm="A0", repeats=repeats, **req, **(dict(note=note.rstrip("; ")) if note else {})), m2]




# ----------------------------------------------------------------------------- checks used by the runner and tests


def leakage_problems(text, guids):
    bad = [g for g in guids if g in text]
    bad += [w for w in GERMAN if re.search(re.escape(w), text)]
    bad += [w for w in NATIVE_STOREYS if re.search(rf"\b{w}\b", text)]
    return bad


_POLYS, _SHA = {}, {}


def _file_sha(p):
    p = Path(p)
    k = (str(p), p.stat().st_mtime_ns, p.stat().st_size)
    if k not in _SHA:
        _SHA[k] = T.sha_file(p)
    return _SHA[k]


def materialize_twp(ep, ifc_path):
    """agent.loop.materialize for a TWP episode: every input re-checked (bank record, prompt, system prompt,
    alias file, space polygons, the prepared IFC's sha256), then a RealQueryEngine on the prepared IFC"""
    from bimforesight.agent import loop as RC
    from bimforesight.benchmark.twp import tuwien_engine as E
    rec = T.load(T.at(ep["bank_record"]))
    if rec["id"] != ep["edit"] or rec["scene"] != ep["scene"] or rec["alias_file"] != ep["alias_file"]:
        raise RuntimeError(f"{ep['episode_id']}: bank record does not match the scheduled episode")
    if rec["baseline_sha256"] != ep["baseline_sha256"] or _file_sha(ifc_path) != ep["baseline_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: prepared IFC sha256 mismatch ({ifc_path})")
    user = T.at(ep["prompt"]).read_text(encoding="utf-8")
    if T.sha(user) != ep["prompt_sha256"] or rec["prompts"][ep["cond"]]["sha256"] != ep["prompt_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: prompt sha256 mismatch")
    if T.sha(PQ.SYSTEM_PROMPT) != ep["system_prompt_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: system prompt sha256 mismatch")
    if _file_sha(T.at(ep["alias_file"])) != ep["alias_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: alias file sha256 mismatch")
    pp = T.at(ep["space_polygons"])
    if _file_sha(pp) != ep["space_polygons_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: space polygon file sha256 mismatch")
    if str(pp) not in _POLYS:
        _POLYS[str(pp)] = T.load(pp)
    engine = E.engine(ep["cond"], path=ifc_path, issues=[], space_polygons=_POLYS[str(pp)])
    engine.batched_rel = bool(ep.get("batched_rel"))
    if P.tool_names(ep["cond"]) != ep["tools"]:
        raise RuntimeError(f"{ep['episode_id']}: tool set mismatch")
    return dict(rec=rec, aliases=T.load_aliases(ep["alias_file"]), engine=engine, tracer=RC.TracingEngine(engine),
                system_prompt=PQ.SYSTEM_PROMPT, user_prompt=user)




def is_twp(ep_or_rec):
    return ep_or_rec.get("contract") == CONTRACT or str(ep_or_rec.get("probe", "")).startswith("TU Wien real-building")








# ----------------------------------------------------------------------------- tool descriptions sent with TWP runs
TOOL_DESCRIPTIONS = {
    "get_building_summary": "Building overview of the PRE-EDIT model: storeys (neutral labels with elevations), number "
    "of elements per IFC class, and the pre-existing FAILING check issues (BCF-style). Check instances that are not "
    "listed as issues currently pass.",
    "list_elements": "Page through the element ids of the PRE-EDIT model, optionally filtered by IFC class "
    "(inheritance-aware: IfcWall, IfcDoor, IfcWindow, IfcSpace, IfcVirtualElement) and storey label. Items are {id, "
    "ifc_class, storey}. Paged: {total, offset, returned, truncated, hasMore, nextOffset, items}; limit <= 50; each "
    "response is capped at 20000 characters.",
    "query_spatial_box": "Element ids whose axis-aligned bounding box (bbox) intersects the closed 3D box [xmin, xmax] "
    "x [ymin, ymax] x [zmin, zmax] (metres, world frame), optionally filtered by IFC class. Items are {id, ifc_class, "
    "storey}; same paging and 20000-character cap as list_elements.",
    "get_elements": "Full PRE-EDIT geometry and attributes of up to 50 elements by id (4 decimals, metres, world frame; "
    "the plan is rotated, so no field is axis-aligned except bbox). Walls: axis_start, axis_end (the centre line between "
    "the body's two ends), normal_xy (unit normal of the centre line), thickness, height, is_external. Doors / windows: "
    "centre_xy (on the host wall's centre line, middle of the body along it), width, height, sill (above the host "
    "wall's base). Spaces: object_type (ROOM | CIRCULATION | STAIR | OTHER), polygon_xy (clear floor polygon, "
    "counter-clockwise, not closed), centroid_xy, net_floor_area_m2. Virtual boundaries (IfcVirtualElement): "
    "segment_xy (their trace on the floor), or polygon_xy and z for a horizontal one. Every element: id, ifc_class, "
    "storey, bbox {min, max}. Unknown ids are listed in unknown_ids; each response is capped at 20000 characters.",
    "get_related_elements": "Native IFC relationships (one hop) of up to 50 PRE-EDIT elements, each item tagged with "
    "its source_id and grouped by source in request order: IfcRelSpaceBoundary (space bounded_by wall / door / window "
    "/ virtual boundary, and the reverse bounds; with physical_or_virtual and internal_or_external), "
    "IfcRelVoidsElement + IfcRelFillsElement (reported as rel_type IfcRelVoidsElement+IfcRelFillsElement: wall hosts "
    "door/window / door/window hosted_by wall), IfcRelConnectsPathElements (wall connects wall, with this_end / "
    "other_end connection types ATSTART | ATEND | ATPATH). Never storey containment or aggregation. Optional "
    "rel_types filter. Items are {rel_type, relation, id, ifc_class, ...}; same paging and 20000-character cap. "
    "Unknown ids are listed in unknown_ids; a space boundary's `description` is copied from the model and carries no "
    "side or direction.",
}


def openai_tools(cond, batched_rel=False):
    """the tool list (names, order, input schemas: agent.prompts.tool_specs) with TWP's descriptions"""
    return [{"type": "function", "function": {"name": t["name"], "description": TOOL_DESCRIPTIONS[t["name"]],
                                              "parameters": t["input_schema"]}} for t in PQ.tool_specs(cond, batched_rel)]



