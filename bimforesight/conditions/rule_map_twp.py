"""I2 on the TU Wien probe: vocabulary, pre-edit relation graph and candidate lists."""
from __future__ import annotations

from bimforesight import common as T

import json
import re
import sys
from datetime import datetime
from pathlib import Path

from bimforesight.conditions import relation_list as C
from bimforesight.conditions import rule_map as I2

T = C.T
TWP_DIR = T.DATA / "twp"
PLAN = "data/twp/plan.json"
PREPARED = "models/tuwien/prepared/tuwien_prepared.ifc"
ALIAS_FILE = "data/twp/aliases/TUW.json"
POLYS = "data/twp/space_polygons.json"
MODEL = "qwen_twp"                                         # compile dir / record label (compiler identity: qwen)
COMPILER = "qwen"
COMPILE_DIR = I2.compile_dir(MODEL)
TABLES = T.DATA / "rule_maps" / f"{MODEL}.json"
LISTS = T.DATA / "candidate_lists"
LIST_I2, LIST_N = LISTS / "candidates_I2_qwen_twp.json", LISTS / "candidates_N_twp.json"
ARMS = TWP_DIR / "arms_twp_i2n.json"
TEMPLATE = T.PROMPTS_DIR / "I_candidates.txt"              # the neutral I1 / I2 template
MAX_TOKENS = 98304                                         # TWP's request config (data/arms/qwen_twp.json)
FAMILIES = ("door_width", "corridor_width", "room_area", "window_ratio", "egress", "route_distance", "served_area")
CLASSES = ("IfcWall", "IfcDoor", "IfcWindow", "IfcSpace", "IfcVirtualElement")
OBJECT_TYPES = ("ROOM", "CIRCULATION", "STAIR", "OTHER")
OPS, EDITABLE = ("move_element",), ("IfcWall",)            # the TWP edits: move_element on walls (OPERATION SEMANTICS)
MAX_STEPS = 8
MAX_STEPS_REASON = ("a sanity bound chosen so that it does not bind; not tuned to any oracle path length "
                    "(the oracle needs 5 for served_area at d>=3)")
# the dev edit for the non-empty check: none of the 23 records' edited walls, chosen before compiling (fixed here)
DEV_EDIT = dict(op="move_element", element="W013", dx=0.0, dy=0.1)
DEV_EDIT_NOTE = ("W013 moved 0.1 m: the first wall by id that bounds a ROOM and a CIRCULATION space and that none of "
                 "the 23 TWP records edits; chosen by this rule before the compile")

VOCABULARY = """THE MODEL VOCABULARY (all the code that applies your tables knows about a model):
Element classes: IfcWall, IfcDoor, IfcWindow, IfcSpace, IfcVirtualElement (the virtual boundaries). An IfcSpace has
ObjectType ROOM, CIRCULATION, STAIR or OTHER.
Native relations, as one hop of get_related_elements returns them ("rel_type", "relation", seen from the element):
  - "IfcRelSpaceBoundary", "bounds": a wall / door / window / virtual boundary -> each space it bounds
  - "IfcRelSpaceBoundary", "bounded_by": a space -> each of its bounding walls, doors, windows and virtual boundaries
  - "IfcRelVoidsElement+IfcRelFillsElement", "hosts": a wall -> each door / window in it
  - "IfcRelVoidsElement+IfcRelFillsElement", "hosted_by": a door / window -> its host wall
  - "IfcRelConnectsPathElements", "connects": a wall -> each wall joined to it (at either end)
A path is a list of steps; each step goes one hop from the current elements: {"rel_type": ..., "relation": ...,
"target": {...}} ("target" is optional). The target filter keeps only elements that match all of its keys:
"ifc_class", "object_type" and "has_neighbour". "has_neighbour" is {"rel_type": ..., "relation": ..., "ifc_class": ...,
"object_type": ...} ("ifc_class" and "object_type" optional): it keeps an element only if one hop of that relation from
it reaches an element of that class / type. Example, an IfcWall that hosts an IfcDoor:
{"ifc_class": "IfcWall", "has_neighbour": {"rel_type": "IfcRelVoidsElement+IfcRelFillsElement", "relation": "hosts",
"ifc_class": "IfcDoor"}}. The empty path [] is the start element itself.
The code evaluates no geometry, no attribute value and no quantity: only classes, ObjectType and these relations."""

OUTPUT_SPEC = """TASK: Write two tables for the rules above.
- "regen_propagation_schema": a list of {"trigger": {"op": "move_element", "element_class": "IfcWall"}, "changed":
  [{"path": [...]}, ...]}. The paths start at the edited element. Every element a path reaches is marked as changed by
  the edit and the single regeneration that follows it.
- "rule_read_schema": a list of {"family": <"door_width" | "corridor_width" | "room_area" | "window_ratio" | "egress" |
  "route_distance" | "served_area">, "reads": [{"path": [...]}, ...]}. The paths start at the check instance's subject.
  A check instance is a candidate for an edit when any of its read paths reaches an element that the edit marked as
  changed.
For an edit, the code lists the candidates on the pre-edit model. The list should contain every check instance whose
status the edit can change, and as few others as possible.
A trigger rule, a "changed" entry, a family entry and a "reads" entry may carry an optional "why" string. No other
keys. At most 8 steps per path.

OUTPUT: one JSON object: {"regen_propagation_schema": [...], "rule_read_schema": [...]}"""


# ----------------------------------------------------------------------------- the compile input
def plan_episodes():
    return T.load(T.at(PLAN))["qwen"]["episodes"]


def prompt_text(ep):
    return T.at(ep["prompt"]).read_text(encoding="utf-8")


def rule_section():
    ""
    return I2.rules_section(prompt_text(plan_episodes()[0]))


def compile_prompt(section=None):
    return "\n\n".join([section or rule_section(), VOCABULARY, OUTPUT_SPEC])


def compile_messages(section=None):
    return [{"role": "system", "content": I2.COMPILE_SYSTEM}, {"role": "user", "content": compile_prompt(section)}]


# ----------------------------------------------------------------------------- the validator (TWP vocabulary)
def problems(table):
    """conditions.rule_map.problems with the TWP vocabulary (classes, object types, families, ops, the 8-step cap)"""
    keep = {k: getattr(I2, k) for k in ("CLASSES", "OBJECT_TYPES", "OPS", "EDITABLE", "MAX_STEPS")}
    fam = I2.C.FAMILIES
    try:
        I2.CLASSES, I2.OBJECT_TYPES, I2.OPS, I2.EDITABLE, I2.MAX_STEPS = CLASSES, OBJECT_TYPES, OPS, EDITABLE, MAX_STEPS
        I2.C.FAMILIES = FAMILIES
        return I2.problems(table)
    finally:
        for k, v in keep.items():
            setattr(I2, k, v)
        I2.C.FAMILIES = fam


# ----------------------------------------------------------------------------- the pre-edit graph and the universe
class TwpGraph(C.PreEditGraph):
    """candidates.PreEditGraph's matcher on the TWP tool engine (the relations get_related_elements returns; space
    ObjectType from the record's object_type). The check universe: TWP's CHECK INSTANCES rule on the model facts the
    prompt states (its MODEL DATA and LIMIT TABLE)."""

    def __init__(self, section=None):  # noqa: D107
        from bimforesight.benchmark.twp import tuwien_engine as E
        eng = E.engine("REL-Query", path=T.at(PREPARED), issues=[], space_polygons=T.load(T.at(POLYS)))
        self.sha256 = T.sha_file(T.at(PREPARED))
        self.cls = {i: e["ifc_class"] for i, e in eng.elements.items()}
        self.otype = {i: eng.record(i).get("object_type") for i, c in self.cls.items() if c == "IfcSpace"}
        self.edges = {i: [(r["rel_type"], r["relation"], r["id"]) for r in eng._related(i, None)] for i in self.cls}
        self.links = links(self, eng)
        self._universe = universe(self, section or rule_section())

    def universe(self):
        return self._universe


def links(g, eng):
    """{opening: {space}}: the prompt's LINK definition on the tool records: an opening O links a space S when the
    distance from O's centre_xy to S's polygon_xy is <= t_host / 2 + 0.10 m (t_host: the thickness of the wall that
    hosts O); O and S on the same storey (the definition is in plan coordinates, one storey at a time)"""
    from shapely.geometry import Point, Polygon
    polys = {s: (Polygon(eng.record(s)["polygon_xy"]), eng.record(s)["storey"]) for s in g.otype}
    out = {}
    for o, c in g.cls.items():
        if c not in ("IfcDoor", "IfcWindow"):
            continue
        host = [j for _, rel, j in g.edges[o] if rel == "hosted_by"]
        if len(host) != 1:
            out[o] = set()
            continue
        rec = eng.record(o)
        r, tol = rec["centre_xy"], eng.record(host[0])["thickness"] / 2 + 0.10
        out[o] = {s for s, (poly, st) in polys.items() if st == rec["storey"] and poly.distance(Point(r[0], r[1])) <= tol}
    return out


def _ids(text, label):
    m = re.search(rf"^- {re.escape(label)}: (.*)$", text, re.M)
    return re.findall(r"\b[SDV]\d{3}\b", m.group(1)) if m else []


def universe(g, section):
    """[(family, subject)] by the CHECK INSTANCES rule: door_width per covered door (it LINKS a ROOM / CIRCULATION /
    STAIR space, links()), corridor_width per CIRCULATION space with >= 2 portals (the doors that link it and its
    virtual boundaries),
    room_area / window_ratio per HABITABLE room (MODEL DATA), egress per ROOM, route_distance per room with a route
    (the LIMIT TABLE's route_distance rooms), served_area per exit in the LIMIT TABLE"""
    covered = {s for s, t in g.otype.items() if t in ("ROOM", "CIRCULATION", "STAIR")}
    hab = _ids(section, "HABITABLE rooms")
    lt = section[section.index("LIMIT TABLE"):]
    rd_block = lt[lt.index("- route_distance"):lt.index("- served_area")]
    routed = re.findall(r"\bS\d{3}\b", rd_block)
    exits = re.findall(r"served_area:([DV]\d{3})", lt)
    out = [("door_width", d) for d, c in g.cls.items() if c == "IfcDoor" and g.links[d] & covered]
    out += [("corridor_width", s) for s, t in g.otype.items() if t == "CIRCULATION"
            and sum(s in g.links[d] for d, c in g.cls.items() if c == "IfcDoor")
            + sum(rel == "bounded_by" and g.cls[j] == "IfcVirtualElement" for _, rel, j in g.edges[s]) >= 2]
    out += [(f, s) for s in hab for f in ("room_area", "window_ratio")]
    out += [("egress", s) for s, t in g.otype.items() if t == "ROOM"]
    out += [("route_distance", s) for s in routed] + [("served_area", x) for x in exits]
    return sorted(set(out))


def sort_ids(ids):
    return sorted(set(ids), key=lambda c: (FAMILIES.index(c.split(":", 1)[0]), c.split(":", 1)[1]))


def candidates(g, actions, tables=None):
    """N (tables None): the full universe; I2: each table matched on its own, candidates unioned"""
    if tables is None:
        return sort_ids(f"{f}:{s}" for f, s in g.universe())
    return sort_ids(c for t in tables for c in C.i2_candidates(g, t, actions))



def union_tables(compile_paths, out_path=TABLES, write=True, g=None):
    """    and the served Qwen identity, not refused; the table extracted and validated with the TWP vocabulary; every
    schema-valid compile kept as its own table (accepted); status ok when >= 1 and the dev edit's list is non-empty"""
    want = T.sha(json.dumps(compile_messages(), sort_keys=True))
    expect = I2.compiler_identity(COMPILER)
    comps, valid, toks = [], [], []
    for p in compile_paths:
        rec = T.load(p)
        bad = I2.compile_record_problems(rec)
        if rec.get("status") == "refused" or rec.get("refused"):
            bad.append("refused")
        if not bad:
            bad += [] if T.sha(json.dumps(rec["messages"], sort_keys=True)) == want else [
                "the logged messages are not the current TWP compile_messages()"]
            bad += I2.identity_problems(rec, COMPILER, expect)
        table, err = I2.extract_table(rec.get("content")) if not bad else (None, None)
        bad += [f"extract: {err}"] if err else []
        bad += problems(table) if table is not None else []
        toks.append(rec.get("tokens"))
        comps.append(dict(file=Path(p).name, sha256=T.sha_file(p), compile_no=rec.get("compile_no"),
                          status=rec.get("status"), valid=not bad, problems=bad[:20]))
        if not bad:
            valid.append(table)
    tables = I2.accepted(valid)
    dev = None
    if tables:
        dev = candidates(g or TwpGraph(), [DEV_EDIT], tables)
    status = "no_schema_valid_compile" if not tables else ("empty_on_dev_edit" if not dev else "ok")
    out = dict(model=MODEL, compiler=COMPILER, compiler_identity=expect, status=status,
               fixed=datetime.now().isoformat(timespec="seconds"), compile_messages_sha256=want, compiles=comps,
               n_valid=len(valid), retained_draw_tokens=I2.sum_tokens(toks),
               failed_attempts=I2.failed_attempts(Path(compile_paths[0]).parent) if compile_paths else [],
               dev_edit=dict(action=DEV_EDIT, note=DEV_EDIT_NOTE, n_candidates=None if dev is None else len(dev)),
               max_steps=MAX_STEPS, max_steps_reason=MAX_STEPS_REASON,
               tables=tables or None, tables_sha256=T.sha(json.dumps(tables, sort_keys=True)) if tables else None,
               rule="every schema-valid compile, each matched on its own, candidate IDs unioned; checked only for "
                    "schema validity (TWP vocabulary) and a non-empty list on the dev edit; the oracle and the checker "
                    "read sets are used only after freezing, for compile accuracy")
    if write:
        T.dump(out_path, out)
    return out


def union(n=3, write=True):
    paths = [COMPILE_DIR / f"compile_{k}.json" for k in range(1, n + 1)]
    miss = [T.rel(p) for p in paths if not p.is_file()]
    if miss:
        raise SystemExit(f"missing compile logs {miss}")
    if TABLES.exists() and write:
        raise SystemExit(f"{T.rel(TABLES)} exists: a fixed table is never overwritten")
    return union_tables(paths, TABLES, write)


# ----------------------------------------------------------------------------- lists and arms
def entry(ep, g, template, tables=None):
    """one record's list from its plan episode only (prompt EDIT line, pre-edit model; sha256 checked)"""
    if T.sha_file(T.at(ep["baseline"])) != ep["baseline_sha256"]:
        raise SystemExit(f"{ep['episode_id']}: baseline sha256 mismatch")
    prompt = prompt_text(ep)
    if T.sha(prompt) != ep["prompt_sha256"]:
        raise SystemExit(f"{ep['episode_id']}: prompt sha256 mismatch")
    acts = C.actions_from_prompt(prompt)
    cands = candidates(g, acts, tables)
    suffix = C.render_suffix(template, cands)
    return dict(baseline=ep["baseline"], baseline_sha256=ep["baseline_sha256"], alias_file=ep["alias_file"],
                alias_sha256=T.sha_file(T.at(ep["alias_file"])), prompt=ep["prompt"], prompt_sha256=ep["prompt_sha256"],
                actions=acts, n_candidates=len(cands), candidates=cands, suffix=suffix, suffix_sha256=T.sha(suffix))


def build_list(arm, g=None):
    template = TEMPLATE.read_text(encoding="utf-8")
    g = g or TwpGraph()
    tables, bind = None, None
    if arm == "I2":
        fr = T.load(TABLES)
        if fr.get("status") != "ok":
            raise SystemExit(f"{T.rel(TABLES)}: status {fr.get('status')}: no I2 list")
        tables = fr["tables"]
        bind = dict(file=T.rel(TABLES), sha256=T.sha_file(TABLES), tables_sha256=fr["tables_sha256"], model=fr["model"])
    out = dict(arm=arm, made_by="bimforesight.conditions.rule_map_twp",
               method="N: the full TWP check universe (no selection)" if arm == "N" else
               "I2: the TWP compiles, relation-path matcher on the TWP pre-edit model",
               radius=None, tables=bind, template_file=T.rel(TEMPLATE), template=template,
               template_sha256=T.sha(template), items={})
    for ep in sorted(plan_episodes(), key=lambda e: e["episode_id"]):
        out["items"][ep["episode_id"]] = entry(ep, g, template, tables)
    return out


def write_lists(i2=False):
    g = TwpGraph()
    done = []
    for arm, p in (("N", LIST_N),) + ((("I2", LIST_I2),) if i2 else ()):
        T.dump(p, build_list(arm, g))
        done.append(T.rel(p))
    return done


NOTES = dict(I2="compiled rule dependencies on TWP: Qwen's TWP compiles (data/rule_maps/qwen_twp.json), "
                "matched on the TWP pre-edit model, as a per-item prompt suffix (prompts/I_candidates.txt)",
             N="neutral list: the full TWP check universe (209 instances) for every record, as a per-item prompt "
               "suffix (prompts/I_candidates.txt); recall 1 by construction, no selection")


def arms():
    out = []
    for arm, p in (("I2", LIST_I2), ("N", LIST_N)):
        out.append(dict(arm=arm, repeats=2, note=NOTES[arm], request=dict(max_tokens=MAX_TOKENS),
                        item_suffix=dict(file=T.rel(p), sha256=T.sha_file(p))))
    T.dump(ARMS, out)
    return T.rel(ARMS)


def main(argv):
    cmd = argv[0] if argv else "prompt"
    if cmd == "prompt":
        m = compile_messages()
        print(m[1]["content"])
        print(f"\n[messages_sha256 {T.sha(json.dumps(m, sort_keys=True))}]")
        return 0
    if cmd == "union":
        rec = union()
        print(json.dumps({k: v for k, v in rec.items() if k != "tables"}, indent=1))
        return 0 if rec["status"] == "ok" else 1
    if cmd == "lists":
        print(write_lists("--i2" in argv))
        return 0
    if cmd == "arms":
        print(arms())
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
