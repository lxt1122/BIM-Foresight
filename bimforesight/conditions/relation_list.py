"""I1 candidate lists and the pre-edit graph shared by I1 and I2.

I1 lists every check instance whose subject lies within two native IFC hops (get_related_elements relations) of
the edited element on the pre-edit model. I2 (rule_map.py) lists the check instances that compiled rule
dependencies reach from the edit. Both are appended to the task prompt with the same neutral template
(prompts/I_candidates.txt) and never contain element records."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import tools as P

RADIUS = 2
FAMILIES = ("door_width", "opening_fit", "corridor_width", "room_area", "window_ratio", "egress", "route_distance")
SUBJECTS = dict(IfcDoor=("door_width", "opening_fit"), IfcWindow=("opening_fit",), CORRIDOR=("corridor_width",),
                ROOM=("room_area", "window_ratio", "egress", "route_distance"))
from bimforesight.benchmark.determinability import EDIT_HEADER  # noqa: E402  (verbatim prompt wording)


# ----------------------------------------------------------------------------- the pre-edit model as a graph
class PreEditGraph:
    """element id -> class, ObjectType (spaces) and native relation edges (rel_type, relation, other id), exactly as
    get_related_elements returns them on the pre-edit model"""

    def __init__(self, ifc_path, alias_path):
        eng = P.QueryEngine(T.at(ifc_path), "REL-Query", aliases=T.load_aliases(alias_path), kind="procedural",
                            issues=[])
        self.sha256 = T.sha_file(T.at(ifc_path))
        self.cls = {i: e["ifc_class"] for i, e in eng.elements.items()}
        self.otype = {i: eng.record(i).get("ObjectType") for i, c in self.cls.items() if c == "IfcSpace"}
        self.edges = {i: [(r["rel_type"], r["relation"], r["id"]) for r in eng._related(i, None)] for i in self.cls}

    def universe(self):
        """[(family, subject)] by the prompt's CHECK INSTANCES rule, from the model"""
        out = []
        for i, c in self.cls.items():
            out += [(f, i) for f in SUBJECTS.get(self.otype.get(i) if c == "IfcSpace" else c, ())]
        return sorted(out)

    def hops(self, starts, radius):
        """{element: native distance <= radius} from any start element (BFS over all relations, as benchmark.mr48_items.native_hops)"""
        dist = {s: 0 for s in starts if s in self.cls}
        frontier = list(dist)
        for d in range(1, radius + 1):
            nxt = []
            for i in frontier:
                for _, _, j in self.edges[i]:
                    if j not in dist:
                        dist[j] = d
                        nxt.append(j)
            frontier = nxt
        return dist

    # --------------------------------------------------------------- I2: relation-path matcher
    def is_a(self, i, flt):
        """element i passes a filter {ifc_class?, object_type?, has_neighbour?: {rel_type, relation, ifc_class?,
        object_type?}} (the neighbour filter: one native edge of i to an element of that class / type)"""
        if flt.get("ifc_class") and self.cls[i] != flt["ifc_class"]:
            return False
        if flt.get("object_type") and self.otype.get(i) != flt["object_type"]:
            return False
        nb = flt.get("has_neighbour")
        return not nb or any((rt, rel) == (nb["rel_type"], nb["relation"]) and self.is_a(j, {k: nb[k] for k in (
            "ifc_class", "object_type") if nb.get(k)}) for rt, rel, j in self.edges[i])

    def reach(self, start, path):
        """elements at the end of a relation path from `start` ([] = start itself)"""
        cur = {start}
        for st in path:
            cur = {j for i in cur for rt, rel, j in self.edges[i]
                   if (rt, rel) == (st["rel_type"], st["relation"]) and self.is_a(j, st.get("target") or {})}
        return cur


def edited_elements(actions):
    """the element each action edits: `element`, or the host wall of create_opening"""
    return [a.get("element") or a.get("host") for a in actions if a.get("element") or a.get("host")]


def changed_elements(g, tables, actions):
    """the regeneration table on the pre-edit model: every element some matching trigger's paths reach"""
    out = set()
    for a in actions:
        e = a.get("element") or a.get("host")
        if e not in g.cls:
            continue
        for rule in tables["regen_propagation_schema"]:
            tg = rule["trigger"]
            if tg["op"] == a.get("op") and tg["element_class"] == g.cls[e] and tg.get("name") in (None, a.get("name")):
                for eff in rule["changed"]:
                    out |= g.reach(e, eff["path"])
    return out


def read_paths(tables):
    """{family: [path, ...]}"""
    out = {}
    for r in tables["rule_read_schema"]:
        out.setdefault(r["family"], []).extend(x["path"] for x in r["reads"])
    return out


def i2_candidates(g, tables, actions):
    changed, reads = changed_elements(g, tables, actions), read_paths(tables)
    return [f"{f}:{s}" for f, s in g.universe() if any(g.reach(s, p) & changed for p in reads.get(f, ()))]


def i1_candidates(g, actions, radius=RADIUS):
    near = g.hops(edited_elements(actions), radius)
    return [f"{f}:{s}" for f, s in g.universe() if s in near]


def sort_ids(ids):
    """by family (FAMILIES order), then by subject id"""
    return sorted(set(ids), key=lambda c: (FAMILIES.index(c.split(":", 1)[0]), c.split(":", 1)[1]))


def build_candidates(ifc_path, alias_path, actions, tables=None):
    """-> sorted candidate check ids for one edit: I1 without tables; I2 with the list of compiled tables, each
    matched on its own (its propagation with its own reads), the candidate IDs unioned"""
    g = PreEditGraph(ifc_path, alias_path)
    if tables is None:
        return sort_ids(i1_candidates(g, actions))
    if not isinstance(tables, list):
        raise TypeError("tables: the list of compiled tables (never one merged table)")
    return sort_ids([c for t in tables for c in i2_candidates(g, t, actions)])


# ----------------------------------------------------------------------------- the action list and the suffix
def actions_from_prompt(prompt_text):
    """the action list as the prompt shows it: one JSON object per line after the EDIT header"""
    lines = prompt_text.split(EDIT_HEADER, 1)[1].lstrip("\n").split("\n")
    out = []
    for ln in lines:
        if not ln.strip():
            break
        out.append(json.loads(ln))
    if not out:
        raise ValueError("no action under the EDIT header")
    return out


def render_suffix(template, candidates):
    ""
    if template.count("{candidates}") != 1:
        raise ValueError("the template must hold {candidates} exactly once")
    return "\n\n" + template.rstrip("\n").replace("{candidates}", json.dumps(candidates))
