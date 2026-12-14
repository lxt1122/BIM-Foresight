"""TWP + I2 offline feasibility.

(a) Does the I2 vocabulary describe the TU Wien pre-edit model? candidates.PreEditGraph is tried as is; the graph is
    then built from the TWP tool engine (engine_tw, the relations get_related_elements returns): classes, space
    object_type values, relation steps.
(b) The check universe: the 209 rule instances of rule set TWP (R2 dropped; the 312 of the first build included 103
    opening_fit instances) against what the vocabulary alone can enumerate (classes / object_type).
(c) A hand-made oracle table in the I2 format (vocabulary extended by object_type CIRCULATION and the class
    IfcVirtualElement, which TWP needs), matched by candidates.i2_candidates, and I1 at radius 2
    (candidates.i1_candidates), both on the 209-instance universe: list size, recall, precision per cell of the 23
    records. Two served_area read sets: within the schema's 4-step limit, and a 5-step path that reaches the rooms."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import collections, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent              # repository root: bank paths are relative to it
from bimforesight.conditions import relation_list as CA
from bimforesight.benchmark.twp import build as TW
from bimforesight import common as T

SB, VF, PC = "IfcRelSpaceBoundary", "IfcRelVoidsElement+IfcRelFillsElement", "IfcRelConnectsPathElements"


def step(rt, rel, **target):
    return dict(rel_type=rt, relation=rel, **(dict(target=target) if target else {}))


DOOR, WIN, WALL = dict(ifc_class="IfcDoor"), dict(ifc_class="IfcWindow"), dict(ifc_class="IfcWall")
SPACE_BY_DOOR = [step(SB, "bounded_by", **DOOR), step(SB, "bounds", ifc_class="IfcSpace")]
REGEN = [dict(trigger=dict(op="move_element", element_class="IfcWall"), changed=[
    dict(path=[]), dict(path=[step(VF, "hosts")]), dict(path=[step(SB, "bounds")]), dict(path=[step(PC, "connects")]),
    dict(path=[step(PC, "connects"), step(SB, "bounds")])])]
READS = {"door_width": [[]], "corridor_width": [[], [step(SB, "bounded_by", **WALL)]],
         "room_area": [[], [step(SB, "bounded_by", **WALL)]],
         "window_ratio": [[], [step(SB, "bounded_by", **WIN)], [step(SB, "bounded_by", **WALL), step(VF, "hosts", **WIN)]],
         "egress": [[], [step(SB, "bounded_by", **DOOR)], SPACE_BY_DOOR],
         "route_distance": [[], [step(SB, "bounded_by", **DOOR)], SPACE_BY_DOOR, SPACE_BY_DOOR + SPACE_BY_DOOR]}
SERVED = {"4 steps (schema limit)": [[step(SB, "bounds")], [step(SB, "bounds")] + SPACE_BY_DOOR[:1],
                                      [step(SB, "bounds")] + SPACE_BY_DOOR,
                                      [step(SB, "bounds")] + SPACE_BY_DOOR + [step(SB, "bounded_by", **WALL)]],
          "5 steps (reaches the rooms)": [[step(SB, "bounds")], [step(SB, "bounds")] + SPACE_BY_DOOR,
                                          [step(SB, "bounds")] + SPACE_BY_DOOR + SPACE_BY_DOOR]}


def table(served):
    reads = dict(READS, served_area=served)
    return dict(regen_propagation_schema=REGEN,
                rule_read_schema=[dict(family=f, reads=[dict(path=p) for p in ps]) for f, ps in reads.items()])


class TwpGraph(CA.PreEditGraph):
    """PreEditGraph's matcher interface on the TWP tool engine (object_type instead of the procedural ObjectType);
    the universe is the checker's rule instances of the bank (alias form)"""

    def __init__(self, eng, universe):  # noqa: D107
        self.cls = {i: e["ifc_class"] for i, e in eng.elements.items()}
        self.otype = {i: eng.record(i).get("object_type") for i, c in self.cls.items() if c == "IfcSpace"}
        self.edges = {i: [(r["rel_type"], r["relation"], r["id"]) for r in eng._related(i, None)] for i in self.cls}
        self._universe = sorted(tuple(c.split(":", 1)) for c in universe)    # [(family, subject)]

    def universe(self):
        return self._universe


def main(out_path):
    res = {}
    try:
        CA.PreEditGraph(TW.PREPARED, TW.ALIAS_FILE)
        res["preeditgraph_as_is"] = "loads"
    except Exception as ex:  # noqa: BLE001
        res["preeditgraph_as_is"] = f"fails: {type(ex).__name__} {str(ex)[:120]} (it opens the IFC as a procedural " \
                                    "model: P.QueryEngine(kind='procedural'), ObjectType key)"
    from bimforesight.benchmark.twp import tuwien_engine as E
    eng = E.engine("REL-Query", path=T.at(TW.PREPARED), issues=[], space_polygons=T.load(TW.POLYS))
    bank = {p.stem: T.load(p) for p in sorted(TW.BANK.glob("*.json"))}
    a2g = T.load(T.at(TW.ALIAS_FILE))
    g2a = {v["guid"]: a for a, v in a2g.items()}
    truth_universe = {f"{c.split(':', 1)[0]}:{g2a[c.split(':', 1)[1]]}" for c in next(iter(bank.values()))["truth"]}
    assert all({f"{c.split(':', 1)[0]}:{g2a[c.split(':', 1)[1]]}" for c in r["truth"]} == truth_universe
               for r in bank.values())
    g = TwpGraph(eng, truth_universe)
    rels = collections.Counter((rt, rel, g.cls[i], g.cls.get(j, "?")) for i in g.cls for rt, rel, j in g.edges[i])
    res["model"] = dict(classes=dict(collections.Counter(g.cls.values())),
                        space_object_types=dict(collections.Counter(g.otype.values())),
                        relation_steps={f"{rt} {rel} ({a} -> {b})": n for (rt, rel, a, b), n in sorted(rels.items())},
                        vocabulary_gaps=["object_type CIRCULATION / STAIR / OTHER (the vocabulary has ROOM / CORRIDOR)",
                                         "class IfcVirtualElement (storey exits, lobby-stair boundaries)",
                                         "habitable rooms (property set, not a class or type)"])
    fam = collections.Counter(c.split(":")[0] for c in truth_universe)
    vocab = dict(door_width=sum(c == "IfcDoor" for c in g.cls.values()),
                 corridor_width=sum(t == "CIRCULATION" for t in g.otype.values()),
                 room_area=sum(t == "ROOM" for t in g.otype.values()),
                 window_ratio=sum(t == "ROOM" for t in g.otype.values()),
                 egress=sum(t == "ROOM" for t in g.otype.values()),
                 route_distance=sum(t == "ROOM" for t in g.otype.values()), served_area=None)
    res["universe"] = dict(checker_instances=len(truth_universe), by_family=dict(fam),
                           vocabulary_enumeration=vocab,
                           note="checker: door_width per covered door, corridor_width per CIRCULATION with >= 2 "
                                "portals, room_area / window_ratio per HABITABLE room, egress / route_distance per ROOM "
                                "(with a route), served_area per storey exit in the limit table (4); opening_fit (103 "
                                "instances, 312 -> 209) dropped with R2")
    lists = dict(I1=lambda acts: CA.i1_candidates(g, acts))
    for name, served in SERVED.items():
        tb = table(served)
        lists[f"oracle, served_area {name}"] = lambda acts, tb=tb: CA.i2_candidates(g, tb, acts)
    cells = {}
    for rid, r in bank.items():
        cell = f"{'control ' if r['role'] == 'control' else ''}{r['cell']['family']} {r['cell']['hop_class']}"
        targets = set(r["status_changes_alias"]) if r["role"] == "damaging" else set(r["target_checks"])
        acts = [dict(op=a["op"], element=a["element"], dx=a["dx"], dy=a["dy"]) for a in r["actions_alias"]]
        for lname, fn in lists.items():
            cand = set(fn(acts))
            cells.setdefault(lname, {}).setdefault(cell, []).append(
                (len(cand), len(targets & cand), len(targets), r["role"] == "damaging"))
    res["lists"] = {ln: {c: dict(n_records=len(v), size_mean=round(st.mean(x[0] for x in v), 1),
                                 size_median=st.median(x[0] for x in v), targets_in_list=sum(x[1] for x in v),
                                 targets=sum(x[2] for x in v), recall=round(sum(x[1] for x in v) / sum(x[2] for x in v), 3),
                                 **(dict(precision_pooled=round(sum(x[1] for x in v) / max(1, sum(x[0] for x in v)), 4))
                                    if all(x[3] for x in v) else {}))
                         for c, v in sorted(by.items())} for ln, by in cells.items()}
    res["oracle_tables"] = {n: table(s) for n, s in SERVED.items()}
    Path(out_path).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "oracle_tables"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
