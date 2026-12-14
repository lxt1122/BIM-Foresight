"""The TU Wien probe's query-engine factory, alias table and golden tool outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from bimforesight import common as T
from bimforesight.benchmark.twp import engine as RE

PREPARED = "models/tuwien/prepared/tuwien_prepared.ifc"       # downloaded and prepared by scripts/download_models.py
PREPARED_SHA256 = "ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4"
ROOMS = "data/twp/preparation/tuwien_rooms.json"
ALIASES = T.DATA / "twp" / "aliases" / "TUW.json"
ALIAS_FILE = "data/twp/aliases/TUW.json"
CIRCULATION_ROOM_NAMES = ("Vorr.",)
ROLE_OF_CLS = {"corridor": "CIRCULATION", "room": "ROOM", "stair": "STAIR", "excluded": "OTHER"}
GOLDEN_CALLS = (   # fixed calls on the five primitives (names, args); ids are TUW.json aliases
    ("summary", "get_building_summary", {}),
    ("list_spaces", "list_elements", {"ifc_class": "IfcSpace", "limit": 50, "offset": 0}),
    ("list_virtual", "list_elements", {"ifc_class": "IfcVirtualElement", "limit": 50, "offset": 0}),
    ("box_lobby", "query_spatial_box", {"xmin": -2, "ymin": 20, "zmin": 5, "xmax": 4, "ymax": 27, "zmax": 7}),
    ("get_mixed", "get_elements", {"element_ids": ["W001", "W150", "D001", "G001", "S001", "S060", "V001"]}),
    ("related_mixed", "get_related_elements", {"element_ids": ["W001", "W150", "D001", "G001", "S001", "V001"]}),
)


def prepared_path(path=None):
    """the prepared IFC, refused unless its sha256 is PREPARED_SHA256"""
    p = Path(path) if path else T.at(PREPARED)
    if not p.is_file():
        raise FileNotFoundError(f"prepared TU Wien IFC not found: {p}")
    got = RE.sha_file(p)
    if got != PREPARED_SHA256:
        raise RuntimeError(f"prepared TU Wien IFC sha256 {got} != {PREPARED_SHA256}: {p}")
    return p


def space_roles():
    rooms = T.load(T.at(ROOMS))
    if rooms["prepared_sha256"] != PREPARED_SHA256:
        raise RuntimeError("tuwien_rooms.json was made from another prepared IFC")
    return {s["guid"]: ("CIRCULATION" if s["cls"] == "room" and s["name"] in CIRCULATION_ROOM_NAMES
                        else ROLE_OF_CLS[s["cls"]]) for s in rooms["spaces"]}


def aliases():
    return RE.load_alias_file(ALIASES)


def model(path=None, issues=None, space_polygons=None):
    return RE.load_model(prepared_path(path), aliases(), space_roles(), space_polygons, issues)


def engine(cond="REL-Query", path=None, issues=None, space_polygons=None):
    return RE.RealQueryEngine(model(path, issues, space_polygons), cond)


def golden(path=None):
    return RE.golden_outputs(engine(path=path), GOLDEN_CALLS)


def write_aliases(path=None):
    import ifcopenshell
    f = ifcopenshell.open(str(prepared_path(path)))
    tab = RE.alias_table(f, RE.make_aliases(f))
    ALIASES.parent.mkdir(parents=True, exist_ok=True)
    ALIASES.write_text(json.dumps(tab, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return tab


def examples():
    e = engine()
    m = e.model
    pick = {}
    for a in sorted(m.records):
        r = m.records[a]
        c = r["ifc_class"]
        if c == "IfcSpace" and r.get("object_type") != "CIRCULATION":
            continue
        if c in ("IfcWall", "IfcDoor") and not any(x["rel_type"] == "IfcRelSpaceBoundary" for x in m.relations[a]):
            continue
        if c == "IfcVirtualElement" and {m.records[x["id"]].get("object_type") for x in m.relations[a]} \
                != {"CIRCULATION", "STAIR"}:                # a lobby-stair boundary
            continue
        pick.setdefault(c, a)
    out = {c: json.loads(e.call("get_elements", {"element_ids": [a]}))["elements"][0] for c, a in pick.items()}
    out["relations_of_virtual"] = json.loads(e.call("get_related_elements", {"element_id": pick["IfcVirtualElement"]}))
    return out


def main(argv):
    cmd = argv[0] if argv else ""
    if cmd == "aliases":
        tab = write_aliases()
        print(f"{len(tab)} aliases -> {ALIASES}")
        return 0
    if cmd == "examples":
        print(json.dumps(examples(), indent=1))
        return 0
    if cmd == "golden":
        print(json.dumps(golden(), indent=1))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
