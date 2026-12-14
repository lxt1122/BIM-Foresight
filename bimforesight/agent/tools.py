"""Five query primitives over an IFC model (GEO-Query and REL-Query) and the call tracer.

One engine serves both kinds of model:
  * procedural MR48 IFC4 buildings WITH an opaque alias overlay:
    ids are aliases (W01.. walls, D01.. doors, G01.. windows, S01.. spaces); native el.Name / LongName /
    Description of elements, GlobalIds, the project name and IfcOpeningElements are never emitted; the
    queryable universe is IfcWall + IfcDoor + IfcWindow + IfcSpace (27 k + 2 elements for 6k rooms);
    get_elements returns the unambiguous world geometry of the full-state GEO records (+ bbox, storey);
  * real federated IFC2X3 / IFC4 models (RWTH DigitalHub, DURAARK DCR): ids are GlobalIds; the universe is every
    IfcElement except IfcFeatureElement (openings / projections) and IfcVirtualElement, plus every IfcSpace;
    get_elements returns class, model, name, storey, bbox (tessellated, world, metres), JSON-safe property sets
    and distribution-port coordinates.

Primitives (tool names; GEO-Query exposes 1-4, REL-Query exposes 1-5):
  1 get_building_summary()                      storeys, element counts by IFC class, BCF-style pre-existing
                                                FAILING issues only (no PASS inventory; [] on all-PASS scenes)
  2 list_elements(ifc_class, storey, limit, offset)
  3 query_spatial_box(xmin, ymin, zmin, xmax, ymax, zmax, ifc_class, limit, offset)   closed 3D AABB intersection
  4 get_elements(element_ids)                   <= 50 ids per call; output does NOT depend on the condition
  5 get_related_elements(element_id, rel_types, limit, offset)    REL-Query only; native IfcRel* only
    procedural scenes: IfcRelSpaceBoundary, IfcRelVoidsElement + IfcRelFillsElement (collapsed through the
    opening), IfcRelConnectsPathElements (never Pilot_RouteDistance);
    real models additionally: IfcRelConnectsPorts (through the ports), IfcRelContainedInSpatialStructure,
    IfcRelAggregates.
Paged responses follow the Autodesk WebMCP schema {total, offset, returned, truncated, hasMore, nextOffset, items};
default = max limit = 50; every single response is capped at 20 000 characters (items are dropped from the end of
the page, `truncated` = true, `nextOffset` points at the first dropped item).
Leakage guards: Pilot_RouteDistance is stripped everywhere (both conditions); get_elements never carries relation
fields; in alias mode every id is an alias and no native name is emitted.
"""
from __future__ import annotations

import hashlib
import json
import time
import math
import os
from collections import Counter
from pathlib import Path

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as ue
import ifcopenshell.util.placement as up
import ifcopenshell.util.system as usys
import ifcopenshell.util.unit as uu

CONDS = ("GEO-Query", "REL-Query")
CHAR_CAP = 20_000
PAGE_MAX = 50
GET_MAX = 50
STRIP_PSETS = ("Pilot_RouteDistance",)
PROCEDURAL_CLASSES = ("IfcWall", "IfcDoor", "IfcWindow", "IfcSpace")
PROCEDURAL_RELS = ("IfcRelSpaceBoundary", "IfcRelVoidsElement", "IfcRelFillsElement", "IfcRelConnectsPathElements")
VOIDS_FILLS = "IfcRelVoidsElement+IfcRelFillsElement"   # emitted rel_type of the (wall -> opening -> door) chain;
                                                        # accepted back in rel_types, as are its two parts
REAL_RELS = PROCEDURAL_RELS + ("IfcRelConnectsPorts", "IfcRelContainedInSpatialStructure", "IfcRelAggregates")
GEO_TOOLS = ("get_building_summary", "list_elements", "query_spatial_box", "get_elements")
REL_TOOLS = GEO_TOOLS + ("get_related_elements",)
RELATION_KEYS = ("joins", "hosts", "host_wall", "bounded_by", "route", "relations", "related", "connects",
                 "contained_in", "hosted_by", "bounds")


def R4(x):
    return round(float(x), 4)


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def tool_names(cond):
    return list(REL_TOOLS if cond == "REL-Query" else GEO_TOOLS)


def jsafe(x, depth=0):
    """JSON-safe copy of an ifcopenshell property value (IFC2X3 entity-valued properties become small dicts)"""
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else None
    if isinstance(x, (list, tuple, set)):
        return [jsafe(i, depth + 1) for i in x]
    if isinstance(x, dict):
        return {str(k): jsafe(v, depth + 1) for k, v in x.items()}
    if isinstance(x, ifcopenshell.entity_instance):
        out = {"ifc_class": x.is_a()}
        if depth < 2:
            for a in ("GlobalId", "Name"):
                try:
                    v = getattr(x, a)
                except (AttributeError, RuntimeError):
                    continue
                if isinstance(v, (str, int, float)):
                    out[a] = v
        return out
    return str(x)


def _bbox(lo, hi):
    return {"min": [R4(v) for v in lo], "max": [R4(v) for v in hi]}


def _intersects(bb, box):
    lo, hi = bb["min"], bb["max"]
    return all(lo[k] <= box[1][k] and hi[k] >= box[0][k] for k in range(3))


class ToolError(ValueError):
    pass


class QueryEngine:
    """Pre-edit query engine over one procedural scene (alias overlay) or a federated set of real IFC files."""

    def __init__(self, paths, cond="GEO-Query", aliases=None, kind=None, geometry=True, num_threads=None,
                 issues=None):
        if cond not in CONDS:
            raise ValueError(cond)
        self.cond = cond
        self.paths = [Path(p) for p in (paths if isinstance(paths, (list, tuple)) else [paths])]
        self.files = [ifcopenshell.open(str(p)) for p in self.paths]
        self.aliases = dict(aliases) if aliases else None          # guid -> alias
        self.kind = kind or ("procedural" if self.aliases else "real")
        self.num_threads = num_threads or max(1, (os.cpu_count() or 2) - 1)
        self.elements = {}        # id -> dict(id, ifc_class, storey, bbox, ent, model)
        self._records = {}
        self.geometry_seconds = 0.0
        if self.kind == "procedural":
            self._load_procedural(issues)
        else:
            self._load_real(geometry)
        self._order = sorted(self.elements, key=lambda i: (self.elements[i]["ifc_class"], i))

    # ------------------------------------------------------------------ procedural scenes (alias overlay)
    def _load_procedural(self, issues):
        from bimforesight.kernel import rules
        if len(self.files) != 1 or not self.aliases:
            raise ValueError("procedural scenes need exactly one IFC file and an alias map")
        f = self.files[0]
        v = rules.View(f)
        self.view = v
        universe = {e.GlobalId: e for cls in PROCEDURAL_CLASSES for e in f.by_type(cls)}
        if set(universe) != set(self.aliases):
            raise ValueError("alias map must cover exactly the walls, doors, windows and spaces of the scene")
        self.guid_of = {a: g for g, a in self.aliases.items()}
        storeys = f.by_type("IfcBuildingStorey")
        self.storeys = [{"name": s.Name, "elevation": R4(s.Elevation or 0.0)} for s in storeys]
        st = storeys[0].Name if storeys else None
        for g, ent in universe.items():
            a = self.aliases[g]
            cls = ent.is_a()
            if cls == "IfcWall":
                w = v.walls[g]
                if w["orient"] == "x":
                    bb = _bbox((w["start"], w["perp"] - w["t"] / 2, 0.0), (w["end"], w["perp"] + w["t"] / 2, w["h"]))
                else:
                    bb = _bbox((w["perp"] - w["t"] / 2, w["start"], 0.0), (w["perp"] + w["t"] / 2, w["end"], w["h"]))
            elif cls in ("IfcDoor", "IfcWindow"):
                d = v.fills[g]
                w = v.walls[d["host"]]
                z = (d["sill"], d["sill"] + d["h"])
                if w["orient"] == "x":
                    bb = _bbox((d["lo"], w["perp"] - w["t"] / 2, z[0]), (d["hi"], w["perp"] + w["t"] / 2, z[1]))
                else:
                    bb = _bbox((w["perp"] - w["t"] / 2, d["lo"], z[0]), (w["perp"] + w["t"] / 2, d["hi"], z[1]))
            else:
                s = v.spaces[g]
                hgt = min(v.walls[x]["h"] for x in s["bnd"].values()) if s["bnd"] else 0.0
                bb = _bbox((s["xmin"], s["ymin"], 0.0), (s["xmax"], s["ymax"], hgt))
            self.elements[a] = dict(id=a, ifc_class=cls, storey=st, bbox=bb, ent=ent, guid=g, model=None)
        if issues is None:
            res = rules.run_checks(f)
            issues = [r for r in res.values() if not r["passed"]]
        self.issues = []
        for r in sorted(issues, key=lambda r: (r["family"], self.aliases.get(r["subject"], "?"))):
            a = self.aliases.get(r["subject"], "?")
            self.issues.append({"topic": f"{r['family']} check failing", "status": "Open",
                                "check_id": f"{r['family']}:{a}", "family": r["family"],
                                "referenced_elements": [a], "value": r["value"], "threshold": r["threshold"]})
        self.checks_evaluated = True

    def _procedural_record(self, e):
        v, g, a, cls = self.view, e["guid"], e["id"], e["ifc_class"]
        base = {"id": a, "ifc_class": cls, "storey": e["storey"]}
        if cls == "IfcWall":
            w = v.walls[g]
            ax = w["orient"]
            other = "y" if ax == "x" else "x"
            base.update({"IsExternal": bool(w["ext"]), "axis": ax, f"centreline_{other}": R4(w["perp"]),
                         f"spans_{ax}": [R4(w["start"]), R4(w["end"])], "thickness": R4(w["t"]),
                         "height": R4(w["h"])})
        elif cls in ("IfcDoor", "IfcWindow"):
            d = v.fills[g]
            w = v.walls[d["host"]]
            ax = w["orient"]
            mid = (d["lo"] + d["hi"]) / 2
            cx, cy = (mid, w["perp"]) if ax == "x" else (w["perp"], mid)
            base.update({"axis": ax, "centre_x": R4(cx), "centre_y": R4(cy), f"spans_{ax}": [R4(d["lo"]), R4(d["hi"])],
                         "width": R4(d["w"]), "height": R4(d["h"]), "sill": R4(d["sill"])})
        else:
            s = v.spaces[g]
            base.update({"ObjectType": s["kind"], "clear_x": [R4(s["xmin"]), R4(s["xmax"])],
                         "clear_y": [R4(s["ymin"]), R4(s["ymax"])], "net_floor_area_m2": R4(s["area"])})
        base["bbox"] = e["bbox"]
        return base

    # ------------------------------------------------------------------ real federated models
    def _load_real(self, geometry):
        import time
        self.storeys, self.issues, self.checks_evaluated = [], [], False
        self.models = []
        self.dup_guids = 0
        for f, p in zip(self.files, self.paths):
            model = p.stem
            scale = uu.calculate_unit_scale(f)
            for s in f.by_type("IfcBuildingStorey"):
                self.storeys.append({"name": s.Name, "elevation": R4((s.Elevation or 0.0) * scale), "model": model})
            ents = [e for e in f.by_type("IfcElement")
                    if not e.is_a("IfcFeatureElement") and not e.is_a("IfcVirtualElement")]
            ents += list(f.by_type("IfcSpace"))
            n0 = len(self.elements)
            for e in ents:
                i = e.GlobalId
                if i in self.elements:
                    self.dup_guids += 1
                    i = f"{i}@{model}"
                self.elements[i] = dict(id=i, ifc_class=e.is_a(), storey=self._storey_name(e), bbox=None, ent=e,
                                        guid=e.GlobalId, model=model, scale=scale)
            self.models.append({"model": model, "schema": f.schema, "n_elements": len(self.elements) - n0})
            if geometry:
                t0 = time.time()
                self._geometry(f, model, ents)
                self.geometry_seconds += time.time() - t0
        self.guid_of = None

    def _geometry(self, f, model, ents):
        s = ifcopenshell.geom.settings()
        s.set("use-world-coords", True)
        s.set("disable-opening-subtractions", True)
        key = {e.GlobalId: (e.GlobalId if self.elements.get(e.GlobalId, {}).get("model") == model
                            else f"{e.GlobalId}@{model}") for e in ents}
        it = ifcopenshell.geom.iterator(s, f, self.num_threads, include=ents)
        if not it.initialize():
            return
        while True:
            shp = it.get()
            vs = shp.geometry.verts
            if vs:
                xs, ys, zs = vs[0::3], vs[1::3], vs[2::3]
                k = key.get(shp.guid)
                if k in self.elements:
                    self.elements[k]["bbox"] = _bbox((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))
            if not it.next():
                break

    @staticmethod
    def _storey_name(e, depth=0):
        if depth > 8 or e is None:
            return None
        if e.is_a("IfcBuildingStorey"):
            return e.Name or e.GlobalId
        for r in getattr(e, "ContainedInStructure", None) or []:
            return QueryEngine._storey_name(r.RelatingStructure, depth + 1)
        for r in getattr(e, "Decomposes", None) or []:
            return QueryEngine._storey_name(r.RelatingObject, depth + 1)
        for r in getattr(e, "FillsVoids", None) or []:
            for vr in r.RelatingOpeningElement.VoidsElements or []:
                return QueryEngine._storey_name(vr.RelatingBuildingElement, depth + 1)
        return None

    def _real_record(self, e):
        ent = e["ent"]
        rec = {"id": e["id"], "ifc_class": e["ifc_class"], "model": e["model"], "name": ent.Name,
               "storey": e["storey"]}
        for a, k in (("ObjectType", "object_type"), ("PredefinedType", "predefined_type"), ("LongName", "long_name")):
            v = getattr(ent, a, None) if hasattr(ent, a) else None
            if v is not None:
                rec[k] = jsafe(v)
        rec["bbox"] = e["bbox"]
        props = {}
        for pname, pv in (ue.get_psets(ent) or {}).items():
            if pname in STRIP_PSETS or pname.startswith("Pilot_"):
                continue
            props[pname] = {k: jsafe(x) for k, x in pv.items() if k != "id"}
        rec["properties"] = props
        ports = []
        for port in usys.get_ports(ent) or []:
            m = up.get_local_placement(port.ObjectPlacement) if port.ObjectPlacement else None
            loc = [R4(m[k][3] * e["scale"]) for k in range(3)] if m is not None else None
            ports.append({"port_id": port.GlobalId, "flow_direction": getattr(port, "FlowDirection", None),
                          "system_type": getattr(port, "SystemType", None) if hasattr(port, "SystemType") else None,
                          "location": loc})
        if ports:
            rec["ports"] = sorted(ports, key=lambda p: p["port_id"])
        return rec

    # ------------------------------------------------------------------ records
    def record(self, i):
        r = self._records.get(i)
        if r is None:
            e = self.elements[i]
            r = self._procedural_record(e) if self.kind == "procedural" else self._real_record(e)
            self._records[i] = r
        return r

    def _ref(self, ent):
        """(id, class) of a related entity in this engine's id space, or None if not reportable"""
        if self.kind == "procedural":
            a = self.aliases.get(getattr(ent, "GlobalId", None))
            return (a, ent.is_a()) if a else None
        g = getattr(ent, "GlobalId", None)
        return (g, ent.is_a()) if g else None

    # ------------------------------------------------------------------ paging
    @staticmethod
    def _page(items, offset, limit, head=None):
        try:
            lim = max(1, min(int(limit if limit is not None else PAGE_MAX), PAGE_MAX))
            off = max(0, int(offset or 0))
        except (TypeError, ValueError):
            raise ToolError("limit / offset must be integers")
        total = len(items)
        chunk = items[off: off + lim]
        want = len(chunk)
        while True:
            end = off + len(chunk)
            resp = dict(head or {})
            resp.update({"total": total, "offset": off, "returned": len(chunk), "truncated": len(chunk) < want,
                         "hasMore": end < total, "nextOffset": end if end < total else None, "items": chunk})
            s = dumps(resp)
            if len(s) <= CHAR_CAP or not chunk:
                return s
            chunk = chunk[:-1]

    def _item(self, i):
        e = self.elements[i]
        return {"id": i, "ifc_class": e["ifc_class"], "storey": e["storey"]}

    def _class_ok(self, i, ifc_class):
        if not ifc_class:
            return True
        e = self.elements[i]
        try:
            return e["ent"].is_a(ifc_class)
        except Exception:  # noqa: BLE001  (unknown class name)
            return e["ifc_class"].lower() == str(ifc_class).lower()

    # ------------------------------------------------------------------ the 5 primitives
    def get_building_summary(self):
        cnt = Counter(e["ifc_class"] for e in self.elements.values())
        out = {"storeys": self.storeys, "n_elements": len(self.elements),
               "element_counts": dict(sorted(cnt.items())), "units": "metres (world frame)",
               "issues": self.issues,
               "issues_note": ("pre-existing FAILING check instances only (BCF-style); every check instance not listed "
                               "currently passes" if self.checks_evaluated else
                               "no rule checks are evaluated on this model")}
        if self.kind == "real":
            out["models"] = self.models
        return dumps(out)

    def list_elements(self, ifc_class=None, storey=None, limit=PAGE_MAX, offset=0):
        ids = [i for i in self._order if self._class_ok(i, ifc_class)
               and (storey is None or storey == "" or self.elements[i]["storey"] == storey)]
        return self._page([self._item(i) for i in ids], offset, limit)

    def query_spatial_box(self, xmin, ymin, zmin, xmax, ymax, zmax, ifc_class=None, limit=PAGE_MAX, offset=0):
        try:
            box = ((float(xmin), float(ymin), float(zmin)), (float(xmax), float(ymax), float(zmax)))
        except (TypeError, ValueError):
            raise ToolError("box bounds must be numbers")
        inv = [a for a, lo, hi in zip("xyz", box[0], box[1]) if lo > hi]
        if inv:
            raise ToolError(f"inverted box bounds on {inv}: every min must be <= the matching max")
        ids = [i for i in self._order if self.elements[i]["bbox"] is not None and self._class_ok(i, ifc_class)
               and _intersects(self.elements[i]["bbox"], box)]
        return self._page([self._item(i) for i in ids], offset, limit)

    def get_elements(self, element_ids):
        if isinstance(element_ids, str):
            element_ids = [element_ids]
        if not isinstance(element_ids, (list, tuple)) or not element_ids:
            raise ToolError("element_ids must be a non-empty list of element ids")
        seen, ids = set(), []
        for x in element_ids:
            x = str(x).strip()
            if x not in seen:
                seen.add(x)
                ids.append(x)
        req, overflow = ids[:GET_MAX], ids[GET_MAX:]
        unknown = [i for i in req if i not in self.elements]
        recs = [self.record(i) for i in req if i in self.elements]
        dropped = []
        while True:
            not_ret = [r["id"] for r in dropped] + overflow
            resp = {"returned": len(recs), "elements": recs, "unknown_ids": unknown, "truncated": bool(not_ret),
                    "not_returned": not_ret}
            s = dumps(resp)
            if len(s) <= CHAR_CAP:
                return s
            if len(recs) > 1:
                dropped.insert(0, recs[-1])
                recs = recs[:-1]
            elif recs and "properties" in recs[0] and not recs[0]["properties"].get("_truncated"):
                recs = [dict(recs[0], properties={"_truncated": True, "_n_psets": len(recs[0]["properties"])})]
            else:
                return s

    def get_related_elements(self, element_id=None, rel_types=None, limit=PAGE_MAX, offset=0, element_ids=None):
        """one hop of native relations of one element, or (Probe H, `element_ids`) of up to GET_MAX elements: items
        then carry `source_id` and are grouped by source in request order; unknown ids go to `unknown_ids`; the
        same paging contract and character cap apply to the combined list"""
        if self.cond != "REL-Query":
            raise ToolError("get_related_elements is not available in this condition")
        if element_ids is not None:
            if isinstance(element_ids, str):
                element_ids = [element_ids]
            ids = list(dict.fromkeys(str(x).strip() for x in element_ids or []))
            if not ids or len(ids) > GET_MAX:
                raise ToolError(f"element_ids must list 1 to {GET_MAX} element ids")
            items = []
            for i in ids:
                if i in self.elements:
                    items += [dict(source_id=i, **r) for r in self._related(i, rel_types)]
            return self._page(items, offset, limit, head={"element_ids": ids,
                                                          "unknown_ids": [i for i in ids if i not in self.elements]})
        i = str(element_id).strip()
        if i not in self.elements:
            raise ToolError(f"unknown element id: {i}")
        return self._page(self._related(i, rel_types), offset, limit, head={"element_id": i})

    def _related(self, i, rel_types):
        allowed = set(PROCEDURAL_RELS if self.kind == "procedural" else REAL_RELS) | {VOIDS_FILLS}
        if rel_types:
            req = {str(r).strip() for r in (rel_types if isinstance(rel_types, (list, tuple)) else [rel_types])}
            unknown = sorted(req - allowed)
            if unknown and not (req & allowed):
                raise ToolError(f"unknown rel_types {unknown}; valid: {sorted(allowed)}")
            want = req & allowed
            if want & {"IfcRelVoidsElement", "IfcRelFillsElement"}:
                want.add(VOIDS_FILLS)                 # the hosted-opening relation is emitted under its composite name
        else:
            want = allowed
        items = [r for r in self._relations(self.elements[i]["ent"]) if r["rel_type"] in want]
        items.sort(key=lambda r: (r["rel_type"], r["relation"], str(r["id"])))
        return items

    def _relations(self, ent):
        out = []

        def add(rel_type, relation, other, **kw):
            ref = self._ref(other) if other is not None else None
            if ref is None:
                return
            d = {"rel_type": rel_type, "relation": relation, "id": ref[0], "ifc_class": ref[1]}
            d.update({k: v for k, v in kw.items() if v is not None})
            out.append(d)

        for r in list(getattr(ent, "ConnectedTo", None) or []):
            if r.is_a("IfcRelConnectsPathElements"):
                add("IfcRelConnectsPathElements", "connects", r.RelatedElement,
                    this_end=r.RelatingConnectionType, other_end=r.RelatedConnectionType)
        for r in list(getattr(ent, "ConnectedFrom", None) or []):
            if r.is_a("IfcRelConnectsPathElements"):
                add("IfcRelConnectsPathElements", "connects", r.RelatingElement,
                    this_end=r.RelatedConnectionType, other_end=r.RelatingConnectionType)
        for r in list(getattr(ent, "ProvidesBoundaries", None) or []):
            add("IfcRelSpaceBoundary", "bounds", r.RelatingSpace, description=r.Description,
                physical_or_virtual=r.PhysicalOrVirtualBoundary, internal_or_external=r.InternalOrExternalBoundary)
        for r in list(getattr(ent, "BoundedBy", None) or []):
            add("IfcRelSpaceBoundary", "bounded_by", r.RelatedBuildingElement, description=r.Description,
                physical_or_virtual=r.PhysicalOrVirtualBoundary, internal_or_external=r.InternalOrExternalBoundary)
        for vr in list(getattr(ent, "HasOpenings", None) or []):
            for fr in vr.RelatedOpeningElement.HasFillings or []:
                add("IfcRelVoidsElement+IfcRelFillsElement", "hosts", fr.RelatedBuildingElement)
        for fr in list(getattr(ent, "FillsVoids", None) or []):
            for vr in fr.RelatingOpeningElement.VoidsElements or []:
                add("IfcRelVoidsElement+IfcRelFillsElement", "hosted_by", vr.RelatingBuildingElement)
        if self.kind == "real":
            for port in usys.get_ports(ent) or []:
                for other_port in [p for p in (usys.get_connected_port(port),) if p is not None]:
                    owner = usys.get_port_element(other_port)
                    add("IfcRelConnectsPorts", "port_connected", owner, port=port.GlobalId,
                        other_port=other_port.GlobalId, flow_direction=getattr(port, "FlowDirection", None))
            for r in list(getattr(ent, "ContainedInStructure", None) or []):
                add("IfcRelContainedInSpatialStructure", "contained_in", r.RelatingStructure)
            for r in list(getattr(ent, "ContainsElements", None) or []):
                for x in r.RelatedElements:
                    add("IfcRelContainedInSpatialStructure", "contains", x)
            for r in list(getattr(ent, "Decomposes", None) or []):
                if r.is_a("IfcRelAggregates"):
                    add("IfcRelAggregates", "part_of", r.RelatingObject)
            for r in list(getattr(ent, "IsDecomposedBy", None) or []):
                if r.is_a("IfcRelAggregates"):
                    for x in r.RelatedObjects:
                        add("IfcRelAggregates", "has_part", x)
        return out

    # ------------------------------------------------------------------ dispatcher (shared by both runners)
    def call(self, name, args=None):
        """-> JSON text. Tool errors are returned as {"error": ...} (never raised to the agent loop)."""
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return dumps({"error": f"tool arguments must be a JSON object, got {type(args).__name__}"})
        args = dict(args)
        fn = {"get_building_summary": self.get_building_summary, "list_elements": self.list_elements,
              "query_spatial_box": self.query_spatial_box, "get_elements": self.get_elements,
              "get_related_elements": self.get_related_elements}.get(name)
        if fn is None or name not in tool_names(self.cond):
            return dumps({"error": f"unknown tool: {name}"})
        try:
            return fn(**args)
        except ToolError as ex:
            return dumps({"error": str(ex)})
        except TypeError as ex:
            return dumps({"error": f"bad arguments: {ex}"})


# ----------------------------------------------------------------------------- call tracer
def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- tool calls
class TracingEngine:
    """wraps a QueryEngine; every call passes the shared schema boundary and the hard result cap, and is recorded
    with a monotonic index (assigned synchronously at dispatch)"""

    def __init__(self, engine):
        self.engine = engine
        self.calls = []
        self.turn = 0

    def call(self, name, args, tool_use_id=None):
        from bimforesight.agent import prompts as PQ
        t0 = time.time()
        idx = len(self.calls)
        spec = PQ.spec_for(self.engine.cond, name, getattr(self.engine, "batched_rel", False))
        err = PQ.validate_tool_args(spec, args) if spec is not None else None
        if err:
            out, invalid = dumps({"error": err}), True
        else:
            try:
                out, invalid = self.engine.call(name, args), False
            except (ArithmeticError, ValueError) as ex:    # defensive: never raise into the agent loop
                out, invalid = dumps({"error": PQ.bounded(f"bad arguments: {type(ex).__name__}")}), True
            if len(out) > CHAR_CAP:                # hard cap (the engine already pages / drops items to stay below)
                out = dumps({"error": f"response exceeds the {CHAR_CAP}-character cap"})
        rec = dict(call_index=idx, turn_at_dispatch=self.turn, turn=None, name=name, args=args, result=out,
                   result_chars=len(out), result_sha256=_sha(out), latency_s=round(time.time() - t0, 4))
        if invalid:
            rec["invalid_args"] = True
        if tool_use_id is not None:
            rec["tool_use_id"] = tool_use_id
        self.calls.append(rec)
        return out

    def record_invalid(self, name, raw_args, error, tool_use_id=None):
        from bimforesight.agent import prompts as PQ
        out = dumps({"error": PQ.bounded(error)})
        rec = dict(call_index=len(self.calls), turn_at_dispatch=self.turn, turn=None, name=name,
                   args=PQ.bounded(raw_args, 2000) if isinstance(raw_args, str) else raw_args, invalid_args=True,
                   result=out, result_chars=len(out), result_sha256=_sha(out), latency_s=0.0)
        if tool_use_id is not None:
            rec["tool_use_id"] = tool_use_id
        self.calls.append(rec)
        return out


def attribute_turns(turns, calls):
    """post-hoc turn attribution: by tool_use_id when the call carries one, else match each recorded call, in
    order, to the next tool_use block with the same name and input"""
    blocks = [(t["turn"], b) for t in turns for b in t.get("blocks", []) if b.get("type") == "tool_use"]
    by_id = {b.get("id"): turn for turn, b in blocks if b.get("id")}
    j = 0
    for c in calls:
        if c.get("tool_use_id") in by_id:
            c["turn"] = by_id[c["tool_use_id"]]
            continue
        for k in range(j, len(blocks)):
            turn, b = blocks[k]
            if b.get("name", "").split("__")[-1] == c["name"] and (b.get("input") or {}) == (c["args"] or {}):
                c["turn"] = turn
                j = k + 1
                break
    return calls
