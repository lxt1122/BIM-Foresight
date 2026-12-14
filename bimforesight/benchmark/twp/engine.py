"""Query engine on a real IFC model (RealQueryEngine): aliases, tessellation, storeys, relations."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import multiprocessing
import threading
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPoint, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl
import ifcopenshell.util.representation as urep
import ifcopenshell.util.unit as uunit

from bimforesight.agent import tools as P

CLASSES = ("IfcWall", "IfcDoor", "IfcWindow", "IfcSpace", "IfcVirtualElement")
PREFIX = {"IfcWall": "W", "IfcDoor": "D", "IfcWindow": "G", "IfcSpace": "S", "IfcVirtualElement": "V"}
ROLES = ("ROOM", "CIRCULATION", "STAIR", "OTHER")
CUT = 1.0
REL_TYPES = ("IfcRelConnectsPathElements", "IfcRelSpaceBoundary", P.VOIDS_FILLS)
REAL_FIELD_WITNESS = {       # the fields of a get_elements record the generalized checks read, per class
    "IfcSpace": (("polygon_xy",), ("centroid_xy",)),
    "IfcDoor": (("centre_xy",), ("width",)),
    "IfcWindow": (("centre_xy",), ("width",)),
    "IfcWall": (("axis_start",), ("axis_end",), ("normal_xy",), ("thickness",)),
    "IfcVirtualElement": (("segment_xy", "polygon_xy"),),
}
R4 = P.R4


def xy(v):
    return [R4(v[0]), R4(v[1])]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- aliases and storey labels
def storey_of(el, depth=0):
    """the IfcBuildingStorey of an element: container, aggregate, the host of a filled opening, or the storey of a
    space it bounds"""
    if el is None or depth > 8:
        return None
    if el.is_a("IfcBuildingStorey"):
        return el
    c = uel.get_container(el) or uel.get_aggregate(el)
    if c is not None:
        return storey_of(c, depth + 1)
    for fr in getattr(el, "FillsVoids", None) or []:
        for vr in fr.RelatingOpeningElement.VoidsElements or []:
            return storey_of(vr.RelatingBuildingElement, depth + 1)
    for b in getattr(el, "ProvidesBoundaries", None) or []:
        if b.RelatingSpace is not None:
            return storey_of(b.RelatingSpace, depth + 1)
    return None


def storey_labels(f):
    """{storey GlobalId: (label, elevation m)}: L<k> by elevation, L0 = the storey whose elevation is nearest 0"""
    sc = uunit.calculate_unit_scale(f)
    st = sorted(f.by_type("IfcBuildingStorey"), key=lambda s: ((s.Elevation or 0.0) * sc, s.GlobalId))
    if not st:
        return {}
    g = min(range(len(st)), key=lambda k: (abs((st[k].Elevation or 0.0) * sc), k))
    return {s.GlobalId: (f"L{k - g}", R4((s.Elevation or 0.0) * sc)) for k, s in enumerate(st)}


def universe(f):
    return [e for c in CLASSES for e in f.by_type(c) if e.is_a() == c]


def make_aliases(f):
    """{GlobalId: alias}: per class prefix, numbered in (storey elevation, GlobalId) order, zero-padded to 3 digits"""
    lab = storey_labels(f)
    out = {}
    for c in CLASSES:
        ents = [e for e in f.by_type(c) if e.is_a() == c]
        key = lambda e: (lab.get(getattr(storey_of(e), "GlobalId", None), ("", 1e9))[1], e.GlobalId)  # noqa: E731
        for k, e in enumerate(sorted(ents, key=key), 1):
            out[e.GlobalId] = f"{PREFIX[c]}{k:03d}"
    return out


def alias_table(f, aliases):
    """the Probe H alias-file format {alias: {guid, name, ifc_class}} (not agent-facing)"""
    by = {e.GlobalId: e for e in universe(f)}
    return {a: dict(guid=g, name=by[g].Name, ifc_class=by[g].is_a()) for g, a in sorted(aliases.items(),
                                                                                         key=lambda x: x[1])}


def load_alias_file(path):
    return {v["guid"]: a for a, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}


# ----------------------------------------------------------------------------- geometry helpers
def _settings():
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    s.set("disable-opening-subtractions", True)
    return s


def tessellate(f, elements, threads=None):
    ""
    out = {}
    if not elements:
        return out
    it = ifcopenshell.geom.iterator(_settings(), f, threads or max(1, multiprocessing.cpu_count() - 2),
                                    include=list(elements))
    if it.initialize():
        while True:
            sh = it.get()
            v = np.asarray(sh.geometry.verts, dtype=float).reshape(-1, 3)
            fa = np.asarray(sh.geometry.faces, dtype=np.int64).reshape(-1, 3)
            if len(fa):
                out[sh.id] = (v, fa)
            if not it.next():
                break
    return out


def slice_mesh(mesh, z):
    ""
    v, fa = mesh
    tri = v[fa]
    d = tri[:, :, 2] - z
    s = np.sign(d)
    s[s == 0] = 1
    cross = ~((s[:, 0] == s[:, 1]) & (s[:, 1] == s[:, 2]))
    segs = []
    for t, dd, ss in zip(tri[cross], d[cross], s[cross]):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if ss[i] != ss[j]:
                if dd[i] > dd[j]:
                    i, j = j, i
                a = dd[i] / (dd[i] - dd[j])
                p = t[i] + a * (t[j] - t[i])
                pts.append((round(p[0], 6), round(p[1], 6)))
        if len(pts) == 2 and (abs(pts[0][0] - pts[1][0]) + abs(pts[0][1] - pts[1][1])) > 1e-9:
            segs.append(tuple(pts))
    return segs


def section_polygon(mesh, z):
    ""
    segs = slice_mesh(mesh, z)
    if not segs:
        return Polygon()
    faces = list(polygonize(unary_union(MultiLineString([LineString(s) for s in segs]))))
    holes = [Polygon(r) for f in faces for r in f.interiors]
    keep = [f for f in faces if sum(h.contains(f.representative_point()) for h in holes) % 2 == 0]
    return unary_union(keep) if keep else Polygon()


def ring_xy(coords):
    """canonical ring: no closing point, first vertex lexicographically smallest (after rounding)"""
    pts = [xy(p) for p in list(coords)[:-1]]
    k = min(range(len(pts)), key=lambda i: pts[i])
    return pts[k:] + pts[:k]


def curve_points(c, sc):
    """2-D points (m) of a polyline, indexed poly curve or composite of them, in the curve's own frame"""
    if c.is_a("IfcPolyline"):
        return [(p.Coordinates[0] * sc, p.Coordinates[1] * sc) for p in c.Points]
    if c.is_a("IfcIndexedPolyCurve"):
        return [(p[0] * sc, p[1] * sc) for p in c.Points.CoordList]
    if c.is_a("IfcCompositeCurve"):
        return [p for s in c.Segments for p in curve_points(s.ParentCurve, sc)]
    return []


def world_matrix(el, sc):
    m = upl.get_local_placement(el.ObjectPlacement).copy()
    m[:3, 3] *= sc
    return m


def axis_local(w):
    """end points (project units, wall-local) of the wall's Axis curve in any context, or None"""
    rep = next((r for r in (w.Representation.Representations if w.Representation else [])
                if r.RepresentationIdentifier == "Axis"), None)
    if rep is None:
        return None
    pts = []
    for it in urep.resolve_representation(rep).Items:
        if it.is_a("IfcPolyline"):
            pts += [p.Coordinates for p in it.Points]
        elif it.is_a("IfcIndexedPolyCurve"):
            pts += list(it.Points.CoordList)
        elif it.is_a("IfcTrimmedCurve") and it.BasisCurve.is_a("IfcLine"):
            pts += [t.Coordinates for t in (it.Trim1 + it.Trim2) if hasattr(t, "Coordinates")]
    return (pts[0], pts[-1]) if len(pts) >= 2 else None


# ----------------------------------------------------------------------------- the model (heavy, shared)
class RealModel:
    """records and native relations of one prepared real IFC, in alias space; immutable once built"""

    def __init__(self, ifc_path, aliases, space_roles=None, space_polygons=None, issues=None, cut=CUT, threads=None):
        self.path = Path(ifc_path)
        self.sha256 = sha_file(self.path)
        self.f = f = ifcopenshell.open(str(self.path))
        self.sc = uunit.calculate_unit_scale(f)
        self.cut = cut
        ents = universe(f)
        if set(aliases) != {e.GlobalId for e in ents}:
            raise ValueError("alias map must cover exactly the walls, doors, windows, spaces and virtual elements")
        bad = {r for r in (space_roles or {}).values() if r not in ROLES}
        if bad:
            raise ValueError(f"unknown space roles {sorted(bad)}; valid: {ROLES}")
        self.aliases = dict(aliases)
        self.guid_of = {a: g for g, a in self.aliases.items()}
        self.roles = dict(space_roles or {})
        self.space_polygons = dict(space_polygons or {})
        lab = storey_labels(f)
        self.storeys = [{"name": n, "elevation": e} for n, e in sorted(lab.values(), key=lambda x: x[1])]
        self.storey_label = {g: n for g, (n, _) in lab.items()}
        parts = {}
        for p in f.by_type("IfcBuildingElementPart"):
            a = uel.get_aggregate(p)
            if a is not None and a.is_a("IfcWall"):
                parts.setdefault(a.id(), []).append(p)
        self.meshes = tessellate(f, [e for e in ents if not e.is_a("IfcVirtualElement")]
                                 + [p for ps in parts.values() for p in ps], threads)
        for wid, ps in parts.items():                       # a wall without its own body: union of its parts
            if wid not in self.meshes:
                ms = [self.meshes[p.id()] for p in ps if p.id() in self.meshes]
                if ms:
                    off = np.cumsum([0] + [len(m[0]) for m in ms[:-1]])
                    self.meshes[wid] = (np.vstack([m[0] for m in ms]), np.vstack([m[1] + o for m, o in zip(ms, off)]))
        self.ent = {self.aliases[e.GlobalId]: e for e in ents}
        self.walls = {}
        for e in ents:
            if e.is_a("IfcWall"):
                self.walls[e.id()] = self._wall_geom(e)
        self.records, self.elements, self.relations = {}, {}, {}
        for a in sorted(self.ent):
            e = self.ent[a]
            st = storey_of(e)
            label = self.storey_label.get(st.GlobalId) if st is not None else None
            rec = self._record(a, e, label)
            self.records[a] = rec
            self.elements[a] = dict(id=a, ifc_class=e.is_a(), storey=label, bbox=rec["bbox"], ent=e, guid=e.GlobalId,
                                    model=None)
        self.issues, self.checks_evaluated = [], issues is not None
        for r in sorted(issues or [], key=lambda r: (r["family"], self.aliases.get(r["subject"], "?"))):
            a = self.aliases.get(r["subject"], "?")
            self.issues.append({"topic": f"{r['family']} check failing", "status": "Open",
                                "check_id": f"{r['family']}:{a}", "family": r["family"], "referenced_elements": [a],
                                "value": r["value"], "threshold": r["threshold"]})
        rel = _RelationReader(self.aliases)
        for a, e in self.ent.items():
            items, seen = [], set()
            for r in rel.relations(e):
                k = json.dumps(r, sort_keys=True)
                if k not in seen:
                    seen.add(k)
                    items.append(r)
            self.relations[a] = items

    # ------------------------------------------------------------------ per-class geometry
    def _zr(self, e):
        m = self.meshes.get(e.id())
        return (float(m[0][:, 2].min()), float(m[0][:, 2].max())) if m is not None else (None, None)

    def _bbox(self, e):
        m = self.meshes.get(e.id())
        if m is None:
            return None
        return P._bbox(m[0].min(axis=0), m[0].max(axis=0))

    def _wall_geom(self, w):
        """centre line (p0, p1), unit normal n, thickness t, base z, height h; from the Axis and the layer set, else
        from the body footprint's minimum rotated rectangle"""
        sc, m = self.sc, self.meshes.get(w.id())
        z0, z1 = self._zr(w)
        ab = axis_local(w)
        u = uel.get_material(w)
        if ab is not None and u is not None and u.is_a("IfcMaterialLayerSetUsage"):
            M = world_matrix(w, sc)
            p0, p1 = [(M @ np.array((p[0] * sc, p[1] * sc, 0.0, 1.0)))[:2] for p in ab]
            n = M[:2, 1] / np.linalg.norm(M[:2, 1])
            t = sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers) * sc
            s = 1.0 if u.DirectionSense == "POSITIVE" else -1.0
            c = (u.OffsetFromReferenceLine * sc + s * t / 2)
            if s < 0:
                n = -n
                c = -c
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            line0 = p0 + c * n
            if m is not None:                             # ends = the body's extent along the centre line, read
                sec = section_polygon(m, z0 + min(self.cut, 0.5 * (z1 - z0)))     # on the section at the cut height
                xs = [float((np.asarray(q) - p0) @ d) for g in getattr(sec, "geoms", [sec]) if not g.is_empty
                      for q in g.exterior.coords]
                if xs:
                    return dict(p0=line0 + d * min(xs), p1=line0 + d * max(xs), n=n, t=t, z0=z0, h=z1 - z0,
                                source="body_section")
            return dict(p0=line0, p1=p1 + c * n, n=n, t=t, z0=z0, h=(z1 - z0) if z0 is not None else None,
                        source="axis")
        if m is None:
            return None
        r = MultiPoint([tuple(p) for p in m[0][:, :2]]).minimum_rotated_rectangle
        c = np.asarray(r.exterior.coords)[:4]
        e0, e1 = c[1] - c[0], c[2] - c[1]
        if np.linalg.norm(e0) < np.linalg.norm(e1):
            e0, e1 = e1, e0
        L, t = np.linalg.norm(e0), np.linalg.norm(e1)
        d = e0 / L
        n = np.array((-d[1], d[0]))
        mid = c.mean(axis=0)
        p0, p1 = mid - d * L / 2, mid + d * L / 2
        if tuple(np.round(p1, 6)) < tuple(np.round(p0, 6)):
            p0, p1, n = p1, p0, -n
        return dict(p0=p0, p1=p1, n=n, t=t, z0=z0, h=z1 - z0, source="footprint")

    def _host(self, e):
        for fr in getattr(e, "FillsVoids", None) or []:
            for vr in fr.RelatingOpeningElement.VoidsElements or []:
                return vr.RelatingBuildingElement
        return None

    def _record(self, a, e, storey):
        cls = e.is_a()
        rec = {"id": a, "ifc_class": cls, "storey": storey}
        if cls == "IfcWall":
            g = self.walls.get(e.id())
            ext = (uel.get_psets(e).get("Pset_WallCommon") or {}).get("IsExternal")
            rec.update(is_external=ext if isinstance(ext, bool) else None)
            if g is not None:
                rec.update(axis_start=xy(g["p0"]), axis_end=xy(g["p1"]), normal_xy=xy(g["n"]), thickness=R4(g["t"]),
                           height=R4(g["h"]) if g["h"] is not None else None)
            rec["bbox"] = self._bbox(e)
        elif cls in ("IfcDoor", "IfcWindow"):
            rec.update(self._opening(e))
            rec["bbox"] = self._bbox(e)
        elif cls == "IfcSpace":
            rec.update(self._space(e))
        else:
            rec.update(self._virtual(e))
        return rec

    def _opening(self, e):
        sc, m = self.sc, self.meshes.get(e.id())
        host = self._host(e)
        g = self.walls.get(host.id()) if host is not None and host.is_a("IfcWall") else None
        out = {}
        if m is not None and g is not None:
            d = (g["p1"] - g["p0"]) / np.linalg.norm(g["p1"] - g["p0"])
            s = (m[0][:, :2] - g["p0"]) @ d
            out["centre_xy"] = xy(g["p0"] + d * (s.min() + s.max()) / 2)
        elif m is not None:
            lo, hi = m[0].min(axis=0), m[0].max(axis=0)
            out["centre_xy"] = xy((lo[:2] + hi[:2]) / 2)
        w, h = getattr(e, "OverallWidth", None), getattr(e, "OverallHeight", None)
        out["width"] = R4(w * sc) if w else None
        out["height"] = R4(h * sc) if h else None
        z0 = self._zr(e)[0]
        out["sill"] = R4(z0 - g["z0"]) if z0 is not None and g is not None and g["z0"] is not None else None
        return out

    def _space(self, e):
        m = self.meshes.get(e.id())
        if e.GlobalId in self.space_polygons:
            poly = Polygon(self.space_polygons[e.GlobalId]).buffer(0)
        else:
            poly = Polygon()
            if m is not None:
                z0, z1 = self._zr(e)
                poly = section_polygon(m, z0 + min(self.cut, 0.5 * (z1 - z0)) + 1.37e-4)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: (p.area, p.wkt))
        out = {"object_type": self.roles.get(e.GlobalId, "OTHER")}
        if not poly.is_empty:
            poly = orient(poly.simplify(1e-4, preserve_topology=True), sign=1.0)
            out["polygon_xy"] = ring_xy(poly.exterior.coords)
            if poly.interiors:
                out["holes_xy"] = sorted(ring_xy(r.coords) for r in poly.interiors)
            out["centroid_xy"] = xy(poly.centroid.coords[0])
            out["net_floor_area_m2"] = R4(poly.area)
        out["bbox"] = self._bbox(e)
        return out

    def _virtual(self, e):
        """trace of the element's vertical virtual space-boundary planes (IfcRelSpaceBoundary.ConnectionGeometry;"""
        sc, best, flat = self.sc, None, None
        for b in e.ProvidesBoundaries or []:
            cg = b.ConnectionGeometry
            surf = getattr(cg, "SurfaceOnRelatingElement", None) if cg is not None else None
            if surf is None or not surf.is_a("IfcCurveBoundedPlane") or b.RelatingSpace is None:
                continue
            pos = upl.get_axis2placement(surf.BasisSurface.Position).copy()
            pos[:3, 3] *= sc
            wp = world_matrix(b.RelatingSpace, sc) @ pos
            ob = surf.OuterBoundary
            if abs(wp[2, 2]) > 0.5:                       # horizontal plane (shaft / opening in a floor)
                pts = curve_points(ob, sc)
                if len(pts) >= 3:
                    poly = Polygon([tuple((wp @ np.array((x, y, 0.0, 1.0)))[:2]) for x, y in pts]).buffer(0)
                    z = float((wp @ np.array((0.0, 0.0, 0.0, 1.0)))[2])
                    if not poly.is_empty and (flat is None or poly.area > flat[0].area + 1e-9):
                        flat = (orient(poly, sign=1.0), z)
                continue
            pts2 = curve_points(ob, sc)
            if len(pts2) < 3:
                continue
            p3 = np.array([wp @ np.array((x, y, 0.0, 1.0)) for x, y in pts2])[:, :3]
            q = p3[:, :2]
            i, j = max(((i, j) for i in range(len(q)) for j in range(i + 1, len(q))),
                       key=lambda ij: float(np.linalg.norm(q[ij[0]] - q[ij[1]])))
            a, c = sorted((tuple(np.round(q[i], 6)), tuple(np.round(q[j], 6))))
            cand = (float(np.linalg.norm(np.subtract(a, c))), a, c, float(p3[:, 2].min()), float(p3[:, 2].max()))
            if best is None or cand[0] > best[0] + 1e-6:
                best = cand
        if best is None and flat is not None:
            poly, z = flat
            lo, hi = poly.bounds[:2], poly.bounds[2:]
            return {"polygon_xy": ring_xy(poly.exterior.coords), "z": R4(z),
                    "bbox": P._bbox((lo[0], lo[1], z), (hi[0], hi[1], z))}
        if best is None:
            return {"bbox": None}
        _, a, c, z0, z1 = best
        return {"segment_xy": [xy(a), xy(c)],
                "bbox": P._bbox((min(a[0], c[0]), min(a[1], c[1]), z0), (max(a[0], c[0]), max(a[1], c[1]), z1))}


class _RelationReader(P.QueryEngine):
    """primitives.QueryEngine._relations (procedural form: native relations, alias space) without loading a scene"""

    def __init__(self, aliases):  # noqa: D107  (no super().__init__: only _ref / _relations are used)
        self.kind, self.aliases = "procedural", aliases

    def relations(self, ent):
        return self._relations(ent)


_CACHE, _LOCK = {}, threading.Lock()


def load_model(ifc_path, aliases, space_roles=None, space_polygons=None, issues=None, cut=CUT):
    """one RealModel per (file sha256, inputs) per process: every episode engine of a shard shares it"""
    key = (sha_file(ifc_path), json.dumps([sorted(aliases.items()), sorted((space_roles or {}).items()),
                                           sorted((space_polygons or {}).items()), issues, cut], default=str))
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = RealModel(ifc_path, aliases, space_roles, space_polygons, issues, cut)
        return _CACHE[key]


def clear_cache():
    with _LOCK:
        _CACHE.clear()


# ----------------------------------------------------------------------------- the per-episode engine
class RealQueryEngine(P.QueryEngine):
    """primitives.QueryEngine's tool surface over a RealModel (records / relations precomputed, shared)"""

    def __init__(self, model, cond="REL-Query", batched_rel=True):  # noqa: D107  (no file is opened here)
        if cond not in P.CONDS:
            raise ValueError(cond)
        self.model, self.cond, self.batched_rel = model, cond, batched_rel
        self.kind, self.aliases, self.guid_of = "procedural", model.aliases, model.guid_of
        self.elements, self._records = model.elements, model.records
        self.storeys, self.issues, self.checks_evaluated = model.storeys, model.issues, model.checks_evaluated
        self.paths, self.files, self.geometry_seconds = [model.path], [model.f], 0.0
        self._order = sorted(self.elements, key=lambda i: (self.elements[i]["ifc_class"], i))

    def record(self, i):
        return self._records[i]

    def _relations(self, ent):
        return self.model.relations[self.aliases[ent.GlobalId]]


# ----------------------------------------------------------------------------- scoring: field witness


def schema_problems(rec):
    """record-level schema check (tests, verify)"""
    want = {"IfcWall": {"axis_start", "axis_end", "normal_xy", "thickness", "height", "is_external"},
            "IfcDoor": {"centre_xy", "width", "height", "sill"}, "IfcWindow": {"centre_xy", "width", "height", "sill"},
            "IfcSpace": {"object_type", "polygon_xy", "centroid_xy", "net_floor_area_m2"},
            "IfcVirtualElement": {"segment_xy"} if "segment_xy" in rec else {"polygon_xy", "z"}}[rec["ifc_class"]] \
        | {"id", "ifc_class", "storey", "bbox"}
    keys = set(rec)
    bad = [f"missing {k}" for k in sorted(want - keys)]
    bad += [f"unexpected {k}" for k in sorted(keys - want - {"holes_xy"})]
    bad += [f"relation field {k}" for k in keys if k in P.RELATION_KEYS]

    def nums(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                yield from nums(y)
        elif isinstance(x, dict):
            for y in x.values():
                yield from nums(y)
        elif isinstance(x, float):
            yield x
    bad += [f"not 4-decimal: {v}" for v in nums({k: v for k, v in rec.items()}) if round(v, 4) != v or not math.isfinite(v)]
    if rec.get("normal_xy") and abs(math.hypot(*rec["normal_xy"]) - 1) > 2e-4:
        bad.append("normal_xy not unit")
    if rec["ifc_class"] == "IfcSpace" and rec.get("object_type") not in ROLES:
        bad.append(f"object_type {rec.get('object_type')}")
    return bad


def counts(model):
    return dict(sorted(Counter(e["ifc_class"] for e in model.elements.values()).items()))


def full_dump(engine):
    """every page of every primitive over the whole model: [(tool, args, output)] (determinism, leakage, golden)"""
    out = [("get_building_summary", {}, engine.call("get_building_summary"))]
    off = 0
    while off is not None:
        s = engine.call("list_elements", {"offset": off})
        out.append(("list_elements", {"offset": off}, s))
        off = json.loads(s)["nextOffset"]
    ids = list(engine._order)
    for k in range(0, len(ids), P.GET_MAX):
        a = {"element_ids": ids[k:k + P.GET_MAX]}
        out.append(("get_elements", a, engine.call("get_elements", a)))
        off = 0
        while off is not None and engine.cond == "REL-Query":
            ar = dict(a, offset=off)
            s = engine.call("get_related_elements", ar)
            out.append(("get_related_elements", ar, s))
            off = json.loads(s)["nextOffset"]
    return out


def golden_outputs(engine, calls):
    """{name: sha256 of the output} for named fixed calls plus the full dump split by primitive"""
    g = {name: hashlib.sha256(engine.call(tool, json.loads(json.dumps(args))).encode("utf-8")).hexdigest()
         for name, tool, args in calls}
    by = {}
    for tool, _, s in full_dump(engine):
        by.setdefault(tool, []).append(s)
    g.update({f"full:{tool}": hashlib.sha256("\n".join(v).encode("utf-8")).hexdigest() for tool, v in sorted(by.items())})
    return g
