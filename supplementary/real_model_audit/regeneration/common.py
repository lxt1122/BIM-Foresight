"""Shared helpers of the real-model regeneration audit (read-only models, in-memory copies, no model call).

Models are opened with ifcopenshell.open and never written. Paths (environment variables):
  AUDIT_MODELS  folder with the third-party models in the layout of ../models.json (default: <repo>/models)
  AUDIT_OUT     result folder (default: <system temp>/bimforesight_audit/out)
  AUDIT_CACHE   tessellation cache, pickled meshes (default: <system temp>/bimforesight_audit/cache)
Geometry from the ifcopenshell.geom iterator is in metres, world coordinates; placements read with
ifcopenshell.util.placement are in project units (multiply by `scale`).
"""
from __future__ import annotations

import multiprocessing
import os
import pickle
import tempfile
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union

import ifcopenshell
import ifcopenshell.geom
import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl
import ifcopenshell.util.representation as urep
import ifcopenshell.util.unit as uunit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_TMP = Path(tempfile.gettempdir()) / "bimforesight_audit"
OUT = Path(os.environ.get("AUDIT_OUT", _TMP / "out"))
CACHE = Path(os.environ.get("AUDIT_CACHE", _TMP / "cache"))
_M = Path(os.environ.get("AUDIT_MODELS", ROOT / "models"))
MODELS = {
    "rwth": _M / "rwth" / "FM_ARC_DigitalHub_with_SB_v1.ifc",
    "dcr": _M / "dcr" / "NVW_DCR-LOD300_Arch.ifc",
    "tuwien": _M / "tuwien" / "RealWorldTestModel-EscapeRouteAnalysis-ZDB-v2.ifc",
    "schep": _M / "schependomlaan" / "IFC Schependomlaan.ifc",
}
LABEL = {"rwth": "RWTH DigitalHub (SB v1)", "dcr": "DCR LOD300 Arch", "tuwien": "TU Wien escape-route",
         "schep": "Schependomlaan"}

# Bonsai BOUNDING_CLASSES (IfcWall, IfcColumn, IfcMember, IfcVirtualElement, IfcPlate) + IfcCurtainWall
# (its plates/members are decomposed parts; some exporters put the geometry on the curtain wall itself)
BOUNDING = ("IfcWall", "IfcColumn", "IfcMember", "IfcVirtualElement", "IfcPlate", "IfcCurtainWall")
CUT = 1.0          # cut height above the space's base (m)
EXTEND = 0.05      # Bonsai: segments extended by 0.05 m


def bounding_elements(f):
    """bounding-class elements + IfcBuildingElementPart children of them (Archicad composite walls carry their
    geometry only on the parts) -> (elements, {part id: parent id})"""
    els = {e.id(): e for cls in BOUNDING for e in f.by_type(cls)}
    parent = {}
    for p in f.by_type("IfcBuildingElementPart"):
        a = uel.get_aggregate(p)
        if a is not None and a.id() in els:
            els[p.id()] = p
            parent[p.id()] = a.id()
    return list(els.values()), parent


def open_model(key):
    t0 = time.time()
    f = ifcopenshell.open(str(MODELS[key]))
    return f, time.time() - t0


def scale(f):
    return uunit.calculate_unit_scale(f)


def dump(obj, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / name, "wb") as fh:
        pickle.dump(obj, fh)


def load(name):
    p = CACHE / name
    if p.exists():
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


# ----------------------------------------------------------------------------- tessellation
def geom_settings():
    s = ifcopenshell.geom.settings()
    s.set("use-world-coords", True)
    s.set("disable-opening-subtractions", True)
    return s


def tessellate(f, elements, threads=None):
    """{step id: (verts (n,3) m, faces (m,3))} for the given elements (Body context)"""
    out = {}
    if not elements:
        return out
    it = ifcopenshell.geom.iterator(geom_settings(), f, threads or max(1, multiprocessing.cpu_count() - 2),
                                    include=list(elements))
    if it.initialize():
        while True:
            sh = it.get()
            g = sh.geometry
            v = np.asarray(g.verts, dtype=float).reshape(-1, 3)
            fa = np.asarray(g.faces, dtype=np.int64).reshape(-1, 3)
            if len(fa):
                out[sh.id] = (v, fa)
            if not it.next():
                break
    return out


def tessellate_one(f, el):
    """single element (used after regeneration on a modified in-memory file)"""
    sh = ifcopenshell.geom.create_shape(geom_settings(), el)
    g = sh.geometry
    return np.asarray(g.verts, dtype=float).reshape(-1, 3), np.asarray(g.faces, dtype=np.int64).reshape(-1, 3)


def slice_mesh(mesh, z):
    """horizontal section segments [(p, q), ...] (2-D, metres) of a triangle mesh at height z"""
    v, fa = mesh
    tri = v[fa]                                   # (m,3,3)
    d = tri[:, :, 2] - z
    s = np.sign(d)
    s[s == 0] = 1                                 # vertex on plane counts as above (z is jittered anyway)
    cross = ~((s[:, 0] == s[:, 1]) & (s[:, 1] == s[:, 2]))
    segs = []
    for t, dd, ss in zip(tri[cross], d[cross], s[cross]):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if ss[i] != ss[j]:
                if dd[i] > dd[j]:                 # canonical edge direction: shared edges give identical points
                    i, j = j, i
                a = dd[i] / (dd[i] - dd[j])
                p = t[i] + a * (t[j] - t[i])
                pts.append((round(p[0], 6), round(p[1], 6)))
        if len(pts) == 2 and (abs(pts[0][0] - pts[1][0]) + abs(pts[0][1] - pts[1][1])) > 1e-9:
            segs.append(tuple(pts))
    return segs


def zrange(mesh):
    z = mesh[0][:, 2]
    return float(z.min()), float(z.max())


def section_lines(mesh, z, extend=EXTEND):
    """straight section edges of one element, each extended by `extend` at both ends (Bonsai extends every
    section segment by 0.05 m, which bridges small gaps at junctions). Collinear triangle pieces are merged
    first (line_merge + simplify) so an edge is extended at its true ends, not at every mesh seam."""
    segs = slice_mesh(mesh, z)
    if not segs:
        return []
    merged = shapely.line_merge(unary_union(MultiLineString([LineString(s) for s in segs])))
    out = []
    for ln in (list(merged.geoms) if hasattr(merged, "geoms") else [merged]):
        c = np.asarray(ln.simplify(1e-4).coords)
        for p, q in zip(c[:-1], c[1:]):
            u = q - p
            n = np.linalg.norm(u)
            if n < 1e-9:
                continue
            u = u / n * extend
            out.append(LineString([p - u, q + u]))
    return out


def section_polygon(mesh, z):
    """closed cross-section area of one element at z (polygonized, no extension)"""
    segs = slice_mesh(mesh, z)
    if not segs:
        return Polygon()
    lines = unary_union(MultiLineString([LineString(s) for s in segs]))
    polys = list(polygonize(lines))
    if not polys:
        return Polygon()
    # even-odd: polygonize returns faces including holes as separate faces; symmetric-difference them
    acc = Polygon()
    for p in sorted(polys, key=lambda p: -p.area):
        acc = acc.symmetric_difference(p)
    return acc



# ----------------------------------------------------------------------------- IFC readers
def world_matrix(el, sc):
    m = upl.get_local_placement(el.ObjectPlacement).copy()
    m[:3, 3] *= sc
    return m


def axis_world(w, sc):
    """world 2-D end points (m) of the wall's Axis polyline in any context (first two points / end points)"""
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
    if len(pts) < 2:
        return None
    m = world_matrix(w, sc)
    a, b = pts[0], pts[-1]
    return [tuple((m @ np.array((p[0] * sc, p[1] * sc, 0.0, 1.0)))[:2]) for p in (a, b)]


def layer_usage(w):
    m = uel.get_material(w)
    return m if m is not None and m.is_a("IfcMaterialLayerSetUsage") else None


def storey_of(el):
    s = uel.get_container(el) or uel.get_aggregate(el)
    while s is not None and not s.is_a("IfcBuildingStorey"):
        s = uel.get_aggregate(s)
    return s


def space_footprint(sp, sc, mesh=None):
    """(polygon in world m, base z m, source) from the space body mesh, else its FootPrint curve"""
    if mesh is not None:
        z0, z1 = zrange(mesh)
        zc = z0 + min(CUT, 0.5 * (z1 - z0))
        poly = section_polygon(mesh, zc + 1.37e-4)
        if not poly.is_empty:
            return poly, z0, "body"
    rep = next((r for r in (sp.Representation.Representations if sp.Representation else [])
                if r.RepresentationIdentifier in ("FootPrint", "Footprint")), None)
    if rep is not None:
        m = world_matrix(sp, sc)
        polys = []
        for it in urep.resolve_representation(rep).Items:
            curves = it.Elements if it.is_a("IfcGeometricCurveSet") else [it]
            for c in curves:
                if c.is_a("IfcPolyline"):
                    pts = [p.Coordinates for p in c.Points]
                elif c.is_a("IfcIndexedPolyCurve"):
                    pts = list(c.Points.CoordList)
                else:
                    continue
                w = [tuple((m @ np.array((p[0] * sc, p[1] * sc, 0.0, 1.0)))[:2]) for p in pts]
                if len(w) >= 3:
                    polys.append(Polygon(w).buffer(0))
        if polys:
            return unary_union(polys), float(m[2, 3]), "footprint"
    return None, None, None


def qto_area(sp):
    ps = uel.get_psets(sp)
    for name, d in ps.items():
        if "Quantit" in name or name.startswith("Qto_"):
            for k in ("NetFloorArea", "GrossFloorArea", "NetArea", "GrossArea", "Area"):
                if k in d and isinstance(d[k], (int, float)):
                    return float(d[k]), f"{name}.{k}"
    return None, None


def rect_share(poly):
    if poly is None or poly.is_empty:
        return None
    r = poly.minimum_rotated_rectangle
    return poly.area / r.area if r.area else None


def n_vertices(poly):
    if poly is None or poly.is_empty:
        return None
    g = max(poly.geoms, key=lambda p: p.area) if hasattr(poly, "geoms") else poly
    return len(shapely.simplify(g, 0.005).exterior.coords) - 1
