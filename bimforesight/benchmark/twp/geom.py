"""Geometry helpers for the real IFC models (tessellation, sections, placements)."""
from __future__ import annotations

import multiprocessing
from pathlib import Path

import numpy as np

from bimforesight import common as T
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

import ifcopenshell
import ifcopenshell.api.context
import ifcopenshell.geom
import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl
import ifcopenshell.util.representation as urep
import ifcopenshell.util.unit as uunit

HERE = Path(__file__).resolve().parent
OUT = T.ROOT / "models" / "tuwien" / "out"
ROOT = T.ROOT
MODELS = T.ROOT / "models"                 # downloaded IFCs (scripts/download_models.py; not in git)
DELIVERED = MODELS / "tuwien" / "RealWorldTestModel-EscapeRouteAnalysis-ZDB-v2.ifc"
PREPARED = MODELS / "tuwien" / "prepared" / "tuwien_prepared.ifc"
RECORD = T.DATA / "twp" / "preparation" / "tuwien_prepared.json"

# Bonsai BOUNDING_CLASSES (IfcWall, IfcColumn, IfcMember, IfcVirtualElement, IfcPlate) + IfcCurtainWall
BOUNDING = ("IfcWall", "IfcColumn", "IfcMember", "IfcVirtualElement", "IfcPlate", "IfcCurtainWall")
CUT = 1.0          # room cut height above the space's base (m)
EXTEND = 0.05      # Bonsai: section segments extended by 0.05 m at both ends


def scale(f):
    return uunit.calculate_unit_scale(f)


def axis_context(f):
    ctx = urep.get_context(f, "Plan", "Axis", "GRAPH_VIEW")
    if ctx is None:
        plan = urep.get_context(f, "Plan") or ifcopenshell.api.context.add_context(f, context_type="Plan")
        ctx = ifcopenshell.api.context.add_context(f, context_type="Plan", context_identifier="Axis",
                                                   target_view="GRAPH_VIEW", parent=plan)
    return ctx


def wall_parts(f):
    """{wall id: [IfcBuildingElementPart]} (Archicad composite walls carry their geometry on the parts)"""
    out = {}
    for p in f.by_type("IfcBuildingElementPart"):
        a = uel.get_aggregate(p)
        if a is not None and a.is_a("IfcWall"):
            out.setdefault(a.id(), []).append(p)
    return out


def bounding_elements(f):
    """bounding-class elements + IfcBuildingElementPart children of them -> (elements, {part id: parent id})"""
    els = {e.id(): e for cls in BOUNDING for e in f.by_type(cls)}
    parent = {}
    for p in f.by_type("IfcBuildingElementPart"):
        a = uel.get_aggregate(p)
        if a is not None and a.id() in els:
            els[p.id()] = p
            parent[p.id()] = a.id()
    return list(els.values()), parent


# ----------------------------------------------------------------------------- tessellation and sections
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


def tessellate_one(el):
    sh = ifcopenshell.geom.create_shape(geom_settings(), el)
    g = sh.geometry
    return np.asarray(g.verts, dtype=float).reshape(-1, 3), np.asarray(g.faces, dtype=np.int64).reshape(-1, 3)


def slice_mesh(mesh, z):
    """horizontal section segments [(p, q), ...] (2-D) of a triangle mesh at height z"""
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
    """straight section edges of one element, merged collinear pieces, each extended by `extend` at both ends"""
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
    """closed cross-section area of one element at z, even-odd: polygonize returns every face, holes included; a
    face lying inside an odd number of other faces' interior rings is a hole and is dropped (an island inside a
    hole lies inside two and is kept)"""
    segs = slice_mesh(mesh, z)
    if not segs:
        return Polygon()
    faces = list(polygonize(unary_union(MultiLineString([LineString(s) for s in segs]))))
    holes = [Polygon(r) for f in faces for r in f.interiors]
    keep = [f for f in faces if sum(h.contains(f.representative_point()) for h in holes) % 2 == 0]
    return unary_union(keep) if keep else Polygon()


# ----------------------------------------------------------------------------- IFC readers
def world_matrix(el, sc):
    m = upl.get_local_placement(el.ObjectPlacement).copy()
    m[:3, 3] *= sc
    return m


def axis_local(w):
    """end points (project units, wall-local) of the wall's Axis polyline in any context, or None"""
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


def axis_world(w, sc):
    """world 2-D end points (m) of the wall's Axis polyline"""
    ab = axis_local(w)
    if ab is None:
        return None
    m = world_matrix(w, sc)
    return [tuple((m @ np.array((p[0] * sc, p[1] * sc, 0.0, 1.0)))[:2]) for p in ab]


def layer_usage(w):
    m = uel.get_material(w)
    return m if m is not None and m.is_a("IfcMaterialLayerSetUsage") else None


def centre_offset(w, sc):
    """wall centre line offset (m) from the reference line, from the layer set usage"""
    u = layer_usage(w)
    t = sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers)
    return (u.OffsetFromReferenceLine + (1 if u.DirectionSense == "POSITIVE" else -1) * t / 2) * sc, t * sc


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
            for c in (it.Elements if it.is_a("IfcGeometricCurveSet") else [it]):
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
    for name, d in uel.get_psets(sp).items():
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


def virtual_boundaries(f, sc):
    """Vertical IfcVirtualElement space-boundary planes -> [(z0, z1, pts3)].
    Archicad exports IfcVirtualElement without a 3D Body mesh; its authored partition lives on
    IfcRelSpaceBoundary.ConnectionGeometry (PhysicalOrVirtualBoundary == 'VIRTUAL')."""
    out, seen = [], set()
    for b in f.by_type("IfcRelSpaceBoundary"):
        if b.PhysicalOrVirtualBoundary != "VIRTUAL" or b.ConnectionGeometry is None:
            continue
        rel = b.RelatedBuildingElement
        if rel is None or not rel.is_a("IfcVirtualElement") or b.RelatingSpace is None:
            continue
        surf = b.ConnectionGeometry.SurfaceOnRelatingElement
        if surf is None or not surf.is_a("IfcCurveBoundedPlane"):
            continue
        pos = upl.get_axis2placement(surf.BasisSurface.Position).copy()
        pos[:3, 3] *= sc
        wp = world_matrix(b.RelatingSpace, sc) @ pos
        if abs(wp[2, 2]) > 0.5:                               # skip horizontal (floor/ceiling) planes
            continue
        ob = surf.OuterBoundary
        pts2 = []
        if ob.is_a("IfcPolyline"):
            pts2 = [(p.Coordinates[0] * sc, p.Coordinates[1] * sc) for p in ob.Points]
        elif ob.is_a("IfcIndexedPolyCurve"):
            pts2 = [(p[0] * sc, p[1] * sc) for p in ob.Points.CoordList]
        elif ob.is_a("IfcCompositeCurve"):
            for seg in ob.Segments:
                if seg.ParentCurve.is_a("IfcPolyline"):
                    pts2.extend((p.Coordinates[0] * sc, p.Coordinates[1] * sc) for p in seg.ParentCurve.Points)
        if len(pts2) < 3:
            continue
        pts3 = [wp @ np.array((x, y, 0.0, 1.0)) for x, y in pts2]
        zs = [p[2] for p in pts3]
        z0, z1 = float(min(zs)), float(max(zs))
        if z1 - z0 < 0.05:
            continue
        key = (round(z0, 2), round(z1, 2), tuple(sorted({(round(float(p[0]), 2), round(float(p[1]), 2)) for p in pts3})))
        if key not in seen:
            seen.add(key)
            out.append((z0, z1, pts3))
    return out


def virtual_lines_at(vbounds, z, extend=EXTEND):
    """Horizontal cut segments at height z of vertical IfcVirtualElement boundaries, extended by `extend`."""
    out = []
    for z0, z1, pts3 in vbounds:
        if not z0 < z < z1:
            continue
        hits = [p1[:2] + (z - p1[2]) / (p2[2] - p1[2]) * (p2[:2] - p1[:2])
                for p1, p2 in zip(pts3, pts3[1:] + pts3[:1]) if (p1[2] - z) * (p2[2] - z) < 0]
        if len(hits) >= 2:
            L, p, q = max(((float(np.linalg.norm(a - b)), a, b) for i, a in enumerate(hits) for b in hits[i + 1:]),
                          key=lambda x: x[0])
            if L > 0.01:
                u = (q - p) / L * extend
                out.append(LineString([p - u, q + u]))
    return out
