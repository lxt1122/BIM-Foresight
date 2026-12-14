"""Regenerate MR48 buildings with IfcOpenShell's own wall engine instead of the kernel's regeneration (no model call).

Pipeline on an in-memory copy of a kernel building:
  augment(f)      one-layer IfcMaterialLayerSet per wall (thickness = Qto Width) used through an
                  IfcMaterialLayerSetUsage with OffsetFromReferenceLine = -t/2 (layers centred on the existing axis,
                  which keeps the buildings' centreline convention), plus a Plan/Axis/GRAPH_VIEW polyline (0,0)-(L,0).
  regen_walls()   ifcopenshell.api.geometry.regenerate_wall_representation (IFC standard-wall joins).
  move(f, action) ifcopenshell.api.geometry.edit_object_placement on the wall (hosted openings follow:
                  should_transform_children=True), then regenerate it and every wall joined to it.
  writeback(f)    the fields the unchanged checker reads: wall placement start + Qto Length from the regenerated
                  axis (default) or body (sensitivity), and room extents re-derived from the bounding walls' interior
                  layer faces (room boundary at the wall finish) -> Pilot_SpaceExtents + NetFloorArea. IfcOpenShell
                  does not update spaces, so this step stands in for it.
Nothing is written to disk; callers open copies."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import ifcopenshell
import ifcopenshell.api.context
import ifcopenshell.api.geometry
import ifcopenshell.api.material
import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl
import ifcopenshell.util.representation as urep

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bimforesight import common as T  # noqa: E402,F401
from bimforesight.kernel import model as bk  # noqa: E402
from bimforesight.kernel import rules as c2  # noqa: E402
from bimforesight.kernel import truth as tv  # noqa: E402


# ----------------------------------------------------------------------------- setup
def axis_context(f):
    ctx = urep.get_context(f, "Plan", "Axis", "GRAPH_VIEW")
    if ctx is None:
        plan = urep.get_context(f, "Plan") or ifcopenshell.api.context.add_context(f, context_type="Plan")
        ctx = ifcopenshell.api.context.add_context(f, context_type="Plan", context_identifier="Axis",
                                                   target_view="GRAPH_VIEW", parent=plan)
    return ctx


def augment(f, priorities=None):
    """add the standard-wall prerequisites; priorities: {wall guid: layer Priority} (default 0)"""
    ctx = axis_context(f)
    mat = ifcopenshell.api.material.add_material(f, name="Wall material")
    for w in f.by_type("IfcWall"):
        g = bk.wall_geom(w)
        ls = ifcopenshell.api.material.add_material_set(f, name=f"LS-{w.Name}", set_type="IfcMaterialLayerSet")
        layer = ifcopenshell.api.material.add_layer(f, layer_set=ls, material=mat)
        ifcopenshell.api.material.edit_layer(f, layer=layer, attributes={
            "LayerThickness": g["t"], "Priority": (priorities or {}).get(w.GlobalId, 0)})
        ifcopenshell.api.material.assign_material(f, products=[w], type="IfcMaterialLayerSetUsage", material=ls)
        uel.get_material(w).OffsetFromReferenceLine = -g["t"] / 2
        rep = ifcopenshell.api.geometry.add_axis_representation(f, context=ctx, axis=((0.0, 0.0), (g["end"] - g["start"],
                                                                                                   0.0)))
        ifcopenshell.api.geometry.assign_representation(f, product=w, representation=rep)


def joined(w):
    out = [r.RelatedElement for r in w.ConnectedTo if r.is_a("IfcRelConnectsPathElements")]
    return out + [r.RelatingElement for r in w.ConnectedFrom if r.is_a("IfcRelConnectsPathElements")]


def regen_walls(f, walls):
    for w in walls:
        if ifcopenshell.api.geometry.regenerate_wall_representation(f, w) is None:
            raise RuntimeError(f"{w.Name}: regenerate_wall_representation returned None (no layer set)")


def move(f, action, children=True):
    """fixed move_element op on a wall: translate perpendicular to the wall axis (the kernel drops the along-axis part)"""
    w = f.by_guid(action["guid"])
    g = bk.wall_geom(w)
    d = (0.0, float(action.get("dy") or 0)) if g["orient"] == "x" else (float(action.get("dx") or 0), 0.0)
    m = upl.get_local_placement(w.ObjectPlacement)
    m[0, 3] += d[0]
    m[1, 3] += d[1]
    ifcopenshell.api.geometry.edit_object_placement(f, product=w, matrix=m, should_transform_children=children)
    regen_walls(f, [w, *joined(w)])
    return w


# ----------------------------------------------------------------------------- geometry readers (world, metres)
def to_world(w, pts):
    m = upl.get_local_placement(w.ObjectPlacement)
    return [tuple((m @ np.array((p[0], p[1], 0.0, 1.0)))[:2]) for p in pts]


def axis_ends(w):
    """world end points of the regenerated Axis polyline"""
    return to_world(w, ifcopenshell.util.representation.get_reference_line(w))


def body_xrange(w):
    """(min, max) of the body footprint along the wall's local x, from the extruded profile(s)"""
    xs = []
    rep = urep.get_representation(w, "Model", "Body", "MODEL_VIEW")
    for item in urep.resolve_representation(rep).Items:
        while item.is_a("IfcBooleanResult"):
            item = item.FirstOperand
        pos = upl.get_axis2placement(item.Position) if item.Position else np.eye(4)
        profiles = item.SweptArea.Profiles if item.SweptArea.is_a("IfcCompositeProfileDef") else [item.SweptArea]
        for pr in profiles:
            c = pr.OuterCurve
            pts = c.Points.CoordList if c.is_a("IfcIndexedPolyCurve") else [p.Coordinates for p in c.Points]
            xs += [(pos @ np.array((p[0], p[1], 0.0, 1.0)))[0] for p in pts]
    return min(xs), max(xs)


def layer_faces(w):
    """world coordinate (across the wall axis) of the two outer layer faces: MlsBase and MlsBase + total thickness"""
    u = uel.get_material(w)
    t = sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers)
    s = 1.0 if u.DirectionSense == "POSITIVE" else -1.0
    o = u.OffsetFromReferenceLine
    pts = to_world(w, [(0.0, o), (0.0, o + s * t)])
    k = 1 if bk.wall_geom(w)["orient"] == "x" else 0
    return sorted(p[k] for p in pts)


# ----------------------------------------------------------------------------- writeback for the unchanged checker
def writeback(f, source="axis"):
    """wall start / length from the regenerated axis (or body); rooms from interior layer faces"""
    for w in f.by_type("IfcWall"):
        g = bk.wall_geom(w)
        k = 0 if g["orient"] == "x" else 1
        if source == "axis":
            a, b = sorted(p[k] for p in axis_ends(w))
        else:
            lo, hi = body_xrange(w)
            a, b = sorted(p[k] for p in to_world(w, [(lo, 0.0), (hi, 0.0)]))
        shift = g["start"] - a                      # keep hosted openings fixed in world (as the kernel's regeneration does)
        bk.set_loc(w, **({"x": a} if k == 0 else {"y": a}))
        if abs(shift) > 1e-12:
            for op, _ in bk.wall_openings(w):
                c = bk.get_loc(op)
                bk.set_loc(op, x=c[0] + shift)
        bk.edit_props(f, w, "Qto_WallBaseQuantities", {"Length": b - a})
    rooms = {}
    for sp in f.by_type("IfcSpace"):
        b = bk.space_boundaries(sp)
        if set(b) != {"W", "E", "S", "N"}:
            continue
        face = {side: layer_faces(f.by_guid(g)) for side, g in b.items()}
        ext = dict(XMin=face["W"][1], XMax=face["E"][0], YMin=face["S"][1], YMax=face["N"][0])
        area = max(0.0, ext["XMax"] - ext["XMin"]) * max(0.0, ext["YMax"] - ext["YMin"])
        bk.edit_props(f, sp, "Pilot_SpaceExtents", {k: round(v, 9) for k, v in ext.items()})
        bk.edit_props(f, sp, "Qto_SpaceBaseQuantities", {"NetFloorArea": area})
        rooms[sp.GlobalId] = dict(ext, area=area)
    return rooms


def engine_state(path, action=None, source="axis", priorities=None, children=True):
    """-> (file, checks) of the engine pipeline on an in-memory copy of `path`, before (action None) or after"""
    f = ifcopenshell.open(str(path))
    augment(f, priorities)
    regen_walls(f, f.by_type("IfcWall"))
    if action is not None:
        move(f, action, children)
    writeback(f, source)
    return f, c2.run_checks(f)


def margin(res):
    """smallest distance of a check's deciding criteria from their thresholds (benchmark.mr48_items.margin on one result)"""
    return min(abs(c2.signed_slack(c)) for c in res["criteria_raw"].values() if c.get("deciding", True))
