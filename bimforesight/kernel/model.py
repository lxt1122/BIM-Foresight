"""IFC kernel of the MR48 buildings: scene construction, regeneration, typed edit ops, snapshot + diff.

All geometry is axis-aligned. Walls are IfcWall with an IfcLocalPlacement at the wall START point
(world == storey frame, storey at origin) and RefDirection along the wall axis. Authoritative wall
dimensions live in Qto_WallBaseQuantities (Length = centreline length, Width = thickness, Height).
Openings: IfcOpeningElement placed RELATIVE to the host wall placement (local x = offset from wall
start, local z = sill), voiding the wall (IfcRelVoidsElement) and filled by an IfcDoor / IfcWindow
(IfcRelFillsElement) placed relative to the opening. Hence moving a wall perpendicular to its axis
moves hosted doors/windows in world coordinates -> a *derived* change.
Walls are joined with IfcRelConnectsPathElements; `regen()` re-solves wall endpoints from joins (like
Revit wall joins) and recomputes IfcSpace extents / NetFloorArea from IfcRelSpaceBoundary walls.
"""
from __future__ import annotations

import ifcopenshell
import ifcopenshell.api.aggregate
import ifcopenshell.api.context
import ifcopenshell.api.project
import ifcopenshell.api.pset
import ifcopenshell.api.root
import ifcopenshell.api.spatial
import ifcopenshell.api.unit
import ifcopenshell.guid
import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl

ND = 6  # rounding for snapshot comparison


# ----------------------------------------------------------------------------- low-level helpers
def _pt(f, xyz):
    return f.createIfcCartesianPoint(tuple(float(v) for v in xyz))


def _dir(f, xyz):
    return f.createIfcDirection(tuple(float(v) for v in xyz))


def mk_place(f, rel, x, y, z, xdir=(1.0, 0.0, 0.0)):
    ax = f.createIfcAxis2Placement3D(_pt(f, (x, y, z)), _dir(f, (0, 0, 1)), _dir(f, xdir))
    return f.createIfcLocalPlacement(rel, ax)


def get_loc(el):
    return [float(v) for v in el.ObjectPlacement.RelativePlacement.Location.Coordinates]


def set_loc(el, x=None, y=None, z=None):
    loc = el.ObjectPlacement.RelativePlacement.Location
    c = [float(v) for v in loc.Coordinates]
    for i, v in enumerate((x, y, z)):
        if v is not None:
            c[i] = float(v)
    loc.Coordinates = tuple(c)  # every placement owns its own IfcCartesianPoint (see mk_place)


def world_pos(el):
    m = upl.get_local_placement(el.ObjectPlacement)
    return [float(m[0, 3]), float(m[1, 3]), float(m[2, 3])], [float(m[0, 0]), float(m[1, 0]), float(m[2, 0])]


def body_ctx(f):
    for c in f.by_type("IfcGeometricRepresentationSubContext"):
        if c.ContextIdentifier == "Body":
            return c
    raise RuntimeError("no Body context")


def box_rep(f, cx, cy, xdim, ydim, zdim, z0=0.0):
    ctx = body_ctx(f)
    prof = f.createIfcRectangleProfileDef(
        "AREA", None, f.createIfcAxis2Placement2D(f.createIfcCartesianPoint((float(cx), float(cy))), None),
        max(float(xdim), 1e-3), max(float(ydim), 1e-3))
    solid = f.createIfcExtrudedAreaSolid(prof, f.createIfcAxis2Placement3D(_pt(f, (0, 0, z0)), None, None),
                                         _dir(f, (0, 0, 1)), max(float(zdim), 1e-3))
    rep = f.createIfcShapeRepresentation(ctx, "Body", "SweptSolid", [solid])
    return f.createIfcProductDefinitionShape(None, None, [rep])


def set_rep(f, el, pds):
    old = el.Representation
    el.Representation = pds
    if old is not None:
        try:
            uel.remove_deep2(f, old)
        except Exception:
            pass


def psets(el):
    return uel.get_psets(el)


def edit_props(f, el, pset_name, props):
    """Add or edit a property set / quantity set on `el`."""
    ps = psets(el).get(pset_name)
    is_qto = pset_name.startswith("Qto_")
    if ps is None:
        ent = (ifcopenshell.api.pset.add_qto(f, product=el, name=pset_name) if is_qto
               else ifcopenshell.api.pset.add_pset(f, product=el, name=pset_name))
    else:
        ent = f.by_id(ps["id"])
    if is_qto:
        ifcopenshell.api.pset.edit_qto(f, qto=ent, properties={k: float(v) for k, v in props.items()})
    else:
        ifcopenshell.api.pset.edit_pset(f, pset=ent, properties=props)


def by_guid(f, guid):
    try:
        return f.by_guid(guid)
    except Exception:
        return None


# ----------------------------------------------------------------------------- model accessors
def wall_geom(w):
    loc = get_loc(w)
    xd = w.ObjectPlacement.RelativePlacement.RefDirection.DirectionRatios
    orient = "x" if abs(xd[0]) > 0.5 else "y"
    q = psets(w).get("Qto_WallBaseQuantities", {})
    ext = bool(psets(w).get("Pset_WallCommon", {}).get("IsExternal", False))
    start = loc[0] if orient == "x" else loc[1]
    perp = loc[1] if orient == "x" else loc[0]
    L = float(q.get("Length", 0.0))
    return dict(orient=orient, perp=perp, start=start, end=start + L, t=float(q.get("Width", 0.2)),
                h=float(q.get("Height", 3.0)), ext=ext)


def wall_openings(w):
    """[(opening_element, filling_or_None)] hosted in wall w."""
    out = []
    for rel in w.HasOpenings or []:
        op = rel.RelatedOpeningElement
        fill = None
        for fr in op.HasFillings or []:
            fill = fr.RelatedBuildingElement
        out.append((op, fill))
    return out


def host_of(fill):
    """filling (door/window) -> (opening, wall)"""
    for fr in fill.FillsVoids or []:
        op = fr.RelatingOpeningElement
        for vr in op.VoidsElements or []:
            return op, vr.RelatingBuildingElement
    return None, None


def wall_ends(f):
    """guid -> {'ATSTART': other_guid|None, 'ATEND': ...}, and guid -> set(joined guids)"""
    ends = {w.GlobalId: {"ATSTART": None, "ATEND": None} for w in f.by_type("IfcWall")}
    joined = {w.GlobalId: set() for w in f.by_type("IfcWall")}
    for r in f.by_type("IfcRelConnectsPathElements"):
        a, b = r.RelatingElement, r.RelatedElement
        if a is None or b is None:
            continue
        if r.RelatingConnectionType in ("ATSTART", "ATEND"):
            ends[a.GlobalId][r.RelatingConnectionType] = b.GlobalId
        if r.RelatedConnectionType in ("ATSTART", "ATEND"):
            ends[b.GlobalId][r.RelatedConnectionType] = a.GlobalId
        joined[a.GlobalId].add(b.GlobalId)
        joined[b.GlobalId].add(a.GlobalId)
    return ends, joined


def space_boundaries(sp):
    out = {}
    for r in sp.BoundedBy or []:
        if r.RelatedBuildingElement is not None and r.RelatedBuildingElement.is_a("IfcWall"):
            out[r.Description or "?"] = r.RelatedBuildingElement.GlobalId
    return out


# ----------------------------------------------------------------------------- scene construction
class Builder:
    def __init__(self, name):
        f = ifcopenshell.api.project.create_file(version="IFC4")
        self.f = f
        proj = ifcopenshell.api.root.create_entity(f, ifc_class="IfcProject", name=name)
        units = [ifcopenshell.api.unit.add_si_unit(f, unit_type=u) for u in ("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT")]
        ifcopenshell.api.unit.assign_unit(f, units=units)
        model = ifcopenshell.api.context.add_context(f, context_type="Model")
        ifcopenshell.api.context.add_context(f, context_type="Model", context_identifier="Body",
                                             target_view="MODEL_VIEW", parent=model)
        site = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSite", name="Site")
        bldg = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuilding", name="Building")
        storey = ifcopenshell.api.root.create_entity(f, ifc_class="IfcBuildingStorey", name="Level 0")
        site.ObjectPlacement = mk_place(f, None, 0, 0, 0)
        bldg.ObjectPlacement = mk_place(f, site.ObjectPlacement, 0, 0, 0)
        storey.ObjectPlacement = mk_place(f, bldg.ObjectPlacement, 0, 0, 0)
        ifcopenshell.api.aggregate.assign_object(f, products=[site], relating_object=proj)
        ifcopenshell.api.aggregate.assign_object(f, products=[bldg], relating_object=site)
        ifcopenshell.api.aggregate.assign_object(f, products=[storey], relating_object=bldg)
        self.storey = storey

    def wall(self, name, orient, perp, start, length, t, h, external):
        f = self.f
        w = ifcopenshell.api.root.create_entity(f, ifc_class="IfcWall", name=name, predefined_type="STANDARD")
        if orient == "x":
            w.ObjectPlacement = mk_place(f, self.storey.ObjectPlacement, start, perp, 0, (1, 0, 0))
        else:
            w.ObjectPlacement = mk_place(f, self.storey.ObjectPlacement, perp, start, 0, (0, 1, 0))
        ifcopenshell.api.spatial.assign_container(f, products=[w], relating_structure=self.storey)
        edit_props(f, w, "Pset_WallCommon", {"IsExternal": bool(external), "LoadBearing": bool(external)})
        edit_props(f, w, "Qto_WallBaseQuantities", {"Length": length, "Width": t, "Height": h})
        return w

    def join(self, a, a_type, b, b_type):
        self.f.create_entity("IfcRelConnectsPathElements", GlobalId=ifcopenshell.guid.new(),
                             RelatingElement=a, RelatedElement=b, RelatingConnectionType=a_type,
                             RelatedConnectionType=b_type, RelatingPriorities=[], RelatedPriorities=[])

    def space(self, name, kind, bounds):
        f = self.f
        sp = ifcopenshell.api.root.create_entity(f, ifc_class="IfcSpace", name=name)
        sp.ObjectType = kind
        sp.LongName = name
        sp.ObjectPlacement = mk_place(f, self.storey.ObjectPlacement, 0, 0, 0)
        ifcopenshell.api.aggregate.assign_object(f, products=[sp], relating_object=self.storey)
        for side, w in bounds.items():
            f.create_entity("IfcRelSpaceBoundary", GlobalId=ifcopenshell.guid.new(), Description=side,
                            RelatingSpace=sp, RelatedBuildingElement=w, PhysicalOrVirtualBoundary="PHYSICAL",
                            InternalOrExternalBoundary="EXTERNAL" if bool(psets(w).get("Pset_WallCommon", {}).get("IsExternal")) else "INTERNAL")
        return sp


def create_opening(f, wall, kind, offset, width, height, sill, name=None):
    """Create IfcOpeningElement in `wall` at local `offset` (from wall start) + IfcDoor/IfcWindow filling."""
    storey = None
    for rel in wall.ContainedInStructure or []:
        storey = rel.RelatingStructure
    op = ifcopenshell.api.root.create_entity(f, ifc_class="IfcOpeningElement", name=f"Opening-{name or kind}")
    op.ObjectPlacement = mk_place(f, wall.ObjectPlacement, offset, 0, sill if kind == "window" else 0.0)
    f.create_entity("IfcRelVoidsElement", GlobalId=ifcopenshell.guid.new(), RelatingBuildingElement=wall,
                    RelatedOpeningElement=op)
    cls = "IfcDoor" if kind == "door" else "IfcWindow"
    fill = ifcopenshell.api.root.create_entity(f, ifc_class=cls, name=name or kind)
    fill.OverallWidth = float(width)
    fill.OverallHeight = float(height)
    fill.ObjectPlacement = mk_place(f, op.ObjectPlacement, 0, 0, 0)
    f.create_entity("IfcRelFillsElement", GlobalId=ifcopenshell.guid.new(), RelatingOpeningElement=op,
                    RelatedBuildingElement=fill)
    if storey is not None:
        ifcopenshell.api.spatial.assign_container(f, products=[fill], relating_structure=storey)
    return fill


# ----------------------------------------------------------------------------- regeneration
def regen(f):
    """Re-solve wall joins, keep hosted openings fixed in world along the wall axis when a wall's start
    point moves because of a join, recompute spaces from their bounding walls, rebuild body geometry."""
    walls = {w.GlobalId: w for w in f.by_type("IfcWall")}
    geo = {g: wall_geom(w) for g, w in walls.items()}
    ends, _ = wall_ends(f)
    for g, w in walls.items():
        gm = geo[g]
        s = geo[ends[g]["ATSTART"]]["perp"] if ends[g]["ATSTART"] in geo else gm["start"]
        e = geo[ends[g]["ATEND"]]["perp"] if ends[g]["ATEND"] in geo else gm["end"]
        shift = gm["start"] - s
        if gm["orient"] == "x":
            set_loc(w, x=s)
        else:
            set_loc(w, y=s)
        edit_props(f, w, "Qto_WallBaseQuantities", {"Length": e - s})
        if abs(shift) > 1e-12:
            for op, _fill in wall_openings(w):
                c = get_loc(op)
                set_loc(op, x=c[0] + shift)
        set_rep(f, w, box_rep(f, (e - s) / 2.0, 0.0, abs(e - s), gm["t"], gm["h"]))
        for op, fill in wall_openings(w):
            if fill is None:
                continue
            wd, ht = float(fill.OverallWidth or 0), float(fill.OverallHeight or 0)
            set_rep(f, op, box_rep(f, wd / 2.0, 0.0, wd, gm["t"] + 0.02, ht))
            set_rep(f, fill, box_rep(f, wd / 2.0, 0.0, wd, 0.05, ht))
    geo = {g: wall_geom(w) for g, w in walls.items()}
    for sp in f.by_type("IfcSpace"):
        b = space_boundaries(sp)
        try:
            xmin = geo[b["W"]]["perp"] + geo[b["W"]]["t"] / 2
            xmax = geo[b["E"]]["perp"] - geo[b["E"]]["t"] / 2
            ymin = geo[b["S"]]["perp"] + geo[b["S"]]["t"] / 2
            ymax = geo[b["N"]]["perp"] - geo[b["N"]]["t"] / 2
        except KeyError:
            continue
        area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)
        set_loc(sp, x=xmin, y=ymin, z=0.0)
        edit_props(f, sp, "Pilot_SpaceExtents", {"XMin": round(xmin, 9), "XMax": round(xmax, 9),
                                                 "YMin": round(ymin, 9), "YMax": round(ymax, 9)})
        edit_props(f, sp, "Qto_SpaceBaseQuantities", {"NetFloorArea": area})
        hgt = min(geo[g]["h"] for g in b.values())
        set_rep(f, sp, box_rep(f, (xmax - xmin) / 2, (ymax - ymin) / 2, abs(xmax - xmin), abs(ymax - ymin), hgt))


# ----------------------------------------------------------------------------- typed edit operations
PARAM_OF_OP = {"move_element": "position", "create_opening": "create", "delete_opening": "delete"}


def _fill_from(f, guid):
    el = by_guid(f, guid)
    if el is None:
        return None
    if el.is_a("IfcOpeningElement"):
        for fr in el.HasFillings or []:
            return fr.RelatedBuildingElement
        return None
    if el.is_a("IfcDoor") or el.is_a("IfcWindow"):
        return el
    return None


def apply_op(f, op, new_names):
    """Apply one typed op. Returns a log record: {op..., status, touched:[(guid,param)], note}."""
    rec = dict(op)
    rec["status"], rec["touched"], rec["note"] = "ok", [], ""
    kind = op.get("op")
    try:
        if kind == "set_property":
            el = by_guid(f, op["guid"])
            if el is None:
                raise ValueError("unknown guid")
            edit_props(f, el, op["pset"], {op["name"]: op["value"]})
            rec["touched"] = [(el.GlobalId, f"{op['pset']}.{op['name']}")]
        elif kind == "move_element":
            el = by_guid(f, op["guid"])
            if el is None:
                raise ValueError("unknown guid")
            dx, dy = float(op.get("dx", 0) or 0), float(op.get("dy", 0) or 0)
            if el.is_a("IfcWall"):
                gm = wall_geom(el)
                c = get_loc(el)
                if gm["orient"] == "x":
                    set_loc(el, y=c[1] + dy)
                    if abs(dx) > 1e-9:
                        rec["note"] = "along-axis component ignored (walls stay joined)"
                else:
                    set_loc(el, x=c[0] + dx)
                    if abs(dy) > 1e-9:
                        rec["note"] = "along-axis component ignored (walls stay joined)"
                rec["touched"] = [(el.GlobalId, "position")]
            else:
                fill = _fill_from(f, op["guid"])
                if fill is None:
                    raise ValueError("move_element supports walls, doors, windows")
                opening, wall = host_of(fill)
                gm = wall_geom(wall)
                d = dx if gm["orient"] == "x" else dy
                c = get_loc(opening)
                set_loc(opening, x=c[0] + d)
                if abs((dy if gm["orient"] == "x" else dx)) > 1e-9:
                    rec["note"] = "perpendicular component ignored (hosted element slides along wall)"
                rec["touched"] = [(fill.GlobalId, "position")]
        elif kind == "set_dimension":
            name, val = str(op["name"]).lower(), float(op["value"])
            el = by_guid(f, op["guid"])
            if el is None:
                raise ValueError("unknown guid")
            if el.is_a("IfcWall"):
                if name in ("thickness", "width"):
                    edit_props(f, el, "Qto_WallBaseQuantities", {"Width": val})
                    name = "thickness"
                elif name == "height":
                    edit_props(f, el, "Qto_WallBaseQuantities", {"Height": val})
                else:
                    raise ValueError("wall dimension must be thickness or height (length follows joins)")
                rec["touched"] = [(el.GlobalId, name)]
            else:
                fill = _fill_from(f, op["guid"])
                if fill is None:
                    raise ValueError("set_dimension supports walls, doors, windows")
                if name == "width":
                    fill.OverallWidth = val
                elif name == "height":
                    fill.OverallHeight = val
                elif name == "sill" and fill.is_a("IfcWindow"):
                    opening, _ = host_of(fill)
                    set_loc(opening, z=val)
                else:
                    raise ValueError("door/window dimension must be width, height (or sill for windows)")
                rec["touched"] = [(fill.GlobalId, name)]
        elif kind == "create_opening":
            wall = by_guid(f, op["host"])
            if wall is None or not wall.is_a("IfcWall"):
                raise ValueError("host must be a wall guid")
            k = str(op.get("kind", "window")).lower()
            if k not in ("door", "window"):
                raise ValueError("kind must be door or window")
            gm = wall_geom(wall)
            offset = float(op["start"]) - gm["start"]
            n = len(new_names) + 1
            nm = f"{k.capitalize()}-new{n}"
            new_names.append(nm)
            fill = create_opening(f, wall, k, offset, float(op.get("width", 1.0)),
                                  float(op.get("height", 2.1 if k == "door" else 1.2)),
                                  float(op.get("sill", 0.0 if k == "door" else 0.9)), name=nm)
            rec["new_guid"] = fill.GlobalId
            rec["touched"] = [(fill.GlobalId, "create"), (wall.GlobalId, "openings")]
        elif kind == "delete_opening":
            fill = _fill_from(f, op["guid"])
            if fill is None:
                raise ValueError("delete_opening needs a door/window guid")
            opening, wall = host_of(fill)
            g = fill.GlobalId
            ifcopenshell.api.root.remove_product(f, product=fill)
            if opening is not None:
                ifcopenshell.api.root.remove_product(f, product=opening)
            rec["touched"] = [(g, "delete"), (wall.GlobalId, "openings")]
        else:
            raise ValueError(f"unknown op {kind!r}")
    except Exception as ex:  # invalid op -> logged, no effect beyond what already happened
        rec["status"], rec["note"] = "error", f"{type(ex).__name__}: {ex}"
        rec["touched"] = []
    return rec


# ----------------------------------------------------------------------------- snapshot + diff
def _r(v):
    if isinstance(v, float):
        return round(v, ND) + 0.0
    return v


def snapshot(f):
    """Attribute-level semantic snapshot of walls, doors, windows, spaces (world coordinates)."""
    out = {}
    _, joined = wall_ends(f)
    for el in f.by_type("IfcWall") + f.by_type("IfcDoor") + f.by_type("IfcWindow") + f.by_type("IfcSpace"):
        attrs, rels = {}, {}
        pos, xd = world_pos(el)
        attrs["pos.x"], attrs["pos.y"], attrs["pos.z"] = _r(pos[0]), _r(pos[1]), _r(pos[2])
        attrs["Name"] = el.Name
        if el.is_a("IfcDoor") or el.is_a("IfcWindow"):
            attrs["OverallWidth"] = _r(float(el.OverallWidth or 0))
            attrs["OverallHeight"] = _r(float(el.OverallHeight or 0))
            _, wall = host_of(el)
            rels["host"] = wall.GlobalId if wall else None
        for pn, props in psets(el).items():
            for k, v in props.items():
                if k != "id":
                    attrs[f"{pn}.{k}"] = _r(v)
        if el.is_a("IfcWall"):
            rels["openings"] = sorted(fl.GlobalId for _, fl in wall_openings(el) if fl is not None)
            rels["joined"] = sorted(joined.get(el.GlobalId, []))
        if el.is_a("IfcSpace"):
            rels["boundaries"] = sorted(f"{k}:{v}" for k, v in space_boundaries(el).items())
        out[el.GlobalId] = {"class": el.is_a(), "name": el.Name, "attrs": attrs, "rels": rels}
    return out


def diff(before, after):
    """-> dict with created, deleted, changed_attrs {guid:[keys]}, changed_rels {guid:[keys]}"""
    created = sorted(set(after) - set(before))
    deleted = sorted(set(before) - set(after))
    ca, cr = {}, {}
    for g in set(before) & set(after):
        a, b = before[g], after[g]
        ks = sorted(k for k in set(a["attrs"]) | set(b["attrs"]) if a["attrs"].get(k) != b["attrs"].get(k))
        if ks:
            ca[g] = ks
        rs = sorted(k for k in set(a["rels"]) | set(b["rels"]) if a["rels"].get(k) != b["rels"].get(k))
        if rs:
            cr[g] = rs
    return {"created": created, "deleted": deleted, "changed_attrs": ca, "changed_rels": cr}


def relation_neighbors(f):
    """Practical IFC relation graph (undirected adjacency over walls/doors/windows/spaces):
    host (fill<->wall), wall joins (IfcRelConnectsPathElements), space boundaries (space<->wall)."""
    adj = {}

    def link(a, b):
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    for w in f.by_type("IfcWall"):
        adj.setdefault(w.GlobalId, set())
        for _, fl in wall_openings(w):
            if fl is not None:
                link(w.GlobalId, fl.GlobalId)
    _, joined = wall_ends(f)
    for a, bs in joined.items():
        for b in bs:
            link(a, b)
    for sp in f.by_type("IfcSpace"):
        for wg in space_boundaries(sp).values():
            link(sp.GlobalId, wg)
    return adj
