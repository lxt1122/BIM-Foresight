"""Part 1: property profile of the four real models (read-only, in memory) + tessellation cache for Part 3.

  python supplementary/real_model_audit/regeneration/profile.py [rwth dcr tuwien schep]   # -> AUDIT_OUT/profile_<key>.json

Tessellates IfcSpace and the bounding classes (common.BOUNDING) once and caches the meshes (outside the repo).
"""
from __future__ import annotations

import collections
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I does not put the script dir on sys.path

import ifcopenshell.util.element as uel
import ifcopenshell.util.placement as upl
import ifcopenshell.util.representation as urep

import common as C

CORRIDOR = re.compile(r"corridor|korridor|flur|gang\b|^gang|hall|overloop|entree|circulation|verkehr|passage|lobby|"
                      r"foyer|vestib|hallway|traffic|erschlie", re.I)


def ctx_name(c):
    return "/".join(str(getattr(c, a, None) or "-") for a in ("ContextType", "ContextIdentifier", "TargetView")) \
        if c.is_a("IfcGeometricRepresentationSubContext") else f"{c.ContextType or '-'}/{c.ContextIdentifier or '-'}/(root)"


def rep_type(rep):
    r = urep.resolve_representation(rep)
    return r.RepresentationType or "?"


def rot_deg(m):
    return round(math.degrees(math.atan2(m[1, 0], m[0, 0])), 3)


def dist(vals, nd=3):
    if not vals:
        return None
    return dict(n=len(vals), min=round(min(vals), nd), median=round(statistics.median(vals), nd),
                max=round(max(vals), nd))


def host_of(op):
    """opening filler -> (opening, host element)"""
    for r in getattr(op, "FillsVoids", []) or []:
        o = r.RelatingOpeningElement
        for v in getattr(o, "VoidsElements", []) or []:
            return o, v.RelatingBuildingElement
    return None, None


def joined(w):
    out = [r.RelatedElement for r in w.ConnectedTo if r.is_a("IfcRelConnectsPathElements")]
    return out + [r.RelatingElement for r in w.ConnectedFrom if r.is_a("IfcRelConnectsPathElements")]


def profile(key):
    f, t_open = C.open_model(key)
    sc = C.scale(f)
    P = dict(model=C.LABEL[key], file=C.MODELS[key].name, schema=f.schema, open_s=round(t_open, 1))
    P["authoring"] = sorted({f"{a.ApplicationFullName} {a.Version}" for a in f.by_type("IfcApplication")})
    lu = [u for u in f.by_type("IfcSIUnit") if u.UnitType == "LENGTHUNIT"] + \
         [u for u in f.by_type("IfcConversionBasedUnit") if u.UnitType == "LENGTHUNIT"]
    P["length_unit"] = [f"{getattr(u, 'Prefix', None) or ''}{u.Name}" for u in lu][:2]
    P["scale_to_m"] = sc

    # true north / site + building rotation
    tn = []
    for c in f.by_type("IfcGeometricRepresentationContext"):
        if not c.is_a("IfcGeometricRepresentationSubContext") and c.TrueNorth is not None:
            x, y = c.TrueNorth.DirectionRatios[:2]
            tn.append(dict(context=ctx_name(c), true_north=(round(x, 5), round(y, 5)),
                           angle_from_y_deg=round(math.degrees(math.atan2(-x, y)), 3)))
    P["true_north"] = tn
    P["site_rotation_deg"] = [rot_deg(upl.get_local_placement(s.ObjectPlacement)) for s in f.by_type("IfcSite")
                              if s.ObjectPlacement]
    P["building_rotation_deg"] = [rot_deg(upl.get_local_placement(b.ObjectPlacement)) for b in
                                  f.by_type("IfcBuilding") if b.ObjectPlacement]
    P["storeys"] = [dict(name=s.Name, elevation_m=round((s.Elevation or 0) * sc, 3),
                         placement_z_m=round(upl.get_local_placement(s.ObjectPlacement)[2, 3] * sc, 3))
                    for s in sorted(f.by_type("IfcBuildingStorey"), key=lambda s: s.Elevation or 0)]

    # walls
    walls = f.by_type("IfcWall")
    P["walls"] = len(walls)
    P["wall_classes"] = dict(collections.Counter(w.is_a() for w in walls))
    body_t, axis_ctx, body_ctx = collections.Counter(), collections.Counter(), collections.Counter()
    for w in walls:
        reps = w.Representation.Representations if w.Representation else []
        for r in reps:
            if r.RepresentationIdentifier == "Body":
                body_t[rep_type(r)] += 1
                body_ctx[ctx_name(r.ContextOfItems)] += 1
            if r.RepresentationIdentifier == "Axis":
                axis_ctx[ctx_name(r.ContextOfItems)] += 1
        if not any(r.RepresentationIdentifier == "Body" for r in reps):
            body_t["(no Body)"] += 1
    P["wall_body_types"] = dict(body_t)
    P["wall_body_contexts"] = dict(body_ctx)
    P["wall_axis_contexts"] = dict(axis_ctx)
    P["contexts"] = sorted({ctx_name(c) for c in f.by_type("IfcGeometricRepresentationContext")})
    P["has_Model_Body_MODEL_VIEW"] = urep.get_context(f, "Model", "Body", "MODEL_VIEW") is not None
    P["has_Plan_Axis_GRAPH_VIEW"] = urep.get_context(f, "Plan", "Axis", "GRAPH_VIEW") is not None

    usages = [(w, u) for w in walls if (u := C.layer_usage(w)) is not None]
    nl = collections.Counter(len(u.ForLayerSet.MaterialLayers) for _, u in usages)
    thick = [sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers) * sc for _, u in usages]
    prio = sum(1 for _, u in usages for l in u.ForLayerSet.MaterialLayers if getattr(l, "Priority", None) is not None)
    P["layer_set_usage"] = dict(walls=len(usages), layers_per_wall=dict(sorted(nl.items())),
                                total_thickness_m=dist(thick),
                                thickness_top=dict(collections.Counter(round(t, 3) for t in thick).most_common(8)),
                                layers_with_priority=prio,
                                direction_sense=dict(collections.Counter(u.DirectionSense for _, u in usages)),
                                multi_layer_walls=sum(1 for _, u in usages if len(u.ForLayerSet.MaterialLayers) > 1))
    P["wall_material_kinds"] = dict(collections.Counter((m.is_a() if (m := uel.get_material(w)) else "none")
                                                        for w in walls))

    rels = f.by_type("IfcRelConnectsPathElements")
    P["path_connections"] = dict(
        count=len(rels),
        types=dict(collections.Counter(f"{r.RelatingConnectionType}/{r.RelatedConnectionType}" for r in rels)
                   .most_common()),
        with_priorities=sum(1 for r in rels if r.RelatingPriorities or r.RelatedPriorities),
        walls_with_any=sum(1 for w in walls if joined(w)),
        layer_walls_with_any=sum(1 for w, _ in usages if joined(w)),
        layer_walls_joined_to_layer_walls=sum(1 for w, _ in usages if any(C.layer_usage(o) for o in joined(w))))

    # spaces (tessellate spaces + bounding elements once, cache)
    spaces = f.by_type("IfcSpace")
    t0 = time.time()
    meshes = C.load(f"mesh_{key}.pkl")
    if meshes is None:
        bounding, _ = C.bounding_elements(f)
        meshes = C.tessellate(f, bounding + list(spaces))
        C.dump(meshes, f"mesh_{key}.pkl")
        P["tessellate_s"] = round(time.time() - t0, 1)
    P["meshes"] = len(meshes)
    fp_src, rt, rects, verts, qto, aspect = collections.Counter(), collections.Counter(), [], [], 0, {}
    corr_name, corr_shape = [], []
    for sp in spaces:
        poly, z0, src = C.space_footprint(sp, sc, meshes.get(sp.id()))
        fp_src[src or "none"] += 1
        for r in (sp.Representation.Representations if sp.Representation else []):
            if r.RepresentationIdentifier == "Body":
                rt[rep_type(r)] += 1
        if C.qto_area(sp)[0] is not None:
            qto += 1
        nm = f"{sp.Name or ''} {sp.LongName or ''}".strip()
        if CORRIDOR.search(nm):
            corr_name.append(nm)
        if poly is not None and not poly.is_empty:
            rects.append(C.rect_share(poly))
            verts.append(C.n_vertices(poly))
            mrr = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
            e = sorted({round(float(np.linalg.norm(mrr[i + 1] - mrr[i])), 3) for i in range(2)})
            if len(e) == 2 and e[0] <= 3.0 and e[1] / max(e[0], 1e-6) >= 3:
                corr_shape.append(nm)
    vb = collections.Counter("4" if v == 4 else "5-6" if v <= 6 else "7-10" if v <= 10 else ">10" for v in verts)
    P["spaces"] = dict(count=len(spaces), with_area_qto=qto, footprint_source=dict(fp_src), body_rep_types=dict(rt),
                       rectangular_gt_0_98=f"{sum(r > 0.98 for r in rects)}/{len(rects)}",
                       vertex_buckets=dict(vb), vertices=dist([float(v) for v in verts], 0),
                       corridor_by_name=len(corr_name), corridor_names=sorted(set(corr_name))[:20],
                       long_thin=len(corr_shape), long_thin_names=sorted(set(corr_shape))[:20])

    sbs = f.by_type("IfcRelSpaceBoundary")
    lvl = collections.Counter()
    for b in sbs:
        if b.is_a("IfcRelSpaceBoundary2ndLevel"):
            lvl["2nd (IfcRelSpaceBoundary2ndLevel)"] += 1
        elif b.is_a("IfcRelSpaceBoundary1stLevel"):
            lvl["1st (IfcRelSpaceBoundary1stLevel)"] += 1
        else:
            lvl[f"plain, Name={b.Name!r} Description={b.Description!r}"] += 1
    wall_sb = {b.RelatingSpace.id() for b in sbs if b.RelatedBuildingElement is not None
               and b.RelatedBuildingElement.is_a("IfcWall") and b.RelatingSpace.is_a("IfcSpace")}
    door_sb = collections.defaultdict(set)
    for b in sbs:
        e = b.RelatedBuildingElement
        if e is not None and e.is_a("IfcDoor") and b.RelatingSpace.is_a("IfcSpace"):
            door_sb[e.id()].add(b.RelatingSpace.id())
    P["space_boundaries"] = dict(count=len(sbs), levels=dict(lvl.most_common(6)),
                                 physical_virtual=dict(collections.Counter(b.PhysicalOrVirtualBoundary for b in sbs)),
                                 spaces_with_wall_boundary=f"{len(wall_sb)}/{len(spaces)}",
                                 doors_with_boundaries=len(door_sb),
                                 doors_linking_2_spaces=sum(1 for v in door_sb.values() if len(v) == 2))

    for cls in ("IfcDoor", "IfcWindow"):
        els = f.by_type(cls)
        hosts = collections.Counter()
        for e in els:
            _, h = host_of(e)
            hosts[h.is_a() if h is not None else "(not hosted)"] += 1
        P[cls] = dict(count=len(els), hosts=dict(hosts),
                      with_width=sum(1 for e in els if e.OverallWidth),
                      with_height=sum(1 for e in els if e.OverallHeight))
    ext = sum(1 for w in walls if uel.get_pset(w, "Pset_WallCommon", "IsExternal") is not None)
    P["walls_with_IsExternal"] = ext
    gids = collections.Counter(e.GlobalId for e in f.by_type("IfcRoot"))
    P["duplicate_globalids"] = sum(1 for v in gids.values() if v > 1)
    P["curtain_walls"] = len(f.by_type("IfcCurtainWall"))
    P["columns"] = len(f.by_type("IfcColumn"))
    P["virtual_elements"] = len(f.by_type("IfcVirtualElement"))
    parts = C.bounding_elements(f)[1]
    P["wall_parts"] = dict(parts=len(parts), walls_with_parts=len(set(parts.values())))
    P["profile_s"] = round(time.time() - t0 + t_open, 1)
    return P


def main(keys):
    C.OUT.mkdir(parents=True, exist_ok=True)
    for k in keys:
        P = profile(k)
        (C.OUT / f"profile_{k}.json").write_text(json.dumps(P, indent=1, default=str) + "\n", encoding="utf-8")
        print(json.dumps(P, default=str)[:3000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or list(C.MODELS)))
