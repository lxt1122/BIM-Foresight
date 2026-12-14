"""Prepare the delivered TU Wien IFC for regeneration (wall axes, joins, openings) and write the prepared IFC."""
from __future__ import annotations

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from shapely.ops import unary_union

from bimforesight.benchmark.twp import geom as G

import ifcopenshell  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.api.material  # noqa: E402
import ifcopenshell.api.root  # noqa: E402
import ifcopenshell.util.element as uel  # noqa: E402
import ifcopenshell.util.placement as upl  # noqa: E402

TOL = 0.002          # m: faces closer than this are one boundary; pieces within this are one interval
AIR = "Luftschicht (inferred)"
JOIN_ORDER = "thick_first"   # fidelity gate: 202/296 walls pass vs 190/296 with nearest-first
DELIVERED_SHA = "759c5e5f516eb23eb4a9a5f113e626e35e995029ca153ee759ac94a59043652e"   # the delivered TU Wien IFC (scripts/download_models.py tuwien)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- layer build-up from geometry
def to_local(w, mesh, sc):
    inv = np.linalg.inv(G.world_matrix(w, sc))
    v = mesh[0]
    return (inv @ np.c_[v, np.ones(len(v))].T).T[:, :3], mesh[1]


def pieces_at(local_meshes, z):
    """[(key, y0, y1, x0, x1)] of every piece whose section at local height z is not empty"""
    out = []
    for key, m in local_meshes:
        segs = G.slice_mesh(m, z)
        if segs:
            p = np.array([q for s in segs for q in s])
            out.append((key, float(p[:, 1].min()), float(p[:, 1].max()), float(p[:, 0].min()), float(p[:, 0].max())))
    return out


def buildup(pieces, material, tol=TOL):
    """pieces [(key, y0, y1, x0, x1)] -> (layers [dict(y0, y1, material, keys)], flags).
    material: key -> material name. Same-interval pieces merge; boundaries between touching layers are midpoints;
    a gap > tol becomes an AIR layer; an overlap > tol is flagged."""
    groups = []
    for pc in sorted(pieces, key=lambda p: (p[1], p[2])):
        g = next((g for g in groups if abs(g["y0"] - pc[1]) <= tol and abs(g["y1"] - pc[2]) <= tol), None)
        if g is None:
            groups.append(dict(y0=pc[1], y1=pc[2], pieces=[pc]))
        else:
            g["pieces"].append(pc)
    flags = []
    layers = []
    for g in groups:
        mats = collections.Counter()
        for pc in g["pieces"]:
            mats[material[pc[0]]] += pc[4] - pc[3]
        if len(mats) > 1:
            flags.append(f"same interval, several materials {sorted(mats)}: longest used")
        layers.append(dict(y0=g["y0"], y1=g["y1"], material=mats.most_common(1)[0][0],
                           keys=[pc[0] for pc in g["pieces"]]))
    out = [dict(layers[0])]
    for nxt in layers[1:]:
        prev = out[-1]
        gap = nxt["y0"] - prev["y1"]
        if gap > tol:
            out.append(dict(y0=prev["y1"], y1=nxt["y0"], material=AIR, keys=[]))
            flags.append(f"gap {gap * 1000:.1f} mm -> air layer")
        elif gap < -tol:
            flags.append(f"overlap {-gap * 1000:.1f} mm")
            mid = 0.5 * (prev["y1"] + nxt["y0"])
            prev["y1"], nxt = mid, dict(nxt, y0=mid)
        else:
            mid = 0.5 * (prev["y1"] + nxt["y0"])
            prev["y1"], nxt = mid, dict(nxt, y0=mid)
        out.append(dict(nxt))
    return out, flags


def signature(layers):
    return [(round(l["y0"], 3), round(l["y1"], 3), l["material"]) for l in layers]


def wall_buildup(w, meshes, parts, sc):
    """-> dict(layers, flags, z0, z1, axis_y) for one wall, or None when it has no Axis or no geometry"""
    ab = G.axis_local(w)
    srcs = [(p.id(), meshes[p.id()]) for p in parts if p.id() in meshes] if parts else \
        ([(w.id(), meshes[w.id()])] if w.id() in meshes else [])
    if ab is None or not srcs:
        return None
    local = [(k, to_local(w, m, sc)) for k, m in srcs]
    z = np.concatenate([m[0][:, 2] for _, m in local])
    z0, z1 = float(z.min()), float(z.max())
    mat = {}
    for k, _ in srcs:
        m = uel.get_material(w.file.by_id(k))
        mat[k] = m.Name if m is not None and hasattr(m, "Name") else "unnamed"
    zc = z0 + (G.CUT if z1 - z0 > G.CUT + 0.2 else 0.5 * (z1 - z0)) + 1.37e-4
    cut_pcs = pieces_at(local, zc)
    layers, flags = buildup(cut_pcs, mat)
    sig = signature(layers)
    pcs = list(cut_pcs)
    for frac in (0.25, 0.5, 0.75):
        other_pcs = pieces_at(local, z0 + frac * (z1 - z0) + 1.37e-4)
        pcs = pcs + other_pcs
        other = buildup(other_pcs, mat)[0]
        if other and signature(other) != sig:
            flags.append(f"build-up at {int(frac * 100)} % of the height differs: {signature(other)}")
    (xa, ya), (xb, yb) = [(p[0] * sc, p[1] * sc) for p in ab]
    if abs(ya - yb) > 1e-6 or xb <= xa:
        flags.append(f"axis not along local +x: {ab}")
    if w.HasOpenings:
        bx_pcs = pcs + pieces_at(local, z0 + 0.95 * (z1 - z0) + 1.37e-4)
        bx = (min(p[3] for p in bx_pcs), max(p[4] for p in bx_pcs))   # span openings (+ 95% lintel)
    else:
        bx = (min(p[3] for p in cut_pcs), max(p[4] for p in cut_pcs))  # cut-height extent (avoid projecting sloped ends)
        all_x = (min(p[3] for p in pcs), max(p[4] for p in pcs))
        ends = [e for e, d in (("start", abs(all_x[0] - bx[0])), ("end", abs(all_x[1] - bx[1]))) if d > 0.05]
        if ends:
            flags.append(f"length varies with height ({'/'.join(ends)}): cut [{bx[0]:.3f}, {bx[1]:.3f}] vs 25-75% [{all_x[0]:.3f}, {all_x[1]:.3f}]")
    if abs(bx[0] - xa) > 0.005 or abs(bx[1] - xb) > 0.005:
        flags.append(f"axis ends differ from the body extent by {bx[0] - xa:+.3f} / {bx[1] - xb:+.3f} m")
    if abs(z0) > 0.005:
        flags.append(f"body base at local z {z0:+.3f} m (regenerated from z 0)")
    width = uel.get_psets(w).get("Qto_WallBaseQuantities", {}).get("Width")
    t = layers[-1]["y1"] - layers[0]["y0"]
    if width is not None and abs(width * sc - t) > 0.005:
        flags.append(f"total {t:.4f} m vs Qto Width {width * sc:.4f} m")
    return dict(layers=layers, flags=flags, z0=z0, z1=z1, axis_y=ya, thickness=t, body_x=bx,
                source="parts" if parts else "body")


REPLACE = ("axis not along", "body base", "axis ends differ")


def replace_wall(f, w, b, sc, ctx, to_body=True):
    """Re-place a wall so that the regenerator's assumptions hold: Axis along local +x, body base at local z 0, and
    Axis ends = the body's extent along the wall (Archicad reference lines run into the partner or stop short of a
    body that wraps the corner; at an unjoined end the regenerator uses the Axis end as the wall end). New origin
    = new axis start at the body base, x along the axis. Children (openings, parts) keep their world positions.
    The Axis becomes (0, 0)-(L, 0). to_body=False keeps the axis ends (used when the axis is not along x yet)."""
    m = G.world_matrix(w, sc)
    (xa, ya), (xb, _) = [(p[0] * sc, p[1] * sc) for p in G.axis_local(w)]
    if to_body:
        xa, xb = b["body_x"]
    pa, pb = [m @ np.array((x, ya, 0.0, 1.0)) for x in (xa, xb)] if to_body else \
        [m @ np.array((p[0] * sc, p[1] * sc, 0.0, 1.0)) for p in G.axis_local(w)]
    x = np.array((pb[0] - pa[0], pb[1] - pa[1], 0.0))
    L = float(np.linalg.norm(x))
    x /= L
    n = np.eye(4)
    n[:3, 0], n[:3, 1], n[:3, 2] = x, np.cross((0.0, 0.0, 1.0), x), (0.0, 0.0, 1.0)
    n[:3, 3] = (pa[0], pa[1], m[2, 3] + b["z0"])
    ifcopenshell.api.geometry.edit_object_placement(f, product=w, matrix=n, is_si=True, should_transform_children=False)
    old = next(r for r in w.Representation.Representations if r.RepresentationIdentifier == "Axis")
    new = ifcopenshell.api.geometry.add_axis_representation(f, context=ctx, axis=[(0.0, 0.0), (L, 0.0)])   # SI
    uel.replace_element(old, new)
    uel.remove_deep2(f, old)


def author_layers(f, w, b, sc, materials):
    """IfcMaterialLayerSet from the build-up, used with OffsetFromReferenceLine = first face - axis y"""
    if uel.get_material(w) is not None:
        ifcopenshell.api.material.unassign_material(f, products=[w])
    ls = ifcopenshell.api.material.add_material_set(f, name=f"LS-{w.GlobalId}", set_type="IfcMaterialLayerSet")
    for l in b["layers"]:
        if l["material"] not in materials:
            materials[l["material"]] = next((m for m in f.by_type("IfcMaterial") if m.Name == l["material"]), None) \
                or ifcopenshell.api.material.add_material(f, name=l["material"])
        layer = ifcopenshell.api.material.add_layer(f, layer_set=ls, material=materials[l["material"]])
        ifcopenshell.api.material.edit_layer(f, layer=layer, attributes={"LayerThickness": (l["y1"] - l["y0"]) / sc,
                                                                         "Name": l["material"]})
    ifcopenshell.api.material.assign_material(f, products=[w], type="IfcMaterialLayerSetUsage", material=ls)
    u = uel.get_material(w)
    u.OffsetFromReferenceLine = (b["layers"][0]["y0"] - b["axis_y"]) / sc
    u.DirectionSense = "POSITIVE"
    u.LayerSetDirection = "AXIS2"


# ----------------------------------------------------------------------------- join inference
def centre_records(f, buildups, sc):
    """per wall with a build-up: world centre line end points, thickness, world z range"""
    out = []
    for w in f.by_type("IfcWall"):
        b = buildups.get(w.id())
        if b is None:
            continue
        (xa, _), (xb, _) = [(p[0] * sc, p[1] * sc) for p in G.axis_local(w)]
        yc = 0.5 * (b["layers"][0]["y0"] + b["layers"][-1]["y1"])
        m = G.world_matrix(w, sc)
        a, e = [(m @ np.array((x, yc, 0.0, 1.0)))[:2] for x in (xa, xb)]
        out.append(dict(w=w, a=a, b=e, t=b["thickness"], z=(m[2, 3] + b["z0"], m[2, 3] + b["z1"])))
    return out


def seg_dist(p, a, b):
    d = b - a
    L2 = float(d @ d)
    s = 0.0 if L2 == 0 else max(0.0, min(1.0, float((p - a) @ d) / L2))
    return float(np.linalg.norm(p - (a + s * d))), s


def infer_joins(recs, extra=0.05, order="nearest", z_ratio=0.5, contact_tol=0.02):
    """Candidate: an end of A's centre line within (tA + tB)/2 + extra of B's centre-line segment (walls not
    parallel, |cos| <= 0.985, overlapping in z by >= min(0.5, half the shorter wall) AND >= z_ratio * taller wall so
    slab-edge parapets do not join full-storey walls). When recs carry delivered meshes/sec_ids, the two delivered
    sections must also touch (<= contact_tol) at a shared height. On B the end type is ATSTART/ATEND when A's end
    projects within tA/2 + extra of that end of B (an L), otherwise ATPATH (a T). Parallel walls are never joined: the
    regenerator ignores an exactly parallel join and extrapolates a nearly parallel one to a far intersection.
    Candidates are accepted uniform-first then thickest-pair-first (order="thick_first") or nearest first
    (order="nearest"), under one rule: each wall end (ATSTART or ATEND of a wall) takes part in at most one connection
    (connect_path would silently replace a second one). When A's end is free but B's end is taken (three walls at one
    corner), the L is downgraded to a T (ATPATH on B); when A's end is taken, the candidate is dropped.
    -> (accepted [(A, typeA, B, typeB, d)], dropped [(A, typeA, B, typeB, d, reason)]); downgraded candidates are
    accepted and also listed in dropped with reason "downgraded ..."."""
    cands = []
    sec_cache = {}

    def deliv_sec(rec_obj, z):
        k = (rec_obj["w"].id(), round(z, 3))
        if k not in sec_cache:
            ids, ms = rec_obj.get("sec_ids"), rec_obj.get("meshes")
            sec_cache[k] = None if (ids is None or ms is None) else unary_union([
                G.section_polygon(ms[i], z) for i in ids if i in ms and G.zrange(ms[i])[0] < z < G.zrange(ms[i])[1]
            ]).buffer(0)
        return sec_cache[k]

    for A in recs:
        hA = A["z"][1] - A["z"][0]
        uA = (A["b"] - A["a"]) / max(np.linalg.norm(A["b"] - A["a"]), 1e-9)
        for endA, p in (("ATSTART", A["a"]), ("ATEND", A["b"])):
            for B in recs:
                if B is A:
                    continue
                hB = B["z"][1] - B["z"][0]
                z_lo, z_hi = max(A["z"][0], B["z"][0]), min(A["z"][1], B["z"][1])
                z_ov = z_hi - z_lo
                if z_ov < min(0.5, 0.5 * hA, 0.5 * hB) or (z_ratio and z_ov < z_ratio * max(hA, hB)):
                    continue
                LB = max(np.linalg.norm(B["b"] - B["a"]), 1e-9)
                uB = (B["b"] - B["a"]) / LB
                if abs(float(uA @ uB)) > 0.985:
                    continue
                d, s = seg_dist(p, B["a"], B["b"])
                if d > 0.5 * (A["t"] + B["t"]) + extra:
                    continue
                if contact_tol is not None and A.get("meshes") is not None and B.get("meshes") is not None:
                    zA_cut = A["z"][0] + (G.CUT if hA > G.CUT + 0.2 else 0.5 * hA) + 1.37e-4
                    z_chk = zA_cut if (z_lo + 0.05 < zA_cut < z_hi - 0.05) else (0.5 * (z_lo + z_hi) + 1.37e-4)
                    sA, sB = deliv_sec(A, z_chk), deliv_sec(B, z_chk)
                    if sA is not None and sB is not None and (sA.is_empty or sB.is_empty or sA.distance(sB) > contact_tol):
                        continue
                along = float((p - B["a"]) @ uB)
                tb = "ATSTART" if along <= 0.5 * A["t"] + extra else \
                    "ATEND" if LB - along <= 0.5 * A["t"] + extra else "ATPATH"
                unif = 0 if (A.get("nonuniform") or B.get("nonuniform")) else 1
                cands.append((d, A["w"], endA, B["w"], tb, min(A["t"], B["t"]), unif))
    if order == "thick_first":            # uniform structural pairs claim the end slots before parapets / thin linings
        cands.sort(key=lambda c: (-c[6], -round(c[5], 2), c[0], c[1].id(), c[2], c[3].id()))
    else:
        cands.sort(key=lambda c: (c[0], c[1].id(), c[2], c[3].id()))
    cands = [c[:5] for c in cands]
    used, pairs, accepted, dropped = set(), set(), [], []
    for d, A, ta, B, tb in cands:
        pair = tuple(sorted((A.id(), B.id())))
        if pair in pairs:
            continue                                   # the same pair seen from B's end: already joined
        if (A.id(), ta) in used:
            dropped.append((A, ta, B, tb, d, f"{A.GlobalId} {ta} already joined to a nearer wall"))
            continue
        if tb != "ATPATH" and (B.id(), tb) in used:
            dropped.append((A, ta, B, tb, d, f"downgraded to ATPATH on B: {B.GlobalId} {tb} already joined to a "
                                             f"nearer wall"))
            tb = "ATPATH"
        used.add((A.id(), ta))
        if tb != "ATPATH":
            used.add((B.id(), tb))
        pairs.add(pair)
        accepted.append((A, ta, B, tb, d))
    return accepted, dropped


def kind(ta, tb):
    return "T" if "ATPATH" in (ta, tb) and ta != tb else "L" if "ATPATH" not in (ta, tb) else "X"


def sb_shared_space(f, pairs):
    """inferred wall pairs whose two walls bound no common IfcSpace in the delivered space boundaries"""
    spaces = collections.defaultdict(set)
    for b in f.by_type("IfcRelSpaceBoundary"):
        if b.RelatedBuildingElement is not None and b.RelatingSpace is not None:
            spaces[b.RelatedBuildingElement.id()].add(b.RelatingSpace.id())
    no_sb = [k for k in pairs if not all(spaces.get(i) for i in k)]
    no_shared = [k for k in pairs if all(spaces.get(i) for i in k) and not set.intersection(*(spaces[i] for i in k))]
    return no_sb, no_shared


# ----------------------------------------------------------------------------- main
def prepare(src=G.DELIVERED, dst=G.PREPARED, record=G.RECORD):
    t0 = time.time()
    src_sha = sha256(src)
    f = ifcopenshell.open(str(src))
    sc = G.scale(f)
    walls = list(f.by_type("IfcWall"))
    parts = G.wall_parts(f)
    meshes = G.tessellate(f, walls + [p for ps in parts.values() for p in ps])
    ctx = G.axis_context(f)
    # world matrices of openings and fillings, restored before writing (re-placement and regeneration change the
    # wall frames; 69 of 117 openings drifted by up to 1.10 m from their fillings without this)
    hosted = list(f.by_type("IfcOpeningElement")) + list(f.by_type("IfcDoor")) + list(f.by_type("IfcWindow"))
    world0 = {e.id(): upl.get_local_placement(e.ObjectPlacement) for e in hosted if e.ObjectPlacement}
    n_axis = 0
    for w in walls:
        for r in (w.Representation.Representations if w.Representation else []):
            if r.RepresentationIdentifier == "Axis" and r.ContextOfItems != ctx:
                r.ContextOfItems = ctx
                n_axis += 1
    rec = {}
    buildups = {}
    replaced = []
    for w in walls:
        b = wall_buildup(w, meshes, parts.get(w.id()), sc)
        if b is not None and any(x.startswith(REPLACE) for x in b["flags"]):
            why = [x for x in b["flags"] if x.startswith(REPLACE)]
            if any(x.startswith("axis not along") for x in why):      # align the frame first, then re-measure
                replace_wall(f, w, b, sc, ctx, to_body=False)
                b = wall_buildup(w, meshes, parts.get(w.id()), sc)
            replace_wall(f, w, b, sc, ctx)
            replaced.append(dict(guid=w.GlobalId, why=why))
            b = wall_buildup(w, meshes, parts.get(w.id()), sc)
            b["flags"] += [f"re-placed: {x}" for x in why]
        rec[w.GlobalId] = dict(
            name=w.Name, type=(uel.get_type(w).Name if uel.get_type(w) else None),
            removed_parts=[dict(guid=p.GlobalId, name=p.Name,
                                material=getattr(uel.get_material(p), "Name", None)) for p in parts.get(w.id(), [])])
        if b is None:
            rec[w.GlobalId].update(regenerated=False, reason="no Axis representation or no geometry: kept as delivered "
                                                                "(parts kept)", removed_parts=[])
            continue
        buildups[w.id()] = b
        rec[w.GlobalId].update(source=b["source"], thickness_m=round(b["thickness"], 4), flags=b["flags"],
                               layers=[dict(material=l["material"], thickness_m=round(l["y1"] - l["y0"], 4),
                                            parts=[f.by_id(k).GlobalId for k in l["keys"] if k != w.id()])
                                       for l in b["layers"]],
                               offset_from_reference_line_m=round(b["layers"][0]["y0"] - b["axis_y"], 4),
                               base_z_local_m=round(b["z0"], 4), height_m=round(b["z1"], 4))
    materials = {}
    for w in walls:
        if w.id() in buildups:
            author_layers(f, w, buildups[w.id()], sc, materials)
    recs = centre_records(f, buildups, sc)
    for r_ in recs:
        w = r_["w"]
        r_["sec_ids"] = [w.id()] + [p.id() for p in parts.get(w.id(), [])]
        r_["meshes"] = meshes
        r_["nonuniform"] = any(("differs:" in s or "Qto Width" in s or "overlap" in s)
                               for s in buildups[w.id()]["flags"] if not s.startswith("re-placed"))
    accepted, dropped = infer_joins(recs, order=JOIN_ORDER)
    for A, ta, B, tb, _ in accepted:
        ifcopenshell.api.geometry.connect_path(f, relating_element=A, related_element=B,
                                               relating_connection=ta, related_connection=tb)
    n_written = len(f.by_type("IfcRelConnectsPathElements"))
    no_sb, no_shared = sb_shared_space(f, [tuple(sorted((A.id(), B.id()))) for A, _, B, _, _ in accepted])
    errors = {}
    for w in walls:
        if w.id() not in buildups:
            continue
        try:
            if ifcopenshell.api.geometry.regenerate_wall_representation(f, w, height=buildups[w.id()]["z1"]) is None:
                errors[w.GlobalId] = "returned None"
        except Exception as ex:                      # recorded, never hidden: the wall then keeps its parts
            errors[w.GlobalId] = f"{type(ex).__name__}: {ex}"[:300]
    n_removed = 0
    for w in walls:
        if w.id() in buildups and w.GlobalId not in errors:
            for p in parts.get(w.id(), []):
                ifcopenshell.api.root.remove_product(f, product=p)
                n_removed += 1
            rec[w.GlobalId]["regenerated"] = True
        elif w.id() in buildups:
            rec[w.GlobalId].update(regenerated=False, reason=f"regeneration failed: {errors[w.GlobalId]}",
                                   removed_parts=[])
    restored = collections.Counter()
    for e in hosted:                      # parents (openings) first, children keep their world while they move
        if e.id() in world0 and not np.allclose(upl.get_local_placement(e.ObjectPlacement), world0[e.id()],
                                                atol=1e-9):
            ifcopenshell.api.geometry.edit_object_placement(f, product=e, matrix=world0[e.id()].copy(), is_si=False,
                                                            should_transform_children=False)
            restored[e.is_a()] += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    f.write(str(dst))
    g = lambda w: w.GlobalId  # noqa: E731
    out = dict(
        delivered=dict(path=str(src.relative_to(G.ROOT)).replace("\\", "/"), sha256=src_sha,
                       sha256_matches_manifest=src_sha == DELIVERED_SHA),
        prepared=dict(path=str(dst.relative_to(G.ROOT)).replace("\\", "/"), sha256=sha256(dst),
                      bytes=dst.stat().st_size),
        ifcopenshell=ifcopenshell.version, code="bimforesight/benchmark/twp/prepare.py",
        seconds=round(time.time() - t0, 1),
        counts=dict(walls=len(walls), axis_repointed=n_axis, walls_replaced=len(replaced),
                    placements_restored=dict(restored),
                    layer_sets_authored=len(buildups),
                    from_parts=sum(b["source"] == "parts" for b in buildups.values()),
                    from_body=sum(b["source"] == "body" for b in buildups.values()),
                    layers_per_wall=dict(sorted(collections.Counter(len(b["layers"]) for b in buildups.values())
                                                .items())),
                    walls_with_air_layer=sum(any(l["material"] == AIR for l in b["layers"])
                                             for b in buildups.values()),
                    walls_flagged=sum(bool(b["flags"]) for b in buildups.values()),
                    regenerated=sum(1 for r in rec.values() if r.get("regenerated")),
                    not_regenerated=sorted(k for k, r in rec.items() if not r.get("regenerated")),
                    regen_errors=errors, parts_removed=n_removed,
                    joins_accepted=len(accepted), joins_written=n_written,
                    join_kinds=dict(collections.Counter(kind(ta, tb) for _, ta, _, tb, _ in accepted)),
                    joins_dropped_one_partner_rule=sum(not x[5].startswith("downgraded") for x in dropped),
                    joins_downgraded_L_to_T=sum(x[5].startswith("downgraded") for x in dropped),
                    join_pairs_wall_without_space_boundary=len(no_sb), join_pairs_no_shared_space=len(no_shared)),
        walls_replaced=replaced,
        air_layer_walls=sorted(k for k, r in rec.items() if any(l["material"] == AIR for l in r.get("layers", []))),
        joins=[dict(relating=g(A), relating_type=ta, related=g(B), related_type=tb, d_m=round(d, 4))
               for A, ta, B, tb, d in accepted],
        joins_dropped=[dict(relating=g(A), relating_type=ta, related=g(B), related_type=tb, d_m=round(d, 4),
                            reason=why) for A, ta, B, tb, d, why in dropped],
        joins_no_shared_space=[sorted(f.by_id(i).GlobalId for i in k) for k in no_shared],
        walls=rec)
    record.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(out["counts"], prepared=out["prepared"]), ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    prepare()
