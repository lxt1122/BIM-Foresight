"""Part 2: minimal in-memory prerequisite repair per model, so that regenerate_wall_representation can run.

  adapt(key, f, meshes) -> info     (mutates the in-memory file only; nothing is saved)

  rwth    re-point the walls' Axis representations (Model/Axis/GRAPH_VIEW) to a Plan/Axis/GRAPH_VIEW context
  dcr     add a Model/Body/MODEL_VIEW sub-context and re-point the walls' Body representations to it (Vectorworks
          puts everything in the root Model context "VW Design"); re-point Axis to Plan/Axis/GRAPH_VIEW
  tuwien  re-point Axis; author a one-layer IfcMaterialLayerSetUsage per wall from the body geometry (thickness
          and offset = the body's extent across the axis at mid height; Archicad composite walls carry their
          geometry on IfcBuildingElementPart children); infer IfcRelConnectsPathElements geometrically
  schep   re-point Axis; author one-layer layer sets for the BRep walls (same routine as tuwien) and keep the
          model's own 635 path connections (the 282 layer-set walls have no joins at all)

  python supplementary/real_model_audit/regeneration/repair.py      # join-inference calibration -> AUDIT_OUT/join_inference.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import ifcopenshell.api.context  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.api.material  # noqa: E402
import ifcopenshell.util.element as uel  # noqa: E402
import ifcopenshell.util.representation as urep  # noqa: E402



# ----------------------------------------------------------------------------- context re-pointing
def repoint(f, walls, identifier, ctx):
    n = 0
    for w in walls:
        for r in (w.Representation.Representations if w.Representation else []):
            if r.RepresentationIdentifier == identifier and r.ContextOfItems != ctx:
                r.ContextOfItems = ctx
                n += 1
    return n


def axis_context(f):
    """the Plan/Axis/GRAPH_VIEW context regenerate_wall_representation reads (created when missing)"""
    ctx = urep.get_context(f, "Plan", "Axis", "GRAPH_VIEW")
    if ctx is None:
        plan = urep.get_context(f, "Plan") or ifcopenshell.api.context.add_context(f, context_type="Plan")
        ctx = ifcopenshell.api.context.add_context(f, context_type="Plan", context_identifier="Axis",
                                                   target_view="GRAPH_VIEW", parent=plan)
    return ctx


def joined(w):
    """the walls joined to w by IfcRelConnectsPathElements"""
    out = [r.RelatedElement for r in w.ConnectedTo if r.is_a("IfcRelConnectsPathElements")]
    return out + [r.RelatingElement for r in w.ConnectedFrom if r.is_a("IfcRelConnectsPathElements")]


def body_context(f):
    ctx = urep.get_context(f, "Model", "Body", "MODEL_VIEW")
    if ctx is None:
        model = next(c for c in f.by_type("IfcGeometricRepresentationContext")
                     if c.ContextType == "Model" and not c.is_a("IfcGeometricRepresentationSubContext"))
        ctx = ifcopenshell.api.context.add_context(f, context_type="Model", context_identifier="Body",
                                                   target_view="MODEL_VIEW", parent=model)
    return ctx


# ----------------------------------------------------------------------------- geometry of a wall (metres)
def wall_meshes(w, meshes, kids):
    return [meshes[i] for i in [w.id()] + kids.get(w.id(), []) if i in meshes]


def local_extent(w, ms, sc):
    """body extent in the wall's local frame (m): y range across the axis at mid height, z range, x range"""
    if not ms:
        return None
    inv = np.linalg.inv(C.world_matrix(w, sc))
    v = np.vstack([m[0] for m in ms])
    loc = (inv @ np.c_[v, np.ones(len(v))].T).T[:, :3]
    z0, z1 = loc[:, 2].min(), loc[:, 2].max()
    zm = 0.5 * (z0 + z1) + 1.37e-4
    ys, xs = [], []
    for m in ms:
        lv = (inv @ np.c_[m[0], np.ones(len(m[0]))].T).T[:, :3]
        for p, q in C.slice_mesh((lv, m[1]), zm):
            ys += [p[1], q[1]]
            xs += [p[0], q[0]]
    if not ys:
        return None
    return dict(y0=min(ys), y1=max(ys), z0=float(z0), z1=float(z1), x0=min(xs), x1=max(xs))


def author_layer(f, w, ext, sc, mat):
    """one-layer IfcMaterialLayerSetUsage spanning the body's y extent (thickness, offset in project units)"""
    t = (ext["y1"] - ext["y0"]) / sc
    if uel.get_material(w) is not None:
        ifcopenshell.api.material.unassign_material(f, products=[w])
    ls = ifcopenshell.api.material.add_material_set(f, name=f"LS-{w.GlobalId}", set_type="IfcMaterialLayerSet")
    layer = ifcopenshell.api.material.add_layer(f, layer_set=ls, material=mat)
    ifcopenshell.api.material.edit_layer(f, layer=layer, attributes={"LayerThickness": t})
    ifcopenshell.api.material.assign_material(f, products=[w], type="IfcMaterialLayerSetUsage", material=ls)
    u = uel.get_material(w)
    u.OffsetFromReferenceLine = ext["y0"] / sc
    u.DirectionSense = "POSITIVE"
    return t * sc


# ----------------------------------------------------------------------------- join inference
def wall_records(f, meshes, kids, sc, walls=None):
    out = []
    for w in walls or f.by_type("IfcWall"):
        ax = C.axis_world(w, sc)
        ext = local_extent(w, wall_meshes(w, meshes, kids), sc)
        if ax is None or ext is None:
            continue
        m = C.world_matrix(w, sc)
        out.append(dict(w=w, a=np.array(ax[0]), b=np.array(ax[1]), t=ext["y1"] - ext["y0"],
                        z=(m[2, 3] + ext["z0"], m[2, 3] + ext["z1"]), ext=ext))
    return out


def seg_dist(p, a, b):
    d = b - a
    L2 = float(d @ d)
    s = 0.0 if L2 == 0 else max(0.0, min(1.0, float((p - a) @ d) / L2))
    return float(np.linalg.norm(p - (a + s * d))), s


def infer_joins(recs, extra=0.05):
    """an axis end of A within max(tA, tB) + extra of B's axis segment (non-parallel, overlapping in z) joins A to
    B: ATSTART/ATEND on B if that end of B is also within the tolerance, else ATPATH. -> {frozenset pair: types}"""
    out = {}
    for A in recs:
        for endA, p in (("ATSTART", A["a"]), ("ATEND", A["b"])):
            best = None
            uA = (A["b"] - A["a"]) / max(np.linalg.norm(A["b"] - A["a"]), 1e-9)
            for B in recs:
                if B is A or min(A["z"][1], B["z"][1]) - max(A["z"][0], B["z"][0]) < 0.5:
                    continue
                uB = (B["b"] - B["a"]) / max(np.linalg.norm(B["b"] - B["a"]), 1e-9)
                tol = max(A["t"], B["t"]) + extra
                if abs(float(uA @ uB)) > 0.985:      # parallel: only a collinear end-to-end continuation
                    for tb, q in (("ATSTART", B["a"]), ("ATEND", B["b"])):
                        d = float(np.linalg.norm(p - q))
                        v = p - B["a"]
                        lateral = abs(float(uB[0] * v[1] - uB[1] * v[0]))
                        if d <= extra and lateral <= 0.02 and (best is None or d < best[0]):
                            best = (d, B, tb)
                    continue
                d, _ = seg_dist(p, B["a"], B["b"])
                if d <= tol and (best is None or d < best[0]):
                    if np.linalg.norm(p - B["a"]) <= tol:
                        tb = "ATSTART"
                    elif np.linalg.norm(p - B["b"]) <= tol:
                        tb = "ATEND"
                    else:
                        tb = "ATPATH"
                    best = (d, B, tb)
            if best is not None:
                key = frozenset((A["w"].id(), best[1]["w"].id()))
                if key not in out:
                    out[key] = (A["w"], endA, best[1]["w"], best[2])
    return out


def truth_joins(f):
    out = {}
    for r in f.by_type("IfcRelConnectsPathElements"):
        if r.RelatingElement.is_a("IfcWall") and r.RelatedElement.is_a("IfcWall"):
            out.setdefault(frozenset((r.RelatingElement.id(), r.RelatedElement.id())),
                           (r.RelatingElement, r.RelatingConnectionType, r.RelatedElement, r.RelatedConnectionType))
    return out


def kind(t):
    a, b = t[1], t[3]
    return "T" if "ATPATH" in (a, b) and a != b else "L" if "ATPATH" not in (a, b) else "X"


def calibrate(f, recs):
    inf, tru = infer_joins(recs), truth_joins(f)
    ids = {r["w"].id() for r in recs}
    tru = {k: v for k, v in tru.items() if k <= ids and len(k) == 2}
    tp = set(inf) & set(tru)
    same_kind = sum(1 for k in tp if kind(inf[k]) == kind(tru[k]))
    return dict(walls=len(recs), inferred=len(inf), truth=len(tru), true_positive=len(tp),
                precision=round(len(tp) / max(len(inf), 1), 3), recall=round(len(tp) / max(len(tru), 1), 3),
                same_kind_L_T_X=f"{same_kind}/{len(tp)}",
                truth_kinds=dict(collections.Counter(kind(v) for v in tru.values())),
                missed_truth_kinds=dict(collections.Counter(kind(tru[k]) for k in set(tru) - tp)))


def sb_shared_space(f, pairs, parent):
    """inferred pairs whose two walls do not bound a common IfcSpace in the model's space boundaries"""
    spaces = collections.defaultdict(set)
    for b in f.by_type("IfcRelSpaceBoundary"):
        e = b.RelatedBuildingElement
        if e is not None and b.RelatingSpace is not None:
            spaces[parent.get(e.id(), e.id())].add(b.RelatingSpace.id())
    no_sb = [k for k in pairs if not all(spaces.get(i) for i in k)]
    no_shared = [k for k in pairs if all(spaces.get(i) for i in k) and not set.intersection(*(spaces[i] for i in k))]
    return dict(pairs=len(pairs), wall_without_any_boundary=len(no_sb), no_shared_space=len(no_shared))


# ----------------------------------------------------------------------------- adapters
def adapt(key, f, meshes):
    sc = C.scale(f)
    walls = f.by_type("IfcWall")
    _, parent = C.bounding_elements(f)
    kids = collections.defaultdict(list)
    for p, a in parent.items():
        kids[a].append(p)
    info = dict(model=C.LABEL[key])
    info["axis_repointed"] = repoint(f, walls, "Axis", axis_context(f))
    if key == "dcr":
        info["body_repointed"] = repoint(f, walls, "Body", body_context(f))
    heights = {}
    if key in ("tuwien", "schep"):
        mat = ifcopenshell.api.material.add_material(f, name="Authored layer")
        todo = [w for w in walls if C.layer_usage(w) is None]
        n, skipped = 0, 0
        for w in todo:
            ext = local_extent(w, wall_meshes(w, meshes, kids), sc)
            if ext is None or C.axis_world(w, sc) is None:
                skipped += 1
                continue
            author_layer(f, w, ext, sc, mat)
            heights[w.id()] = ext["z1"]          # extrusion from the placement (local z 0) to the body top
            n += 1
        info["layer_sets_authored"] = n
        info["walls_skipped_no_axis_or_body"] = skipped
    if key == "tuwien":
        recs = wall_records(f, meshes, kids, sc)
        inf = infer_joins(recs)
        for A, ta, B, tb in inf.values():
            ifcopenshell.api.geometry.connect_path(f, relating_element=A, related_element=B,
                                                   relating_connection=ta, related_connection=tb)
        info["joins_inferred"] = len(inf)
        info["joins_written"] = len(f.by_type("IfcRelConnectsPathElements"))
        info["join_kinds"] = dict(collections.Counter(kind(v) for v in inf.values()))
        info["sanity_space_boundaries"] = sb_shared_space(f, inf, parent)
    info["kids"] = {k: v for k, v in kids.items()}
    info["heights"] = heights
    return info


def regenerate(f, w, heights):
    h = heights.get(w.id())
    if h:
        return ifcopenshell.api.geometry.regenerate_wall_representation(f, w, height=h)
    return ifcopenshell.api.geometry.regenerate_wall_representation(f, w)


def main():
    res = {}
    for key in ("rwth", "schep", "tuwien"):
        f, _ = C.open_model(key)
        sc = C.scale(f)
        meshes = C.load(f"mesh_{key}.pkl")
        _, parent = C.bounding_elements(f)
        kids = collections.defaultdict(list)
        for p, a in parent.items():
            kids[a].append(p)
        recs = wall_records(f, meshes, kids, sc)
        if key == "tuwien":
            inf = infer_joins(recs)
            res[key] = dict(walls=len(recs), inferred=len(inf),
                            kinds=dict(collections.Counter(kind(v) for v in inf.values())),
                            sanity_space_boundaries=sb_shared_space(f, inf, parent))
        else:
            res[key] = calibrate(f, recs)
        print(key, res[key], flush=True)
    (C.OUT / "join_inference.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
