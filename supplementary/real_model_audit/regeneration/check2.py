"""Correctness check 2 (one edit per model): move an interior wall 0.20 m perpendicular to its axis, regenerate it
and its joined walls (IfcOpenShell regenerate_wall_representation, children follow), re-derive the rooms.

  python supplementary/real_model_audit/regeneration/check2.py [rwth dcr tuwien schep]   # -> AUDIT_OUT/check2_<key>.json
  python supplementary/real_model_audit/regeneration/check2.py rwth dcr tuwien schep --all-candidates [--cap=N]
        # every candidate wall (DCR: --cap=20, the first 20 of 99) -> AUDIT_OUT/check2_<key>_all.json

States: delivered (D0) -> A: repaired, wall W and its joined walls regenerated, no move -> B: W moved +0.20 m along
its local +y, W and joined walls regenerated again. Room derivation = the check-1 variant (A-C) with the most rooms within 5% on that model.
Checks (B vs A): joined walls' axis ends lie on W's moved axis line; each room bounding W changes by
-/+ 0.20 m x shared boundary length (sign by side); every other room at the same level is unchanged; openings and
fillings hosted by W moved by 0.20 m along the normal.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import check1  # noqa: E402
import repair  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.util.element as uel  # noqa: E402
import ifcopenshell.util.placement as upl  # noqa: E402

def best_variant(key):
    """the check-1 variant (A-C; D's closing moves boundaries) with the most rooms within 5% on this model"""
    best = None
    for v in check1.VARIANTS[:3]:
        j = json.loads((C.OUT / f"check1_{key}_{v[0]}.json").read_text(encoding="utf-8"))
        n = int(j["vs_footprint_5pct"].split("/")[0])
        if best is None or n > best[0]:
            best = (n, v)
    return best[1]
MOVE = 0.20


def hosted(w):
    out = []
    for v in w.HasOpenings:
        o = v.RelatedOpeningElement
        out.append(o)
        out += [r.RelatedBuildingElement for r in o.HasFillings]
    return out


def partners(w):
    """[(partner, connection type on W's side, on the partner's side)]"""
    out = [(r.RelatedElement, r.RelatingConnectionType, r.RelatedConnectionType) for r in w.ConnectedTo
           if r.is_a("IfcRelConnectsPathElements")]
    return out + [(r.RelatingElement, r.RelatedConnectionType, r.RelatingConnectionType) for r in w.ConnectedFrom
                  if r.is_a("IfcRelConnectsPathElements")]


def line_dist(p, a, b):
    d = np.asarray(b) - np.asarray(a)
    v = np.asarray(p) - np.asarray(a)
    return abs(d[0] * v[1] - d[1] * v[0]) / max(np.linalg.norm(d), 1e-12)


def wall_section(D, ids, z):
    from shapely.ops import unary_union
    return unary_union([C.section_polygon(D.meshes[i], z) for i in ids if i in D.meshes])


def plot(key, W, secA, secB, linesA, RA, RB, spaces, augment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.ops import unary_union
    box = unary_union(list(secA.values())).envelope.buffer(4)
    fig, axs = plt.subplots(1, 2, figsize=(18, 9))
    for ax, sec, R, ttl in ((axs[0], secA, RA, "A: regenerated, no move"), (axs[1], secB, RB, "B: moved +0.20 m")):
        for ln in linesA:
            if ln.intersects(box):
                ax.plot(*ln.xy, color="0.6", lw=0.4)
        for s in spaces:
            r = R[s.id()]
            if r is not None and r.intersects(box) and r.area < 4 * box.area:
                ax.fill(*r.exterior.xy, alpha=0.25)
                ax.text(*r.representative_point().coords[0], f"{(s.LongName or s.Name or '')[:12]}\n{r.area:.2f}",
                        fontsize=6)
        for i, g in sec.items():
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon":
                    ax.fill(*p.exterior.xy, color="tab:red" if i == W.id() else "k", alpha=0.6)
        ax.set_xlim(box.bounds[0], box.bounds[2])
        ax.set_ylim(box.bounds[1], box.bounds[3])
        ax.set_aspect("equal")
        ax.set_title(ttl)
    fig.savefig(C.OUT / f"check2_{key}{'_aug' if augment else ''}.png", dpi=100)
    plt.close(fig)


def setup(key):
    f, t_open = C.open_model(key)
    meshes = dict(C.load(f"mesh_{key}.pkl"))
    meshes.update(check1.opening_meshes(key, f))
    info = repair.adapt(key, f, meshes)
    D = check1.deriver(f, meshes, best_variant(key))
    return f, meshes, info, D, t_open


def drop_parts(D, w, kids):
    """a regenerated wall gets its own Body; its Archicad parts no longer describe it"""
    k = set(kids.get(w.id(), []))
    if k:
        D.ids = [i for i in D.ids if i not in k]
        D.openings = [(o, [h for h in hs if h not in k]) for o, hs in D.openings]
    D.add_ids([w.id()])


def retess(f, D, els):
    new = {}
    for e in els:
        try:
            new[e.id()] = C.tessellate_one(f, e)
        except Exception:                                   # e.g. an opening without a body
            pass
    D.invalidate(list(new), new)
    return new


def rooms_at(D, spaces, feet):
    D.faces = {}
    return {s.id(): D.room(*feet[s.id()][:2])[0] for s in spaces}


def candidates(f, D, info, base, feet, spaces):
    """interior layer-set walls with >= 1 layer-set partner, bounding >= 2 rooms that matched in D0 (<= 5%)"""
    sc = C.scale(f)
    kids = info["kids"]
    good = [s for s in spaces if base[s.id()] is not None and feet[s.id()][0] is not None
            and abs(base[s.id()].area / feet[s.id()][0].area - 1) <= 0.05]
    out = []
    for w in f.by_type("IfcWall"):
        if C.layer_usage(w) is None:       # IsExternal is not used: True on all 178 RWTH walls
            continue
        ps = [p for p in partners(w) if C.layer_usage(p[0]) is not None]
        if not ps or C.axis_world(w, sc) is None:
            continue
        ids = [w.id()] + kids.get(w.id(), [])
        if not any(i in D.meshes for i in ids):
            continue
        zr = C.zrange(D.meshes[next(i for i in ids if i in D.meshes)])
        adj, sides = [], set()
        ax = C.axis_world(w, sc)
        nrm = C.world_matrix(w, sc)[:2, 1]
        u = C.layer_usage(w)
        mid = (u.OffsetFromReferenceLine + (1 if u.DirectionSense == "POSITIVE" else -1)
               * sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers) / 2) * sc
        c0 = np.array(ax[0]) + nrm / np.linalg.norm(nrm) * mid      # wall centre line
        for s in good:
            z = D.zkey(feet[s.id()][1])
            if not zr[0] < z < zr[1]:
                continue
            r = base[s.id()]
            P = wall_section(D, ids, z)
            if P.is_empty or r.distance(P) > 0.05:
                continue
            L = r.exterior.intersection(P.buffer(0.03)).length
            if L > 0.5:
                adj.append(s.id())
                sides.add(float((np.array(r.representative_point().coords[0]) - c0) @ nrm) > 0)
        if len(adj) < 2 or len(sides) < 2:      # interior: rooms on both sides
            continue
        tees = sum(1 for _, mine, theirs in ps if mine == "ATPATH" and theirs in ("ATSTART", "ATEND"))
        out.append((len(hosted(w)) > 0, tees, len(adj), len(ps), w.id()))
    out.sort(reverse=True)
    return out


def trial(key, wall_id, augment=False):
    f, meshes, info, D, _ = setup(key)
    sc = C.scale(f)
    kids, heights = info["kids"], info["heights"]
    W = f.by_id(wall_id)
    added = []
    if augment:      # add geometrically inferred joins to W that the model does not declare
        have = {p.id() for p, _, _ in partners(W)}
        recs = repair.wall_records(f, meshes, kids, sc)
        for k, (A, ta, B, tb) in repair.infer_joins(recs).items():
            if W.id() in k and (k - {W.id()}) and next(iter(k - {W.id()})) not in have \
                    and C.layer_usage(A) is not None and C.layer_usage(B) is not None:
                ifcopenshell.api.geometry.connect_path(f, relating_element=A, related_element=B,
                                                       relating_connection=ta, related_connection=tb)
                added.append(f"{A.Name} {ta} -> {B.Name} {tb}")
    spaces = f.by_type("IfcSpace")
    feet = {s.id(): C.space_footprint(s, sc, meshes.get(s.id())) for s in spaces}
    R0 = rooms_at(D, spaces, feet)
    ps = partners(W)
    J = [p for p, _, _ in ps]
    # ---- state A: regenerate W and its joined walls, no move
    errs = []
    for w in [W] + J:
        try:
            if repair.regenerate(f, w, heights) is None:
                errs.append(f"{w.Name}: returned None (no layer set)")
        except Exception as ex:
            errs.append(f"{w.Name}: {type(ex).__name__}: {ex}"[:200])
    retess(f, D, [W] + J)
    for w in [W] + J:
        drop_parts(D, w, kids)
    RA = rooms_at(D, spaces, feet)
    zW = D.zkey(next(feet[s.id()][1] for s in spaces if RA[s.id()] is not None and feet[s.id()][0] is not None
                     and RA[s.id()].distance(wall_section(D, [W.id()], D.zkey(feet[s.id()][1]))) < 0.05))
    secA = {e.id(): wall_section(D, [e.id()] + kids.get(e.id(), []), zW) for e in [W] + J}
    linesA = [ln for i in D.ids if D.zr[i][0] < zW < D.zr[i][1] for ln in D.element_lines(i, zW)]
    axW_A = C.axis_world(W, sc)
    m = upl.get_local_placement(W.ObjectPlacement)
    n = m[:3, 1].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    host = hosted(W)
    pos_A = {e.id(): C.world_matrix(e, sc)[:3, 3].copy() for e in host}
    # ---- state B: move W by MOVE along n, regenerate W and joined walls again
    m[:3, 3] += n * (MOVE / sc)
    ifcopenshell.api.geometry.edit_object_placement(f, product=W, matrix=m, is_si=False,
                                                    should_transform_children=True)
    fills_moved = []          # fillings placed relative to the storey (DCR) do not follow: move them explicitly
    for e in host:
        if np.allclose(C.world_matrix(e, sc)[:3, 3], pos_A[e.id()]):
            me = upl.get_local_placement(e.ObjectPlacement)
            me[:3, 3] += n * (MOVE / sc)
            ifcopenshell.api.geometry.edit_object_placement(f, product=e, matrix=me, is_si=False,
                                                            should_transform_children=True)
            fills_moved.append(f"{e.is_a()} {e.Name}")
    for w in [W] + J:
        try:
            repair.regenerate(f, w, heights)
        except Exception as ex:
            errs.append(f"B {w.Name}: {type(ex).__name__}: {ex}"[:200])
    retess(f, D, [W] + J + host)
    RB = rooms_at(D, spaces, feet)
    axW_B = C.axis_world(W, sc)
    secB = {e.id(): wall_section(D, [e.id()], zW) for e in [W] + J}
    plot(key, W, secA, secB, linesA, RA, RB,
         [s for s in spaces if feet[s.id()][1] is not None and D.zkey(feet[s.id()][1]) == zW], augment)
    # ---- checks
    joins = []
    for p, mine, theirs in ps:
        ax = C.axis_world(p, sc)
        if ax is None:
            continue
        if theirs == "ATPATH":          # W ends on the partner: W's end must lie on the partner's axis
            dB = min(line_dist(q, *ax) for q in axW_B)
        else:                           # partner ends on W (T) or both end (L): partner end on W's axis
            dB = min(line_dist(q, *axW_B) for q in ax)
        joins.append(dict(wall=p.Name or p.GlobalId, on_W=mine, on_partner=theirs,
                          end_to_moved_axis_m=round(dB, 6),
                          partner_has_layers=C.layer_usage(p) is not None))
    rooms = []
    ids = [W.id()]
    for s in spaces:
        a, b, r0 = RA[s.id()], RB[s.id()], R0[s.id()]
        if a is None and b is None:
            continue
        z = D.zkey(feet[s.id()][1])
        zr = C.zrange(D.meshes[W.id()])
        same_level = zr[0] < z < zr[1]
        if not same_level:
            continue
        P = wall_section(D, ids, z)            # state B section; shared length measured on A's room
        L = 0.0
        side = None
        if a is not None:
            PA = P.buffer(0)
            from shapely import affinity
            PA = affinity.translate(PA, -n[0] * MOVE, -n[1] * MOVE)
            if a.distance(PA) <= 0.05:
                # each shared boundary piece is signed by the side of W it lies on (a room can touch both faces)
                seg = a.exterior.intersection(PA.buffer(0.005))
                Lp = Lm = 0.0
                u = C.layer_usage(W)               # side is taken from the wall centre line, not the axis
                tW = sum(l.LayerThickness for l in u.ForLayerSet.MaterialLayers)
                mid = (u.OffsetFromReferenceLine + (1 if u.DirectionSense == "POSITIVE" else -1) * tW / 2) * sc
                c0 = np.array(axW_A[0]) + n[:2] * mid    # (the axis can lie on a face: Archicad)
                for g in getattr(seg, "geoms", [seg]):
                    if g.length > 0:
                        mpt = np.array(g.interpolate(0.5, normalized=True).coords[0]) - c0
                        if mpt @ n[:2] > 0:
                            Lp += g.length
                        else:
                            Lm += g.length
                L = Lp + Lm
                side = (Lp, Lm) if L > 0 else None
        exp = -MOVE * (side[0] - side[1]) if side else 0.0
        dA = (b.area if b is not None else np.nan) - (a.area if a is not None else np.nan)
        rooms.append(dict(name=f"{s.Name or ''} {s.LongName or ''}".strip(), bounds_W=bool(side),
                          shared_len=round(L, 4), expected_dA=round(exp, 4), dA=round(float(dA), 4),
                          ratio=round(float(dA / exp), 4) if exp else None,
                          drift_A_vs_D0=round(float(a.area - r0.area), 4) if a is not None and r0 is not None
                          else None, area_A=round(a.area, 4) if a is not None else None))
    moved = [dict(el=f"{e.is_a()} {e.Name}", shift=[round(float(x), 6) for x in
                                                    (C.world_matrix(e, sc)[:3, 3] - pos_A[e.id()])[:2]],
                  along_n=round(float((C.world_matrix(e, sc)[:3, 3] - pos_A[e.id()])[:2] @ n[:2]), 6))
             for e in host]
    adj = [r for r in rooms if r["bounds_W"]]
    other = [r for r in rooms if not r["bounds_W"]]
    return dict(model=C.LABEL[key], joins_added_by_inference=added, fills_moved_explicitly=fills_moved, repair={k: v for k, v in info.items() if k not in ("kids", "heights")},
                wall=dict(name=W.Name, guid=W.GlobalId, cls=W.is_a(),
                          layers=len(C.layer_usage(W).ForLayerSet.MaterialLayers),
                          thickness_m=round(sum(l.LayerThickness for l in C.layer_usage(W).ForLayerSet.MaterialLayers)
                                            * sc, 4), normal=[round(float(x), 4) for x in n[:2]],
                          axis_A=axW_A, axis_B=axW_B,
                          axis_shift_m=round(line_dist(axW_B[0], *axW_A), 6)),
                regen_errors=errs, joins=joins, rooms_bounding_W=adj,
                other_rooms_same_level=dict(n=len(other), changed=[r for r in other if abs(r["dA"]) > 1e-4
                                                                    or r["dA"] != r["dA"]]),
                hosted_moved=moved)


def run(key, max_tries=4, augment=False):
    t0 = time.time()
    f, meshes, info, D, t_open = setup(key)
    sc = C.scale(f)
    spaces = f.by_type("IfcSpace")
    feet = {s.id(): C.space_footprint(s, sc, meshes.get(s.id())) for s in spaces}
    base = rooms_at(D, spaces, feet)
    cands = candidates(f, D, info, base, feet, spaces)
    res = dict(model=C.LABEL[key], room_variant=best_variant(key), candidates=len(cands), tries=[])
    print(key, "candidates", len(cands), cands[:6], flush=True)
    for c in cands[:max_tries]:
        try:
            r = trial(key, c[-1], augment)
        except Exception as ex:
            res["tries"].append(dict(wall=c[-1], error=f"{type(ex).__name__}: {ex}"[:300],
                                     where=traceback.extract_tb(ex.__traceback__)[-1].name))
            continue
        res["tries"].append(dict(wall=r["wall"]["name"], regen_errors=r["regen_errors"]))
        res["result"] = r
        if not r["regen_errors"] and r["rooms_bounding_W"]:
            break
    res["seconds"] = round(time.time() - t0, 1)
    (C.OUT / f"check2_{key}{'_aug' if augment else ''}.json").write_text(json.dumps(res, indent=1, default=lambda o: o.tolist()
                                                         if hasattr(o, "tolist") else str(o)) + "\n",
                                              encoding="utf-8")
    print(json.dumps(res, default=str)[:4000], flush=True)
    return res


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all-candidates" in sys.argv:          # compact pass/fail over every candidate wall
        for k in args:
            f0, m0, i0, D0, _ = setup(k)
            sp0 = f0.by_type("IfcSpace")
            ft0 = {s.id(): C.space_footprint(s, C.scale(f0), m0.get(s.id())) for s in sp0}
            summ = []
            cap = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--cap=")), None)
            for c in candidates(f0, D0, i0, rooms_at(D0, sp0, ft0), ft0, sp0)[:cap]:
                try:
                    r = trial(k, c[-1], "--augment-joins" in sys.argv)
                except Exception as ex:
                    summ.append(dict(wall=c[-1], error=f"{type(ex).__name__}: {ex}"[:200]))
                    continue
                adj = [x for x in r["rooms_bounding_W"] if x["shared_len"] > 0.5]
                summ.append(dict(wall=r["wall"]["name"], id=c[-1], joins=[(x["on_W"], x["on_partner"],
                                                                           x["end_to_moved_axis_m"]) for x in r["joins"]],
                                 rooms_ok=sum(1 for x in adj if x["ratio"] and abs(x["ratio"] - 1) <= 0.05),
                                 rooms=len(adj), others_changed=len(r["other_rooms_same_level"]["changed"]),
                                 hosted_ok=sum(1 for x in r["hosted_moved"] if abs(x["along_n"] - MOVE) < 1e-6),
                                 hosted=len(r["hosted_moved"]), regen_errors=len(r["regen_errors"])))
                print(json.dumps(summ[-1], default=str), flush=True)
            (C.OUT / f"check2_{k}_all.json").write_text(json.dumps(summ, indent=1, default=str) + "\n",
                                                        encoding="utf-8")
        sys.exit(0)
    for k in args or ["rwth", "tuwien", "schep", "dcr"]:
        run(k, augment="--augment-joins" in sys.argv)
