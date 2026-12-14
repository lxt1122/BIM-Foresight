"""Validation of the prepared TU Wien model (offline; reads the delivered and the prepared IFC, writes out/).

  python supplementary/real_model_audit/mining/validate.py fidelity     # regenerated vs delivered wall sections -> AUDIT_OUT/tuwien/fidelity.*
  python supplementary/real_model_audit/mining/validate.py check1       # every space re-derived: delivered (B) / prepared (A, B)
  python supplementary/real_model_audit/mining/validate.py sweep        # check 2: every candidate wall moved 0.20 m -> AUDIT_OUT/tuwien/sweep.json
  python supplementary/real_model_audit/mining/validate.py calibrate    # join inference vs RWTH's declared joins (no-regression)

Fidelity gate: per regenerated wall, at the cut height (wall base + CUT), the wall's own section vs the delivered
section of its parts (or body): IoU and Hausdorff distance; and the union of the wall and its joined partners vs
the same walls delivered, clipped to the union of the wall's two sections grown by 0.05 m (`local_*`; this is the
gate, because at a join the corner area may belong to either wall; walls that are not partners cannot cover a
difference). Each side subtracts its own openings (net geometry). Distances are area-robust (`deviation`). Opening sections are subtracted from both sides (Archicad bakes openings into the
delivered parts; the regenerated body is solid). A wall fails the gate when local_hausdorff > GATE_M.

Check 1 and check 2 follow the regeneration audit (../regeneration/check1.py, check2.py): same seed, cut,
classification, candidate rule and pass criteria, so the numbers are comparable.
"""
from __future__ import annotations

import collections
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
from bimforesight.benchmark.twp import prepare as P  # noqa: E402
from bimforesight.benchmark.twp import rooms as R  # noqa: E402

import ifcopenshell  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.util.placement as upl  # noqa: E402

GATE_M = 0.02
OWN_IOU = 0.5        # the wall's own net section must mostly be its own (partners only take over corners)
MOVE = 0.20
APERTURE_DROP_TOL = 0.002   # m: opening clear-aperture reduction that flags an edit
SPIKE_OUT = C.REGENERATION_OUT


def load(path):
    f = ifcopenshell.open(str(path))
    bounding, _ = G.bounding_elements(f)
    els = bounding + list(f.by_type("IfcSpace")) + list(f.by_type("IfcOpeningElement")) + \
        list(f.by_type("IfcDoor")) + list(f.by_type("IfcWindow"))
    return f, G.tessellate(f, els)


def dump(name, obj):
    G.OUT.mkdir(parents=True, exist_ok=True)
    (G.OUT / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def write_csv(name, rows):
    G.OUT.mkdir(parents=True, exist_ok=True)
    with open(G.OUT / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for x in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in x.items()})


# ----------------------------------------------------------------------------- fidelity gate
def sec(meshes, ids, z):
    return unary_union([G.section_polygon(meshes[i], z) for i in ids if i in meshes
                        and G.zrange(meshes[i])[0] < z < G.zrange(meshes[i])[1]]).buffer(0)


def deviation(a, b, resid=1e-4):
    """area-robust Hausdorff distance (m): the smallest r with area(a - b.buffer(r)) and area(b - a.buffer(r))
    both <= resid (1 cm2). Plain Hausdorff reacts to zero-area slivers of the polygon overlay."""
    if a.is_empty or b.is_empty:
        return None if a.is_empty and b.is_empty else float("inf")
    if a.difference(b).area <= resid and b.difference(a).area <= resid:
        return 0.0
    lo, hi = 0.0, 0.05
    while a.difference(b.buffer(hi)).area > resid or b.difference(a.buffer(hi)).area > resid:
        lo, hi = hi, hi * 2
        if hi > 100:
            return float("inf")
    for _ in range(10):
        m = 0.5 * (lo + hi)
        if a.difference(b.buffer(m)).area > resid or b.difference(a.buffer(m)).area > resid:
            lo = m
        else:
            hi = m
    return hi


def top_profile(w, meshes, ids, sc):
    """(top min, top max, base min, base max) in m, wall-local, over the inner 80 % of the wall length: a top that
    varies along the wall is a sloped or roof-clipped top, which the regenerator does not reproduce"""
    loc = [P.to_local(w, meshes[i], sc) for i in ids if i in meshes]
    if not loc:
        return None
    x0 = min(v[:, 0].min() for v, _ in loc)
    x1 = max(v[:, 0].max() for v, _ in loc)
    tops, bots = [], []
    for x in np.linspace(x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0), 7) + 1.37e-4:   # vertical sections x = const
        zs = [q[1] for v, fa in loc for s in G.slice_mesh((v[:, [1, 2, 0]], fa), x) for q in s]
        if zs:
            tops.append(max(zs))
            bots.append(min(zs))
    return (min(tops), max(tops), min(bots), max(bots)) if tops else None


def fidelity():
    rec = json.loads(G.RECORD.read_text(encoding="utf-8"))
    fd, md = load(G.DELIVERED)
    fp, mp = load(G.PREPARED)
    parts = G.wall_parts(fd)
    dwalls = {w.GlobalId: w for w in fd.by_type("IfcWall")}
    pwalls = {w.GlobalId: w for w in fp.by_type("IfcWall")}
    assert set(dwalls) == set(pwalls), "wall GlobalIds differ between delivered and prepared"
    sc = G.scale(fd)
    d_ids = {g: [w.id()] + [p.id() for p in parts.get(w.id(), [])] for g, w in dwalls.items()}
    p_ids = {g: [w.id()] for g, w in pwalls.items()}
    # each file's own voids: (opening id, host element ids) in that file
    hosts = {"d": [(o.id(), d_ids[v.RelatingBuildingElement.GlobalId]) for o in fd.by_type("IfcOpeningElement")
                   for v in o.VoidsElements if v.RelatingBuildingElement.is_a("IfcWall")],
             "p": [(o.id(), p_ids[v.RelatingBuildingElement.GlobalId]) for o in fp.by_type("IfcOpeningElement")
                   for v in o.VoidsElements if v.RelatingBuildingElement.is_a("IfcWall")]}

    def opening_holes(side, meshes, z):
        """Archicad opening bodies are long extrusions (with door swings): clip each to its host's min rectangle"""
        out = []
        for o, h in hosts[side]:
            if o in meshes and G.zrange(meshes[o])[0] < z < G.zrange(meshes[o])[1]:
                hs = sec(meshes, h, z)
                if not hs.is_empty:
                    out.append(G.section_polygon(meshes[o], z).intersection(hs.minimum_rotated_rectangle))
        return unary_union(out).buffer(0.01)
    fill_ids = [e.id() for e in list(fd.by_type("IfcDoor")) + list(fd.by_type("IfcWindow")) if e.id() in md]
    by_z = {}
    rows = []
    for g, w in pwalls.items():
        r = rec["walls"][g]
        if not r.get("regenerated") or w.id() not in mp:
            rows.append(dict(guid=g, name=w.Name, type=r["type"], regenerated=False, z=None, iou=None,
                             hausdorff_m=None, own_core_dev_m=None, local_symdiff_m2=None, local_hausdorff_m=None,
                             gate="kept as delivered",
                             where="", top_drop_m=None, top_margin_m=None,
                             flags="; ".join(r.get("flags", [])) or r.get("reason", ""),
                             replaced="", cause=r.get("reason", ""), fail_boxes=[]))
            continue
        z0, z1 = G.zrange(mp[w.id()])
        z = round(z0 + (G.CUT if z1 - z0 > G.CUT + 0.2 else 0.5 * (z1 - z0)), 3) + 1.37e-4
        if z not in by_z:                        # each file's own openings at this height (net geometry)
            by_z[z] = (opening_holes("p", mp, z), opening_holes("d", md, z), sec(md, fill_ids, z).buffer(0.02))
        hp, hd, fill_holes = by_z[z]
        a = sec(mp, [w.id()], z).difference(hp)
        b = sec(md, d_ids[g], z).difference(hd)
        # gate neighbourhood: the wall and its joined partners only (not every wall nearby)
        nb = [w.GlobalId] + [p.GlobalId for p, _, _ in partners(w)]
        win = a.union(b).buffer(0.05) if not a.union(b).is_empty else Polygon()
        ua = sec(mp, [i for x in nb for i in p_ids[x]], z).difference(hp).intersection(win)
        ub = sec(md, [i for x in nb for i in d_ids[x]], z).difference(hd).intersection(win)
        sd = ua.symmetric_difference(ub)
        lh = deviation(ua, ub)
        # own wall outside its partners' sections (either file): the wall itself must be where it was; a partner may
        # only take over the corner area it occupies itself
        pz = unary_union([s for x in nb[1:] for s in (sec(mp, p_ids[x], z), sec(md, d_ids[x], z))]).buffer(0.005)
        oc = deviation(a.difference(pz), b.difference(pz))
        if oc is not None and oc > GATE_M:
            lh = max(lh or 0.0, oc)
        tp = top_profile(dwalls[g], md, d_ids[g], sc)
        own_dev = deviation(a, b)
        iv = R.iou(a, b)
        # Pass when own net section is faithful on its own (own_dev <= GATE_M, avoiding partner-buffer spillover)
        # or when corner reassignment with joined partners matches within GATE_M (with own core & IoU >= OWN_IOU).
        passed = (iv or 0) >= OWN_IOU and ((own_dev is not None and own_dev <= GATE_M) or
                                           (lh is not None and lh <= GATE_M))
        row = dict(guid=g, name=w.Name, type=r["type"], regenerated=True, z=round(z, 3),
                   iou=iv, hausdorff_m=own_dev, own_core_dev_m=oc, local_symdiff_m2=sd.area,
                   local_hausdorff_m=lh, gate="pass" if passed else "FAIL",
                   where=where(sd, w, fp), top_drop_m=round(tp[1] - tp[0], 3) if tp else None,
                   top_margin_m=round(G.world_matrix(dwalls[g], sc)[2, 3] + tp[0] - z, 3) if tp else None,
                   flags="; ".join(x for x in r.get("flags", []) if not x.startswith("re-placed")),
                   replaced="; ".join(x[10:] for x in r.get("flags", []) if x.startswith("re-placed")),
                   fail_boxes=[[round(c, 3) for c in p.bounds] for p in getattr(sd, "geoms", [sd]) if p.area > 1e-4]
                   if not passed else [])
        below = tp is not None and tp[1] - tp[0] > 0.05 and \
            tp[0] < z - G.world_matrix(dwalls[g], sc)[2, 3] + 0.05
        row["cause"] = cause(row, sd, fill_holes, axis_curved(dwalls[g]), below) if row["gate"] == "FAIL" else ""
        rows.append(row)
    write_csv("fidelity.csv", [{k: v for k, v in x.items() if k != "fail_boxes"} for x in rows])
    reg = [x for x in rows if x["regenerated"]]
    S = dict(gate_m=GATE_M, walls=len(rows), regenerated=len(reg), kept_as_delivered=len(rows) - len(reg),
             gate_pass=sum(x["gate"] == "pass" for x in reg), gate_fail=sum(x["gate"] == "FAIL" for x in reg),
             own_iou_median=float(np.median([x["iou"] for x in reg if x["iou"] is not None])),
             own_iou_ge_0_99=sum(1 for x in reg if x["iou"] is not None and x["iou"] >= 0.99),
             causes=dict(collections.Counter(x["cause"] for x in reg if x["gate"] == "FAIL").most_common()),
             failing=[{k: x[k] for k in ("guid", "name", "type", "local_hausdorff_m", "local_symdiff_m2", "iou",
                                         "where", "top_drop_m", "cause", "flags", "fail_boxes")}
                      for x in reg if x["gate"] == "FAIL"])
    dump("fidelity.json", S)
    print(json.dumps({k: v for k, v in S.items() if k != "failing"}), flush=True)
    return S


def axis_curved(w):
    """True when the delivered Axis is not one straight segment (arc, or a polyline with a bend)"""
    rep = next((r for r in (w.Representation.Representations if w.Representation else [])
                if r.RepresentationIdentifier == "Axis"), None)
    if rep is None:
        return False
    for it in ifcopenshell.util.representation.resolve_representation(rep).Items:
        if it.is_a("IfcTrimmedCurve") and not it.BasisCurve.is_a("IfcLine"):
            return True
        if it.is_a("IfcIndexedPolyCurve") and any(s.is_a("IfcArcIndex") for s in (it.Segments or [])):
            return True
        pts = [p.Coordinates for p in it.Points] if it.is_a("IfcPolyline") else \
            list(it.Points.CoordList) if it.is_a("IfcIndexedPolyCurve") else []
        if len(pts) > 2:
            a, b = np.array(pts[0][:2]), np.array(pts[-1][:2])
            if max(line_dist(np.array(p[:2]), a, b) for p in pts) > 0.005:
                return True
        if it.is_a("IfcCompositeCurve"):
            return True
    return False


def cause(row, sd, fill_holes, curved, top_min_below_cut):
    """first matching cause of a gate failure (in this order). `fill_holes` uses delivered door/window meshes
    (not unclipped Archicad IfcOpeningElement extrusions, which span 4-16 m across rooms)."""
    flags = row["flags"]
    if top_min_below_cut:
        return "model geometry: sloped or roof-clipped top below the cut height; the regenerated wall is flat at " \
               "its full height"
    if curved:
        return "model geometry: curved axis; regenerated as the straight chord"
    if "differs:" in flags:
        return "model geometry: build-up varies with height (parapet, custom profile); layers taken at the cut height"
    if row["local_hausdorff_m"] is None:
        return "no section at the cut height on either side"
    if (row["iou"] or 0) < OWN_IOU and row["local_hausdorff_m"] <= GATE_M:
        return f"junction: own IoU {row['iou']:.2f} < {OWN_IOU}: the wall's body is mostly reassigned to its partners"
    if sd.area > 0 and sd.intersection(fill_holes).area >= 0.8 * sd.area:
        return "model data: a door or window cuts this wall but its IFC opening voids another wall (one host only)"
    if "end" in row["where"] and "along" not in row["where"]:
        return "junction: the regenerated wall end (standard L/T join or free end) differs from Archicad's junction"
    return "other: difference along the wall (see plot)"


def where(sd, w, f):
    """coarse location of a difference: at a wall end (join) or along the wall"""
    if sd.area < 1e-6:
        return ""
    ax = G.axis_world(w, G.scale(f))
    big = [p for p in getattr(sd, "geoms", [sd]) if p.area > 1e-4]
    if not big or ax is None:
        return "slivers"
    ends = [Polygon(np.array(ax[0]) + 0.6 * np.array([(np.cos(t), np.sin(t)) for t in np.linspace(0, 6.28, 16)])),
            Polygon(np.array(ax[1]) + 0.6 * np.array([(np.cos(t), np.sin(t)) for t in np.linspace(0, 6.28, 16)]))]
    out = collections.Counter()
    for p in big:
        out["end" if any(e.intersects(p) for e in ends) else "along"] += round(p.area, 4)
    return ", ".join(f"{k} {v:.3f} m2" for k, v in out.items())


# ----------------------------------------------------------------------------- check 1
def classify(r, ar, af, d, iou_off, merged):
    if r is None:
        return "no closed face around the seed (room open to the exterior / missing boundary)"
    x = ar / af
    if abs(x - 1) <= 0.01:
        return "match <=1%"
    if abs(x - 1) <= 0.05:
        return "match <=5%"
    if iou_off is not None and iou_off >= 0.97 and abs(d) <= 0.15:
        return f"constant boundary offset d={d:+.3f} m (convention)"
    if x > 1.05:
        return f"larger: merged with {merged} other space seed(s) (open plan / virtual boundary)" if merged else \
            "larger: leak through a gap or missing bounding element"
    return "smaller: an extra element cuts the space or the space footprint overlaps walls"


def feet_of(f, meshes):
    sc = G.scale(f)
    return {s.id(): G.space_footprint(s, sc, meshes.get(s.id())) for s in f.by_type("IfcSpace")}


def check1_rows(f, meshes, variant):
    D = R.deriver(f, meshes, variant)
    feet = feet_of(f, meshes)
    spaces = f.by_type("IfcSpace")
    found = {s.id(): D.room(*feet[s.id()][:2]) for s in spaces if feet[s.id()][0] is not None}
    face_of = collections.Counter(id(r) for r, _ in found.values() if r is not None)
    rows = []
    for sp in spaces:
        fp, z0, src = feet[sp.id()]
        r = found.get(sp.id(), (None, None))[0]
        ar, af = (r.area if r is not None else None), (fp.area if fp is not None else None)
        d, iou_off = R.boundary_offset(r, fp)
        merged = face_of[id(r)] - 1 if r is not None else 0
        st = G.storey_of(sp)
        rows.append(dict(guid=sp.GlobalId, name=f"{sp.Name or ''} {sp.LongName or ''}".strip(),
                         storey=st.Name if st else None, z0=round(z0, 3) if z0 is not None else None,
                         area_footprint=af, area_qto=G.qto_area(sp)[0], area_rederived=ar,
                         err_vs_footprint=(ar / af - 1) if ar and af else None, iou=R.iou(r, fp), offset_d=d,
                         merged_with=merged, rect=G.rect_share(fp),
                         cls=classify(r, ar, af, d, iou_off, merged) if af else "no footprint"))
    return rows, D, feet, found


def share(rows, lim):
    return sum(1 for x in rows if x["err_vs_footprint"] is not None and abs(x["err_vs_footprint"]) <= lim)


def check1():
    out = {}
    for state, path, variants in (("delivered", G.DELIVERED, ("B",)), ("prepared", G.PREPARED, ("A", "B"))):
        f, meshes = load(path)
        for v in variants:
            rows, *_ = check1_rows(f, meshes, v)
            write_csv(f"check1_{state}_{v}.csv", rows)
            out[f"{state}_{v}"] = dict(spaces=len(rows), within_1pct=share(rows, 0.01), within_5pct=share(rows, 0.05),
                                       classes=dict(collections.Counter(x["cls"].split(" d=")[0].split(":")[0]
                                                                        for x in rows).most_common()))
            print(state, v, json.dumps(out[f"{state}_{v}"], ensure_ascii=False), flush=True)
    d, p = [{r["guid"]: r for r in csv.DictReader(open(G.OUT / n, encoding="utf-8"))}
            for n in ("check1_delivered_B.csv", "check1_prepared_B.csv")]
    ok = lambda r: r["err_vs_footprint"] not in ("", None) and abs(float(r["err_vs_footprint"])) <= 0.05  # noqa
    out["changes_B"] = dict(gained=[p[g]["name"] for g in p if ok(p[g]) and not ok(d[g])],
                            lost=[p[g]["name"] for g in p if ok(d[g]) and not ok(p[g])])
    spike = json.loads((SPIKE_OUT / "check1_tuwien_B.json").read_text(encoding="utf-8"))
    out["spike_tuwien_B"] = dict(within_1pct=spike["vs_footprint_1pct"], within_5pct=spike["vs_footprint_5pct"])
    dump("check1.json", out)
    return out


# ----------------------------------------------------------------------------- check 2 sweep
def partners(w):
    out = [(r.RelatedElement, r.RelatingConnectionType, r.RelatedConnectionType) for r in w.ConnectedTo
           if r.is_a("IfcRelConnectsPathElements")]
    return out + [(r.RelatingElement, r.RelatedConnectionType, r.RelatingConnectionType) for r in w.ConnectedFrom
                  if r.is_a("IfcRelConnectsPathElements")]


def hosted(w):
    out = []
    for v in w.HasOpenings:
        o = v.RelatedOpeningElement
        out += [o] + [r.RelatedBuildingElement for r in o.HasFillings]
    return out


def line_dist(p, a, b):
    d, v = np.asarray(b) - np.asarray(a), np.asarray(p) - np.asarray(a)
    return abs(d[0] * v[1] - d[1] * v[0]) / max(np.linalg.norm(d), 1e-12)


def rooms_at(D, spaces, feet):
    D.faces = {}
    return {s.id(): D.room(*feet[s.id()][:2])[0] if feet[s.id()][0] is not None else None for s in spaces}


def wall_section(D, ids, z):
    return unary_union([G.section_polygon(D.meshes[i], z) for i in ids if i in D.meshes])


def candidates(f, D, base, feet):
    """the regeneration audit's rule: layer-set walls with >= 1 layer-set partner, bounding >= 2 rooms that matched (<= 5 %)
    in D0, with rooms on both sides of the wall centre line"""
    sc = G.scale(f)
    good = [s for s in f.by_type("IfcSpace") if base[s.id()] is not None and feet[s.id()][0] is not None
            and abs(base[s.id()].area / feet[s.id()][0].area - 1) <= 0.05]
    out = []
    for w in f.by_type("IfcWall"):
        if G.layer_usage(w) is None or w.id() not in D.meshes:
            continue
        ps = [p for p in partners(w) if G.layer_usage(p[0]) is not None]
        if not ps or G.axis_world(w, sc) is None:
            continue
        zr = G.zrange(D.meshes[w.id()])
        adj, sides = [], set()
        nrm = G.world_matrix(w, sc)[:2, 1]
        c0 = np.array(G.axis_world(w, sc)[0]) + nrm / np.linalg.norm(nrm) * G.centre_offset(w, sc)[0]
        for s in good:
            z = D.zkey(feet[s.id()][1])
            if not zr[0] < z < zr[1]:
                continue
            r = base[s.id()]
            Pw = wall_section(D, [w.id()], z)
            if Pw.is_empty or r.distance(Pw) > 0.05:
                continue
            if r.exterior.intersection(Pw.buffer(0.03)).length > 0.5:
                adj.append(s.id())
                sides.add(float((np.array(r.representative_point().coords[0]) - c0) @ nrm) > 0)
        if len(adj) < 2 or len(sides) < 2:
            continue
        tees = sum(1 for _, mine, theirs in ps if mine == "ATPATH" and theirs in ("ATSTART", "ATEND"))
        out.append((len(hosted(w)) > 0, tees, len(adj), len(ps), w.GlobalId))
    out.sort(reverse=True)
    return out


def opening_aperture(op, host_w, D, obs_ids, sc):
    """Clear through-wall passage width (m) of `op` across `host_w`'s thickness at their mid z-overlap.
    Clips `op` to `host_w`'s solid section (so sliding past `host_w`'s end shrinks the opening) and subtracts
    every other wall in `obs_ids` (`host_w.id()` excluded)."""
    if op.id() not in D.meshes or host_w.id() not in D.meshes:
        return None
    oz0, oz1 = G.zrange(D.meshes[op.id()])
    hz0, hz1 = G.zrange(D.meshes[host_w.id()])
    z_lo, z_hi = max(oz0, hz0), min(oz1, hz1)
    if z_hi <= z_lo + 0.05:
        return None
    z = 0.5 * (z_lo + z_hi) + 1.37e-4
    hinv = np.linalg.inv(G.world_matrix(host_w, sc))
    xf = [hinv[0, 0], hinv[0, 1], hinv[1, 0], hinv[1, 1], hinv[0, 3], hinv[1, 3]]
    to_h = lambda p: shapely.Polygon() if p is None or p.is_empty else affinity.affine_transform(p, xf)  # noqa: E731
    osec = to_h(G.section_polygon(D.meshes[op.id()], z))
    hsec = to_h(wall_section(D, [host_w.id()], z))
    if osec.is_empty or hsec.is_empty:
        return None
    mid, thick = G.centre_offset(host_w, sc)
    y0, y1 = mid - 0.5 * thick, mid + 0.5 * thick
    ob = osec.intersection(shapely.box(osec.bounds[0] - 1.0, y0, osec.bounds[2] + 1.0, y1))
    if ob.is_empty:
        return None
    ox0, _, ox1, _ = ob.bounds
    if ox1 - ox0 < 0.05:
        return None
    other_ids = [i for i in obs_ids if i != host_w.id()]
    obs = to_h(wall_section(D, other_ids, z)) if other_ids else shapely.Polygon()
    ap = osec.intersection(hsec).difference(obs)
    missing = shapely.box(ox0, y0 + 0.001, ox1, y1 - 0.001).difference(ap)
    blocked = sorted((max(ox0, g.bounds[0]), min(ox1, g.bounds[2]))
                     for g in getattr(missing, "geoms", [missing]) if g.area > 1e-6)
    cur, best = ox0, 0.0
    for a, b in blocked:
        if a > cur:
            best = max(best, a - cur)
        cur = max(cur, b)
    return max(best, ox1 - cur)


def retess(D, els):
    new = {}
    for e in els:
        try:
            new[e.id()] = G.tessellate_one(e)
        except Exception:                                   # e.g. an opening without a body
            pass
    D.invalidate(list(new), new)


def trial(path, base_meshes, feet, guid, variant="B", plot_to=None):
    """move wall `guid` +0.20 m along its local +y on a fresh copy of `path`; the regeneration audit's checks"""
    f = ifcopenshell.open(str(path))
    sc = G.scale(f)
    D = R.deriver(f, dict(base_meshes), variant)
    spaces = f.by_type("IfcSpace")
    W = f.by_guid(guid)
    R0 = rooms_at(D, spaces, feet)
    ps = partners(W)
    J = [p for p, _, _ in ps]
    errs = []
    for w in [W] + J:                                         # state A: regenerate, no move
        try:
            if ifcopenshell.api.geometry.regenerate_wall_representation(f, w) is None:
                errs.append(f"{w.Name}: returned None")
        except Exception as ex:
            errs.append(f"{w.Name}: {type(ex).__name__}: {ex}"[:200])
    retess(D, [W] + J)
    RA = rooms_at(D, spaces, feet)
    zW = D.zkey(next(feet[s.id()][1] for s in spaces if RA[s.id()] is not None
                     and RA[s.id()].distance(wall_section(D, [W.id()], D.zkey(feet[s.id()][1]))) < 0.05))
    axW_A = G.axis_world(W, sc)
    m = upl.get_local_placement(W.ObjectPlacement)
    n = m[:3, 1].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    host = hosted(W)
    pos_A = {e.id(): G.world_matrix(e, sc)[:3, 3].copy() for e in host}
    secA = {e.id(): wall_section(D, [e.id()], zW) for e in [W] + J}
    all_w_ids = [e.id() for e in f.by_type("IfcWall") if e.id() in D.meshes]
    wj_ids = {e.id() for e in [W] + J}
    cand_ops = [(r.RelatedOpeningElement, hw) for hw in [W] + J for r in hw.HasOpenings]

    def measure_apertures():
        out = {}
        for o, hw in cand_ops:
            if o.id() not in D.meshes:
                continue
            ov = D.meshes[o.id()][0]
            ob = shapely.box(ov[:, 0].min() - 0.5, ov[:, 1].min() - 0.5, ov[:, 0].max() + 0.5, ov[:, 1].max() + 0.5)
            obs_ids = [wid for wid in all_w_ids if wid != hw.id() and (wid in wj_ids or shapely.box(
                D.meshes[wid][0][:, 0].min(), D.meshes[wid][0][:, 1].min(),
                D.meshes[wid][0][:, 0].max(), D.meshes[wid][0][:, 1].max()).intersects(ob))]
            out[o.GlobalId] = (opening_aperture(o, hw, D, obs_ids, sc), o, hw)
        return out

    ap_A = measure_apertures()
    zr = G.zrange(D.meshes[W.id()])
    secA_z = {z: wall_section(D, [W.id()], z).buffer(0) for z in      # W's A section at every room cut, saved
              {D.zkey(feet[s.id()][1]) for s in spaces if feet[s.id()][1] is not None} if zr[0] < z < zr[1]}
    m[:3, 3] += n * (MOVE / sc)                               # state B: move, regenerate again
    ifcopenshell.api.geometry.edit_object_placement(f, product=W, matrix=m, is_si=False,
                                                    should_transform_children=True)
    for w in [W] + J:
        try:
            ifcopenshell.api.geometry.regenerate_wall_representation(f, w)
        except Exception as ex:
            errs.append(f"B {w.Name}: {type(ex).__name__}: {ex}"[:200])
    retess(D, [W] + J + host)
    ap_B = measure_apertures()
    aperture_drops = []
    for oid, (wa, o, hw) in ap_A.items():
        wb = ap_B.get(oid, (None,))[0]
        if wa is not None and (wb is None or wa - wb > APERTURE_DROP_TOL):
            wb_val = 0.0 if wb is None else wb
            aperture_drops.append(dict(
                opening=oid, host_wall=hw.GlobalId, hosted_by_W=(hw.GlobalId == W.GlobalId),
                fillings=[dict(guid=r.RelatedBuildingElement.GlobalId, cls=r.RelatedBuildingElement.is_a(),
                               name=r.RelatedBuildingElement.Name,
                               overall_width=getattr(r.RelatedBuildingElement, "OverallWidth", None))
                          for r in o.HasFillings],
                before_m=round(wa, 4), after_m=round(wb_val, 4), drop_m=round(wa - wb_val, 4)))
    # B seeds: inside the A room and outside the moved wall (the footprint seed of a room narrower than
    # ~0.4 m + MOVE falls inside the moved wall; the regeneration audit's check had this flaw)
    D.faces = {}
    RB = {}
    for s in spaces:
        if feet[s.id()][0] is None:
            RB[s.id()] = None
            continue
        seed = None
        if RA[s.id()] is not None:
            free = RA[s.id()].difference(wall_section(D, [W.id()], D.zkey(feet[s.id()][1])).buffer(0.02))
            if not free.is_empty:
                seed = max(getattr(free, "geoms", [free]), key=lambda p: p.area).representative_point()
        RB[s.id()] = D.room(*feet[s.id()][:2], seed=seed)[0]
    axW_B = G.axis_world(W, sc)
    joins = []
    end = {"ATSTART": 0, "ATEND": 1}
    for p, mine, theirs in ps:
        ax = G.axis_world(p, sc)
        if ax is None:
            continue
        # the NAMED end of the wall that ends, against the FINITE other wall (axis segment and B body section)
        d = []
        if mine in end and theirs in end:                     # L: the two named ends coincide at the corner
            d.append(float(np.linalg.norm(np.subtract(axW_B[end[mine]], ax[end[theirs]]))))
        elif mine in end:                                     # T: W's end on p's finite axis and on p's body
            q = np.array(axW_B[end[mine]])
            d += [P.seg_dist(q, np.array(ax[0]), np.array(ax[1]))[0],
                  wall_section(D, [p.id()], zW).distance(shapely.Point(q))]
        elif theirs in end:                                   # T: p's end on W's finite axis and on W's body
            q = np.array(ax[end[theirs]])
            d += [P.seg_dist(q, np.array(axW_B[0]), np.array(axW_B[1]))[0],
                  wall_section(D, [W.id()], zW).distance(shapely.Point(q))]
        joins.append(dict(wall=p.GlobalId, name=p.Name, on_W=mine, on_partner=theirs, end_to_moved_axis_m=max(d)))
    mid, _ = G.centre_offset(W, sc)
    c0 = np.array(axW_A[0]) + n[:2] * mid                     # sides from the centre line, not the axis
    rows = []
    for s in spaces:
        a, b, r0 = RA[s.id()], RB[s.id()], R0[s.id()]
        if (a is None and b is None) or feet[s.id()][1] is None:
            continue
        z = D.zkey(feet[s.id()][1])
        if not zr[0] < z < zr[1]:
            continue
        PAz = secA_z[z]                                       # A section saved before the move (independent)
        Lp = Lm = 0.0
        if a is not None and a.distance(PAz) <= 0.05:
            # each straight contact segment, signed by its side of the centre line and weighted by its length
            # projected on the wall direction (a room wrapping a wall stub touches both faces and the end face in
            # one piece; an end face moves no area)
            seg = a.exterior.intersection(PAz.buffer(0.005))
            tw = np.array((-n[1], n[0]))
            for g in getattr(seg, "geoms", [seg]):
                if g.geom_type != "LineString":
                    continue
                c = np.asarray(g.coords)[:, :2]
                for p, q in zip(c[:-1], c[1:]):
                    proj = abs(float((q - p) @ tw))
                    if (0.5 * (p + q) - c0) @ n[:2] > 0:
                        Lp += proj
                    else:
                        Lm += proj
        L = Lp + Lm
        exp = -MOVE * (Lp - Lm) if L > 0 else 0.0
        dA = (b.area if b is not None else np.nan) - (a.area if a is not None else np.nan)
        rows.append(dict(guid=s.GlobalId, name=f"{s.Name or ''} {s.LongName or ''}".strip(), bounds_W=L > 0,
                         shared_len=L, expected_dA=exp, dA=float(dA), ratio=float(dA / exp) if exp else None,
                         drift_A_vs_D0=float(a.area - r0.area) if a is not None and r0 is not None else None,
                         area_A=a.area if a is not None else None))
    moved = [dict(el=f"{e.is_a()} {e.Name}", along_n=float((G.world_matrix(e, sc)[:3, 3] - pos_A[e.id()])[:2] @ n[:2]))
             for e in host]
    if plot_to is not None:
        plot(plot_to, W, secA, {e.id(): wall_section(D, [e.id()], zW) for e in [W] + J}, RA, RB,
             [s for s in spaces if feet[s.id()][1] is not None and D.zkey(feet[s.id()][1]) == zW])
    return dict(wall=W.GlobalId, name=W.Name, type=(W.IsTypedBy[0].RelatingType.Name if W.IsTypedBy else None),
                layers=len(G.layer_usage(W).ForLayerSet.MaterialLayers), regen_errors=errs, joins=joins,
                rooms=rows, hosted_moved=moved, aperture_drops=aperture_drops)


def verdict(r):
    adj = [x for x in r["rooms"] if x["bounds_W"] and x["shared_len"] > 0.5]
    other = [x for x in r["rooms"] if not x["bounds_W"]]
    changed = [x for x in other if not abs(x["dA"]) <= 1e-4]           # NaN counts as changed
    drops = len(r.get("aperture_drops", []))
    v = dict(joins_land=all(j["end_to_moved_axis_m"] <= 1e-3 for j in r["joins"]),
             rooms_ok=sum(1 for x in adj if x["ratio"] and abs(x["ratio"] - 1) <= 0.05), rooms=len(adj),
             others_changed=len(changed), hosted_ok=sum(1 for x in r["hosted_moved"] if abs(x["along_n"] - MOVE) < 1e-6),
             hosted=len(r["hosted_moved"]), regen_errors=len(r["regen_errors"]),
             aperture_drops=drops, openings_clear=drops == 0)
    v["geom_pass"] = v["joins_land"] and v["rooms_ok"] == v["rooms"] and not v["others_changed"] and \
        v["hosted_ok"] == v["hosted"] and not v["regen_errors"]
    v["full_pass"] = v["geom_pass"] and v["openings_clear"]
    return v


def plot(path, W, secA, secB, RA, RB, spaces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    box = unary_union(list(secA.values())).envelope.buffer(4)
    fig, axs = plt.subplots(1, 2, figsize=(16, 8))
    for ax, secs, Rm, ttl in ((axs[0], secA, RA, "A: regenerated, no move"), (axs[1], secB, RB, "B: moved +0.20 m")):
        for s in spaces:
            r = Rm[s.id()]
            if r is not None and r.intersects(box) and r.area < 4 * box.area:
                ax.fill(*r.exterior.xy, alpha=0.25)
                ax.text(*r.representative_point().coords[0], f"{(s.LongName or s.Name or '')[:12]}\n{r.area:.2f}",
                        fontsize=6)
        for i, g in secs.items():
            for p in getattr(g, "geoms", [g]):
                if p.geom_type == "Polygon":
                    ax.fill(*p.exterior.xy, color="tab:red" if i == W.id() else "k", alpha=0.6)
        ax.set_xlim(box.bounds[0], box.bounds[2])
        ax.set_ylim(box.bounds[1], box.bounds[3])
        ax.set_aspect("equal")
        ax.set_title(ttl)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def sweep(variant="B"):
    t0 = time.time()
    f, meshes = load(G.PREPARED)
    rows, D, feet, found = check1_rows(f, meshes, variant)
    base = {k: v[0] for k, v in found.items()}
    for s in f.by_type("IfcSpace"):
        base.setdefault(s.id(), None)
    cands = candidates(f, D, base, feet)
    print("candidates", len(cands), flush=True)
    (G.OUT / "sweep_png").mkdir(parents=True, exist_ok=True)
    res = []
    for c in cands:
        guid = c[-1]
        try:
            r = trial(G.PREPARED, meshes, feet, guid, variant)
        except Exception as ex:
            res.append(dict(wall=guid, error=f"{type(ex).__name__}: {ex}"[:300]))
            continue
        v = verdict(r)
        if not v["full_pass"]:
            trial(G.PREPARED, meshes, feet, guid, variant, plot_to=G.OUT / "sweep_png" / f"{guid}.png")
        res.append(dict(r, verdict=v))
        print(json.dumps(dict(wall=guid, name=r["name"], **v), ensure_ascii=False), flush=True)
    spike = spike_sweep()
    ok = [x for x in res if "verdict" in x]
    elig_path = C.ELIG          # edit admission: eligibility.py (gate + E1-E4)
    elig = json.loads(elig_path.read_text(encoding="utf-8"))["walls"] if elig_path.exists() else {}
    adm = [x for x in ok if elig.get(x["wall"], {}).get("editable")]
    rec_sha = json.loads(G.RECORD.read_text(encoding="utf-8"))["prepared"]["sha256"] if G.RECORD.exists() else None
    S = dict(variant=variant, prepared_sha256=rec_sha, candidates=len(cands), errors=len(res) - len(ok),
             geom_pass=sum(x["verdict"]["geom_pass"] for x in ok),
             aperture_flagged=sum(not x["verdict"]["openings_clear"] for x in ok),
             full_pass=sum(x["verdict"]["full_pass"] for x in ok), joins_land=sum(x["verdict"]["joins_land"] for x in ok),
             all_rooms_ok=sum(x["verdict"]["rooms_ok"] == x["verdict"]["rooms"] for x in ok),
             rooms=f'{sum(x["verdict"]["rooms_ok"] for x in ok)}/{sum(x["verdict"]["rooms"] for x in ok)}',
             others_unchanged=sum(not x["verdict"]["others_changed"] for x in ok),
             hosted=f'{sum(x["verdict"]["hosted_ok"] for x in ok)}/{sum(x["verdict"]["hosted"] for x in ok)}',
             admitted=len(adm), admitted_geom_pass=sum(x["verdict"]["geom_pass"] for x in adm),
             admitted_aperture_flagged=sum(not x["verdict"]["openings_clear"] for x in adm),
             admitted_full_pass=sum(x["verdict"]["full_pass"] for x in adm),
             not_admitted_full_pass=sum(x["verdict"]["full_pass"] for x in ok if x not in adm),
             spike=dict(candidates=len(spike), full_pass=sum(s["pass"] for s in spike.values())),
             candidates_common=len(set(spike) & {x["wall"] for x in res}),
             spike_failures_now=[dict(wall=g, name=s["name"], now=next((("pass" if x["verdict"]["full_pass"] else "fail")
                                                                     for x in ok if x["wall"] == g), "not a candidate"))
                                 for g, s in spike.items() if not s["pass"]],
             seconds=round(time.time() - t0, 1))
    dump("sweep.json", dict(summary=S, trials=res))
    print(json.dumps(S, ensure_ascii=False), flush=True)
    return S


def spike_sweep():
    """the regeneration audit's TU Wien sweep (out/check2_tuwien_all.json, step ids of the delivered file) -> {guid: pass}"""
    fd = ifcopenshell.open(str(G.DELIVERED))
    out = {}
    for x in json.loads((SPIKE_OUT / "check2_tuwien_all.json").read_text(encoding="utf-8")):
        if "error" in x:
            continue
        ok = all(j[2] <= 1e-3 for j in x["joins"]) and x["rooms_ok"] == x["rooms"] and not x["others_changed"] \
            and x["hosted_ok"] == x["hosted"] and not x["regen_errors"]
        out[fd.by_id(x["id"]).GlobalId] = dict(name=x["wall"], **{"pass": ok})
    return out


# ----------------------------------------------------------------------------- join inference calibration
def calibrate():
    """hardened inference vs RWTH's declared IfcRelConnectsPathElements (regeneration audit: P 0.953 / R 0.841)"""
    path = C.MODELS / "rwth" / "FM_ARC_DigitalHub_with_SB_v1.ifc"
    f = ifcopenshell.open(str(path))
    sc = G.scale(f)
    walls = list(f.by_type("IfcWall"))
    meshes = G.tessellate(f, walls)
    bu = {w.id(): b for w in walls if (b := P.wall_buildup(w, meshes, None, sc)) is not None
          and not any(x.startswith("axis not along") for x in b["flags"])}
    rrecs = P.centre_records(f, bu, sc)
    for r_ in rrecs:
        r_["sec_ids"], r_["meshes"] = [r_["w"].id()], meshes
    acc, dropped = P.infer_joins(rrecs)
    inf = {frozenset((A.id(), B.id())): P.kind(ta, tb) for A, ta, B, tb, _ in acc}
    tru = {}
    for r in f.by_type("IfcRelConnectsPathElements"):
        k = frozenset((r.RelatingElement.id(), r.RelatedElement.id()))
        if len(k) == 2 and k <= set(bu):
            tru.setdefault(k, P.kind(r.RelatingConnectionType, r.RelatedConnectionType))
    tp = set(inf) & set(tru)
    dropped_true = sum(1 for A, _, B, _, _, why in dropped if frozenset((A.id(), B.id())) in set(tru) - tp
                       and not why.startswith("downgraded"))
    S = dict(model="RWTH DigitalHub (SB v1)", walls=len(bu), inferred=len(inf), declared=len(tru), true_positive=len(tp),
             precision=round(len(tp) / max(len(inf), 1), 3), recall=round(len(tp) / max(len(tru), 1), 3),
             same_kind=f"{sum(inf[k] == tru[k] for k in tp)}/{len(tp)}", dropped_one_partner_rule=len(dropped),
             dropped_that_were_declared=dropped_true,
             missed_kinds=dict(collections.Counter(tru[k] for k in set(tru) - tp)),
             spike=json.loads((SPIKE_OUT / "join_inference.json").read_text(encoding="utf-8"))["rwth"])
    dump("calibrate_rwth.json", S)
    print(json.dumps(S), flush=True)
    return S


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"fidelity": fidelity, "check1": check1, "sweep": sweep, "calibrate": calibrate}[sys.argv[1]]()
