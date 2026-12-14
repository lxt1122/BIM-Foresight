"""TU Wien edit mining -> AUDIT_OUT/tuwien/candidates_tw.json, rejected_tw.csv (offline, no model calls).

  python supplementary/real_model_audit/mining/mine.py [--procs N]

Settings:
R7 <= 8.0 m, EG exit = main entrance, route through any space; magnitudes {0.10 ... 1.00} m in both directions;
mined families R3 (corridor_width), R4 (room_area), R7 (route_distance); R5 only if a case passes every gate.

Edit: rigid move of one candidate wall (editable, or E2-only) along its layer-set normal (local +y) by sign x
magnitude; the wall and its joined partners are regenerated (ifcopenshell regenerate_wall_representation), hosted
openings move with it, every space on the wall's storey is re-derived (rules.space_deriver, seeded inside its
rest polygon and outside the moved wall) and every check on that storey is re-run (rules.run_checks). Checks on
other storeys cannot change and keep their rest values.

Fixed scan order: walls sorted by GlobalId, then magnitude ascending, then sign (+1, -1). Every candidate is logged
in out/rejected_tw.csv with the first gate it fails, or "selected". Screening: probe trials at 0.20, 0.50 and
1.00 m per wall and sign; a magnitude that is not a probe is tried only when the piecewise-linear interpolation of
the probes predicts a damaging flip or a control target near the required margins (tolerance 0.05 m / 0.15 m2);
otherwise it is rejected as "screen".

Gates (all required):
  1 purity and geometry: 1-3 status changes, all pass -> fail, all in one mined family and one hop class, each flip
    margin >= 0.01 m / 0.05 m2 AND inside the MR48 bank's flip-margin range for that family (Probe H and
    extension records); d>=3 also needs native_hops >= 3; geometry as check 2: joins land, bounded rooms change by the expected
    area (5 %), no other space changes, hosted elements moved exactly, no regeneration error.
    Controls: 0 status changes in any family; a target check of the same family and hop class whose margin moves
    toward the threshold and ends in (0.01, 0.08].
  2 openings_clear: no door/window hosted by the wall or a regenerated partner loses more than 2 mm of aperture.
  3 room_area_margin_ok: for room_area flips / targets, the room's prepared-vs-delivered area error < the margin.
  4 E4: the same status changes under every layer-priority map (eligibility.E4_PRIORITY_MAPS), for walls whose own
    or partner junction is E4.
  5 E2 answer-invariance: for each ambiguous join end (prepare.joins_dropped: a downgraded L or a dropped second
    candidate) between walls of [W] + partners whose junction lies within 0.50 m of W, the status changes are the
    same under each alternative (as written / restored L or the dropped candidate / no join); <= 16 combinations.
Selection: one damaging item per slot = (family, hop class, plan position of the flipped subjects), where EG / OG1 /
DG1 copies of a plan position collapse (stacked-storey rule); at most 24. Each damaging item gets the first control
in scan order on another wall, same family and hop class, same magnitude if one exists (else the nearest, flagged).
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import csv
import glob
import itertools
import json
import math
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
import eligibility as E  # noqa: E402
from bimforesight.benchmark.twp import geom as G  # noqa: E402
from bimforesight.benchmark.twp import prepare as P  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402
import thresholds as T  # noqa: E402
import validate as V  # noqa: E402

import ifcopenshell  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.util.placement as upl  # noqa: E402

MAGS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)
SIGNS = (1, -1)
PROBES = (0.20, 0.50, 1.00)
MINED = ("corridor_width", "room_area", "route_distance", "route_oib", "travel_adb")
OPTIONAL = ("window_ratio",)
UNIT = dict(corridor_width="m", room_area="m2", route_distance="m", route_oib="m", travel_adb="m",
            window_ratio="ratio", door_width="m",
            opening_fit="m", egress="count")
MIN_FLIP = dict(m=0.01, m2=0.05, ratio=0.005, count=0.5)
CTRL = (0.01, 0.08)
SCREEN_TOL = dict(m=0.05, m2=0.15, ratio=0.005)
E2_RADIUS = 0.50
E2_CAP = 16
MAX_ITEMS = 24
MECH = {("corridor_width", "d<=1"): "corridor_narrowing", ("room_area", "d<=1"): "room_shrink",
        ("window_ratio", "d<=1"): "room_enlarge", ("route_distance", "d<=1"): "room_side",
        ("route_distance", "d=2"): "circulation_hub", ("route_distance", "d>=3"): "multi_space_chain",
        ("route_oib", "d<=1"): "entrance_to_stair", ("travel_adb", "d<=1"): "room_side",
        ("travel_adb", "d=2"): "dwelling_hub", ("travel_adb", "d>=3"): "dwelling_chain"}
HOP_ORDER = ("d<=1", "d=2", "d>=3")
CAND = G.OUT / "candidates_tw.json"
REJ = G.OUT / "rejected_tw.csv"


def mr48_ranges():
    """flip-margin range per family over the MR48 bank (Probe H + probe_hx damaging records)"""
    rng = collections.defaultdict(list)
    for p in glob.glob(str(C.T.DATA / "mr48" / "bank" / "*.json")) + \
            glob.glob(str(C.T.DATA / "hx" / "bank" / "*.json")):
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        fam = {a: l["family"] for a, l in (r.get("flip_labels") or {}).items()}
        for a, m in (r.get("flip_margins") or {}).items():
            rng[fam[a]].append(float(m))
    return {k: (min(v), max(v), len(v)) for k, v in rng.items()}


# ----------------------------------------------------------------------------- base state (one per process)
class Base:
    def __init__(self, ruleset="MR48"):
        self.ruleset = ruleset
        self.f, self.meshes = V.load(G.PREPARED)
        self.sc = G.scale(self.f)
        self.cur = json.loads(T.ROOMS.read_text(encoding="utf-8"))
        self.roles = T.roles_from_curated(self.cur)
        self.feet = V.feet_of(self.f, self.meshes)
        self.D = RT.space_deriver(self.f, self.meshes)
        self.gid = {s.GlobalId: s for s in self.f.by_type("IfcSpace")}
        self.z, self.poly = {}, {}
        for g, s in self.gid.items():
            if self.feet[s.id()][0] is None:
                continue
            self.z[g] = self.D.zkey(self.feet[s.id()][1])
            self.poly[g] = self.D.room(*self.feet[s.id()][:2])[0]
        self.lines = dict(self.D.lines)
        self.snap = RT.snapshot_from_ifc(self.f, self.meshes, self.D, self.feet, set(self.roles))
        convs, self.entrances, _ = T.conventions(self.snap, self.roles)
        self.exits = convs["EG_main_entrance"]
        self.cfg = T.make_cfg(self.f, self.snap, self.roles, ruleset)
        self.res = RT.run_checks(self.snap, self.cfg)
        self.bw = {g: set(RT.bounding_walls(self.snap, g)) for g in self.snap.spaces}
        self.adj = RT.native_graph(self.f)
        self.elig = json.loads(T.ELIG.read_text(encoding="utf-8"))
        self.area_err = {r["guid"]: r["area_err_vs_delivered_m2"] for r in self.elig["rooms"]}
        self.cand = T.candidate_walls(self.elig)
        self.record = json.loads(G.RECORD.read_text(encoding="utf-8"))
        self._before = {}

    def cfg_for(self, roles):
        return dataclasses.replace(self.cfg, roles=roles)

    def storey_roles(self, storeys):
        return {g: r for g, r in self.roles.items() if self.snap.spaces[g].storey in storeys}

    def before(self, storeys):
        k = frozenset(storeys)
        if k not in self._before:
            self._before[k] = RT.run_checks(self.snap, self.cfg_for(self.storey_roles(storeys)))
        return self._before[k]


B = None


def _init(ruleset="MR48"):
    global B
    B = Base(ruleset)


# ----------------------------------------------------------------------------- one edit
def ambiguous_ends(base, guid):
    """joins_dropped records (deduplicated per wall pair) between walls of [W] + partners, junction within 0.50 m of W"""
    W = base.f.by_guid(guid)
    group = {guid} | {p.GlobalId for p, _, _ in V.partners(W)}
    secW = base.snap.walls[guid].section if guid in base.snap.walls else None
    out, seen = [], set()
    for d in base.record["joins_dropped"]:
        pair = frozenset((d["relating"], d["related"]))
        if not pair & group or pair in seen:
            continue
        wa = base.f.by_guid(d["relating"])
        ax = G.axis_world(wa, base.sc)
        if ax is None or secW is None:
            continue
        jp = shapely.Point(ax[0] if d["relating_type"] == "ATSTART" else ax[1])
        if secW.distance(jp) > E2_RADIUS:
            continue
        seen.add(pair)
        out.append(d)
    return out


def _rel_between(f, a, b):
    for r in f.by_type("IfcRelConnectsPathElements"):
        if {r.RelatingElement.GlobalId, r.RelatedElement.GlobalId} == {a, b}:
            return r
    return None


def _rel_at_end(f, g, end):
    for r in f.by_type("IfcRelConnectsPathElements"):
        if r.RelatingElement.GlobalId == g and r.RelatingConnectionType == end:
            return r, "relating"
        if r.RelatedElement.GlobalId == g and r.RelatedConnectionType == end:
            return r, "related"
    return None, None


def apply_join_variant(f, d, option):
    """option for one ambiguous end: 'alt' (downgraded -> restore the L type on the partner; dropped -> join that
    end to the dropped candidate instead) or 'none' (disconnect that end). Returns a description or None."""
    a, at, b, bt = d["relating"], d["relating_type"], d["related"], d["related_type"]
    if d["reason"].startswith("downgraded"):
        r = _rel_between(f, a, b)
        if r is None:
            return None
        if option == "none":
            f.remove(r)
            return f"no join {a[:6]}-{b[:6]}"
        if r.RelatingElement.GlobalId == b:
            r.RelatingConnectionType = bt
        else:
            r.RelatedConnectionType = bt
        return f"restored L {a[:6]} {at} / {b[:6]} {bt}"
    r, side = _rel_at_end(f, a, at)
    if r is None:
        return None
    if option == "none":
        f.remove(r)
        return f"no join at {a[:6]} {at}"
    nb = f.by_guid(b)
    if side == "relating":
        r.RelatedElement, r.RelatedConnectionType = nb, bt
    else:
        r.RelatingElement, r.RelatingConnectionType = nb, bt
    return f"{a[:6]} {at} joined to dropped candidate {b[:6]} {bt}"


def _regen(f, ws, errs, tag):
    for w in ws:
        try:
            if ifcopenshell.api.geometry.regenerate_wall_representation(f, w) is None:
                errs.append(f"{tag} {w.GlobalId}: returned None")
        except Exception as ex:                             # noqa: BLE001
            errs.append(f"{tag} {w.GlobalId}: {type(ex).__name__}: {ex}"[:200])


def _space_polys(base, D, gs, seeds=None):
    D.faces = {}
    out = {}
    for g in gs:
        s = base.gid[g]
        out[g] = D.room(*base.feet[s.id()][:2], seed=(seeds or {}).get(g))[0]
    return out


def _results(snap, cfg):
    return {k: dict(family=r["family"], subject=r["subject"], passed=r["passed"], value=r["value"],
                    margin=r["margin"], threshold=r["threshold"], sense=r["sense"],
                    direct_inputs=r["direct_inputs"], path=r.get("path"), spaces=r.get("spaces"))
            for k, r in RT.run_checks(snap, cfg).items()}


def trial(guid, delta, variants=(), pmap=None):
    """move wall `guid` by `delta` (m, signed, along its layer-set +y) on a fresh copy of the prepared IFC"""
    base = B
    f = ifcopenshell.open(str(G.PREPARED))
    sc = G.scale(f)
    W = f.by_guid(guid)
    notes = []
    if pmap:
        scope = {W.GlobalId: W}
        for p, _, _ in V.partners(W):
            scope[p.GlobalId] = p
            for pp, _, _ in V.partners(p):
                scope[pp.GlobalId] = pp
        for w_ in scope.values():
            u = G.layer_usage(w_)
            if u is not None:
                for lay in u.ForLayerSet.MaterialLayers:
                    lay.Priority = E.priority_for(lay.Material.Name, pmap)
    for d, opt in variants:
        notes.append(apply_join_variant(f, d, opt))
    ps = V.partners(W)
    J = [p for p, _, _ in ps]
    extra = {g for d, _ in variants for g in (d["relating"], d["related"])} - {W.GlobalId} - {p.GlobalId for p in J}
    J_regen = J + [f.by_guid(g) for g in sorted(extra)]       # third walls whose join a variant changed
    D = RT.space_deriver(f, dict(base.meshes))
    D.lines = dict(base.lines)
    errs = []
    zr = G.zrange(base.meshes[W.id()])
    aff_all = [g for g, z in base.z.items() if zr[0] < z < zr[1]]
    storeys = sorted({base.snap.spaces[g].storey for g in aff_all if g in base.roles})
    roles_s = base.storey_roles(storeys)
    if pmap or variants:                                    # the variant's own rest state
        _regen(f, [W] + J_regen, errs, "A")
        V.retess(D, [W] + J_regen)
        polyA = _space_polys(base, D, aff_all)
        snapA = RT.snapshot_from_ifc(f, D.meshes, D, base.feet, set(g for g in aff_all if g in base.roles))
        snapA = RT.Snapshot(snapA.walls, snapA.openings, {**base.snap.spaces, **snapA.spaces}, snapA.virtuals)
        before = _results(snapA, base.cfg_for(roles_s))
    else:
        polyA = {g: base.poly[g] for g in aff_all}
        before = {k: dict(family=r["family"], subject=r["subject"], passed=r["passed"], value=r["value"],
                          margin=r["margin"], threshold=r["threshold"], sense=r["sense"],
                          direct_inputs=r["direct_inputs"], path=r.get("path"), spaces=r.get("spaces"))
                  for k, r in base.before(storeys).items()}
    host = V.hosted(W)
    pos_A = {e.id(): G.world_matrix(e, sc)[:3, 3].copy() for e in host}
    zs = sorted({base.z[g] for g in aff_all})
    secA = {z: V.wall_section(D, [W.id()], z).buffer(0) for z in zs}
    zW = next((z for z in zs if not secA[z].is_empty), None)
    cand_ops = [(r.RelatedOpeningElement, hw) for hw in [W] + J for r in hw.HasOpenings]
    all_w = [e.id() for e in f.by_type("IfcWall") if e.id() in D.meshes]
    wj = {e.id() for e in [W] + J}

    def apertures():
        out = {}
        for o, hw in cand_ops:
            if o.id() not in D.meshes:
                continue
            ov = D.meshes[o.id()][0]
            ob = shapely.box(ov[:, 0].min() - 0.5, ov[:, 1].min() - 0.5, ov[:, 0].max() + 0.5, ov[:, 1].max() + 0.5)
            obs = [i for i in all_w if i != hw.id() and (i in wj or shapely.box(
                D.meshes[i][0][:, 0].min(), D.meshes[i][0][:, 1].min(), D.meshes[i][0][:, 0].max(),
                D.meshes[i][0][:, 1].max()).intersects(ob))]
            out[o.GlobalId] = V.opening_aperture(o, hw, D, obs, sc)
        return out

    apA = apertures()
    m = upl.get_local_placement(W.ObjectPlacement)
    n = m[:3, 1].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    axA = G.axis_world(W, sc)
    m[:3, 3] += n * (delta / sc)
    ifcopenshell.api.geometry.edit_object_placement(f, product=W, matrix=m, is_si=False,
                                                    should_transform_children=True)
    _regen(f, [W] + J_regen, errs, "B")
    V.retess(D, [W] + J_regen + host)
    apB = apertures()
    drops = {k: round(a - (apB.get(k) or 0.0), 4) for k, a in apA.items()
             if a is not None and (apB.get(k) is None or a - apB[k] > V.APERTURE_DROP_TOL)}
    secB = {z: V.wall_section(D, [W.id()], z) for z in zs}
    seeds = {}
    for g in aff_all:
        if polyA.get(g) is None:
            continue
        free = polyA[g].difference(secB[base.z[g]].buffer(0.02))
        if not free.is_empty:
            seeds[g] = max(getattr(free, "geoms", [free]), key=lambda p: p.area).representative_point()
    polyB = _space_polys(base, D, aff_all, seeds)
    snapB = RT.snapshot_from_ifc(f, D.meshes, D, base.feet, set(g for g in aff_all if g in base.roles), seeds=seeds)
    merged = RT.Snapshot(snapB.walls, snapB.openings, {**base.snap.spaces, **snapB.spaces}, snapB.virtuals)
    after = _results(merged, base.cfg_for(roles_s))
    # geometry (check 2, generalized to delta)
    axB = G.axis_world(W, sc)
    end = {"ATSTART": 0, "ATEND": 1}
    jl = []
    for p, mine, theirs in ps:
        ax = G.axis_world(p, sc)
        if ax is None or zW is None:
            continue
        dd = []
        if mine in end and theirs in end:
            dd.append(float(np.linalg.norm(np.subtract(axB[end[mine]], ax[end[theirs]]))))
        elif mine in end:
            q = np.array(axB[end[mine]])
            dd += [P.seg_dist(q, np.array(ax[0]), np.array(ax[1]))[0],
                   V.wall_section(D, [p.id()], zW).distance(shapely.Point(q))]
        elif theirs in end:
            q = np.array(ax[end[theirs]])
            dd += [P.seg_dist(q, np.array(axB[0]), np.array(axB[1]))[0],
                   V.wall_section(D, [W.id()], zW).distance(shapely.Point(q))]
        if dd:
            jl.append(max(dd))
    mid, _ = G.centre_offset(W, sc)
    c0 = np.array(axA[0]) + n[:2] * mid
    tw = np.array((-n[1], n[0]))
    rooms_bad, others = [], []
    for g in aff_all:
        a, b = polyA.get(g), polyB.get(g)
        if a is None and b is None:                         # open spaces (terraces) have no polygon either way
            continue
        z = base.z[g]
        bounded = a is not None and (a.distance(secA[z]) <= 0.05 or (b is not None and b.distance(secB[z]) <= 0.05))
        dA = (b.area if b is not None else math.nan) - (a.area if a is not None else math.nan)
        if not bounded:
            if not abs(dA) <= 1e-4:
                others.append(g)
            continue
        Lp = Lm = 0.0
        seg = a.exterior.intersection(secA[z].buffer(0.005))
        for gg in getattr(seg, "geoms", [seg]):
            if gg.geom_type != "LineString":
                continue
            c = np.asarray(gg.coords)[:, :2]
            for p_, q_ in zip(c[:-1], c[1:]):
                proj = abs(float((q_ - p_) @ tw))
                if (0.5 * (p_ + q_) - c0) @ n[:2] > 0:
                    Lp += proj
                else:
                    Lm += proj
        if Lp + Lm > 0.5:
            exp = -delta * (Lp - Lm)
            if not (exp and abs(dA / exp - 1) <= 0.05) and not (abs(exp) < 1e-9 and abs(dA) <= 1e-4):
                rooms_bad.append((g, round(float(dA), 4), round(float(exp), 4)))
    moved_bad = [e.GlobalId for e in host
                 if abs(float((G.world_matrix(e, sc)[:3, 3] - pos_A[e.id()])[:2] @ n[:2]) - delta) > 1e-6]
    changes = sorted(k for k in set(before) | set(after)
                     if (k in before) != (k in after) or before[k]["passed"] != after[k]["passed"])
    geom = dict(joins_land=all(x <= 1e-3 for x in jl), join_miss_m=round(max(jl), 4) if jl else 0.0,
                rooms_bad=rooms_bad, others_changed=others, hosted_bad=moved_bad, regen_errors=errs)
    geom["ok"] = geom["joins_land"] and not rooms_bad and not others and not moved_bad and not errs
    return dict(guid=guid, delta=delta, dxdy=[round(float(n[0] * delta), 4), round(float(n[1] * delta), 4)],
                storeys=storeys, partners=[p.GlobalId for p in J], hosted=[e.GlobalId for e in host],
                changes=changes, before=before, after=after, geom=geom, drops=drops, notes=notes)


def run_trial(args):
    guid, delta = args
    t0 = time.time()
    try:
        r = trial(guid, delta)
    except Exception as ex:                                 # noqa: BLE001
        r = dict(guid=guid, delta=delta, error=f"{type(ex).__name__}: {ex}"[:300])
    r["seconds"] = round(time.time() - t0, 2)
    return r


def run_variant(args):
    guid, delta, variants, pmap = args
    try:
        r = trial(guid, delta, variants, pmap)
        return dict(changes=r["changes"], errors=r["geom"]["regen_errors"], notes=r["notes"])
    except Exception as ex:                                 # noqa: BLE001
        return dict(changes=None, errors=[f"{type(ex).__name__}: {ex}"[:300]], notes=[])


# ----------------------------------------------------------------------------- classification
def slack(r):
    """signed distance to the threshold, positive on the passing side"""
    if r is None or r["value"] is None:
        return None
    return r["value"] - r["threshold"] if r["sense"] == ">=" else r["threshold"] - r["value"]


def hop_of(base, wall, cid, res):
    r = base.res.get(cid) or res
    op = base.snap.openings.get(r["subject"])
    if op is not None:                                    # R1 / R2 on an opening: host = 1, a wall joined to it = 2
        host = base.snap.walls.get(op.host)
        return 1 if op.host == wall else 2 if host is not None and wall in host.joined else None
    rr = dict(family=r["family"], subject=r["subject"], spaces=r.get("spaces"))
    if rr["family"] == "route_distance" and not rr["spaces"]:
        return None
    return RT.circulation_hops(base.snap, rr, wall)


def classify(base, t, ranges, both=False, mixed=False):
    """-> (kind, info) with kind in damaging / control / reject; gates 1-3"""
    if "error" in t:
        return "reject", dict(gate="1", reason=f"trial error: {t['error']}")
    g = t["geom"]
    if not g["ok"]:
        why = [k for k in ("joins_land",) if not g[k]] + (["rooms changed off expectation"] if g["rooms_bad"] else []) \
            + (["other spaces changed"] if g["others_changed"] else []) + (["hosted moved wrong"] if g["hosted_bad"]
                                                                           else []) + \
            (["regeneration error"] if g["regen_errors"] else [])
        return "reject", dict(gate="1", reason="geometry: " + ", ".join(why))
    ch = t["changes"]
    if ch:
        if len(ch) > 3:
            return "reject", dict(gate="1", reason=f"{len(ch)} status changes (> 3)", changes=ch)
        fams = {t["before"].get(c, t["after"].get(c))["family"] for c in ch}
        if len(fams) > 1 and not mixed:
            return "reject", dict(gate="1", reason=f"mixed families {sorted(fams)}", changes=ch)
        for fam in sorted(fams):
            if mixed == "all":
                continue
            if fam not in MINED + OPTIONAL:
                return "reject", dict(gate="1", reason=f"family {fam} is not mined", changes=ch)
            if fam not in ranges:                           # §6a: flip margins must lie in the MR48 range
                return "reject", dict(gate="1", reason=f"no MR48 flip-margin range for {fam} (no {fam} flips in "
                                                       "the MR48 bank)", changes=ch)
        flips = []
        for c in ch:
            b, a = t["before"].get(c), t["after"].get(c)
            fam = (b or a)["family"]
            if b is None or a is None or (not both and (not b["passed"] or a["passed"])):
                return "reject", dict(gate="1", reason=f"{c}: not a pass -> fail flip", changes=ch)
            mg = abs(slack(a))
            lo, hi = ranges[fam][:2] if fam in ranges else (MIN_FLIP[UNIT[fam]], math.inf)
            if mg < MIN_FLIP[UNIT[fam]] or not lo - 1e-9 <= mg <= hi + 1e-9:
                return "reject", dict(gate="1", reason=f"{c}: flip margin {mg:.4f} outside [{lo:.4f}, {hi:.4f}]",
                                      changes=ch)
            h = hop_of(base, t["guid"], c, b)
            nh = RT.native_hops(base.adj, t["guid"], [b["subject"]])[0]
            flips.append(dict(check=c, family=fam, subject=b["subject"], before="pass" if b["passed"] else "fail",
                              after="pass" if a["passed"] else "fail",
                              value_before=b["value"], value_after=a["value"], threshold=a["threshold"],
                              margin=round(mg, 6), circulation_hops=h, hop_class=RT.hop_class(h), native_hops=nh))
        hcs = {x["hop_class"] for x in flips}
        if None in hcs or (len(hcs) > 1 and not mixed):
            return "reject", dict(gate="1", reason=f"hop class {sorted(map(str, hcs))} (not one class reached by the "
                                                   "wall)", changes=ch)
        hc = max(hcs, key=HOP_ORDER.index)
        if any(x["hop_class"] == "d>=3" and (x["native_hops"] or 0) < 3 for x in flips):
            return "reject", dict(gate="1", reason="d>=3 with native_hops < 3", changes=ch)
        fam = fams.pop() if len(fams) == 1 else "mixed:" + "+".join(sorted(fams))
        if t["drops"]:
            return "reject", dict(gate="2", reason=f"aperture drop {t['drops']}", changes=ch)
        for x in flips:
            if x["family"] == "room_area":
                err = base.area_err.get(x["subject"])
                if err is None or not E.room_area_margin_ok(dict(area_err_vs_delivered_m2=err), x["margin"]):
                    return "reject", dict(gate="3", reason=f"area error {err} >= margin {x['margin']}", changes=ch)
        return "damaging", dict(family=fam, hop_class=hc, flips=flips,
                                hop_classes=sorted({x["hop_class"] for x in flips}, key=HOP_ORDER.index))
    # control: no status change; a mined target moving toward its threshold into (0.01, 0.08]
    targets = []
    for c, a in t["after"].items():
        b = t["before"].get(c)
        if b is None or a["family"] not in MINED + OPTIONAL or a["family"] not in ranges:
            continue
        s0, s1 = slack(b), slack(a)
        toward_pass = both and s0 is not None and s1 is not None and s0 < 0 and             -CTRL[1] <= s1 < -CTRL[0] and abs(s1) < abs(s0) - 1e-9          # failing side, approaching
        if s0 is None or s1 is None or not ((CTRL[0] < s1 <= CTRL[1] and s1 < s0 - 1e-9) or toward_pass):
            continue
        if a["family"] == "room_area":
            err = base.area_err.get(a["subject"])
            if err is None or not err < abs(s1):
                continue
        h = hop_of(base, t["guid"], c, b)
        if h is None:
            continue
        targets.append(dict(check=c, family=a["family"], subject=a["subject"], value_before=b["value"],
                            value_after=a["value"], threshold=a["threshold"], margin_before=round(s0, 6),
                            margin=round(abs(s1), 6), side="pass" if s1 > 0 else "fail", circulation_hops=h, hop_class=RT.hop_class(h),
                            native_hops=RT.native_hops(base.adj, t["guid"], [a["subject"]])[0]))
    if not targets:
        return "reject", dict(gate="1", reason="no status change and no control target")
    if t["drops"]:
        return "reject", dict(gate="2", reason=f"aperture drop {t['drops']}")
    return "control", dict(targets=targets)


def predict(probe, m, sign):
    """piecewise-linear prediction of each check's slack at magnitude m from the probes of (wall, sign)"""
    out = {}
    tr = {d: probe.get((d, sign)) for d in PROBES}
    if any(t is None or "error" in t for t in tr.values()):
        return None
    base_res = tr[PROBES[0]]["before"]
    for c, b in base_res.items():
        if b["family"] not in MINED + OPTIONAL:
            continue
        xs, ys = [0.0], [slack(b)]
        for d in PROBES:
            a = tr[d]["after"].get(c)
            xs.append(d)
            ys.append(slack(a) if a is not None else None)
        if any(y is None for y in ys):
            out[c] = (slack(b), None)
            continue
        out[c] = (slack(b), float(np.interp(m, xs, ys)))
    return out


def promising(pred, ranges, both=False):
    if pred is None:
        return True
    for c, (s0, s1) in pred.items():
        if s1 is None:
            return True
        fam = c.split(":")[0]
        u = UNIT[fam]
        tol = SCREEN_TOL[u]
        lo, hi = ranges.get(fam, (MIN_FLIP[u], 1e9))[:2]
        if s0 > 0 and -(hi + tol) <= s1 <= -(max(lo, MIN_FLIP[u]) - tol):
            return True
        if s0 > 0 and CTRL[0] - tol < s1 <= CTRL[1] + tol and s1 < s0:
            return True
        if both and s0 < 0 and (max(lo, MIN_FLIP[u]) - tol <= s1 <= hi + tol or
                                (-CTRL[1] - tol <= s1 < -CTRL[0] + tol and abs(s1) < abs(s0))):
            return True
    return False


# ----------------------------------------------------------------------------- gates 4 and 5
def gate4(pool, base, t):
    w = base.elig["walls"].get(t["guid"], {})
    if not w.get("e4_junction"):
        return True, "no E4 junction"
    maps = [m for m in E.E4_PRIORITY_MAPS if E.E4_PRIORITY_MAPS[m] is not None]
    outs = pool.map(run_variant, [(t["guid"], t["delta"], (), m) for m in maps])
    bad = [(m, o["changes"], o["errors"]) for m, o in zip(maps, outs) if o["changes"] != t["changes"] or o["errors"]]
    return not bad, (f"E4 maps {maps}: identical" if not bad else f"E4 differs: {bad}")


def gate5(pool, base, t):
    ends = ambiguous_ends(base, t["guid"])
    if not ends:
        return True, "no ambiguous end near the wall", 0
    combos = [c for c in itertools.product(*[(None, "alt", "none") for _ in ends]) if any(c)]
    if len(combos) + 1 > E2_CAP:
        return False, f"E2: {len(combos) + 1} combinations > {E2_CAP}", len(combos) + 1
    jobs = [(t["guid"], t["delta"], tuple((d, o) for d, o in zip(ends, c) if o), None) for c in combos]
    outs = pool.map(run_variant, jobs)
    bad = [(o["notes"], o["changes"], o["errors"]) for o in outs if o["changes"] != t["changes"] or o["errors"]]
    return not bad, (f"E2 {len(combos) + 1} variants: identical" if not bad else f"E2 answer changes: {bad[:3]}"), \
        len(combos) + 1


# ----------------------------------------------------------------------------- records
def decisive(base, t, chk):
    """strict (Probe H: direct + all bounding walls of the traversed spaces) and narrow (direct + moved wall +
    regenerated partners + hosts of traversed doors) input sets of one check, read on the edited state"""
    a = t["after"].get(chk) or t["before"][chk]
    direct = list(a["direct_inputs"])
    spaces = a.get("spaces") or ([a["subject"]] if a["subject"] in base.snap.spaces else [])
    strict = sorted(set(direct) | {w for s in spaces for w in base.bw.get(s, ())})
    hosts = {base.snap.openings[d].host for d in direct if d in base.snap.openings}
    narrow = sorted(set(direct) | {t["guid"], *t["partners"]} | hosts)
    return dict(direct=sorted(set(direct)), transitive=strict), dict(direct=sorted(set(direct)), transitive=narrow)


def item_record(base, t, kind, info, iid, role, paired, sign, mag):
    w = base.snap.walls[t["guid"]]
    fam = info["family"] if kind == "damaging" else info["target"]["family"]
    hc = info["hop_class"] if kind == "damaging" else info["target"]["hop_class"]
    flips = info.get("flips", [])
    tgt = [info["target"]] if kind == "control" else []
    keys = [x["check"] for x in flips + tgt]
    rec = dict(id=iid, role=role, paired_with=paired,
               cell=dict(hop_class=hc, mechanism=MECH.get((fam, hc), "other"), family=fam, storey=w.storey),
               action=dict(op="move_element", guid=t["guid"], dx=t["dxdy"][0], dy=t["dxdy"][1], delta_m=mag,
                           sign=sign, normal_xy=[round(float(v), 6) for v in RT.wall_frame(w)[2]]),
               status_changes=t["changes"], flips=flips,
               flip_labels={x["check"]: dict(hop_class=hc, mechanism=MECH.get((fam, hc), "other"), family=fam)
                            for x in flips},
               flip_margins={x["check"]: x["margin"] for x in flips},
               control_margins={x["check"]: x["margin"] for x in tgt},
               target_checks=[x["check"] for x in tgt],
               native_hops={x["check"]: x["native_hops"] for x in flips + tgt},
               circulation_hops={x["check"]: x["circulation_hops"] for x in flips + tgt},
               decisive_inputs_strict={k: decisive(base, t, k)[0] for k in keys},
               decisive_inputs_narrow={k: decisive(base, t, k)[1] for k in keys},
               changed_elements=sorted({t["guid"], *t["partners"], *t["hosted"]}),
               transitive_cone=sorted({e for k in keys for e in decisive(base, t, k)[0]["transitive"]}),
               truth={k: dict(family=a["family"], subject=a["subject"],
                              before="pass" if t["before"][k]["passed"] else "fail",
                              after="pass" if a["passed"] else "fail",
                              changed=t["before"][k]["passed"] != a["passed"],
                              value_before=t["before"][k]["value"], value_after=a["value"], threshold=a["threshold"])
                      for k, a in sorted(t["after"].items()) if k in t["before"]},
               gate_audit=dict(geometry=t["geom"], openings_clear_drops=t["drops"],
                               max_room_area_err_m2=max([base.area_err.get(x["subject"], 0) for x in flips + tgt
                                                         if x["family"] == "room_area"], default=None),
                               e4=info.get("e4"), e2=info.get("e2"), e2_variants=info.get("e2_n")))
    return rec


# ----------------------------------------------------------------------------- main
def select(base, pool, trials, order, screened, ranges, both, mixed, memo):
    """gates 1-3 on every trial, then slots, gates 4-5 and controls in scan order -> (recs, log, cls)"""
    def memo4(t):
        k = ("4", t["guid"], t["delta"])
        if k not in memo:
            memo[k] = gate4(pool, base, t)
        return memo[k]

    def memo5(t):
        k = ("5", t["guid"], t["delta"])
        if k not in memo:
            memo[k] = gate5(pool, base, t)
        return memo[k]

    cls, log = {}, {}
    for key in order:
        if key in screened:
            log[key] = dict(gate="screen", reason="probes predict no in-range flip or control target")
            continue
        kind, info = classify(base, trials[key], ranges, both, mixed)
        cls[key] = (kind, info)
        if kind == "reject":
            log[key] = info

    def plan_slot(info):
        return (info["family"], info["hop_class"],
                frozenset(T.plan_key(base.snap, {s["guid"]: s for s in base.cur["spaces"]}, x["subject"])
                          for x in info["flips"]))

    items, taken, used_walls = [], {}, set()
    for key in order:
        kind, info = cls.get(key, ("reject", None))
        if kind != "damaging":
            continue
        slot = plan_slot(info)
        if slot in taken:
            log[key] = dict(gate="select", reason=f"slot taken by {taken[slot]} (stacked/duplicate)")
            continue
        if len(items) >= MAX_ITEMS:
            log[key] = dict(gate="select", reason="24 items reached")
            continue
        t = trials[key]
        ok4, why4 = memo4(t)
        if not ok4:
            log[key] = dict(gate="4", reason=why4)
            continue
        ok5, why5, n5 = memo5(t)
        if not ok5:
            log[key] = dict(gate="5", reason=why5)
            continue
        info.update(e4=why4, e2=why5, e2_n=n5)
        iid = f"TW{len(items) + 1:02d}"
        taken[slot] = iid
        items.append((key, info, iid))
        log[key] = dict(gate="selected", reason=f"damaging {iid} {info['family']} {info['hop_class']}")
        print(f"{iid}: {key} {info['family']} {info['hop_class']} flips={[x['check'] for x in info['flips']]}",
              flush=True)

    recs, used_ctrl = [], set()
    for key, info, iid in items:
        t = trials[key]
        fam, hc = info["family"], info["hop_class"]
        ctrl = None
        for same_mag in (True, False):
            for ck in order if same_mag else sorted(order, key=lambda k: (abs(k[1] - key[1]), k[0], k[1], -k[2])):
                kind, ci = cls.get(ck, ("reject", None))
                if kind != "control" or ck[0] == key[0] or ck in used_ctrl or (same_mag and ck[1] != key[1]):
                    continue
                fams = set(fam.split(":", 1)[1].split("+")) if fam.startswith("mixed:") else {fam}
                tg = [x for x in ci["targets"] if x["family"] in fams and x["hop_class"] == hc]
                if not tg:
                    continue
                ok4, why4 = memo4(trials[ck])
                ok5, why5, n5 = memo5(trials[ck]) if ok4 else (False, "", 0)
                if not (ok4 and ok5):
                    log[ck] = dict(gate="4" if not ok4 else "5", reason=why4 if not ok4 else why5)
                    continue
                ctrl = (ck, dict(target=min(tg, key=lambda x: x["margin"]), e4=why4, e2=why5, e2_n=n5,
                                 magnitude_matched=same_mag))
                break
            if ctrl:
                break
        cid = f"{iid}_ctrl"
        recs.append(item_record(base, t, "damaging", info, iid, "damaging", cid if ctrl else None, key[2], key[1]))
        if ctrl:
            ck, ci = ctrl
            used_ctrl.add(ck)
            log[ck] = dict(gate="selected", reason=f"control {cid} for {iid}")
            r = item_record(base, trials[ck], "control", ci, cid, "control", iid, ck[2], ck[1])
            r["magnitude_matched"] = ci["magnitude_matched"]
            recs.append(r)

    return recs, log, cls


def summarize(recs, log, order, cls):
    dmg = [r for r in recs if r["role"] == "damaging"]
    reasons = collections.Counter()
    for key in order:
        x = log.get(key) or dict(gate="pass-unused", reason="")
        reasons[f"{x['gate']}: " + x["reason"].split(":")[0].split(" {")[0][:60]] += 1
    flip_hops = collections.Counter()
    for r in dmg:
        for f in r["flips"]:
            flip_hops[f["hop_class"]] += 1
    return dict(damaging=len(dmg), controls=sum(r["role"] == "control" for r in recs),
                by_hop_class={h: sum(r["cell"]["hop_class"] == h for r in dmg) for h in HOP_ORDER},
                flips_by_hop_label={h: flip_hops.get(h, 0) for h in HOP_ORDER},
                by_family=dict(collections.Counter(r["cell"]["family"] for r in dmg)),
                directions=dict(collections.Counter(f"{f['before']}->{f['after']}" for r in dmg for f in r["flips"])),
                storeys=sorted({r["cell"]["storey"] for r in dmg}),
                items=[dict(id=r["id"], role=r["role"], family=r["cell"]["family"], hop=r["cell"]["hop_class"],
                            wall=r["action"]["guid"], magnitude=r["action"]["delta_m"], sign=r["action"]["sign"],
                            flips=[(f["check"], f["before"], f["after"], round(f["value_before"], 4),
                                    round(f["value_after"], 4), f["margin"], f["hop_class"]) for f in r["flips"]],
                            control_margins=r["control_margins"]) for r in recs],
                rejections=dict(reasons.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=max(1, min(8, multiprocessing.cpu_count() - 2)))
    ap.add_argument("--walls", type=int, default=0, help="debug: first N candidate walls only")
    ap.add_argument("--directions", choices=("pass_to_fail", "both"), default="pass_to_fail",
                    help="both: also admit fail -> pass flips (and controls approaching from the failing side); "
                         "writes candidates_tw_both.json / rejected_tw_both.csv")
    ap.add_argument("--ruleset", choices=sorted(RT.RULESETS), default="MR48")
    ap.add_argument("--dryrun", action="store_true",
                    help="classify the same trials four ways (pass->fail / both directions x one family / mixed "
                         "families with per-flip hop labels); write out/dryrun_<ruleset>.{json,md}, no candidates")
    args = ap.parse_args()
    t0 = time.time()
    both = args.directions == "both" or args.dryrun
    _init(args.ruleset)
    base = B
    ranges = mr48_ranges()
    for f_ in ("route_oib", "travel_adb"):          # R7 readings share the MR48 route_distance margin range (m)
        ranges[f_] = ranges["route_distance"]
    walls = sorted(g for g in base.cand if g in base.snap.walls)
    if args.walls:
        walls = walls[:args.walls]
    print(f"rule set {args.ruleset}; {len(walls)} candidate walls; MR48 flip-margin ranges {ranges}", flush=True)
    pool = multiprocessing.Pool(args.procs, initializer=_init, initargs=(args.ruleset,))
    probe_jobs = [(g, s * d) for g in walls for d in PROBES for s in SIGNS]
    trials = {}
    for r in pool.imap_unordered(run_trial, probe_jobs, chunksize=1):
        trials[(r["guid"], round(abs(r["delta"]), 2), 1 if r["delta"] > 0 else -1)] = r
    print(f"probes: {len(trials)} trials, {time.time() - t0:.0f} s", flush=True)
    screened, todo = {}, []
    for g in walls:
        probe = {(d, s): trials.get((g, d, s)) for d in PROBES for s in SIGNS}
        for mg in MAGS:
            for s in SIGNS:
                if (g, mg, s) in trials:
                    continue
                if promising(predict(probe, mg, s), ranges, both):
                    todo.append((g, s * mg))
                else:
                    screened[(g, mg, s)] = True
    for r in pool.imap_unordered(run_trial, todo, chunksize=1):
        trials[(r["guid"], round(abs(r["delta"]), 2), 1 if r["delta"] > 0 else -1)] = r
    print(f"targeted: {len(todo)} trials, screened out {len(screened)}; {time.time() - t0:.0f} s", flush=True)
    order = [(g, mg, s) for g in walls for mg in MAGS for s in SIGNS]
    memo = {}
    if args.dryrun:
        res = {}
        for dname, dboth in (("pass_to_fail", False), ("both", True)):
            for pname, pmixed in (("one_family", False), ("mixed_mined_families", True),
                                  ("mixed_any_family", "all")):
                recs, log, cls = select(base, pool, trials, order, screened, ranges, dboth, pmixed, memo)
                res[f"{dname}/{pname}"] = summarize(recs, log, order, cls)
                print(f"{args.ruleset} {dname}/{pname}: " + json.dumps(
                    {k: v for k, v in res[f"{dname}/{pname}"].items() if k in ("damaging", "controls", "by_hop_class",
                                                                                  "flips_by_hop_label", "by_family")}),
                    flush=True)
        out = dict(ruleset=args.ruleset, ruleset_def=RT.RULESETS[args.ruleset], trials=len(trials),
                   screened_out=len(screened), candidates=len(order), ranges=ranges, variants=res,
                   seconds=round(time.time() - t0), note="dry run for the rule-set decision; not candidates")
        V.dump(f"dryrun_{args.ruleset}.json", out)
        pool.close()
        return
    recs, log, cls = select(base, pool, trials, order, screened, ranges, both, False, memo)
    dmg = [r for r in recs if r["role"] == "damaging"]
    out = dict(schema_version="tuwien_candidates", prepared_ifc=G.PREPARED.relative_to(G.ROOT).as_posix(),
               prepared_sha256=base.record["prepared"]["sha256"],
               thresholds=dict(room_area=6.5, corridor_width=1.12, door_width=0.85, route_distance=8.0,
                               window_ratio=0.08),
               exit_convention=dict(default="lobby_stair_virtual_boundary (nearest point)",
                                    EG=[e["guid"] for e in base.exits.get("EG", [])]),
               route_through="any", magnitudes_m=list(MAGS), mr48_flip_margin_ranges=ranges,
               control_window=list(CTRL),
               baseline_issues=sorted(k for k, r in base.res.items() if not r["passed"]),
               counts_by_hop_class={h: sum(r["cell"]["hop_class"] == h for r in dmg) for h in ("d<=1", "d=2", "d>=3")}
               | dict(controls=sum(r["role"] == "control" for r in recs)),
               counts_by_family={f: sum(r["cell"]["family"] == f for r in dmg) for f in MINED + OPTIONAL},
               trials=len(trials), screened_out=len(screened), seconds=round(time.time() - t0),
               items=recs)
    out["flip_directions"] = args.directions
    suffix = "_both" if both else ""
    V.dump(f"candidates_tw{suffix}.json", out)
    with open(G.OUT / f"rejected_tw{suffix}.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["wall", "magnitude_m", "sign", "gate", "reason", "status_changes"])
        for key in order:
            x = log.get(key) or dict(gate="pass-unused", reason=f"{cls[key][0]} passing gates 1-3, not needed")
            wr.writerow([key[0], key[1], key[2], x["gate"], x["reason"], " ".join(x.get("changes", []) or [])])
    pool.close()
    print(json.dumps(dict(items=len(recs), counts_by_hop_class=out["counts_by_hop_class"],
                          counts_by_family=out["counts_by_family"], trials=len(trials), screened=len(screened),
                          seconds=out["seconds"]), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
