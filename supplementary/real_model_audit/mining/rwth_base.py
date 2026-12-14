"""RWTH DigitalHub (FM_ARC_DigitalHub_with_SB_v1.ifc) base state and wall-edit trials for the item-yield count.

Offline, CPU only, no model call. Reuses the TU Wien pipeline (bimforesight.benchmark.twp: geom, rooms, rules,
prepare; and validate.py).

Preparation (in memory, written to a cache copy outside the repo; the delivered file is opened read-only):
  * Axis re-pointing: the 178 walls' Axis representations move from Model/Axis/GRAPH_VIEW to Plan/Axis/GRAPH_VIEW
    (as in the regeneration audit), so regeneration uses the authored axis.
  * Inferred joins for undeclared abutments: prepare.infer_joins (the hardened inference calibrated on this model,
    out/calibrate_rwth.json, P 0.962 / R 0.866). An inferred pair is written only when the model does not declare
    it and the inferred end of A is free (a declared join is never replaced); an L whose end on B is taken becomes a
    T (ATPATH on B). Wall 2435715 -> 2432834 (the regeneration audit's check 2 wall) is one
    of them.

Model conventions (RWTH, our own; see rwth_yield.md):
  * Space polygons: rooms.deriver variant B (Bonsai bounding classes incl. columns and the curtain wall, + door-gap
    closure); the regeneration audit's check 1 matched 49/59 spaces with it. Spaces whose body spans several
    storeys (the two stairwells, the 383 m2 entrance/corridor/lounge space, lifts, the shaft space) get one polygon per storey they
    cross, keyed "<GlobalId>@<storey>" off their own storey.
  * Exterior walls are geometric (IsExternal is True on all 178 walls): a wall is external when its cut section
    touches the storey outline (union of wall sections and space polygons, holes filled) along >= 0.30 m.
  * The two curtain-wall facade doors (no host wall) get a synthetic host "CW:<door>" so that they can link spaces
    and serve as exits; R2 is not evaluated on them.
  * Exits: every door between a stairwell and a non-stair space on that storey, and every exterior door (links one
    universe space, external or curtain host).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
from bimforesight.benchmark.twp import prepare as P  # noqa: E402
from bimforesight.benchmark.twp import rooms as R  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402
import validate as V  # noqa: E402

import ifcopenshell  # noqa: E402
import ifcopenshell.api.geometry  # noqa: E402
import ifcopenshell.util.element as uel  # noqa: E402
import ifcopenshell.util.placement as upl  # noqa: E402

SRC = C.MODELS / "rwth" / "FM_ARC_DigitalHub_with_SB_v1.ifc"
MANIFEST_KEY = "rwth/FM_ARC_DigitalHub_with_SB_v1.ifc"
CACHE = Path(os.environ.get("RWTH_CACHE") or Path(tempfile.gettempdir()) / "rwth_yield_cache")
PREPARED = CACHE / "rwth_prepared.ifc"
MESHES = CACHE / "rwth_prepared_meshes.pkl"
OUT = C.RWTH_OUT

MAGS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00)     # mine.MAGS
SIGNS = (1, -1)
EXT_CONTACT = 0.30        # m of a wall section along the storey outline that makes it external
REST_TOL = dict(area=1e-3, value=1e-3)   # rest regeneration must reproduce every polygon area / check value

# ----------------------------------------------------------------------------- RWTH roles and room types
CIRCULATION = ("Eingangsbereich / Flur", "Fluchtflur", "Flur - UG")
STAIR = ("Treppenhaus",)
ROOM_TYPES = (("Gruppenbüro", "office"), ("Konferenzraum", "conference"), ("Seminarraum", "seminar"),
              ("Open Workspace", "open_workspace"), ("Küche", "kitchen"), ("Cafeteria", "cafeteria"),
              ("VR/AR LAB", "lab"), ("Veranstaltungsraum", "event"),
              ("Hausanschluss", "technical"), ("Wasser-/Gasverteilung", "technical"), ("Heizzentrale", "technical"),
              ("NSHV", "technical"), ("BMZ", "technical"),
              ("Lager", "storage"), ("Putzmittel", "storage"))
OCCUPIED = ("office", "conference", "seminar", "open_workspace", "kitchen", "cafeteria", "lab", "event")
EXCLUDED = (("WC", "WC (cubicle partitions cut the space)"), ("Aufzug", "lift shaft"),
            ("RLT-Raum_Schacht", "plant room merged with 4 shafts"), ("Space_", "placeholder (no name; shaft or roof)"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def space_name(sp):
    return (sp.LongName or sp.Name or "").strip()


def classify_space(name):
    """-> (role or None, room type or None, exclusion reason or None)"""
    for k, why in EXCLUDED:
        if k in name:
            return None, None, why
    if any(k in name for k in STAIR):
        return "stair", None, None
    if any(k in name for k in CIRCULATION):
        return "circulation", None, None
    for k, t in ROOM_TYPES:
        if k in name:
            return "room", t, None
    return None, None, "unclassified"


# ----------------------------------------------------------------------------- preparation
def prepare(force=False):
    """axis re-pointing + inferred joins on an in-memory copy of the delivered model -> CACHE/rwth_prepared.ifc"""
    rec_path = CACHE / "rwth_prepared.json"
    if PREPARED.exists() and rec_path.exists() and not force:
        return json.loads(rec_path.read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)
    man = json.loads((HERE.parent / "models.json").read_text(encoding="utf-8"))["files"]
    sha = sha256(SRC)
    assert sha == man[MANIFEST_KEY]["sha256"], f"RWTH model sha mismatch: {sha}"
    f = ifcopenshell.open(str(SRC))
    sc = G.scale(f)
    walls = list(f.by_type("IfcWall"))
    ctx = G.axis_context(f)
    n_axis = 0
    for w in walls:
        for r in (w.Representation.Representations if w.Representation else []):
            if r.RepresentationIdentifier == "Axis" and r.ContextOfItems != ctx:
                r.ContextOfItems = ctx
                n_axis += 1
    meshes = G.tessellate(f, walls)
    bu = {w.id(): b for w in walls if (b := P.wall_buildup(w, meshes, None, sc)) is not None
          and not any(x.startswith("axis not along") for x in b["flags"])}
    recs = P.centre_records(f, bu, sc)
    for r_ in recs:
        r_["sec_ids"], r_["meshes"] = [r_["w"].id()], meshes
    acc, _ = P.infer_joins(recs)                           # as validate.calibrate (nearest-first)
    declared = {frozenset((r.RelatingElement.id(), r.RelatedElement.id()))
                for r in f.by_type("IfcRelConnectsPathElements")}
    used = set()
    for r in f.by_type("IfcRelConnectsPathElements"):
        for el, t in ((r.RelatingElement, r.RelatingConnectionType), (r.RelatedElement, r.RelatedConnectionType)):
            if t in ("ATSTART", "ATEND"):
                used.add((el.id(), t))
    added, skipped = [], collections.Counter()
    for A, ta, B, tb, d in acc:
        if frozenset((A.id(), B.id())) in declared:
            skipped["declared"] += 1
            continue
        if (A.id(), ta) in used:
            skipped["end of A already joined (declared join kept)"] += 1
            continue
        note = ""
        if tb != "ATPATH" and (B.id(), tb) in used:
            tb, note = "ATPATH", " (L downgraded to T: end of B taken)"
        ifcopenshell.api.geometry.connect_path(f, relating_element=A, related_element=B, relating_connection=ta,
                                               related_connection=tb)
        used.add((A.id(), ta))
        if tb != "ATPATH":
            used.add((B.id(), tb))
        declared.add(frozenset((A.id(), B.id())))
        added.append(dict(relating=A.GlobalId, relating_name=A.Name, relating_type=ta, related=B.GlobalId,
                          related_name=B.Name, related_type=tb, distance_m=round(float(d), 4), note=note.strip()))
    f.write(str(PREPARED))
    rec = dict(source=SRC.relative_to(C.MODELS).as_posix(), source_sha256=sha,
               prepared=str(PREPARED), prepared_sha256=sha256(PREPARED), axis_repointed=n_axis,
               joins_declared=len(f.by_type("IfcRelConnectsPathElements")) - len(added), joins_inferred=len(acc),
               joins_added=len(added), joins_not_added=dict(skipped), added=added)
    rec_path.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def load_prepared():
    f = ifcopenshell.open(str(PREPARED))
    key = sha256(PREPARED)
    if MESHES.exists():
        with open(MESHES, "rb") as fh:
            k, meshes = pickle.load(fh)
        if k == key:
            return f, meshes
    _, meshes = V.load(PREPARED)
    with open(MESHES, "wb") as fh:
        pickle.dump((key, meshes), fh)
    return f, meshes


# ----------------------------------------------------------------------------- base state
def body_type(w):
    rep = next((r for r in (w.Representation.Representations if w.Representation else [])
                if r.RepresentationIdentifier == "Body"), None)
    return rep.RepresentationType if rep is not None else None


class Base:
    def __init__(self, through="circulation"):
        self.through = through
        self.f, self.meshes = load_prepared()
        f = self.f
        self.sc = G.scale(f)
        self.D = R.deriver(f, self.meshes, "B")
        feet = V.feet_of(f, self.meshes)
        self.gid = {s.GlobalId: s for s in f.by_type("IfcSpace")}
        st_of = {g: (G.storey_of(s).Name if G.storey_of(s) else None) for g, s in self.gid.items()}
        # storey floor = the most common space base among single-storey spaces
        bases = collections.defaultdict(list)
        for g, s in self.gid.items():
            m = self.meshes.get(s.id())
            if m is not None and feet[s.id()][0] is not None and G.zrange(m)[1] - G.zrange(m)[0] < 4.0:
                bases[st_of[g]].append(round(feet[s.id()][1], 2))
        self.floor = {st: collections.Counter(v).most_common(1)[0][0] for st, v in bases.items()}
        self.cut = {st: self.D.zkey(z) for st, z in self.floor.items()}
        # space keys: one per IfcSpace (own storey), plus "<guid>@<storey>" for every other storey its body crosses
        self.keys = {}
        for g, s in self.gid.items():
            fp, z0, _ = feet[s.id()]
            nm = space_name(s)
            if fp is not None:
                self.keys[g] = dict(guid=g, storey=st_of[g], foot=fp, z0=z0, name=nm)
            m = self.meshes.get(s.id())
            if m is None:
                continue
            zr = G.zrange(m)
            for st, zf in self.floor.items():
                zc = zf + G.CUT
                if st == st_of[g] or not zr[0] + 0.05 < zc < zr[1] - 0.05:
                    continue
                sec = G.section_polygon(m, zc + 1.37e-4)
                if not sec.is_empty:
                    self.keys[f"{g}@{st}"] = dict(guid=g, storey=st, foot=sec, z0=zf, name=f"{nm} @{st}")
        self.z = {k: self.D.zkey(v["z0"]) for k, v in self.keys.items()}
        self.poly = {k: self.D.room(v["foot"], v["z0"])[0] for k, v in self.keys.items()}
        self.lines = dict(self.D.lines)
        # roles
        self.roles, self.rtype, self.excluded = {}, {}, {}
        for k, v in self.keys.items():
            role, t, why = classify_space(v["name"].split(" @")[0])
            if role is None:
                self.excluded[k] = why
            elif self.poly[k] is None:
                self.excluded[k] = "no closed polygon at the cut"
            else:
                self.roles[k] = role
                if t:
                    self.rtype[k] = t
        self.area_err = {k: abs(self.poly[k].area - v["foot"].area) for k, v in self.keys.items()
                         if self.poly[k] is not None}
        # curtain-wall doors (no host wall): synthetic host
        self.cw = {}
        for d in f.by_type("IfcDoor"):
            if d.FillsVoids or d.id() not in self.meshes:
                continue
            v = self.meshes[d.id()][0]
            z0, z1 = float(v[:, 2].min()), float(v[:, 2].max())
            sec = G.section_polygon(self.meshes[d.id()], 0.5 * (z0 + z1) + 1.37e-4)
            rect = (sec if not sec.is_empty else shapely.MultiPoint(v[:, :2]).convex_hull).minimum_rotated_rectangle
            c = np.asarray(rect.exterior.coords)[:4]
            e1, e2 = c[1] - c[0], c[2] - c[1]
            u, L, t = (e1, np.linalg.norm(e1), np.linalg.norm(e2)) if np.linalg.norm(e1) >= np.linalg.norm(e2) \
                else (e2, np.linalg.norm(e2), np.linalg.norm(e1))
            u = u / max(L, 1e-9)
            cen = c.mean(axis=0)
            st = G.storey_of(d)
            st = st.Name if st else None
            hg = f"CW:{d.GlobalId}"
            self.cw[d.GlobalId] = (
                RT.Wall(hg, st, tuple(cen - u * L / 2), tuple(cen + u * L / 2), max(float(t), 0.05), z0, z1 - z0 + 0.3,
                        True, [], rect),
                RT.Opening(d.GlobalId, "door", st, hg, tuple(cen), float(d.OverallWidth or 0),
                           float(d.OverallHeight or 0), 0.0))
        # geometric exterior (on the unexited snapshot), then exits
        self.ext = {}
        snap0 = self.snapshot(self.f, self.D, self.poly)
        for st, z in self.cut.items():
            secs = [w.section for w in snap0.walls.values() if w.storey == st and w.section is not None]
            secs += [G.section_polygon(self.meshes[e.id()], z)
                     for e in f.by_type("IfcCurtainWall") + f.by_type("IfcColumn") if e.id() in self.meshes
                     and G.zrange(self.meshes[e.id()])[0] < z < G.zrange(self.meshes[e.id()])[1]]
            secs += [p for k, p in self.poly.items() if p is not None and self.keys[k]["storey"] == st]
            u_ = unary_union([s for s in secs if s is not None and not s.is_empty]).buffer(0.05).buffer(-0.05)
            big = max(getattr(u_, "geoms", [u_]), key=lambda p: p.area)
            ring = Polygon(big.exterior).exterior
            for g, w in snap0.walls.items():
                if w.storey == st and w.section is not None and not g.startswith("CW:"):
                    self.ext[g] = ring.intersection(w.section.buffer(0.02)).length >= EXT_CONTACT
        self.ext_by = collections.Counter("touches the outline" for v in self.ext.values() if v)
        # one-sided openings: linked to exactly one space polygon of any kind (excluded spaces included). Their
        # host is external too (the facade has an outer cladding leaf, so the window walls miss the outline).
        lk_all = RT.links(snap0, RT.Config({k: "any" for k in snap0.spaces}, {}))
        self.one_sided = {g for g, ss in lk_all.items() if len(ss) == 1}
        for g in self.one_sided:
            h = snap0.openings[g].host
            if not str(h).startswith("CW:") and not self.ext.get(h):
                self.ext[h] = True
                self.ext_by["hosts a one-sided opening"] += 1
        for g, w in snap0.walls.items():
            w.external = self.ext.get(g, False) or g.startswith("CW:")
        lk = RT.links(snap0, RT.Config(self.roles, {}))
        self.exits = collections.defaultdict(list)
        self.exit_kind = {}
        for g, ss in lk.items():
            op = snap0.openings[g]
            if op.kind != "door":
                continue
            if any(self.roles.get(s) == "stair" for s in ss) and any(self.roles.get(s) != "stair" for s in ss):
                self.exit_kind[g] = "stair door"
            elif g in self.one_sided and len(ss) == 1 and self.roles.get(ss[0]) != "stair":
                self.exit_kind[g] = "exterior door"
            else:
                continue
            self.exits[op.storey].append({"kind": "door", "guid": g})
        self.exits = dict(self.exits)
        self.cfg = RT.Config(self.roles, self.exits, route_through=through)
        self.snap = self.snapshot(self.f, self.D, self.poly)
        self.res = results(self.snap, self.cfg, self.rtype)
        self.adj = RT.native_graph(f)
        self._before = {}

    def snapshot(self, f, D, polys):
        s = RT.snapshot_from_ifc(f, D.meshes, D, {}, set(), storey_cut=self.cut)
        for g, w in s.walls.items():
            w.external = self.ext.get(g, False)
        for w, _ in self.cw.values():
            w.external = True
        for g, (w, op) in self.cw.items():
            s.walls[w.guid] = w
            s.openings[g] = op
        s.spaces = {k: RT.Space(k, v["storey"], polys.get(k)) for k, v in self.keys.items()
                    if polys.get(k) is not None}
        return s

    def cfg_for(self, storeys):
        return RT.Config({g: r for g, r in self.roles.items() if self.keys[g]["storey"] in storeys}, self.exits,
                         route_through=self.through)

    def before(self, storeys):
        k = frozenset(storeys)
        if k not in self._before:
            self._before[k] = results(self.snap, self.cfg_for(storeys), self.rtype)
        return self._before[k]


# ----------------------------------------------------------------------------- checks (values only; limits later)
def results(snap, cfg, rtype):
    """{check id: {family, subject, value, [top], [spaces]}} for the office rule families. Pass/fail is applied per
    margin in yield_rwth.py (building-specific limits)."""
    lk = RT.links(snap, cfg)
    out = {}

    def put(r, **extra):
        out[r["id"]] = dict(family=r["family"], subject=r["subject"], value=r["value"], spaces=r.get("spaces"),
                            **extra)

    for r in RT.r1_door_width(snap, cfg, lk).values():
        put(r)
    for r in RT.r2_opening_fit(snap, cfg, lk).values():
        if str(snap.openings[r["subject"]].host).startswith("CW:"):
            continue
        ec, top = r["criteria"]["edge_clear"][0], r["criteria"]["lintel_headroom"][0]
        out[r["id"]] = dict(family="opening_fit", subject=r["subject"], value=float(ec), top=float(top), spaces=None)
    for r in RT.r3_corridor_width(snap, cfg, lk).values():
        put(r)
    for r in RT.r4_room_area(snap, cfg).values():
        put(r, rtype=rtype.get(r["subject"]))
    for r in RT.r5_window_ratio(snap, cfg, lk).values():
        if rtype.get(r["subject"]) in OCCUPIED:
            put(r, rtype=rtype.get(r["subject"]))
    r7, _ = RT.r7_route_distance(snap, cfg, lk)
    for r in r7.values():
        put(r, path=r.get("path"))
    for sg, role in cfg.roles.items():
        if role == "room" and sg in snap.spaces:
            out[f"egress:{sg}"] = dict(family="egress", subject=sg, value=1.0 if f"route_distance:{sg}" in r7 else 0.0,
                                       spaces=None)
    return out


# ----------------------------------------------------------------------------- candidates
def candidate_walls(base):
    """interior walls that can be regenerated: layer set + axis, cut section on one storey only, >= 1 path partner,
    every partner with a layer set, bounding >= 1 universe space. Clipping bodies are kept here and left to the
    rest-regeneration test (their clipping is lost when regenerated)."""
    f, out, why = base.f, [], {}
    span = {st: z for st, z in base.cut.items()}
    for w in f.by_type("IfcWall"):
        g = w.GlobalId
        if G.layer_usage(w) is None or G.axis_world(w, base.sc) is None or w.id() not in base.meshes:
            why[g] = "no layer set or axis"
            continue
        zr = G.zrange(base.meshes[w.id()])
        sts = [st for st, z in span.items() if zr[0] < z < zr[1]]
        if len(sts) != 1:
            why[g] = f"cut section on {len(sts)} storeys"
            continue
        if g not in base.snap.walls:
            why[g] = "no section at the cut"
            continue
        if base.ext.get(g):
            why[g] = "external (geometric)"
            continue
        ps = V.partners(w)
        if not ps:
            why[g] = "no path partner"
            continue
        if any(G.layer_usage(p) is None for p, _, _ in ps):
            why[g] = "partner without layer set"
            continue
        if not any(g in RT.bounding_walls(base.snap, k) for k in base.roles if base.keys[k]["storey"] == sts[0]):
            why[g] = "bounds no universe space"
            continue
        out.append(g)
    return sorted(out), why


# ----------------------------------------------------------------------------- trials (one worker per wall)
B = None
RELAXED = False      # rest gate: strict = polygons and check values reproduce; relaxed = check values only


def init(through="circulation", relaxed=False):
    global B, RELAXED
    B = Base(through)
    RELAXED = relaxed


def _regen(f, ws, errs, tag):
    for w in ws:
        try:
            if ifcopenshell.api.geometry.regenerate_wall_representation(f, w) is None:
                errs.append(f"{tag} {w.GlobalId}: returned None")
        except Exception as ex:                             # noqa: BLE001
            errs.append(f"{tag} {w.GlobalId}: {type(ex).__name__}: {ex}"[:200])


def _polys(base, D, keys, seeds=None):
    D.faces = {}
    return {k: D.room(base.keys[k]["foot"], base.keys[k]["z0"], seed=(seeds or {}).get(k))[0] for k in keys}


def _compact(res):
    return {k: {kk: vv for kk, vv in r.items() if kk != "path"} for k, r in res.items()}


def wall_trials(guid, mags=MAGS, signs=SIGNS):
    """rest regeneration (state A) of W and its partners, then every (magnitude, sign) as an absolute move from A,
    then back to A (hysteresis check). -> dict(rest=..., trials=[...])"""
    base = B
    t0 = time.time()
    f = ifcopenshell.open(str(PREPARED))
    sc = base.sc
    W = f.by_guid(guid)
    ps = V.partners(W)
    J = [p for p, _, _ in ps]
    D = R.deriver(f, dict(base.meshes), "B")
    D.lines = dict(base.lines)
    errs = []
    bodies = (body_type(W), sorted({str(body_type(p)) for p in J}))
    z_lo, z_hi = G.zrange(base.meshes[W.id()])
    _regen(f, [W] + J, errs, "A")
    V.retess(D, [W] + J)
    for e in [W] + J:
        if e.id() in D.meshes:
            a, b = G.zrange(D.meshes[e.id()])
            z_lo, z_hi = min(z_lo, a), max(z_hi, b)
    aff = [k for k, z in base.z.items() if z_lo < z < z_hi]
    storeys = sorted({base.keys[k]["storey"] for k in aff})
    cfg = base.cfg_for(storeys)
    polyA = _polys(base, D, aff)
    snapA = base.snapshot(f, D, {**base.poly, **polyA})
    before = results(snapA, cfg, base.rtype)
    b0 = base.before(storeys)
    poly_dev = max([abs((polyA[k].area if polyA[k] is not None else 0) - (base.poly[k].area if base.poly[k] is not None
                                                                          else 0)) for k in aff] or [0.0])
    val_dev = {c: (before.get(c, {}).get("value"), b0.get(c, {}).get("value")) for c in set(before) | set(b0)}
    val_bad = sorted(c for c, (a, b) in val_dev.items() if a is None or b is None or abs(a - b) > REST_TOL["value"])
    rest = dict(regen_errors=list(errs), poly_dev=round(poly_dev, 6), value_mismatch=val_bad[:10],
                n_value_mismatch=len(val_bad), storeys=storeys, partners=[p.GlobalId for p in J],
                body=bodies[0], partner_bodies=bodies[1])
    rest["ok"] = not errs and not val_bad and (RELAXED or poly_dev <= REST_TOL["area"])
    rest["gate"] = "relaxed" if RELAXED else "strict"
    out = dict(guid=guid, storey=base.snap.walls[guid].storey, rest=rest, trials=[])
    if not rest["ok"]:
        out["seconds"] = round(time.time() - t0, 1)
        return out
    host = V.hosted(W)
    pos_A = {e.id(): G.world_matrix(e, sc)[:3, 3].copy() for e in host}
    zs = sorted({base.z[k] for k in aff})
    secA = {z: V.wall_section(D, [W.id()], z).buffer(0) for z in zs}
    zW = next((z for z in zs if not secA[z].is_empty), None)
    cand_ops = [(r.RelatedOpeningElement, hw) for hw in [W] + J for r in hw.HasOpenings]
    all_w = [e.id() for e in f.by_type("IfcWall") if e.id() in D.meshes]
    wj = {e.id() for e in [W] + J}

    def apertures():
        o_ = {}
        for o, hw in cand_ops:
            if o.id() not in D.meshes:
                continue
            ov = D.meshes[o.id()][0]
            ob = shapely.box(ov[:, 0].min() - 0.5, ov[:, 1].min() - 0.5, ov[:, 0].max() + 0.5, ov[:, 1].max() + 0.5)
            obs = [i for i in all_w if i != hw.id() and (i in wj or shapely.box(
                D.meshes[i][0][:, 0].min(), D.meshes[i][0][:, 1].min(), D.meshes[i][0][:, 0].max(),
                D.meshes[i][0][:, 1].max()).intersects(ob))]
            o_[o.GlobalId] = V.opening_aperture(o, hw, D, obs, sc)
        return o_

    apA = apertures()
    m0 = upl.get_local_placement(W.ObjectPlacement).copy()
    n = m0[:3, 1].copy()
    n[2] = 0
    n /= np.linalg.norm(n)
    axA = G.axis_world(W, sc)
    mid, _ = G.centre_offset(W, sc)
    c0 = np.array(axA[0]) + n[:2] * mid
    tw = np.array((-n[1], n[0]))
    end = {"ATSTART": 0, "ATEND": 1}

    def move_to(delta, tag):
        m = m0.copy()
        m[:3, 3] += n * (delta / sc)
        ifcopenshell.api.geometry.edit_object_placement(f, product=W, matrix=m, is_si=False,
                                                        should_transform_children=True)
        e_ = []
        _regen(f, [W] + J, e_, tag)
        V.retess(D, [W] + J + host)
        return e_

    for mag in mags:
        for sgn in signs:
            delta = sgn * mag
            t1 = time.time()
            try:
                errsB = move_to(delta, "B")
                apB = apertures()
                drops = {k: round(a - (apB.get(k) or 0.0), 4) for k, a in apA.items()
                         if a is not None and (apB.get(k) is None or a - apB[k] > V.APERTURE_DROP_TOL)}
                secB = {z: V.wall_section(D, [W.id()], z) for z in zs}
                seeds = {}
                for k in aff:
                    if polyA.get(k) is None:
                        continue
                    free = polyA[k].difference(secB[base.z[k]].buffer(0.02))
                    if not free.is_empty:
                        seeds[k] = max(getattr(free, "geoms", [free]), key=lambda p: p.area).representative_point()
                polyB = _polys(base, D, aff, seeds)
                snapB = base.snapshot(f, D, {**base.poly, **polyB})
                after = results(snapB, cfg, base.rtype)
                axB = G.axis_world(W, sc)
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
                rooms_bad, others = [], []
                for k in aff:
                    a, b = polyA.get(k), polyB.get(k)
                    if a is None and b is None:
                        continue
                    z = base.z[k]
                    bounded = a is not None and (a.distance(secA[z]) <= 0.05 or
                                                 (b is not None and b.distance(secB[z]) <= 0.05))
                    dA = (b.area if b is not None else math.nan) - (a.area if a is not None else math.nan)
                    if not bounded:
                        if not abs(dA) <= 1e-4:
                            others.append(k)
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
                            rooms_bad.append((k, round(float(dA), 4), round(float(exp), 4)))
                moved_bad = [e.GlobalId for e in host
                             if abs(float((G.world_matrix(e, sc)[:3, 3] - pos_A[e.id()])[:2] @ n[:2]) - delta) > 1e-6]
                geom = dict(joins_land=all(x <= 1e-3 for x in jl), join_miss_m=round(max(jl), 4) if jl else 0.0,
                            rooms_bad=rooms_bad, others_changed=others, hosted_bad=moved_bad, regen_errors=errsB)
                geom["ok"] = geom["joins_land"] and not rooms_bad and not others and not moved_bad and not errsB
                out["trials"].append(dict(guid=guid, magnitude=mag, sign=sgn, delta=delta,
                                          dxdy=[round(float(n[0] * delta), 4), round(float(n[1] * delta), 4)],
                                          geom=geom, drops=drops, before=_compact(before), after=_compact(after),
                                          paths={k: r.get("path") for k, r in after.items() if r.get("path")},
                                          seconds=round(time.time() - t1, 2)))
            except Exception as ex:                         # noqa: BLE001
                out["trials"].append(dict(guid=guid, magnitude=mag, sign=sgn, delta=delta,
                                          error=f"{type(ex).__name__}: {ex}"[:300]))
    # back to A: the absolute moves must be reversible
    try:
        move_to(0.0, "back")
        back = results(base.snapshot(f, D, {**base.poly, **_polys(base, D, aff)}), cfg, base.rtype)
        hyst = sorted(c for c in set(back) | set(before) if (back.get(c) or {}).get("value") is None
                      or (before.get(c) or {}).get("value") is None
                      or abs(back[c]["value"] - before[c]["value"]) > REST_TOL["value"])
    except Exception as ex:                                 # noqa: BLE001
        hyst = [f"error {type(ex).__name__}: {ex}"[:200]]
    out["hysteresis"] = hyst
    out["seconds"] = round(time.time() - t0, 1)
    return out


def run_wall(guid):
    try:
        return wall_trials(guid)
    except Exception as ex:                                 # noqa: BLE001
        return dict(guid=guid, error=f"{type(ex).__name__}: {ex}"[:400])
