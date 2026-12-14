"""Rules on the TU Wien building: R1, R3-R7 generalised to rotated, non-rectangular rooms, and the storey-exit served-area rule R8."""
from __future__ import annotations

import collections
import heapq
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import unary_union

THRESHOLDS = dict(door_width=0.85, edge_clear=0.10, lintel=0.20, corridor_width=1.12, room_area=6.5,
                  window_ratio=0.08, route_distance=8.0)
SENSE = dict(door_width=">=", opening_fit=">=", corridor_width=">=", room_area=">=", window_ratio=">=",
             egress=">=", route_distance="<=", route_oib="<=", travel_adb="<=", served_area="<=")
LINK_TOL = 0.10      # m: an opening links a space when its centre lies within host thickness/2 + LINK_TOL of it
NICHE_TOL = 0.30     # m: R3 portal attachment slack: a portal joins an eroded component within r + NICHE_TOL,

BISECT_TOL = 1e-4    # m: R3 bisection resolution (on r)
SCAN_STEP = 0.005    # m: R3 coarse scan on r before bisection (guards against non-monotone attachment)
EXIT_STEP = 0.02     # m: spacing of target points along a virtual exit boundary (R7)
CONTACT_TOL = 0.03   # m: a wall section within this distance of a space polygon bounds it ...
CONTACT_MIN = 0.10   # m: ... along at least this length of the polygon boundary
FAMILIES = ("door_width", "opening_fit", "corridor_width", "room_area", "window_ratio", "egress", "route_distance",
            "route_oib", "travel_adb", "served_area")

# Rule sets. MR48 = the MR48 thresholds unchanged. A = MR48 thresholds scoped by room type (habitable rooms
# from the model's Pset_SpaceSpecific.HabitableRoom). B = Austrian OIB-RL 2/3/4 (2023) as restated in related-work

RULESETS = {
    "MR48": dict(door_width=0.85, corridor_width=dict(common=1.12, dwelling=1.12), narrowing=None, room_area=6.5,
                 area_scope="room", window_ratio=0.08, window_scope="room", glazed_doors=False,
                 egress="circulation_door", route_distance=8.0, route_oib=None, travel_adb=None),
    "A": dict(door_width=0.85, corridor_width=dict(common=1.12, dwelling=1.12), narrowing=None, room_area=6.5,
              area_scope="habitable", window_ratio=0.08, window_scope="habitable", glazed_doors=True,
              egress="reachable", route_distance=8.0, route_oib=None, travel_adb=None),
    "B": dict(door_width=0.80, corridor_width=dict(common=1.20, dwelling=1.00), narrowing=(0.10, 1.20),
              room_area=None, area_scope="habitable", window_ratio=0.12, window_scope="habitable", glazed_doors=True,
              egress="reachable", route_distance=None, route_oib=40.0, travel_adb=9.0),
}
# TWP = the TU Wien real-building probe (probe_tw.py): rule set A without R2 opening_fit (: the baseline
# fails A's limit at 41 openings, and the relaxed limit was negative) plus the storey-exit served-area rule (r8). Its
# per-instance limits (route_distance per flat, served_area per exit) come in Config.limits.
RULESETS["TWP"] = dict(RULESETS["A"], served_area=True, opening_fit=False)


# ----------------------------------------------------------------------------- model state
@dataclass
class Wall:
    guid: str
    storey: str | None
    start: tuple            # world xy (m) of the centre line at one body end
    end: tuple              # ... at the other body end
    thickness: float
    base: float             # z of the body bottom (m)
    height: float           # body height (m)
    external: bool
    joined: list = field(default_factory=list)   # GlobalIds of walls joined by IfcRelConnectsPathElements
    section: object = None  # shapely polygon of the body at the storey's cut height (mining; not agent-facing)


@dataclass
class Opening:
    guid: str
    kind: str               # "door" | "window"
    storey: str | None
    host: str | None        # host wall GlobalId (IfcRelVoidsElement + IfcRelFillsElement)
    centre: tuple           # world xy (m): on the host centre line, middle of the opening's extent along the wall
    width: float            # OverallWidth (m)
    height: float           # OverallHeight (m)
    sill: float             # bottom of the opening above the host wall's base (m)


@dataclass
class Space:
    guid: str
    storey: str | None
    polygon: object         # shapely Polygon, world xy (m), re-derived at the storey's cut height


@dataclass
class Virtual:
    guid: str               # IfcVirtualElement GlobalId
    storey: str | None
    segments: list          # [((x0, y0), (x1, y1)), ...] world xy at the cut height
    spaces: list            # GlobalIds of the spaces it bounds (IfcRelSpaceBoundary, VIRTUAL)


@dataclass
class Snapshot:
    walls: dict
    openings: dict
    spaces: dict
    virtuals: dict


@dataclass
class Config:
    """roles: {space GlobalId: "room" | "circulation" | "stair"}; spaces without a role are outside the universe.
    exits: {storey name: [{"kind": "virtual"} | {"kind": "door", "guid": <door GlobalId>}, ...]}; "virtual" = every
    virtual boundary between a circulation space and a stair on that storey. route_through: "any" (after leaving
    the room the route may cross rooms and circulation spaces) or "circulation" (circulation spaces only)."""
    roles: dict
    exits: dict
    route_through: str = "any"
    thresholds: dict = field(default_factory=lambda: dict(THRESHOLDS))
    ruleset: dict = None          # one of RULESETS (None = MR48: the Phase 0/1 rules)
    space_attr: dict = field(default_factory=dict)  # {space: {habitable, unit, category, stair_q, circ_class}}
    door_attr: dict = field(default_factory=dict)   # {door: {main_window, entrance}}
    limits: dict = field(default_factory=dict)      # {check id: threshold}: per-instance limits replacing the rule
                                                    # set's family value (probe_tw's limit table); served_area needs one


def rs_of(cfg):
    return cfg.ruleset or RULESETS["MR48"]


def _habitable(cfg, sg):
    return bool(cfg.space_attr.get(sg, {}).get("habitable"))


# ----------------------------------------------------------------------------- small geometry
def _xy(p):
    return np.asarray(p, dtype=float)[:2]


def wall_frame(w):
    """(origin, unit direction, unit normal, length) of a wall's centre line"""
    a, b = _xy(w.start), _xy(w.end)
    d = b - a
    L = float(np.linalg.norm(d))
    u = d / L if L > 1e-12 else np.array([1.0, 0.0])
    return a, u, np.array([-u[1], u[0]]), L


def throat(op, w, extra=LINK_TOL):
    """the door's passage through its host: width x (host thickness + 2 * extra), centred on the door centre"""
    _, u, n, _ = wall_frame(w)
    c = _xy(op.centre)
    hw, hd = op.width / 2, w.thickness / 2 + extra
    return Polygon([c - u * hw - n * hd, c + u * hw - n * hd, c + u * hw + n * hd, c - u * hw + n * hd])


def links(snap, cfg):
    """{opening guid: [space guids within host thickness / 2 + LINK_TOL of the opening centre]} over the universe"""
    out = {}
    for g, op in snap.openings.items():
        w = snap.walls.get(op.host)
        if w is None:
            out[g] = []
            continue
        tol = w.thickness / 2 + LINK_TOL
        pt = Point(op.centre)
        out[g] = sorted(s for s, sp in snap.spaces.items() if s in cfg.roles and sp.storey == op.storey
                        and sp.polygon is not None and not sp.polygon.is_empty and sp.polygon.distance(pt) <= tol)
    return out


def bounding_walls(snap, sguid):
    """walls whose cut section lies within CONTACT_TOL of the space polygon along >= CONTACT_MIN of its boundary"""
    sp = snap.spaces[sguid]
    if sp.polygon is None or sp.polygon.is_empty:
        return []
    ring = sp.polygon.boundary
    out = []
    for g, w in snap.walls.items():
        if w.storey != sp.storey or w.section is None or w.section.is_empty:
            continue
        if ring.intersection(w.section.buffer(CONTACT_TOL)).length >= CONTACT_MIN:
            out.append(g)
    return sorted(out)


# ----------------------------------------------------------------------------- R3: walking-path bottleneck
def _components(g):
    if g.is_empty:
        return []
    return [p for p in getattr(g, "geoms", [g]) if p.area > 1e-10]


def portals_disconnected(poly, portals, r, tau=NICHE_TOL):
    """True when, after eroding `poly` by r, some pair of portals no longer shares a component (each portal
    attaches to every component within r + tau of it; a portal attached to none disconnects)"""
    comps = _components(poly.buffer(-r))
    att = [{i for i, c in enumerate(comps) if c.distance(p) <= r + tau} for p in portals]
    if any(not a for a in att):
        return True
    return any(not (att[i] & att[j]) for i in range(len(att)) for j in range(i + 1, len(att)))


def bottleneck_width(poly, portals, tau=NICHE_TOL, step=SCAN_STEP, tol=BISECT_TOL):
    """2 r* = the smallest 2r at which the polygon eroded by r disconnects some portal pair. Coarse scan in `step`,
    then bisection to `tol`. None when fewer than 2 portals (no walking path)."""
    if poly is None or poly.is_empty or len(portals) < 2:
        return None
    rmax = shapely.maximum_inscribed_circle(poly, 1e-3).length + step
    lo, r = 0.0, step
    while r <= rmax + step:
        if portals_disconnected(poly, portals, r, tau):
            break
        lo, r = r, r + step
    hi = r
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if portals_disconnected(poly, portals, mid, tau):
            hi = mid
        else:
            lo = mid
    return 2 * hi


# ----------------------------------------------------------------------------- R7: geodesics
def _covers(region, a, b):
    return region.covers(LineString([a, b])) if (abs(a[0] - b[0]) + abs(a[1] - b[1])) > 1e-12 else True


def geodesic_graph(region, points):
    """all-pairs shortest path lengths inside `region` (a polygon, possibly with holes) between `points`, via the
    visibility graph on the points and the region's vertices. Returns {(i, j): length} for reachable pairs."""
    reg = region.buffer(1e-6)
    verts = []
    for poly in getattr(region, "geoms", [region]):
        for ring in [poly.exterior, *poly.interiors]:
            verts += [tuple(c) for c in list(ring.coords)[:-1]]
    pts = [tuple(map(float, _xy(p))) for p in points]
    nodes = pts + verts
    n, k = len(nodes), len(pts)
    adj = collections.defaultdict(list)
    for i in range(n):
        for j in range(i + 1, n):
            if _covers(reg, nodes[i], nodes[j]):
                d = math.dist(nodes[i], nodes[j])
                adj[i].append((j, d))
                adj[j].append((i, d))
    out = {}
    for s in range(k):
        dist = {s: 0.0}
        pq = [(0.0, s)]
        while pq:
            d, i = heapq.heappop(pq)
            if d > dist.get(i, math.inf):
                continue
            for j, w in adj[i]:
                nd = d + w
                if nd < dist.get(j, math.inf) - 1e-12:
                    dist[j] = nd
                    heapq.heappush(pq, (nd, j))
        for t in range(k):
            if t in dist:
                out[(s, t)] = dist[t]
    return out


def _sample_segments(segments, step=EXIT_STEP):
    pts = []
    for p, q in segments:
        p, q = _xy(p), _xy(q)
        L = float(np.linalg.norm(q - p))
        m = max(1, int(math.ceil(L / step)))
        pts += [tuple(p + (q - p) * t / m) for t in range(m + 1)]
    return pts


def dijkstra(edges, sources, targets):
    """edges: {node: [(node, length, info)]}; sources: {node: initial length}. -> (length, path of nodes) to the
    nearest target, or (inf, [])"""
    dist, prev = dict(sources), {}
    pq = [(d, s) for s, d in sources.items()]
    heapq.heapify(pq)
    while pq:
        d, i = heapq.heappop(pq)
        if d > dist.get(i, math.inf):
            continue
        if i in targets:
            path = [i]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return d, path[::-1]
        for j, w, _ in edges.get(i, ()):
            if d + w < dist.get(j, math.inf) - 1e-12:
                dist[j] = d + w
                prev[j] = i
                heapq.heappush(pq, (d + w, j))
    return math.inf, []


# ----------------------------------------------------------------------------- rules
def _res(family, subject, value, threshold, inputs, msg="", **extra):
    sense = SENSE[family]
    ok = value is not None and (value >= threshold - 1e-9 if sense == ">=" else value <= threshold + 1e-9)
    return dict(id=f"{family}:{subject}", family=family, subject=subject, passed=bool(ok),
                value=None if value is None else float(value), threshold=threshold, sense=sense,
                margin=None if value is None else float(value - threshold if sense == ">=" else threshold - value),
                direct_inputs=sorted(set(inputs)), msg=msg, **extra)


def universe_openings(snap, cfg, lk=None):
    """doors and windows linked to at least one space of the universe (room / circulation / stair)"""
    lk = lk if lk is not None else links(snap, cfg)
    return {g: op for g, op in snap.openings.items() if lk.get(g)}


def r1_door_width(snap, cfg, lk=None):
    t = rs_of(cfg)["door_width"]
    return {r["id"]: r for r in (_res("door_width", g, op.width, t, [g], f"width {op.width:.3f}")
                                 for g, op in universe_openings(snap, cfg, lk).items() if op.kind == "door")}


def clear_segments(snap, wg):
    """clear intervals [(s0, s1)] along the host centre line (s from `start`): the body extent minus, for every
    joined wall P, s_X +/- (t_P / 2) / |sin(angle)|, s_X = where P's centre line crosses the host's"""
    w = snap.walls[wg]
    a, u, n, L = wall_frame(w)
    cuts = []
    for pg in w.joined:
        p = snap.walls.get(pg)
        if p is None:
            continue
        pa, pu, _, _ = wall_frame(p)
        sin = abs(u[0] * pu[1] - u[1] * pu[0])
        if sin < 1e-6:
            continue
        # a + s u = pa + t pu  ->  solve for s
        m = np.array([[u[0], -pu[0]], [u[1], -pu[1]]])
        s, _ = np.linalg.solve(m, pa - a)
        hw = p.thickness / 2 / sin
        cuts.append((s - hw, s + hw))
    segs, cur = [], 0.0
    for c0, c1 in sorted(cuts):
        if c0 > cur:
            segs.append((cur, min(c0, L)))
        cur = max(cur, c1)
    if cur < L:
        segs.append((cur, L))
    return [(s0, s1) for s0, s1 in segs if s1 > s0]


def r2_opening_fit(snap, cfg, lk=None):
    ec, lint = cfg.thresholds["edge_clear"], cfg.thresholds["lintel"]
    out = {}
    for g, op in universe_openings(snap, cfg, lk).items():
        w = snap.walls.get(op.host)
        if w is None:
            continue
        a, u, _, _ = wall_frame(w)
        c = float((_xy(op.centre) - a) @ u)
        lo, hi = c - op.width / 2, c + op.width / 2
        segs = clear_segments(snap, op.host)
        seg = next((s for s in segs if s[0] <= c <= s[1]), None)
        margin = -1.0 if seg is None else min(lo - seg[0], seg[1] - hi)
        others = [o for o in snap.openings.values() if o.host == op.host and o.guid != g]
        for o in others:
            oc = float((_xy(o.centre) - a) @ u)
            margin = min(margin, max(oc - o.width / 2 - hi, lo - (oc + o.width / 2)))
        top = w.height - lint - (op.sill + op.height)
        value = min(margin - ec, top) + ec          # reported value: edge clearance, or lintel deficit if it binds
        r = _res("opening_fit", g, value, ec, [g, op.host, *w.joined, *(o.guid for o in others)],
                 f"edge clearance {margin:.3f}, headroom to lintel {top:.3f}",
                 criteria=dict(edge_clear=(margin, ec, ">="), lintel_headroom=(top, 0.0, ">=")))
        out[r["id"]] = r
    return out


def space_portals(snap, cfg, sg, lk):
    """R3 portals of space sg: the nearest boundary point to the centre of every door linked to sg, and the
    virtual-boundary segments of sg (lines)"""
    poly = snap.spaces[sg].polygon
    ring = poly.exterior
    out, ids = [], []
    for g, ss in lk.items():
        op = snap.openings[g]
        if op.kind == "door" and sg in ss:
            out.append(Point(ring.interpolate(ring.project(Point(op.centre))).coords[0]))
            ids.append(g)
    for g, v in snap.virtuals.items():
        if sg in v.spaces:
            out.append(MultiLineString([LineString(s) for s in v.segments]))
            ids.append(g)
    return out, ids


def fill_narrowings(poly, depth, length):
    """OIB-RL 4 §2.5.1: a local narrowing <= `depth` deep over <= `length` is ignored. The pieces of the polygon's
    minimum rotated rectangle that the polygon does not cover are added back when no point of the piece lies more
    than `depth` inside the rectangle and the piece is at most `length` long"""
    mrr = poly.minimum_rotated_rectangle
    add = []
    for c in _components(mrr.difference(poly)):
        dmax = max(mrr.exterior.distance(Point(q)) for q in c.exterior.coords)
        cr = np.asarray(c.minimum_rotated_rectangle.exterior.coords)
        long = max(float(np.linalg.norm(cr[1] - cr[0])), float(np.linalg.norm(cr[2] - cr[1])))
        if dmax <= depth + 1e-6 and long <= length + 1e-6:
            add.append(c)
    return unary_union([poly] + add).buffer(0) if add else poly


def r3_corridor_width(snap, cfg, lk=None):
    lk = lk if lk is not None else links(snap, cfg)
    rs = rs_of(cfg)
    out = {}
    for sg, role in cfg.roles.items():
        sp = snap.spaces.get(sg)
        if role != "circulation" or sp is None or sp.polygon is None or sp.polygon.is_empty:
            continue
        portals, ids = space_portals(snap, cfg, sg, lk)
        if len(portals) < 2:
            continue
        cls = cfg.space_attr.get(sg, {}).get("circ_class", "common")
        t = rs["corridor_width"][cls]
        poly = fill_narrowings(sp.polygon, *rs["narrowing"]) if rs["narrowing"] else sp.polygon
        b = bottleneck_width(poly, portals)
        r = _res("corridor_width", sg, b, t, [sg, *ids], f"walking-path bottleneck {b:.4f} over {len(ids)} portals",
                 portals=ids, corridor_class=cls)
        out[r["id"]] = r
    return out


def r4_room_area(snap, cfg):
    rs = rs_of(cfg)
    t = rs["room_area"]
    if t is None:
        return {}
    return {r["id"]: r for r in (_res("room_area", sg, snap.spaces[sg].polygon.area, t, [sg],
                                      f"area {snap.spaces[sg].polygon.area:.4f}")
                                 for sg, role in cfg.roles.items() if role == "room" and sg in snap.spaces
                                 and snap.spaces[sg].polygon is not None
                                 and (rs["area_scope"] != "habitable" or _habitable(cfg, sg)))}


def r5_window_ratio(snap, cfg, lk=None):
    lk = lk if lk is not None else links(snap, cfg)
    rs = rs_of(cfg)
    t = rs["window_ratio"]
    out = {}
    for sg, role in cfg.roles.items():
        sp = snap.spaces.get(sg)
        if role != "room" or sp is None or sp.polygon is None:
            continue
        if rs["window_scope"] == "habitable" and not _habitable(cfg, sg):
            continue
        wins = [g for g, ss in lk.items() if sg in ss and snap.walls[snap.openings[g].host].external and (
            snap.openings[g].kind == "window" or (rs["glazed_doors"] and snap.openings[g].kind == "door"
                                                  and cfg.door_attr.get(g, {}).get("main_window")))]
        glaz = sum(snap.openings[g].width * snap.openings[g].height for g in wins)
        ratio = glaz / sp.polygon.area if sp.polygon.area > 1e-9 else 0.0
        r = _res("window_ratio", sg, ratio, t, [sg, *wins, *(snap.openings[g].host for g in wins)],
                 f"glazing {glaz:.3f} m2 / {sp.polygon.area:.3f} m2", windows=sorted(wins))
        out[r["id"]] = r
    return out


def entrance_doors(snap, cfg, lk, unit):
    """apartment entrance doors of `unit`: flagged doors (cfg.door_attr entrance) linking a Flat space of the unit"""
    return sorted(g for g, ss in lk.items() if cfg.door_attr.get(g, {}).get("entrance") and any(
        cfg.space_attr.get(s, {}).get("unit") == unit and cfg.space_attr.get(s, {}).get("category") == "Flat"
        for s in ss))


def r6_reachable(snap, cfg, lk):
    """rule sets A/B: a room of a flat is reachable through doors, inside its unit, from the flat's entrance door; a
    room outside flats is reachable from common circulation (category 'Connection room') or has an exterior door"""
    adj = collections.defaultdict(set)
    for g, ss in lk.items():
        if snap.openings[g].kind == "door" and len(ss) >= 2:
            for a in ss:
                for b in ss:
                    if a != b:
                        adj[a].add((b, g))
    out = {}
    for sg, role in cfg.roles.items():
        if role != "room" or sg not in snap.spaces:
            continue
        at = cfg.space_attr.get(sg, {})
        if at.get("category") == "Flat":
            ent = entrance_doors(snap, cfg, lk, at.get("unit"))
            ok_space = lambda s: cfg.space_attr.get(s, {}).get("unit") == at.get("unit") and \
                cfg.space_attr.get(s, {}).get("category") == "Flat"  # noqa: E731
            start = {s for e in ent for s in lk[e] if ok_space(s)}
            how = f"from entrance door(s) {ent}"
        else:
            ok_space = lambda s: cfg.space_attr.get(s, {}).get("category") != "Flat"  # noqa: E731
            start = {s for s in cfg.roles if cfg.space_attr.get(s, {}).get("category") == "Connection room"}
            ext = [g for g, ss in lk.items() if ss == [sg] and snap.openings[g].kind == "door"
                   and snap.walls[snap.openings[g].host].external]
            if ext:
                start.add(sg)
            how = "from common circulation" + (" or an exterior door" if ext else "")
        seen, todo, used = set(start), list(start), []
        while todo:
            a = todo.pop()
            for b, g in adj.get(a, ()):
                if b not in seen and ok_space(b) and b in cfg.roles:
                    seen.add(b)
                    used.append(g)
                    todo.append(b)
        r = _res("egress", sg, 1 if sg in seen else 0, 1, [sg, *sorted(set(used))], f"reachable {how}: {sg in seen}")
        out[r["id"]] = r
    return out


def r6_egress(snap, cfg, lk=None):
    lk = lk if lk is not None else links(snap, cfg)
    if rs_of(cfg)["egress"] == "reachable":
        return r6_reachable(snap, cfg, lk)
    out = {}
    for sg, role in cfg.roles.items():
        if role != "room" or sg not in snap.spaces:
            continue
        doors = sorted(g for g, ss in lk.items() if sg in ss and snap.openings[g].kind == "door"
                       and any(cfg.roles.get(o) == "circulation" for o in ss if o != sg))
        circ = sorted({o for g in doors for o in lk[g] if cfg.roles.get(o) == "circulation"})
        r = _res("egress", sg, len(doors), 1, [sg, *doors, *circ], f"{len(doors)} door(s) to circulation",
                 doors=doors)
        out[r["id"]] = r
    return out


def route_network(snap, cfg, lk=None):
    """the R7 network: nodes = door centres ('d:<guid>') and exit points ('x:<i>'); edges = geodesics inside each
    traversable space between its portals. Returns (edges {node: [(node, length, space)]}, exits {node: (storey,
    exit element)})."""
    lk = lk if lk is not None else links(snap, cfg)
    allowed = {"room", "circulation"} if cfg.route_through == "any" else {"circulation"}
    edges, best = collections.defaultdict(list), {}
    exits = {}
    exit_door = {e["guid"] for es in cfg.exits.values() for e in es if e["kind"] == "door"}
    for d in exit_door:
        if d in snap.openings:
            exits[f"d:{d}"] = (snap.openings[d].storey, d)
    for sg, role in cfg.roles.items():
        sp = snap.spaces.get(sg)
        if role not in allowed or sp is None or sp.polygon is None or sp.polygon.is_empty:
            continue
        doors = [g for g, ss in lk.items() if sg in ss and snap.openings[g].kind == "door"
                 and (len(ss) >= 2 or g in exit_door or cfg.door_attr.get(g, {}).get("entrance"))]
        region = unary_union([sp.polygon] + [throat(snap.openings[g], snap.walls[snap.openings[g].host])
                                             for g in doors])
        nodes = [f"d:{g}" for g in doors]
        pts = [snap.openings[g].centre for g in doors]
        if role == "circulation" and any(e["kind"] == "virtual" for e in cfg.exits.get(sp.storey, [])):
            for vg, v in snap.virtuals.items():
                if sg in v.spaces and any(cfg.roles.get(o) == "stair" for o in v.spaces if o != sg):
                    for i, p in enumerate(_sample_segments(v.segments)):
                        nodes.append(f"x:{vg}:{i}")
                        pts.append(p)
                        exits[f"x:{vg}:{i}"] = (sp.storey, vg)
        geo = geodesic_graph(region, pts)
        for (i, j), d in geo.items():
            if i != j and not nodes[i].startswith("x:"):
                best[(nodes[i], nodes[j])] = min(best.get((nodes[i], nodes[j]), (math.inf, None)), (d, sg))
    for (a, b), (d, sg) in sorted(best.items()):
        edges[a].append((b, d, sg))
    return edges, exits


def r7_route_distance(snap, cfg, lk=None, net=None):
    """for each room: min over its doors of [geodesic in the room from its centroid to the door centre] + shortest
    path over the route network from that door to an exit of the room's storey"""
    lk = lk if lk is not None else links(snap, cfg)
    edges, exits = net if net is not None else route_network(snap, cfg, lk)
    t = rs_of(cfg)["route_distance"]
    out, missing = {}, []
    for sg, role in cfg.roles.items():
        sp = snap.spaces.get(sg)
        if role != "room" or sp is None or sp.polygon is None or sp.polygon.is_empty:
            continue
        targets = {n for n, (st, _) in exits.items() if st == sp.storey}
        doors = [g for g, ss in lk.items() if sg in ss and snap.openings[g].kind == "door"
                 and (len(ss) >= 2 or f"d:{g}" in targets)]
        if not doors or not targets:
            missing.append(sg)
            continue
        cen = sp.polygon.centroid
        start = cen if sp.polygon.covers(cen) else sp.polygon.representative_point()
        region = unary_union([sp.polygon] + [throat(snap.openings[g], snap.walls[snap.openings[g].host])
                                             for g in doors])
        geo = geodesic_graph(region, [start.coords[0]] + [snap.openings[g].centre for g in doors])
        sources = {f"d:{g}": geo[(0, i + 1)] for i, g in enumerate(doors) if (0, i + 1) in geo}
        L, path = dijkstra(edges, sources, targets)
        if not path:
            missing.append(sg)
            continue
        legs = [sg] + [next(s for n, _, s in edges[a] if n == b) for a, b in zip(path, path[1:])]
        dpath = [n[2:] for n in path if n.startswith("d:")]
        exit_el = exits[path[-1]][1]
        seq = [sg]                                   # room, door, space, door, space, ..., exit element
        for k, node in enumerate(path):
            seq.append(node[2:] if node.startswith("d:") else exits[node][1])
            if k + 1 < len(path):
                seq.append(legs[k + 1])
        r = _res("route_distance", sg, L, t, [sg, *dpath, *legs[1:], exit_el],
                 f"route {L:.3f} via {len(dpath)} door(s), {len(set(legs))} space(s)", path=seq,
                 spaces=list(dict.fromkeys(legs)), doors=dpath, exit=exit_el,
                 centroid_start=bool(sp.polygon.covers(cen)))
        out[r["id"]] = r
    return out, missing


def _dijkstra_all(edges, sources):
    dist, prev = dict(sources), {}
    pq = [(d, s) for s, d in sources.items()]
    heapq.heapify(pq)
    while pq:
        d, i = heapq.heappop(pq)
        if d > dist.get(i, math.inf):
            continue
        for j, w, sp in edges.get(i, ()):
            if d + w < dist.get(j, math.inf) - 1e-12:
                dist[j] = d + w
                prev[j] = (i, sp)
                heapq.heappush(pq, (d + w, j))
    return dist, prev


def r7_oib(snap, cfg, lk=None):
    """rule set B (OIB-RL 2 §5.1.1-5.1.2): walking length from each apartment entrance door (its centre) to the
    nearest point of a qualifying stair flight's virtual boundary on its storey, or to an exit door of cfg.exits"""
    lk = lk if lk is not None else links(snap, cfg)
    t = rs_of(cfg)["route_oib"]
    storeys = {sp.storey for sp in snap.spaces.values()}
    ex = {st: [{"kind": "virtual"}] + [e for e in cfg.exits.get(st, []) if e["kind"] == "door"] for st in storeys}
    edges, exits = route_network(snap, Config(cfg.roles, ex, "any", door_attr=cfg.door_attr), lk)
    out = {}
    for e in sorted(g for g in lk if cfg.door_attr.get(g, {}).get("entrance") and lk[g]):
        st = snap.openings[e].storey
        targets = {n for n, (s_, _) in exits.items() if s_ == st}
        L, path = dijkstra(edges, {f"d:{e}": 0.0}, targets)
        if not path:
            continue
        legs = [next(s for n, _, s in edges[a] if n == b) for a, b in zip(path, path[1:])]
        dpath = [n[2:] for n in path if n.startswith("d:")]
        r = _res("route_oib", e, L, t, [e, *dpath, *legs, exits[path[-1]][1]],
                 f"entrance door to stair/exit {L:.3f}", spaces=list(dict.fromkeys(legs)), doors=dpath,
                 exit=exits[path[-1]][1], path=[e] + legs)
        out[r["id"]] = r
    return out


def r7_adb(snap, cfg, lk=None):
    """rule set B, second reading (UK ADB Vol. 1 §3.18b): for each habitable room of a flat, the travel distance from
    the flat entrance door to the farthest point of the room (max over the room polygon's vertices of the shortest
    walking path from the entrance door centre through the flat's own spaces)"""
    lk = lk if lk is not None else links(snap, cfg)
    t = rs_of(cfg)["travel_adb"]
    edges, _ = route_network(snap, Config(cfg.roles, {}, "any", door_attr=cfg.door_attr), lk)
    out = {}
    for sg, role in cfg.roles.items():
        sp = snap.spaces.get(sg)
        at = cfg.space_attr.get(sg, {})
        if role != "room" or not at.get("habitable") or at.get("category") != "Flat" or sp is None \
                or sp.polygon is None:
            continue
        unit = at.get("unit")
        ent = entrance_doors(snap, cfg, lk, unit)
        if not ent:
            continue
        eu = {a: [(b, d, s) for b, d, s in lst if cfg.space_attr.get(s, {}).get("unit") == unit
                  and cfg.space_attr.get(s, {}).get("category") == "Flat"] for a, lst in edges.items()}
        dist, prev = _dijkstra_all(eu, {f"d:{e}": 0.0 for e in ent})
        doors = [g for g, ss in lk.items() if sg in ss and snap.openings[g].kind == "door" and f"d:{g}" in dist]
        if not doors:
            continue
        region = unary_union([sp.polygon] + [throat(snap.openings[g], snap.walls[snap.openings[g].host])
                                             for g in doors])
        verts = [tuple(c) for c in list(sp.polygon.exterior.coords)[:-1]]
        geo = geodesic_graph(region, [snap.openings[g].centre for g in doors] + verts)
        best, arg = -1.0, None
        for j in range(len(verts)):
            cands = [(dist[f"d:{g}"] + geo[(i, len(doors) + j)], g) for i, g in enumerate(doors)
                     if (i, len(doors) + j) in geo]
            if cands:
                v, g = min(cands)
                if v > best:
                    best, arg = v, g
        if arg is None:
            continue
        seq, node = [sg], f"d:{arg}"
        dpath = [arg]
        while node in prev:
            node, s_ = prev[node]
            seq.append(s_)
            dpath.append(node[2:])
        r = _res("travel_adb", sg, best, t, [sg, *dpath, *seq[1:]], f"entrance door to farthest point {best:.3f}",
                 spaces=list(dict.fromkeys(seq)), doors=dpath[::-1])
        out[r["id"]] = r
    return out


def run_checks(snap, cfg):
    lk = links(snap, cfg)
    rs = rs_of(cfg)
    out = {}
    out.update(r1_door_width(snap, cfg, lk))
    if rs.get("opening_fit", True):
        out.update(r2_opening_fit(snap, cfg, lk))
    out.update(r3_corridor_width(snap, cfg, lk))
    out.update(r4_room_area(snap, cfg))
    out.update(r5_window_ratio(snap, cfg, lk))
    out.update(r6_egress(snap, cfg, lk))
    if rs["route_distance"] is not None:
        out.update(r7_route_distance(snap, cfg, lk)[0])
    if rs["route_oib"] is not None:
        out.update(r7_oib(snap, cfg, lk))
    if rs["travel_adb"] is not None:
        out.update(r7_adb(snap, cfg, lk))
    if rs.get("served_area"):
        out.update(r8_served_area(snap, cfg, out))
    return apply_limits(out, cfg.limits)


def r8_served_area(snap, cfg, res):
    """TWP: for each storey exit (the last element of an R7 route_distance route: the EG main entrance door, or the
    lobby-stair virtual boundary), the summed floor area (polygon area, as R4) of the habitable rooms whose route ends
    there. Passes iff the sum <= the exit's limit (cfg.limits; no limit = no check)."""
    by = collections.defaultdict(list)
    for r in res.values():
        if r["family"] == "route_distance" and r.get("path") and _habitable(cfg, r["subject"]):
            by[r["path"][-1]].append(r)
    out = {}
    for ex, rs_ in sorted(by.items()):
        cid = f"served_area:{ex}"
        if cid not in cfg.limits:
            continue
        rooms = sorted(r["subject"] for r in rs_)
        area = sum(snap.spaces[s].polygon.area for s in rooms)
        inputs = {i for r in rs_ for i in r["direct_inputs"]}
        r = _res("served_area", ex, area, cfg.limits[cid], [ex, *inputs], f"{len(rooms)} habitable rooms "
                 f"{area:.3f} m2", rooms=rooms, spaces=list(dict.fromkeys(s for r in rs_ for s in r["spaces"])))
        out[r["id"]] = r
    return out


def apply_limits(out, limits):
    """per-instance limits: threshold, pass/fail and margin re-evaluated on the reported value"""
    for cid, L in limits.items():
        r = out.get(cid)
        if r is None or r["threshold"] == L:
            continue
        v, sense = r["value"], r["sense"]
        r.update(threshold=L, passed=bool(v is not None and (v >= L - 1e-9 if sense == ">=" else v <= L + 1e-9)),
                 margin=None if v is None else float(v - L if sense == ">=" else L - v))
    return out


# ----------------------------------------------------------------------------- hop measures
def circulation_hops(snap, result, wall_guid):
    """hop class input for a flip: R3/R4/R5/R6 -> 1 when the wall bounds the subject space; R7 -> 1 + the number
    of doors between the room and the first space on the route the wall bounds (room = 1, the next space = 2, ...).
    None when the wall bounds no space the check reads."""
    if result.get("spaces"):                              # route-like checks (R7 readings): ordered from the subject
        for k, s in enumerate(result["spaces"]):
            if wall_guid in bounding_walls(snap, s):
                return k + 1
        return None
    sg = result["subject"]
    if sg in snap.spaces and wall_guid in bounding_walls(snap, sg):
        return 1
    return None


def hop_class(h):
    if h is None:
        return None
    return "d<=1" if h <= 1 else "d=2" if h == 2 else "d>=3"


NATIVE_RELS = ("IfcRelSpaceBoundary", "IfcRelConnectsPathElements", "IfcRelVoidsElement+IfcRelFillsElement")


def native_graph(f):
    """undirected adjacency {GlobalId: set(GlobalId)} over native relations only: IfcRelSpaceBoundary (space <->
    bounding element, physical or virtual), IfcRelConnectsPathElements (wall <-> wall), and IfcRelVoidsElement +
    IfcRelFillsElement composed (host <-> door/window, one hop). Storey containment (IfcRelContainedInSpatialStructure)
    and aggregation (IfcRelAggregates) are never edges."""
    adj = collections.defaultdict(set)

    def add(a, b):
        if a is not None and b is not None and a.GlobalId != b.GlobalId:
            adj[a.GlobalId].add(b.GlobalId)
            adj[b.GlobalId].add(a.GlobalId)

    for b in f.by_type("IfcRelSpaceBoundary"):
        add(b.RelatingSpace, b.RelatedBuildingElement)
    for r in f.by_type("IfcRelConnectsPathElements"):
        add(r.RelatingElement, r.RelatedElement)
    for v in f.by_type("IfcRelVoidsElement"):
        for fr in v.RelatedOpeningElement.HasFillings or []:
            add(v.RelatingBuildingElement, fr.RelatedBuildingElement)
    return adj


def native_hops(adj, start, goals):
    """BFS distance (edges of `native_graph`) from `start` to each goal; None when unreachable"""
    dist, frontier = {start: 0}, [start]
    while frontier and not set(goals) <= set(dist):
        nxt = []
        for i in frontier:
            for j in sorted(adj.get(i, ())):
                if j not in dist:
                    dist[j] = dist[i] + 1
                    nxt.append(j)
        frontier = nxt
    return [dist.get(g) for g in goals]


# ----------------------------------------------------------------------------- IFC -> Snapshot
def space_deriver(f, meshes):
    """the room re-derivation used for space polygons (rooms.py variant B) with walls only: IfcWall bodies (and the
    parts of the two walls kept as delivered), host-clipped opening sections, and vertical virtual boundaries.
    Columns, members, plates and curtain walls are not space boundaries."""
    from bimforesight.benchmark.twp import geom as G
    from bimforesight.benchmark.twp import rooms as R
    bounding, parent = G.bounding_elements(f)
    ids = [e.id() for e in bounding if e.is_a("IfcWall") or (e.is_a("IfcBuildingElementPart")
                                                            and f.by_id(parent[e.id()]).is_a("IfcWall"))]
    kids = {}
    for p, a in parent.items():
        kids.setdefault(a, []).append(p)
    openings = [(o.id(), [v.RelatingBuildingElement.id()] + kids.get(v.RelatingBuildingElement.id(), []))
                for o in f.by_type("IfcOpeningElement") for v in o.VoidsElements
                if v.RelatingBuildingElement.is_a("IfcWall")]
    return R.Deriver(meshes, ids, openings, G.virtual_boundaries(f, G.scale(f)))


def snapshot_from_ifc(f, meshes, D, feet, space_guids, storey_cut=None, seeds=None):
    """Snapshot of an IFC state. `meshes` = tessellated bodies (geom.tessellate, world m), `D` = `space_deriver` on
    them, `feet` = validate.feet_of (footprint + base z per space id), `space_guids` = spaces to re-derive, `seeds`
    = optional {space GlobalId: shapely Point} inside the space (after an edit: inside the rest-state polygon and
    outside the moved wall). Cut height per storey = space base + geom.CUT (the deriver's zkey), shared by walls,
    virtual boundaries and rooms."""
    from bimforesight.benchmark.twp import geom as G
    import ifcopenshell.util.element as uel
    sc = G.scale(f)
    spaces, cut = {}, dict(storey_cut or {})
    for sp in f.by_type("IfcSpace"):
        if sp.GlobalId not in space_guids or feet.get(sp.id(), (None,))[0] is None:
            continue
        st = G.storey_of(sp)
        st = st.Name if st else None
        poly = D.room(*feet[sp.id()][:2], seed=(seeds or {}).get(sp.GlobalId))[0]
        cut.setdefault(st, D.zkey(feet[sp.id()][1]))
        spaces[sp.GlobalId] = Space(sp.GlobalId, st, poly)
    walls = {}
    for w in f.by_type("IfcWall"):
        if G.layer_usage(w) is None or w.id() not in meshes or G.axis_world(w, sc) is None:
            continue
        st = G.storey_of(w)
        st = st.Name if st else None
        z0, z1 = G.zrange(meshes[w.id()])
        m = G.world_matrix(w, sc)
        u = m[:2, 0] / np.linalg.norm(m[:2, 0])
        nrm = m[:2, 1] / np.linalg.norm(m[:2, 1])          # the layer set's +y (placements may be mirrored)
        off, t = G.centre_offset(w, sc)
        a0 = np.asarray(G.axis_world(w, sc)[0])
        zc = cut.get(st) if cut.get(st) is not None and z0 < cut[st] < z1 else z0 + min(G.CUT, 0.5 * (z1 - z0))
        sec = G.section_polygon(meshes[w.id()], zc)
        if sec.is_empty:
            continue
        xs = [float((np.asarray(c) - a0) @ u) for g in getattr(sec, "geoms", [sec]) for c in g.exterior.coords]
        line0 = a0 + nrm * off
        ext = uel.get_psets(w).get("Pset_WallCommon", {}).get("IsExternal")
        joined = [p.GlobalId for p in _partners(w)]
        walls[w.GlobalId] = Wall(w.GlobalId, st, tuple(line0 + u * min(xs)), tuple(line0 + u * max(xs)), t, z0,
                                 z1 - z0, bool(ext), sorted(joined), sec)
    openings = {}
    for el in list(f.by_type("IfcDoor")) + list(f.by_type("IfcWindow")):
        if el.id() not in meshes or not el.FillsVoids:
            continue
        host = el.FillsVoids[0].RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement
        w = walls.get(host.GlobalId)
        if w is None:
            continue
        a, u, n, _ = wall_frame(w)
        v = meshes[el.id()][0]
        s = (v[:, :2] - a) @ u
        c = a + u * 0.5 * (s.min() + s.max())
        st = G.storey_of(el)
        openings[el.GlobalId] = Opening(el.GlobalId, "door" if el.is_a("IfcDoor") else "window",
                                        st.Name if st else None, host.GlobalId, tuple(c), float(el.OverallWidth or 0),
                                        float(el.OverallHeight or 0), float(v[:, 2].min()) - w.base)
    virtuals = _virtuals(f, sc, cut)
    return Snapshot(walls, openings, spaces, virtuals)


def _partners(w):
    out = [r.RelatedElement for r in w.ConnectedTo if r.is_a("IfcRelConnectsPathElements")]
    return out + [r.RelatingElement for r in w.ConnectedFrom if r.is_a("IfcRelConnectsPathElements")]


def _virtuals(f, sc, cut):
    """IfcVirtualElement -> Virtual: the spaces it bounds and its plane(s) cut at the storey's cut height"""
    from bimforesight.benchmark.twp import geom as G
    import ifcopenshell.util.placement as upl
    acc = {}
    for b in f.by_type("IfcRelSpaceBoundary"):
        e = b.RelatedBuildingElement
        if e is None or not e.is_a("IfcVirtualElement") or b.RelatingSpace is None:
            continue
        st = G.storey_of(b.RelatingSpace)
        st = st.Name if st else None
        rec = acc.setdefault(e.GlobalId, dict(storey=st, spaces=set(), segs=[]))
        rec["spaces"].add(b.RelatingSpace.GlobalId)
        z = cut.get(st)
        cg = b.ConnectionGeometry
        surf = cg.SurfaceOnRelatingElement if cg is not None else None
        if z is None or surf is None or not surf.is_a("IfcCurveBoundedPlane") or rec["segs"]:
            continue
        pos = upl.get_axis2placement(surf.BasisSurface.Position).copy()
        pos[:3, 3] *= sc
        wp = G.world_matrix(b.RelatingSpace, sc) @ pos
        if abs(wp[2, 2]) > 0.5:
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
                    pts2 += [(p.Coordinates[0] * sc, p.Coordinates[1] * sc) for p in seg.ParentCurve.Points]
        pts3 =[wp @ np.array((x, y, 0.0, 1.0)) for x, y in pts2]
        hits = [p1[:2] + (z - p1[2]) / (p2[2] - p1[2]) * (p2[:2] - p1[:2])
                for p1, p2 in zip(pts3, pts3[1:] + pts3[:1]) if (p1[2] - z) * (p2[2] - z) < 0]
        if len(hits) >= 2:
            L, p, q = max(((float(np.linalg.norm(a - c)), a, c) for i, a in enumerate(hits) for c in hits[i + 1:]),
                          key=lambda x: x[0])
            if L > 0.01:
                rec["segs"].append((tuple(map(float, p)), tuple(map(float, q))))
    return {g: Virtual(g, r["storey"], r["segs"], sorted(r["spaces"])) for g, r in acc.items() if r["segs"]}
