"""Deterministic compliance checkers R1-R7 on the MR48 kernel model.

Every check instance records the element ids it reads. ``direct_inputs`` are what the checker reads directly;
``transitive_inputs`` add the elements whose geometry decides the attributes it reads (the bounding walls of a room
or corridor, the corridor walls that set a route's centreline). Missed-flip attribution uses the transitive inputs.

Rule set (thresholds after IBC):
  R1 door_width     IfcDoor.OverallWidth >= 0.85 m
  R2 opening_fit    door/window lies in one clear wall segment with >= 0.10 m to wall ends / joined-wall faces /
                    neighbouring openings, and sill + height <= wall height - 0.20 m (lintel)
  R3 corridor_width corridor clear width >= 1.12 m
  R4 room_area      room NetFloorArea >= 6.5 m^2
  R5 window_ratio   glazing area in the room's external walls / floor area >= 0.08
  R6 egress         every room has >= 1 door on a wall it shares with a corridor
  R7 route_distance route from the room's egress door to the corridor's east end <= 8.0 m, on rooms that carry
                    the ``Pilot_RouteDistance`` property set (door, corridor)

Each result keeps the rounded primary ``value`` / ``criteria`` and the unrounded ``criteria_raw``
``{name: {value, threshold, sense, unit, deciding}}``. ``deciding=False`` marks auxiliary inclusion clearances
(distance of an opening centre from the room-extent edge that decides whether it is counted); they never decide
pass/fail and are used only by the bilateral margin filter.
"""
from __future__ import annotations

from bimforesight.kernel import model as bk

RULES = {
    "door_width": 0.85,
    "edge_clear": 0.10,
    "lintel": 0.20,
    "corridor_width": 1.12,
    "room_area": 6.5,
    "window_ratio": 0.08,
}
ROUTE_PSET = "Pilot_RouteDistance"
ROUTE_MAX = 8.0
FAMILIES = ("door_width", "opening_fit", "corridor_width", "room_area", "window_ratio", "egress", "route_distance")
UNIT = {
    ("door_width", "door_width"): "length",
    ("opening_fit", "edge_clear"): "length",
    ("opening_fit", "lintel_headroom"): "length",
    ("corridor_width", "corridor_width"): "length",
    ("room_area", "room_area"): "area",
    ("window_ratio", "window_ratio"): "ratio",
    ("window_ratio", "window_inclusion_clearance"): "length",
    ("egress", "egress"): "count",
    ("egress", "door_inclusion_clearance"): "length",
    ("route_distance", "route_length"): "length",
}
# near-threshold tolerance per family (value units): used only to tag rounding-type prediction errors
NEAR = {"door_width": 0.005, "opening_fit": 0.005, "corridor_width": 0.005, "room_area": 0.02,
        "window_ratio": 0.001, "egress": 0.0, "route_distance": 0.005}
# tolerance for secondary criteria; others fall back to the family's NEAR
NEAR_CRITERION = {"lintel_headroom": 0.005}

REQUIREMENTS_R1_R6 = f"""R1 door_width: every door has OverallWidth >= {RULES['door_width']} m.
R2 opening_fit: every door/window must sit inside ONE clear segment of its host wall (a segment is bounded by the wall's end faces and by the faces of walls joined to it), keep >= {RULES['edge_clear']} m from both segment ends and from any other opening in the same wall, and sill + height <= wall height - {RULES['lintel']} m.
R3 corridor_width: every corridor has clear width (smaller clear dimension) >= {RULES['corridor_width']} m.
R4 room_area: every room has net floor area >= {RULES['room_area']} m^2.
R5 window_ratio: for every room, total window area (width x height) of windows in the room's EXTERNAL bounding walls whose centre lies within the room's clear extent, divided by the room floor area, >= {RULES['window_ratio']}.
R6 egress: every room has at least one door in a wall it shares with a corridor, with the door centre within the room's clear extent."""

REQUIREMENTS_TEXT = REQUIREMENTS_R1_R6 + f"""
R7 route_distance: for every room registered for route checking (registered rooms are exactly those that have a route_distance check instance in the inventory), take the room's egress door and the corridor it opens onto. P is the door midpoint: along the door's host wall axis P is the centre of the door, (start + end) / 2; across the axis P lies on the host wall's centreline (for a host wall running along x: P_x = door centre, P_y = wall centreline y). From P the route runs perpendicular to the corridor's long axis to the corridor centreline c_y = (corridor clear y_min + corridor clear y_max) / 2, then along the centreline to the corridor's east-end inner face at x = corridor clear x_max (the exit anchor). Route length L = |P_y - c_y| + |corridor clear x_max - P_x|. The check passes iff L <= {ROUTE_MAX} m."""

CHECK_DEFS = """CHECK INSTANCES: one door_width instance per door; one opening_fit instance per door and per window;
one corridor_width instance per corridor; one room_area, one window_ratio and one egress instance per room; one
route_distance instance per room registered for route checking (in many models no room is registered, so there are
no route_distance instances). A check id is "<family>:<subject GUID>" (subject = the door/window or the space).
A check instance exists exactly when its subject exists: deleting a door/window removes its instances (status
after = absent); creating one adds instances (status before = absent)."""


class View:
    """Parsed, check-friendly view of an IFC model."""

    def __init__(self, f):
        self.f = f
        ends, joined = bk.wall_ends(f)
        self.walls = {}
        for w in f.by_type("IfcWall"):
            g = bk.wall_geom(w)
            g["name"] = w.Name
            g["fills"] = [fl.GlobalId for _, fl in bk.wall_openings(w) if fl is not None]
            g["joined"] = sorted(joined[w.GlobalId])
            self.walls[w.GlobalId] = g
        self.fills = {}
        for el in f.by_type("IfcDoor") + f.by_type("IfcWindow"):
            op, wall = bk.host_of(el)
            if wall is None:
                continue
            pos, _ = bk.world_pos(el)
            wg = self.walls[wall.GlobalId]
            lo = pos[0] if wg["orient"] == "x" else pos[1]
            wd = float(el.OverallWidth or 0)
            self.fills[el.GlobalId] = dict(kind="door" if el.is_a("IfcDoor") else "window", name=el.Name,
                                           host=wall.GlobalId, lo=lo, hi=lo + wd, w=wd,
                                           h=float(el.OverallHeight or 0), sill=pos[2])
        self.spaces = {}
        for sp in f.by_type("IfcSpace"):
            ex = bk.psets(sp).get("Pilot_SpaceExtents", {})
            q = bk.psets(sp).get("Qto_SpaceBaseQuantities", {})
            self.spaces[sp.GlobalId] = dict(name=sp.Name, kind=sp.ObjectType, bnd=bk.space_boundaries(sp),
                                            xmin=ex.get("XMin", 0), xmax=ex.get("XMax", 0),
                                            ymin=ex.get("YMin", 0), ymax=ex.get("YMax", 0),
                                            area=float(q.get("NetFloorArea", 0)))

    def segments(self, wg):
        """clear segments of a wall along its axis, and the joined walls bounding them"""
        w = self.walls[wg]
        cuts = []
        for jg in w["joined"]:
            j = self.walls[jg]
            if j["orient"] == w["orient"]:
                continue
            cuts.append((j["perp"] - j["t"] / 2, j["perp"] + j["t"] / 2))
        cuts.sort()
        segs, cur = [], w["start"]
        for a, b in cuts:
            if a > cur:
                segs.append((cur, min(a, w["end"])))
            cur = max(cur, b)
        if cur < w["end"]:
            segs.append((cur, w["end"]))
        return segs


def _crit(family, name, value, threshold, sense, deciding=True):
    return dict(value=float(value), threshold=threshold, sense=sense, unit=UNIT[(family, name)], deciding=deciding)


def _res(cid, family, subject, passed, value, threshold, inputs, msg="", criteria=None):
    """one check result. `value`/`threshold` is the primary criterion; `criteria` lists EVERY criterion that decides
    `passed`, as {name: (value, threshold, sense)} with sense '>=' or '<='. `criteria` is rounded to 4 decimals,
    `criteria_raw` keeps the unrounded values."""
    crit = criteria or {family: (value, threshold, ">=")}
    return dict(id=cid, family=family, subject=subject, passed=bool(passed), value=round(float(value), 4),
                threshold=threshold, inputs=sorted(set(inputs)), msg=msg,
                criteria={k: (round(float(v), 4), t, s) for k, (v, t, s) in crit.items()},
                criteria_raw={k: _crit(family, k, v, t, s) for k, (v, t, s) in crit.items()})


def _base_checks(v):
    """R1-R6 on a parsed view"""
    out = {}
    ec = RULES["edge_clear"]
    for g, d in v.fills.items():
        if d["kind"] == "door":
            cid = f"door_width:{g}"
            out[cid] = _res(cid, "door_width", g, d["w"] >= RULES["door_width"] - 1e-9, d["w"],
                            RULES["door_width"], [g], f"{d['name']} width {d['w']:.3f}")
        w = v.walls[d["host"]]
        segs = v.segments(d["host"])
        c = (d["lo"] + d["hi"]) / 2
        seg = next((s for s in segs if s[0] <= c <= s[1]), None)
        inputs = [g, d["host"], *w["joined"], *w["fills"]]
        if seg is None:
            margin = -1.0
        else:
            margin = min(d["lo"] - seg[0], seg[1] - d["hi"])
        for og in w["fills"]:
            if og == g:
                continue
            o = v.fills.get(og)
            if o is None:
                continue
            gap = max(o["lo"] - d["hi"], d["lo"] - o["hi"])
            margin = min(margin, gap)
        top = w["h"] - RULES["lintel"] - (d["sill"] + d["h"])
        ok = margin >= ec - 1e-9 and top >= -1e-9 and d["w"] > 0
        cid = f"opening_fit:{g}"
        out[cid] = _res(cid, "opening_fit", g, ok, margin, ec, inputs,
                        f"{d['name']} min edge clearance {margin:.3f}, headroom-to-lintel {top:.3f}",
                        criteria={"edge_clear": (margin, ec, ">="), "lintel_headroom": (top, 0.0, ">=")})
    corridors = [g for g, s in v.spaces.items() if s["kind"] == "CORRIDOR"]
    for g, s in v.spaces.items():
        bw = list(s["bnd"].values())
        dx, dy = s["xmax"] - s["xmin"], s["ymax"] - s["ymin"]
        if s["kind"] == "CORRIDOR":
            cw = min(dx, dy)
            cid = f"corridor_width:{g}"
            out[cid] = _res(cid, "corridor_width", g, cw >= RULES["corridor_width"] - 1e-9, cw,
                            RULES["corridor_width"], [g, *bw], f"{s['name']} clear width {cw:.3f}")
            continue
        cid = f"room_area:{g}"
        out[cid] = _res(cid, "room_area", g, s["area"] >= RULES["room_area"] - 1e-9, s["area"],
                        RULES["room_area"], [g, *bw], f"{s['name']} area {s['area']:.3f}")
        glaz, inp = 0.0, [g, *bw]
        for side, wg in s["bnd"].items():
            w = v.walls[wg]
            inp += w["fills"]
            if not w["ext"]:
                continue
            lo, hi = (s["xmin"], s["xmax"]) if w["orient"] == "x" else (s["ymin"], s["ymax"])
            for fg in w["fills"]:
                fd = v.fills.get(fg)
                if fd and fd["kind"] == "window" and lo <= (fd["lo"] + fd["hi"]) / 2 <= hi:
                    glaz += fd["w"] * fd["h"]
        ratio = glaz / s["area"] if s["area"] > 1e-9 else 0.0
        cid = f"window_ratio:{g}"
        out[cid] = _res(cid, "window_ratio", g, ratio >= RULES["window_ratio"] - 1e-9, ratio,
                        RULES["window_ratio"], inp, f"{s['name']} glazing {glaz:.3f} m2 / {s['area']:.3f} m2")
        n_ok, inp = 0, [g, *bw]
        for side, wg in s["bnd"].items():
            w = v.walls[wg]
            inp += w["fills"]
            shared = [cg for cg in corridors if wg in v.spaces[cg]["bnd"].values()]
            inp += shared
            if not shared:
                continue
            lo, hi = (s["xmin"], s["xmax"]) if w["orient"] == "x" else (s["ymin"], s["ymax"])
            for fg in w["fills"]:
                fd = v.fills.get(fg)
                if fd and fd["kind"] == "door" and lo <= (fd["lo"] + fd["hi"]) / 2 <= hi:
                    n_ok += 1
        cid = f"egress:{g}"
        out[cid] = _res(cid, "egress", g, n_ok >= 1, n_ok, 1, inp, f"{s['name']} corridor doors {n_ok}")
    return out


def _inset(c, lo, hi):
    """signed distance of point c inside [lo, hi] (negative = outside)"""
    return min(c - lo, hi - c)


def route_registrations(f):
    """room guid -> (door guid, corridor guid) for rooms carrying the Pilot_RouteDistance pset"""
    out = {}
    for sp in f.by_type("IfcSpace"):
        ps = bk.psets(sp).get(ROUTE_PSET)
        if ps:
            out[sp.GlobalId] = (ps["Door"], ps["Corridor"])
    return out


def door_midpoint(v, door):
    d = v.fills[door]
    w = v.walls[d["host"]]
    mid = (d["lo"] + d["hi"]) / 2.0
    return (mid, w["perp"]) if w["orient"] == "x" else (w["perp"], mid)


def route_length(v, door, corr):
    """-> (L, P, c_y, x_anchor). Raises if the corridor does not run along x (never registered that way)."""
    C = v.spaces[corr]
    if (C["xmax"] - C["xmin"]) < (C["ymax"] - C["ymin"]):
        raise ValueError("route_distance only defined for corridors running along x")
    px, py = door_midpoint(v, door)
    cy = (C["ymin"] + C["ymax"]) / 2.0
    return abs(py - cy) + abs(C["xmax"] - px), (px, py), cy, C["xmax"]


def run_checks(f):
    """-> {check_id: result}. Check ids are stable across edits: f'{family}:{subject_guid}'."""
    v = View(f)
    out = {}
    for cid, r in _base_checks(v).items():
        fam, subj = r["family"], r["subject"]
        cr = r["criteria_raw"]
        if fam in ("room_area", "corridor_width"):
            direct = [subj]
            trans = [subj, *v.spaces[subj]["bnd"].values()]
        else:
            direct = list(r["inputs"])
            trans = list(direct)
        if fam in ("window_ratio", "egress"):
            s = v.spaces[subj]
            clears = []
            for wg in s["bnd"].values():
                w = v.walls[wg]
                if fam == "window_ratio" and not w["ext"]:
                    continue
                if fam == "egress" and not any(wg in v.spaces[c]["bnd"].values()
                                               for c, sc in v.spaces.items() if sc["kind"] == "CORRIDOR"):
                    continue
                lo, hi = (s["xmin"], s["xmax"]) if w["orient"] == "x" else (s["ymin"], s["ymax"])
                kind = "window" if fam == "window_ratio" else "door"
                for fg in w["fills"]:
                    fd = v.fills.get(fg)
                    if fd and fd["kind"] == kind:
                        clears.append(abs(_inset((fd["lo"] + fd["hi"]) / 2, lo, hi)))
            if clears:
                name = "window_inclusion_clearance" if fam == "window_ratio" else "door_inclusion_clearance"
                cr[name] = _crit(fam, name, min(clears), 0.0, "abs", deciding=False)
        r["direct_inputs"] = sorted(set(direct))
        r["transitive_inputs"] = sorted(set(trans))
        out[cid] = r
    for room, (door, corr) in sorted(route_registrations(f).items()):
        cid = f"route_distance:{room}"
        if door not in v.fills or corr not in v.spaces:
            raise ValueError(f"{cid}: registered door/corridor missing")
        host = v.fills[door]["host"]
        if host not in v.spaces[corr]["bnd"].values():
            raise ValueError(f"{cid}: door host wall is not a corridor boundary")
        L, (px, py), cy, xa = route_length(v, door, corr)
        passed = L <= ROUTE_MAX + 1e-9
        direct = [room, door, corr]
        trans = direct + list(v.spaces[corr]["bnd"].values()) + [host]
        out[cid] = dict(id=cid, family="route_distance", subject=room, passed=bool(passed), value=round(L, 4),
                        threshold=ROUTE_MAX, inputs=sorted(set(direct)),
                        msg=f"{v.spaces[room]['name']} route {L:.3f} (P=({px:.3f},{py:.3f}) c_y={cy:.3f} x_exit={xa:.3f})",
                        criteria={"route_length": (round(L, 4), ROUTE_MAX, "<=")},
                        criteria_raw={"route_length": _crit("route_distance", "route_length", L, ROUTE_MAX, "<=")},
                        direct_inputs=sorted(set(direct)), transitive_inputs=sorted(set(trans)))
    return out


def margin_of(unit):
    """strict bilateral margins used when items are built; counts have no margin"""
    return {"length": 0.01, "area": 0.05, "ratio": 0.005}.get(unit)


def signed_slack(c):
    """distance from the decision boundary in the criterion's own sense (abs for auxiliary clearances)"""
    v, t = c["value"], float(c["threshold"])
    if c["sense"] == ">=":
        return v - t
    if c["sense"] == "<=":
        return t - v
    return abs(v) - t
