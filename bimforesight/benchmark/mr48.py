"""Multi-room strip-stacking generator of the MR48 buildings.

Building layout:
  * `rooms{n}` bands with any n (n = int(kind[5:]));
  * several corridor strips;
  * `court` bands: an open light court between two room bands (no IfcSpace). Both of its horizontal walls are
    external facades (IsExternal = True, t = 0.30 m), so every room keeps exactly one external facade wall for R5
    windows even when the building has several double-loaded corridors;
  * R7 route_distance registered on EVERY room (each room's door opens onto the corridor its band faces).

Layouts (S -> N; every room band faces exactly one corridor; per-room element structure is identical at every
scale: 1 door on the corridor wall + 1 window on the facade wall, so n_checks = 7 * rooms + corridors):
   3 rooms: rooms1 / corridor / rooms2                                   
   6 rooms: rooms3 / corridor / rooms3
  12 rooms: rooms3 / corridor / rooms3 / court / rooms3 / corridor / rooms3
  18 rooms: rooms3 / corridor / rooms3 / court / rooms3 / corridor / rooms3 / court / rooms3 / corridor / rooms3
  6k rooms (any k >= 1, `layout_kinds`): k copies of rooms3 / corridor / rooms3 separated by `court`
           (Probe T: MR48 = 8 copies, MR96 = 16 copies). Queryable elements (walls + doors + windows + spaces)
           = 27 k + 2 (MR18 = 83, MR48 = 218, MR96 = 434).

Sampling (`sample_spec`): for n <= 18 the original whole-building rejection sampler is kept with the exact RNG draw
order (MR03 / MR06 / MR12 / MR18 and the Probe B OB scenes stay byte-identical). For n > 18 each room band is
retried on its own (up to BAND_TRIES draws of its depth + room parameters) so that 16+ room bands never suffer an
exponentially small whole-building acceptance rate; corridor / court depths are drawn once up front.

Designed margins (all re-verified on the built IFC with kernel.rules, unrounded criteria_raw):
  * near-threshold rooms = the WEST room (j = 0) of every room band: its door midpoint is solved so that its
    route length L is in [7.912, 7.938] m (R7 threshold 8.0). Any +0.10 m route increase flips it; +0.05 does not.
  * every other route <= 7.60 m; every non-designated room area >= 7.40 m2; window ratio >= 0.096;
    corridor clear width >= 1.30 m; opening edge clearances >= 0.25 m (doors) / 0.30 m (windows).
  * tight room = middle room (j = 1) of the N band of the "fan_side" corridor (k2 = ceil(n_corr / 2)):
    area in [6.60, 6.80] m2 and area - 0.20 * width <= 6.45 (so the +0.20 m corridor-wall move flips it).
  * JOIN target = the west room's window in the N band of the LAST corridor: its east edge lies 0.13-0.18 m from
    the west face of the partition between the west and middle rooms.
Probe H options (all optional; without them every draw and every scene is unchanged): `route_class` = {band: class}
sets each room band's west-room route window (ROUTE_CLASSES: nt = ROUTE_NT, safe 7.10-7.50, nm_wall 7.825-7.885 =
a +0.10 m move stays 0.015-0.075 m below 8.0, nm_anchor 7.725-7.77 = a +0.20 m move stays 0.03-0.075 m below);
`narrow_band` = one corridor drawn at clear width NARROW_DEPTH (1.18-1.24 m, passing, flipped by a -0.20 m move);
`join_band` moves the JOIN target from the last N band to a chosen band; `join_nm_band` = a band whose west-room window east edge lies JOIN_NM_GAP (0.215-0.275 m) from the partition (a
-0.10 m partition move leaves 0.015-0.075 m above the 0.10 m clearance). verify_scene re-measures every one.
Seeded violations (Probe B only): room_area (5.6-6.3 m2), window_ratio (0.045-0.072), corridor_width (1.02-1.08 m),
door_width (0.75-0.82 m). The generator redraws until the failing check set equals the seeded set exactly.
"""
from __future__ import annotations

import random

from bimforesight.common import SEED, stable_int
from bimforesight.kernel import model, rules

T_EXT = 0.30


def layout_kinds(n):
    """band kinds S -> N: n = 3 -> rooms1 / corridor / rooms2; n = 6k -> k x (rooms3 / corridor / rooms3), court-separated"""
    if n == 3:
        return ["rooms1", "corridor", "rooms2"]
    if n >= 6 and n % 6 == 0:
        out = []
        for b in range(n // 6):
            if b:
                out.append("court")
            out += ["rooms3", "corridor", "rooms3"]
        return out
    raise ValueError(f"unsupported layout size n={n} (use 3 or a multiple of 6)")


def n_queryable(n):
    """walls + doors + windows + spaces of an n-room layout (27 k + 2 for n = 6k)"""
    kinds = layout_kinds(n)
    nb = len(kinds)
    rooms = sum(n_rooms_of(k) for k in kinds)
    parts = sum(max(n_rooms_of(k) - 1, 0) for k in kinds)
    return (nb + 1 + 2 + parts) + 2 * rooms + rooms + kinds.count("corridor")


LAYOUTS = {n: layout_kinds(n) for n in (3, 6, 12, 18)}     # small calibration layouts
LEGACY_MAX_N = 18                                          # n <= 18: original whole-building rejection sampler
BAND_TRIES = 400                                           # n > 18: per-band retries
ROUTE_NT = (7.912, 7.938)
ROUTE_SAFE_MAX = 7.60
AREA_SAFE_MIN = 7.40
RATIO_MIN = 0.096
TIGHT_AREA = (6.60, 6.80)
CORR_DEPTH = (1.30, 1.60)
JOIN_GAP = (0.13, 0.18)
MAX_TRIES = 6000
ROUTE_CLASSES = dict(nt=ROUTE_NT, safe=(7.10, 7.50), nm_wall=(7.825, 7.885), nm_anchor=(7.725, 7.77))   # Probe H
NARROW_DEPTH = (1.18, 1.24)
JOIN_NM_GAP = (0.215, 0.275)


def n_rooms_of(kind):
    return int(kind[5:]) if kind.startswith("rooms") else 0


# ----------------------------------------------------------------------------- topology
def topology(kinds):
    nb = len(kinds)
    ext = [i in (0, nb) or (i > 0 and kinds[i - 1] == "court") or (i < nb and kinds[i] == "court")
           for i in range(nb + 1)]
    corridors = [i for i, k in enumerate(kinds) if k == "corridor"]
    rb = {}
    for i, k in enumerate(kinds):
        if not k.startswith("rooms"):
            continue
        adj = [x for x in (i - 1, i + 1) if 0 <= x < nb and kinds[x] == "corridor"]
        assert len(adj) == 1, f"room band {i} must face exactly one corridor: {kinds}"
        cb = adj[0]
        door_wall = i + 1 if cb == i + 1 else i
        win_wall = i if door_wall == i + 1 else i + 1
        assert ext[win_wall], f"room band {i} has no external facade"
        rb[i] = dict(corridor_band=cb, door_wall=door_wall, win_wall=win_wall, n=n_rooms_of(k))
    return dict(nb=nb, ext=ext, corridors=corridors, room_bands=rb)


def wall_name(i, nb, ext):
    if i == 0:
        return "Wall-Ext-S"
    if i == nb:
        return "Wall-Ext-N"
    return f"Wall-Court-H{i}" if ext else f"Wall-Int-H{i}"


def room_order(kinds):
    """(band, j) in naming order Room-1, Room-2, ... (S -> N, W -> E)"""
    return [(i, j) for i, k in enumerate(kinds) for j in range(n_rooms_of(k))]


# ----------------------------------------------------------------------------- sampling
def _sample_band(rng, i, info, d, d_corr, tw, t, xs_lo, xs_hi, tight, small, v_dw, v_ratio, e3_band,
                 lt_range=ROUTE_NT, join_nm=False):
    """One room band (RNG draws in the original order). -> dict(Lt, partitions, doors, windows, join_gap) or None."""
    nr = info["n"]
    half = tw[info["door_wall"]] / 2 + d_corr / 2          # |P_y - c_y| for a door on this corridor wall
    Lt = rng.uniform(*lt_range)
    px0 = xs_hi + half - Lt
    wd0 = rng.choice([0.9, 1.0])
    need0 = px0 + wd0 / 2 + 0.30 - xs_lo                   # west room must contain its door with >= 0.30 m
    usable = xs_hi - xs_lo - t * (nr - 1)
    if nr == 1:
        w = [usable]
    else:
        fixed = {}
        if tight and tight[0] == i:
            fixed[tight[1]] = rng.uniform(*TIGHT_AREA) / d
        if small and small[0] == i:
            fixed[small[1]] = rng.uniform(5.6, 6.3) / d
        free = [j for j in range(nr) if j not in fixed]
        if not free or free[0] != 0:
            return None
        for j in free[:-1]:   # west room random (contains its door), others random, last free = remainder
            fixed[j] = rng.uniform(max(2.6, need0), max(2.6, need0) + 0.6) if j == 0 else rng.uniform(2.5, 3.2)
        fixed[free[-1]] = usable - sum(fixed.values())
        w = [fixed[j] for j in range(nr)]
        if w[0] < max(2.6, need0):
            return None
    if any(x < 1.7 for x in w):
        return None
    parts, x = [], xs_lo
    for j in range(nr - 1):
        x += w[j]
        parts.append(x + t / 2)
        x += t
    xr = [(xs_lo, xs_lo + w[0])]
    for j in range(1, nr):
        a = parts[j - 1] + t / 2
        xr.append((a, a + w[j]))
    doors, windows, join_gap = [], [], None
    for j in range(nr):
        lo_x, hi_x = xr[j]
        area = w[j] * d
        designated = (tight and (i, j) == tight) or (small and (i, j) == small)
        if not designated and area < AREA_SAFE_MIN:
            return None
        # door
        if j == 0:
            wd = wd0
            lo = px0 - wd / 2
            if lo < lo_x + 0.25 or lo + wd > hi_x - 0.30:
                return None
        else:
            wd = rng.uniform(0.75, 0.82) if (i, j) == v_dw else rng.choice([0.9, 1.0])
            a, b = lo_x + 0.25, hi_x - 0.25 - wd
            if b < a:
                return None
            lo = rng.uniform(a, b)
        doors.append(dict(room=[i, j], wall=info["door_wall"], lo=lo, w=wd, h=2.1))
        # window
        wh = rng.choice([1.2, 1.4, 1.5])
        ratio = rng.uniform(0.045, 0.072) if (i, j) == v_ratio else rng.uniform(0.098, 0.13)
        ww = ratio * area / wh
        if ww > (hi_x - lo_x) - 0.6 or ww < 0.3:
            return None
        if (i == e3_band or join_nm) and j == 0 and nr >= 2:
            gap = rng.uniform(*(JOIN_NM_GAP if join_nm else JOIN_GAP))
            wlo = hi_x - gap - ww
            if wlo < lo_x + 0.30:
                return None
            join_gap = gap
        else:
            free = (hi_x - lo_x) - ww - 0.6
            wlo = lo_x + 0.3 + rng.uniform(0.0, free)
        windows.append(dict(room=[i, j], wall=info["win_wall"], lo=wlo, w=ww, h=wh, sill=0.9))
    return dict(Lt=Lt, partitions=parts, doors=doors, windows=windows, join_gap=join_gap)


def sample_spec(sid, n, rng, seeded=(), route_class=None, narrow_band=None, join_nm_band=None, join_band=None):
    """-> (spec, design) or None. `seeded` = subset of {room_area, window_ratio, corridor_width, door_width}.

    n <= LEGACY_MAX_N: whole-building rejection (any failing band -> None), exact original RNG draw order.
    n >  LEGACY_MAX_N: corridor / court depths drawn up front; each room band redraws its own depth and room
                       parameters up to BAND_TRIES times (None only if one band exhausts its retries)."""
    kinds = layout_kinds(n)
    banded = n > LEGACY_MAX_N
    topo = topology(kinds)
    nb, ext, corridors, RB = topo["nb"], topo["ext"], topo["corridors"], topo["room_bands"]
    L = rng.uniform(8.6, 9.4)
    t = rng.choice([0.12, 0.15, 0.20])
    H = rng.choice([2.8, 3.0, 3.2])
    tw = [T_EXT if ext[i] else t for i in range(nb + 1)]
    k2 = corridors[(len(corridors) + 1) // 2 - 1]           # fan_side corridor band
    tight_band = k2 + 1                                       # N band of the fan_side corridor
    e3_band = corridors[-1] + 1 if join_band is None else join_band   # N band of the last corridor (Probe H: chosen)
    narrow = rng.choice(corridors) if "corridor_width" in seeded else None
    depths = []
    for i, k in enumerate(kinds):
        if k == "corridor":
            depths.append(rng.uniform(1.02, 1.08) if i == narrow else
                          rng.uniform(*(NARROW_DEPTH if i == narrow_band else CORR_DEPTH)))
        elif k == "court":
            depths.append(rng.uniform(4.0, 6.0))
        else:
            depths.append(None if banded else rng.uniform(2.9, 3.7))
    xs_lo, xs_hi = T_EXT / 2, L - T_EXT / 2
    multi = [i for i in RB if RB[i]["n"] >= 2]
    # seeded small room: east room of a multi-room band other than the tight band if possible
    small = None
    tight = (tight_band, 1)
    if "room_area" in seeded:
        cands = [i for i in multi if i != tight_band]
        if cands:
            bi = rng.choice(cands)
            small = (bi, RB[bi]["n"] - 1)
        else:  # 3-room layout: the tight room becomes the seeded small room (no tight room)
            small, tight = (tight_band, RB[tight_band]["n"] - 1), None
    bands = [dict(kind=k, depth=depths[i], partitions=[]) for i, k in enumerate(kinds)]
    door_specs, win_specs = [], []
    design = dict(nt_rooms=[], tight_room=list(tight) if tight else None, small_room=list(small) if small else None,
                  fan_side_corridor_band=k2, fan_side_wall=k2 + 1, e3_band=e3_band, narrow_corridor_band=narrow,
                  route_targets={})
    if route_class or narrow_band is not None or join_nm_band is not None:          # Probe H design record
        design.update(route_class={str(i): c for i, c in sorted((route_class or {}).items())},
                      route_windows={f"{i},0": list(ROUTE_CLASSES[c]) for i, c in (route_class or {}).items()
                                     if c.startswith("nm")}, join_nm_band=join_nm_band)
        if narrow_band is not None:
            design.update(narrow_corridor_band=narrow_band, narrow_depth=list(NARROW_DEPTH))
    rooms_all = room_order(kinds)
    v_ratio = tuple(rng.choice(rooms_all)) if "window_ratio" in seeded else None
    non_west = [r for r in rooms_all if r[1] > 0]
    v_dw = tuple(rng.choice(non_west)) if "door_width" in seeded else None
    band_tries = {}
    for i, info in sorted(RB.items()):
        cb = info["corridor_band"]
        if not banded:
            r = _sample_band(rng, i, info, depths[i], depths[cb], tw, t, xs_lo, xs_hi, tight, small, v_dw, v_ratio,
                             e3_band, ROUTE_CLASSES[(route_class or {}).get(i, "nt")], i == join_nm_band)
            if r is None:
                return None
        else:
            r = None
            for k in range(1, BAND_TRIES + 1):
                d = rng.uniform(2.9, 3.7)
                r = _sample_band(rng, i, info, d, depths[cb], tw, t, xs_lo, xs_hi, tight, small, v_dw, v_ratio,
                                 e3_band, ROUTE_CLASSES[(route_class or {}).get(i, "nt")], i == join_nm_band)
                if r is not None:
                    depths[i] = d
                    bands[i]["depth"] = d
                    band_tries[str(i)] = k
                    break
            if r is None:
                return None
        design["route_targets"][f"{i},0"] = r["Lt"]
        bands[i]["partitions"] = r["partitions"]
        door_specs += r["doors"]
        win_specs += r["windows"]
        if r["join_gap"] is not None and i != join_nm_band:
            design["join_gap"] = r["join_gap"]
        if (route_class or {}).get(i, "nt") == "nt":
            design["nt_rooms"].append([i, 0])
    ys = [0.0]
    for i, d in enumerate(depths):
        ys.append(ys[-1] + tw[i] / 2 + d + tw[i + 1] / 2)
    spec = dict(id=sid, layout=n, kinds=kinds, L=L, H=H, t_ext=T_EXT, t_int=t, ys=ys, bands=bands,
                doors=door_specs, windows=win_specs, seeded=sorted(seeded))
    design["seeded_rooms"] = dict(window_ratio=list(v_ratio) if v_ratio else None,
                                  door_width=list(v_dw) if v_dw else None)
    if banded:
        design["band_tries"] = band_tries
    return spec, design


# ----------------------------------------------------------------------------- build
def build(spec):
    """-> (ifc file, names) where names maps 'room:i,j' / 'wall:H<i>' / 'part:i,j' / 'corr:i' -> element Name."""
    kinds = spec["kinds"]
    topo = topology(kinds)
    nb, ext = topo["nb"], topo["ext"]
    b = model.Builder(spec["id"])
    L, H, ys = spec["L"], spec["H"], spec["ys"]
    hw = []
    names = {}
    for i, y in enumerate(ys):
        nm = wall_name(i, nb, ext[i])
        names[f"wall:H{i}"] = nm
        hw.append(b.wall(nm, "x", y, 0.0, L, spec["t_ext"] if ext[i] else spec["t_int"], H, ext[i]))
    vw = b.wall("Wall-Ext-W", "y", 0.0, ys[0], ys[-1] - ys[0], spec["t_ext"], H, True)
    ve = b.wall("Wall-Ext-E", "y", L, ys[0], ys[-1] - ys[0], spec["t_ext"], H, True)
    for i, w in enumerate(hw):
        b.join(w, "ATSTART", vw, "ATSTART" if i == 0 else ("ATEND" if i == nb else "ATPATH"))
        b.join(w, "ATEND", ve, "ATSTART" if i == 0 else ("ATEND" if i == nb else "ATPATH"))
    rooms, corrs = {}, {}
    rn = pn = cn = 1
    for i, band in enumerate(spec["bands"]):
        parts = []
        for j, x in enumerate(band["partitions"]):
            nm = f"Wall-Part-{pn}"
            p = b.wall(nm, "y", x, ys[i], ys[i + 1] - ys[i], spec["t_int"], H, False)
            names[f"part:{i},{j}"] = nm
            pn += 1
            b.join(p, "ATSTART", hw[i], "ATPATH")
            b.join(p, "ATEND", hw[i + 1], "ATPATH")
            parts.append(p)
        xw = [vw] + parts + [ve]
        if band["kind"] == "corridor":
            corrs[i] = b.space(f"Corridor-{cn}", "CORRIDOR", {"S": hw[i], "N": hw[i + 1], "W": vw, "E": ve})
            names[f"corr:{i}"] = corrs[i].Name
            cn += 1
        elif band["kind"].startswith("rooms"):
            for j in range(len(xw) - 1):
                rooms[(i, j)] = b.space(f"Room-{rn}", "ROOM", {"S": hw[i], "N": hw[i + 1], "W": xw[j], "E": xw[j + 1]})
                names[f"room:{i},{j}"] = rooms[(i, j)].Name
                rn += 1
    f = b.f
    model.regen(f)
    doors = {}
    for d in spec["doors"]:
        rm = rooms[tuple(d["room"])].Name
        w = hw[d["wall"]]
        doors[tuple(d["room"])] = model.create_opening(f, w, "door", d["lo"] - model.wall_geom(w)["start"], d["w"], d["h"],
                                                    0.0, name=f"Door-{rm}")
    for d in spec["windows"]:
        rm = rooms[tuple(d["room"])].Name
        w = hw[d["wall"]]
        model.create_opening(f, w, "window", d["lo"] - model.wall_geom(w)["start"], d["w"], d["h"], d["sill"],
                          name=f"Window-{rm}")
    model.regen(f)
    for (i, j), sp in rooms.items():
        cb = topo["room_bands"][i]["corridor_band"]
        model.edit_props(f, sp, rules.ROUTE_PSET, {"Door": doors[(i, j)].GlobalId, "Corridor": corrs[cb].GlobalId})
    names["wall:W"], names["wall:E"] = "Wall-Ext-W", "Wall-Ext-E"
    return f, names


# ----------------------------------------------------------------------------- verification
def by_name(f):
    return {e.Name: e.GlobalId for e in f.by_type("IfcRoot") if getattr(e, "Name", None)}


def crit(res, fam, guid, name=None):
    r = res[f"{fam}:{guid}"]
    cr = r["criteria_raw"]
    return cr[name or next(iter(cr))]["value"]


def verify_scene(f, spec, design, res):
    """-> (ok, constraints). Every designed margin re-measured from the built IFC with rules (unrounded)."""
    nm = by_name(f)
    v = rules.View(f)
    kinds = spec["kinds"]
    topo = topology(kinds)
    room = lambda i, j: nm[f"Room-{room_order(kinds).index((i, j)) + 1}"]  # noqa: E731
    nt = {tuple(x) for x in design["nt_rooms"]}
    nmw = {tuple(map(int, k.split(","))): w for k, w in (design.get("route_windows") or {}).items()}   # Probe H
    tight = tuple(design["tight_room"]) if design["tight_room"] else None
    small = tuple(design["small_room"]) if design["small_room"] else None
    seeded_ids = []
    for fam in spec["seeded"]:
        if fam == "room_area":
            seeded_ids.append(f"room_area:{room(*small)}")
        elif fam == "window_ratio":
            seeded_ids.append(f"window_ratio:{room(*design['seeded_rooms']['window_ratio'])}")
        elif fam == "door_width":
            rn = v.spaces[room(*design["seeded_rooms"]["door_width"])]["name"]
            seeded_ids.append(f"door_width:{nm['Door-' + rn]}")
        elif fam == "corridor_width":
            corr_name = f"Corridor-{topo['corridors'].index(design['narrow_corridor_band']) + 1}"
            seeded_ids.append(f"corridor_width:{nm[corr_name]}")
    seeded_ids.sort()
    failing = sorted(cid for cid, r in res.items() if not r["passed"])
    routes = {}
    for (i, j) in room_order(kinds):
        g = room(i, j)
        routes[(i, j)] = crit(res, "route_distance", g)
    nt_routes = [routes[r] for r in sorted(nt)]
    other_routes = [routes[r] for r in routes if r not in nt and r not in nmw]
    areas = {r: crit(res, "room_area", room(*r)) for r in routes}
    ratios = {r: crit(res, "window_ratio", room(*r)) for r in routes}
    safe_area = [a for r, a in areas.items() if r not in (tight, small)]
    safe_ratio = [x for r, x in ratios.items() if list(r) != design["seeded_rooms"]["window_ratio"]]
    corr_w = {i: crit(res, "corridor_width", nm[f"Corridor-{k + 1}"]) for k, i in enumerate(topo["corridors"])}
    edge = {}
    for g, d in v.fills.items():
        edge[d["name"]] = res[f"opening_fit:{g}"]["criteria_raw"]["edge_clear"]["value"]
    e3_win = None
    if topo["room_bands"][design["e3_band"]]["n"] >= 2:
        e3_win = f"Window-{v.spaces[room(design['e3_band'], 0)]['name']}"
    con = dict(
        n_checks=len(res),
        failing_equals_seeded=failing == seeded_ids,
        seeded_checks=seeded_ids,
        nt_routes=[round(x, 6) for x in nt_routes],
        nt_routes_in_window=all(ROUTE_NT[0] - 1e-9 <= x <= ROUTE_NT[1] + 1e-9 for x in nt_routes),
        other_routes_max=round(max(other_routes), 6) if other_routes else None,
        other_routes_safe=all(x <= ROUTE_SAFE_MAX for x in other_routes),
        safe_area_min=round(min(safe_area), 6),
        safe_areas_ok=min(safe_area) >= AREA_SAFE_MIN - 1e-9,
        safe_ratio_min=round(min(safe_ratio), 6),
        safe_ratios_ok=min(safe_ratio) >= RATIO_MIN,
        corridor_widths={str(k): round(x, 6) for k, x in corr_w.items()},
        corridor_widths_ok=all(x >= CORR_DEPTH[0] - 1e-9 for i, x in corr_w.items()
                               if i != design["narrow_corridor_band"]),
    )
    if tight:
        a = areas[tight]
        wdt = v.spaces[room(*tight)]["xmax"] - v.spaces[room(*tight)]["xmin"]
        con["tight_area"] = round(a, 6)
        con["tight_area_after_fan_side"] = round(a - 0.20 * wdt, 6)
        con["tight_ok"] = TIGHT_AREA[0] - 1e-9 <= a <= TIGHT_AREA[1] + 1e-9 and a - 0.20 * wdt <= 6.45
    if e3_win:
        con["join_window_edge_clear"] = round(edge[e3_win], 6)
        con["join_window_ok"] = JOIN_GAP[0] - 1e-6 <= edge[e3_win] <= JOIN_GAP[1] + 1e-6
    if "route_class" in design:                                   # Probe H: per-band west-room route windows
        safe = [routes[(int(i), 0)] for i, c in design["route_class"].items() if c == "safe"]
        con["safe_west_routes_ok"] = all(ROUTE_CLASSES["safe"][0] - 1e-9 <= x <= ROUTE_CLASSES["safe"][1] + 1e-9
                                         for x in safe)
        con["nm_routes"] = {f"{i},{j}": round(routes[(i, j)], 6) for (i, j) in sorted(nmw)}
        con["nm_routes_in_window"] = all(w[0] - 1e-9 <= routes[r] <= w[1] + 1e-9 for r, w in nmw.items())
    if design.get("narrow_depth"):
        lo, hi = design["narrow_depth"]
        con["narrow_width_ok"] = lo - 1e-9 <= corr_w[design["narrow_corridor_band"]] <= hi + 1e-9
    if design.get("join_nm_band") is not None:
        nm_win = f"Window-{v.spaces[room(design['join_nm_band'], 0)]['name']}"
        con["join_nm_edge_clear"] = round(edge[nm_win], 6)
        con["join_nm_ok"] = JOIN_NM_GAP[0] - 1e-6 <= edge[nm_win] <= JOIN_NM_GAP[1] + 1e-6
        e3_win = [e3_win, nm_win]
    others = [x for k, x in edge.items() if k not in (e3_win if isinstance(e3_win, list) else [e3_win])]
    con["other_edge_clear_min"] = round(min(others), 6)
    con["other_edge_clear_ok"] = min(others) >= 0.249
    ok = all(val for k, val in con.items() if isinstance(val, bool))
    return ok, con


def make_scene(sid, n, seeded=(), tag="scene", **probe_h):
    """deterministic per (SEED, tag, sid) rng; redraw until verify_scene passes. -> (f, spec, design, res, con, k)
    `probe_h` = the optional sample_spec options (route_class, narrow_band, join_nm_band, join_band)."""
    rng = random.Random(stable_int(SEED, tag, sid))
    last = None
    for k in range(1, MAX_TRIES + 1):
        out = sample_spec(sid, n, rng, seeded, **probe_h)
        if out is None:
            continue
        spec, design = out
        f, names = build(spec)
        res = rules.run_checks(f)
        ok, con = verify_scene(f, spec, design, res)
        last = con
        if ok:
            design["names"] = names
            return f, spec, design, res, con, k
    raise RuntimeError(f"could not realise {sid} (n={n}, seeded={seeded}); last: {last}")


# ----------------------------------------------------------------------------- Probe S edits
def s_edits(f, spec, design):
    """the 4 calibration edits of one scale scene (names -> GUIDs); each a single operation"""
    nm = by_name(f)
    names = design["names"]
    ext_e = nm["Wall-Ext-E"]
    fan_wall = nm[names[f"wall:H{design['fan_side_wall']}"]]
    part = nm[names[f"part:{design['e3_band']},0"]]
    mv = lambda g, dx=0.0, dy=0.0: [{"op": "move_element", "guid": g, "dx": dx, "dy": dy}]  # noqa: E731
    return [
        dict(kind="fan_end", role="damaging", element="Wall-Ext-E", delta=0.20, actions=mv(ext_e, dx=0.20),
             note="corridor east end wall +0.20 m: every corridor's exit anchor x_max moves east"),
        dict(kind="fan_side", role="damaging", element=names[f"wall:H{design['fan_side_wall']}"], delta=0.20,
             actions=mv(fan_wall, dy=0.20),
             note="N wall of the fan_side corridor +0.20 m (outward): corridor centreline +0.10 m"),
        dict(kind="join_cut", role="damaging", element=names[f"part:{design['e3_band']},0"], delta=-0.10,
             actions=mv(part, dx=-0.10), note="partition -0.10 m towards the west room's window (JOIN-Cut)"),
        dict(kind="near_miss", role="control", element="Wall-Ext-E", delta=0.05, actions=mv(ext_e, dx=0.05),
             note="corridor east end wall +0.05 m: near-threshold routes rise to 7.962-7.988 m without crossing"),
    ]
