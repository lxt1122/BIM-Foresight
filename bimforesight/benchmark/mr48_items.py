"""MR48 item design: 12 Probe H buildings (H01-H08 main, H09-H12 near-miss control) and their 64 edits.

Main buildings H01-H08 hold 6 damaging edits each: route 1-hop local, route 2-hop across the corridor, route far
anchor, room_area 1-hop, corridor_width 1-hop and opening_fit 1-hop connected. Control buildings H09-H12 hold one
east-wall dx +0.20 control each. The 16 controls: 4 route 1-hop (H01, H03, H05, H07), 4 route 2-hop (H02, H04, H06,
H08), 4 opening 1-hop connected (H01, H02, H05, H06) and the 4 near-miss far-anchor controls. A main building holds
exactly two near-threshold (NT) west rooms (the N room of the 1-hop corridor and the S room of the 2-hop corridor)
plus one control room at 7.825-7.885 m, so its far-anchor edit flips exactly 3 routes.
Every edit is asserted at build: purity (expected flip set exactly; 1-hop = flipped door on the moved wall, 2-hop =
flipped door on the other corridor wall), flip cap 1-3, margins (strict margins + >= 0.01 m / 0.05 m2 on every
flip), controls (same op, direction, |delta| and element class as the damaging counterpart; every target check
worsens to a post-edit margin in (0.01, 0.08] m), and a mechanism / rule-family label per flip.
"""
from __future__ import annotations

import random

from bimforesight import common as T
from bimforesight.agent import tools as P
from bimforesight.benchmark import bank as B
from bimforesight.benchmark import mr48 as mr
from bimforesight.kernel import rules

H_TAG = "probeH"

MAIN = [f"H{k:02d}" for k in range(1, 9)]


NEAR = [f"H{k:02d}" for k in range(9, 13)]


CTRL_CONN = ("H01", "H02", "H05", "H06")


CELL = dict(route_1hop=("1hop_local", "route_distance"), route_2hop=("2hop_cross", "route_distance"),
            route_far=("remote_geometric", "route_distance"), area_1hop=("1hop_local", "room_area"),
            width_1hop=("1hop_local", "corridor_width"), opening_conn=("1hop_connected", "opening_fit"),
            ctrl_route_1hop=("1hop_local", "route_distance"), ctrl_route_2hop=("2hop_cross", "route_distance"),
            ctrl_opening_conn=("1hop_connected", "opening_fit"), ctrl_route_far=("remote_geometric", "route_distance"))


COUNTERPART = dict(ctrl_route_1hop="route_1hop", ctrl_route_2hop="route_2hop", ctrl_opening_conn="opening_conn",
                   ctrl_route_far="route_far")


CTRL_MARGIN = (0.01, 0.08)


FLIP_MARGIN = dict(length=0.01, area=0.05)


# ----------------------------------------------------------------------------- scene design
def design_of(sid, main=None):
    """-> (multi_room options, cell corridors) from a per-building rng; corridors: A route 1-hop, B route 2-hop,
    C = the tight-room corridor (room_area), D narrow (corridor_width), X route control; E3 = the JOIN band"""
    rng = random.Random(T.stable_int(T.SEED, "probeH-design", sid))
    kinds = mr.layout_kinds(48)
    cors = mr.topology(kinds)["corridors"]
    bands = [i for i, k in enumerate(kinds) if k.startswith("rooms")]
    cls = {i: "safe" for i in bands}
    free = [cors[k] for k in (0, 1, 2, 4, 5, 6)]           # cors[3] = tight-room corridor, cors[7] = JOIN band
    if sid in NEAR:
        for i in rng.sample(bands, rng.randint(1, 3)):
            cls[i] = "nm_anchor"
        return dict(route_class=cls, narrow_band=rng.choice(free)), dict(C=cors[3])
    A, B, D, X = rng.sample(free, 4)
    main = MAIN if main is None else main
    ctrl = "2hop" if sid in main and main.index(sid) % 2 else "1hop"
    cls[A + 1] = cls[B - 1] = "nt"
    cls[X + 1 if ctrl == "1hop" else X - 1] = "nm_wall"
    pool = [i for i in bands if i != cors[3] + 1]           # damaging and control JOIN bands share one pool (H-R5)
    E3 = rng.choice(pool)
    opts = dict(route_class=cls, narrow_band=D, join_band=E3)
    if sid in CTRL_CONN:
        opts["join_nm_band"] = rng.choice([i for i in pool if i != E3])
    return opts, dict(A=A, B=B, C=cors[3], D=D, X=X, E3=E3, ctrl=ctrl, cors=cors)


def h_edits(fb, spec, design, cells, sid, compact=False):
    nm = mr.by_name(fb)
    names = design["names"]
    room = lambda i, j: nm[names[f"room:{i},{j}"]]  # noqa: E731
    win = lambda i: nm["Window-" + names[f"room:{i},0"]]  # noqa: E731
    nwall = lambda k: names[f"wall:H{k + 1}"]  # noqa: E731
    part = lambda i: names[f"part:{i},0"]  # noqa: E731
    mv = lambda n, dx=0.0, dy=0.0: [{"op": "move_element", "guid": nm[n], "dx": dx, "dy": dy}]  # noqa: E731
    route = lambda i: f"route_distance:{room(i, 0)}"  # noqa: E731
    E = []

    def add(kind, element, actions, expected, target=(), scope="localized", note=""):
        E.append(dict(kind=kind, role="control" if kind.startswith("ctrl") else "damaging", scope=scope,
                      element=element, delta=actions[0]["dx"] or actions[0]["dy"], actions=actions,
                      expected=expected, target=list(target), note=note))
    rc = {int(i): c for i, c in design["route_class"].items()}
    if sid in NEAR:
        add("ctrl_route_far", "Wall-Ext-E", mv("Wall-Ext-E", dx=0.20), [],
            [route(i) for i, c in rc.items() if c == "nm_anchor"], "global", "east end wall +0.20 m: the 1-3 west "
            "rooms at 7.725-7.77 m rise to 7.925-7.97 m (no flip)")
        return E
    A, B, C, D, X, E3 = (cells[k] for k in ("A", "B", "C", "D", "X", "E3"))
    nt = sorted(i for i, c in rc.items() if c in ("nt", "nm_wall"))
    add("route_1hop", nwall(A), mv(nwall(A), dy=0.20), [route(A + 1)], note="N wall of corridor A +0.20 m: the N "
        "west room (NT, door on the moved wall) flips")
    add("route_2hop", nwall(B), mv(nwall(B), dy=0.20), [route(B - 1)], note="N wall of corridor B +0.20 m: "
        "centreline +0.10 m; the S west room (NT, door on the other corridor wall) flips")
    add("route_far", "Wall-Ext-E", mv("Wall-Ext-E", dx=0.20), [route(i) for i in nt], scope="global",
        note="east end wall +0.20 m: the 2 NT routes and the control room's route flip")
    if not (compact and sid in MAIN[4:]):
        add("area_1hop", nwall(C), mv(nwall(C), dy=0.20), [f"room_area:{room(C + 1, 1)}"],
            note="N wall of the tight-room corridor +0.20 m: the tight room loses 0.20 m of depth")
    if not (compact and sid in MAIN[:4]):
        corr = nm[names[f"corr:{D}"]]
        add("width_1hop", nwall(D), mv(nwall(D), dy=-0.20), [f"corridor_width:{corr}"],
            note="N wall of the narrow corridor -0.20 m (inward): clear width 1.18-1.24 -> 0.98-1.04 m")
    add("opening_conn", part(E3), mv(part(E3), dx=-0.10), [f"opening_fit:{win(E3)}"],
        note="partition -0.10 m towards the west room's window (JOIN gap 0.13-0.18 m)")
    if cells["ctrl"] == "1hop":
        add("ctrl_route_1hop", nwall(X), mv(nwall(X), dy=0.20), [], [route(X + 1)],
            note="N wall of corridor X +0.20 m: its N west room (7.825-7.885 m) stays below 8.0")
    else:
        add("ctrl_route_2hop", nwall(X), mv(nwall(X), dy=0.20), [], [route(X - 1)],
            note="N wall of corridor X +0.20 m: its S west room (7.825-7.885 m) stays below 8.0")
    if design.get("join_nm_band") is not None:
        J = design["join_nm_band"]
        add("ctrl_opening_conn", part(J), mv(part(J), dx=-0.10), [], [f"opening_fit:{win(J)}"],
            note="partition -0.10 m towards a window 0.215-0.275 m away: clearance stays above 0.10 m")
    return E


def native_hops(eng, start, goals):
    """native-relation BFS distance from the moved element (one get_related_elements hop per edge)"""
    dist, frontier = {start: 0}, [start]
    while frontier and not set(goals) <= set(dist):
        nxt = []
        for i in frontier:
            for r in eng._related(i, None):
                if r["id"] not in dist:
                    dist[r["id"]] = dist[i] + 1
                    nxt.append(r["id"])
        frontier = nxt
    return [dist.get(g) for g in goals]


# ----------------------------------------------------------------------------- assertions
def margin(t, side):
    """smallest unrounded distance of a check's deciding criteria from their thresholds, on one side of the edit"""
    return min(abs(rules.signed_slack(c)) for c in (t[f"criteria_raw_{side}"] or {}).values() if c.get("deciding", True))


def cell_problems(rec, e, fb):
    """purity, flip cap, flip margins and control margins of one built record"""
    bad = B.edit_problems(rec, e["expected"])
    mech, fam = CELL[e["kind"]]
    if e["role"] == "damaging":
        if not 1 <= rec["n_flips_truth"] <= 3:
            bad.append(f"flip cap: {rec['n_flips_truth']}")
        bad += [f"family {f['family']} != {fam}" for f in rec["flips"] if f["family"] != fam]
        for cid in rec["status_changes"]:
            unit = next(iter(rec["truth"][cid]["criteria_raw_after"].values()))["unit"]
            if margin(rec["truth"][cid], "after") < FLIP_MARGIN.get(unit, 0.01):
                bad.append(f"flip margin {cid}")
    if e["kind"] in ("route_1hop", "route_2hop"):
        v, regs, wall = rules.View(fb), rules.route_registrations(fb), e["actions"][0]["guid"]
        for f in rec["flips"]:
            door, corr = regs[f["check"].split(":", 1)[1]]
            on_wall = v.fills[door]["host"] == wall
            if on_wall != (e["kind"] == "route_1hop") or wall not in v.spaces[corr]["bnd"].values():
                bad.append(f"hop structure of {f['check_alias']}")
    for cid in e["target"]:
        t = rec["truth"][cid]
        m_after = margin(t, "after")
        if not (CTRL_MARGIN[0] < m_after <= CTRL_MARGIN[1] and m_after < margin(t, "before")):
            bad.append(f"control target {cid}: margin {m_after:.4f} (before {margin(t, 'before'):.4f})")
    return bad


def counterpart_problems(bank):
    """controls vs their damaging counterpart: same op, direction, |delta| and element class; the two route-hop
    cells use the same edit (corridor N wall +0.20 m)"""
    bad = []
    by = {(r["building"], r["kind"]): r for r in bank}
    far = next(r for r in bank if r["kind"] == "route_far")
    for r in bank:
        if r["role"] != "control":
            continue
        cp = far if r["kind"] == "ctrl_route_far" else by.get((r["building"], COUNTERPART[r["kind"]]))
        key = lambda x: (x["actions"][0]["op"], x["actions"][0]["dx"], x["actions"][0]["dy"], x["element_class"])  # noqa: E731
        if cp is None or key(r) != key(cp):
            bad.append(f"{r['id']}: does not match its counterpart {cp and cp['id']}")
    for b in MAIN:
        a, c = by.get((b, "route_1hop")), by.get((b, "route_2hop"))
        if a and c and (a["actions"][0]["dy"], a["element_class"]) != (c["actions"][0]["dy"], c["element_class"]):
            bad.append(f"{b}: route 1-hop and 2-hop use different edits")
    return bad


# ----------------------------------------------------------------------------- build
def build_building(suite, sid, sysmeta, compact=False, tag=H_TAG, kinds=None, main=None):
    opts, cells = design_of(sid, main)
    path, fb, rb, spec, design, aliases = B.build_scene(suite, sid, 48, tag=tag, **opts)
    eng, regs = P.QueryEngine(path, "REL-Query", aliases=aliases), rules.route_registrations(fb)
    out = []
    for e in h_edits(fb, spec, design, cells, sid, compact):
        if kinds and e["kind"] not in kinds:
            continue
        eid = f"{sid}_{e['kind']}"
        mech, fam = CELL[e["kind"]]
        rec, ex = B.edit_record(eid, path, e["actions"], aliases, probe="Probe H", extra=dict(
            scale=48, scene=sid, building=sid, kind=e["kind"], role=e["role"], scope=e["scope"], element=e["element"],
            delta=e["delta"], note=e["note"], alias_file=T.rel(suite.aliases / f"{sid}.json"), system_prompt=sysmeta,
            cell=dict(mechanism=mech, family=fam, building=sid), target_checks=e["target"],
            element_class=fb.by_guid(e["actions"][0]["guid"]).is_a()))
        rec["probe"] = "Probe H"
        bad = cell_problems(rec, e, fb)
        if bad:
            raise RuntimeError(f"{eid}: {bad}")
        rec["flip_labels"] = {f["check_alias"]: dict(mechanism=mech, family=f["family"]) for f in rec["flips"]}
        rec["flip_margins"] = {f["check_alias"]: round(margin(rec["truth"][f["check"]], "after"), 6)
                               for f in rec["flips"]}
        rec["control_margins"] = {cid: round(margin(rec["truth"][cid], "after"), 6) for cid in e["target"]}
        # (room, door, corridor) for route flips, else the direct inputs: native BFS hops from the moved element
        rec["native_hops"] = {f["check_alias"]: native_hops(eng, rec["actions_alias"][0]["element"], [
            aliases[g] for g in ((f["check"].split(":", 1)[1], *regs[f["check"].split(":", 1)[1]])
                                 if f["family"] == "route_distance" else rec["decisive_inputs"][f["check"]]["direct_inputs"])])
            for f in rec["flips"]}
        rec["prompts"] = B.render_prompts(suite, rec, fb, sid, aliases)               # batched REL wording
        rec["geo_full_prompt"] = B.render_geo_full(suite, rec, fb, rb, sid, aliases)
        if not rec["geo_full_prompt"]["solver_gate_ok"]:
            raise RuntimeError(f"{eid}: GEO determinability gate failed")
        T.dump(suite.bank / f"{eid}.json", rec, compact=True)
        out.append(rec)
        print(f"{eid:24s} {mech:15s} {fam:15s} flips={rec['n_flips_truth']} cone={rec['transitive_cone_fraction']:.3f}"
              f" margins={sorted((rec['flip_margins'] | rec['control_margins']).values())[:3]}", flush=True)
    return out


def summary(bank):
    cells = {}
    for r in bank:
        c = cells.setdefault(r["kind"], dict(mechanism=r["cell"]["mechanism"], family=r["cell"]["family"],
                                             role=r["role"], n=0, flips=[], margins=[], native_hops=set()))
        c["n"] += 1
        c["native_hops"] |= {tuple(h) for h in (r.get("native_hops") or {}).values()}
        c["flips"].append(r["n_flips_truth"])
        c["margins"] += list((r["flip_margins"] | r["control_margins"]).values())
    for c in cells.values():
        c.update(flips_min=min(c["flips"]), flips_max=max(c["flips"]), margin_min=round(min(c["margins"]), 4),
                 margin_max=round(max(c["margins"]), 4))
        c["native_hops"] = sorted(c["native_hops"])
        del c["flips"], c["margins"]
    return cells


# ----------------------------------------------------------------------------- plan
def episode(rec, cond, rep, seq_block, runner):
    return dict(runner=runner, episode_id=f"{rec['id']}__{cond}__{rep}", edit=rec["id"], scene=rec["scene"],
                cond=cond, repeat=rep, block=seq_block, pair=f"{rec['id']}__{rep}", kind=rec["kind"],
                role=rec["role"], scope=rec["scope"], prompt=rec["prompts"][cond]["file"],
                prompt_sha256=rec["prompts"][cond]["sha256"], system_prompt_sha256=rec["system_prompt"]["sha256"],
                tools=P.tool_names(cond), max_turns=T.MAX_TURNS, baseline=rec["baseline"],
                baseline_sha256=rec["baseline_sha256"], alias_file=rec["alias_file"])


def make_schedule(suite, bank):
    """64 edits x 2 conditions x 2 repeats: R1 (all edits, shuffled; first condition balanced 32/32) then R2
    (reshuffled, condition order reversed); each edit's two conditions run back to back; seq numbers the order.
    The Qwen arm ran R1 (the first 128 episodes)."""
    rng = random.Random(T.stable_int(T.SEED, "planH"))
    firsts = [T.CONDS[k % 2] for k in range(len(bank))]
    rng.shuffle(firsts)
    first = {r["id"]: c for r, c in zip(bank, firsts)}
    eps = []
    for rep in ("R1", "R2"):
        order = list(bank)
        rng.shuffle(order)
        for rec in order:
            c1 = first[rec["id"]] if rep == "R1" else [c for c in T.CONDS if c != first[rec["id"]]][0]
            for cond in (c1, [c for c in T.CONDS if c != c1][0]):
                e = episode(rec, cond, rep, rep, "T-sonnet")
                e.update(bank_record=T.rel(suite.bank / f"{rec['id']}.json"), batched_rel=True,
                         building=rec["building"], contract="probe_h")
                eps.append(e)
    for i, e in enumerate(eps, 1):
        e.update(seq=i, batch=(i - 1) // 64 + 1)
    return eps


def build(suite, compact=False):
    """the 12 buildings, their 64 bank records and prompts -> bank"""
    sysmeta, bank = B.write_system_prompt(suite), []
    for sid in MAIN + NEAR:
        bank += build_building(suite, sid, sysmeta, compact)
    bad = counterpart_problems(bank)
    if bad:
        raise RuntimeError(f"counterparts: {bad}")
    return bank
