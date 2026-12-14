"""Threshold report of the TU Wien rules at rest -> AUDIT_OUT/tuwien/tuwien_thresholds.{json,md} (offline).

  python supplementary/real_model_audit/mining/thresholds.py

Runs the generalized checkers (`rules.py`) on the prepared model at rest and reports, before any mining:
  * per rule: instances, pass/fail, the value distribution, and how many instances lie within 0.30 m (R1, R2, R3,
    R7), 0.50 m2 (R4) or 0.01 (R5) of the Probe H threshold;
  * R7 percentiles by storey under each exit convention for EG (storey stair boundary / main entrance / either) and
    each route reading (route through any curated space after leaving the room, or circulation spaces only);
  * candidate walls per hop class before gating: editable walls plus E2-only walls, and the checks
    each one can reach, classed by `rules.circulation_hops`, with `native_hops` for the d>=3 class.

The TU Wien convention lives here, not in rules.py: space roles come from tuwien_rooms.json (corridor -> circulation,
"Vorr." -> circulation, stair -> stair, other curated rooms -> room); the storey exit is the circulation-stair virtual
boundary; the EG main entrance is found from the data (the one door of a circulation space that links no second
space and sits in an external wall).
"""
from __future__ import annotations

import collections
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402
import validate as V  # noqa: E402

ROOMS = C.ROOMS
ELIG = C.ELIG
NEAR = dict(door_width=0.30, opening_fit=0.30, corridor_width=0.30, route_distance=0.30, route_oib=0.30,
            travel_adb=0.30, room_area=0.50,
            window_ratio=0.01)
CIRCULATION_NAMES = ("Vorr.",)          # curated "room" spaces that are circulation (apartment entry lobbies)
STOREY_ORDER = ("UG1", "EG", "OG1", "DG1", "DG2")


def roles_from_curated(cur):
    roles = {}
    for s in cur["spaces"]:
        if s["cls"] == "corridor":
            roles[s["guid"]] = "circulation"
        elif s["cls"] == "stair":
            roles[s["guid"]] = "stair"
        elif s["cls"] == "room":
            roles[s["guid"]] = "circulation" if s["name"] in CIRCULATION_NAMES else "room"
    return roles


HOP_FAMILIES = ("corridor_width", "room_area", "window_ratio", "route_distance", "route_oib", "travel_adb")


def model_attrs(f, roles):
    """scoping data from the model's own property sets (Fischer et al. 2023 escape-route model; data, read as is):
    Pset_SpaceSpecific.HabitableRoom, ZDB_SpaceData.UnitNumber / SpaceCategory / StaircaseType ('OIB2Tab2ab' =
    qualifying escape stair), ZDB_DoorData.MainWindow (glazed door counted as a light opening) and
    ZDB_DoorData.OccupancyNumberFlat (set = apartment entrance door). Circulation class: 'common' for SpaceCategory
    'Connection room' / 'Traffic area', otherwise 'dwelling'."""
    import ifcopenshell.util.element as uel
    sa, da = {}, {}
    for sp in f.by_type("IfcSpace"):
        p = uel.get_psets(sp)
        z, ss = p.get("ZDB_SpaceData", {}), p.get("Pset_SpaceSpecific", {})
        cat = z.get("SpaceCategory")
        sa[sp.GlobalId] = dict(habitable=bool(ss.get("HabitableRoom")), unit=z.get("UnitNumber"), category=cat,
                               stair_q=z.get("StaircaseType") == "OIB2Tab2ab",
                               circ_class="common" if cat in ("Connection room", "Traffic area") else "dwelling")
    for d in f.by_type("IfcDoor"):
        z = uel.get_psets(d).get("ZDB_DoorData", {})
        da[d.GlobalId] = dict(main_window=bool(z.get("MainWindow")), entrance=z.get("OccupancyNumberFlat") is not None)
    return sa, da


def make_cfg(f, snap, roles, ruleset="MR48"):
    convs, _, _ = conventions(snap, roles)
    sa, da = model_attrs(f, roles)
    return RT.Config(roles, convs["EG_main_entrance"], route_through="any", ruleset=RT.RULESETS[ruleset],
                     space_attr=sa, door_attr=da)


def main_entrances(snap, roles):
    """doors linked to exactly one space of the universe, that space circulation, host wall external"""
    cfg = RT.Config(roles, {})
    lk = RT.links(snap, cfg)
    return sorted(g for g, ss in lk.items() if snap.openings[g].kind == "door" and len(ss) == 1
                  and roles.get(ss[0]) == "circulation" and snap.walls[snap.openings[g].host].external)


def build():
    f, meshes = V.load(G.PREPARED)
    cur = json.loads(ROOMS.read_text(encoding="utf-8"))
    D = RT.space_deriver(f, meshes)
    feet = V.feet_of(f, meshes)
    roles = roles_from_curated(cur)
    snap = RT.snapshot_from_ifc(f, meshes, D, feet, set(roles))
    return f, snap, roles, cur


def conventions(snap, roles):
    storeys = sorted({s.storey for g, s in snap.spaces.items() if roles.get(g) == "room"},
                     key=lambda s: STOREY_ORDER.index(s) if s in STOREY_ORDER else 99)
    ent = main_entrances(snap, roles)
    eg_ent = [g for g in ent if snap.openings[g].storey == "EG"]
    base = {st: [{"kind": "virtual"}] for st in storeys}
    out = {"storey_stair": base,
           "EG_main_entrance": base | {"EG": [{"kind": "door", "guid": g} for g in eg_ent]},
           "EG_either": base | {"EG": [{"kind": "virtual"}] + [{"kind": "door", "guid": g} for g in eg_ent]}}
    return out, ent, storeys


def dist(vals):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return {}
    q = lambda p: float(np.percentile(v, p))  # noqa: E731
    return dict(n=len(v), min=round(v[0], 4), p10=round(q(10), 4), p25=round(q(25), 4), median=round(q(50), 4),
                p75=round(q(75), 4), p90=round(q(90), 4), max=round(v[-1], 4))


def label(snap, cur_by, g):
    s = cur_by.get(g)
    if s:
        return f"{s['name']} {s['storey']}"
    op = snap.openings.get(g)
    return f"{op.kind} {op.width:.2f} {op.storey}" if op else g


STACKED = ("EG", "OG1", "DG1")          # identical stacked plans: at most one item of a cell across them
SWEEP = dict(route_distance=[x / 2 for x in range(8, 33)], room_area=[x / 2 for x in range(6, 31)],
             corridor_width=[round(1.0 + x * 0.05, 2) for x in range(0, 15)])


def plan_key(snap, cur_by, g):
    """one key per plan position: spaces on EG / OG1 / DG1 with the same name and centroid (0.5 m grid) collapse"""
    sp = snap.spaces.get(g)
    if sp is None or sp.polygon is None:
        return g
    c = sp.polygon.centroid
    st = "stacked" if sp.storey in STACKED else sp.storey
    return (st, cur_by[g]["name"], round(c.x * 2) / 2, round(c.y * 2) / 2)


def sweep(res, hop_rows, snap, cur_by):
    """per space-rule family and candidate threshold T: instances within the near band of T, the same collapsed
    over stacked storeys, pass / fail at T, and candidate walls per hop class whose reached check is near T"""
    out = {}
    for fam, Ts in SWEEP.items():
        rs = [r for r in res.values() if r["family"] == fam and r["value"] is not None]
        band, sense = NEAR[fam], RT.SENSE[fam]
        rows = []
        for T in Ts:
            near = [r for r in rs if abs(r["value"] - T) <= band]
            ok = [r for r in rs if (r["value"] >= T - 1e-9 if sense == ">=" else r["value"] <= T + 1e-9)]
            hr = [x for x in hop_rows if x["family"] == fam and abs(x["value"] - T) <= band]
            rows.append(dict(T=T, near=len(near), near_unique_plan=len({plan_key(snap, cur_by, r["subject"])
                                                                         for r in near}),
                             passed=len(ok), failed=len(rs) - len(ok),
                             storeys=len({snap.spaces[r["subject"]].storey for r in near}),
                             walls_by_hop_class={c: len({x["wall"] for x in hr if x["hop_class"] == c})
                                                 for c in ("d<=1", "d=2", "d>=3")}))
        out[fam] = dict(band=band, rows=rows)
    return out


def rule_table(res, snap, cur_by):
    rows = {}
    for fam in RT.FAMILIES:
        rs = [r for r in res.values() if r["family"] == fam]
        if not rs:
            continue
        t, band = rs[0]["threshold"], NEAR[fam] if fam in NEAR else None
        near = sorted((r for r in rs if r["value"] is not None and band is not None
                       and abs(r["value"] - r["threshold"]) <= band), key=lambda r: abs(r["value"] - r["threshold"]))
        t = "/".join(str(x) for x in sorted({r["threshold"] for r in rs}))
        rows[fam] = dict(threshold=t, sense=rs[0]["sense"], instances=len(rs), passed=sum(r["passed"] for r in rs),
                         failed=sum(not r["passed"] for r in rs), distribution=dist(r["value"] for r in rs),
                         near_band=band, near_threshold=len(near),
                         near_unique_plan=len({plan_key(snap, cur_by, r["subject"]) if r["subject"] in snap.spaces
                                               else r["subject"] for r in near}),
                         near_passing=sum(r["passed"] for r in near), near_failing=sum(not r["passed"] for r in near),
                         near_list=[dict(subject=r["subject"], what=label(snap, cur_by, r["subject"]),
                                         value=round(r["value"], 4), passed=r["passed"]) for r in near],
                         baseline_failures=[dict(subject=r["subject"], what=label(snap, cur_by, r["subject"]),
                                                 value=None if r["value"] is None else round(r["value"], 4))
                                            for r in rs if not r["passed"]])
        if fam == "opening_fit":
            c = collections.Counter((r["criteria"]["edge_clear"][0] < r["threshold"] - 1e-9,
                                     r["criteria"]["lintel_headroom"][0] < -1e-9) for r in rs if not r["passed"])
            rows[fam]["failed_by"] = dict(edge_clear_only=c[(True, False)], lintel_only=c[(False, True)],
                                          both=c[(True, True)])
    return rows


def candidate_walls(elig):
    """editable walls, plus E2-only walls: not editable, every own reason an 'E2: ambiguous end' (downgraded L->T
    or dropped second candidate), and every blocking partner's own reasons likewise E2 ambiguous ends"""
    W = elig["walls"]
    amb = lambda g: W[g]["reasons"] and all(r.startswith("E2: ambiguous end") for r in W[g]["reasons"])  # noqa
    out = {}
    for g, w in W.items():
        if w["editable"]:
            out[g] = "editable"
        elif (not w["reasons"] or amb(g)) and all(amb(p) or not W[p]["reasons"] for p in w["partners_blocking"]) \
                and (w["reasons"] or w["partners_blocking"]):
            out[g] = "E2-only"
    return out


def hop_report(f, snap, res, cand, cur_by):
    adj = RT.native_graph(f)
    bw = {g: set(RT.bounding_walls(snap, g)) for g in snap.spaces}
    rows = []
    for fam in HOP_FAMILIES:
        for r in (x for x in res.values() if x["family"] == fam):
            for wg, kind in cand.items():
                h = RT.circulation_hops(snap, r, wg) if r.get("spaces") else \
                    (1 if wg in bw.get(r["subject"], ()) else None)
                if h is None:
                    continue
                nh = RT.native_hops(adj, wg, [r["subject"]])[0]
                rows.append(dict(family=fam, subject=r["subject"], what=label(snap, cur_by, r["subject"]), wall=wg,
                                 wall_kind=kind, storey=snap.walls[wg].storey if wg in snap.walls else None,
                                 circulation_hops=h, hop_class=RT.hop_class(h), native_hops=nh,
                                 value=r["value"], margin=r["margin"]))
    summ = {}
    for cls in ("d<=1", "d=2", "d>=3"):
        rs = [x for x in rows if x["hop_class"] == cls]
        ok3 = [x for x in rs if cls != "d>=3" or (x["native_hops"] or 0) >= 3]
        summ[cls] = dict(walls=len({x["wall"] for x in rs}),
                         walls_editable=len({x["wall"] for x in rs if x["wall_kind"] == "editable"}),
                         walls_E2_only=len({x["wall"] for x in rs if x["wall_kind"] == "E2-only"}),
                         wall_check_pairs=len(rs), checks=len({(x["family"], x["subject"]) for x in rs}),
                         by_family={fam: len({x["wall"] for x in rs if x["family"] == fam}) for fam in HOP_FAMILIES},
                         storeys=sorted({x["storey"] for x in rs if x["storey"]}),
                         walls_native_ge3=len({x["wall"] for x in ok3}) if cls == "d>=3" else None,
                         walls_near_threshold=len({x["wall"] for x in rs if x["margin"] is not None and (
                             abs(x["margin"]) <= NEAR[x["family"]])}))
    return summ, rows


def r7_matrix(snap, roles, convs, cur_by):
    out = {}
    for rt in ("any", "circulation"):
        for name, ex in convs.items():
            cfg = RT.Config(roles, ex, route_through=rt)
            r7, missing = RT.r7_route_distance(snap, cfg)
            by = collections.defaultdict(list)
            for r in r7.values():
                by[snap.spaces[r["subject"]].storey].append(r["value"])
            t = cfg.thresholds["route_distance"]
            out[f"{rt}/{name}"] = dict(
                route_through=rt, exits=name, instances=len(r7), no_route=[label(snap, cur_by, g) for g in missing],
                passed=sum(r["passed"] for r in r7.values()), failed=sum(not r["passed"] for r in r7.values()),
                within_030=sum(abs(r["value"] - t) <= 0.30 for r in r7.values()),
                within_050=sum(abs(r["value"] - t) <= 0.50 for r in r7.values()),
                within_100=sum(abs(r["value"] - t) <= 1.00 for r in r7.values()),
                all=dist(r["value"] for r in r7.values()),
                by_storey={st: dist(v) for st, v in sorted(by.items(), key=lambda kv: STOREY_ORDER.index(kv[0]))},
                rooms=sorted(([label(snap, cur_by, r["subject"]), round(r["value"], 3), len(r["doors"]), r["exit"]]
                              for r in r7.values()), key=lambda x: x[1]))
    return out


def md(rep):
    L = [f"# TU Wien thresholds at rest, rule set {rep.get('ruleset', 'MR48')}", "",
         f"Rule set: `{rep.get('ruleset_def')}`.", "",
         f"Prepared IFC sha256 `{rep['prepared_sha256'][:12]}…`; generated by `thresholds.py` "
         f"({rep['seconds']} s). Checkers: `bimforesight.benchmark.twp.rules`.", "",
         f"Universe: {rep['universe']['rooms']} rooms, {rep['universe']['circulation']} circulation spaces, "
         f"{rep['universe']['stairs']} stairs; {rep['universe']['doors']} doors and {rep['universe']['windows']} "
         f"windows linked to it. EG main entrance (from data): {rep['main_entrances']}.", "",
         "## Rules at rest (route through any space; EG exit = main entrance)", "",
         "| rule | threshold | instances | pass / fail | min | p25 | median | p75 | max | near band | near (pass / fail) "
         "| near, stacked storeys collapsed |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam, r in rep["rules"].items():
        d = r["distribution"]
        L.append(f"| {fam} | {r['sense']} {r['threshold']} | {r['instances']} | {r['passed']} / {r['failed']} | "
                 f"{d.get('min')} | {d.get('p25')} | {d.get('median')} | {d.get('p75')} | {d.get('max')} | "
                 f"±{r['near_band']} | {r['near_threshold']} ({r['near_passing']} / {r['near_failing']}) | "
                 f"{r['near_unique_plan'] if fam not in ('door_width', 'opening_fit') else '–'} |")
    fb = rep["rules"].get("opening_fit", {}).get("failed_by")
    if fb:
        L += ["", f"opening_fit baseline failures by criterion: edge clearance only {fb['edge_clear_only']}, lintel "
                  f"only {fb['lintel_only']}, both {fb['both']}."]
    L += ["", "Near-threshold instances (doors and openings: counts only):", ""]
    for fam, r in rep["rules"].items():
        if r["near_list"] and fam not in ("door_width", "opening_fit"):
            L.append(f"- **{fam}**: " + "; ".join(f"{x['what']} {x['value']}{'' if x['passed'] else ' (fails)'}"
                                                  for x in r["near_list"]))
    L += ["", "## R7 by storey and exit convention", ""] if rep["r7"] else []
    L += [] if not rep["r7"] else [
          "| route through / EG exit | instances | no route | pass / fail | ±0.30 | ±0.50 | ±1.00 | "
          + " | ".join(STOREY_ORDER) + " |", "|---|---|---|---|---|---|---|" + "---|" * len(STOREY_ORDER)]
    for k, r in rep["r7"].items():
        cells = []
        for st in STOREY_ORDER:
            d = r["by_storey"].get(st)
            cells.append(f"{d['min']}–{d['median']}–{d['max']} (n={d['n']})" if d else "–")
        L.append(f"| {k} | {r['instances']} | {len(r['no_route'])} | {r['passed']} / {r['failed']} | "
                 f"{r['within_030']} | {r['within_050']} | {r['within_100']} | " + " | ".join(cells) + " |")
    L += ["", "Cells: min–median–max route length (m) per storey.", ""] if rep["r7"] else []
    for k, r in rep["r7"].items():
        if r["no_route"]:
            L.append(f"- {k}: no route for {', '.join(r['no_route'])}")
    L += ["", "## Candidate walls per hop class, before gating", "",
          f"Candidate walls: {rep['candidates']['editable']} editable + {rep['candidates']['E2-only']} E2-only. A wall "
          "reaches a check when it bounds the check's space (R3, R4, R5) or a space on the room's route (R7; "
          "class = 1 + doors between the room and the first route space the wall bounds).", "",
          "| hop class | walls (editable / E2-only) | wall-check pairs | checks | walls per family (R3 / R4 / R5 / R7 / "
          "R7-OIB / R7-ADB) | walls with the check near threshold | storeys | d>=3 walls with native_hops >= 3 |",
          "|---|---|---|---|---|---|---|---|"]
    for cls, s in rep["hops"].items():
        b = s["by_family"]
        L.append(f"| {cls} | {s['walls']} ({s['walls_editable']} / {s['walls_E2_only']}) | {s['wall_check_pairs']} | "
                 f"{s['checks']} | {' / '.join(str(b[x]) for x in HOP_FAMILIES)} | {s['walls_near_threshold']} | "
                 f"{', '.join(s['storeys'])} | "
                 f"{s['walls_native_ge3'] if s['walls_native_ge3'] is not None else '–'} |")
    L += ["", "## Threshold sweep (never tuned on agent results)", ""]
    for fam, s in rep["sweep"].items():
        L += [f"**{fam}** (near band ±{s['band']}; default route reading and exits):", "",
              "| T | near | near, stacked collapsed | storeys | pass / fail at T | candidate walls with a near check "
              "(d<=1 / d=2 / d>=3) |", "|---|---|---|---|---|---|"]
        for x in s["rows"]:
            w = x["walls_by_hop_class"]
            L.append(f"| {x['T']} | {x['near']} | {x['near_unique_plan']} | {x['storeys']} | {x['passed']} / "
                     f"{x['failed']} | {w['d<=1']} / {w['d=2']} / {w['d>=3']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruleset", choices=sorted(RT.RULESETS), default="MR48")
    name = ap.parse_args().ruleset
    t0 = time.time()
    f, snap, roles, cur = build()
    cur_by = {s["guid"]: s for s in cur["spaces"]}
    convs, ent, storeys = conventions(snap, roles)
    cfg = make_cfg(f, snap, roles, name)
    res = RT.run_checks(snap, cfg)
    lk = RT.links(snap, cfg)
    elig = json.loads(ELIG.read_text(encoding="utf-8"))
    cand = candidate_walls(elig)
    hops, hop_rows = hop_report(f, snap, res, cand, cur_by)
    rep = dict(
        prepared_sha256=json.loads(G.RECORD.read_text(encoding="utf-8"))["prepared"]["sha256"],
        thresholds=RT.THRESHOLDS, near_bands=NEAR,
        universe=dict(rooms=sum(r == "room" for r in roles.values()),
                      circulation=sum(r == "circulation" for r in roles.values()),
                      stairs=sum(r == "stair" for r in roles.values()),
                      doors=sum(1 for g, ss in lk.items() if ss and snap.openings[g].kind == "door"),
                      windows=sum(1 for g, ss in lk.items() if ss and snap.openings[g].kind == "window"),
                      roles={g: dict(role=r, name=cur_by[g]["name"], storey=cur_by[g]["storey"])
                             for g, r in sorted(roles.items())}),
        main_entrances=[dict(door=g, storey=snap.openings[g].storey, width=snap.openings[g].width) for g in ent],
        exit_conventions=convs, default=dict(route_through="any", exits="EG_main_entrance"),
        ruleset=name, ruleset_def=RT.RULESETS[name],
        rules=rule_table(res, snap, cur_by),
        r7=r7_matrix(snap, roles, convs, cur_by) if name == "MR48" else {},
        candidates=dict(collections.Counter(cand.values())), hops=hops, hop_rows=hop_rows,
        sweep=sweep(res, hop_rows, snap, cur_by) if name == "MR48" else {},
        checks={k: {kk: vv for kk, vv in v.items()} for k, v in sorted(res.items())},
        seconds=round(time.time() - t0, 1))
    sfx = "" if name == "MR48" else f"_{name}"
    V.dump(f"tuwien_thresholds{sfx}.json", rep)
    (G.OUT / f"tuwien_thresholds{sfx}.md").write_text(md(rep), encoding="utf-8")
    print(md(rep))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
