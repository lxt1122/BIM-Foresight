"""Re-mine TU Wien with zone limits (offline, CPU only; reads out/impact_{A,B}.json) -> AUDIT_OUT/tuwien/remine.{json,md}.

  python supplementary/real_model_audit/mining/remine.py

No new trials: impact.py stored, for every admissible edit (geometry, openings_clear, room_area_margin_ok, stacked
dedup, E4 / E2 invariance of the impact set), the before / after value of every check on the edited storey.

Rules:
- One target family at a time. Target route family: rule set A route_distance (room centroid -> exit, 39 rooms) or
  rule set B travel_adb (flat entrance door -> farthest point of a habitable room, 16 rooms). Its limit is set per zone:
  L_z = max baseline value of the family in zone z + m, m in {0.02, 0.05, 0.1, 0.2, 0.3}; zones are storeys, or units
  (ZDB_SpaceData.UnitNumber: one flat each; the UG1 cellar rooms and the EG waste room form unit A01).
- Every other family keeps a relaxed limit the baseline passes: the rule set's own per-instance threshold when the
  whole family passes it at rest, otherwise the family's worst baseline value moved by 0.30 m (10 % for ratios) to the
  passing side.
- Item rule = Probe H purity: 1-3 status changes, all in the target family, all pass -> fail, each flip
  margin |after - L| >= 0.01 m (0.05 m2 for areas); a target check that disappears is not a valid flip.
- Controls: an admissible edit on another wall position with no status change at all, whose target-family
  check at the same hop class moves toward its limit and ends with a margin in (0.01, 0.08].
- Opening_fit slice (MR48 opening_conn): target family opening_fit at its own limit (edge clearance >= 0.10 m and lintel
  headroom >= 0), other families relaxed as above (the route family at its rule-set limit if the baseline passes it,
  else relaxed), counted at d=2 only.
Hop class of a flip: travel_sweep.hop (route-like checks 1 + index of the first rest-route space the moved wall
bounds; openings: host 1, a wall joined to the host 2; spaces: 1 if the wall bounds it; d>=3 needs native_hops >= 3).
De-duplication of items: key = (plan position of the moved wall, the set of plan positions of the flipping subjects);
plan position = storey group (EG / OG1 / DG1 share one plan) + the wall's centre line (orientation to 1 degree, offset
to 0.1 m) or the centroid / centre of a space / opening on a 0.5 m grid. The same wall at several magnitudes or either sign, and stacked copies, count once
per flipping set.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
import mine as M  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402
import travel_sweep as TS  # noqa: E402

MS = (0.02, 0.05, 0.1, 0.2, 0.3)
HOPS = ("d<=1", "d=2", "d>=3")
MIN_FLIP = dict(m=0.01, m2=0.05, ratio=0.005, count=0.5)
CTRL = (0.01, 0.08)
STACKED = ("EG", "OG1", "DG1")
TARGETS = {"A": "route_distance", "B": "travel_adb"}


def unit_of(fam):
    return M.UNIT[fam]


class Ctx:
    def __init__(self, rs):
        self.rs = rs
        self.d = json.loads((G.OUT / f"impact_{rs}.json").read_text(encoding="utf-8"))
        M._init(rs)
        self.base = M.B
        self.cache = {}
        self.cur = {s["guid"]: s for s in self.base.cur["spaces"]}
        self.res = self.base.res
        self.fams = sorted({r["family"] for r in self.res.values()})

    def subject_storey(self, c):
        s = self.res[c]["subject"]
        if s in self.base.snap.spaces:
            return self.base.snap.spaces[s].storey
        op = self.base.snap.openings.get(s)
        return op.storey if op else None

    def subject_unit(self, c):
        s = self.res[c]["subject"]
        return self.base.cfg.space_attr.get(s, {}).get("unit")

    def plan(self, subject):
        sp = self.base.snap.spaces.get(subject)
        if sp is not None and sp.polygon is not None:
            p, st = sp.polygon.centroid, sp.storey
            name = self.cur.get(subject, {}).get("name")
            xy = (p.x, p.y)
        else:
            op = self.base.snap.openings.get(subject)
            if op is None:
                return subject
            xy, st, name = op.centre, op.storey, op.kind
        g = "stacked" if st in STACKED else st
        return (g, name, round(xy[0] * 2) / 2, round(xy[1] * 2) / 2)

    def wall_plan(self, g):
        """the wall's centre line as an infinite line (orientation to 1 degree, offset to 0.1 m) in its storey group:
        stacked copies collapse even when their lengths differ between storeys"""
        w = self.base.snap.walls[g]
        a, b = np.asarray(w.start, float), np.asarray(w.end, float)
        ang = float(np.degrees(np.arctan2(*(b - a)[::-1]))) % 180.0
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        off = float(np.array([-u[1], u[0]]) @ a)
        return ("stacked" if w.storey in STACKED else w.storey, round(ang) % 180, round(off, 1))


def relaxed_limits(ctx, target):
    """per check: (limit, sense) for every non-target family, and a note per family"""
    lim, notes = {}, {}
    for f in ctx.fams:
        if f == target:
            continue
        rs = {c: r for c, r in ctx.res.items() if r["family"] == f and r["value"] is not None}
        if not rs:
            continue
        sense = RT.SENSE[f]
        if all(r["passed"] for r in rs.values()):
            for c, r in rs.items():
                lim[c] = (r["threshold"], sense)
            ths = sorted({r["threshold"] for r in rs.values()})
            notes[f] = f"own limit {'/'.join(map(str, ths))} (baseline passes)"
        else:
            vals = [r["value"] for r in rs.values()]
            worst = max(vals) if sense == "<=" else min(vals)
            if unit_of(f) == "ratio":
                L = worst * 1.10 if sense == "<=" else worst * 0.90
            else:
                L = worst + 0.30 if sense == "<=" else worst - 0.30
            for c in rs:
                lim[c] = (L, sense)
            notes[f] = (f"relaxed {L:.4f} (baseline worst {worst:.4f} {'+' if sense == '<=' else '-'} "
                        f"{'10 %' if unit_of(f) == 'ratio' else '0.30 m'}; {sum(not r['passed'] for r in rs.values())} "
                        f"instances fail the own limit {sorted({r['threshold'] for r in rs.values()})})")
    return lim, notes


def zone_limits(ctx, fam, zoning, m):
    rs = {c: r for c, r in ctx.res.items() if r["family"] == fam and r["value"] is not None}
    zf = ctx.subject_storey if zoning == "storey" else ctx.subject_unit
    zmax = collections.defaultdict(float)
    for c, r in rs.items():
        z = zf(c)
        zmax[z] = max(zmax[z], r["value"])
    return {c: (zmax[zf(c)] + m, "<=") for c in rs}, {z: round(v + m, 4) for z, v in sorted(zmax.items(), key=str)}


def passes(v, L, sense):
    return v is not None and (v <= L + 1e-9 if sense == "<=" else v >= L - 1e-9)


def status_changes(edit, limits):
    out = []
    for c, (b, a) in edit["values"].items():
        if c not in limits:
            continue
        L, sense = limits[c]
        if passes(b, L, sense) != passes(a, L, sense):
            out.append(c)
    return out


def analyse(ctx, target, limits, keep_hops=HOPS):
    """items and controls for one limit configuration -> summary dict"""
    edits = ctx.d["edits"]
    items, ctrl = [], []
    for e in edits:
        ch = status_changes(e, limits)
        if not ch:
            # control candidate: target checks moving toward their limit and ending in (0.01, 0.08]
            for c, (b, a) in e["values"].items():
                if c.split(":")[0] != target or c not in limits or b is None or a is None:
                    continue
                L, sense = limits[c]
                s0 = (L - b) if sense == "<=" else (b - L)
                s1 = (L - a) if sense == "<=" else (a - L)
                if CTRL[0] < s1 <= CTRL[1] and s1 < s0 - 1e-9:
                    h = TS.hop(ctx.base, e["wall"], c, ctx.cache)
                    ctrl.append(dict(edit=e, check=c, hop=h, margin=round(s1, 4)))
            continue
        if len(ch) > 3 or any(c.split(":")[0] != target for c in ch):
            continue
        ok, flips = True, []
        for c in ch:
            b, a = e["values"][c]
            L, sense = limits[c]
            if b is None or a is None or not passes(b, L, sense) or passes(a, L, sense):
                ok = False
                break
            mg = abs(a - L)
            if mg < MIN_FLIP[unit_of(target)]:
                ok = False
                break
            h = TS.hop(ctx.base, e["wall"], c, ctx.cache)
            if h not in HOPS:
                ok = False
                break
            flips.append(dict(check=c, before=b, after=a, limit=round(L, 4), margin=round(mg, 4), hop=h))
        if not ok:
            continue
        hop = max((f["hop"] for f in flips), key=HOPS.index)
        if hop not in keep_hops:
            continue
        items.append(dict(edit=e, flips=flips, hop=hop,
                          key=(ctx.wall_plan(e["wall"]),
                               frozenset(ctx.plan(ctx.res[f["check"]]["subject"]) for f in flips))))
    distinct = {}
    for it in sorted(items, key=lambda x: (x["edit"]["magnitude"], x["edit"]["wall"], -x["edit"]["sign"])):
        distinct.setdefault(it["key"], it)
    for it in distinct.values():
        mag = it["edit"]["magnitude"]
        cands = [c for c in ctrl if c["hop"] == it["hop"] and ctx.wall_plan(c["edit"]["wall"]) != it["key"][0]]
        it["controls"] = len({(ctx.wall_plan(c["edit"]["wall"]), c["edit"]["magnitude"], c["edit"]["sign"])
                              for c in cands})
        it["controls_same_magnitude"] = len({ctx.wall_plan(c["edit"]["wall"]) for c in cands
                                             if c["edit"]["magnitude"] == mag})
    rooms = {ctx.res[f["check"]]["subject"] for it in items for f in it["flips"]}
    zones_st = {ctx.subject_storey(f["check"]) for it in items for f in it["flips"]}
    zones_un = {ctx.subject_unit(f["check"]) for it in items for f in it["flips"]}
    dist = list(distinct.values())
    return dict(
        admissible_edits=len(edits),
        items_by_hop={h: sum(it["hop"] == h for it in items) for h in HOPS},
        distinct_by_hop={h: sum(it["hop"] == h for it in dist) for h in HOPS},
        distinct=len(dist), distinct_d2plus=sum(it["hop"] in ("d=2", "d>=3") for it in dist),
        rooms=len(rooms), storeys=len(zones_st), units=len(zones_un),
        distinct_with_control=sum(it["controls"] > 0 for it in dist),
        distinct_with_control_same_magnitude=sum(it["controls_same_magnitude"] > 0 for it in dist),
        _items=dist)


def example(ctx, it, zl, zoning):
    e = it["edit"]
    out = dict(wall=e["wall"], wall_storey=e["storey"], edit=f"{e['sign'] * e['magnitude']:+.2f} m along the normal",
               dxdy=e["dxdy"], hop=it["hop"], controls=it["controls"], flips=[])
    for f in it["flips"]:
        r = ctx.res[f["check"]]
        subj = r["subject"]
        z = ctx.subject_storey(f["check"]) if zoning == "storey" else ctx.subject_unit(f["check"])
        out["flips"].append(dict(check=f["check"], room=f"{ctx.cur.get(subj, {}).get('name')} "
                                                         f"{ctx.cur.get(subj, {}).get('storey')}",
                                 before=round(f["before"], 4), after=round(f["after"], 4), zone=z,
                                 zone_limit=f["limit"], margin=f["margin"], hop=f["hop"],
                                 route=[ctx.cur.get(s, {}).get("name", s[:6]) for s in (r.get("spaces") or [])]))
    return out


def main():
    rep, md = dict(rulesets={}), ["# TU Wien re-mining with zone limits (offline)", "",
                                  "Generated by `remine.py` from `out/impact_{A,B}.json` (stored before / after "
                                  "values of every check for every admissible edit). **No new trials were run.** "
                                  "RWTH is not covered here: its per-edit values are not stored "
                                  "(`rwth_yield.json` holds summaries only).", "",
                                  "Rules: one target family at a time, zone limit L_z = max baseline value in the "
                                  "zone + m; other families at relaxed limits; item = 1-3 pass -> fail flips, all in "
                                  "the target family, margin >= 0.01 m; controls: no status change, a target check "
                                  "at the same hop class ends with a margin in (0.01, 0.08]. De-duplication: (plan "
                                  "position of the moved wall (its centre line), plan positions of the flipping subjects); stacked "
                                  "EG / OG1 / DG1 plans count once; magnitudes and signs collapse.", ""]
    best = None
    for rs in ("A", "B"):
        ctx = Ctx(rs)
        tgt = TARGETS[rs]
        rel, notes = relaxed_limits(ctx, tgt)
        R = dict(target=tgt, relaxed_limits=notes, route={}, opening_fit_slice={})
        md += [f"## Rule set {rs}: target {tgt}", "", "Relaxed limits of the other families:", ""]
        md += [f"- {f}: {n}" for f, n in sorted(notes.items())]
        md += ["", "| zoning | m | admissible edits | items d<=1 / d=2 / d>=3 | distinct items d<=1 / d=2 / d>=3 | "
                   "distinct rooms | storeys / units | distinct items with a control (any / same magnitude) |",
               "|---|---|---|---|---|---|---|---|"]
        for zoning in ("storey", "unit"):
            for m in MS:
                zl, table = zone_limits(ctx, tgt, zoning, m)
                s = analyse(ctx, tgt, {**rel, **zl})
                R["route"][f"{zoning}/{m}"] = dict({k: v for k, v in s.items() if k != "_items"}, zone_limits=table)
                ib, db = s["items_by_hop"], s["distinct_by_hop"]
                md.append(f"| {zoning} | {m} | {s['admissible_edits']} | {ib['d<=1']} / {ib['d=2']} / {ib['d>=3']} | "
                          f"{db['d<=1']} / {db['d=2']} / {db['d>=3']} | {s['rooms']} | {s['storeys']} / {s['units']} | "
                          f"{s['distinct_with_control']} / {s['distinct_with_control_same_magnitude']} |")
                key = (s["distinct_d2plus"], s["distinct_by_hop"]["d>=3"], s["distinct_with_control"], -m)
                if best is None or key > best[0]:
                    best = (key, rs, zoning, m, s, table, ctx, zl)
        # opening_fit slice: target opening_fit at its own limit; the route family relaxed
        rel_o, notes_o = relaxed_limits(ctx, "opening_fit")
        own_o = {c: (r["threshold"], ">=") for c, r in ctx.res.items() if r["family"] == "opening_fit"}
        s = analyse(ctx, "opening_fit", {**rel_o, **own_o}, keep_hops=("d=2",))
        R["opening_fit_slice"] = {k: v for k, v in s.items() if k != "_items"}
        R["opening_fit_slice"]["relaxed_limits"] = notes_o
        md += ["", f"Opening_fit slice (target opening_fit at its own 0.10 m edge clearance; d=2 only; other families "
                   f"relaxed, {tgt}: {notes_o.get(tgt)}): items {s['items_by_hop']['d=2']}, distinct "
                   f"{s['distinct']}, distinct subjects {s['rooms']}, storeys {s['storeys']}, distinct with a control "
                   f"{s['distinct_with_control']} (same magnitude {s['distinct_with_control_same_magnitude']}). "
                   f"Openings that already fail the 0.10 m rule at rest cannot flip pass -> fail.", ""]
        rep["rulesets"][rs] = R
    (key, rs, zoning, m, s, table, ctx, zl) = best
    exs, seen = [], set()
    for it in sorted(s["_items"], key=lambda it: (-HOPS.index(it["hop"]), -it["controls"])):
        if it["key"][0] not in seen:
            seen.add(it["key"][0])
            exs.append(it)
    exs = exs[:3]
    rep["best"] = dict(ruleset=rs, family=TARGETS[rs], zoning=zoning, m=m,
                       distinct_d2plus=s["distinct_d2plus"], distinct_by_hop=s["distinct_by_hop"],
                       examples=[example(ctx, it, zl, zoning) for it in exs],
                       zone_limit_table=[dict(zone=z, family=TARGETS[rs], limit_m=L) for z, L in table.items()])
    md += [f"## Best setting by distinct d>=2 items: rule set {rs}, {TARGETS[rs]}, zoning by {zoning}, m = {m}", "",
           f"Distinct items d<=1 / d=2 / d>=3: {s['distinct_by_hop']['d<=1']} / {s['distinct_by_hop']['d=2']} / "
           f"{s['distinct_by_hop']['d>=3']} (d>=2: {s['distinct_d2plus']}).", "", "Examples:", ""]
    for x in rep["best"]["examples"]:
        md.append(f"- wall `{x['wall']}` ({x['wall_storey']}), {x['edit']} (dx, dy = {x['dxdy']}), {x['hop']}, "
                  f"{x['controls']} control edit(s) available:")
        for f in x["flips"]:
            md.append(f"  - {f['check'].split(':')[0]} {f['room']}: {f['before']} -> {f['after']} m, zone {f['zone']} "
                      f"limit {f['zone_limit']} m, margin {f['margin']}, {f['hop']}; route "
                      + " > ".join(map(str, f["route"])))
    md += ["", "Zone limit table for the prompt:", "", "| zone | family | limit (m) |", "|---|---|---|"]
    md += [f"| {z['zone']} | {z['family']} | {z['limit_m']} |" for z in rep["best"]["zone_limit_table"]]
    (G.OUT / "remine.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (G.OUT / "remine.json").write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
