"""Building-specific in-dwelling travel limit sweep (offline, CPU only; reads out/impact_B.json) ->
out/travel_limit_sweep.md.

  python supplementary/real_model_audit/mining/travel_sweep.py

Question: if our own limit replaced ADB's 9 m on rule set B's travel_adb (flat entrance door -> farthest point of each
habitable room), set as L = baseline max + m so the building passes at rest, how many admissible edits (impact.py:
geometry, openings_clear, room_area_margin_ok, stacked dedup, E4 / E2 invariance of the impact set) flip a travel_adb
check pass -> fail, at which hop class, and how pure are they? The same limit-setting is applied to route_oib,
corridor_width, opening_fit and window_ratio (L = worst baseline value moved by m to the passing side) to see whether
any other family gives d>=2 flips. Rule-set files are not changed: limits are applied to the stored values only.
Hop class of a flip: route-like checks 1 + index of the first route space (rest route) the moved wall bounds;
openings host = 1, wall joined to the host = 2; spaces 1 if the wall bounds the space; d>=3 needs native_hops >= 3.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
import mine as M  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402

MS = (0.02, 0.05, 0.1, 0.2, 0.3)
HOPS = ("d<=1", "d=2", "d>=3")
OTHER = ("route_oib", "corridor_width", "opening_fit", "window_ratio")
MR48_R7 = (0.012497, 0.137427)


def hop(base, wall, cid, cache):
    k = (wall, cid)
    if k in cache:
        return cache[k]
    r = base.res.get(cid)
    out = None
    if r is not None:
        subj = r["subject"]
        op = base.snap.openings.get(subj)
        if op is not None:
            host = base.snap.walls.get(op.host)
            out = 1 if op.host == wall else 2 if host is not None and wall in host.joined else None
        elif r.get("spaces"):
            out = next((i + 1 for i, s in enumerate(r["spaces"]) if wall in base.bw.get(s, ())), None)
        else:
            out = 1 if wall in base.bw.get(subj, ()) else None
        cls = RT.hop_class(out)
        if cls == "d>=3" and (RT.native_hops(base.adj, wall, [subj])[0] or 0) < 3:
            cls = "d>=3 (native<3)"
        out = cls
    cache[k] = out
    return out


def limit_for(fam, vals, m):
    sense = RT.SENSE[fam]
    return (max(vals) + m) if sense == "<=" else (min(vals) - m)


def passes(fam, v, L):
    return v is not None and (v <= L + 1e-9 if RT.SENSE[fam] == "<=" else v >= L - 1e-9)


def flips(edit, fam, L):
    """checks of family fam that go pass -> fail under limit L in this edit"""
    out = []
    for c, (b, a) in edit["values"].items():
        if c.split(":")[0] == fam and passes(fam, b, L) and not passes(fam, a, L):
            out.append((c, b, a, abs(a - L) if a is not None else None))
    return out


def main():
    d = json.loads((G.OUT / "impact_B.json").read_text(encoding="utf-8"))
    edits = d["edits"]
    M._init("B")
    base = M.B
    cache = {}
    base_vals = {f: {c: r["value"] for c, r in base.res.items() if r["family"] == f and r["value"] is not None}
                 for f in ("travel_adb",) + OTHER}
    tv = base_vals["travel_adb"]
    mx = max(tv.values())
    near = {w: sum(1 for v in tv.values() if mx - v <= w + 1e-9) for w in (0.1, 0.2, 0.5)}
    units = {c: base.cfg.space_attr.get(c.split(":", 1)[1], {}).get("unit") for c in tv}
    L_ = ["# Building-specific in-dwelling travel limit (rule set B, travel_adb), offline sweep", "",
          f"Source: `out/impact_B.json` ({d['summary']['admitted_edits']} admissible edits of {d['summary']['candidates']}"
          f" on the full grid). Limits are applied to stored before/after values; rule-set files unchanged.", "",
          "## Baseline (rest) travel_adb: entrance door -> farthest point of each habitable room", "",
          f"- instances: {len(tv)}; values {min(tv.values()):.3f} - {mx:.3f} m (sorted: "
          + ", ".join(f"{v:.3f}" for v in sorted(tv.values())) + ")",
          f"- max {mx:.4f} m ({base.res[max(tv, key=tv.get)]['subject']}); within 0.1 / 0.2 / 0.5 m below the max: "
          f"{near[0.1]} / {near[0.2]} / {near[0.5]} instances", "",
          "## L = baseline max + m: admissible edits with a travel_adb pass -> fail flip", "",
          "Columns: edits with a flip; edits with a flip at d<=1 / d=2 / d>=3 (an edit can count in more than one); "
          "distinct flipping rooms / flats; edits that also flip any other check (another travel_adb or any family "
          "under rule set B's own thresholds); flips whose margin past L lies in the MR48 R7 range [0.0125, 0.1374] m; "
          "item rule = exactly one flipping check in the edit, at d>=2 (d=2 / d>=3).", "",
          "| m | L (m) | edits flipping | d<=1 / d=2 / d>=3 | rooms / flats | also flip another check | flips in MR48 "
          "margin range | item rule: one flip, d>=2 (d=2 / d>=3); distinct walls, rooms |",
          "|---|---|---|---|---|---|---|---|"]
    rows = {}
    for m in MS:
        L = mx + m
        ed, hopc, rooms, flats, impure, inrange, item = 0, collections.Counter(), set(), set(), 0, 0, \
            collections.Counter()
        item_walls, item_rooms = set(), set()
        for e in edits:
            fl = flips(e, "travel_adb", L)
            if not fl:
                continue
            ed += 1
            hs = [hop(base, e["wall"], c, cache) for c, *_ in fl]
            for h in set(hs):
                hopc[h] += 1
            rooms |= {c for c, *_ in fl}
            flats |= {units[c] for c, *_ in fl if c in units}
            inrange += sum(1 for *_, mg in fl if mg is not None and MR48_R7[0] <= mg <= MR48_R7[1])
            others = [c for c in e["status_changes"] if not c.startswith("travel_adb:")]
            if others or len(fl) > 1:
                impure += 1
            if not others and len(fl) == 1 and hs[0] in ("d=2", "d>=3"):
                item[hs[0]] += 1
                item_walls.add(e["wall"])
                item_rooms.add(fl[0][0])
        rows[m] = dict(L=round(L, 4), edits=ed, hops=dict(hopc), rooms=len(rooms), flats=len(flats), impure=impure,
                       inrange=inrange, item=dict(item))
        L_.append(f"| {m} | {L:.3f} | {ed} | {hopc.get('d<=1', 0)} / {hopc.get('d=2', 0)} / {hopc.get('d>=3', 0)}"
                  + (f" (+{hopc['d>=3 (native<3)']} d>=3 with native<3)" if hopc.get("d>=3 (native<3)") else "")
                  + f" | {len(rooms)} / {len(flats)} | {impure} | {inrange} | {sum(item.values())} "
                    f"({item.get('d=2', 0)} / {item.get('d>=3', 0)}); {len(item_walls)} wall(s), "
                    f"{len(item_rooms)} room(s) |")
    cur = {s_["guid"]: s_ for s_ in json.loads((C.ROOMS).read_text(encoding="utf-8"))["spaces"]}
    for m in MS[:2]:
        L = mx + m
        L_ += ["", f"Edits meeting the item rule at m = {m} (L = {L:.3f} m):", ""]
        for e in edits:
            fl = flips(e, "travel_adb", L)
            others = [c for c in e["status_changes"] if not c.startswith("travel_adb:")]
            if len(fl) != 1 or others:
                continue
            c, b_, a_, mg = fl[0]
            h = hop(base, e["wall"], c, cache)
            if h not in ("d=2", "d>=3"):
                continue
            sg = c.split(":", 1)[1]
            r = base.res[c]
            L_.append(f"- wall `{e['wall']}` ({e['storey']}) {e['sign'] * e['magnitude']:+.2f} m: {cur[sg]['name']} "
                      f"{cur[sg]['storey']} {b_:.3f} -> {a_:.3f} m (margin {mg:.3f}), {h}; route spaces "
                      + " > ".join(cur[x]["name"] if x in cur else x[:6] for x in r["spaces"]))
    L_ += ["", "## Other families under a building-specific limit set the same way", "",
           "L = worst baseline value moved by m to the passing side (<= rules: max + m; >= rules: min - m). Counts: "
           "admissible edits with a pass -> fail flip of that family at d=2 / d>=3; in brackets, of those, edits whose "
           "only flip (any family, B thresholds for the others) is that one.", "",
           "| family | worst baseline | " + " | ".join(f"m={m}" for m in MS) + " |", "|---|---|" + "---|" * len(MS)]
    other_rows = {}
    for f in OTHER:
        vals = list(base_vals[f].values())
        if not vals:
            L_.append(f"| {f} | no instances | " + " | ".join("–" for _ in MS) + " |")
            continue
        worst = max(vals) if RT.SENSE[f] == "<=" else min(vals)
        cells = []
        for m in MS:
            L = limit_for(f, vals, m)
            d2 = d3 = p2 = p3 = 0
            for e in edits:
                fl = flips(e, f, L)
                if not fl:
                    continue
                hs = {hop(base, e["wall"], c, cache) for c, *_ in fl}
                others = [c for c in e["status_changes"] if not c.startswith(f + ":")]
                pure = not others and len(fl) == 1
                if "d=2" in hs:
                    d2 += 1
                    p2 += pure
                if "d>=3" in hs:
                    d3 += 1
                    p3 += pure
            cells.append(f"{d2} / {d3} ({p2} / {p3})")
            other_rows.setdefault(f, {})[m] = dict(L=L, d2=d2, d3=d3, pure_d2=p2, pure_d3=p3)
        L_.append(f"| {f} | {worst:.4f} | " + " | ".join(cells) + " |")
    L_ += ["", "opening_fit caveat: its worst baseline value (-0.36 m) is already a failure under B's own 0.10 m rule, and "
           "its d=2 flips are partner walls moving across an opening's clear segment (value drops to the -1 'no clear "
           "segment' sentinel or below -0.36). They are a model-validity measure, not a code rule."]
    (G.OUT / "travel_limit_sweep.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    (G.OUT / "travel_limit_sweep.json").write_text(json.dumps(dict(max=mx, near=near, rows=rows, other=other_rows),
                                                              indent=1, default=str) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
