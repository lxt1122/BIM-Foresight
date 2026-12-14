"""Edit eligibility of the prepared TU Wien model -> tuwien_eligibility.json (offline). Item mining must use it.

  python supplementary/real_model_audit/mining/eligibility.py      # after prepare.py, validate.py fidelity, curate.py

Wall reasons (any own reason excludes the wall):
  kept        not regenerated (no Axis): delivered geometry
  gate        fidelity gate fails (validate.py fidelity: own wall + joined partners vs delivered, net geometry)
  E1          non-uniform wall turned into a straight uniform stack: curved axis, total vs Qto Width > 5 mm,
              build-up or wall length varying with height, top varying along the wall by > 0.05 m, overlapping parts
  E2          ambiguous join end: downgraded L->T or dropped second candidate (localized to that end), a written
              join without finite face contact (<= 5 mm) at the cut height, a T-end already off the partner's finite
              axis at rest (> 5 mm), or an unjoined same-storey wall touching the end (<= 20 mm)
  E3          same-storey interior crossing (sections overlap > 1 cm2 at the wall's cut height, no authored join)
              or collinear continuation (parallel centre lines <= 20 mm apart, ends <= 50 mm apart)
  E5          wall face meets an IfcVirtualElement endpoint perpendicularly (static virtual divider does not follow
              an outward move)

Partner validity (local, replacing blanket contagion): moving W regenerates W and each joined partner P. A partner P
blocks W only when P cannot be cleanly regenerated (kept, curved/overlap/height-varying E1, or top dropping within
0.20 m of P's cut height) OR when P has a gate/E2/E3 defect within LOCAL_R m of the W-P junction. A defect at P's
far end does not block W.

Room baseline area rule: a room can carry a scored area-based item only if its prepared-vs-delivered re-derived area
error (`area_err_vs_delivered_m2`) is strictly smaller than the item's margin on that check (`room_area_margin_ok`),
so baseline preparation error cannot cross the rule threshold.

Junction flag E4 (unset layer Priority): assigning heterogeneous priorities globally triggers an IfcOpenShell 0.9.0
multi-ATPATH notch defect. A wall is counted as E4-affected whenever W OR any joined (regenerated) partner has an E4
junction. Priority variants can shift baseline room areas (up to 0.021 m2 on WC corners) and corner ownership even when
delta-A is invariant, so item mining must run `e4_rule_outcomes_match` to compare actual rule outcomes (before and
after, on every affected room and corridor) across all E4_PRIORITY_MAPS variants, not delta-A alone.

Corridor coverage is reported three ways (never as a single "9/9 editable"): (1) baseline_reproduced (re-derived
within 5 %, actually <= 0.01 %); (2) with_editable_wall (>= 1 editable bounding wall with > 0.5 m contact); and
(3) exercised_by_admitted_sweep (|dA| > 0.001 m2 in an admitted, opening-clear +0.20 m Check-2 sweep; raw geom_pass
count including opening-aperture-flagged edits is also reported).
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
from bimforesight.benchmark.twp import prepare as P  # noqa: E402
import validate as V  # noqa: E402

OUT = C.OUT / "tuwien_eligibility.json"     # a rerun; the shipped input is C.ELIG
END_TOUCH = 0.02     # m: unjoined same-storey wall physically touching a wall end
CONTACT = 0.005      # m: required post-regen face contact at a written join
LOCAL_R = 0.50       # m: radius around a W-P junction within which a partner's localized defect blocks W

# Priority variants for item-level E4 rule-outcome checks (keyword substring -> integer IfcMaterialLayer.Priority).
E4_PRIORITY_MAPS = {
    "unset": None,
    "archicad_std": (
        (("stahlbeton", "beton", "concrete", "ziegel", "mauerwerk", "kalksand"), 85),
        (("stahl", "metall", "alu", "blech"), 65),
        (("putz", "mörtel", "estrich", "spachtel"), 45),
        (("gips", "gk", "platte", "holz"), 40),
        (("wolle", "steinwolle", "mineral"), 30),
        (("eps", "xps", "dämm", "wärme", "polystyrol", "isolier"), 25),
        (("folie", "abdicht", "dampf", "luft"), 20),
        ((), 35),
    ),
    "insul_high": (
        (("beton", "concrete", "stahl", "steel", "metall"), 90),
        (("dämm", "daemm", "eps", "xps", "wolle", "wärme", "waerme", "isol", "polystyrol"), 65),
        ((), 30),
    ),
}


def priority_for(material_name, map_name):
    """Integer IfcMaterialLayer.Priority for `material_name` under `map_name` (or None for 'unset')."""
    rules = E4_PRIORITY_MAPS[map_name]
    if rules is None:
        return None
    s = (material_name or "").lower()
    for keys, prio in rules:
        if not keys or any(k in s for k in keys):
            return prio
    return rules[-1][1]


def room_area_margin_ok(room_rec, item_margin_m2):
    """General rule: a room can carry a scored area-based item only if its prepared-vs-delivered re-derived
    area error is strictly smaller than the item's margin on that check (the error cannot cross the threshold)."""
    err = room_rec.get("area_err_vs_delivered_m2")
    return err is not None and item_margin_m2 > 0 and err < item_margin_m2


def e4_rule_outcomes_match(path, wall_guid, eval_outcomes, maps=("unset", "archicad_std", "insul_high")):
    """Item-level E4 sensitivity check: apply each priority map to W, its joined partners J, and J's partners
    on a fresh IFC copy, then compare the actual before/after rule outcomes returned by `eval_outcomes(f, W)`
    on every affected room and corridor (not delta-A alone). Returns (all_match, outcomes_by_map)."""
    import ifcopenshell
    outcomes = {}
    for name in maps:
        f = ifcopenshell.open(str(path))
        W = f.by_guid(wall_guid)
        if E4_PRIORITY_MAPS[name] is not None:
            scope = {W.GlobalId: W}
            for p, _, _ in V.partners(W):
                scope[p.GlobalId] = p
                for pp, _, _ in V.partners(p):
                    scope[pp.GlobalId] = pp
            for w_ in scope.values():
                u = G.layer_usage(w_)
                if u is not None:
                    for lay in u.ForLayerSet.MaterialLayers:
                        lay.Priority = priority_for(lay.Material.Name, name)
        outcomes[name] = eval_outcomes(f, W)
    first = outcomes[maps[0]]
    return all(outcomes[m] == first for m in maps[1:]), outcomes


def _jp(wa, ta, wb, tb, sc):
    ax_a, ax_b = G.axis_world(wa, sc), G.axis_world(wb, sc)
    if ta == "ATSTART":
        return np.array(ax_a[0])
    if ta == "ATEND":
        return np.array(ax_a[1])
    if tb == "ATSTART":
        return np.array(ax_b[0])
    if tb == "ATEND":
        return np.array(ax_b[1])
    return 0.5 * (np.array(ax_a[0]) + np.array(ax_a[1]))


def main():
    rec = json.loads(G.RECORD.read_text(encoding="utf-8"))
    fid = {r["guid"]: r for r in csv.DictReader(open(G.OUT / "fidelity.csv", encoding="utf-8"))}
    fid_json = json.loads((G.OUT / "fidelity.json").read_text(encoding="utf-8"))
    fail_boxes = {x["guid"]: x.get("fail_boxes", []) for x in fid_json.get("failing", [])}
    rooms = json.loads((C.ROOMS).read_text(encoding="utf-8"))
    f, meshes = V.load(G.PREPARED)
    sc = G.scale(f)
    walls = {w.GlobalId: w for w in f.by_type("IfcWall")}
    # Localized reasons per wall: list of (tag, loc, text); loc is None (whole wall), "sd" (gate fail_boxes), or xy
    why = collections.defaultdict(list)
    cut, zranges = {}, {}
    for g, w in walls.items():
        if w.id() not in meshes:
            continue
        z0, z1 = G.zrange(meshes[w.id()])
        zranges[g] = (z0, z1)
        cut[g] = round(z0 + (G.CUT if z1 - z0 > G.CUT + 0.2 else 0.5 * (z1 - z0)), 3) + 1.37e-4

    sec_cache = {}

    def sec_at(g, z):
        k = (g, round(z, 3))
        if k not in sec_cache:
            w = walls[g]
            sec_cache[k] = V.sec(meshes, [w.id()], z) if w.id() in meshes else shapely.Polygon()
        return sec_cache[k]

    def centre(w):
        nrm = G.world_matrix(w, sc)[:2, 1]
        mid = G.centre_offset(w, sc)[0]
        return [np.array(q) + nrm / np.linalg.norm(nrm) * mid for q in G.axis_world(w, sc)]

    for g, w in walls.items():
        r, x = rec["walls"][g], fid[g]
        if not r.get("regenerated"):
            why[g].append(("kept", None, "kept: not regenerated (no Axis), delivered geometry"))
            continue
        if x["gate"] == "FAIL":
            why[g].append(("gate", "sd", f"gate: {x['cause']}"))
        fl = r.get("flags", [])
        if "curved axis" in x["cause"] or V.axis_curved(w):
            why[g].append(("E1_geom", None, "E1: curved axis (regenerated as a straight chord)"))
        for k, txt in (("Qto Width", "E1: total thickness differs from Qto Width by > 5 mm"),
                       ("differs:", "E1: build-up varies with height"), ("overlap", "E1: overlapping parts")):
            if any(k in s for s in fl if not s.startswith("re-placed")):
                why[g].append(("E1_geom", None, txt))
        for s in fl:
            if s.startswith("length varies"):
                ax = G.axis_world(w, sc)
                if ax:
                    if "start" in s.split(":")[0]:
                        why[g].append(("E1_len", np.array(ax[0]), "E1: wall length varies with height (sloped start)"))
                    if "end" in s.split(":")[0]:
                        why[g].append(("E1_len", np.array(ax[1]), "E1: wall length varies with height (sloped end)"))
                else:
                    why[g].append(("E1_geom", None, "E1: wall length varies with height (sloped bottom/top)"))
        if x["top_drop_m"] and float(x["top_drop_m"]) > 0.05:
            margin = float(x["top_margin_m"]) if x.get("top_margin_m") else 0.0
            tag = "E1_top_cut" if margin <= 0.20 else "E1_top_high"
            why[g].append((tag, None, f"E1: top varies along the wall by {float(x['top_drop_m']):.3f} m "
                                      f"(regenerated flat; min top {margin:+.2f} m vs cut)"))

    # E2: downgraded / dropped candidates (localized to the ambiguous end), post-regen face contact, T off finite axis
    for d in rec["joins_dropped"]:
        kind = "downgraded L->T" if d["reason"].startswith("downgraded") else "second candidate dropped"
        wa = walls[d["relating"]]
        ax_a = G.axis_world(wa, sc)
        ep = np.array(ax_a[0] if d["relating_type"] == "ATSTART" else ax_a[1]) if ax_a else None
        msg = f"E2: ambiguous end ({kind}: {d['relating']} {d['relating_type']} -> {d['related']})"
        for g in (d["relating"], d["related"]):
            why[g].append(("E2", ep, msg))

    joined = collections.defaultdict(set)
    join_edges = collections.defaultdict(list)
    for j in rec["joins"]:
        a, b, ta, tb = j["relating"], j["related"], j["relating_type"], j["related_type"]
        joined[a].add(b)
        joined[b].add(a)
        join_edges[a].append((b, ta, tb))
        join_edges[b].append((a, tb, ta))
        if a in cut and b in cut:
            z = cut[a] if ta != "ATPATH" else cut[b]
            jp = _jp(walls[a], ta, walls[b], tb, sc)
            gap = sec_at(a, z).distance(sec_at(b, z))
            if not gap <= CONTACT:
                msg = (f"E2: join {a} {ta} / {b} {tb} has no face contact at the cut height " +
                       (f"(gap {gap:.3f} m)" if gap == gap else "(one wall has no section there)"))
                for g in (a, b):
                    why[g].append(("E2", jp, msg))
            # Check T-join ending wall against partner's finite axis segment at rest
            for end_g, end_t, host_g, host_t in ((a, ta, b, tb), (b, tb, a, ta)):
                if end_t in ("ATSTART", "ATEND") and host_t == "ATPATH":
                    ax_e, ax_h = G.axis_world(walls[end_g], sc), G.axis_world(walls[host_g], sc)
                    if ax_e and ax_h:
                        pe = np.array(ax_e[0] if end_t == "ATSTART" else ax_e[1])
                        d_ax = P.seg_dist(pe, np.array(ax_h[0]), np.array(ax_h[1]))[0]
                        if d_ax > CONTACT:
                            why[end_g].append(("E2", pe, f"E2: T-end {end_t} lies {d_ax:.3f} m off partner {host_g} "
                                                         f"finite axis at rest"))

    # E2 touching unjoined end & E3 crossings/continuations at the SAME cut height (true 3D overlap)
    g_list = [g for g in sorted(cut) if rec["walls"][g].get("regenerated")]
    boxes = [shapely.box(meshes[walls[g].id()][0][:, 0].min(), meshes[walls[g].id()][0][:, 1].min(),
                         meshes[walls[g].id()][0][:, 0].max(), meshes[walls[g].id()][0][:, 1].max()) for g in g_list]
    btree = shapely.STRtree(boxes)
    crossings, continuations = [], []
    for i, g in enumerate(g_list):
        w = walls[g]
        zg = cut[g]
        sg = sec_at(g, zg)
        ax = G.axis_world(w, sc)
        tg = G.centre_offset(w, sc)[1]
        for idx in btree.query(boxes[i].buffer(0.06)):
            o = g_list[idx]
            if o == g or o in joined[g] or not (zranges[o][0] < zg < zranges[o][1]):
                continue
            so = sec_at(o, zg)
            if so.is_empty:
                continue
            if not any(o in joined[p] for p in joined[g]):        # beyond W's partner (cross junction) excluded
                for q in ax:
                    pt = shapely.Point(q)
                    patch = sg.intersection(pt.buffer(tg + 0.01))
                    d = so.distance(patch) if not patch.is_empty else float("inf")
                    if d <= END_TOUCH:
                        why[g].append(("E2", np.array(q), f"E2: unjoined wall {o} touches end (gap {d:.3f} m)"))
                        break
            if o <= g:
                continue
            ov = sg.intersection(so).area
            if ov > 1e-4:
                cpt = np.array(sg.intersection(so).representative_point().coords[0])
                crossings.append((g, o, ov))
                for x, y in ((g, o), (o, g)):
                    why[x].append(("E3", cpt, f"E3: interior crossing with unjoined {y} ({ov:.3f} m2 overlap)"))
            elif G.layer_usage(walls[o]) is not None:
                cg, co = centre(w), centre(walls[o])
                u = (cg[1] - cg[0]) / np.linalg.norm(cg[1] - cg[0])
                uo = (co[1] - co[0]) / np.linalg.norm(co[1] - co[0])
                lateral = max(abs(float(u[0] * (q - cg[0])[1] - u[1] * (q - cg[0])[0])) for q in co)
                if abs(float(u @ uo)) > 0.985 and lateral <= 0.02 and \
                        min(np.linalg.norm(p - q) for p in cg for q in co) <= 0.05:
                    mid_pq = min(((np.linalg.norm(p - q), 0.5 * (p + q)) for p in cg for q in co), key=lambda x: x[0])[1]
                    continuations.append((g, o))
                    for x, y in ((g, o), (o, g)):
                        why[x].append(("E3", mid_pq, f"E3: collinear continuation of {y} without an authored join"))

    # E5 (wall level): walls perpendicular to an IfcVirtualElement endpoint (static divider won't follow outward move)
    vbounds = G.virtual_boundaries(f, sc)
    for g in g_list:
        w = walls[g]
        zg = cut[g]
        sg = sec_at(g, zg)
        ax = G.axis_world(w, sc)
        if sg.is_empty or not ax:
            continue
        uw = np.subtract(ax[1], ax[0])
        uw = uw / max(np.linalg.norm(uw), 1e-9)
        for ln in G.virtual_lines_at(vbounds, zg, extend=0.0):
            c = np.asarray(ln.coords)
            uv = c[-1] - c[0]
            uv = uv / max(np.linalg.norm(uv), 1e-9)
            if abs(float(uw @ uv)) > 0.9:
                continue
            if any(sg.distance(shapely.Point(ep)) <= 0.06 for ep in (c[0], c[-1])):
                why[g].append(("E5_virt", None, "E5: meets an IfcVirtualElement endpoint (static virtual divider "
                                                "does not follow an outward move)"))
                break

    # E4: junctions between multi-layer walls with different material sequences; a wall is E4-affected when
    # W OR any regenerated (joined) partner participates in an E4 junction.
    mats = {g: [l.Material.Name for l in G.layer_usage(w).ForLayerSet.MaterialLayers]
            for g, w in walls.items() if G.layer_usage(w)}
    e4 = [dict(relating=j["relating"], related=j["related"], types=f"{j['relating_type']}/{j['related_type']}")
          for j in rec["joins"] if len(mats.get(j["relating"], [])) > 1 and len(mats.get(j["related"], [])) > 1
          and mats[j["relating"]] != mats[j["related"]] and mats[j["relating"]] != mats[j["related"]][::-1]]
    e4_own = {x for j in e4 for x in (j["relating"], j["related"])}
    e4_partner_only = {g for g in walls if g not in e4_own and any(p in e4_own for p in joined[g])}
    e4_affected = e4_own | e4_partner_only

    def partner_blocks(g, p, my_t, th_t):
        jp = _jp(walls[g], my_t, walls[p], th_t, sc)
        jpt = shapely.Point(jp)
        for tag, loc, txt in why[p]:
            if tag in ("kept", "E1_geom", "E1_top_cut"):
                return txt
            if tag in ("E1_top_high", "E5_virt"):
                continue
            if tag == "gate":
                bs = fail_boxes.get(p, [])
                if not bs or any(shapely.box(*b).distance(jpt) <= LOCAL_R for b in bs):
                    return txt
            elif isinstance(loc, np.ndarray) and float(np.linalg.norm(loc - jp)) <= LOCAL_R:
                return txt
        return ""

    blocking_partners = {g: sorted({p for p, mt, tt in join_edges[g] if partner_blocks(g, p, mt, tt)}) for g in walls}
    ok = {g for g in walls if not why[g] and not blocking_partners[g]}
    ok_no_e4 = {g for g in ok if g not in e4_affected}
    e4_mode = "item_level_rule_outcome_check"

    # Curated rooms & corridors bounded (>= 0.5 m shared boundary at their cut) by editable walls, plus delivered err
    rows, D, feet, found = V.check1_rows(f, meshes, "B")
    c1d_path, c1p_path = G.OUT / "check1_delivered_B.csv", G.OUT / "check1_prepared_B.csv"
    c1d = {r["guid"]: r for r in csv.DictReader(open(c1d_path, encoding="utf-8"))} if c1d_path.exists() else {}
    c1p = {r["guid"]: r for r in csv.DictReader(open(c1p_path, encoding="utf-8"))} if c1p_path.exists() else {}

    def _fval(tbl, g, col):
        v = tbl.get(g, {}).get(col)
        return float(v) if v not in ("", None) else None

    def bound_editable(sp_guid):
        sp = f.by_guid(sp_guid)
        poly = found.get(sp.id(), (None, None))[0]
        z = D.zkey(feet[sp.id()][1])
        return sorted(g for g in ok if g in cut and walls[g].id() in meshes and zranges[g][0] < z < zranges[g][1]
                      and poly is not None and poly.exterior.intersection(sec_at(g, z).buffer(0.03)).length > 0.5)

    room_ok = []
    for s in rooms["spaces"]:
        if s["cls"] != "room":
            continue
        g = s["guid"]
        ap, ad, af = _fval(c1p, g, "area_rederived"), _fval(c1d, g, "area_rederived"), _fval(c1p, g, "area_footprint")
        room_ok.append(dict(
            guid=g, name=s["name"], storey=s["storey"], editable_walls=bound_editable(g),
            area_prepared_m2=round(ap, 5) if ap is not None else None,
            area_delivered_m2=round(ad, 5) if ad is not None else None,
            area_footprint_m2=round(af, 5) if af is not None else None,
            area_err_vs_delivered_m2=round(abs(ap - ad), 5) if (ap is not None and ad is not None) else None,
            area_err_vs_footprint_m2=round(abs(ap - af), 5) if (ap is not None and af is not None) else None))

    # Optional sweep overlay (if out/sweep.json matches current prepared_sha256) for 3rd corridor coverage number
    sw_path = G.OUT / "sweep.json"
    sw_trials = []
    if sw_path.exists():
        sw_obj = json.loads(sw_path.read_text(encoding="utf-8"))
        if sw_obj.get("summary", {}).get("prepared_sha256") == rec["prepared"]["sha256"]:
            sw_trials = [t for t in sw_obj.get("trials", []) if "verdict" in t and t["wall"] in ok]

    corridors = []
    for c in rooms["corridors"]:
        g = c["guid"]
        base_ok = c["polygon_source"].startswith("re-derived")
        ex_clean = sorted(t["wall"] for t in sw_trials if t["verdict"].get("full_pass")
                          and any(rm["guid"] == g and abs(rm["dA"]) > 0.001 for rm in t["rooms"]))
        ex_geom = sorted(t["wall"] for t in sw_trials if t["verdict"].get("geom_pass", t["verdict"].get("full_pass"))
                         and any(rm["guid"] == g and abs(rm["dA"]) > 0.001 for rm in t["rooms"]))
        corridors.append(dict(
            guid=g, name=c["name"], storey=c["storey"], kind=c["kind"],
            baseline_reproduced=base_ok, editable_walls=bound_editable(g),
            exercised_by_admitted_sweep=ex_clean if sw_trials else None,
            exercised_by_admitted_sweep_incl_aperture_flagged=ex_geom if sw_trials else None,
            reason="" if base_ok else f"E5: delivered-footprint fallback ({c['polygon_source']})"))
    out = dict(
        model="TU Wien prepared", prepared_sha256=rec["prepared"]["sha256"], rule=__doc__.strip(), e4_mode=e4_mode,
        room_area_margin_rule="area_err_vs_delivered_m2 < item_margin_m2",
        counts=dict(walls=len(walls), walls_with_reason=sum(1 for g in walls if why[g]),
                    walls_editable=len(ok), walls_editable_excluding_e4=len(ok_no_e4),
                    walls_editable_own_e4=len(ok & e4_own),
                    walls_editable_partner_only_e4=len(ok & e4_partner_only),
                    walls_per_reason=dict(collections.Counter(p for g in walls
                                                              for p in {txt.split(":")[0] for _, _, txt in why[g]})),
                    e4_junctions=len(e4), crossings=len(crossings), continuations=len(continuations),
                    curated_rooms=len(room_ok), rooms_with_an_editable_wall=sum(1 for x in room_ok
                                                                                if x["editable_walls"]),
                    max_room_area_err_vs_delivered_m2=max(
                        (x["area_err_vs_delivered_m2"] for x in room_ok
                         if x["area_err_vs_delivered_m2"] is not None), default=None),
                    corridors=len(corridors),
                    corridors_baseline_reproduced=sum(c["baseline_reproduced"] for c in corridors),
                    corridors_with_editable_wall=sum(bool(c["editable_walls"]) for c in corridors),
                    corridors_exercised_by_admitted_sweep=(
                        sum(bool(c["exercised_by_admitted_sweep"]) for c in corridors) if sw_trials else None),
                    corridors_exercised_by_admitted_sweep_incl_aperture_flagged=(
                        sum(bool(c["exercised_by_admitted_sweep_incl_aperture_flagged"])
                            for c in corridors) if sw_trials else None)),
        walls={g: dict(name=walls[g].Name, editable=g in ok, reasons=[txt for _, _, txt in why[g]],
                       partners_blocking=blocking_partners[g],
                       partners_with_far_reasons=sorted(x for x in joined[g]
                                                        if why[x] and x not in blocking_partners[g]),
                       e4_junction=g in e4_affected, e4_own_junction=g in e4_own,
                       e4_partner_junction=g in e4_partner_only,
                       e4_partners=sorted(p for p in joined[g] if p in e4_own)) for g in sorted(walls)},
        e4_junctions=e4, crossings=[dict(a=a, b=b, overlap_m2=round(ov, 4)) for a, b, ov in crossings],
        continuations=[dict(a=a, b=b) for a, b in continuations], rooms=room_ok, corridors=corridors)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
