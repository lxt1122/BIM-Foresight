"""Item-yield count on the RWTH DigitalHub model (offline, CPU only, no model call) -> AUDIT_OUT/rwth/rwth_yield.{json,md}.

  python supplementary/real_model_audit/mining/yield_rwth.py --smoke          # one known edit regenerates (the regeneration audit's check 2 wall)
  python supplementary/real_model_audit/mining/yield_rwth.py [--procs 8]      # full grid, then the analysis
  python supplementary/real_model_audit/mining/yield_rwth.py --analyze        # re-run only the analysis on the cached trials

Question: how many admissible single-wall-edit items with a status flip can RWTH supply, by hop class, under an
office rule set whose limits are set from the baseline (so the baseline passes) with a margin m in
{0.02, 0.05, 0.1, 0.2, 0.3}. Not a bank: counts and examples only.

Rule families (values from rules on the RWTH snapshot, rwth_base.results; limits here):
  door_width      >= min over doors - m                      (m)
  opening_fit     edge clearance >= min - m and lintel headroom >= min - m (m); instances with a negative edge
                  clearance at rest (the opening overlaps a joined wall's centre-line band) are out of scope
  corridor_width  walking-path bottleneck >= min - m          (m)
  room_area       >= min over rooms of the same type - m       (m2)
  window_ratio    occupied rooms with >= 1 exterior window: >= min x (1 - m)   (proportional margin)
  egress          the room has a route to an exit of its storey (1/0; no margin)
  route_distance  <= max over rooms + m (m); secondary reading: <= max over the room's storey + m
Edit grid and gates as TU Wien (mine / impact): every candidate wall x {0.10 ... 1.00} m x both signs;
admissible = rest regeneration reproduces the baseline, no trial error, geometry (joins land, bounded rooms change
by the expected area within 5 %, no other space changes, hosted elements move exactly, no regeneration error),
openings_clear, room_area_margin_ok. E2 / E4 / stacked-storey dedup are TU Wien data gates with no RWTH
counterpart (no layer priorities, no stacked identical storeys); see rwth_yield.md.
Item = admissible edit with exactly one flipping check (the Probe H item rule), classed by the hop class of that check
(mine.hop_of conventions; d>=3 also needs native_hops >= 3).
"""
from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import pickle
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
import rwth_base as RB  # noqa: E402
import impact as I  # noqa: E402
import mine as M  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402

MARGINS = (0.02, 0.05, 0.1, 0.2, 0.3)
HOPS = I.HOPS
FAMILIES = ("door_width", "opening_fit", "corridor_width", "room_area", "window_ratio", "egress", "route_distance")
UNIT = dict(M.UNIT)
TRIALS = RB.CACHE / "rwth_trials.pkl"
TRIALS_RELAXED = RB.CACHE / "rwth_trials_relaxed.pkl"
SMOKE_WALL = "3LJODRGPbDdfXHXShFLBq$"     # the regeneration audit's check 2 wall (Basiswand STB 200:2432834, B01), +0.20 m


# ----------------------------------------------------------------------------- limits and pass/fail
def scope_and_limits(base, m, route_scope="building"):
    """{check id: limit spec} for the instances in scope at margin m, and the out-of-scope instances with reasons"""
    res = base.res
    lim, out = {}, {}
    by = collections.defaultdict(list)
    for c, r in res.items():
        by[r["family"]].append((c, r))
    dw = [r["value"] for _, r in by["door_width"]]
    for c, _ in by["door_width"]:
        lim[c] = (">=", min(dw) - m)
    valid = [(c, r) for c, r in by["opening_fit"] if r["value"] >= -1e-3]
    for c, r in by["opening_fit"]:
        if r["value"] < -1e-3:
            out[c] = f"edge clearance {r['value']:.3f} < 0 at rest"
    ec, top = min(r["value"] for _, r in valid), min(r["top"] for _, r in valid)
    for c, _ in valid:
        lim[c] = ("fit", ec - m, top - m)
    cw = [r["value"] for _, r in by["corridor_width"]]
    for c, _ in by["corridor_width"]:
        lim[c] = (">=", min(cw) - m)
    types = collections.defaultdict(list)
    for c, r in by["room_area"]:
        types[r["rtype"]].append(r["value"])
    for c, r in by["room_area"]:
        lim[c] = (">=", min(types[r["rtype"]]) - m)
    wr = [r["value"] for _, r in by["window_ratio"] if r["value"] > 0]
    for c, r in by["window_ratio"]:
        if r["value"] > 0:
            lim[c] = (">=", min(wr) * (1 - m))
        else:
            out[c] = "no exterior window (ratio 0)"
    for c, r in by["egress"]:
        if r["value"] >= 1:
            lim[c] = (">=", 1.0)
        else:
            out[c] = "no route at rest"
    st = collections.defaultdict(list)
    for c, r in by["route_distance"]:
        st[base.keys[r["subject"]]["storey"]].append(r["value"])
    allv = [v for vs in st.values() for v in vs]
    for c, r in by["route_distance"]:
        mx = max(allv) if route_scope == "building" else max(st[base.keys[r["subject"]]["storey"]])
        lim[c] = ("<=", mx + m)
    return lim, out


def passes(spec, rec):
    if rec is None or rec.get("value") is None:
        return None
    if spec[0] == "fit":
        return rec["value"] >= spec[1] - 1e-9 and rec["top"] >= spec[2] - 1e-9
    return rec["value"] >= spec[1] - 1e-9 if spec[0] == ">=" else rec["value"] <= spec[1] + 1e-9


def slack(spec, rec):
    if spec[0] == "fit":
        return min(rec["value"] - spec[1], rec["top"] - spec[2])
    return rec["value"] - spec[1] if spec[0] == ">=" else spec[1] - rec["value"]


# ----------------------------------------------------------------------------- hops
def hop_of(base, wall, cid, rec):
    subj = rec["subject"]
    op = base.snap.openings.get(subj)
    if op is not None:
        host = base.snap.walls.get(op.host)
        return 1 if op.host == wall else 2 if host is not None and wall in host.joined else None
    spaces = (base.res.get(cid) or rec).get("spaces")
    if rec["family"] == "route_distance" and not spaces:
        return None
    return RT.circulation_hops(base.snap, dict(family=rec["family"], subject=subj, spaces=spaces), wall)


def hop_label(base, wall, cid, rec):
    h = hop_of(base, wall, cid, rec)
    cls = RT.hop_class(h)
    if cls is None:
        return "unreached", h, None
    nh = RT.native_hops(base.adj, wall, [rec["subject"].split("@")[0]])[0]
    if cls == "d>=3" and (nh or 0) < 3:
        return "d>=3 (native<3)", h, nh
    return cls, h, nh


# ----------------------------------------------------------------------------- impact (impact.impact, our records)
def impact(t):
    out = []
    for c in sorted(set(t["before"]) | set(t["after"])):
        b, a = t["before"].get(c), t["after"].get(c)
        if b is None or a is None or b["value"] is None or a["value"] is None:
            x = b or a
            if (b is None) != (a is None) or (b and a and (b["value"] is None) != (a["value"] is None)):
                out.append((c, x["family"], x["subject"], b and b["value"], a and a["value"], None,
                            "new" if b is None or b["value"] is None else "lost"))
            continue
        d = a["value"] - b["value"]
        if c.startswith("opening_fit:"):
            d2 = a["top"] - b["top"]
            if abs(d2) > abs(d):
                d = d2
        if abs(d) <= I.TOL[UNIT[a["family"]]] + 1e-12:
            continue
        out.append((c, a["family"], a["subject"], b["value"], a["value"], d, "up" if d > 0 else "down"))
    return out


# ----------------------------------------------------------------------------- names
def nm(base, g):
    if g in base.keys:
        return base.keys[g]["name"]
    el = None
    try:
        el = base.f.by_guid(g)
    except RuntimeError:
        pass
    return f"{el.is_a()[3:]} {el.Name}" if el is not None else g


def path_names(base, path):
    return " -> ".join(nm(base, g) for g in (path or []))


# ----------------------------------------------------------------------------- run
def smoke():
    t0 = time.time()
    RB.prepare()
    RB.init()
    r = RB.wall_trials(SMOKE_WALL, mags=(0.20,), signs=(1,))
    t = r["trials"][0] if r.get("trials") else None
    print(json.dumps(dict(wall=SMOKE_WALL, rest=r["rest"], geom=t and t["geom"], drops=t and t["drops"],
                          hysteresis=r.get("hysteresis"), seconds=round(time.time() - t0, 1)), ensure_ascii=False,
                     default=str))
    ok = r["rest"]["ok"] and t is not None and "error" not in t and t["geom"]["ok"] and not t["drops"]
    print("SMOKE", "PASS" if ok else "FAIL")
    return ok


def run(procs, through, relaxed=False):
    """relaxed: re-run only the walls the strict rest gate rejected on polygon deviation alone (no check value
    differs, no regeneration error) under the relaxed gate; every other wall keeps its strict result"""
    t0 = time.time()
    rec = RB.prepare()
    RB.init(through)
    base = RB.B
    walls, why = RB.candidate_walls(base)
    print(f"{len(walls)} candidate walls; base {time.time() - t0:.0f} s", flush=True)
    wdir = RB.CACHE / f"walls_{through}"                  # one pickle per wall: the run resumes after a stop
    rdir = RB.CACHE / f"walls_{through}_relaxed"
    wdir.mkdir(parents=True, exist_ok=True)
    rdir.mkdir(parents=True, exist_ok=True)
    fn = lambda d, g: d / (g.replace("$", "_D_") + ".pkl")  # noqa: E731
    res = {}
    for g in walls:
        if fn(wdir, g).exists():
            with open(fn(wdir, g), "rb") as fh:
                res[g] = pickle.load(fh)
    if relaxed:
        missing = [g for g in walls if g not in res]
        assert not missing, f"run the strict grid first ({len(missing)} walls missing)"
        rerun = [g for g, r in res.items() if "error" not in r and not r["rest"]["ok"] and not r["rest"]["regen_errors"]
                 and not r["rest"]["n_value_mismatch"]]
        for g in rerun:
            if fn(rdir, g).exists():
                with open(fn(rdir, g), "rb") as fh:
                    res[g] = pickle.load(fh)
        todo = [g for g in rerun if res[g]["rest"].get("gate") != "relaxed"]
        out_dir, out_pkl = rdir, TRIALS_RELAXED
    else:
        todo = [g for g in walls if g not in res]
        out_dir, out_pkl = wdir, TRIALS
    print(f"{len(walls) - len(todo)} walls cached, {len(todo)} to run", flush=True)
    if todo:
        with multiprocessing.Pool(procs, initializer=RB.init, initargs=(through, relaxed),
                                  maxtasksperchild=4) as pool:
            for i, r in enumerate(pool.imap_unordered(RB.run_wall, todo)):
                res[r["guid"]] = r
                if "error" not in r and not any("error" in t for t in r.get("trials", [])):
                    with open(fn(out_dir, r["guid"]), "wb") as fh:    # errored walls are rerun on the next start
                        pickle.dump(r, fh)
                print(f"  {i + 1}/{len(todo)} {r['guid']} rest_ok={r.get('rest', {}).get('ok')} "
                      f"trials={len(r.get('trials', []))} {r.get('seconds')} s", flush=True)
    with open(out_pkl, "wb") as fh:
        pickle.dump(dict(through=through, walls=walls, why=why, res=res, prepared=rec, relaxed=relaxed,
                         run_seconds=round(time.time() - t0),
                         wall_seconds_sum=round(sum(r.get("seconds") or 0 for r in res.values()))), fh)
    return analyze()


def analyze():
    out = compute(TRIALS)
    if TRIALS_RELAXED.exists():
        r = compute(TRIALS_RELAXED)
        out["relaxed_rest_gate"] = dict(
            walls_that_regenerate=r["engine"]["walls_that_regenerate"], admissible_edits=r["engine"]["admissible_edits"],
            rejected=r["engine"]["rejected"], yield_per_margin=r["yield_per_margin"],
            yield_per_margin_route_limit_per_storey=r["yield_per_margin_route_limit_per_storey"],
            impact_summary=r["impact_summary"], examples=r["examples"], run_seconds=r["engine"]["run_seconds"])
    RB.OUT.mkdir(parents=True, exist_ok=True)
    (RB.OUT / "rwth_yield.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n",
                                            encoding="utf-8")
    report(out)
    return out


def compute(path):
    t_an = time.time()
    with open(path, "rb") as fh:
        D = pickle.load(fh)
    RB.init(D["through"])
    base = RB.B
    walls, why, res, rec = D["walls"], D["why"], D["res"], D["prepared"]
    # ---------------------------------------------------------------- engine status
    rest_fail = {g: r for g, r in res.items() if "error" in r or not r["rest"]["ok"]}
    clip = {w.GlobalId for w in base.f.by_type("IfcWall") if RB.body_type(w) == "Clipping"}
    stage = collections.Counter()
    adm = []
    for g in walls:
        r = res[g]
        if g in rest_fail:
            stage["rest regeneration differs from the baseline"] += len(RB.MAGS) * len(RB.SIGNS)
            continue
        hyst = bool(r.get("hysteresis"))
        for t in r["trials"]:
            if "error" in t:
                stage["trial error"] += 1
            elif hyst:
                stage["not reversible (hysteresis)"] += 1
            elif not t["geom"]["ok"]:
                stage["geometry"] += 1
            elif t["drops"]:
                stage["openings_clear"] += 1
            else:
                t["impact"] = impact(t)
                if any(x[1] == "room_area" and x[5] is not None and not abs(x[5]) > base.area_err.get(x[2], 0)
                       for x in t["impact"]):
                    stage["room_area_margin_ok"] += 1
                    continue
                adm.append(t)
    n_trials = len(walls) * len(RB.MAGS) * len(RB.SIGNS)
    walls_regen = [g for g in walls if g not in rest_fail]
    geo_why = collections.Counter()
    for g in walls_regen:
        for t in res[g]["trials"]:
            if "error" not in t and not t["geom"]["ok"]:
                gm = t["geom"]
                for k, v in (("joins do not land", not gm["joins_land"]), ("bounded room off expected area",
                                                                            gm["rooms_bad"]),
                             ("other space changed", gm["others_changed"]), ("hosted element moved wrong",
                                                                             gm["hosted_bad"]),
                             ("regeneration error", gm["regen_errors"])):
                    if v:
                        geo_why[k] += 1
    engine = dict(
        model=rec["source"], sha256=rec["source_sha256"], axis_repointed=rec["axis_repointed"],
        joins_declared=rec["joins_declared"], joins_inferred_total=rec["joins_inferred"],
        joins_added=rec["added"], joins_not_added=rec["joins_not_added"],
        walls_total=len(base.f.by_type("IfcWall")), clipping_walls=len(clip),
        candidate_rule_rejections=dict(collections.Counter(why.values())), candidate_walls=len(walls),
        walls_that_regenerate=len(walls_regen),
        rest_failures=[dict(wall=g, name=nm(base, g), error=r.get("error"),
                            **({k: r["rest"][k] for k in ("regen_errors", "poly_dev", "n_value_mismatch",
                                                          "value_mismatch", "body", "partner_bodies")}
                               if "rest" in r else {})) for g, r in rest_fail.items()],
        clipping_candidates=dict(candidates=len([g for g in walls if g in clip]),
                                 regenerate=len([g for g in walls_regen if g in clip])),
        walls_with_hysteresis=[g for g in walls_regen if res[g].get("hysteresis")],
        edits=n_trials, admissible_edits=len(adm), rejected=dict(stage), geometry_failure_reasons=dict(geo_why),
        exterior_walls=dict(base.ext_by), exits={st: [dict(door=e["guid"], kind=base.exit_kind[e["guid"]])
                                                      for e in es] for st, es in base.exits.items()},
        route_through=D["through"], run_seconds=D.get("run_seconds"), wall_seconds_sum=round(sum(r.get("seconds") or 0 for r in res.values())))
    # ---------------------------------------------------------------- baseline
    baseline = {}
    lim_by_m = {m: scope_and_limits(base, m) for m in MARGINS}
    lim_st_by_m = {m: scope_and_limits(base, m, "storey") for m in MARGINS}
    for fam in FAMILIES:
        rs = {c: r for c, r in base.res.items() if r["family"] == fam}
        lim0, out0 = lim_by_m[MARGINS[0]]
        sc = {c: r for c, r in rs.items() if c in lim0}
        vals = [r["value"] for r in sc.values()]
        row = dict(instances=len(rs), in_scope=len(sc), out_of_scope={nm(base, rs[c]["subject"]): why_
                                                                      for c, why_ in out0.items() if c in rs},
                   min=round(min(vals), 4) if vals else None, max=round(max(vals), 4) if vals else None,
                   unit="ratio (proportional margin)" if fam == "window_ratio" else UNIT[fam], per_margin={})
        if fam == "room_area":
            ty = collections.defaultdict(list)
            for r in sc.values():
                ty[r["rtype"]].append(r["value"])
            row["by_type"] = {t: dict(n=len(v), min=round(min(v), 3), max=round(max(v), 3)) for t, v in ty.items()}
        if fam == "opening_fit":
            row["lintel_headroom_min"] = round(min(r["top"] for r in sc.values()), 4)
        if fam == "route_distance":
            st = collections.defaultdict(list)
            for r in sc.values():
                st[base.keys[r["subject"]]["storey"]].append(r["value"])
            row["max_by_storey"] = {s: round(max(v), 3) for s, v in st.items()}
            row["spaces_per_route"] = dict(sorted(collections.Counter(len(r["spaces"]) for r in sc.values()).items()))
            row["routes_with_3plus_spaces"] = {nm(base, r["subject"]): " -> ".join(nm(base, s) for s in r["spaces"])
                                               for r in sc.values() if len(r["spaces"]) >= 3}
        for m in MARGINS:
            lim, _ = lim_by_m[m]
            if fam == "egress":
                row["per_margin"][str(m)] = dict(limit=1)
                continue
            sl = [slack(lim[c], r) for c, r in sc.items()]
            bind = m * min(vals) if fam == "window_ratio" else m        # slack of the binding instance
            wide = {"m": 0.30, "m2": 0.50, "ratio": 0.01}[UNIT[fam]]    # thresholds.NEAR windows
            if fam == "room_area":
                limit = {t: round(v["min"] - m, 3) for t, v in row["by_type"].items()}
            else:
                spec = lim[next(iter(sc))]
                limit = [round(spec[1], 4), round(spec[2], 4)] if spec[0] == "fit" else round(spec[1], 4)
            row["per_margin"][str(m)] = dict(limit=limit, at_binding=sum(s <= bind + 1e-9 for s in sl),
                                             within_2m=sum(s <= 2 * bind + 1e-9 for s in sl),
                                             within_binding_plus_wide=sum(s <= bind + wide + 1e-9 for s in sl))
        baseline[fam] = row
    # ---------------------------------------------------------------- impact (margin-free)
    hop_cache = {}

    def hl(wall, cid, rec_):
        k = (wall, cid)
        if k not in hop_cache:
            hop_cache[k] = hop_label(base, wall, cid, rec_)
        return hop_cache[k]

    fam_ct, hop_ct, fam_hop = collections.Counter(), collections.Counter(), collections.Counter()
    sizes = []
    with_hop = collections.Counter()
    for t in adm:
        hs = set()
        for x in t["impact"]:
            ref = t["before"].get(x[0]) or t["after"].get(x[0])
            lab = hl(t["guid"], x[0], ref)[0]
            fam_ct[x[1]] += 1
            hop_ct[lab] += 1
            fam_hop[(x[1], lab)] += 1
            hs.add(lab)
        for h in hs:
            with_hop[h] += 1
        sizes.append(len(t["impact"]))
    impact_summary = dict(
        ruleset="rwth_office (values; margin-free)", candidates=n_trials, trials=n_trials, admitted_edits=len(adm),
        rejected=dict(stage), changed_checks_per_family=dict(fam_ct.most_common()),
        changed_checks_per_hop={h: hop_ct.get(h, 0) for h in HOPS},
        changed_checks_family_x_hop={f"{f} | {h}": n for (f, h), n in sorted(fam_hop.items())},
        impact_size=dict(min=min(sizes, default=0), median=statistics.median(sizes) if sizes else 0,
                         mean=round(statistics.mean(sizes), 2) if sizes else 0, max=max(sizes, default=0),
                         histogram=dict(sorted(collections.Counter(sizes).items()))),
        edits_with_a_change_at={h: with_hop.get(h, 0) for h in HOPS},
        tolerances=dict(length_m=I.TOL["m"], area_m2=I.TOL["m2"], ratio=I.TOL["ratio"]))
    # ---------------------------------------------------------------- yield per margin
    def yield_at(lims):
        lim, _ = lims
        flipped, items = [], []
        for t in adm:
            fl = []
            for c, spec in lim.items():
                b, a = t["before"].get(c), t["after"].get(c)
                if b is None and a is None:
                    continue
                pb, pa = passes(spec, b), passes(spec, a)
                if pb is None or pa is None or pb == pa:
                    continue
                ref = b or a
                lab, h, nh = hl(t["guid"], c, ref)
                fl.append(dict(check=c, family=ref["family"], subject=ref["subject"], before=b["value"],
                               after=a["value"], direction="pass->fail" if pb else "fail->pass",
                               flip_margin=round(abs(slack(spec, a)), 6),
                               min_flip_ok=abs(slack(spec, a)) >= M.MIN_FLIP[UNIT[ref["family"]]] - 1e-9,
                               hop=lab, circulation_hops=h, native_hops=nh))
            t_ = dict(t=t, flips=fl)
            if fl:
                flipped.append(t_)
            if len(fl) == 1:
                items.append(t_)
        ctrl = [t for t in adm if t["impact"] and not any(x["t"] is t for x in flipped)]
        by_hop = collections.Counter(x["flips"][0]["hop"] for x in items)
        by_hop_ok = collections.Counter(x["flips"][0]["hop"] for x in items if x["flips"][0]["min_flip_ok"])
        by_fam = collections.Counter(f"{x['flips'][0]['family']} | {x['flips'][0]['hop']}" for x in items)
        return dict(
            admissible_edits=len(adm), edits_with_flip=len(flipped),
            flips_per_edit=dict(sorted(collections.Counter(len(x["flips"]) for x in flipped).items())),
            items_exactly_one_flip=len(items), items_by_hop={h: by_hop.get(h, 0) for h in HOPS},
            items_by_hop_min_flip_margin={h: by_hop_ok.get(h, 0) for h in HOPS},
            items_by_family_x_hop=dict(sorted(by_fam.items())),
            distinct_flipping_subjects_items=len({x["flips"][0]["subject"] for x in items}),
            distinct_flipping_subjects_any=len({f["subject"] for x in flipped for f in x["flips"]}),
            distinct_item_subjects_by_hop={h: len({x["flips"][0]["subject"] for x in items
                                                   if x["flips"][0]["hop"] == h}) for h in HOPS},
            item_walls_by_hop={h: len({x["t"]["guid"] for x in items if x["flips"][0]["hop"] == h}) for h in HOPS},
            controls_value_change_no_flip=len(ctrl),
            all_flips_by_family_x_hop=dict(sorted(collections.Counter(f"{f['family']} | {f['hop']}" for x in flipped
                                                                      for f in x["flips"]).items())),
            directions=dict(collections.Counter(f["direction"] for x in flipped for f in x["flips"]))), items
    yields, yields_st, items_by_m = {}, {}, {}
    for m in MARGINS:
        yields[str(m)], items_by_m[m] = yield_at(lim_by_m[m])
        yields_st[str(m)], _ = yield_at(lim_st_by_m[m])
    # ---------------------------------------------------------------- examples: three (hop, family) cells, deepest first
    examples = []
    cells = (("d>=3", None), ("d=2", "route_distance"), ("d<=1", "room_area"), ("d=2", "opening_fit"),
             ("d<=1", "corridor_width"), ("d=2", None), ("d<=1", None))
    for h, fam_ in cells:
        if len(examples) >= 3:
            break
        got = None
        for m in MARGINS:
            cands = [x for x in items_by_m[m] if x["flips"][0]["hop"] == h and (fam_ is None or x["flips"][0]["family"]
                                                                                  == fam_)
                     and not any(e_["check"] == x["flips"][0]["check"] for e_ in examples)]
            cands.sort(key=lambda x: (not x["flips"][0]["min_flip_ok"], x["t"]["magnitude"], x["t"]["guid"]))
            if cands:
                got = (m, cands[0])
                break
        if got is None:
            continue
        m, x = got
        t, fl = x["t"], x["flips"][0]
        lim = lim_by_m[m][0][fl["check"]]
        base_path = (base.res.get(fl["check"]) or {}).get("path")
        examples.append(dict(
            hop=h, margin=m, wall=t["guid"], wall_name=nm(base, t["guid"]), storey=base.snap.walls[t["guid"]].storey,
            edit=f"{t['delta']:+.2f} m along the wall normal (dx, dy = {t['dxdy']})", check=fl["check"],
            subject=nm(base, fl["subject"]), family=fl["family"], before=round(fl["before"], 4),
            after=round(fl["after"], 4), limit=[round(v, 4) for v in lim[1:]] if lim[0] == "fit" else round(lim[1], 4),
            direction=fl["direction"], flip_margin=fl["flip_margin"], circulation_hops=fl["circulation_hops"],
            native_hops=fl["native_hops"], route_at_rest=path_names(base, base_path) if base_path else None,
            route_after=path_names(base, t["paths"].get(fl["check"])) if t["paths"].get(fl["check"]) else None,
            other_value_changes=[f"{x_[1]} {nm(base, x_[2])}: {x_[3]:.4f} -> {x_[4]:.4f}" for x_ in t["impact"]
                                 if x_[0] != fl["check"] and x_[5] is not None][:8]))
    out = dict(engine=engine, baseline=baseline, yield_per_margin=yields, yield_per_margin_route_limit_per_storey=
               yields_st, impact_summary=impact_summary, examples=examples,
               analysis_seconds=round(time.time() - t_an))
    return out


# ----------------------------------------------------------------------------- report
def report(o):
    e, b, y, ys, im, ex = (o["engine"], o["baseline"], o["yield_per_margin"],
                           o["yield_per_margin_route_limit_per_storey"], o["impact_summary"], o["examples"])
    L = ["# RWTH DigitalHub: item yield under an office rule set with building-specific limits", "",
         "Generated by `yield_rwth.py` from `out/rwth_yield.json` (offline, CPU only, no model call). Counts and "
         "examples only; no items were packaged.", ""]
    rx_ = o.get("relaxed_rest_gate")
    L += ["## Answer", "",
          "Items (admissible single-wall edits with exactly one flipping check), d<=1 / d=2 / d>=3, route limit = "
          "building max + m: " + "; ".join(f"m={m}: {y[str(m)]['items_by_hop']['d<=1']} / {y[str(m)]['items_by_hop']['d=2']}"
                                          f" / {y[str(m)]['items_by_hop']['d>=3']}" for m in MARGINS)
          + (" (strict rest gate). Relaxed rest gate: " + "; ".join(
              f"m={m}: {rx_['yield_per_margin'][str(m)]['items_by_hop']['d<=1']} / "
              f"{rx_['yield_per_margin'][str(m)]['items_by_hop']['d=2']} / "
              f"{rx_['yield_per_margin'][str(m)]['items_by_hop']['d>=3']}" for m in MARGINS) if rx_ else "") + ".",
          "",
          f"- **d>=3 is zero at every margin and under both gates, and no value of any check changes at d>=3**: every "
          f"room opens straight onto circulation, so every route is room -> circulation -> exit "
          f"(spaces per route: {b['route_distance']['spaces_per_route']}). The deepest reach is d=2 (route_distance "
          "through the merged corridor/lounge space, and opening_fit of doors in a wall joined to the moved one).",
          "- d<=1 items are mostly room_area (same-type offices at 36.7-37.7 m2 against a per-type limit) plus "
          "corridor_width; d=2 items are opening_fit (most) and route_distance (about 10, on the EG room at or near "
          "the building maximum, VR/AR LAB at 28.55 m; 20-30 with a per-storey route limit, §3b).",
          "- Items repeat subjects: the distinct flipping subjects among items are far fewer than the item count "
          "(see the 'distinct item subjects' column), and many edits flip 2-7 checks at once under limits this tight.",
          ""]
    # 1 engine
    rj = e["rejected"]
    L += ["## 1. Engine status", "",
          f"- Model `{e['model']}` (sha256 `{e['sha256'][:12]}...`, as in `models.json`), opened read-only; "
          "the repairs below are written to a cache copy outside the repo.",
          f"- Axis re-pointed to Plan/Axis/GRAPH_VIEW on {e['axis_repointed']} walls.",
          f"- Joins: {e['joins_declared']} declared. Join inference (`prepare.infer_joins`, calibrated on this model) "
          f"proposes {e['joins_inferred_total']} joins; {e['joins_not_added'].get('declared', 0)} are already declared, "
          f"{e['joins_not_added'].get('end of A already joined (declared join kept)', 0)} would replace a declared "
          f"join and are not written, and **{len(e['joins_added'])} undeclared abutments are added**:"]
    for j in e["joins_added"]:
        L.append(f"  - {j['relating_name']} {j['relating_type']} -> {j['related_name']} {j['related_type']}"
                 + (f" ({j['note']})" if j["note"] else ""))
    L += [f"- Walls: {e['walls_total']} IfcWall. Candidate rule (interior, layer set + axis, cut section on exactly "
          "one storey, >= 1 path partner, every partner with a layer set, bounds >= 1 rule-universe space): "
          f"**{e['candidate_walls']} candidates**. Not candidates: "
          + ", ".join(f"{k} {v}" for k, v in sorted(e["candidate_rule_rejections"].items(), key=lambda x: -x[1]))
          + ".",
          f"- **Walls that regenerate: {e['walls_that_regenerate']} / {e['candidate_walls']}** (regenerating the wall "
          "and its partners at rest reproduces every space polygon on the affected storeys within 0.001 m2 and every "
          "check value within 0.001). "
          f"Clipping walls ({e['clipping_walls']} in the model): {e['clipping_candidates']['candidates']} are "
          f"candidates, {e['clipping_candidates']['regenerate']} of them regenerate (their clipping is above the "
          "cut height; regeneration drops it, which the plan-level checks cannot see)."]
    if e["rest_failures"]:
        L.append("- Rest-regeneration failures:")
        for r in e["rest_failures"]:
            L.append(f"  - {r['name']}: " + (r.get("error") or
                                            f"polygon area deviation {r['poly_dev']} m2, {r['n_value_mismatch']} "
                                            f"check value(s) differ ({', '.join(r['value_mismatch'][:4])}); body "
                                            f"{r['body']}, partner bodies {r['partner_bodies']}"))
    L += [f"- Edits: {e['edits']} (walls x {len(RB.MAGS)} magnitudes {RB.MAGS[0]}-{RB.MAGS[-1]} m x 2 signs). "
          f"**Admissible: {e['admissible_edits']}**. Rejected: " + ", ".join(f"{k} {v}" for k, v in rj.items())
          + ". Geometry failures by reason (an edit can have several): "
          + ", ".join(f"{k} {v}" for k, v in e["geometry_failure_reasons"].items()) + ".",
          f"- Every wall's 20 edits are applied as absolute moves from the rest state and the wall is moved back at "
          f"the end; walls whose checks do not return to the rest values: {len(e['walls_with_hysteresis'])}.",
          "- Not applied (TU Wien data gates without an RWTH counterpart): E4 (layer priorities; none are set in this "
          "model), E2 (ambiguous inferred joins; the two added joins are physical abutments at distance 0.000 m), and "
          "the stacked-storey dedup (EG and OG plans differ).",
          f"- Exterior: `IsExternal` is True on all walls, so exterior is geometric: "
          + ", ".join(f"{v} walls {k}" for k, v in e["exterior_walls"].items())
          + " (the facade has an outer cladding leaf, so the window walls behind it do not touch the outline; the "
          "glazed entrance is an IfcCurtainWall whose two doors get a synthetic host). Exits: "
          + "; ".join(f"{st}: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x['kind'] for x in xs).items())
                      for st, xs in e["exits"].items()) + ".", ""]
    # 2 baseline
    L += ["## 2. Rule set and baseline", "",
          "Office rule set, our limits (not code): each limit is set from the baseline so that the baseline passes, "
          "with margin m. Lengths in m, areas in m2, the window ratio with a proportional margin (limit = min x "
          "(1 - m)). Route distance = geodesic from the room centroid through its door and then through circulation "
          "only (rules R7 with route_through = 'circulation') to the nearest stair door or exterior door of its "
          "storey; the 383 m2 entrance/corridor/lounge space and its 363 m2 upper-storey part are circulation. "
          "Egress = the room has such a route (1/0, no margin).", "",
          "Excluded from the room-type rules: WCs (cubicle partitions cut the space), lift shafts, the plant room "
          "merged with four shafts, and the placeholder spaces Space_13/18/40/45 (0.7-1.0 m2) and Space_59/60 (roof "
          "level, no closed face). Room types: office (Gruppenbüro), conference, seminar, open workspace, kitchen, "
          "cafeteria, lab, event room (occupied; window rule), technical and storage (basement; area, egress and route "
          "only).", "",
          "| family | instances (in scope) | min | max | limit at m = 0.02 / 0.05 / 0.1 / 0.2 / 0.3 | binding (slack "
          "<= m) | slack <= 2m | slack <= m + near window |", "|---|---|---|---|---|---|---|---|"]
    for fam in FAMILIES:
        r = b[fam]
        pm = r["per_margin"]
        if fam == "room_area":
            lims = "per type: min - m"
        elif fam == "egress":
            lims = "1 (reachable)"
        else:
            lims = " / ".join(str(pm[str(m)]["limit"]) for m in MARGINS)
        cnt = lambda k: " / ".join(str(pm[str(m)].get(k)) for m in MARGINS) if fam != "egress" else "-"  # noqa
        L.append(f"| {fam} | {r['instances']} ({r['in_scope']}) | {r['min']} | {r['max']} | {lims} | "
                 f"{cnt('at_binding')} | {cnt('within_2m')} | {cnt('within_binding_plus_wide')} |")
    L += ["", "Near window = 0.30 m / 0.50 m2 / 0.01 (thresholds.NEAR). Out of scope at rest:"]
    for fam in FAMILIES:
        if b[fam]["out_of_scope"]:
            L.append(f"- {fam}: " + "; ".join(f"{k} ({v})" for k, v in b[fam]["out_of_scope"].items()))
    L.append(f"- room_area by type: " + "; ".join(f"{t} n={v['n']} min {v['min']}" for t, v in
                                                b["room_area"]["by_type"].items()))
    L.append(f"- route_distance max by storey: {b['route_distance']['max_by_storey']}; the building limit is set by "
             "the farthest room, so only rooms near it can flip (the per-storey reading is in §3b).")
    L.append(f"- route_distance spaces per route (room included): {b['route_distance']['spaces_per_route']}; routes "
             f"through >= 3 spaces: " + ("; ".join(f"{k}: {v}" for k, v in
                                                  b["route_distance"]["routes_with_3plus_spaces"].items()) or "none")
             + ". A route flip can only reach d>=3 through a route of >= 3 spaces.")
    L.append(f"- opening_fit: lintel headroom min {b['opening_fit']['lintel_headroom_min']} m; a wall move never "
             "changes it.")
    L.append("")
    # 3 yield
    def ytable(yy, title):
        out_ = [title, "", "| m | admissible edits | edits with >= 1 flip | items (exactly 1 flip): d<=1 / d=2 / d>=3 "
                "| items with flip margin >= min (0.01 m, 0.05 m2, 0.005) d<=1 / d=2 / d>=3 | d>=3 dropped (native < 3) "
                "/ unreached | distinct item subjects (d<=1 / d=2 / d>=3) | item walls (d<=1 / d=2 / d>=3) | distinct "
                "flipping subjects (any edit) | controls (value change, no flip) |", "|---|---|---|---|---|---|---|---|"
                "---|---|"]
        for m in MARGINS:
            r = yy[str(m)]
            h, hk, ds, iw = r["items_by_hop"], r["items_by_hop_min_flip_margin"], r["distinct_item_subjects_by_hop"], \
                r["item_walls_by_hop"]
            out_.append(f"| {m} | {r['admissible_edits']} | {r['edits_with_flip']} | **{h['d<=1']} / {h['d=2']} / "
                        f"{h['d>=3']}** | {hk['d<=1']} / {hk['d=2']} / {hk['d>=3']} | {h['d>=3 (native<3)']} / "
                        f"{h['unreached']} | {ds['d<=1']} / {ds['d=2']} / {ds['d>=3']} | {iw['d<=1']} / {iw['d=2']} / "
                        f"{iw['d>=3']} | {r['distinct_flipping_subjects_any']} | {r['controls_value_change_no_flip']} |")
        out_.append("")
        out_.append("Items by family x hop class: " + "; ".join(
            f"m={m}: " + (", ".join(f"{k} {v}" for k, v in yy[str(m)]["items_by_family_x_hop"].items()) or "none")
            for m in MARGINS))
        out_.append("")
        out_.append("All flips (every flipped edit) by family x hop class: " + "; ".join(
            f"m={m}: " + ", ".join(f"{k} {v}" for k, v in yy[str(m)]["all_flips_by_family_x_hop"].items())
            for m in MARGINS))
        out_.append("")
        out_.append("Flips per edit (edits with a flip): " + "; ".join(
            f"m={m}: {yy[str(m)]['flips_per_edit']}" for m in MARGINS) + ". Directions: " + "; ".join(
            f"m={m}: {yy[str(m)]['directions']}" for m in MARGINS))
        out_.append("")
        return out_
    L += ytable(y, "## 3. Yield per margin (route limit = building max + m)")
    L += ytable(ys, "### 3b. Same, route limit = max of the room's storey + m (secondary reading)")
    rx = o.get("relaxed_rest_gate")
    if rx:
        L += ["### 3c. Relaxed rest gate (check values must reproduce; polygon areas may deviate)", "",
              "The strict rest gate (§1) also rejects walls whose rest regeneration shifts some space polygon by "
              "0.01-0.09 m2 (a different corner at a join) while every check value stays within 0.001. Re-running "
              "those walls under the relaxed gate gives: walls that regenerate "
              f"**{rx['walls_that_regenerate']}**, admissible edits **{rx['admissible_edits']}** (rejected: "
              + ", ".join(f"{k} {v}" for k, v in rx["rejected"].items()) + ").", ""]
        L += ytable(rx["yield_per_margin"], "Route limit = building max + m:")
        L += ytable(rx["yield_per_margin_route_limit_per_storey"], "Route limit = storey max + m:")
        im_ = rx["impact_summary"]
        L += ["Value changes (relaxed gate) by hop: " + ", ".join(f"{h} {im_['changed_checks_per_hop'][h]}" for h in HOPS)
              + "; by family x hop: " + ", ".join(f"{k} {v}" for k, v in im_["changed_checks_family_x_hop"].items()), ""]
    # 4 impact
    L += ["## 4. Value changes by family x hop class (impact format, margin-free)", "",
          f"- admissible edits: {im['admitted_edits']}; impact-set size per edit: min {im['impact_size']['min']}, "
          f"median {im['impact_size']['median']}, mean {im['impact_size']['mean']}, max {im['impact_size']['max']}; "
          f"histogram {im['impact_size']['histogram']}",
          f"- edits with at least one change at d<=1: {im['edits_with_a_change_at']['d<=1']}; d=2: "
          f"{im['edits_with_a_change_at']['d=2']}; d>=3 (native >= 3): {im['edits_with_a_change_at']['d>=3']}",
          f"- changed = value moves by > {im['tolerances']['length_m']} m / {im['tolerances']['area_m2']} m2 / "
          f"{im['tolerances']['ratio']}, or the check appears or disappears (TU Wien impact tolerances)", "",
          "| family | " + " | ".join(HOPS) + " | total |", "|---|" + "---|" * (len(HOPS) + 1)]
    for fm in sorted(im["changed_checks_per_family"], key=lambda x: -im["changed_checks_per_family"][x]):
        row = [im["changed_checks_family_x_hop"].get(f"{fm} | {h}", 0) for h in HOPS]
        L.append(f"| {fm} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
    L.append("| all | " + " | ".join(str(im["changed_checks_per_hop"][h]) for h in HOPS)
             + f" | {sum(im['changed_checks_per_hop'].values())} |")
    L.append("")
    try:
        tw = json.loads((C.OUT / "impact_B.json").read_text(encoding="utf-8"))["summary"]
        L += ["TU Wien for comparison (`impact_B.json`, rule set B): admissible edits "
              f"{tw['admitted_edits']}, changed checks by hop " + ", ".join(f"{h} {tw['changed_checks_per_hop'][h]}"
                                                                           for h in HOPS)
              + "; edits with a change at d=2 " + str(tw["edits_with_a_change_at"]["d=2"]) + ", at d>=3 "
              + str(tw["edits_with_a_change_at"]["d>=3"]) + ".", ""]
    except (OSError, KeyError, ValueError):
        pass
    # 5 examples
    L += ["## 5. Examples (three items, deepest hop class first, one per family; smallest margin that has one, "
          "smallest magnitude)", ""]
    for x in ex:
        L.append(f"- **{x['hop']}** (m = {x['margin']}): wall `{x['wall']}` {x['wall_name']} ({x['storey']}), "
                 f"{x['edit']}. Flip: `{x['check']}` {x['family']} of {x['subject']}: {x['before']} -> {x['after']} "
                 f"against limit {x['limit']} ({x['direction']}, flip margin {x['flip_margin']}); circulation hops "
                 f"{x['circulation_hops']}, native hops {x['native_hops']}.")
        if x["route_at_rest"]:
            L.append(f"  - route at rest: {x['route_at_rest']}")
        if x["route_after"] and x["route_after"] != x["route_at_rest"]:
            L.append(f"  - route after: {x['route_after']}")
        if x["other_value_changes"]:
            L.append("  - other value changes (no flip): " + "; ".join(x["other_value_changes"]))
    if not ex:
        L.append("- none")
    L += ["", "## 6. Wall-clock time", "",
          f"- Strict grid: {len(RB.MAGS) * 2} edits x {e['candidate_walls']} walls; per-wall worker time summed over "
          f"walls {e['wall_seconds_sum']} s (one process). The run was stopped once for a machine-wide memory shortage "
          "and resumed from the per-wall cache: 53 walls in about 9 min on 3 processes, then 38 walls in about 7 min "
          f"on 4 processes (the resumed segment's script time: {e['run_seconds']} s)."
          + (f" Relaxed-gate re-run: {o['relaxed_rest_gate']['run_seconds']} s on 4 processes." if o.get(
              "relaxed_rest_gate") else "")
          + f" Analysis {o['analysis_seconds']} s. Smoke check (`--smoke`): about 12 s.", ""]
    (RB.OUT / "rwth_yield.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--through", choices=("circulation", "any"), default="circulation")
    ap.add_argument("--relaxed", action="store_true", help="re-run the walls rejected by the strict rest gate on "
                    "polygon deviation alone, under the relaxed gate (needs the strict grid)")
    a = ap.parse_args()
    if a.smoke:
        sys.exit(0 if smoke() else 1)
    analyze() if a.analyze else run(a.procs, a.through, a.relaxed)
