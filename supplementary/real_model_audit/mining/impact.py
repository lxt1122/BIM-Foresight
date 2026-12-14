"""Impact analysis on TU Wien (analysis only; no candidates): which check instances change VALUE, and in which
direction, under each admissible wall edit -> AUDIT_OUT/tuwien/impact_<ruleset>.{json,md}.

  python supplementary/real_model_audit/mining/impact.py --ruleset B [--procs 16]

Edits: every candidate wall (73 editable + 10 E2-only) x magnitude {0.10 ... 1.00} m x sign (the full grid of
mine.py, which contains every screened trial of the mining and rule-set dry runs). Admissible = passes:
  geometry (check 2: joins land, bounded rooms change by the expected area, no other space changes, hosted elements
  move exactly, no regeneration error); openings_clear (no aperture drop > 2 mm); room_area_margin_ok (every changed
  room_area check changes by more than the room's prepared-vs-delivered area error); stacked-storey dedup (EG / OG1 /
  DG1 copies of the same edit, i.e. same plan position of the wall's centre-line midpoint on a 0.25 m grid and the
  same world displacement, keep the first copy in scan order that passes everything); E4 (the impact set, check +
  direction, is identical under every layer-priority map) and E2 (identical under every alternative of the ambiguous
  join ends near the wall, <= 16 combinations). Purity and flips are ignored.
Impact set of an edit: the checks of the edited storey whose value changes by more than 0.01 m (lengths), 0.05 m2
(areas), 0.005 (ratios) or any amount (counts), plus checks that appear or disappear. Direction: the value goes up
or down, and toward or away from the threshold. Each change gets circulation_hops (mine.hop_of: the subject space
bounded by the wall = 1; routes: 1 + the index of the first route space the wall bounds; openings: host = 1, a wall
joined to the host = 2); d>=3 also needs native_hops >= 3 (else 'd>=3 (native<3)'); no reach = 'unreached'.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import multiprocessing
import pickle
import statistics
import tempfile
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402,F401
from bimforesight.benchmark.twp import geom as G  # noqa: E402
import mine as M  # noqa: E402
from bimforesight.benchmark.twp import rules as RT  # noqa: E402
import validate as V  # noqa: E402

TOL = dict(m=0.01, m2=0.05, ratio=0.005, count=0.0)
HOPS = ("d<=1", "d=2", "d>=3", "d>=3 (native<3)", "unreached")


def impact(t):
    """[(check, family, subject, before, after, delta, 'up'/'down'/'new'/'lost', 'toward'/'away'/'')]"""
    out = []
    for c in sorted(set(t["before"]) | set(t["after"])):
        b, a = t["before"].get(c), t["after"].get(c)
        if b is None or a is None or b["value"] is None or a["value"] is None:
            if (b is None) != (a is None) or (b and a and (b["value"] is None) != (a["value"] is None)):
                x = b or a
                out.append((c, x["family"], x["subject"], b and b["value"], a and a["value"], None,
                            "new" if b is None or b["value"] is None else "lost", ""))
            continue
        d = a["value"] - b["value"]
        if abs(d) <= TOL[M.UNIT[a["family"]]] + 1e-12:
            continue
        s0, s1 = M.slack(b), M.slack(a)
        side = "crossed" if (s0 >= 0) != (s1 >= 0) else "toward" if abs(s1) < abs(s0) else "away"
        out.append((c, a["family"], a["subject"], b["value"], a["value"], d, "up" if d > 0 else "down", side))
    return out


def signature(t):
    return sorted((x[0], x[6]) for x in impact(t))


def run_trial(args):
    r = M.run_trial(args)
    if "error" not in r:
        r["impact"] = impact(r)
    return r


def run_variant(args):
    guid, delta, variants, pmap = args
    try:
        t = M.trial(guid, delta, variants, pmap)
        return dict(sig=signature(t), errors=t["geom"]["regen_errors"])
    except Exception as ex:                                 # noqa: BLE001
        return dict(sig=None, errors=[f"{type(ex).__name__}: {ex}"[:300]])


def area_ok(base, t):
    for c, fam, subj, b, a, d, *_ in t["impact"]:
        if fam == "room_area" and d is not None:
            err = base.area_err.get(subj)
            if err is None or not abs(d) > err:
                return False
    return True


def plan_key(base, t):
    w = base.snap.walls[t["guid"]]
    mid = (np.asarray(w.start) + np.asarray(w.end)) / 2
    grp = "stacked" if w.storey in ("EG", "OG1", "DG1") else w.storey
    return (grp, round(mid[0] * 4) / 4, round(mid[1] * 4) / 4, round(t["dxdy"][0], 2), round(t["dxdy"][1], 2))


def gate4(pool, base, t):
    if not base.elig["walls"].get(t["guid"], {}).get("e4_junction"):
        return True, "no E4 junction"
    maps = [m for m in M.E.E4_PRIORITY_MAPS if M.E.E4_PRIORITY_MAPS[m] is not None]
    sig = signature(t)
    outs = pool.map(run_variant, [(t["guid"], t["delta"], (), m) for m in maps])
    bad = [m for m, o in zip(maps, outs) if o["sig"] != sig or o["errors"]]
    return not bad, ("E4 identical" if not bad else f"E4 impact differs under {bad}")


def gate5(pool, base, t):
    ends = M.ambiguous_ends(base, t["guid"])
    if not ends:
        return True, "no ambiguous end"
    combos = [c for c in itertools.product(*[(None, "alt", "none") for _ in ends]) if any(c)]
    if len(combos) + 1 > M.E2_CAP:
        return False, f"E2 {len(combos) + 1} combinations > {M.E2_CAP}"
    sig = signature(t)
    outs = pool.map(run_variant, [(t["guid"], t["delta"], tuple((d, o) for d, o in zip(ends, c) if o), None)
                                  for c in combos])
    bad = [o for o in outs if o["sig"] != sig or o["errors"]]
    return not bad, (f"E2 {len(combos) + 1} variants identical" if not bad else
                     f"E2 impact differs in {len(bad)} of {len(combos)} alternatives")


def hop_label(base, t, x):
    c, fam, subj = x[0], x[1], x[2]
    ref = t["before"].get(c) or t["after"].get(c)
    h = M.hop_of(base, t["guid"], c, ref)
    cls = RT.hop_class(h)
    if cls is None:
        return "unreached", h, None
    nh = RT.native_hops(base.adj, t["guid"], [subj])[0]
    if cls == "d>=3" and (nh or 0) < 3:
        return "d>=3 (native<3)", h, nh
    return cls, h, nh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruleset", choices=sorted(RT.RULESETS), default="B")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--walls", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    M._init(args.ruleset)
    base = M.B
    walls = sorted(g for g in base.cand if g in base.snap.walls)[:args.walls or None]
    # workers are replaced every 10 tasks: each trial opens a fresh IFC copy and IfcOpenShell keeps the memory
    pool = multiprocessing.Pool(args.procs, initializer=M._init, initargs=(args.ruleset,), maxtasksperchild=10)
    jobs = [(g, s * m) for g in walls for m in M.MAGS for s in M.SIGNS]
    cache = Path(tempfile.gettempdir()) / f"impact_trials_{args.ruleset}_{len(walls)}.pkl"
    trials = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    todo = [j for j in jobs if (j[0], round(abs(j[1]), 2), 1 if j[1] > 0 else -1) not in trials]
    for n, r in enumerate(pool.imap_unordered(run_trial, todo, chunksize=1), 1):
        trials[(r["guid"], round(abs(r["delta"]), 2), 1 if r["delta"] > 0 else -1)] = r
        if n % 100 == 0 or n == len(todo):
            cache.write_bytes(pickle.dumps(trials))
            print(f"  trials {len(trials)} / {len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"{args.ruleset}: {len(trials)} trials, {time.time() - t0:.0f} s", flush=True)
    order = [(g, m, s) for g in walls for m in M.MAGS for s in M.SIGNS]
    stage = collections.Counter()
    groups = collections.OrderedDict()
    for k in order:
        t = trials[k]
        if "error" in t:
            stage["trial error"] += 1
        elif not t["geom"]["ok"]:
            stage["geometry"] += 1
        elif t["drops"]:
            stage["openings_clear"] += 1
        elif not area_ok(base, t):
            stage["room_area_margin_ok"] += 1
        else:
            groups.setdefault(plan_key(base, t), []).append(k)
            continue
    admitted = []
    pos = {pk: 0 for pk in groups}                       # index of the copy under test in each stacked group
    while pos:
        jobs, meta = [], []
        for pk, i in pos.items():
            t = trials[groups[pk][i]]
            js = []
            if base.elig["walls"].get(t["guid"], {}).get("e4_junction"):
                js += [("4", m, (t["guid"], t["delta"], (), m)) for m in M.E.E4_PRIORITY_MAPS
                       if M.E.E4_PRIORITY_MAPS[m] is not None]
            ends = M.ambiguous_ends(base, t["guid"])
            combos = [c for c in itertools.product(*[(None, "alt", "none") for _ in ends]) if any(c)]
            too_many = len(combos) + 1 > M.E2_CAP
            if not too_many:
                js += [("5", c, (t["guid"], t["delta"], tuple((d, o) for d, o in zip(ends, c) if o), None))
                       for c in combos]
            meta.append((pk, t, len(js), too_many, len(combos) + 1 if ends else 0))
            jobs += [j[2] for j in js]
            meta[-1] = meta[-1] + ([j[0] for j in js],)
        outs = pool.map(run_variant, jobs, chunksize=1) if jobs else []
        k0 = 0
        nxt = {}
        for pk, t, n, too_many, n5, kinds in meta:
            res = outs[k0:k0 + n]
            k0 += n
            sig = signature(t)
            bad4 = [o for kd, o in zip(kinds, res) if kd == "4" and (o["sig"] != sig or o["errors"])]
            bad5 = [o for kd, o in zip(kinds, res) if kd == "5" and (o["sig"] != sig or o["errors"])]
            if bad4:
                stage["E4"] += 1
            elif too_many:
                stage["E2 (> 16 combinations)"] += 1
            elif bad5:
                stage["E2"] += 1
            else:
                admitted.append(((t["guid"], round(abs(t["delta"]), 2), 1 if t["delta"] > 0 else -1),
                                 "E4 identical" if kinds.count("4") else "no E4 junction",
                                 f"E2 {n5} variants identical" if n5 else "no ambiguous end"))
                stage["stacked duplicate (not evaluated)"] += len(groups[pk]) - pos[pk] - 1
                continue
            if pos[pk] + 1 < len(groups[pk]):
                nxt[pk] = pos[pk] + 1
        pos = nxt
        print(f"  E4/E2 round: {len(jobs)} variant trials; admitted so far {len(admitted)}", flush=True)
    admitted.sort(key=lambda x: order.index(x[0]))
    pool.close()
    edits = []
    fam_ct, hop_ct, fam_hop = collections.Counter(), collections.Counter(), collections.Counter()
    for k, why4, why5 in admitted:
        t = trials[k]
        rows = []
        for x in t["impact"]:
            lab, h, nh = hop_label(base, t, x)
            rows.append(dict(check=x[0], family=x[1], subject=x[2], before=x[3], after=x[4],
                             delta=None if x[5] is None else round(x[5], 4), direction=x[6], threshold_side=x[7],
                             status_change=x[0] in t["changes"], hop=lab, circulation_hops=h, native_hops=nh))
            fam_ct[x[1]] += 1
            hop_ct[lab] += 1
            fam_hop[(x[1], lab)] += 1
        edits.append(dict(wall=k[0], storey=base.snap.walls[k[0]].storey, magnitude=k[1], sign=k[2],
                          dxdy=t["dxdy"], partners=t["partners"], status_changes=t["changes"], e4=why4, e2=why5,
                          values={c: [None if (t["before"].get(c) or {}).get("value") is None
                                      else round(t["before"][c]["value"], 6),
                                      None if (t["after"].get(c) or {}).get("value") is None
                                      else round(t["after"][c]["value"], 6)]
                                  for c in sorted(set(t["before"]) | set(t["after"]))},
                          impact=rows, size=len(rows)))
    sizes = [e["size"] for e in edits]
    with_hop = {h: sum(any(r["hop"] == h for r in e["impact"]) for e in edits) for h in HOPS}
    summary = dict(
        ruleset=args.ruleset, candidates=len(order), trials=len(trials), admitted_edits=len(edits),
        rejected=dict(stage), stacked_groups=len(groups),
        changed_checks_per_family=dict(fam_ct.most_common()), changed_checks_per_hop={h: hop_ct.get(h, 0) for h in HOPS},
        changed_checks_family_x_hop={f"{f} | {h}": n for (f, h), n in sorted(fam_hop.items())},
        impact_size=dict(min=min(sizes, default=0), median=statistics.median(sizes) if sizes else 0,
                         mean=round(statistics.mean(sizes), 2) if sizes else 0, max=max(sizes, default=0),
                         histogram=dict(sorted(collections.Counter(sizes).items()))),
        edits_with_a_change_at=with_hop,
        edits_with_status_change=sum(1 for e in edits if e["status_changes"]),
        tolerances=dict(length_m=TOL["m"], area_m2=TOL["m2"], ratio=TOL["ratio"]),
        seconds=round(time.time() - t0))
    out = dict(summary=summary, edits=edits)
    V.dump(f"impact_{args.ruleset}.json", out)
    print(json.dumps(summary, ensure_ascii=False, default=str), flush=True)


def examples(edits):
    """three edits: the deepest reach (most d>=3 changes), one with a status change and changes at several hop
    classes, and the largest impact set"""
    ex, used = [], set()
    keys = [lambda e: (sum(r["hop"] == "d>=3" for r in e["impact"]), e["size"]),
            lambda e: (bool(e["status_changes"]) * len({r["hop"] for r in e["impact"]}), e["size"]),
            lambda e: (e["size"],)]
    for k in keys:
        for e in sorted(edits, key=k, reverse=True):
            if (e["wall"], e["magnitude"], e["sign"]) not in used:
                used.add((e["wall"], e["magnitude"], e["sign"]))
                ex.append(e)
                break
    return ex


def report():
    cur = {s_["guid"]: s_ for s_ in json.loads((C.ROOMS).read_text(encoding="utf-8"))["spaces"]}
    name = lambda g: f"{cur[g]['name']} {cur[g]['storey']}" if g in cur else f"opening {g[:6]}"  # noqa: E731
    L = ["# TU Wien impact analysis (which checks change value, and how)", "",
         "Analysis only, for the impact-task decision; not a bank. Generated by `impact.py`. Edits: the full grid "
         "(83 candidate walls x 10 magnitudes x 2 signs). Admissible = geometry, openings_clear, room_area_margin_ok, "
         "stacked-storey dedup by plan position, E4 and E2 invariance of the whole impact set. Changed = value moves by "
         "> 0.01 m / 0.05 m2 / 0.005, or the check appears / disappears.", ""]
    for rsn in ("B", "A"):
        f = G.OUT / f"impact_{rsn}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        s_, edits = d["summary"], d["edits"]
        L += [f"## Rule set {rsn}", "",
              f"- edits: {s_['candidates']}; admissible: **{s_['admitted_edits']}** (rejected: "
              + ", ".join(f"{k} {v}" for k, v in s_["rejected"].items()) + ")",
              f"- impact-set size per edit: min {s_['impact_size']['min']}, median {s_['impact_size']['median']}, "
              f"mean {s_['impact_size']['mean']}, max {s_['impact_size']['max']}; histogram "
              f"{s_['impact_size']['histogram']}",
              f"- edits with at least one change at d=2: **{s_['edits_with_a_change_at']['d=2']}**; at d>=3 (native "
              f">= 3): **{s_['edits_with_a_change_at']['d>=3']}**; with a status change: {s_['edits_with_status_change']}",
              "", "| family | " + " | ".join(HOPS) + " | total |", "|---|" + "---|" * (len(HOPS) + 1)]
        fams = sorted(s_["changed_checks_per_family"], key=lambda x: -s_["changed_checks_per_family"][x])
        for fm in fams:
            row = [s_["changed_checks_family_x_hop"].get(f"{fm} | {h}", 0) for h in HOPS]
            L.append(f"| {fm} | " + " | ".join(map(str, row)) + f" | {sum(row)} |")
        L.append("| all | " + " | ".join(str(s_["changed_checks_per_hop"][h]) for h in HOPS)
                 + f" | {sum(s_['changed_checks_per_hop'].values())} |")
        L += ["", "Examples (full impact sets):", ""]
        for e in examples(edits):
            L.append(f"- wall `{e['wall']}` ({e['storey']}), {e['sign'] * e['magnitude']:+.2f} m (dx, dy = "
                     f"{e['dxdy']}); status changes: {e['status_changes'] or 'none'}")
            for r in e["impact"]:
                dv = f"{r['before']:.4f} -> {r['after']:.4f} ({r['delta']:+.4f})" if r["delta"] is not None else \
                    f"{r['before']} -> {r['after']}"
                L.append(f"  - {r['family']} {name(r['subject'])}: {dv}, {r['direction']}, {r['threshold_side']} "
                         f"threshold; hop {r['hop']} (circulation {r['circulation_hops']}, native {r['native_hops']})"
                         + (" **status change**" if r["status_change"] else ""))
        L.append("")
    (G.OUT / "impact.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    report() if "--report" in sys.argv else main()
