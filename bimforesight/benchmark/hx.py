"""HX extension: 16 more MR48 buildings, each with one route_2hop item and its ctrl_route_2hop near-miss control.

Generator: mr48_items.build_building with kinds = {route_2hop, ctrl_route_2hop} and tag probeHx. design_of gives a
ctrl_route_2hop only to a building at an odd index of the main list, so each building is built with
main = ["H00", sid]: it gets exactly the design draws of H04 / H08 (corridors A, B, D, X sampled, one JOIN band, no
ctrl_opening_conn). Ids are fixed before generation: H17, H18, ... in order; scene rng stable_int(SEED, probeHx,
sid), design rng stable_int(SEED, probeH-design, sid). A building is kept unless build_scene, cell_problems or the
determinability gate raises; a rejected building's files are removed and the next id takes its place. GlobalIds are
random: geometry and truth are reproducible, bytes are not.
"""
from __future__ import annotations

import random

from bimforesight import common as T
from bimforesight.benchmark import bank as B
from bimforesight.benchmark import mr48_items as H

TAG = "probeHx"
KINDS = ("route_2hop", "ctrl_route_2hop")
N_BUILDINGS, FIRST_ID, LAST_ID = 16, 17, 99
DIRS = ("bank", "aliases", "prompts", "prompts_geo_full", "scenes")
FAR_REF = "data/mr48/bank/H01_route_far.json"      # counterpart_problems pairs controls with a route_far record


def remove_rejected(suite, sid):
    for d in DIRS:
        for q in (suite.root / d).glob(f"{sid}[._]*"):
            q.unlink()


def build_bank(suite):
    kept, rejected = [], []
    sysmeta, bank = B.write_system_prompt(suite), []
    for k in range(FIRST_ID, LAST_ID + 1):
        if len(kept) == N_BUILDINGS:
            break
        sid = f"H{k:02d}"
        try:
            recs = H.build_building(suite, sid, sysmeta, tag=TAG, kinds=set(KINDS), main=["H00", sid])
            if sorted(r["kind"] for r in recs) != sorted(KINDS):
                raise RuntimeError(f"built kinds {sorted(r['kind'] for r in recs)} != {sorted(KINDS)}")
        except RuntimeError as ex:
            rejected.append(dict(building=sid, reason=str(ex)[:600]))
            remove_rejected(suite, sid)
            print(f"REJECTED {sid}: {str(ex)[:300]}", flush=True)
            continue
        kept.append(sid)
        bank += recs
    if len(kept) < N_BUILDINGS:
        raise SystemExit(f"only {len(kept)} buildings kept up to H{LAST_ID}")
    bad = counterpart_problems(bank)
    if bad:
        raise RuntimeError(f"counterparts: {bad}")
    return bank, kept, rejected


def counterpart_problems(bank):
    return H.counterpart_problems(bank + [T.load(T.at(FAR_REF))])


def make_schedule(suite, bank):
    """R1 only: each item's GEO / REL episodes back to back, order shuffled with stable_int(SEED, 'planHx'), first
    condition balanced across items"""
    rng = random.Random(T.stable_int(T.SEED, "planHx"))
    firsts = [T.CONDS[k % 2] for k in range(len(bank))]
    rng.shuffle(firsts)
    first = {r["id"]: c for r, c in zip(bank, firsts)}
    order = list(bank)
    rng.shuffle(order)
    eps = []
    for rec in order:
        c1 = first[rec["id"]]
        for cond in (c1, [c for c in T.CONDS if c != c1][0]):
            ep = H.episode(rec, cond, "R1", "R1", "T-qwen")
            ep.update(bank_record=T.rel(suite.bank / f"{rec['id']}.json"), batched_rel=True,
                      building=rec["building"], contract="probe_h")
            eps.append(ep)
    for i, e in enumerate(eps, 1):
        e["seq"] = i
    return eps


def build(suite):
    bank, kept, rejected = build_bank(suite)
    T.dump(suite.root / "schedule.json", make_schedule(suite, bank))
    T.dump(suite.root / "buildings.json", dict(buildings=kept, rejected=rejected, cell_summary=H.summary(bank)))
    print(f"{len(kept)} buildings kept ({', '.join(kept)}), {len(rejected)} rejected; bank {len(bank)} records")
    return 0
