"""Rebuild Probe T's buildings, bank, prompts and schedule from the generator seed; no model call.

  python supplementary/probe_t/build.py --out OUT [--with-mr96] [--compare]

Buildings (bimforesight.benchmark.mr48.make_scene, seed 20261201):
  MR18  18 rooms, 83 queryable elements (scene tag "probeS"): the 4 edits of the scale probe's 18-room building
        (mr48.s_edits), items T18_fan_end, T18_fan_side, T18_join_cut and the control T18_near_miss;
  MR48  8 x (3 rooms / corridor / 3 rooms) bands, 218 queryable elements (tag "probeT"): T48_fan_end (east end wall
        +0.20 m, 16 route flips), T48_fan_side and T48_fan_side_alt (north wall of a corridor +0.20 m),
        T48_join_cut (partition -0.10 m towards a window) and the control T48_near_miss_local (+0.05 m);
  MR96  434 elements, only with --with-mr96 (full-dump sizing; no item).
Each item is a bank record (bimforesight.benchmark.bank.edit_record: kernel truth over the whole check universe,
decisive inputs and transitive cone of every flip), its GEO-Query and REL-Query task prompts and, on MR48, the
full-state prompt of the determinability gate. The schedule draws the episode order with stable_int(SEED, 'planT').

IFC GlobalIds are random per build, so a rebuild is compared with the shipped data by element name:
--compare (or `python scripts/build_benchmark.py compare OUT supplementary/probe_t/data`) checks, per item, the
flipped checks, every check's before / after status and unrounded criteria, the decisive inputs, the cone and the
rendered prompts, and checks that the schedule lists the same episodes in the same order.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import tools as P  # noqa: E402
from bimforesight.benchmark import bank as B  # noqa: E402
from bimforesight.benchmark import mr48 as mr  # noqa: E402

DATA = HERE / "data"
T18_SCOPE = {"fan_end": "global", "fan_side": "localized", "join_cut": "localized", "near_miss": "global"}
SONNET_MODEL, SONNET_EFFORT = "claude-sonnet-5-5", "high"


def near_miss_slack(rec):
    """closest approach of any route_distance after the edit (8.0 - L_after), unrounded"""
    out = []
    for cid, t in rec["truth"].items():
        if t["family"] == "route_distance":
            a = t["criteria_raw_after"]["route_length"]["value"]
            b = t["criteria_raw_before"]["route_length"]["value"]
            if a - b > 1e-9:
                out.append((round(8.0 - a, 6), round(b, 6), round(a, 6), cid))
    return sorted(out)


def room_of(fb, spec):
    nm = mr.by_name(fb)
    order = mr.room_order(spec["kinds"])
    return nm, order, (lambda i, j: nm[f"Room-{order.index((i, j)) + 1}"])


def t18_expected(fb, spec, design, kind):
    nm, order, room = room_of(fb, spec)
    if kind == "fan_end":
        return [f"route_distance:{room(*r)}" for r in design["nt_rooms"]]
    if kind == "fan_side":
        k2 = design["fan_side_corridor_band"]
        return [f"route_distance:{room(k2 - 1, 0)}", f"route_distance:{room(k2 + 1, 0)}",
                f"room_area:{room(*design['tight_room'])}"]
    if kind == "join_cut":
        return [f"opening_fit:{nm['Window-Room-' + str(order.index((design['e3_band'], 0)) + 1)]}"]
    return []


def t48_edits(fb, spec, design):
    nm = mr.by_name(fb)
    names = design["names"]
    cors = mr.topology(spec["kinds"])["corridors"]
    k2 = design["fan_side_corridor_band"]
    k_alt, k_ctrl = cors[1], cors[5]
    if len({k2, k_alt, k_ctrl}) != 3:
        raise RuntimeError(f"corridor bands not distinct: {k2}, {k_alt}, {k_ctrl}")
    nwall = lambda band: names[f"wall:H{band + 1}"]  # noqa: E731  (north wall of a corridor band)
    part = names[f"part:{design['e3_band']},0"]
    mv = lambda g, dx=0.0, dy=0.0: [{"op": "move_element", "guid": g, "dx": dx, "dy": dy}]  # noqa: E731
    return [
        dict(kind="fan_end", role="damaging", scope="global", element="Wall-Ext-E", delta=0.20,
             actions=mv(nm["Wall-Ext-E"], dx=0.20),
             note="east end wall +0.20 m: every corridor's exit anchor moves east -> every west room's route flips"),
        dict(kind="fan_side", role="damaging", scope="localized", element=nwall(k2), delta=0.20, corridor_band=k2,
             actions=mv(nm[nwall(k2)], dy=0.20),
             note="N wall of corridor k2 +0.20 m (outward): centreline +0.10 m (2 routes) + tight N room area"),
        dict(kind="join_cut", role="damaging", scope="localized", element=part, delta=-0.10,
             actions=mv(nm[part], dx=-0.10), note="partition -0.10 m towards the west room's window (JOIN-Cut)"),
        dict(kind="fan_side_alt", role="damaging", scope="localized", element=nwall(k_alt), delta=0.20,
             corridor_band=k_alt, actions=mv(nm[nwall(k_alt)], dy=0.20),
             note="N wall of a second corridor k_alt = corridors[1] +0.20 m: 2 route flips, no area flip"),
        dict(kind="near_miss_local", role="control", scope="localized", element=nwall(k_ctrl), delta=0.05,
             corridor_band=k_ctrl, actions=mv(nm[nwall(k_ctrl)], dy=0.05),
             note="N wall of a third corridor k_ctrl = corridors[5] +0.05 m: its routes rise +0.025 m, stay < 8.0 m"),
    ]


def t48_expected(fb, spec, design, e):
    nm, order, room = room_of(fb, spec)
    if e["kind"] == "fan_end":
        return [f"route_distance:{room(*r)}" for r in design["nt_rooms"]]
    if e["kind"] in ("fan_side", "fan_side_alt"):
        k = e["corridor_band"]
        out = [f"route_distance:{room(k - 1, 0)}", f"route_distance:{room(k + 1, 0)}"]
        if e["kind"] == "fan_side":
            out.append(f"room_area:{room(*design['tight_room'])}")
        return out
    if e["kind"] == "join_cut":
        return [f"opening_fit:{nm['Window-Room-' + str(order.index((design['e3_band'], 0)) + 1)]}"]
    return []


def finish(suite, rec, fb, sid, aliases, expected, rb=None):
    bad = B.edit_problems(rec, expected)
    if rec["scope"] == "localized" and sid == "MR48" and not rec["transitive_cone_fraction"] < 0.20:
        bad.append(f"cone fraction {rec['transitive_cone_fraction']} >= 0.20")
    if rec["role"] == "control":
        rec["near_miss_route_slack"] = near_miss_slack(rec)
        if not rec["near_miss_route_slack"] or rec["near_miss_route_slack"][0][0] < 0.01:
            bad.append(f"near-miss slack {rec['near_miss_route_slack'][:1]}")
    if bad:
        raise RuntimeError(f"{rec['id']}: {bad}")
    rec["prompts"] = B.render_prompts(suite, rec, fb, sid, aliases)
    if rb is not None:
        rec["geo_full_prompt"] = B.render_geo_full(suite, rec, fb, rb, sid, aliases)
        if not rec["geo_full_prompt"]["solver_gate_ok"]:
            raise RuntimeError(f"{rec['id']}: GEO determinability gate failed {rec['geo_full_prompt']}")
    T.dump(suite.bank / f"{rec['id']}.json", rec)
    print(f"{rec['id']:22s} flips={rec['n_flips_truth']:2d} cone={rec['transitive_cone_size']:3d}/{rec['n_elements']} "
          f"({rec['transitive_cone_fraction']:.3f}) scope={rec['scope']}", flush=True)
    return rec


def build_t18(suite, sysmeta):
    path, fb, rb, spec, design, aliases = B.build_scene(suite, "MR18", 18, tag="probeS")
    alias_file = T.rel(suite.aliases / "MR18.json")
    out = []
    for e in mr.s_edits(fb, spec, design):
        rec, _ = B.edit_record(f"T18_{e['kind']}", path, e["actions"], aliases, dict(
            scale=18, scene="MR18", kind=e["kind"], role=e["role"], scope=T18_SCOPE[e["kind"]], element=e["element"],
            delta=e["delta"], note=e["note"], alias_file=alias_file, system_prompt=sysmeta))
        out.append(finish(suite, rec, fb, "MR18", aliases, t18_expected(fb, spec, design, e["kind"])))
    return out


def build_t48(suite, sysmeta):
    path, fb, rb, spec, design, aliases = B.build_scene(suite, "MR48", 48)
    alias_file = T.rel(suite.aliases / "MR48.json")
    out = []
    for e in t48_edits(fb, spec, design):
        extra = dict(scale=48, scene="MR48", kind=e["kind"], role=e["role"], scope=e["scope"], element=e["element"],
                     delta=e["delta"], note=e["note"], alias_file=alias_file, system_prompt=sysmeta)
        if "corridor_band" in e:
            extra["corridor_band"] = e["corridor_band"]
        rec, _ = B.edit_record(f"T48_{e['kind']}", path, e["actions"], aliases, extra)
        if e["kind"] == "fan_end" and rec["n_flips_truth"] != 16:
            raise RuntimeError(f"fan_end flips {rec['n_flips_truth']} != 16")
        out.append(finish(suite, rec, fb, "MR48", aliases, t48_expected(fb, spec, design, e), rb))
    return out


def episode(rec, cond, rep, block):
    return dict(runner="T-sonnet", episode_id=f"{rec['id']}__{cond}__{rep}", edit=rec["id"], scene=rec["scene"],
                cond=cond, repeat=rep, block=block, pair=f"{rec['id']}__{rep}", kind=rec["kind"], role=rec["role"],
                scope=rec["scope"], prompt=rec["prompts"][cond]["file"], prompt_sha256=rec["prompts"][cond]["sha256"],
                system_prompt_sha256=rec["system_prompt"]["sha256"], tools=P.tool_names(cond), max_turns=T.MAX_TURNS,
                baseline=rec["baseline"], baseline_sha256=rec["baseline_sha256"], alias_file=rec["alias_file"])


def make_plan(suite, bank):
    """Repeat 1 = MR48 block then MR18 block, then Repeat 2 = MR48 block; edit order shuffled per block; each edit's
    GEO-Query / REL-Query episodes back to back, first condition drawn once per edit and reversed in Repeat 2"""
    rng = random.Random(T.stable_int(T.SEED, "planT"))
    t48 = [r for r in bank if r["scene"] == "MR48"]
    t18 = [r for r in bank if r["scene"] == "MR18"]
    first, son = {}, []
    for rep, scene, recs in (("R1", "MR48", t48), ("R1", "MR18", t18), ("R2", "MR48", t48)):
        order = list(recs)
        rng.shuffle(order)
        for rec in order:
            if rec["id"] not in first:
                first[rec["id"]] = rng.choice(T.CONDS)
                conds = [first[rec["id"]]]
            else:
                conds = [c for c in T.CONDS if c != first[rec["id"]]]
            conds.append([c for c in T.CONDS if c != conds[0]][0])
            for cond in conds:
                ep = episode(rec, cond, rep, f"{rep}-{scene}")
                ep["bank_record"] = T.rel(suite.bank / f"{rec['id']}.json")
                son.append(ep)
    for i, e in enumerate(son, 1):
        e["seq"] = i
    return dict(probe="Probe T", max_turns=T.MAX_TURNS, char_cap=T.CHAR_CAP, page_max=T.PAGE_MAX, conds=list(T.CONDS),
                sonnet=dict(runner="T-sonnet", model=SONNET_MODEL, effort=SONNET_EFFORT,
                            interface="claude-agent-sdk in-process MCP server (built-in tools disabled)",
                            n_episodes=len(son), episodes=son))


def compare(out):
    import build_benchmark as BB
    n, bad = BB.compare(out, DATA)
    ref = [(e["episode_id"], e["seq"], e["block"]) for e in T.load(DATA / "plan.json")["sonnet"]["episodes"]]
    new = [(e["episode_id"], e["seq"], e["block"]) for e in T.load(Path(out) / "plan.json")["sonnet"]["episodes"]]
    if ref != new:
        bad.append("schedule differs")
    print(f"compared {n} items and the {len(ref)}-episode schedule: "
          f"{'same' if not bad else str(len(bad)) + ' differences'}")
    for x in bad[:30]:
        print("  ", x)
    return 1 if bad or n != 9 else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-mr96", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args(argv)
    suite = B.Suite(Path(a.out).resolve(), h_spec=False)
    sysmeta = B.write_system_prompt(suite)
    bank = build_t18(suite, sysmeta) + build_t48(suite, sysmeta)
    if a.with_mr96:
        B.build_scene(suite, "MR96", 96)
    T.dump(suite.root / "plan.json", make_plan(suite, bank))
    return compare(suite.root) if a.compare else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
