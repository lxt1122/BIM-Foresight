"""Does the rule text in the prompts decide what the checker decides? (MR48; no model call)

  python supplementary/rule_consistency/audit.py [--out FILE] [--check]

The prompt states R5 (window_ratio) and R6 (egress) as: an opening counts for a room when its centre, measured along
its host wall's axis, lies within the room's clear extent along that axis (R5: windows in the room's external bounding
walls, sum width x height / floor area >= 0.08; R6: >= 1 door in a wall the room shares with a corridor). R7's egress
door is the door in the boundary wall the room shares with a corridor under the same along-axis rule, and the route
runs to that corridor. This script reads the rule text literally on the MR48 buildings (data/mr48) and compares:
  * baseline: the number of failing checks on the 12 buildings (the prompt says only the listed failing instances
    fail; there are none);
  * R5 / R6 read literally vs the checker's window_ratio / egress status, every room of the 12 buildings;
  * R7: the (door, corridor) pair the egress-door rule picks vs the registered pair that route_distance truth reads
    (kernel.rules.route_registrations), on every room before and after every one of the 64 Probe H edits;
  * for contrast, the earlier wording read literally (the opening's centre point inside the room's clear rectangle:
    across the axis the centre lies on the host wall's centreline, outside the room), which fails egress on every room.
--check compares the counts with the shipped rule_consistency.json. Paper numbers (Table A1 caption): 0/576 baseline
and 0/6,144 R7 prompt-to-checker mismatches.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))

from bimforesight import common as T  # noqa: E402
from bimforesight.kernel import rules  # noqa: E402
from bimforesight.kernel import truth as tv  # noqa: E402
import same_numbers  # noqa: E402


def rules_as_written(f, old=False):
    """{room: (window_ratio pass, egress pass, R7 (door, corridor) picks)} from the rule text read literally"""
    v, out = rules.View(f), {}
    cors = [g for g, s in v.spaces.items() if s["kind"] == "CORRIDOR"]

    def counted(g, kind, walls):
        s = v.spaces[g]
        return [x for w in walls for x in v.walls[w]["fills"] if x in v.fills and v.fills[x]["kind"] == kind
                and (s["xmin"], s["ymin"])[v.walls[w]["orient"] == "y"] <= (v.fills[x]["lo"] + v.fills[x]["hi"]) / 2
                <= (s["xmax"], s["ymax"])[v.walls[w]["orient"] == "y"]
                and (not old or (s["ymin"], s["xmin"])[v.walls[w]["orient"] == "y"] <= v.walls[w]["perp"]
                     <= (s["ymax"], s["xmax"])[v.walls[w]["orient"] == "y"])]
    for g, s in v.spaces.items():
        if s["kind"] == "ROOM":
            glaz = sum(v.fills[x]["w"] * v.fills[x]["h"] for x in counted(g, "window", [
                w for w in s["bnd"].values() if v.walls[w]["ext"]]))
            picks = [(d, c) for w in s["bnd"].values() for c in cors if w in v.spaces[c]["bnd"].values()
                     for d in counted(g, "door", [w])]
            out[g] = (glaz / s["area"] >= rules.RULES["window_ratio"] - 1e-9, bool(picks), picks)
    return out


def audit():
    n = dict(buildings=0, rooms=0, baseline_failing_checks=0, r5_r6_mismatches=0, earlier_wording_egress_fails=0,
             earlier_wording_window_ratio_fails=0, r7_room_states=0, r7_mismatches=0)
    for p in sorted((T.DATA / "mr48" / "scenes").glob("H*.ifc")):
        f = tv.open_copy(p)
        res, new, old = rules.run_checks(f), rules_as_written(f), rules_as_written(f, old=True)
        n["buildings"] += 1
        n["baseline_failing_checks"] += sum(not r["passed"] for r in res.values())
        for g, (wr, eg, _) in new.items():
            n["rooms"] += 1
            n["r5_r6_mismatches"] += (wr, eg) != (res[f"window_ratio:{g}"]["passed"], res[f"egress:{g}"]["passed"])
            n["earlier_wording_egress_fails"] += not old[g][1]
            n["earlier_wording_window_ratio_fails"] += not old[g][0]
    for p in sorted((T.DATA / "mr48" / "bank").glob("*.json")):
        r = T.load(p)
        ex = tv.execute(T.at(r["baseline"]), r["actions"])
        for f in (ex["f_before"], ex["f_after"]):
            regs = rules.route_registrations(f)
            for g, (_, _, picks) in rules_as_written(f).items():
                n["r7_room_states"] += 1
                n["r7_mismatches"] += picks != [regs.get(g)]
    return n


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    n = audit()
    if a.out:
        Path(a.out).write_text(json.dumps(n, indent=1) + "\n", encoding="utf-8")
    print(f"{n['buildings']} buildings, {n['rooms']} rooms: {n['baseline_failing_checks']} failing checks at baseline, "
          f"{n['r5_r6_mismatches']}/{n['rooms']} R5/R6 mismatches; R7 {n['r7_mismatches']}/{n['r7_room_states']} "
          f"mismatches; earlier wording fails egress on {n['earlier_wording_egress_fails']}/{n['rooms']} rooms")
    if a.check:
        return 1 if same_numbers.check(n, HERE / "rule_consistency.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
