"""Compare the mining results in AUDIT_OUT with the shipped summaries (timings excluded); no model call.

  python supplementary/real_model_audit/mining/check.py

  AUDIT_OUT/tuwien/impact_{A,B}.json (summary)  vs ../tuwien_impact.json      (impact.py --ruleset A / B)
  AUDIT_OUT/tuwien/travel_limit_sweep.json      vs ../travel_limit_sweep.json (travel_sweep.py)
  AUDIT_OUT/tuwien/remine.json                  vs ../tuwien_mining.json      (remine.py)
  AUDIT_OUT/rwth/rwth_yield.json                vs ../rwth_yield.json         (yield_rwth.py)
A result that has not been produced is reported as missing. Exit status 1 on any difference or missing result.
Paper numbers: 1,660 TU Wien moves, 1,043 admissible (rule set B), 277 with a value change at d = 2 and 59 at
d >= 3; the zone-limit re-mining and the RWTH yield give at most about 5-8 items beyond one hop.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import common as C  # noqa: E402
import same_numbers  # noqa: E402

TIMES = ("seconds", "analysis_seconds", "run_seconds", "wall_seconds_sum")


def load(p):
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    if isinstance(d.get("engine"), dict) and "rest_failures" in d["engine"]:
        # per-wall records arrive in completion order of the worker pool: compare them by wall
        d["engine"]["rest_failures"] = sorted(d["engine"]["rest_failures"], key=lambda x: str(x.get("wall")))
    return d


def main():
    n_bad = 0
    ref = load(HERE.parent / "tuwien_impact.json")
    for rs in ("A", "B"):
        p = C.OUT / f"impact_{rs}.json"
        if not p.exists():
            print(f"impact {rs}: missing ({p})")
            n_bad += 1
            continue
        s = load(p)["summary"]
        print(f"impact {rs}: {s['candidates']} moves, {s['admitted_edits']} admissible, a value change at d=2 in "
              f"{s['edits_with_a_change_at']['d=2']} and at d>=3 in {s['edits_with_a_change_at']['d>=3']}")
        n_bad += same_numbers.check(s, None, label=f"impact {rs}", ignore=TIMES, ref=ref[rs])
    for new, shipped in ((C.OUT / "travel_limit_sweep.json", "travel_limit_sweep.json"),
                         (C.OUT / "remine.json", "tuwien_mining.json"),
                         (C.RWTH_OUT / "rwth_yield.json", "rwth_yield.json")):
        if not new.exists():
            print(f"{shipped}: missing ({new})")
            n_bad += 1
            continue
        n_bad += same_numbers.check(load(new), None, label=shipped, ignore=TIMES, ref=load(HERE.parent / shipped))
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
