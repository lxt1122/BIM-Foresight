"""Aggregate the candidate sweeps (AUDIT_OUT/check2_<key>_all.json: every candidate wall moved 0.20 m) -> pass rates.

  python supplementary/real_model_audit/regeneration/sweep_summary.py [--out FILE] [--check]

Per model: walls tried, crashes, walls with a regeneration error, walls whose joined partners' axis ends land on the
moved axis (< 1 mm), walls whose bounding rooms all change by 0.20 m x shared length within 5%, walls with every other
room of the level unchanged, walls whose hosted openings and fillings moved by 0.20 m, and the full pass (all of these).
--check compares walls and summaries with the shipped ../regeneration_sweep.json, and the single-wall trials
(AUDIT_OUT/check2_<key>.json) with ../regeneration_<key>.json. Paper numbers: 0 regeneration
errors in 146 moves; full pass RWTH 40/45, DCR 20/20 (first 20 of 99 candidates), TU Wien 51/72, Schependomlaan 0/9.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import common as C  # noqa: E402
import same_numbers  # noqa: E402

KEYS = ("rwth", "dcr", "tuwien", "schep")


def summary(a):
    ok = [x for x in a if "error" not in x]
    land = [x for x in ok if all(abs(float(j[2])) < 1e-3 for j in x["joins"])]
    rooms = [x for x in ok if x["rooms"] and x["rooms_ok"] == x["rooms"]]
    others = [x for x in ok if x["others_changed"] == 0]
    hosted = [x for x in ok if x["hosted_ok"] == x["hosted"]]
    full = [x for x in ok if x in land and x in rooms and x in others and x in hosted and not x["regen_errors"]]
    return dict(walls=len(a), crashed=len(a) - len(ok), regen_errors=sum(1 for x in ok if x["regen_errors"]),
                joins_land=len(land), rooms_all_within_5pct=len(rooms), rooms_ok=sum(x["rooms_ok"] for x in ok),
                rooms=sum(x["rooms"] for x in ok), others_unchanged=len(others), hosted_all_moved=len(hosted),
                hosted_ok=sum(x["hosted_ok"] for x in ok), hosted=sum(x["hosted"] for x in ok), full_pass=len(full))


def main(argv):
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    res = {}
    for key in KEYS:
        p = C.OUT / f"check2_{key}_all.json"
        if p.exists():
            a = json.loads(p.read_text(encoding="utf-8"))
            res[key] = dict(model=C.LABEL[key], summary=summary(a), walls=a)
    for key, r in res.items():
        s = r["summary"]
        print(f"{key}: {s['walls']} walls, {s['regen_errors']} with a regeneration error, full pass "
              f"{s['full_pass']}/{s['walls'] - s['crashed']}")
    print(f"moves: {sum(r['summary']['walls'] for r in res.values())}, regeneration errors: "
          f"{sum(r['summary']['regen_errors'] for r in res.values())}")
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    if "--check" in argv:
        ref = json.loads((HERE.parent / "regeneration_sweep.json").read_text(encoding="utf-8"))
        n_bad = sum(same_numbers.check(r, None, label=f"sweep {k}", ref=ref[k]) for k, r in res.items())
        for key in KEYS:                      # the single-wall trials of `check2.py <key>` (timings excluded)
            p = C.OUT / f"check2_{key}.json"
            if p.exists():
                n_bad += same_numbers.check(json.loads(p.read_text(encoding="utf-8")),
                                            HERE.parent / f"regeneration_{key}.json", ignore=("seconds",))
        return 1 if n_bad or set(res) != set(ref) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
