"""MR48 sensitivity: the Qwen arm contrasts with the premature-EOS episodes removed; no model call.

  python supplementary/eos_sensitivity/sensitivity.py [--traces DIR] [--out FILE] [--check]

The episodes with a premature-EOS agent turn (premature_eos.py, MR48 runs only) are removed from the shipped Qwen
scores (results/<run>/scores.csv; treated as missing, not as misses), the arm contrasts are recomputed with
scripts/compare_arms.py on the 64-item subset, and every Holm verdict and matched-budget figure is compared with the
intention-to-treat analysis (results/summary/compare_qwen.json). ITT stays the primary analysis. Without the Release
traces the dropped episodes are read from the shipped sensitivity_mr48.json.
--check compares the result with the shipped sensitivity_mr48.json. Paper numbers: dropping the 14 MR48 episodes
changes no headline result and moves only Qwen's M2 vs P4 contrast from Holm p = 0.050 to 0.078.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "scripts"))
import premature_eos as PE  # noqa: E402
import same_numbers  # noqa: E402

R = ROOT / "results"
SRC = dict(A0=["mr48/qwen/a0", "hx/qwen/a0"], P1=["mr48/qwen/p1_p2"], P2=["mr48/qwen/p1_p2"], P4=["mr48/qwen/p4_m2"],
           M2=["mr48/qwen/p4_m2"], I1=["mr48/qwen/i1_i2"], I2=["mr48/qwen/i1_i2"])
ITEMS = ROOT / "data" / "items" / "mr48_subset64.json"
BANKS = f"{ROOT / 'data/mr48/bank'},{ROOT / 'data/hx/bank'}"


def dropped(traces):
    if traces and Path(traces).is_dir():
        mr48 = [r for r in PE.RUN_NAMES if PE.FAMILY[r] == "MR48"]
        return {eid for run, eid, arm, x in PE.turns(mr48, traces) if (x.get("role") or "agent") == "agent"}
    return set(json.loads((HERE / "sensitivity_mr48.json").read_text(encoding="utf-8"))["dropped_episodes"])


def run(traces=None):
    import compare_arms as CA
    drop = dropped(traces)
    with tempfile.TemporaryDirectory() as td:
        files = {}
        for run_ in sorted({r for v in SRC.values() for r in v}):
            with open(R / run_ / "scores.csv", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            keep = [r for r in rows if r["episode_id"] not in drop]
            p = Path(td) / f"{run_.replace('/', '_')}.csv"
            with open(p, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(keep)
            files[run_] = (str(p), len(rows) - len(keep))
        sens = CA.compare("qwen", ITEMS, BANKS, {a: ",".join(files[r][0] for r in runs) for a, runs in SRC.items()})
    base = json.loads((R / "summary" / "compare_qwen.json").read_text(encoding="utf-8"))
    rows = {}
    for k, v in base["contrasts"].items():
        s = sens["contrasts"][k]
        rows[k] = dict(itt=dict(diff=v["diff"], ci95=v["ci95"], p_holm=round(v["p_holm"], 4), supported=v["supported"]),
                       sensitivity=dict(diff=s["diff"], ci95=s["ci95"], p_holm=round(s["p_holm"], 4),
                                        supported=s["supported"]),
                       verdict_same=v["supported"] == s["supported"], diff_shift=round(s["diff"] - v["diff"], 3))
    mb = {a: dict(itt=dict(diff=v["diff"], ci95=v["ci95"]), sensitivity=dict(diff=sens["matched_budget"][a]["diff"],
                                                                             ci95=sens["matched_budget"][a]["ci95"]),
                  ci_excludes_0_same=(v["ci95"][0] > 0 or v["ci95"][1] < 0) == (
                      sens["matched_budget"][a]["ci95"][0] > 0 or sens["matched_budget"][a]["ci95"][1] < 0))
          for a, v in base["matched_budget"].items()}
    return dict(dropped_episodes=sorted(drop), dropped_per_run={r: n for r, (_, n) in files.items()},
                policy="premature-EOS episodes removed (missing, not misses); ITT stays primary",
                contrasts=rows, matched_budget=mb,
                all_holm_verdicts_same=all(x["verdict_same"] for x in rows.values()),
                all_matched_budget_conclusions_same=all(x["ci_excludes_0_same"] for x in mb.values()))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default=str(PE.TRACES))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.traces)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    changed = [k for k, v in res["contrasts"].items() if not v["verdict_same"]]
    print(f"{len(res['dropped_episodes'])} episodes dropped; Holm verdicts that change: "
          + (", ".join(f"{k} (p {res['contrasts'][k]['itt']['p_holm']} -> {res['contrasts'][k]['sensitivity']['p_holm']})"
                       for k in changed) or "none")
          + f"; matched-budget conclusions unchanged: {res['all_matched_budget_conclusions_same']}")
    if a.check:
        return 1 if same_numbers.check(res, HERE / "sensitivity_mr48.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
