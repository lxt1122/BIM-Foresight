"""Score the on-demand querying pilot (Probe T) from its traces; no model call.

  python supplementary/probe_t/score.py [--traces DIR] [--out DIR] [--check]

Probe T: claude-sonnet-5-5 (effort high) answers 9 single-move edits on two procedural buildings (MR18: 83 queryable
elements, 4 edits; MR48: 218 elements, 5 edits) through the query tools, under GEO-Query and REL-Query; MR48 edits
run twice (28 episodes: 22 damaging, 6 control). Every trace in data/episodes/T-sonnet (or DIR/T-sonnet) is joined to
the schedule in data/plan.json by episode id: its runner, edit, condition, repeat, scene, prompt and system-prompt
sha256 and tool list must match the schedule, and two traces for one episode are refused. Each trace is scored with
bimforesight.scoring.score.score_episode against its bank record (data/bank); a failure (turn ceiling, unparseable
answer, unverified delivery, another model's turn) is reported apart and never counted as a genuine miss.

Decision rule (written before the run): SIGNAL if >= 2 of the 22 damaging episodes have a genuine miss (a scoreable
episode that leaves a true flip unlisted); DEGENERATE if the agent dumps more than half of the building in >= 50% of
the 16 localized MR48 episodes; SATURATED or INCONCLUSIVE otherwise. Reported costs are the traces' settled costs.

Outputs (with --out): scores.csv (one row per episode) and summary.json. --check compares every outcome column of
scores.csv and every number of summary.json with the shipped files and exits 1 on any difference.
Paper numbers: 5/22 damaging episodes with a genuine miss and 0/6 control episodes with a false positive.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE.parent))

from bimforesight import common as T  # noqa: E402
from bimforesight.scoring import score as S  # noqa: E402
import same_numbers  # noqa: E402

DATA = HERE / "data"
RUNNER = "T-sonnet"
DECISION = dict(denominators=dict(total=28, damaging=22, control=6, localized_mr48=16),
                localized_damaging=["T48_fan_side", "T48_join_cut", "T48_fan_side_alt"], localized_scenes=["MR48"],
                signal_min=S.SIGNAL_MIN, cost_edits_min=S.COST_EDITS_MIN, max_episode_failures=S.MAX_EPISODE_FAILURES,
                runner=RUNNER, reporting_identity="claude-sonnet-5-5 at effort high",
                reading_scope="these 9 single-move edits on 83- and 218-element procedural layouts")
MEASURE_SCOPES = {
    "cost_usd": "final attempt of each scheduled episode, settled cost (the figure for comparisons)",
    "all_attempt_spend_usd": "every attempt of the arm, infrastructure retries included",
    "T-sonnet cost_usd": "SDK total_cost_usd: API-equivalent USD, incl. background Haiku",
    "T-sonnet tokens_total": "SDK result usage (input incl. cache + output): the foreground model",
    "T-sonnet thinking_tokens": "result usage, else modelUsage (may include background Haiku), else per-turn usage"}
TRACE_KEYS = ("runner", "edit", "cond", "repeat", "scene", "prompt_sha256", "system_prompt_sha256", "tools")


def trace_problems(tr, ep, path_stem):
    bad = []
    if tr.get("episode_id") != ep["episode_id"] or path_stem != ep["episode_id"]:
        bad.append("episode_id differs from the file / schedule")
    for k in TRACE_KEYS:
        want = RUNNER if k == "runner" else ep[k]
        if tr.get(k) != want:
            bad.append(f"{k} = {tr.get(k)!r}, scheduled {want!r}")
    if not tr.get("attempt_id"):
        bad.append("no attempt_id")
    if not tr.get("delivery_tracking"):
        bad.append("no delivery tracking")
    return bad


def score_traces(plan, traces_root):
    """-> (rows, run_status, all-attempt spend). Raises ValueError on an unscheduled, mismatched or duplicate trace."""
    eps = {e["episode_id"]: e for e in plan["sonnet"]["episodes"]}
    tdir = Path(traces_root) / RUNNER
    seen = {}
    for p in sorted(tdir.glob("*.json")):
        tr = T.load(p)
        if p.stem not in eps:
            raise ValueError(f"trace for an unscheduled episode: {p.name}")
        if p.stem in seen:
            raise ValueError(f"duplicate trace for {p.stem}")
        bad = trace_problems(tr, eps[p.stem], p.stem)
        if bad:
            raise ValueError(f"{p.name}: {bad}")
        seen[p.stem] = tr
    infra = {}
    spend = 0.0
    for q in sorted((Path(traces_root) / "infra_failed" / RUNNER).glob("*.json")):
        infra.setdefault(q.name.split(".")[0], []).append(q)
        spend += float(T.load(q).get("cost_usd") or 0)
    rows, status, banks = [], {}, {}
    for eid, ep in eps.items():
        if eid not in seen:
            status[eid] = "infra_exhausted" if len(infra.get(eid, [])) >= 2 else \
                "infra_failed_once" if infra.get(eid) else "unstarted"
            continue
        tr = seen[eid]
        rec = banks.setdefault(ep["edit"], T.load(T.at(ep["bank_record"])))
        row = S.score_episode(rec, tr)
        row["n_infra_attempts"] = len(infra.get(eid, []))
        rows.append(row)
        spend += float(tr.get("cost_usd") or 0)
        status[eid] = "scored" if row["scoreable"] else f"failure:{row['failure']}"
    return rows, status, round(spend, 6)


def run(traces_root=DATA / "episodes"):
    plan = T.load(DATA / "plan.json")
    rows, status, spend = score_traces(plan, traces_root)
    summ = S.summarize(rows, status, unreconciled=[], decision=DECISION)
    summ["totals"]["all_attempt_spend_usd"], summ["measure_scopes"] = spend, MEASURE_SCOPES
    return rows, summ


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default=str(DATA / "episodes"))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    rows, summ = run(Path(a.traces))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        S.write_csv(Path(a.out) / "scores.csv", rows)
        T.dump(Path(a.out) / "summary.json", summ)
    d = summ["decision"]
    ctl = [r for r in rows if r["role"] == "control"]
    print(f"{d['outcome']}: {d['signal']['genuine_miss_episodes']['num']}/{d['signal']['genuine_miss_episodes']['den']} "
          f"damaging episodes with a genuine miss; {sum(bool(r['control_fp']) for r in ctl)}/{len(ctl)} control "
          f"episodes with a false positive")
    if a.check:
        import score_run as SR
        bad = SR.compare(read_csv(HERE / "scores.csv"), rows)
        print(f"scores.csv: {'same outcome columns' if not bad else f'{len(bad)} differences'}")
        for x in bad[:20]:
            print("  ", x)
        return 1 if bad or same_numbers.check(json.loads(json.dumps(summ, default=str)), HERE / "summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
