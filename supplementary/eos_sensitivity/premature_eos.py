"""Premature end-of-sequence turns in the Qwen traces; no model call.

  python supplementary/eos_sensitivity/premature_eos.py [--traces DIR] [--out FILE] [--check]

A premature-EOS turn ended with finish_reason "stop", no content and no tool call: the reasoning was cut mid-sentence
because vLLM ended the request on an EOS token. Counted over every model turn of the Qwen runs: MR48 (mr48/qwen a0,
p1_p2, p4_m2, i1_i2 and hx/qwen/a0) and TWP (twp/qwen/a0_m2). DIR is the traces folder of the GitHub Release
(default: the environment variable BIMFORESIGHT_TRACES, else ../BIM-Foresight-release/traces). --check compares the
counts with the shipped premature_turns.json.
Paper numbers: 14 of 14,098 MR48 turns (0.10%) and 11 of 1,417 TWP turns (0.78%).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import same_numbers  # noqa: E402

TRACES = Path(os.environ.get("BIMFORESIGHT_TRACES", ROOT.parent / "BIM-Foresight-release" / "traces"))
RUN_NAMES = ("mr48/qwen/a0", "hx/qwen/a0", "mr48/qwen/p1_p2", "mr48/qwen/p4_m2", "mr48/qwen/i1_i2", "twp/qwen/a0_m2")
FAMILY = {r: "TWP" if r.startswith("twp/") else "MR48" for r in RUN_NAMES}


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def traces(run, root=None, _cache={}):
    """the run's final traces in run order (shard, then episode id)"""
    key = (str(root or TRACES), run)
    if key not in _cache:
        ps = [p for p in (Path(root or TRACES) / run).rglob("*.json")
              if "infra_failed" not in p.parts and p.stem.count("__") >= 2]
        shard = {p: int(load(p).get("shard") or 0) for p in ps}
        _cache[key] = sorted(ps, key=lambda p: (shard[p], p.name))
    return _cache[key]


def premature(turn):
    return turn.get("finish_reason") == "stop" and not (turn.get("content") or "").strip() and not turn.get("tool_calls")


def turns(runs=RUN_NAMES, root=None):
    """[(run, episode_id, arm, turn record)] of every premature-EOS turn"""
    out = []
    for run in runs:
        for p in traces(run, root):
            t = load(p)
            out += [(run, t["episode_id"], t.get("arm"), x) for x in t.get("turns") or [] if premature(x)]
    return out


def count(root=None):
    res = {}
    for run in RUN_NAMES:
        n = k = 0
        for p in traces(run, root):
            xs = load(p).get("turns") or []
            n += len(xs)
            k += sum(premature(x) for x in xs)
        res[run] = dict(family=FAMILY[run], turns=n, premature=k)
    fam = {}
    for f in ("MR48", "TWP"):
        n = sum(v["turns"] for v in res.values() if v["family"] == f)
        k = sum(v["premature"] for v in res.values() if v["family"] == f)
        fam[f] = dict(turns=n, premature=k, rate_pct=round(100 * k / n, 2))
    lst = [dict(run=r, episode_id=e, arm=a, turn=int(x["turn"]), role=x.get("role") or "agent",
                completion_tokens=(x.get("usage") or {}).get("completion_tokens")) for r, e, a, x in turns(root=root)]
    return dict(runs=res, families=fam, turns=lst)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default=str(TRACES))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.traces).is_dir():
        print(f"skip: no traces at {a.traces}")
        return 0
    res = count(a.traces)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for f, v in res["families"].items():
        print(f"{f}: {v['premature']} of {v['turns']} turns ({v['rate_pct']}%)")
    if a.check:
        return 1 if same_numbers.check(res, HERE / "premature_turns.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
