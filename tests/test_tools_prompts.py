"""Tool outputs and prompts against the recorded traces.

2b: every recorded tool call of a trace is re-executed by the query engine of its episode; each result's sha256 must
    equal the recorded result_sha256 (BIMFORESIGHT_FULL=1: every trace of every run; default: 25 per run).
2c: the system prompt and the task prompt rendered by the package equal the sha256 recorded in every trace and bank
    record; the tool list equals the condition's tools; for Sonnet the user prompt actually sent (task prompt + arm
    suffix + candidate list) has the recorded sha256.
Needs the traces of the GitHub Release (skipped without them)."""
import os
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import loop as RC  # noqa: E402
from bimforesight.agent import prompts as PQ  # noqa: E402
from bimforesight.agent import tools as P  # noqa: E402
from bimforesight.benchmark import bank as B  # noqa: E402
from bimforesight.conditions import candidates_io as CI  # noqa: E402

TRACES = Path(os.environ.get("BIMFORESIGHT_TRACES", ROOT.parent / "BIM-Foresight-release" / "traces"))
FULL = os.environ.get("BIMFORESIGHT_FULL") == "1"
RUNS = ("probe_h/qwen", "probe_h/sonnet", "mr48/qwen/a0", "mr48/qwen/p1_p2", "mr48/qwen/p4_m2", "mr48/qwen/i1_i2",
        "hx/qwen/a0", "mr48/sonnet/a0", "mr48/sonnet/p2", "mr48/sonnet/p4_m2", "mr48/sonnet/i1_i2", "twp/qwen/a0_m2",
        "twp/sonnet/a0")


def plan_episodes(_cache={}):
    if not _cache:
        for p in ("data/mr48/plan.json", "data/hx/plan.json", "data/twp/plan.json"):
            for v in T.load(T.at(p)).values():
                if isinstance(v, dict):
                    for e in v.get("episodes") or []:
                        _cache.setdefault(e["episode_id"], e)
    return _cache


def episode_of(tr):
    ep = dict(plan_episodes()[tr.get("item_episode_id") or tr["episode_id"]])
    if ep.get("contract") == "tuwien_probe":
        ep["prepared_ifc"] = str(ROOT / "models/tuwien/prepared/tuwien_prepared.ifc")
    return ep


def traces(run):
    d = TRACES / run
    ps = sorted(p for p in d.rglob("*.json") if "infra_failed" not in p.parts and p.stem.count("__") >= 2)
    if not FULL:
        random.Random(7).shuffle(ps)
        ps = ps[:25]
    return ps


class ToolsAndPrompts(unittest.TestCase):
    def setUp(self):
        if not TRACES.is_dir():
            self.skipTest(f"no traces at {TRACES}")

    def test_2b_tool_results(self):
        n_calls = 0
        for run in RUNS:
            if run.startswith("twp") and not (ROOT / "models/tuwien/prepared/tuwien_prepared.ifc").exists():
                continue
            for p in traces(run):
                tr = T.load(p)
                m = RC.materialize(episode_of(tr))
                for c in tr.get("tool_calls") or []:
                    if c.get("invalid_args"):
                        continue
                    out = m["tracer"].call(c["name"], c["args"])
                    with self.subTest(run=run, episode=tr["episode_id"], call=c["call_index"]):
                        self.assertEqual(T.sha(out), c["result_sha256"])
                    n_calls += 1
        self.assertGreater(n_calls, 0)
        print(f"2b: {n_calls} tool calls re-executed")

    def test_2c_prompts(self):
        for suite in ("mr48", "hx"):
            s = B.Suite(T.DATA / suite)
            for rec in B.load_bank(s):
                aliases = T.load_aliases(rec["alias_file"])
                for cond, meta in rec["prompts"].items():
                    self.assertEqual(T.sha(B.user_prompt(s, rec["actions"], cond, aliases)), meta["sha256"])
        n = 0
        for run in RUNS:
            for p in traces(run):
                tr = T.load(p)
                ep = episode_of(tr)
                with self.subTest(run=run, episode=tr["episode_id"]):
                    self.assertEqual(tr["system_prompt_sha256"], T.sha(PQ.SYSTEM_PROMPT))
                    self.assertEqual(tr["prompt_sha256"], ep["prompt_sha256"])
                    self.assertEqual(T.sha(T.at(ep["prompt"]).read_text(encoding="utf-8")), ep["prompt_sha256"])
                    self.assertEqual(tr["tools"], P.tool_names(tr["cond"]))
                    if tr.get("user_prompt_sha256_sent"):
                        arm = tr.get("arm_spec") or {}
                        user = T.at(ep["prompt"]).read_text(encoding="utf-8") + (arm.get("user_suffix") or "")
                        if arm.get("item_suffix"):
                            user += CI.entry(arm["item_suffix"]["file"], tr["item_episode_id"])["suffix"]
                        self.assertEqual(tr["user_prompt_sha256_sent"], T.sha(user))
                n += 1
        print(f"2c: {n} traces checked")


if __name__ == "__main__":
    unittest.main()
