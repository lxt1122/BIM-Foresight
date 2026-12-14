"""Offline replay of recorded Qwen episodes through the episode loop (no model, no server).

Each recorded assistant turn of a trace is returned, in order, by a fake vLLM server; the loop dispatches the tool
calls to the query engine, stops by its own rule and answers. The replay must issue the same tool calls with the same
arguments, get byte-identical tool results (sha256), and end with the same final answer and status. A0, P4 and M2
(stage 1, critic and revise) episodes are replayed. Needs the traces of the GitHub Release:
  BIMFORESIGHT_TRACES=<release>/traces python -m unittest tests.test_replay
"""
import json
import os
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import loop as RC  # noqa: E402
from bimforesight.agent import qwen_vllm as CV  # noqa: E402
from bimforesight.conditions import critic as M2  # noqa: E402

TRACES = Path(os.environ.get("BIMFORESIGHT_TRACES", ROOT.parent / "BIM-Foresight-release" / "traces"))
N_PER_RUN = int(os.environ.get("BIMFORESIGHT_REPLAY_N", "4"))
CFG = dict(vllm=dict(version="0.32.0", max_model_len=262144, kv_cache_dtype="fp8", kv_scale_note="",
                     enable_prefix_caching=True, tool_call_parser="qwen3_coder", reasoning_parser="qwen3"),
           models={"Qwen3.8-27B-FP8": dict(path="-", served_name="Qwen3.8-27B-FP8", revision="r",
                                           speculative_config=None, sampling=dict(temperature=0.6, top_p=0.95, top_k=20))},
           runner=dict(max_tokens=65536, request_timeout_s=3600, concurrency=1))


class FakeServer(CV.Server):
    """returns the recorded assistant turns in order"""

    def __init__(self, turns):
        super().__init__(CFG, "Qwen3.8-27B-FP8", "http://127.0.0.1:9/v1")
        self.turns, self.k, self.version = list(turns), 0, "0.32.0"

    def health(self):
        return dict(ok=True)

    def send(self, req, timeout=None, role="agent"):
        t = self.turns[self.k]
        self.k += 1
        calls = [dict(id=c.get("id"), type="function", function=dict(name=c.get("name"), arguments=c.get("arguments")))
                 for c in t.get("tool_calls") or []]
        msg = dict(role="assistant", content=t.get("content"), tool_calls=calls or None)
        if t.get("reasoning") is not None:
            msg["reasoning"] = t["reasoning"]
        u = dict(t.get("usage") or {}, role=role)
        return dict(model=t.get("model"), choices=[dict(message=msg, finish_reason=t.get("finish_reason"))], usage=u)


class _Att:
    attempt_id, no, rec = "replay", 1, {}

    def reserve(self, *a, **k):
        return None

    def settle(self, *a, **k):
        return None

    class journal:
        d = {}


def episode_of(tr):
    plan = {"probe_h": "data/mr48/plan.json", "hx": "data/hx/plan.json", "twp": "data/twp/plan.json"}
    edit = tr["edit"]
    p = plan["twp"] if edit.startswith("TWP") else plan["hx"] if int(edit[1:3]) >= 17 else plan["probe_h"]
    eps = {e["episode_id"]: e for v in T.load(T.at(p)).values() if isinstance(v, dict) for e in v.get("episodes") or []}
    ep = dict(eps[tr["item_episode_id"]])
    ep.update(episode_id=tr["episode_id"], item_episode_id=tr["item_episode_id"], arm=tr["arm"],
              arm_repeat=tr["arm_repeat"], max_turns=tr["max_turns"], runner=CV.RUNNER)
    return ep


def replay(tr):
    arm = tr["arm_spec"]
    server = FakeServer([t for t in tr["turns"]])
    conv = CV.Conversation(episode_of(tr), server, arm, att=_Att())
    if arm.get("graph") == "m2":
        M2.run_m2(conv, arm)
    else:
        M2.run_followups(conv, arm, conv.run_until_answer())
    return conv.finish(1)


def key(c):
    return (c["name"], json.dumps(c["args"], sort_keys=True), c["result_sha256"])


class ReplayQwen(unittest.TestCase):
    def check_run(self, rel):
        d = TRACES / rel
        if not d.is_dir():
            self.skipTest(f"no traces at {d}")
        paths = sorted(p for p in d.rglob("*.json") if "infra_failed" not in p.parts)
        random.Random(11).shuffle(paths)
        done = 0
        for p in paths:
            tr = T.load(p)
            if tr.get("status") != "completed" or tr["edit"].startswith("TWP"):
                continue
            with self.subTest(episode=tr["episode_id"]):
                new = replay(tr)
                self.assertEqual([key(c) for c in new["tool_calls"]], [key(c) for c in tr["tool_calls"]])
                self.assertEqual(new["final_text"], tr["final_text"])
                self.assertEqual(new["status"], tr["status"])
            done += 1
            if done >= N_PER_RUN:
                break
        self.assertGreater(done, 0)

    def test_a0(self):
        self.check_run("mr48/qwen/a0")

    def test_p4_m2(self):
        self.check_run("mr48/qwen/p4_m2")


if __name__ == "__main__":
    unittest.main()
