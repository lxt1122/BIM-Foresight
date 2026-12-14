"""New runs end to end, offline, with the public commands of scripts/run_agent.py.

Qwen: prepare -> split -> one attempt left open as by a killed job -> resolve --retry -> run the shard against the
mock vLLM server (agent.openai_wire.mock_server), which replays the recorded turns of the shipped example trace
results/examples/qwen_hit_H01_route_2hop.json -> merge -> score; the scored row equals the shipped one.
Sonnet: prepare, then `score` on a run dir assembled from the two shipped Sonnet example traces; the scored rows equal
the shipped ones. TWP on Sonnet: the preflight refuses a run dir whose earlier attempts bound another suite digest.
No model is called."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import loop as RC  # noqa: E402
from bimforesight.agent import openai_wire as VF  # noqa: E402
from bimforesight.agent import qwen_runs as CR  # noqa: E402
from bimforesight.agent import qwen_vllm as CV  # noqa: E402

EXAMPLES = ROOT / "results" / "examples"
ITEM = dict(plan="data/mr48/plan.json", episode_id="H01_route_2hop__REL-Query__R1")
OUTCOME = ("status", "scoreable", "hits", "misses", "false_pos", "recall", "missed_ids")


def cli(*args):
    r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "run_agent.py"), *map(str, args)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout + r.stderr


def rows(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def shipped_row(run, episode_id):
    return next(r for r in rows(ROOT / "results" / run / "scores.csv") if r["episode_id"] == episode_id)


def replies(trace):
    """the recorded assistant turns as vLLM chat completions, in order"""
    out = []
    for t in trace["turns"]:
        calls = [dict(id=c.get("id"), type="function", function=dict(name=c.get("name"), arguments=c.get("arguments")))
                 for c in t.get("tool_calls") or []]
        msg = dict(role="assistant", content=t.get("content"), reasoning_content=t.get("reasoning"))
        if calls:
            msg["tool_calls"] = calls
        u = {k: v for k, v in (t.get("usage") or {}).items() if k in ("prompt_tokens", "completion_tokens",
                                                                      "total_tokens", "completion_tokens_details")}
        out.append(dict(id="chatcmpl-x", object="chat.completion", model=t.get("model"), usage=u,
                        choices=[dict(index=0, finish_reason=t.get("finish_reason"), message=msg)]))
    return out


class QwenRun(unittest.TestCase):
    def test_prepare_split_run_merge_score(self):
        tr = T.load(EXAMPLES / "qwen_hit_H01_route_2hop.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rc, out = cli("prepare", "--model", "qwen", "--arm", "A0", "--suite", "mr48", "--k", 1, "--out", tmp)
            self.assertEqual(rc, 0, out)
            (tmp / "items.json").write_text(json.dumps([ITEM]), encoding="utf-8")
            rc, out = cli("qwen", "split", "--items", tmp / "items.json", "--arms", tmp / "arms.json",
                          "--run-name", "fixture", "--out", tmp / "shards")
            self.assertEqual(rc, 0, out)
            self.assertEqual(T.load(tmp / "shards" / "split.json")["n_shards"], 1)
            shard = tmp / "shards" / "shard_000.json"
            run_dir = tmp / "runs" / "fixture"
            sd = run_dir / "shard_000"
            ep = CR.shard_episodes(T.load(shard))[0]
            with RC.run_dir_paths(sd):                  # an attempt left open by a killed job
                J = RC.Journal(CR.SCOPE)
                a = J.admit(ep, CV.RUNNER, 1, None, None, ("-", False))
                J.before_request(a, 1, None)
            rc, out = cli("qwen", "resolve", "--run-dir", sd, "--attempt-id", a["attempt_id"], "--note", "job killed",
                          "--retry")
            self.assertEqual(rc, 0, out)
            cfg = CV.load_config(ROOT / "scripts" / "slurm" / "vllm_config.json")
            cfg["vllm"].update(version="0.34.0", max_model_len=VF._Mock.mml)
            cfg["runner"]["concurrency"] = 1
            served = cfg["models"]["Qwen3.8-27B-FP8"]["served_name"]
            script = iter(replies(tr))
            with VF.mock_server(served, lambda body: next(script)) as (url, _):
                rc = CR.run_shard(cfg, "Qwen3.8-27B-FP8", shard, url, VF.MOCK_KEY, dict(job_id="local"),
                                  tmp / "runs", log=lambda *x: None)
            self.assertEqual(rc, 0)
            rc, out = cli("qwen", "merge", "--run-dir", run_dir, "--split", tmp / "shards")
            self.assertEqual(rc, 0, out)
            rc, out = cli("qwen", "score", "--run-dir", run_dir, "--split", tmp / "shards")
            self.assertEqual(rc, 0, out)
            (got,) = rows(run_dir / "merged" / "scores.csv")
            want = shipped_row("mr48/qwen/a0", tr["episode_id"])
            self.assertEqual({k: got[k] for k in OUTCOME}, {k: want[k] for k in OUTCOME})
            led = rows(run_dir / "merged" / "ledger.csv")
            self.assertEqual([(r["attempt"], r["infra"]) for r in led], [("1", "True"), ("2", "False")])


class SonnetScore(unittest.TestCase):
    def test_prepare_and_score_fixture_run(self):
        from bimforesight.agent.claude_sdk import runs as SR
        trs = [T.load(EXAMPLES / f"sonnet_{x}_H01_route_2hop.json") for x in ("miss", "hit")]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rc, out = cli("prepare", "--model", "sonnet", "--arm", "A0", "--suite", "mr48", "--k", 4, "--out", tmp)
            self.assertEqual(rc, 0, out)
            (tmp / "items.json").write_text(json.dumps([ITEM]), encoding="utf-8")
            run_dir = tmp / "run"
            eps = {e["episode_id"]: e for e in SR.episodes([ITEM], CR.load_arms(tmp / "arms.json"))}
            with RC.run_dir_paths(run_dir):
                J = RC.Journal(SR.SCOPE)
                for tr in trs:
                    ep = eps[tr["episode_id"]]
                    a = J.admit(ep, SR.RUNNER, 1, None, None, ("-", False))
                    tr = dict(tr, attempt_id=a["attempt_id"], billing="not_usd", cost_usd=None, cost_missing=False)
                    path = RC.trace_path(ep, SR.RUNNER)
                    T.dump(path, tr)
                    RC.ledger_append(dict(time=tr["started"], runner=SR.RUNNER, episode_id=ep["episode_id"], attempt=1,
                                          attempt_id=a["attempt_id"], status=tr["status"], infra=False,
                                          billing="not_usd", cost_usd=None, cost_missing=False))
                    J.finalize(a, tr, True, path)
            rc, out = cli("sonnet", "score", "--items", tmp / "items.json", "--arms", tmp / "arms.json",
                          "--run-dir", run_dir)
            self.assertEqual(rc, 0, out)
            got = {r["episode_id"]: r for r in rows(run_dir / "merged" / "scores.csv")}
            self.assertEqual(len(got), 2)
            for tr in trs:
                want = shipped_row("mr48/sonnet/a0", tr["episode_id"])
                self.assertEqual({k: got[tr["episode_id"]][k] for k in OUTCOME}, {k: want[k] for k in OUTCOME})


class SonnetTwpPreflight(unittest.TestCase):
    def test_mismatched_digest_refused(self):
        from bimforesight.agent.claude_sdk import twp as SX
        items = T.load(T.DATA / "items" / "twp23.json")
        arms = CR.load_arms(T.DATA / "arms" / "sonnet_twp_a0.json")
        with tempfile.TemporaryDirectory() as tmp:
            bad, sha, _ = SX.preflight(items, arms, tmp)
            self.assertFalse([b for b in bad if "digest" in b])
            with RC.run_dir_paths(tmp):
                RC.ledger_append(dict(runner="T-sonnet", episode_id="x", attempt_id="y", manifest_sha256="0" * 64))
            bad, sha2, _ = SX.preflight(items, arms, tmp)
            self.assertEqual(sha, sha2)
            self.assertTrue([b for b in bad if "bind TWP digest" in b], bad)


if __name__ == "__main__":
    unittest.main()
