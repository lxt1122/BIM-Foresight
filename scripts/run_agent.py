"""Run new agent episodes (needs a GPU with vLLM for Qwen, or a Claude account login for Sonnet).

  # 1. items and arms of one experiment
  python scripts/run_agent.py prepare --model qwen --arm A0 --suite mr48 --k 5 --out runs/qwen_a0
  #    suites: mr48 (the 64-item intervention subset), mr48_a0 (all 64 Probe H edits), hx (32 extension items),
  #    twp (23 TU Wien items); arms: A0 P1 P2 P4 M2 I1 I2 (TWP: A0, M2); --k = repeats per item

  # 2a. Qwen on a vLLM server (scripts/slurm/ has the job templates)
  python scripts/run_agent.py qwen serve-args --config scripts/slurm/vllm_config.json --model Qwen3.8-27B-FP8 --port 8000
  python scripts/run_agent.py qwen split --items runs/qwen_a0/items.json --arms runs/qwen_a0/arms.json --run-name qwen_a0 --out runs/qwen_a0/shards
  python scripts/run_agent.py qwen run --config scripts/slurm/vllm_config.json --model Qwen3.8-27B-FP8 --shard runs/qwen_a0/shards/shard_000.json --base-url http://127.0.0.1:8000/v1 --out-root runs
  python scripts/run_agent.py qwen merge --run-dir runs/qwen_a0 --split runs/qwen_a0/shards
  python scripts/run_agent.py qwen score --run-dir runs/qwen_a0 --split runs/qwen_a0/shards      # -> merged/scores.csv
  python scripts/run_agent.py qwen resolve --run-dir runs/qwen_a0/shard_000 --attempt-id ID --note "<failure type>" --retry

  # 2b. Sonnet through the Claude Agent SDK (TWP runs: add --token-cap N, main-loop tokens of every attempt)
  python scripts/run_agent.py sonnet run --items runs/sonnet_a0/items.json --arms runs/sonnet_a0/arms.json --run-dir runs/sonnet_a0
  python scripts/run_agent.py sonnet status --run-dir runs/sonnet_a0
  python scripts/run_agent.py sonnet score --items runs/sonnet_a0/items.json --arms runs/sonnet_a0/arms.json --run-dir runs/sonnet_a0
  python scripts/run_agent.py sonnet resolve --run-dir runs/sonnet_a0 --attempt-id ID --note "<what ended the process>"

The vLLM server key is read from the environment variable VLLM_API_KEY, never from the command line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402

SUITES = {"mr48": "mr48_subset64.json", "mr48_a0": "mr48_a0_64.json", "hx": "hx_a0_32.json", "twp": "twp23.json"}
ARMS = {"qwen": {"A0": "qwen_a0.json", "P1": "qwen_p1_p2.json", "P2": "qwen_p1_p2.json", "P4": "qwen_p4_m2.json",
                 "M2": "qwen_p4_m2.json", "I1": "qwen_i1_i2.json", "I2": "qwen_i1_i2.json"},
        "sonnet": {"A0": "sonnet_a0.json", "P1": "sonnet_p1.json", "P2": "sonnet_p2.json", "P4": "sonnet_p4_m2.json",
                   "M2": "sonnet_p4_m2.json", "I1": "sonnet_i1_i2.json", "I2": "sonnet_i1_i2.json"}}
TWP_ARMS = {"qwen": "qwen_twp.json", "sonnet": "sonnet_twp_a0.json"}


def prepare(model, arm, suite, k, out):
    """items.json (the suite's items) and arms.json (the arm exactly as it ran, with `repeats` = k)"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = T.load(T.DATA / "items" / SUITES[suite])
    if model == "sonnet" and suite == "mr48":
        items = T.load(T.DATA / "items" / "sonnet_subset64.json")      # the same 64 items in the Sonnet run order
    src = TWP_ARMS[model] if suite == "twp" else ARMS[model][arm]
    arms = [dict(a, repeats=k) for a in T.load(T.DATA / "arms" / src) if a["arm"] == arm]
    if not arms:
        raise SystemExit(f"arm {arm} is not defined for model {model} on suite {suite}")
    T.dump(out / "items.json", items)
    T.dump(out / "arms.json", arms)
    print(f"{len(items)} items x arm {arm} x k={k} -> {out}")
    return 0


def qwen(a):
    from bimforesight.agent import qwen_runs as CR
    from bimforesight.agent import qwen_vllm as CV
    cfg = CV.load_config(a.config or ROOT / "scripts" / "slurm" / "vllm_config.json")
    if a.cmd == "serve-args":
        print("\n".join(CR.serve_args(cfg, a.model, a.port)))
        return 0
    if a.cmd == "check-weights":
        ok, msg = CR.check_weights(cfg, a.model)
        print(msg)
        return 0 if ok else 2
    if a.cmd == "split":
        print(json.dumps(CR.split(a.items, a.arms, a.out, a.run_name, cfg,
                                  int(a.items_per_shard) if a.items_per_shard else None), indent=1))
        return 0
    if a.cmd == "run":
        job = dict(job_id=a.job_id, node=None, startup_s=float(a.startup_s) if a.startup_s else None,
                   job_start_epoch=float(a.job_start_epoch) if a.job_start_epoch else None, **CR.gpu_info())
        rc = CR.run_shard(cfg, a.model, a.shard, a.base_url, os.environ.get("VLLM_API_KEY"), job, a.out_root)
        print(f"shard finished rc={rc}")
        return rc
    if a.cmd in ("merge", "score") and not (a.run_dir and a.split):
        raise SystemExit(f"qwen {a.cmd} needs --run-dir <output_root>/<run-name> and --split <the split's shards dir>")
    if a.cmd == "merge":
        rc, rep = CR.merge(a.run_dir, a.split)
        print(json.dumps(rep, indent=1))
        return rc
    if a.cmd == "score":
        rows = CR.score(a.run_dir, a.split)
        print(f"scored {len(rows)} final episodes -> {Path(a.run_dir) / 'merged' / 'scores.csv'}")
        return 0
    if a.cmd == "resolve":
        if not a.retry:
            raise SystemExit("resolve needs --retry: a killed attempt is recorded as an infrastructure attempt")
        return CR.resolve(a.run_dir, a.attempt_id, a.note)
    raise SystemExit(f"unknown qwen command {a.cmd}")


def sonnet(a):
    from bimforesight.agent.claude_sdk import runs as SR
    if a.cmd == "run":
        return SR.run(a.arms, a.items, a.run_dir, stop_at=a.stop_at, concurrency=int(a.concurrency or 2),
                      token_cap=int(a.token_cap) if a.token_cap else None)
    if a.cmd == "status":
        print(json.dumps(SR.status(a.run_dir), indent=1, default=str))
        return 0
    if a.cmd == "score":
        rows = SR.score(a.run_dir, a.arms, a.items)
        print(f"scored {len(rows)} final episodes -> {Path(a.run_dir) / 'merged' / 'scores.csv'}")
        return 0
    if a.cmd == "resolve":
        return SR.resolve(a.run_dir, a.attempt_id, a.note)
    raise SystemExit(f"unknown sonnet command {a.cmd}")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runner", choices=("prepare", "qwen", "sonnet"))
    ap.add_argument("cmd", nargs="?")
    for k in ("--model", "--arm", "--suite", "--k", "--out", "--config", "--port", "--items", "--arms", "--run-name",
              "--items-per-shard", "--shard", "--base-url", "--job-id", "--startup-s", "--job-start-epoch",
              "--out-root", "--run-dir", "--split", "--attempt-id", "--note", "--stop-at", "--concurrency",
              "--token-cap"):
        ap.add_argument(k)
    ap.add_argument("--retry", action="store_true")
    a = ap.parse_args(argv)
    if a.runner == "prepare":
        return prepare(a.model, a.arm, a.suite, int(a.k or 1), a.out)
    return qwen(a) if a.runner == "qwen" else sonnet(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
