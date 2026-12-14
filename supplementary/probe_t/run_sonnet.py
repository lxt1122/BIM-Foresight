"""Run Probe T's 28 episodes with claude-sonnet-5-5 through the Claude Agent SDK (model calls; not needed to
reproduce the summary).

  python supplementary/probe_t/run_sonnet.py --check            # offline: materialise every episode, build the tool
                                                                 # server and SDK options, assert tool isolation, call
                                                                 # one tool handler (no model call)
  python supplementary/probe_t/run_sonnet.py --run --run-dir DIR # the scheduled episodes, serially; needs a Claude
                                                                 # account login for the SDK
  python supplementary/probe_t/score.py --traces DIR/traces      # score the new traces

Each episode is one bimforesight.agent.claude_sdk.transport.run_episode: an in-process MCP server exposes only the
condition's query tools over the episode's baseline IFC (data/scenes) with its alias overlay (data/aliases); the
system prompt and the task prompt (data/prompts) must match the sha256 the schedule (data/plan.json) binds. Model and
effort come from the schedule. The run directory holds the journal, the ledger and traces/T-sonnet/<episode_id>.json;
an infrastructure failure is archived and the episode re-runs once, every other outcome is final, and USD is recorded
but never capped.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from bimforesight import common as T  # noqa: E402
from bimforesight.agent import loop as RC  # noqa: E402
from bimforesight.agent import prompts as PQ  # noqa: E402

PLAN = HERE / "data" / "plan.json"


def check(plan):
    from bimforesight.agent.claude_sdk import transport as TS
    eps = plan["sonnet"]["episodes"]
    n_bad = 0
    with tempfile.TemporaryDirectory() as cwd:
        for ep in eps:
            m = RC.materialize(ep)
            cfg, _ = TS.build_server(m["tracer"], ep["cond"])
            opts = TS.options_for(plan, cfg, ep["cond"], ep["max_turns"], None, cwd)
            bad = TS.isolation_problems(opts, ep["cond"], TS.cli_argv(opts), plan["sonnet"]["model"])
            listed = asyncio.run(TS.list_server_tools(cfg, with_meta=True))
            if [x[0] for x in listed] != [t["name"] for t in PQ.tool_specs(ep["cond"])]:
                bad.append(f"server lists {[x[0] for x in listed]}")
            r = asyncio.run(TS.call_server_tool(cfg, "get_building_summary", {}))
            if r.is_error or '"element_counts"' not in r.content[0].text:
                bad.append("get_building_summary handler failed")
            n_bad += bool(bad)
            print(f"{ep['seq']:2d} {ep['episode_id']:42s} tools={len(listed)} {'OK' if not bad else bad}")
    print(f"{len(eps) - n_bad}/{len(eps)} episodes isolated and materialised (no model call); "
          f"model={plan['sonnet']['model']} effort={plan['sonnet']['effort']}")
    return 1 if n_bad else 0


def run(plan, run_dir):
    from bimforesight.agent.claude_sdk import transport as TS
    scrubbed = TS.scrub_env()
    with RC.run_dir_paths(run_dir), tempfile.TemporaryDirectory() as cwd:
        return RC.run_batch(plan, plan["sonnet"]["episodes"],
                            lambda ep, att: asyncio.run(TS.run_episode(ep, plan, cwd, att, scrubbed=scrubbed)),
                            scope="sonnet", usd=True, cap_usd=None)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--run-dir")
    a = ap.parse_args(argv)
    plan = T.load(PLAN)
    if a.check:
        return check(plan)
    if a.run:
        if not a.run_dir:
            raise SystemExit("--run needs --run-dir")
        return run(plan, Path(a.run_dir))
    for ep in plan["sonnet"]["episodes"]:
        print(ep["seq"], ep["episode_id"], ep["block"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
