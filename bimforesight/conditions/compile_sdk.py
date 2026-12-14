"""I2 compile draws through the Claude Agent SDK."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from bimforesight.conditions import rule_map as I2

T = I2.T
MODEL_DIR = "sonnet"


def sonnet_run():
    """the Sonnet runner's quota watcher and classification (claude_sdk.runs.watch / result_signals), imported lazily"""
    from bimforesight.agent.claude_sdk import runs as SR
    return SR


def options(model, effort, cwd):
    from bimforesight.agent.claude_sdk import transport as TS
    from bimforesight.agent import loop as RC
    sdk = TS.sdk
    return sdk.ClaudeAgentOptions(
        tools=[], allowed_tools=[], disallowed_tools=list(RC.BUILTIN_TOOLS), mcp_servers={}, strict_mcp_config=True,
        setting_sources=[], skills=[], plugins=[], system_prompt=I2.COMPILE_SYSTEM, model=model, effort=effort,
        max_turns=1, permission_mode="dontAsk", cwd=str(cwd), extra_args=dict(TS.EXTRA_ARGS))


def tokens_of_sdk_usage(u):
    """SDK result usage -> {prompt_tokens (input + cache creation + cache read), completion_tokens (output),
    reasoning_tokens (thinking, when reported)}; a missing count is None"""
    u = u if isinstance(u, dict) else {}
    parts = [u.get(k) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")]
    ok = all(I2._count(v) for v in parts[:1]) and all(v is None or I2._count(v) for v in parts[1:])
    th = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    return dict(prompt_tokens=sum(v or 0 for v in parts) if ok else None,
                completion_tokens=u.get("output_tokens") if I2._count(u.get("output_tokens")) else None,
                reasoning_tokens=th if I2._count(th) else None)


async def one(n, messages, plan, out_dir, query=None):
    """one compile through the Sonnet stream consumer (claude_sdk.transport.drive): the CLI's init is verified
    (no tool, the requested model, dontAsk, apiKeySource none = account), every assistant turn must come from the
    requested model, and a ResultError after a final result keeps that result's classification. Quota as the Sonnet
    runner classifies it (claude_sdk.runs.watch on the stream: a rejected RateLimitEvent, an assistant rate_limit /
    billing_error; claude_sdk.runs.result_signals: HTTP 429 or a limit text) on a run that did not complete, or
    infrastructure -> failed/ (asked again, no compile consumed); any other outcome is the model's compile."""
    import types
    from bimforesight.agent.claude_sdk import transport as TS
    SR = sonnet_run()
    p = out_dir / f"compile_{n}.json"
    if p.exists():
        return T.load(p)
    s = plan["sonnet"]
    rec = dict(compiler=MODEL_DIR, model=s["model"], effort=s["effort"], compile_no=n,
               started=datetime.now().isoformat(timespec="seconds"), messages=messages,
               messages_sha256=T.sha(json.dumps(messages, sort_keys=True)),
               transport="claude-agent-sdk, Claude Agent SDK, no tools, max_turns 1")
    tr = dict(turns=[], models=[], status=None, cost_usd=None, model_requested=s["model"])
    t0 = time.time()
    sigs, warnings = [], []
    with tempfile.TemporaryDirectory() as cwd:
        opts = options(s["model"], s["effort"], cwd)
        await TS.drive(SR.watch((query or TS.sdk.query)(prompt=messages[1]["content"], options=opts), sigs, warnings),
                       tr, types.SimpleNamespace(turn=0, calls=[]), expect=dict(tools=[], model=s["model"]))
    if tr["status"] == "completed" and not tr.get("foreground_model_ok"):
        tr["status"] = "served_model_mismatch"                # the model's outcome, never (identity check)
    refused = "refusal" in (tr.get("stop_reason"), tr.get("final_stop_reason"))
    if refused:                       # the API's refusal (it can arrive as an api_error): the model's compile, invalid
        tr["status"] = "refused"
    sigs += SR.result_signals(tr) if (sigs or tr["status"] != "completed") else []
    quota = bool(sigs) and tr["status"] != "completed"           # held, as claude_sdk.runs: never the model's compile
    texts = [b["text"] for t in tr["turns"] for b in t.get("blocks", []) if b.get("type") == "text"]
    rec.update(status=tr["status"], content=tr.get("final_text") if tr.get("final_text") is not None else
               (chr(10).join(texts) or None), usage=tr.get("usage_total"), tokens=tokens_of_sdk_usage(tr.get("usage_total")),
               cost_usd_api_equivalent=tr.get("cost_usd"), served_models=tr.get("foreground_models") or [],
               init=tr.get("init"), init_verified=tr.get("init_verified"), init_problems=tr.get("init_problems"),
               model_usage=tr.get("model_usage"), exception=tr.get("exception"),
               infra=quota or (bool(tr.get("exception_infra")) and not refused), quota_signal=quota,
               quota_signals=sigs or None, rate_limit_warnings=warnings or None, refused=refused and not quota,
               latency_s=round(time.time() - t0, 2))
    if rec["infra"]:
        T.dump(out_dir / "failed" / f"compile_{n}.{int(t0)}.json", rec)
    else:
        T.dump(p, rec)
    return rec


async def run(n=I2.N_COMPILES, out_dir=None, query=None, scrub=True, deadline=None, clock=datetime.now):
    """-> rc 0 when compile_1..n exist, 3 when one ended on quota / transport or a missing slot was held back by
    `deadline` (the queue's fixed stop-at, checked before each missing slot is dispatched); run again later"""
    from bimforesight.agent.claude_sdk import transport as TS
    if scrub:
        TS.scrub_env()
    plan = T.load(T.at("data/mr48/plan.json"))
    out_dir = Path(out_dir or I2.compile_dir(MODEL_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)
    messages = I2.compile_input()
    recs = []
    for k in range(1, n + 1):
        if deadline is not None and not (out_dir / f"compile_{k}.json").is_file() and clock() >= deadline:
            print(f"compile_{k}: not dispatched, stop-at {deadline.isoformat(timespec='minutes')} reached")
            break
        r = await one(k, messages, plan, out_dir, query)
        recs.append(r)
        if r.get("infra"):                            # quota or transport: stop, keep what exists
            break
    T.dump(out_dir / "compile_summary.json", dict(
        model=plan["sonnet"]["model"], n=n, statuses=[r["status"] for r in recs],
        retained_draw_tokens=I2.sum_tokens([r.get("tokens") for r in recs if not r.get("infra")]),
        failed_attempts=I2.failed_attempts(out_dir),
        note="compile tokens are logged separately from the episodes (not amortised in Figure 4)"))
    return 0 if all((out_dir / f"compile_{k}.json").is_file() for k in range(1, n + 1)) else 3


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=I2.N_COMPILES)
    ap.add_argument("--deadline", help="ISO time (the queue's stop-at): no missing compile is dispatched after it")
    a = ap.parse_args(argv)
    rc = asyncio.run(run(a.n, deadline=datetime.fromisoformat(a.deadline) if a.deadline else None))
    print(f"sonnet compile finished rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
