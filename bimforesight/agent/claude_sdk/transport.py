"""One Sonnet episode through the Claude Agent SDK: in-process MCP tool server, isolated options, delivery
matching.

The SDK options keep the tested model isolated: no built-in tools (`tools=[]` and an explicit disallow list), no
Every tool_use id is matched to the tool-result frame the CLI delivered, byte for byte with the engine output; only
delivered results count as evidence."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import loop as RC
from bimforesight.agent import prompts as PQ

import claude_agent_sdk as sdk  # noqa: E402

SERVER = "probe_t"
MAX_RESULT_CHARS = 25_000
EXTRA_ARGS = {"no-session-persistence": None}


def mcp_name(tool):
    return f"mcp__{SERVER}__{tool}"


def allowed_tools(cond):
    return [mcp_name(t["name"]) for t in PQ.tool_specs(cond)]          # the names do not depend on batched_rel


def build_server(tracer, cond):
    """-> (McpSdkServerConfig, [SdkMcpTool]); tool definitions = agent.prompts.TOOL_SPECS (shared with T-qwen)"""
    tools = []
    for spec in PQ.tool_specs(cond, getattr(tracer.engine, "batched_rel", False)):
        name = spec["name"]

        async def handler(args, _name=name):
            return {"content": [{"type": "text", "text": tracer.call(_name, args)}]}

        tools.append(sdk.SdkMcpTool(name=name, description=spec["description"], input_schema=spec["input_schema"],
                                    handler=handler,
                                    annotations=sdk.ToolAnnotations(readOnlyHint=True,
                                                                    maxResultSizeChars=MAX_RESULT_CHARS)))
    return sdk.create_sdk_mcp_server(name=SERVER, version="1.0.0", tools=tools), tools


def make_guard(cond):
    allow = set(allowed_tools(cond))

    async def pre_tool_use(input_data, tool_use_id, context):
        name = (input_data or {}).get("tool_name", "")
        if name in allow:
            return {}
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": f"tool {name!r} is not available in this task"}}

    return pre_tool_use


def build_options(server_cfg, cond, max_turns, budget_left, cwd, model, effort):
    return sdk.ClaudeAgentOptions(
        tools=[], allowed_tools=allowed_tools(cond), disallowed_tools=list(RC.BUILTIN_TOOLS),
        mcp_servers={SERVER: server_cfg}, strict_mcp_config=True, setting_sources=[], skills=[], plugins=[],
        system_prompt=PQ.SYSTEM_PROMPT, model=model, effort=effort, max_turns=max_turns,
        max_budget_usd=round(budget_left, 4) if budget_left is not None else None, permission_mode="dontAsk",
        cwd=str(cwd), extra_args=dict(EXTRA_ARGS),
        hooks={"PreToolUse": [sdk.HookMatcher(matcher=None, hooks=[make_guard(cond)], on_failure="block")]})


def options_for(plan, server_cfg, cond, max_turns, budget_left, cwd):
    s = plan["sonnet"]
    return build_options(server_cfg, cond, max_turns, budget_left, cwd, s["model"], s["effort"])


def bundled_cli():
    return Path(sdk.__file__).resolve().parent / "_bundled" / ("claude.exe" if sys.platform == "win32" else "claude")


def cli_argv(options):
    """the exact argv the SDK would launch (built offline; the CLI is NOT started)"""
    from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
    opts = sdk.ClaudeAgentOptions(**{**vars(options), "cli_path": str(bundled_cli())})
    return SubprocessCLITransport(prompt="", options=opts)._build_command()


async def list_server_tools(server_cfg, with_meta=False):
    h = server_cfg["instance"]._request_handlers["tools/list"].handler
    res = await h(None, None)
    if with_meta:
        return [(t.name, t.description, t.input_schema, t.annotations, getattr(t, "meta", None)) for t in res.tools]
    return [(t.name, t.description, t.input_schema) for t in res.tools]


async def call_server_tool(server_cfg, name, args):
    h = server_cfg["instance"]._request_handlers["tools/call"].handler
    return await h(None, types.SimpleNamespace(name=name, arguments=args))


def isolation_problems(options, cond, argv=None, model=None):
    bad = []
    want = allowed_tools(cond)
    if options.tools != []:
        bad.append(f"tools={options.tools!r} (built-ins not disabled)")
    if list(options.allowed_tools) != want:
        bad.append(f"allowed_tools={options.allowed_tools}")
    if not set(RC.BUILTIN_TOOLS) <= set(options.disallowed_tools):
        bad.append("disallowed_tools incomplete")
    if set(options.mcp_servers) != {SERVER} or not options.strict_mcp_config:
        bad.append("extra MCP servers possible")
    if options.setting_sources != []:
        bad.append(f"setting_sources={options.setting_sources}")
    if options.skills != [] or options.plugins or options.agents:
        bad.append(f"skills={options.skills!r} / plugins / agents configured")
    if options.permission_mode != "dontAsk":
        bad.append(f"permission_mode={options.permission_mode}")
    if any(not t.startswith(f"mcp__{SERVER}__") for t in options.allowed_tools):
        bad.append("non-MCP tool allowed")
    hm = (options.hooks or {}).get("PreToolUse") or []
    if not hm or any(getattr(m, "on_failure", None) != "block" for m in hm):
        bad.append("PreToolUse guard missing or not on_failure=block")
    if argv is not None:
        a = list(argv)
        val = lambda flag: a[a.index(flag) + 1] if flag in a else None  # noqa: E731
        if val("--tools") != "":
            bad.append("argv: --tools '' missing")
        if (val("--allowedTools") or "").split(",") != want:
            bad.append("argv: --allowedTools mismatch")
        if not set(RC.BUILTIN_TOOLS) <= set((val("--disallowedTools") or "").split(",")):
            bad.append("argv: --disallowedTools incomplete")
        for flag in ("--strict-mcp-config", "--setting-sources=", "--no-session-persistence"):
            if flag not in a:
                bad.append(f"argv: {flag} missing")
        if val("--permission-mode") != "dontAsk":
            bad.append("argv: --permission-mode dontAsk missing")
        mc = val("--mcp-config")
        if mc is None or set(json.loads(mc)["mcpServers"]) != {SERVER}:
            bad.append("argv: mcp-config servers mismatch")
        if (model and val("--model") != model) or val("--max-turns") != str(options.max_turns):
            bad.append("argv: model / max-turns mismatch")
    return bad


# ----------------------------------------------------------------------------- clean-shell preflight
SCRUB_PREFIXES = ("CLAUDE_CODE_",)
SCRUB_EXACT = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_PLUGIN_DATA", "CLAUDE_AGENT_SDK_VERSION",
               "CLAUDE_CONFIG_DIR_OVERRIDE")
API_AUTH_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX",
                 "ANTHROPIC_BASE_URL")


def scrub_env(environ=None):
    """    -> sorted list of the removed variable names (recorded in every trace)"""
    env = os.environ if environ is None else environ
    auth = [k for k in API_AUTH_VARS if env.get(k)]
    if auth:
        raise RC.RunRefused(f"{auth} set: Sonnet runs use the Claude account login of the Agent SDK; unset it")
    gone = sorted(k for k in list(env) if k.startswith(SCRUB_PREFIXES) or k in SCRUB_EXACT)
    for k in gone:
        env.pop(k, None)
    return gone


# ----------------------------------------------------------------------------- result classification
TRUNCATION_STOPS = ("max_tokens", "model_context_window_exceeded")


def classify(subtype, terminal_reason, is_error, api_error_status, stop_reason=None):
    """-> (status, infra)"""
    st, rs = str(subtype or ""), str(terminal_reason or "")
    if st == "error_max_turns" or rs == "max_turns":
        return "max_turns", False
    if "budget" in st or "budget" in rs:
        return "budget_abort", False
    if not is_error:
        if stop_reason in TRUNCATION_STOPS:
            return "truncated", False
        if stop_reason == "refusal":
            return "error", False
        return "completed", False
    code = api_error_status if isinstance(api_error_status, int) else None
    infra = (code in RC.INFRA_HTTP) if code is not None else (rs == "api_error")
    return "error", infra


def _thinking(usage):
    d = (usage or {}).get("output_tokens_details") or {}
    v = d.get("thinking_tokens")
    return int(v) if isinstance(v, (int, float)) else None


def apply_result(tr, data):
    """fill the trace from a result payload (ResultMessage attributes or ResultError.data wire keys)"""
    mu = data.get("model_usage") if data.get("model_usage") is not None else data.get("modelUsage")
    mu = {k: (dict(v) if isinstance(v, dict) else vars(v) if hasattr(v, "__dict__") else v)
          for k, v in (mu or {}).items()}
    cost = RC.valid_cost(data.get("total_cost_usd"))     # missing / non-finite / negative -> unknown
    last_stop = data.get("stop_reason") or next((t.get("stop_reason") for t in reversed(tr["turns"])
                                                 if t.get("stop_reason")), None)
    status, infra = classify(data.get("subtype"), data.get("terminal_reason"), data.get("is_error"),
                             data.get("api_error_status"), last_stop)
    tr.update(final_text=data.get("result"), terminal_reason=data.get("terminal_reason") or
              ({"truncated": last_stop, "error": last_stop}.get(status) if status in ("truncated", "error") and
               not data.get("is_error") else None),
              stop_reason=data.get("stop_reason"), final_stop_reason=last_stop, num_turns=data.get("num_turns"),
              cost_usd=cost, cost_missing=cost is None, cost_reported=data.get("total_cost_usd"),
              usage_total=data.get("usage") or {}, model_usage=mu, result_subtype=data.get("subtype"),
              is_error=data.get("is_error"), api_error_status=data.get("api_error_status"),
              result_errors=list(data.get("errors") or []), permission_denials=list(data.get("permission_denials") or []),
              status=status, exception_infra=infra)
    for k in mu:
        if k not in tr["models"]:
            tr["models"].append(k)
    th = _thinking(tr["usage_total"])
    if th is None and any(isinstance(v, dict) and v.get("thinkingTokens") is not None for v in mu.values()):
        th = sum(int(v.get("thinkingTokens") or 0) for v in mu.values() if isinstance(v, dict))
        tr["thinking_tokens_source"] = "modelUsage: may include background Haiku"
    if th is None and any(t.get("thinking_tokens") is not None for t in tr["turns"]):
        th = sum(int(t.get("thinking_tokens") or 0) for t in tr["turns"])
    tr["thinking_tokens"] = th


def _result_fields(msg):
    return {k: getattr(msg, k, None) for k in ("subtype", "terminal_reason", "stop_reason", "num_turns",
                                                 "total_cost_usd", "usage", "model_usage", "is_error",
                                                 "api_error_status", "errors", "permission_denials", "result")}


def on_assistant(msg, tr, tracer, seen):
    """one AssistantMessage frame; frames sharing a message_id update the same turn (usage / stop_reason kept from
    the LAST frame that carries them)"""
    key = msg.message_id or f"anon{len(seen)}"
    if key not in seen:
        n = len(tr["turns"]) + 1                     # turn index owned by the stream, never read back from tracer
        tracer.turn = n                              # dispatch-time snapshot only (attribute_turns is authoritative)
        seen[key] = dict(turn=n, message_id=msg.message_id, model=msg.model, usage=None, stop_reason=None,
                         thinking_tokens=None, n_frames=0, blocks=[])
        tr["turns"].append(seen[key])
    t = seen[key]
    if (msg.model or "") != (t["model"] or ""):        # every frame of the turn must name the same model
        t["model"] = ""
    t["n_frames"] += 1
    if msg.usage:
        t["usage"] = msg.usage
        t["thinking_tokens"] = _thinking(msg.usage)
    if msg.stop_reason:
        t["stop_reason"] = msg.stop_reason
    for b in msg.content:
        if isinstance(b, sdk.ToolUseBlock):
            t["blocks"].append(dict(type="tool_use", name=b.name, input=b.input, id=b.id))
        elif isinstance(b, sdk.TextBlock):
            t["blocks"].append(dict(type="text", text=b.text))
        elif isinstance(b, sdk.ThinkingBlock):
            t["blocks"].append(dict(type="thinking", chars=len(b.thinking or "")))
    if msg.model and msg.model not in tr["models"]:
        tr["models"].append(msg.model)


def _result_text(block):
    c = block.content
    if isinstance(c, str):
        return c
    return "".join(x.get("text", "") for x in (c or []) if isinstance(x, dict) and x.get("type") == "text")


def init_problems(init, expect):
    """the CLI's own init SystemMessage vs the expected tool inventory, model, permission mode and auth"""
    if expect is None:
        return []
    if init is None:
        return ["no init SystemMessage before the first assistant turn"]
    bad = []
    if sorted(init.get("tools") or []) != sorted(expect["tools"]):
        bad.append(f"init tools {init.get('tools')} != {expect['tools']}")
    if init.get("model") != expect["model"]:
        bad.append(f"init model {init.get('model')!r} != {expect['model']!r}")
    if init.get("permissionMode") != "dontAsk":
        bad.append(f"permissionMode {init.get('permissionMode')!r}")
    if init.get("apiKeySource") != "none":
        bad.append(f"apiKeySource {init.get('apiKeySource')!r} (expected 'none' = Claude account login)")
    return bad


def _canon(txt):
    """sha256 of the canonical JSON form (parsed, keys sorted, compact), or of the raw text if it is not JSON"""
    try:
        return T.sha(json.dumps(json.loads(txt), sort_keys=True, separators=(",", ":")))
    except (TypeError, ValueError, RecursionError):
        return T.sha(str(txt))


def match_delivery(tr, tracer):
    """the delivery chain of every engine call, in stream order: handler invocation -> its tool_use frame (identical
    calls matched in order, ids unique) -> exactly one CLI tool-result frame after that tool_use -> a later assistant
    turn from the requested model (evidence the model received the result). A call is delivered only with a complete
    chain and a non-error result equal to the engine output as JSON (parsed, then compared). A successful result
    that cannot be accounted for (no handler record, or content differing from the engine output) is a problem, as
    is any frame that cannot be mapped or an incomplete chain. -> list of instrumentation problems"""
    RC.attribute_turns(tr["turns"], tracer.calls)
    uses = [(t["turn"], b) for t in tr["turns"] for b in t.get("blocks", []) if b.get("type") == "tool_use"]
    use_turn = {b["id"]: n for n, b in uses}
    pending = list(tracer.calls)
    for _, b in uses:
        short = b["name"].split("__")[-1]
        k = next((i for i, c in enumerate(pending) if c["name"] == short and (c["args"] or {}) == (b["input"] or {})),
                 None)
        if k is not None:
            pending.pop(k)["tool_use_id"] = b["id"]
    bad = [f"engine call {c['call_index']} has no tool_use frame" for c in pending]
    ids = [b["id"] for _, b in uses]
    bad += [f"tool_use id {i} appears twice" for i in sorted(set(ids)) if ids.count(i) > 1]
    res = {}
    for r in tr.get("tool_results", []):
        if r["tool_use_id"] not in use_turn:
            bad.append(f"tool result {r['tool_use_id']} has no tool_use frame")
        elif r["tool_use_id"] in res:
            bad.append(f"tool result {r['tool_use_id']} appears twice")
        else:
            res[r["tool_use_id"]] = r
    handled = {c.get("tool_use_id") for c in tracer.calls}
    bad += [f"tool result {u}: successful, but no handler record" for u, r in res.items()
            if not r["is_error"] and u not in handled]
    model = tr.get("model_requested")
    for c in tracer.calls:
        uid = c.get("tool_use_id")
        r = res.get(uid)
        chain = False
        if uid is None:
            pass
        elif r is None:
            bad.append(f"engine call {c['call_index']} (tool_use {uid}) has no tool-result frame")
        elif r["after_turn"] < use_turn[uid]:
            bad.append(f"tool result {uid} precedes its tool_use frame")
        elif not any(t["turn"] > r["after_turn"] and t.get("model") == model for t in tr["turns"]):
            bad.append(f"tool result {uid}: no later assistant turn from {model}")
        else:
            chain = True
        same = chain and r["canon_sha256"] == _canon(c["result"])
        if chain and not r["is_error"] and not same:
            bad.append(f"tool result {uid} differs from the engine output")
        c["delivered"] = same and not r["is_error"]
        c["delivered_chars"] = r["chars"] if r else None
    tr["undelivered_calls"] = [c["call_index"] for c in tracer.calls if not c["delivered"]]
    return bad


async def drive(stream, tr, tracer, expect=None):
    """consume one episode's message stream into the trace; never raises. `expect` = dict(tools, model) enables the
    init / foreground-model assertions (the live path always passes it)."""
    seen = {}
    tr.setdefault("tool_results", [])
    tr["delivery_tracking"] = True
    try:
        async for msg in stream:
            if isinstance(msg, sdk.SystemMessage) and msg.subtype == "init" and tr.get("init") is None:
                d = dict(msg.data or {})
                tr["init"] = {k: d.get(k) for k in ("model", "tools", "permissionMode", "mcp_servers", "apiKeySource")
                         if k in d}
                bad = init_problems(tr["init"], expect)
                if bad:
                    tr.update(status="error", terminal_reason="init_check_failed", init_problems=bad,
                              exception_infra=False)
                    break
            elif isinstance(msg, sdk.AssistantMessage):
                if expect is not None and tr.get("init") is None:
                    tr.update(status="error", terminal_reason="init_check_failed",
                              init_problems=init_problems(None, expect), exception_infra=False)
                    break
                on_assistant(msg, tr, tracer, seen)
            elif isinstance(msg, sdk.UserMessage) and isinstance(msg.content, list):
                for b in msg.content:
                    if isinstance(b, sdk.ToolResultBlock):
                        txt = _result_text(b)
                        tr["tool_results"].append(dict(tool_use_id=b.tool_use_id, is_error=bool(b.is_error),
                                                       chars=len(txt), canon_sha256=_canon(txt),
                                                       after_turn=len(tr["turns"])))   # stream position
            elif isinstance(msg, sdk.ResultMessage):
                apply_result(tr, _result_fields(msg))
    except sdk.ResultError as ex:                    # FIRST: subclass of ProcessError; keep the result status
        tr["exception"] = f"ResultError: {ex}"[-2000:]
        if tr["status"] is None:
            apply_result(tr, dict(ex.data or {}, subtype=ex.subtype, terminal_reason=ex.terminal_reason,
                                  api_error_status=ex.api_error_status, errors=ex.errors, is_error=True))
    except sdk.CLINotFoundError as ex:               # the CLI never started: provably nothing was dispatched
        tr.update(status="error", exception=f"{type(ex).__name__}: {ex}"[-2000:], exception_infra=True,
                  never_dispatched=True)
    except (sdk.CLIConnectionError, sdk.ProcessError, sdk.CLIJSONDecodeError) as ex:
        tr.update(status="error", exception=f"{type(ex).__name__}: {ex}"[-2000:], exception_infra=True)
    except Exception as ex:  # noqa: BLE001  (recorded as a final, non-infra error)
        tr.update(status="error", exception=f"{type(ex).__name__}: {ex}"[-2000:], exception_infra=False)
    if tr["status"] is None:                         # stream ended without a result message: transport failure
        tr.update(status="error", exception="no ResultMessage received", exception_infra=True)
    if tr["cost_usd"] is None:
        tr["cost_missing"] = True                    # never a silent $0 (only never_dispatched is billing "zero")
    tr["init_verified"] = bool(tr.get("init")) and not tr.get("init_problems")
    if expect is not None:
        fg = sorted({t.get("model") or "" for t in tr["turns"]})        # a frame without a model id never passes
        tr["foreground_models"] = fg
        tr["foreground_model_ok"] = fg == [expect["model"]] if tr["turns"] else None
        if tr["status"] == "completed" and not tr["init_verified"]:     # e.g. a success result without any init
            tr.update(status="error", terminal_reason="init_check_failed",
                      init_problems=tr.get("init_problems") or init_problems(None, expect), exception_infra=False)
    tr["tool_calls"] = tracer.calls
    bad = match_delivery(tr, tracer)
    if bad:
        tr["delivery_problems"] = bad[:20]
        if tr["status"] == "completed":
            tr.update(status="delivery_unverified", terminal_reason="delivery_instrumentation")
    return tr


def finish(ep, plan, tr, att, t0):
    tr["latency_s"] = round(time.time() - t0, 2)
    u = tr["usage_total"] or {}
    tot_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tr["tokens_total"] = tot_in + int(u.get("output_tokens") or 0)
    if tr.get("never_dispatched"):
        att.settle(0.0, "zero")
    else:
        att.settle(tr["cost_usd"], "known" if tr["cost_usd"] is not None else "unknown")
    if ep.get("contract"):                           # Probe H: canonical provenance + usage (scoring.score.TRACE_CONTRACT)
        RC.canonicalize(tr, "claude-agent-sdk", __file__, provider="anthropic")
    RC.finish_cost(tr, att)
    return RC.finalize_attempt(ep, tr, att, plan, dict(
        time=tr["started"], runner="T-sonnet", episode_id=ep["episode_id"], edit=ep["edit"], cond=ep["cond"],
        repeat=ep["repeat"], model_requested=tr["model_requested"], models=" ".join(tr["models"]),
        provider="anthropic (Claude Agent SDK)", status=tr["status"], terminal_reason=tr["terminal_reason"],
        stop_reason=tr["stop_reason"], infra=RC.is_infra(tr), num_turns=tr.get("num_turns"),
        n_tool_calls=len(tr["tool_calls"]), input_tokens=u.get("input_tokens"),
        cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
        cache_read_input_tokens=u.get("cache_read_input_tokens"), input_tokens_total=tot_in,
        output_tokens=u.get("output_tokens"), thinking_tokens=tr["thinking_tokens"], latency_s=tr["latency_s"]))


async def run_episode(ep, plan, cwd, att, query=None, scrubbed=None):
    m = RC.materialize(ep)
    tracer = m["tracer"]
    cfg, _ = build_server(tracer, ep["cond"])
    opts = options_for(plan, cfg, ep["cond"], ep["max_turns"], None, cwd)      # no USD cap (API-equivalent)
    if isolation_problems(opts, ep["cond"], cli_argv(opts), plan["sonnet"]["model"]):
        raise RuntimeError("tool isolation check failed; refusing to run")
    tr = RC.base_trace(ep, "T-sonnet", plan["sonnet"]["model"], attempt=att.no)
    tr.update(attempt_id=att.attempt_id, manifest_sha256=att.rec.get("manifest_sha256"),
              git_head=att.rec.get("git_head"), env=att.rec.get("env"), env_scrubbed=scrubbed)
    if ep.get("contract"):                           # Probe H: the effort actually passed to the SDK (validated)
        tr["effort"] = opts.effort
    att.reserve(1, None)                             # persisted before the CLI starts (no reservation: not capped)
    t0 = time.time()
    expect = dict(tools=allowed_tools(ep["cond"]), model=plan["sonnet"]["model"])
    await drive((query or sdk.query)(prompt=m["user_prompt"], options=opts), tr, tracer, expect=expect)
    return finish(ep, plan, tr, att, t0)
