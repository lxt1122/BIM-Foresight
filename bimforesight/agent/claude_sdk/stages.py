"""P4 / M2 on the Claude Agent SDK, with the cluster runner's semantics, and per-trace token axes."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.agent import qwen_runs as CR
from bimforesight.agent.claude_sdk import transport as TS

M2, T, RC = CR.M2, CR.T, CR.RC
sdk, PQ = TS.sdk, TS.PQ
ARMS_P4M2 = HERE / "arms_p4m2.json"
STAGE_KEYS = ("graph", "stage2_turns", "critic_turns", "revise_min_turns", "critic_prompt", "revise_prompt")
USAGE_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
TOKEN_FIELDS = ["main_loop_input", "main_loop_cache_read", "main_loop_cache_write", "main_loop_output",
                "main_loop_total", "main_loop_complete", "main_loop_by_role", "mu_complete", "mu_main_total",
                "mu_background_total", "mu_all_total", "mu_by_model", "mu_main_minus_main_loop", "mu_partial_total",
                "mu_partial_by_model"]
STAGES_FIELDS = (["attempt_id", "episode_id", "item_episode_id", "arm", "arm_repeat"] + M2.STAGE_FIELDS +
                 ["revise_cap", "cap_interrupt", "usage_incomplete", "transport_failure", "roles"] + TOKEN_FIELDS)
TRANSPORT_ERRORS = (sdk.CLIConnectionError, sdk.ProcessError, sdk.CLIJSONDecodeError)
ABORTED = ("aborted_tools", "aborted_streaming")
MU_KEYS = ("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens", "outputTokens")
TURN_FIELDS = ["attempt_id", "episode_id", "turn", "role", "stage", "beyond_cap"]


# ----------------------------------------------------------------------------- arms
def is_stage_arm(arm):
    return arm.get("stage2_turns") is not None or arm.get("graph") is not None


def arm_problems(arm):
    """conditions.critic's checks, plus what this transport cannot do"""
    bad = list(M2.arm_problems(arm))
    if (arm.get("request") or {}):
        bad.append(f"{arm['arm']}: request keys are not supported by the Sonnet runner")
    if arm.get("followups") and arm.get("stage2_turns") is None:
        bad.append(f"{arm['arm']}: plain follow-ups (no stage2_turns) are not supported")
    return bad


def check_arms(arms, arm_ok):
    """claude_sdk.runs.check_arms with stage arms: A0 / P1 / P2 get exactly the old checks and messages; a stage arm may
    also carry the conditions.critic keys and P4's one follow-up, and gets arm_problems()"""
    bad = [f"{a['arm']}: key {k} not supported by the Sonnet runner" for a in arms for k in a
           if k not in arm_ok and not (is_stage_arm(a) and k in STAGE_KEYS)]
    bad += [f"{a['arm']}: request keys / followups are not supported (P4 / M2 come through the M2 code)"
            for a in arms if not is_stage_arm(a) and (a.get("request") or a.get("followups"))]
    bad += [x for a in arms if is_stage_arm(a) for x in arm_problems(a)]
    if bad:
        raise SystemExit("arms: " + "; ".join(bad))
    return arms


def write_arms(path=ARMS_P4M2):
    ""
    from bimforesight.conditions import stage_arms as p4m2_arms
    Path(path).write_text(json.dumps(p4m2_arms.run_arms(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                          newline="\n")
    return path


# ----------------------------------------------------------------------------- one stage
async def cap_guard(stream, client, first_turn, cap, state):
    """pass messages through; interrupt the session when this stage's cap-th assistant turn asks for a tool"""
    seen = []
    async for msg in stream:
        if isinstance(msg, sdk.AssistantMessage) and not state.get("interrupted"):
            key = msg.message_id or f"anon{len(seen)}"
            if key not in seen:
                seen.append(key)
            if len(seen) >= cap and any(isinstance(b, sdk.ToolUseBlock) for b in msg.content):
                state.update(interrupted=True, turn=first_turn + len(seen) - 1)
                yield msg
                await client.interrupt()
                continue
        yield msg


def tag(tr, tracer, start_turn, n_calls, role, stage, cap_turn=None):
    for t in tr["turns"][start_turn:]:
        t.setdefault("role", role)
        t.setdefault("stage", stage)
        if cap_turn is not None and t["turn"] > cap_turn:
            t["beyond_cap"] = True
    for c in tracer.calls[n_calls:]:
        c.setdefault("role", role)


def reset_result(tr):
    """the fields one stage's result fills (as cluster append_user resets the status)"""
    tr.update(status=None, terminal_reason=None, final_text=None, usage_total=None, cost_usd=None, model_usage=None,
              exception_infra=None)
    for k in ("exception", "api_error_status", "result_errors", "never_dispatched"):
        tr.pop(k, None)


async def session_ids(stream, ids):
    """record the session id of the init frame and of every result (live check: one session for the agent)"""
    async for msg in stream:
        sid = (msg.data or {}).get("session_id") if isinstance(msg, sdk.SystemMessage) else \
            getattr(msg, "session_id", None) if isinstance(msg, sdk.ResultMessage) else None
        if sid and sid not in ids:
            ids.append(sid)
        yield msg


def cap_exit_confirmed(tr):
    """after a cap interrupt: the CLI returned a result that ends the stage by the interrupt (aborted_*), or the
    stage ended anyway (completed / max_turns / delivery-unverified); never a transport or other hard failure"""
    if RC.is_infra(tr) or tr.get("result_subtype") is None:
        return False
    return tr["status"] in ("completed", "max_turns", "delivery_unverified") or tr.get("terminal_reason") in ABORTED


async def run_stage(stream, tr, tracer, expect, H, stage, role, cap, client=None, client_cap=None):
    """drive one stage's stream into `tr` (the episode trace, or the critic's child sharing its lists).
    -> (stage record, quota signals, warnings, accounting)"""
    start, n_calls = len(tr["turns"]), len(tracer.calls)
    sigs, warnings, state, ids = [], [], {}, []
    s = session_ids(H.watch(stream, sigs, warnings), ids)
    if client is not None and client_cap is not None and cap < client_cap:
        s = cap_guard(s, client, start + 1, cap, state)
    await TS.drive(s, tr, tracer, expect=expect)
    tag(tr, tracer, start, n_calls, role, stage, state.get("turn") if state.get("interrupted") else None)
    if state.get("interrupted"):
        ok = cap_exit_confirmed(tr)
        tr["cap_interrupt"] = dict(stage=stage, cap=cap, turn=state["turn"], result_status=tr["status"],
                                   result_terminal_reason=tr["terminal_reason"], confirmed=ok)
        if ok:                                       # the cap ended the stage: no answer from beyond the cap
            tr.update(status="max_turns", terminal_reason="max_turns", exception_infra=False, final_text=None)
    rec = dict(stage=stage, role=role, start_turn=start + 1, cap=cap, n_turns=len(tr["turns"]) - start,
               status=tr["status"], terminal_reason=tr["terminal_reason"], session_ids=ids)
    acc = dict(stage=stage, role=role, n_turns=rec["n_turns"], usage=tr.get("usage_total"), cost=tr.get("cost_usd"),
               model_usage=tr.get("model_usage"))
    sigs += H.result_signals(tr) if (sigs or tr.get("status") != "completed") else []
    return rec, sigs, warnings, acc


def hold(H, quota, run_dir, ep, att, tr, sigs, t0, stage, accs=(), stage_tr=None):
    """as claude_sdk.runs.run_episode's hold, for a hit in any stage: nothing written, the attempt is voided. The saved
    diagnostics carry every stage run so far (known usage summed, unknowns marked, the running cost), the failed
    stage's status, and every quota signal of the episode under its one attempt id"""
    if accs:
        account(tr, list(accs))
    st = stage_tr if stage_tr is not None else tr
    tr["latency_s"] = round(time.time() - t0, 2)
    tr.update(quota_signals=sigs, quota_stage=stage, status=st.get("status"), terminal_reason=st.get("terminal_reason"),
              quota_stage_api_error_status=st.get("api_error_status"))
    T.dump(run_dir / "quota_held" / f"{ep['episode_id']}.{att.attempt_id}.json", tr)
    quota.event_rows(ep, att, dict(tr, usage_total=tr.get("usage_known") or tr.get("usage_total")), sigs, True)
    with quota.lock:
        quota.held.append(dict(attempt_id=att.attempt_id, episode_id=ep["episode_id"], attempt_no=att.no,
                               signals=sigs, usage_total=tr.get("usage_known") or tr.get("usage_total"),
                               usage_incomplete=tr.get("usage_incomplete"), cost_usd=tr.get("cost_usd"), stage=stage))
    raise H.QuotaHold(ep["episode_id"])


# ----------------------------------------------------------------------------- conditions.critic semantics on this trace
def record_first(tr, rec):
    """conditions.critic.record_first: -> the first answer or None (stage 2 skipped)"""
    tr["stages"].append(rec)
    checks = M2.answer_checks(tr["final_text"]) if tr["status"] == "completed" else None
    if checks is None:
        tr["stage2"] = dict(ran=False, skipped_because=tr["status"] if tr["status"] != "completed" else "parse")
        return None
    tr["first_answer"] = dict(turn=rec["start_turn"] + rec["n_turns"] - 1, text=tr["final_text"],
                              terminal_reason=tr["terminal_reason"], checks=checks, stage1_turns=rec["n_turns"])
    return tr["first_answer"]


def settle_stage2(tr, rec):
    """conditions.critic.settle_stage2: the last parseable answer is final; an expected non-answer exit keeps the first"""
    first = tr["first_answer"]
    tr["stages"].append(rec)
    new = tr["status"] == "completed" and M2.answer_checks(tr["final_text"]) is not None
    infra = RC.is_infra(tr)
    fallback = not new and not infra and rec["status"] in M2.FALLBACK_STATUSES
    tr["stage2"] = dict(ran=True, stage=rec["stage"], status=rec["status"], terminal_reason=rec["terminal_reason"],
                        n_turns=rec["n_turns"], cap=rec["cap"], new_answer=new, infra=infra, fallback=fallback)
    if fallback:
        tr.update(status="completed", terminal_reason=first["terminal_reason"], final_text=first["text"])
    return new


def critic_outcome(tr, child, rec, message):
    """conditions.critic's critic node on the finished critic stage: -> (review, failed, infra)"""
    infra = RC.is_infra(child)
    if infra:                                        # the episode is infra: archived and re-run
        tr.update(status="error", terminal_reason=f"critic:{child.get('terminal_reason')}", exception_infra=True,
                  **{k: child[k] for k in ("api_error_status", "exception") if child.get(k) is not None})
        review, err = None, "infra"
    elif child["status"] == "completed":
        review, err = M2.parse_review(child["final_text"])
    else:
        review, err = None, f"no reply: {child['status']}"
    failed = err is not None and not infra
    tr["stages"].append(rec)
    tr["critic"] = dict(status=child["status"], terminal_reason=child.get("terminal_reason"), n_turns=rec["n_turns"],
                        cap=rec["cap"], text=child.get("final_text"), review=review, error=err, message=message)
    if failed:                                       # no review: revise is skipped, the stage-1 answer stays final
        tr["stage2"] = dict(ran=True, stage="critic", status=M2.CRITIC_FAILED, terminal_reason=err, n_turns=0,
                            cap=None, new_answer=False, infra=False, fallback=True)
    return review, failed, infra


def critic_child(tr):
    """the critic's own result fields; turns, tool results and models are the episode's (one trace, global turns)"""
    return dict(status=None, terminal_reason=None, final_text=None, cost_usd=None, usage_total=None, model_usage=None,
                turns=tr["turns"], tool_results=tr.setdefault("tool_results", []), models=tr["models"],
                model_requested=tr["model_requested"], stop_reason=None)


# ----------------------------------------------------------------------------- accounting
def _sum_usage(us):
    if any(not isinstance(u, dict) or not u for u in us):
        return None
    return {k: sum(int(u.get(k) or 0) for u in us) for k in USAGE_KEYS}


def account(tr, accs):
    """episode totals and per-role tokens from the stages' results (usage per result summed; the agent session's
    cost / model_usage are running totals: its last result; the critic query's own added)"""
    inc = [dict(stage=a["stage"], role=a["role"], why="the stage ended without a result usage")
           for a in accs if not isinstance(a["usage"], dict) or not a["usage"]]
    if inc:
        tr["usage_incomplete"] = inc
    roles = {}
    for role in dict.fromkeys(a["role"] for a in accs):
        mine = [a for a in accs if a["role"] == role]
        u = _sum_usage([a["usage"] for a in mine])
        roles[role] = dict(requests=sum(a["n_turns"] for a in mine), **{k: (u or {}).get(k) for k in USAGE_KEYS},
                           prompt_tokens=None if u is None else u["input_tokens"] + u["cache_read_input_tokens"] +
                           u["cache_creation_input_tokens"],
                           completion_tokens=None if u is None else u["output_tokens"],
                           cached_prompt_tokens=None if u is None else u["cache_read_input_tokens"])
    agent = [a for a in accs if a["role"] == "agent"]
    parts = agent[-1:] + [a for a in accs if a["role"] == "critic"]
    costs = [a["cost"] for a in parts] or [None]
    mu = {}
    for a in parts:
        for model, v in (a["model_usage"] or {}).items():
            d = mu.setdefault(model, {})
            for k, x in (v or {}).items():
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    d[k] = d.get(k, 0) + x
    known = [a["usage"] for a in accs if isinstance(a["usage"], dict) and a["usage"]]
    tr.update(usage_total=_sum_usage([a["usage"] for a in accs]) or {}, model_usage=mu,
              usage_known=_sum_usage(known) if known else {},
              stage_accounting=[dict(stage=a["stage"], role=a["role"], n_turns=a["n_turns"], usage=a["usage"],
                                     cost=a["cost"], model_usage=a["model_usage"]) for a in accs],
              cost_usd=None if any(c is None for c in costs) else round(sum(costs), 6),
              num_turns=len(tr["turns"]), metrics=dict(roles=roles))
    tr["cost_missing"] = tr["cost_usd"] is None
    th = [TS._thinking(a["usage"]) for a in accs]
    if th and all(x is not None for x in th):
        tr["thinking_tokens"] = sum(th)
    elif any(t.get("thinking_tokens") is not None for t in tr["turns"]):
        tr["thinking_tokens"] = sum(int(t.get("thinking_tokens") or 0) for t in tr["turns"])
    else:
        tr["thinking_tokens"] = None
    return roles


def capped_turns(tr):
    """the last turn of every stage that ended at its turn cap (its tool results reach no later turn), and every turn
    from the interrupted one on"""
    out = {s["start_turn"] + s["n_turns"] - 1 for s in tr["stages"] if s["status"] == "max_turns" and s["n_turns"]}
    cap = tr.get("cap_interrupt")
    return out | {t["turn"] for t in tr["turns"] if cap and t["turn"] >= cap["turn"]}


def bound_evidence(tr, tracer, capped):
    """a call counts as delivered evidence only if its result reached a later assistant turn of the SAME stage that
    lies within that stage's cap (never a capped last turn, a turn past the cap, or another stage / conversation);
    the raw dispatch and its cost stay recorded"""
    res = {r["tool_use_id"]: r for r in tr.get("tool_results") or []}
    beyond = {t["turn"] for t in tr["turns"] if t.get("beyond_cap")}
    stage = {t["turn"]: t.get("stage") for t in tr["turns"]}
    model = tr.get("model_requested")
    for c in tracer.calls:
        if not c.get("delivered"):
            continue
        r, n = res.get(c.get("tool_use_id")), c.get("turn")
        ok = r is not None and n not in capped and n not in beyond and any(
            t["turn"] > r["after_turn"] and t.get("stage") == stage.get(n) and t["turn"] not in beyond and
            t.get("model") == model for t in tr["turns"])
        if not ok:
            c["delivered"] = False
            c["evidence_excluded"] = "capped or beyond-cap turn" if n in capped or n in beyond else "outside its stage"
    tr["undelivered_calls"] = [c["call_index"] for c in tracer.calls if not c.get("delivered")]


def final_delivery(tr, tracer):
    """the delivery check over the whole episode (stage 1, critic, stage 2). The calls of a capped stage's last turn
    are undelivered by construction (as the cluster's: dispatched, never sent back), not an instrumentation
    problem; they stay delivered=False"""
    bad = TS.match_delivery(tr, tracer)
    last = capped_turns(tr)
    late = [c for c in tracer.calls if c.get("turn") in last]
    keys = [f"engine call {c['call_index']} " for c in late] + [f"tool result {c['tool_use_id']}:" for c in late
                                                                 if c.get("tool_use_id")]
    keep = [p for p in bad if not any(p.startswith(k) for k in keys)]
    if len(keep) < len(bad):
        tr["capped_turn_problems"] = [p for p in bad if p not in keep]
    bad = keep
    bound_evidence(tr, tracer, last)
    tr.pop("delivery_problems", None)
    if bad:
        tr["delivery_problems"] = bad[:20]
        if tr["status"] == "completed":
            tr.update(status="delivery_unverified", terminal_reason="delivery_instrumentation")
    tr["tool_calls"] = tracer.calls


def finish(ep, plan, tr, att, t0):
    """claude_sdk.transport.finish, except that tokens_total is unknown when a stage's usage is (usage_incomplete)"""
    tr["latency_s"] = round(time.time() - t0, 2)
    u = tr["usage_total"] or {}
    tot_in = sum(int(u.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tr["tokens_total"] = None if tr.get("usage_incomplete") else tot_in + int(u.get("output_tokens") or 0)
    if tr.get("never_dispatched"):
        att.settle(0.0, "zero")
    else:
        att.settle(tr["cost_usd"], "known" if tr["cost_usd"] is not None else "unknown")
    if ep.get("contract"):
        RC.canonicalize(tr, "claude-agent-sdk", TS.__file__, provider="anthropic")
    RC.finish_cost(tr, att)
    return RC.finalize_attempt(ep, tr, att, plan, dict(
        time=tr["started"], runner="T-sonnet", episode_id=ep["episode_id"], edit=ep["edit"], cond=ep["cond"],
        repeat=ep["repeat"], model_requested=tr["model_requested"], models=" ".join(tr["models"]),
        provider="anthropic (Claude Agent SDK)", status=tr["status"], terminal_reason=tr["terminal_reason"],
        stop_reason=tr.get("stop_reason"), infra=RC.is_infra(tr), num_turns=tr.get("num_turns"),
        n_tool_calls=len(tr["tool_calls"]), input_tokens=u.get("input_tokens"),
        cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
        cache_read_input_tokens=u.get("cache_read_input_tokens"), input_tokens_total=tot_in,
        output_tokens=u.get("output_tokens"), thinking_tokens=tr["thinking_tokens"], latency_s=tr["latency_s"]))


def _mu_total(v):
    if not isinstance(v, dict) or any(not isinstance(v.get(k), (int, float)) for k in ("inputTokens", "outputTokens")):
        return None
    return sum(int(v.get(k) or 0) for k in MU_KEYS)


def token_axes(tr):
    """both token definitions of one Sonnet trace (any arm; A0 traces as they are), reconciled; the cost axis is a
    main_loop_*: ResultMessage.usage summed over the stages (each query's main loop, the requested model only);
    mu_*: the per-model modelUsage totals (cumulative per session: the last agent result + the critic's), incl.
    background models; mu_main_minus_main_loop = the requested model's modelUsage tokens - the main-loop tokens"""
    model = tr.get("model_requested")
    accs = tr.get("stage_accounting") or [dict(stage="answer", role="agent", usage=tr.get("usage_total"),
                                               model_usage=tr.get("model_usage"))]
    us = [a["usage"] for a in accs]
    full = _sum_usage(us)
    by_role = {}
    for role in dict.fromkeys(a["role"] for a in accs):
        u = _sum_usage([a["usage"] for a in accs if a["role"] == role])
        by_role[role] = None if u is None else sum(u.values())
    mu = tr.get("model_usage") or {}
    per = {m: _mu_total(v) for m, v in mu.items()}
    known = [x for x in per.values() if x is not None]
    # complete only if every result the axis sums reported modelUsage: the terminal agent result (a running total)
    # and every dispatched critic query; otherwise the full axis is unknown and the known sum is labelled partial
    agent = [a for a in accs if a["role"] == "agent"]
    parts = agent[-1:] + [a for a in accs if a["role"] == "critic"]
    complete = bool(parts) and all(isinstance(a.get("model_usage"), dict) and a["model_usage"] and
                                   all(_mu_total(v) is not None for v in a["model_usage"].values()) for a in parts)
    if not complete:                                 # partial: the latest agent running total that exists + critics
        per_full = {}
        have = [a for a in agent if isinstance(a.get("model_usage"), dict) and a["model_usage"]][-1:] +             [a for a in accs if a["role"] == "critic" and isinstance(a.get("model_usage"), dict) and a["model_usage"]]
        per = {}
        for a in have:
            for m_, v in a["model_usage"].items():
                t = _mu_total(v)
                if t is not None:
                    per[m_] = per.get(m_, 0) + t
        known = list(per.values())
    else:
        per_full = per
    main_mu = per_full.get(model)
    main_loop = None if full is None else sum(full.values())
    return dict(main_loop_input=(full or {}).get("input_tokens"), main_loop_cache_read=(full or {}).get("cache_read_input_tokens"),
                main_loop_cache_write=(full or {}).get("cache_creation_input_tokens"),
                main_loop_output=(full or {}).get("output_tokens"), main_loop_total=main_loop,
                main_loop_complete=full is not None, main_loop_by_role=by_role, mu_complete=complete,
                mu_main_total=main_mu,
                mu_background_total=sum(v for m, v in per_full.items() if m != model) if per_full else None,
                mu_all_total=sum(per_full.values()) if per_full else None, mu_by_model=per_full or None,
                mu_main_minus_main_loop=None if main_mu is None or main_loop is None else main_mu - main_loop,
                mu_partial_total=None if complete else sum(known), mu_partial_by_model=None if complete else per)


def token_axes_rows(traces):
    """token_axes.csv rows of a list of final Sonnet traces"""
    return [dict(attempt_id=tr.get("attempt_id"), episode_id=tr.get("episode_id"), arm=tr.get("arm"),
                 status=tr.get("status"), model=tr.get("model_requested"), **token_axes(tr)) for tr in traces]


def export_tokens(run_dir):
    """-> <run_dir>/merged/token_axes.csv from every final trace of a Sonnet run (A0 included; read only)"""
    run_dir = Path(run_dir)
    rows = []
    for p in sorted((run_dir / "traces" / "T-sonnet").glob("*.json")):
        tr = T.load(p)
        rows.append(dict(attempt_id=tr.get("attempt_id"), episode_id=tr.get("episode_id"), arm=tr.get("arm"),
                         status=tr.get("status"), model=tr.get("model_requested"), **token_axes(tr)))
    (run_dir / "merged").mkdir(exist_ok=True)
    out = run_dir / "merged" / "token_axes.csv"
    if out.exists():
        out.unlink()
    CR.csv_append(out, ["attempt_id", "episode_id", "arm", "status", "model"] + TOKEN_FIELDS, rows)
    return out


def write_stage_rows(run_dir, ep, att, tr, roles):
    CR.csv_append(Path(run_dir) / "stages.csv", STAGES_FIELDS, [dict(
        attempt_id=att.attempt_id, episode_id=ep["episode_id"], item_episode_id=ep["item_episode_id"], arm=ep["arm"],
        arm_repeat=ep["arm_repeat"], **M2.stage_metrics(tr), revise_cap=tr.get("revise_cap"),
        cap_interrupt=tr.get("cap_interrupt"), usage_incomplete=tr.get("usage_incomplete"),
        transport_failure=tr.get("transport_failure"), roles=roles, **token_axes(tr))])
    CR.csv_append(Path(run_dir) / "stage_turns.csv", TURN_FIELDS, [dict(
        attempt_id=att.attempt_id, episode_id=ep["episode_id"], turn=t["turn"], role=t.get("role"),
        stage=t.get("stage"), beyond_cap=t.get("beyond_cap")) for t in tr["turns"]])


# ----------------------------------------------------------------------------- session failures
def transport_failure(tr, accs, ex, where):
    """    claude_sdk.transport.drive classifies a transport failure: CLINotFoundError at connect = never dispatched (billing zero);
    CLIConnectionError / ProcessError / CLIJSONDecodeError = infra (re-run; cost unknown); anything else = a final"""
    never = isinstance(ex, sdk.CLINotFoundError) and where["phase"] == "connect"
    infra = never or isinstance(ex, TRANSPORT_ERRORS)
    tr["transport_failure"] = dict(where, exception=f"{type(ex).__name__}: {ex}"[-500:], infra=infra)
    tr.update(status="error", terminal_reason=f"session_{where['phase']}", exception=f"{type(ex).__name__}: {ex}"[-2000:],
              exception_infra=infra, final_text=None)
    if never:
        tr["never_dispatched"] = True
    if where["phase"] in ("query", "stream") and not any(a["stage"] == where["stage"] for a in accs):
        accs.append(dict(stage=where["stage"], role="critic" if where["stage"] == "critic" else "agent", n_turns=0,
                         usage=None, cost=None, model_usage=None))
    if where["stage"] != "answer" and tr.get("first_answer") and not (tr.get("stage2") or {}).get("ran"):
        tr["stage2"] = dict(ran=True, stage=where["stage"], status="error", terminal_reason=tr["terminal_reason"],
                            n_turns=0, cap=None, new_answer=False, infra=infra, fallback=False)
    elif "stage2" not in tr:
        tr["stage2"] = dict(ran=False, skipped_because="error")


# ----------------------------------------------------------------------------- one episode
async def run_episode(ep, plan, arm, cwd, att, run_dir, quota, H, query=None, client=None, scrubbed=None, conc=1):
    """P4 / M2 on Sonnet. `H` = the claude_sdk.runs module (watch, result_signals, QuotaHold, write_rows), passed in so
    this module never imports claude_sdk.runs (which runs as __main__). `query` = the critic's one-shot query, `client` =
    the agent session class (both injectable for the offline tests)."""
    bad = arm_problems(arm)
    bad += [f"{arm['arm']}: stage2_turns {arm['stage2_turns']} exceeds the session's --max-turns {ep['max_turns']}"
            ] if arm["stage2_turns"] > ep["max_turns"] else []
    if bad:
        raise RuntimeError(f"stage arm refused: {bad}")
    m = RC.materialize(ep)
    tracer = m["tracer"]
    cond, model, effort = ep["cond"], plan["sonnet"]["model"], plan["sonnet"]["effort"]
    cfg, _ = TS.build_server(tracer, cond)
    opts = TS.options_for(plan, cfg, cond, ep["max_turns"], None, cwd)
    if arm.get("system_suffix"):
        opts.system_prompt = opts.system_prompt + arm["system_suffix"]
    if TS.isolation_problems(opts, cond, TS.cli_argv(opts), model):
        raise RuntimeError("tool isolation check failed; refusing to run")
    tr = RC.base_trace(ep, H.RUNNER, model, attempt=att.no)
    tr.update(attempt_id=att.attempt_id, manifest_sha256=att.rec.get("manifest_sha256"), git_head=att.rec.get("git_head"),
              env=att.rec.get("env"), env_scrubbed=scrubbed, effort=opts.effort, stages=[], user_appends=[],
              transport="ClaudeSDKClient session (agent) + one-shot query (critic)")
    prompt = m["user_prompt"] + (arm.get("user_suffix") or "")
    att.reserve(1, None)
    t0 = time.time()
    expect = dict(tools=TS.allowed_tools(cond), model=model)
    all_sigs, all_warn, accs = [], [], []

    def after(stage, rec, sigs, warnings, acc, stage_tr):
        all_sigs.extend(sigs)
        all_warn.extend(warnings)
        accs.append(acc)
        if sigs:
            quota.note(sigs)
            if stage_tr.get("status") != "completed":
                hold(H, quota, run_dir, ep, att, tr, list(all_sigs), t0, stage, accs, stage_tr)

    where = dict(phase="connect", stage="answer")

    async def ask(cl, text, stage):
        where.update(phase="query", stage=stage)
        await cl.query(text)
        where.update(phase="stream")
        return cl.receive_response()

    if arm.get("graph") == "m2":                    # the critic's own options, checked before anything is sent
        ccfg, _ = TS.build_server(tracer, cond)     # same tools, same tracer
        copts = TS.options_for(plan, ccfg, cond, arm["critic_turns"], None, cwd)
        if TS.isolation_problems(copts, cond, TS.cli_argv(copts), model):
            raise RuntimeError("tool isolation check failed for the critic; refusing to run")
    cl, held = (client or sdk.ClaudeSDKClient)(options=opts), None
    try:
        await cl.connect()
        reset_result(tr)
        rec, sigs, warn, acc = await run_stage(await ask(cl, prompt, "answer"), tr, tracer, expect, H, "answer",
                                               "agent", ep["max_turns"], cl, opts.max_turns)
        after("answer", rec, sigs, warn, acc, tr)
        first = record_first(tr, rec)
        if first is not None and arm.get("graph") != "m2":                          # P4: the follow-up
            text = arm["followups"][0]
            tr["user_appends"].append(dict(after_turn=len(tr["turns"]), content=text))
            reset_result(tr)
            rec, sigs, warn, acc = await run_stage(await ask(cl, text, "followup"), tr, tracer, expect, H,
                                                   "followup", "agent", arm["stage2_turns"], cl, opts.max_turns)
            after("followup", rec, sigs, warn, acc, tr)
            settle_stage2(tr, rec)
        elif first is not None:                                                    # M2: critic, then revise
            msg = M2.critic_message(m["user_prompt"], arm["critic_prompt"], first["checks"])
            child = critic_child(tr)
            where.update(phase="stream", stage="critic")
            crec, sigs, warn, acc = await run_stage((query or sdk.query)(prompt=msg, options=copts), child, tracer,
                                                    expect, H, "critic", "critic", arm["critic_turns"])
            after("critic", crec, sigs, warn, acc, child)
            review, failed, infra = critic_outcome(tr, child, crec, msg)
            if not failed and not infra:
                cap = max(arm["revise_min_turns"], arm["stage2_turns"] - crec["n_turns"])
                tr["revise_cap"] = cap
                text = M2.revise_message(arm["revise_prompt"], review)
                tr["user_appends"].append(dict(after_turn=len(tr["turns"]), content=text))
                reset_result(tr)
                rec, sigs, warn, acc = await run_stage(await ask(cl, text, "revise"), tr, tracer, expect, H,
                                                       "revise", "agent", cap, cl, opts.max_turns)
                after("revise", rec, sigs, warn, acc, tr)
                settle_stage2(tr, rec)
    except H.QuotaHold as ex:                        # kept distinct: re-raised after the session is closed
        held = ex
    except Exception as ex:  # noqa: BLE001  (connect / query: the transport's classification)
        transport_failure(tr, accs, ex, dict(where))
    try:
        where.update(phase="disconnect")
        await cl.disconnect()
    except Exception as ex:  # noqa: BLE001
        tr["disconnect_error"] = f"{type(ex).__name__}: {ex}"[-500:]
        if held is None and not tr.get("transport_failure") and not isinstance(ex, sdk.ResultError):
            transport_failure(tr, accs, ex, dict(where))
    if held is not None:
        raise held
    final_delivery(tr, tracer)
    roles = account(tr, accs)
    if all_sigs:
        quota.event_rows(ep, att, tr, all_sigs, False)
    tr.update(arm=arm["arm"], arm_spec=arm, arm_sha256=T.sha(json.dumps(arm, sort_keys=True)),
              item_episode_id=ep["item_episode_id"], arm_repeat=ep["arm_repeat"], quota_signals=all_sigs or None,
              rate_limit_warnings=all_warn or None, user_prompt_suffix_sha256=T.sha(arm.get("user_suffix") or ""),
              system_prompt_sha256_sent=T.sha(opts.system_prompt), user_prompt_sha256_sent=T.sha(prompt))
    H.write_rows(run_dir, ep, att, tr, model, effort, t0, conc, all_warn)
    write_stage_rows(run_dir, ep, att, tr, roles)
    return finish(ep, plan, tr, att, t0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["tokens"]:                 # python -m bimforesight.agent.claude_sdk.stages tokens <run_dir>
        print(export_tokens(sys.argv[2]))
    else:
        print(write_arms())
