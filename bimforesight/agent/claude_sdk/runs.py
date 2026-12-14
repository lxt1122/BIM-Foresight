"""Sonnet runs of the intervention study (items x arms x repeats, resumable, rate-limit safe).

Episodes are scheduled repeat-major (every item at k1, then k2, ...). A0, the P1 / P2 overlays, I1 / I2 candidate
suffixes and the P4 / M2 stage arms (stages.py) are supported. A rate-limit or usage-limit signal in any stage holds
the run: no further episode is admitted, the affected episode is voided (no trace, no ledger row, no attempt used)
and re-runs later; the run exits 3."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import json
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.agent import qwen_runs as CR
from bimforesight.conditions import candidates_io as CI
from bimforesight.agent.claude_sdk import transport as TS
from bimforesight.agent.claude_sdk import stages as SS

T, RC, S = CR.T, CR.RC, CR.CV.S
sdk = TS.sdk
SCOPE, RUNNER = "sonnet_iv", "T-sonnet"
RC.SCOPES.setdefault(SCOPE, dict(runners=(RUNNER,), lock=SCOPE))    # runtime only, no file edit
PLAN_H, PLAN_HX = "data/mr48/plan.json", CR.PLAN_HX
TWP_CONTRACT = "tuwien_probe"                    # TU Wien probe episodes (benchmark.twp.build.CONTRACT)
BEYOND = ("route_2hop", "route_far")
ARM_OK = {"arm", "repeats", "request", "user_suffix", "system_suffix", "followups", "max_turns", "note", "item_suffix"}
QUOTA_TEXT = re.compile(r"usage limit|hit your limit|rate limit|rate_limit|limit reached|quota", re.I)
METRIC_FIELDS = ["attempt_id", "episode_id", "item_episode_id", "arm", "arm_repeat", "model", "effort", "status",
                 "num_turns", "n_tool_calls", "n_inspected", "latency_s", "cost_usd_sdk", "agent_input_tokens",
                 "agent_cache_read_tokens", "agent_cache_write_tokens", "agent_output_tokens", "agent_cost_usd",
                 "background_models", "background_input_tokens", "background_cache_read_tokens",
                 "background_cache_write_tokens", "background_output_tokens", "background_cost_usd", "thinking_tokens",
                 "concurrency", "rate_limit_warning"]
REQUEST_FIELDS = ["attempt_id", "episode_id", "turn", "model", "input_tokens", "cache_read_input_tokens",
                  "cache_creation_input_tokens", "output_tokens", "thinking_tokens", "stop_reason", "n_tool_use"]
QUOTA_FIELDS = ["time", "episode_id", "attempt_id", "attempt_no", "signal", "status", "resets_at", "resets_at_local",
                "rate_limit_type", "voided", "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
                "output_tokens", "cost_usd", "detail"]


def check_arms(arms):
    return SS.check_arms(arms, ARM_OK)          # A0 / P1 / P2: the same checks as before; P4 / M2: stage arms


def twp_module():
    """claude_sdk/twp.py, imported only when a run or a score touches TU Wien probe items"""
    from bimforesight.agent.claude_sdk import twp as sonnet_twp
    return sonnet_twp


def is_twp_run(items):
    return any(it.get("plan") == CR.PLAN_TWP for it in items)


def episodes(items, arms):
    """repeat-major schedule: for r, for arm, for item"""
    eps, n = [], 0
    for r in range(1, max(a["repeats"] for a in arms) + 1):
        for a in arms:
            if r > a["repeats"]:
                continue
            for it in items:
                ep = CR.item_episode(it)
                n += 1
                eps.append(dict(ep, runner=RUNNER, episode_id=f"{ep['episode_id']}__{a['arm']}__k{r}",
                                item_episode_id=ep["episode_id"], arm=a["arm"], arm_repeat=r, seq=n,
                                max_turns=a["max_turns"] or ep["max_turns"]))
    return eps


# ----------------------------------------------------------------------------- quota
class QuotaHold(BaseException):
    """an episode met a quota / rate-limit signal and did not complete: nothing was written for it"""


class Quota:
    def __init__(self, run_dir, log=print):
        self.run_dir, self.log, self.lock = Path(run_dir), log, threading.Lock()
        self.signals, self.held, self.warnings = [], [], []

    @property
    def hit(self):
        return bool(self.signals)

    def resets_at(self):
        r = [s["resets_at"] for s in self.signals if s.get("resets_at")]
        return max(r) if r else None

    def note(self, sigs):
        with self.lock:
            new = not self.signals
            self.signals += sigs
        if new:
            self.log(f"QUOTA: {sigs[0]['signal']} (resets_at {local(sigs[0].get('resets_at'))}); no new episode starts")

    def event_rows(self, ep, att, tr, sigs, voided):
        u = tr.get("usage_total") or {}
        rows = [dict(time=datetime.now().isoformat(timespec="seconds"), episode_id=ep["episode_id"],
                     attempt_id=att.attempt_id, attempt_no=att.no, signal=s["signal"], status=tr.get("status"),
                     resets_at=s.get("resets_at"), resets_at_local=local(s.get("resets_at")),
                     rate_limit_type=s.get("rate_limit_type"), voided=voided, input_tokens=u.get("input_tokens"),
                     cache_read_input_tokens=u.get("cache_read_input_tokens"),
                     cache_creation_input_tokens=u.get("cache_creation_input_tokens"),
                     output_tokens=u.get("output_tokens"), cost_usd=tr.get("cost_usd"), detail=s.get("detail"))
                for s in sigs]
        CR.csv_append(self.run_dir / "quota_events.csv", QUOTA_FIELDS, rows)


def local(ts):
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds") if isinstance(ts, (int, float)) else None


async def watch(stream, sigs, warnings):
    """pass every message through; record quota signals (RateLimitEvent rejected, AssistantMessage rate_limit /
    billing_error) and warnings (allowed_warning) before drive() sees the message"""
    async for msg in stream:
        if isinstance(msg, sdk.RateLimitEvent):
            i = msg.rate_limit_info
            d = dict(resets_at=i.resets_at, rate_limit_type=i.rate_limit_type, utilization=i.utilization,
                     overage_status=i.overage_status)
            if i.status == "rejected":
                sigs.append(dict(signal="rate_limit_event_rejected", **d))
            elif i.status == "allowed_warning":
                warnings.append(d)
        elif isinstance(msg, sdk.AssistantMessage) and msg.error in ("rate_limit", "billing_error"):
            sigs.append(dict(signal=f"assistant_error_{msg.error}"))
        yield msg


def result_signals(tr):
    """quota evidence in a non-completed result: HTTP 429 or a usage-limit / rate-limit text"""
    if tr.get("status") == "completed":
        return []
    out = []
    if tr.get("api_error_status") == 429:
        out.append(dict(signal="api_error_status_429"))
    txt = " ".join(str(x) for x in [tr.get("final_text"), tr.get("exception"), *(tr.get("result_errors") or [])] if x)
    m = QUOTA_TEXT.search(txt)
    if m:
        out.append(dict(signal="limit_text", detail=txt[max(0, m.start() - 80):m.end() + 80]))
    return out


# ----------------------------------------------------------------------------- one episode
def role_usage(tr, model):
    mu = tr.get("model_usage") or {}
    out = {}
    for role, keys in (("agent", [k for k in mu if k == model]), ("background", [k for k in mu if k != model])):
        g = lambda f: sum(int((mu[k] or {}).get(f) or 0) for k in keys) if keys else None  # noqa: E731
        c = [mu[k].get("costUSD") for k in keys if isinstance(mu[k].get("costUSD"), (int, float))]
        out.update({f"{role}_input_tokens": g("inputTokens"), f"{role}_cache_read_tokens": g("cacheReadInputTokens"),
                    f"{role}_cache_write_tokens": g("cacheCreationInputTokens"),
                    f"{role}_output_tokens": g("outputTokens"), f"{role}_cost_usd": round(sum(c), 6) if c else None})
    out["background_models"] = " ".join(sorted(k for k in mu if k != model))
    return out


def write_rows(run_dir, ep, att, tr, model, effort, t0, conc, warnings):
    fetched = S.acquisition_sets(tr)[0]
    CR.csv_append(run_dir / "metrics.csv", METRIC_FIELDS, [dict(
        attempt_id=att.attempt_id, episode_id=ep["episode_id"], item_episode_id=ep["item_episode_id"], arm=ep["arm"],
        arm_repeat=ep["arm_repeat"], model=model, effort=effort, status=tr["status"], num_turns=tr.get("num_turns"),
        n_tool_calls=len(tr.get("tool_calls") or []), n_inspected=len(fetched), latency_s=round(time.time() - t0, 2),
        cost_usd_sdk=tr.get("cost_usd"), thinking_tokens=tr.get("thinking_tokens"), concurrency=conc,
        rate_limit_warning=json.dumps(warnings[-1]) if warnings else None, **role_usage(tr, model))])
    CR.csv_append(run_dir / "requests.csv", REQUEST_FIELDS, [dict(
        attempt_id=att.attempt_id, episode_id=ep["episode_id"], turn=t["turn"], model=t.get("model"),
        thinking_tokens=t.get("thinking_tokens"), stop_reason=t.get("stop_reason"),
        n_tool_use=sum(b.get("type") == "tool_use" for b in t.get("blocks") or []),
        **{k: (t.get("usage") or {}).get(k) for k in ("input_tokens", "cache_read_input_tokens",
                                                      "cache_creation_input_tokens", "output_tokens")})
        for t in tr["turns"]])


def user_prompt_for(m, arm, ep):
    """the task prompt + the arm's user_suffix (P2) + the per-item candidate list (I1 / I2: the cluster's
    agent.qwen_vllm.item_suffix, the same bytes as on the cluster; "" for every other arm)"""
    return m["user_prompt"] + (arm.get("user_suffix") or "") + CR.CV.item_suffix(arm, ep)


async def run_episode(ep, plan, arm, cwd, att, run_dir, quota, query=None, scrubbed=None, conc=1, client=None):
    if SS.is_stage_arm(arm):                     # P4 / M2: an agent session + stages (claude_sdk.stages.py)
        return await SS.run_episode(ep, plan, arm, cwd, att, run_dir, quota, sys.modules[__name__], query, client,
                                    scrubbed, conc)
    m = RC.materialize(ep)
    tracer = m["tracer"]
    SX = twp_module() if ep.get("contract") == TWP_CONTRACT else None    # TU Wien probe (claude_sdk/twp.py)
    cfg, tools = (SX.build_server if SX else TS.build_server)(tracer, ep["cond"])
    opts = TS.options_for(plan, cfg, ep["cond"], ep["max_turns"], None, cwd)      # no USD cap (API-equivalent)
    if arm.get("system_suffix"):                                   # P1: appended to the system prompt
        opts.system_prompt = opts.system_prompt + arm["system_suffix"]
    model, effort = plan["sonnet"]["model"], plan["sonnet"]["effort"]
    if TS.isolation_problems(opts, ep["cond"], TS.cli_argv(opts), model):
        raise RuntimeError("tool isolation check failed; refusing to run")
    tr = RC.base_trace(ep, RUNNER, model, attempt=att.no)
    tr.update(attempt_id=att.attempt_id, manifest_sha256=att.rec.get("manifest_sha256"), git_head=att.rec.get("git_head"),
              env=att.rec.get("env"), env_scrubbed=scrubbed, effort=opts.effort)
    prompt = user_prompt_for(m, arm, ep)
    att.reserve(1, None)
    t0 = time.time()
    sigs, warnings = [], []
    expect = dict(tools=TS.allowed_tools(ep["cond"]), model=model)
    stream = (query or sdk.query)(prompt=prompt, options=opts)
    if SX:                                       # TWP: tool descriptions used, and every compaction frame
        tr.update(tool_descriptions="twp.TOOL_DESCRIPTIONS", tool_descriptions_sha256=SX.descriptions_sha(tools))
        stream = SX.compaction_watch(stream, tr)
    await TS.drive(watch(stream, sigs, warnings), tr, tracer, expect=expect)
    if SX:
        tr["n_compactions"] = SX.n_compactions(tr)
    sigs += result_signals(tr) if (sigs or tr.get("status") != "completed") else []
    if sigs:
        quota.note(sigs)
    if sigs and tr["status"] != "completed":                    # held: nothing is written for this attempt
        tr["latency_s"] = round(time.time() - t0, 2)
        tr["quota_signals"] = sigs
        T.dump(run_dir / "quota_held" / f"{ep['episode_id']}.{att.attempt_id}.json", tr)
        quota.event_rows(ep, att, tr, sigs, True)
        with quota.lock:
            quota.held.append(dict(attempt_id=att.attempt_id, episode_id=ep["episode_id"], attempt_no=att.no,
                                   signals=sigs, usage_total=tr.get("usage_total"), cost_usd=tr.get("cost_usd")))
        if SX:
            SX.account(run_dir, ep, att, tr, "quota_held")
        raise QuotaHold(ep["episode_id"])
    if sigs:
        quota.event_rows(ep, att, tr, sigs, False)
    if SX:                                       # after the quota check: context exhaustion on specific evidence only
        SX.context_exhausted(tr)                 # (final, unscoreable, ITT); a numeric 429 / 5xx stays quota / infra
    tr.update(arm=arm["arm"], arm_spec=arm, arm_sha256=T.sha(json.dumps(arm, sort_keys=True)),
              item_episode_id=ep["item_episode_id"], arm_repeat=ep["arm_repeat"], quota_signals=sigs or None,
              rate_limit_warnings=warnings or None, user_prompt_suffix_sha256=T.sha(arm.get("user_suffix") or ""),
              system_prompt_sha256_sent=T.sha(opts.system_prompt), user_prompt_sha256_sent=T.sha(prompt))
    cand = CR.CV.item_suffix_entry(arm, ep)                    # I1 / I2: which candidate list (as the cluster trace)
    if cand is not None:
        tr["item_suffix"] = dict(file=arm["item_suffix"]["file"], file_sha256=arm["item_suffix"]["sha256"],
                                 suffix_sha256=T.sha(cand["suffix"]), n_candidates=len(cand["candidates"]))
    write_rows(run_dir, ep, att, tr, model, effort, t0, conc, warnings)    # before the ledger row (as the cluster)
    if SX:
        SX.twp_rows(run_dir, ep, att, tr, t0)
        SX.account(run_dir, ep, att, tr, "infra" if RC.is_infra(tr) else "final")
    return TS.finish(ep, plan, tr, att, t0)


# ----------------------------------------------------------------------------- the batch
def stop_time(hhmm, now=None):
    if not hhmm:
        return None
    now = now or datetime.now()
    h, m = (int(x) for x in hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def void_held(quota):
    """held attempts out of the journal's attempts (state admitted / dispatched, never finalized) into quota_voided"""
    ids = {h["attempt_id"]: h for h in quota.held}
    if not ids:
        return 0
    with RC.Lock(RC.SCOPES[SCOPE]["lock"]):
        J = RC.Journal(SCOPE)
        keep, n = [], 0
        for a in J.d["attempts"]:
            if a["attempt_id"] in ids and a["state"] != "finalized":
                J.d.setdefault("quota_voided", []).append(dict(a, voided_at=datetime.now().isoformat(timespec="seconds"),
                                                               signals=ids[a["attempt_id"]]["signals"]))
                n += 1
            else:
                keep.append(a)
        J.d["attempts"] = keep
        J.save()
    return n


def run(arms_path, items_path, run_dir, stop_at=None, concurrency=2, query=None, clock=None, scrub=True, log=print,
        client=None, deadline=None, token_cap=None):
    """deadline: an absolute datetime (a fixed end time); it is never rolled over: already passed after
    preflight means rc 3 (held) with nothing dispatched. stop_at "HH:MM" (manual runs) is the next occurrence.
    TU Wien probe items (data/twp/plan.json): claude_sdk.twp.preflight (rc 5 on a problem), the run binds the TWP digest and
    runs under claude_sdk.twp.run_scope; token_cap (main-loop tokens of every attempt in the run dir) stops admission and
    gives rc 6 (claude_sdk.twp.RC_TOKEN_CAP). Without TWP items nothing of this is used."""
    clock = clock or datetime.now
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    arms = check_arms(CR.load_arms(arms_path))
    items = json.loads(Path(items_path).read_text(encoding="utf-8"))
    eps = episodes(items, arms)
    by_arm = {a["arm"]: a for a in arms}
    if not 1 <= concurrency <= 2:
        raise SystemExit("concurrency must be 1 or 2")
    qf = run_dir / "quota.json"
    qstate = T.load(qf) if qf.exists() else dict(events=[])
    if qstate.get("resets_at") and time.time() < qstate["resets_at"]:
        log(f"HELD: the quota resets at {local(qstate['resets_at'])}; nothing dispatched")
        return 3
    bad, sha = CR.data_problems(items)
    SX = twp_module() if is_twp_run(items) else None
    run_sha, ifc_twp = sha, None
    if SX:                                       # TU Wien probe: suite digest, prepared IFC, arm keys
        bt, run_sha, ifc_twp = SX.preflight(items, arms, run_dir)
        bad = bad + bt
        eps = [dict(e, prepared_ifc=str(ifc_twp)) for e in eps]
    elif token_cap is not None:
        log("REFUSED: --token-cap is a TWP run option")
        return 5
    if bad:
        log(f"REFUSED: input check failed: {bad[:5]}")
        return 5
    plan = T.load(T.at(PLAN_H))                                 # the Probe H Sonnet identity (model, effort)
    bi = CR.item_suffix_problems(arms, items, {plan["sonnet"]["model"]})     # I1 / I2 lists (I2: Sonnet's own compile)
    if bi:
        log(f"REFUSED: candidate list check failed: {bi[:5]}")
        return 5
    scrubbed = TS.scrub_env() if scrub else None
    end = deadline if deadline is not None else stop_time(stop_at, clock())
    if deadline is not None and clock() >= deadline:
        log(f"HELD: the deadline {deadline.isoformat(timespec='seconds')} has passed; nothing dispatched")
        return 3
    quota = Quota(run_dir, log)
    cfg = dict(started=clock().isoformat(timespec="seconds"), arms=arms, items=str(items_path),
               items_sha256=T.sha_file(items_path), n_episodes=len(eps), stop_at=end.isoformat() if end else None,
               concurrency=concurrency, model=plan["sonnet"]["model"], effort=plan["sonnet"]["effort"],
               manifest_h_sha256=sha)
    cap = None
    if SX:
        cap = SX.TokenCap(run_dir, token_cap)
        cfg.update(manifest_twp_sha256=run_sha, prepared_ifc=str(ifc_twp), prepared_sha256=SX.TW.PREPARED_SHA256,
                   token_cap=token_cap, max_attempts=SX.TWP_MAX_ATTEMPTS, sdk_version=getattr(sdk, "__version__", None),
                   tool_descriptions="twp.TOOL_DESCRIPTIONS")
    T.dump(run_dir / "run_config.json", cfg)

    def may_start():
        if quota.hit:
            return f"quota / rate limit (resets_at {local(quota.resets_at())})"
        if end is not None and clock() >= end:
            return f"stop-at {end.isoformat(timespec='minutes')} reached"
        return cap.check() if cap else None
    log(f"{len(eps)} episodes ({', '.join(a['arm'] for a in arms)}), concurrency {concurrency}, stop-at {end}")
    rc = None
    with RC.run_dir_paths(run_dir), tempfile.TemporaryDirectory(prefix="sonnet_iv_cwd_") as cwd, \
            (SX.run_scope(ifc_twp) if SX else contextlib.nullcontext()):
        try:
            rc = RC.run_batch(None, eps, lambda ep, att: asyncio.run(run_episode(
                ep, plan, by_arm[ep["arm"]], cwd, att, run_dir, quota, query, scrubbed, concurrency, client)),
                scope=SCOPE, usd=False, cap_usd=None, manifest_sha=run_sha, log=log, concurrency=concurrency,
                may_start=may_start)
        except QuotaHold:
            rc = 3
        n_void = void_held(quota)
    if cap is not None and cap.hit and rc in (0, 3, None):
        log(f"TOKEN CAP: main-loop tokens {cap.spent:,} >= {cap.cap:,}; no new episode started (exit "
            f"{SX.RC_TOKEN_CAP}: ask before raising it)")
        rc = SX.RC_TOKEN_CAP
    if quota.hit:
        qstate["events"] = qstate.get("events", []) + [dict(at=clock().isoformat(timespec="seconds"),
                                                            signals=quota.signals, voided=n_void)]
        qstate["resets_at"] = quota.resets_at()
        T.dump(qf, qstate)
        log(f"HELD by quota: {n_void} in-flight attempt(s) voided (not counted); resets_at {local(quota.resets_at())}")
        rc = 3 if rc in (0, 3, None) else rc
    return rc


# ----------------------------------------------------------------------------- score / status
def score(run_dir, arms_path, items_path):
    run_dir = Path(run_dir)
    items = json.loads(Path(items_path).read_text(encoding="utf-8"))
    eps = {e["episode_id"]: e for e in episodes(items, check_arms(CR.load_arms(arms_path)))}
    SX = twp_module() if is_twp_run(items) else None
    with RC.run_dir_paths(run_dir):
        bad = RC.reconcile(RC.Journal(SCOPE), [RUNNER])
        if bad:
            raise SystemExit("reconcile failed: " + " | ".join(bad[:6]))
        rows = [r for r in RC.ledger_rows(run_dir / "ledger.csv") if r["infra"] == "False"]
    if SX:                                       # TWP: the run's digest = the files on disk (as agent.qwen_runs.score)
        SX.score_check(run_dir, eps)
    out, recs = [], {}
    for r in rows:
        ep = eps[r["episode_id"]]
        rec = T.load(T.at(ep["bank_record"]))
        recs[ep["bank_record"]] = rec
        tr = T.load(run_dir / "traces" / RUNNER / f"{r['episode_id']}.json")
        # the extraction rule, then the scorer (TWP records with the TU Wien profile); I1 / I2 add candidate columns
        prof = S.profile_of(rec)
        row = dict(S.score_row(rec, tr, **prof), item_episode_id=ep["item_episode_id"], arm=ep["arm"],
                   arm_repeat=ep["arm_repeat"])
        out.append(dict(row, **CI.candidate_columns(rec, tr, row, prof.get("families"))))
    m = run_dir / "merged"
    m.mkdir(exist_ok=True)
    S.write_csv(m / "scores.csv", out)
    met = {x["attempt_id"]: x for x in RC.ledger_rows(run_dir / "metrics.csv")} if (run_dir / "metrics.csv").exists() else {}
    led = RC.ledger_rows(run_dir / "ledger.csv")
    fields = RC.LEDGER_FIELDS + [f for f in METRIC_FIELDS if f not in RC.LEDGER_FIELDS]
    with open(m / "ledger.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(dict(met.get(r["attempt_id"], {}), **r) for r in led)
    (m / "bank").mkdir(exist_ok=True)
    for b in sorted({e["bank_record"] for e in eps.values()}):
        shutil.copyfile(T.at(b), m / "bank" / Path(b).name)
    if SX:                                       # TWP: main-loop / modelUsage tokens per final trace
        SS.export_tokens(run_dir)
    return out


def status(run_dir):
    run_dir = Path(run_dir)
    with RC.run_dir_paths(run_dir):
        J = RC.Journal(SCOPE)
        led = RC.ledger_rows(run_dir / "ledger.csv") if (run_dir / "ledger.csv").exists() else []
    fin = [r for r in led if r["infra"] == "False"]
    cfg = T.load(run_dir / "run_config.json") if (run_dir / "run_config.json").exists() else {}
    q = T.load(run_dir / "quota.json") if (run_dir / "quota.json").exists() else {}
    return dict(n_scheduled=cfg.get("n_episodes"), n_final=len(fin), n_infra_rows=len(led) - len(fin),
                n_quota_voided=len(J.d.get("quota_voided", [])), stop=J.d.get("stop"),
                unresolved=[a["attempt_id"] for a in J.unresolved()], quota_resets_at=local(q.get("resets_at")))


def resolve(run_dir, attempt_id, note, log=print):
    """an attempt left open by a killed process -> an infrastructure attempt (archived; the episode re-runs on the
    next `run`). The note states what was read in the log."""
    if not (note or "").strip():
        raise RC.RunRefused("--note '<what ended the process>' is required")
    with RC.run_dir_paths(Path(run_dir)):
        a = RC.Journal(SCOPE).get(attempt_id)
        if a is not None and a["state"] == "finalized":
            raise RC.RunRefused(f"{attempt_id} is already finalized")
        return RC.resolve(SCOPE, attempt_id, note=note, retry=True, usd=False, log=log)
