"""One agent episode against a self-hosted vLLM server (OpenAI-compatible chat completions).

A Conversation keeps the message list, dispatches tool calls through the episode's TracingEngine, stops at the
episode's max_turns or at the first assistant message without tool calls, and records every request's usage."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import loop as RC
from bimforesight.agent import openai_wire as RQ
from bimforesight.agent import openai_wire as VF
from bimforesight.agent import openai_wire as DS
from bimforesight.scoring import score as S

RUNNER = "Q-cluster"
TRANSPORT = "vllm-cluster"
PROVIDER = "self-hosted vLLM"
SPATIAL, RELATION = ("query_spatial_box",), ("get_related_elements",)
ARM_REQUEST_KEYS = ("reasoning_effort", "max_tokens", "thinking_token_budget", "enable_thinking")
TIME_MARGIN_S = 30
CLAMP_FLOOR, CLAMP_MARGIN = 4096, 2048    # TWP only: max_tokens clamp to the context left (98,304)
CONTEXT_EXHAUSTED = "context_exhausted"   # TWP only: status when the context is used up (not infra, never retried)
CONTEXT_RE = re.compile(r"maximum context length|maximum model length")    # vLLM's 400 length rejections
GUARDED_CONTRACTS = ("tuwien_probe",)     # MR48 / Probe H requests are sent exactly as before


def clamp_max_tokens(configured, est_input, max_model_len):
    """max_tokens for one request: the configured value, lowered to the context left after the estimated input
    (minus CLAMP_MARGIN); None (do not send: context_exhausted) when less than CLAMP_FLOOR is left"""
    room = max_model_len - est_input - CLAMP_MARGIN
    return None if room < CLAMP_FLOOR else min(configured, room)


def context_rejection(ex):
    """True when vLLM refused the request because the prompt (+ output) exceeds the model length (HTTP 400)"""
    return str(ex.code) == "400" and bool(CONTEXT_RE.search(f"{ex.body or ''} {ex.detail or ''}"))


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def gpu_type(name, mem_mib=None):
    n = str(name or "")
    if "H200" in n:
        return "H200"
    if "A100" in n:
        return "A100-80GB" if (mem_mib or 0) >= 80000 or "80GB" in n else "A100-40GB"
    return n or None


class Server:
    """one vLLM server on this node. `job` (agent.qwen_runs.job_info) is copied into every request record and trace."""

    def __init__(self, cfg, model_key, base_url, api_key=None, job=None):
        bad = VF.loopback_problem(base_url)
        if bad:
            raise RC.RunRefused(bad)
        self.cfg, self.model_key, self.model = cfg, model_key, cfg["models"][model_key]
        self.served, self.base_url, self.api_key, self.job = self.model["served_name"], base_url, api_key, job or {}
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.version = None

    def health(self):
        ""
        want_v, want_len = self.cfg["vllm"]["version"], self.cfg["vllm"]["max_model_len"]
        try:
            data = VF.http_get_json(self.base_url.rstrip("/") + "/models", self.api_key).get("data") or []
            ids = [m.get("id") for m in data]
            mml = next((m.get("max_model_len") for m in data if m.get("id") == self.served), None)
            ver = VF.http_get_json(self.base_url.rstrip("/").rsplit("/v1", 1)[0] + "/version", self.api_key).get("version")
        except Exception as ex:  # noqa: BLE001
            return dict(ok=False, error=f"{type(ex).__name__}: {ex}"[-300:])
        self.version = ver
        ok = self.served in ids and mml == want_len and str(ver).split("+")[0] == want_v
        return dict(ok=ok, ids=ids, max_model_len=mml, vllm_version=ver, want=dict(version=want_v, max_model_len=want_len))

    def send(self, req, timeout=None, role="agent"):
        """one chat completion; raises RQ.CallFailed (infra / final). The per-request record is written into usage."""
        t0 = time.time()
        resp = VF.normalize_response(RQ.post(req, self.api_key, endpoint=self.url, timeout=timeout))
        repairs, raw = 0, []
        ch = resp.get("choices")
        msg = ch[0].get("message") if isinstance(ch, list) and ch and isinstance(ch[0], dict) else None
        for c in (msg.get("tool_calls") if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list) else []):
            fn = c.get("function") if isinstance(c, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                fixed, rep = DS.repair_args(fn["arguments"])
                if rep:                                  # the raw string is kept, never replayed
                    raw.append(fn["arguments"])
                    fn["arguments"] = fixed
                    repairs += 1
        u = resp.get("usage")
        if isinstance(u, dict):
            det = u.get("prompt_tokens_details")
            u.update(role=role, latency_s=round(time.time() - t0, 3), arg_repairs=repairs,
                     cached_prompt_tokens=det.get("cached_tokens") if isinstance(det, dict) else None,
                     served_name=self.served, revision=self.model["revision"], gpu_type=self.job.get("gpu_type"),
                     speculative_config=self.model.get("speculative_config"))
            if raw:
                u["arguments_raw"] = raw
        return resp

    def served_record(self):
        v = self.cfg["vllm"]
        return dict(model_key=self.model_key, path=self.model["path"], served_name=self.served,
                    revision=self.model["revision"], vllm_version=self.version, max_model_len=v["max_model_len"],
                    kv_cache_dtype=v["kv_cache_dtype"], kv_scale_note=v["kv_scale_note"],
                    enable_prefix_caching=v["enable_prefix_caching"], tool_call_parser=v["tool_call_parser"],
                    reasoning_parser=v["reasoning_parser"], speculative_config=self.model.get("speculative_config"),
                    sampling=self.model["sampling"], base_url=self.base_url)


_ITEM_FILES = {}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def item_suffix_file(spec):
    """the per-item suffix file an arm binds (I1 / I2: {"file": <path from the repository root>, "sha256": <its sha256>}),
    loaded once; refused (RunRefused) when the file is missing or its sha256 differs from the arm's"""
    key = (spec["file"], spec["sha256"])
    if key not in _ITEM_FILES:
        p = T.at(spec["file"])
        if not p.is_file() or T.sha_file(p) != spec["sha256"]:
            raise RC.RunRefused(f"item_suffix file {spec['file']} is missing or its sha256 differs from the arm's")
        _ITEM_FILES[key] = T.load(p)
    return _ITEM_FILES[key]


def item_suffix_entry(arm, ep):
    """-> the bound file's entry for this episode's item (None for an arm without item_suffix); refused when the item
    has no entry, or when the entry was built from another prompt or pre-edit model than the scheduled episode's"""
    spec = arm.get("item_suffix")
    if not spec:
        return None
    d = item_suffix_file(spec)["items"].get(ep.get("item_episode_id") or ep["episode_id"])
    if d is None:
        raise RC.RunRefused(f"{spec['file']} has no entry for {ep.get('item_episode_id') or ep['episode_id']}")
    if (d.get("prompt_sha256"), d.get("baseline_sha256")) != (ep["prompt_sha256"], ep["baseline_sha256"]):
        raise RC.RunRefused(f"{spec['file']}: the entry of {ep['episode_id']} was built from another prompt / model")
    return d


def item_suffix(arm, ep):
    ""
    d = item_suffix_entry(arm, ep)
    return "" if d is None else d["suffix"]


def episode_tools(ep):
    """the Probe H tool list; TU Wien probe episodes (contract tuwien_probe) get the same names and schemas with
    TWP's descriptions (benchmark.twp.build: no axis-aligned fields, no N/S/E/W boundary sides)"""
    if ep.get("contract") == "tuwien_probe":
        from bimforesight.benchmark.twp import build as twp
        return twp.openai_tools(ep["cond"], bool(ep.get("batched_rel")))
    return RQ.openai_tools(ep["cond"], bool(ep.get("batched_rel")))


def build_request(server, arm, messages, ep):
    """the Probe H REL request on this server + the arm's overrides (reasoning_effort, max_tokens,
    thinking_token_budget, enable_thinking)"""
    r = arm.get("request") or {}
    req = dict(model=server.served, messages=VF.wire_messages(messages), tools=episode_tools(ep), tool_choice="auto",
               max_tokens=r.get("max_tokens", server.cfg["runner"]["max_tokens"]),
               chat_template_kwargs={"enable_thinking": bool(r.get("enable_thinking", True))}, **server.model["sampling"])
    for k in ("reasoning_effort", "thinking_token_budget"):
        if r.get(k) is not None:
            req[k] = r[k]
    return req


def _fail(tr, status, reason, **kw):
    tr.update(status=status, terminal_reason=reason, **kw)


class Conversation:
    """one episode's message list on one server. step() is one request (+ its tool calls). Stage 1 is capped by the
    `att` (agent.loop.Attempt) is optional: the batch runner passes it for the journal.
    A child (`parent=`, M2's critic) has its own message list, starting with `first_user`, and its own status, but
    writes its turns, tool calls and tokens into the parent's trace: one trace per episode, turn numbers global."""

    def __init__(self, ep, server, arm, role="agent", deadline=None, att=None, first_user=None, parent=None):
        self.ep, self.server, self.arm, self.role, self.deadline = ep, server, arm, role, deadline
        if parent is not None:
            self.att, self.tracer, self.tot, self.user_prompt = parent.att, parent.tracer, parent.tot, parent.user_prompt
            self.messages = [parent.messages[0], {"role": "user", "content": first_user}]
            self.tr = dict(status=None, terminal_reason=None, final_text=None, answers=[], user_appends=[],
                           **{k: parent.tr[k] for k in ("turns", "turn_flags", "models", "stages")})
        else:
            m = RC.materialize(ep)                       # every input hash re-checked
            self.att, self.tracer, self.user_prompt = att, m["tracer"], m["user_prompt"]
            self.messages = [{"role": "system", "content": m["system_prompt"] + (arm.get("system_suffix") or "")},
                             {"role": "user", "content": first_user if first_user is not None else
                              m["user_prompt"] + (arm.get("user_suffix") or "") + item_suffix(arm, ep)}]
            self.tr = RC.base_trace(ep, RUNNER, server.served, f"vllm {server.version} @ cluster (self-hosted)",
                                    attempt=att.no if att else 1)
            self.tr.update(turn_flags=[], delivery_tracking=True, answers=[], user_appends=[], stages=[])
            if att:
                self.tr.update(attempt_id=att.attempt_id, manifest_sha256=att.rec.get("manifest_sha256"),
                               git_head=att.rec.get("git_head"), env=att.rec.get("env"))
            self.tot = dict(prompt_tokens=0, completion_tokens=0, reasoning_tokens=0)
        self.root_tr = parent.root_tr if parent is not None else self.tr   # the episode's trace (usage_incomplete)
        self.prev_used, self.n_at_prev = None, 0       # this conversation's last prompt + completion tokens (clamp)
        self.guard = ep.get("contract") in GUARDED_CONTRACTS       # TWP: clamp + context_exhausted; else as before
        self.stage_start, self.stage_cap = len(self.tr["turns"]), None
        self.t0 = time.time()

    def begin_stage(self, cap):
        """the next requests are a new stage with its own turn cap (stage 1 keeps the episode's max_turns)"""
        self.stage_start, self.stage_cap = len(self.tr["turns"]), cap

    def end_stage(self, name):
        """record the stage that just ended in tr["stages"]; -> that record"""
        rec = dict(stage=name, role=self.role, start_turn=self.stage_start + 1,
                   cap=self.ep["max_turns"] if self.stage_cap is None else self.stage_cap,
                   n_turns=len(self.tr["turns"]) - self.stage_start, status=self.tr["status"],
                   terminal_reason=self.tr["terminal_reason"])
        self.tr["stages"].append(rec)
        return rec

    def terminal(self):
        return self.tr["status"] not in (None, "completed")

    def append_user(self, text, cap=None):
        """        the requests after it are a new stage with that turn cap"""
        if self.tr["status"] != "completed":
            raise RuntimeError(f"append_user after status {self.tr['status']!r}")
        self.messages.append({"role": "user", "content": text})
        self.tr["user_appends"].append(dict(after_turn=len(self.tr["turns"]), content=text))
        self.tr.update(status=None, terminal_reason=None)
        if cap is not None:
            self.begin_stage(cap)

    def input_estimate(self, req):
        """conservative input tokens of `req`: the last response's prompt + completion tokens of this conversation plus
        the characters / 2 of the messages added since; without a last response, the characters / 2 of every message
        and the tool list"""
        if self.prev_used is None:
            return (len(json.dumps(req["messages"], ensure_ascii=False)) + len(json.dumps(req["tools"]))) // 2
        return self.prev_used + len(json.dumps(req["messages"][self.n_at_prev:], ensure_ascii=False)) // 2

    def clamp(self, req, turn):
        """TWP only (self.guard): lower req["max_tokens"] to the context left (clamp_max_tokens), logged per request
        in the episode's trace (max_tokens_log); -> False (do not send) when less than CLAMP_FLOOR is left. Other
        contracts: nothing changes, nothing is logged."""
        if not self.guard:
            return True
        est, cfg = self.input_estimate(req), req["max_tokens"]
        mt = clamp_max_tokens(cfg, est, self.server.cfg["vllm"]["max_model_len"])
        self.root_tr.setdefault("max_tokens_log", []).append(dict(turn=turn, role=self.role, configured=cfg,
                                                                 input_estimate=est, max_tokens=mt, sent=mt is not None))
        if mt is not None:
            req["max_tokens"] = mt
        return mt is not None

    def step(self):
        """-> "tool_calls" (results appended), "answer" (status completed) or "stopped" (terminal status set)"""
        tr, tracer = self.tr, self.tracer
        turn = len(tr["turns"]) + 1
        if (turn > self.ep["max_turns"]) if self.stage_cap is None else (turn - self.stage_start > self.stage_cap):
            _fail(tr, "max_turns", "max_turns")
            return "stopped"
        tracer.turn = turn
        req = build_request(self.server, self.arm, self.messages, self.ep)
        if not self.clamp(req, turn):                    # TWP: the context is used up (estimate), nothing is sent
            _fail(tr, CONTEXT_EXHAUSTED, CONTEXT_EXHAUSTED, context_exhausted_by="estimate", exception_infra=False)
            return "stopped"
        if "first_request" not in tr:                    # what was actually sent (the arm's suffixes included)
            wm = req["messages"]
            tr["first_request"] = dict(role=self.role, system_sha256=T.sha(wm[0]["content"]),
                                       user_sha256=T.sha(wm[1]["content"]), system_chars=len(wm[0]["content"]),
                                       user_chars=len(wm[1]["content"]))
        timeout = self.server.cfg["runner"]["request_timeout_s"]
        if self.deadline is not None:
            timeout = min(timeout, self.deadline - time.time() - TIME_MARGIN_S)
            if timeout <= 0:                              # the job's time is up: infrastructure, re-run in a later job
                _fail(tr, "error", "deadline", exception_infra=True)
                return "stopped"
        if self.att:
            self.att.reserve(turn, 0.0)
        n_before = len(tracer.calls)
        try:
            resp = self.server.send(req, timeout, role=self.role)
        except RQ.CallFailed as ex:
            if self.att:
                self.att.settle(None, "not_usd")
            if self.guard and context_rejection(ex):     # TWP: vLLM refused the length; no tokens were generated
                tr["turns"].append(dict(turn=turn, role=self.role, model=None, provider=None, usage=None, cost=None,
                                        finish_reason=None, failed=CONTEXT_EXHAUSTED, api_error_status=ex.code))
                _fail(tr, CONTEXT_EXHAUSTED, CONTEXT_EXHAUSTED, context_exhausted_by="vllm_400", api_error_status=ex.code,
                      error_body=ex.body, exception=str(ex)[-2000:], exception_infra=False)
                return "stopped"
            u = (ex.resp or {}).get("usage") if isinstance(ex.resp, dict) else None
            if isinstance(u, dict):                       # an error body that still reports usage: counted
                self.add_usage(u)
            elif not ex.infra:                            # dispatched, failed, no usage: the total is unknown
                self.add_usage(None, dict(turn=turn, role=self.role, kind=ex.kind,
                                          why="a dispatched request failed without usage"))
            if ex.billing != "zero":                      # dispatched: one per-turn record, as every other request
                tr["turns"].append(dict(turn=turn, role=self.role, model=None, provider=None,
                                        usage=u if isinstance(u, dict) else None, cost=None, finish_reason=None,
                                        failed=ex.kind, api_error_status=ex.code))
            _fail(tr, "malformed_response" if ex.kind == "malformed_response" else "error", ex.kind,
                  api_error_status=ex.code, error_body=ex.body, exception=str(ex)[-2000:], exception_infra=ex.infra)
            return "stopped"
        if self.att:
            self.att.settle(None, "not_usd")
        for c in tracer.calls[:n_before]:                 # the request that carried this role's results was answered
            if c.get("role") == self.role:
                c.setdefault("delivered", True)
        if isinstance(resp.get("model"), str) and resp["model"] not in tr["models"]:
            tr["models"].append(resp["model"])
        self.add_usage(resp.get("usage"))                 # every response, before any shape check returns
        bad = RQ.response_problem(resp)
        if bad:
            tr["turns"].append(dict(turn=turn, role=self.role, model=resp.get("model"), provider=None,
                                    usage=resp.get("usage"), cost=None, finish_reason=None, malformed=bad))
            _fail(tr, "malformed_response", bad)
            return "stopped"
        u = resp.get("usage") or {}
        ch = resp["choices"][0]
        msg, fin = ch["message"], ch.get("finish_reason")
        calls = msg.get("tool_calls") or []
        tr["turns"].append(dict(turn=turn, role=self.role, model=resp.get("model"), provider=None, usage=u, cost=None,
                                finish_reason=fin, native_finish_reason=ch.get("native_finish_reason"),
                                content=msg.get("content"), reasoning=msg.get("reasoning"), n_tool_calls=len(calls),
                                tool_calls=[dict(id=c.get("id"), name=(c.get("function") or {}).get("name"),
                                                 arguments=(c.get("function") or {}).get("arguments")) for c in calls]))
        fl = RQ.turn_flags(tr["turns"][-1], None, reasoning_enabled=bool(
            (self.arm.get("request") or {}).get("enable_thinking", True)), check_provider=False,
            expect_model=self.server.served)
        tr["turns"][-1]["flags"] = fl
        tr["turn_flags"] += [dict(turn=turn, flag=f, provider=None, model=resp.get("model")) for f in fl]
        self.messages.append({k: msg[k] for k in ("role", "content", "tool_calls", "reasoning", "reasoning_details")
                              if k in msg})
        pt, ct = u.get("prompt_tokens"), u.get("completion_tokens")
        ok = all(isinstance(v, int) and v >= 0 for v in (pt, ct))
        self.prev_used, self.n_at_prev = (pt + ct if ok else None), len(self.messages)
        if "model_mismatch" in fl:
            _fail(tr, "error", "served_model_mismatch", exception_infra=False)
        elif fin == "error":
            code = (ch.get("error") or {}).get("code") if isinstance(ch.get("error"), dict) else None
            _fail(tr, "error", "finish_reason_error", api_error_status=code, exception_infra=RQ._infra_code(code))
        elif fin == "length":
            _fail(tr, "truncated", "length", final_text=msg.get("content"))
        elif fin == "content_filter":
            _fail(tr, "content_filter", "content_filter", final_text=msg.get("content"))
        elif fin == "tool_calls" and not calls:
            _fail(tr, "error", "tool_calls_without_calls", exception_infra=False)
        elif fin not in ("stop", "tool_calls"):
            _fail(tr, "error", f"finish_reason:{fin}", exception_infra=False)
        elif not calls:
            tr.update(final_text=msg.get("content"), status="completed", terminal_reason=fin)
            tr["answers"].append(dict(turn=turn, content=msg.get("content")))
            return "answer"
        if self.terminal():
            return "stopped"
        for c in calls:
            fn = c.get("function") if isinstance(c.get("function"), dict) else {}
            args, err = RQ.parse_tool_args(fn.get("arguments"))
            out = (tracer.record_invalid(fn.get("name"), fn.get("arguments"), err, tool_use_id=c.get("id")) if err
                   else tracer.call(fn.get("name"), args, tool_use_id=c.get("id")))
            tracer.calls[-1]["role"] = self.role         # acquisition by role (M2: agent vs critic)
            self.messages.append({"role": "tool", "tool_call_id": c.get("id"), "content": out})
        return "tool_calls"

    def add_usage(self, u, incomplete=None):
        """add one response's usage to the episode totals (shared with M2's critic). A count that is missing or not a
        non-negative integer makes that total unknown (None), never 0 or a silent subtotal. `incomplete` (a dispatched
        request failed without any usage) makes every total unknown; it is recorded in tr["usage_incomplete"], and
        episode_metrics makes that role's token totals unknown as well."""
        u = u if isinstance(u, dict) else {}
        det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
        for k, v in (("prompt_tokens", u.get("prompt_tokens")), ("completion_tokens", u.get("completion_tokens")),
                     ("reasoning_tokens", u.get("reasoning_tokens", det.get("reasoning_tokens")))):
            self.tot[k] = self.tot[k] + v if _count(v) and incomplete is None and self.tot[k] is not None else None
        if incomplete:
            self.root_tr.setdefault("usage_incomplete", []).append(incomplete)

    def run_until_answer(self):
        while True:
            r = self.step()
            if r != "tool_calls":
                return r

    def finish(self, concurrency=1):
        ""
        tr, tot = self.tr, self.tot
        for c in self.tracer.calls:
            c.setdefault("delivered", False)
        tr.update(tool_calls=self.tracer.calls, usage_total=tot, thinking_tokens=tot["reasoning_tokens"],
                  num_turns=len(tr["turns"]), latency_s=round(time.time() - self.t0, 2),
                  tokens_total=None if None in (tot["prompt_tokens"], tot["completion_tokens"]) else
                  tot["prompt_tokens"] + tot["completion_tokens"])
        RC.canonicalize(tr, TRANSPORT, __file__, provider=PROVIDER, revision=self.server.model["revision"],
                        declared_precision="FP8")
        tr["metrics"] = episode_metrics(tr, concurrency)
        cached, prompt = tr["metrics"]["cached_prompt_tokens"], tot["prompt_tokens"]
        known = cached is not None and prompt is not None      # vLLM's split; blank (unknown) when not reported
        tr["usage"].update(new_input=prompt - cached if known else None, cache_read=cached if known else None)
        return tr


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _usage(t):
    return t.get("usage") if isinstance(t.get("usage"), dict) else {}


def episode_metrics(tr, concurrency=1):
    """    critical-path vs summed agent seconds, and GPU seconds (an estimate per episode; the job record has the truth)"""
    roles = {}
    for t in tr["turns"]:
        u = _usage(t)
        r = roles.setdefault(t.get("role") or u.get("role") or "agent", dict(requests=0, prompt_tokens=0, completion_tokens=0,
                                                            reasoning_tokens=0, cached_prompt_tokens=0, latency_s=0.0))
        r["requests"] += 1
        det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
        for k, v in (("prompt_tokens", u.get("prompt_tokens")), ("completion_tokens", u.get("completion_tokens")),
                     ("reasoning_tokens", u.get("reasoning_tokens", det.get("reasoning_tokens"))),
                     ("cached_prompt_tokens", u.get("cached_prompt_tokens"))):
            r[k] = r[k] + v if _count(v) and r[k] is not None else None     # as Conversation.add_usage
        lat = u.get("latency_s")
        r["latency_s"] = r["latency_s"] + lat if isinstance(lat, (int, float)) and r["latency_s"] is not None else None
    for x in tr.get("usage_incomplete") or []:        # a dispatched request of this role failed without usage
        r = roles.setdefault(x["role"], dict(requests=0, prompt_tokens=0, completion_tokens=0, reasoning_tokens=0,
                                             cached_prompt_tokens=0, latency_s=0.0))
        r.update(prompt_tokens=None, completion_tokens=None, reasoning_tokens=None, cached_prompt_tokens=None)
    calls = tr["tool_calls"]
    req_s = sum(_usage(t).get("latency_s") or 0 for t in tr["turns"])
    cached = [r["cached_prompt_tokens"] for r in roles.values()]
    return dict(roles=roles, n_tool_calls=len(calls), n_spatial_queries=sum(c["name"] in SPATIAL for c in calls),
                n_relation_queries=sum(c["name"] in RELATION for c in calls),
                n_inspected=len(S.acquisition_sets(tr)[0]),
                cached_prompt_tokens=None if None in cached else sum(cached),
                arg_repairs=sum(_usage(t).get("arg_repairs") or 0 for t in tr["turns"]),
                n_answers=len(tr.get("answers") or []), critical_path_s=tr["latency_s"],
                agent_s_sum=round(req_s + sum(c.get("latency_s") or 0 for c in calls), 3),
                gpu_s_est=round(tr["latency_s"] / max(1, concurrency), 2),
                gpu_s_note="estimate = episode wall seconds / episodes in flight; the job record holds the GPU seconds")
