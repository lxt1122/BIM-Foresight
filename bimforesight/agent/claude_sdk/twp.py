"""Sonnet on the TU Wien probe: TWP tool descriptions, up to 4 attempts per episode, context-exhaustion
detection and token accounting."""
from __future__ import annotations

import contextlib
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.agent import qwen_runs as CR
from bimforesight.agent.claude_sdk import transport as TS

T, RC = CR.T, CR.RC
sdk, PQ = TS.sdk, TS.PQ
TW = CR.twp()                                    # benchmark.twp.build
PLAN_TWP = CR.PLAN_TWP
ARMS_TWP = T.DATA / "arms" / "sonnet_twp_a0.json"
ITEMS_TWP = TW.ITEMS
TWP_MAX_ATTEMPTS = 4                             # 1 + up to 3 infra retries; MR48 keeps RC.MAX_ATTEMPTS
TWP_ARM_KEYS = {"arm", "repeats", "note", "max_turns"}
RC_TOKEN_CAP = 6
TWP_FIELDS = ["attempt_id", "episode_id", "item_episode_id", "arm", "arm_repeat", "status", "terminal_reason",
              "final_stop_reason", "final_text_empty", "num_turns", "n_tool_calls", "n_compactions",
              "compaction_pre_tokens", "latency_s", "tool_descriptions_sha256", "main_loop_input",
              "main_loop_cache_read", "main_loop_cache_write", "main_loop_output", "main_loop_total",
              "main_loop_complete", "cost_usd_sdk"]


def is_twp_item(it):
    return it.get("plan") == PLAN_TWP


def is_twp_episode(ep):
    return ep.get("contract") == TW.CONTRACT


# ----------------------------------------------------------------------------- preflight
def prepared_ifc():
    return T.at(TW.PREPARED)


def preflight(items, arms, run_dir):
    """-> (problems, TWP suite digest, prepared IFC path); earlier attempts in the run dir must bind the same digest"""
    bad = []
    if not all(is_twp_item(it) for it in items):
        bad.append("TWP items are never mixed with other items in one run (their attempts bind the TWP digest)")
    for a in arms:
        extra = sorted(k for k in a if k not in TWP_ARM_KEYS and a[k] not in (None, {}, [], ""))
        if extra:
            bad.append(f"{a['arm']}: TWP on Sonnet runs plain A0 arms only (keys {extra} not allowed)")
    mb, sha = CR.twp_manifest()
    bad += mb
    ifc = prepared_ifc()
    if not ifc.is_file():
        bad.append(f"prepared IFC missing: {ifc}")
    elif TW._file_sha(ifc) != TW.PREPARED_SHA256:
        bad.append(f"prepared IFC sha256 != {TW.PREPARED_SHA256}")
    bad += CR.bound_digest_problems(Path(run_dir) / "ledger.csv", sha)
    return bad, sha, ifc




@contextlib.contextmanager
def run_scope(ifc):
    """the TWP batch: at most TWP_MAX_ATTEMPTS attempts per episode; an infrastructure attempt of unknown cost does
    not stop the batch (it is retried)"""
    with RC.run_policy(max_attempts=TWP_MAX_ATTEMPTS, infra_unknown_cost_retries=True):
        yield


# ----------------------------------------------------------------------------- transport pieces
def tool_specs(cond, batched_rel):
    """the tool list (names, order, input schemas) with the TU Wien descriptions"""
    return [dict(spec, description=TW.TOOL_DESCRIPTIONS[spec["name"]]) for spec in PQ.tool_specs(cond, batched_rel)]


def build_server(tracer, cond):
    """claude_sdk.transport.build_server with twp.TOOL_DESCRIPTIONS (same handler, annotations, server name)"""
    tools = []
    for spec in tool_specs(cond, getattr(tracer.engine, "batched_rel", False)):
        name = spec["name"]

        async def handler(args, _name=name):
            return {"content": [{"type": "text", "text": tracer.call(_name, args)}]}

        tools.append(sdk.SdkMcpTool(name=name, description=spec["description"], input_schema=spec["input_schema"],
                                    handler=handler,
                                    annotations=sdk.ToolAnnotations(readOnlyHint=True,
                                                                    maxResultSizeChars=TS.MAX_RESULT_CHARS)))
    return sdk.create_sdk_mcp_server(name=TS.SERVER, version="1.0.0", tools=tools), tools


def descriptions_sha(tools):
    """sha256 of the [name, description] list the MCP server was built with"""
    return T.sha(json.dumps([[t.name, t.description] for t in tools], ensure_ascii=False))


def expected_descriptions_sha(cond="REL-Query", batched_rel=True):
    return T.sha(json.dumps([[s["name"], s["description"]] for s in tool_specs(cond, batched_rel)], ensure_ascii=False))


async def compaction_watch(stream, tr):
    """pass every message through; record compaction frames (SystemMessage subtype compact_boundary, or any system
    subtype naming compaction) with the number of assistant turns seen before it"""
    tr.setdefault("compactions", [])
    async for msg in stream:
        if isinstance(msg, sdk.SystemMessage) and "compact" in str(msg.subtype or "").lower():
            d = dict(msg.data or {})
            meta = d.get("compact_metadata") or d.get("compactMetadata") or {}
            tr["compactions"].append(dict(subtype=msg.subtype, trigger=meta.get("trigger"),
                                          pre_tokens=meta.get("pre_tokens", meta.get("preTokens")),
                                          after_turn=len(tr.get("turns") or []), at=time.time(),
                                          data={k: v for k, v in d.items() if k not in ("session_id", "uuid")}))
        yield msg


def n_compactions(tr):
    """compact_boundary frames of the episode (set after drive(): drive may stop reading the stream early)"""
    return sum(c["subtype"] == "compact_boundary" for c in tr.get("compactions") or [])


def twp_rows(run_dir, ep, att, tr, t0):
    from bimforesight.agent.claude_sdk import stages as SS
    ax = SS.token_axes(tr)
    CR.csv_append(Path(run_dir) / "twp_episodes.csv", TWP_FIELDS, [dict(
        attempt_id=att.attempt_id, episode_id=ep["episode_id"], item_episode_id=ep["item_episode_id"], arm=ep["arm"],
        arm_repeat=ep["arm_repeat"], status=tr.get("status"), terminal_reason=tr.get("terminal_reason"),
        final_stop_reason=tr.get("final_stop_reason"), final_text_empty=not (tr.get("final_text") or "").strip(),
        num_turns=tr.get("num_turns"), n_tool_calls=len(tr.get("tool_calls") or []),
        n_compactions=tr.get("n_compactions"),
        compaction_pre_tokens=" ".join(str(c.get("pre_tokens")) for c in tr.get("compactions") or []),
        latency_s=round(time.time() - t0, 2), tool_descriptions_sha256=tr.get("tool_descriptions_sha256"),
        cost_usd_sdk=tr.get("cost_usd"), **{k: ax[k] for k in ("main_loop_input", "main_loop_cache_read",
                                                                 "main_loop_cache_write", "main_loop_output",
                                                                 "main_loop_total", "main_loop_complete")})])



PROMPT_TOO_LONG = re.compile(r"prompt is too long", re.I)


def context_exhausted(tr):
    """TWP only: an episode that ended because the context was exhausted is a final, unscoreable outcome (ITT: a miss
    of every truth flip; no FP on a control), as Qwen's context_exhausted, never an infrastructure failure to retry.
    Called AFTER the quota check (claude_sdk.runs.run_episode: a quota signal holds the episode first, from the original
      - the last stop reason is model_context_window_exceeded, or
      - the error carries NO numeric HTTP status and its text says "Prompt is too long" (claude_sdk.transport.classify makes
        such a terminal api_error infra).
    An error with a numeric status is never relabelled: 429 / 408 / 5xx stay quota or infra (retried), any other
    status stays a final error, whatever context language its text has. A success truncated by
    model_context_window_exceeded stays `truncated` (already final). MR48 traces never come here.
    -> True when relabelled"""
    if tr.get("status") != "error":
        return False
    if str(tr.get("api_error_status") or "").strip().isdigit():
        return False
    txt = " ".join(str(x) for x in [tr.get("final_text"), tr.get("exception"), *(tr.get("result_errors") or [])]
                   if x)
    stop = tr.get("final_stop_reason") or tr.get("stop_reason")
    by = "stop_reason" if stop == "model_context_window_exceeded" else         "prompt_too_long_no_status" if PROMPT_TOO_LONG.search(txt) else None
    if by is None:
        return False
    tr.update(status="context_exhausted", context_exhausted_by=by, status_before_relabel="error",
              infra_before_relabel=RC.is_infra(dict(tr, status="error")), exception_infra=False,
              terminal_reason=tr.get("terminal_reason") or "context_exhausted")
    return True


# ----------------------------------------------------------------------------- attempt accounting (cap and report)
USAGE_KEYS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")
ATTEMPT_FIELDS = ["attempt_id", "episode_id", "attempt_no", "kind", "status", "tokens", "tokens_basis",
                  "result_tokens", "turn_tokens", "cost_usd", "cost_known"]


def _usage_sum(u):
    if not isinstance(u, dict) or not any(isinstance(u.get(k), (int, float)) for k in USAGE_KEYS):
        return None
    return sum(int(u.get(k) or 0) for k in USAGE_KEYS)


def attempt_tokens(tr):
    """-> dict(tokens, tokens_basis, result_tokens, turn_tokens, cost_usd, cost_known) of ONE attempt (final, infra or
    quota-held): the main-loop total of its result (ResultMessage.usage) when there is one; otherwise, or when the
    observed foreground turns report more, the sum of the turns' own usage as a lower bound
    (tokens_basis "turns_lower_bound"); no usage anywhere -> tokens None, basis "unknown" (never 0). Cost: the
    CLI-reported USD or unknown (None), never 0. The one accounting rule behind --token-cap and the report."""
    res = _usage_sum(tr.get("usage_total"))
    turns = [_usage_sum(t.get("usage")) for t in tr.get("turns") or []]
    turn = sum(x for x in turns if x is not None) if any(x is not None for x in turns) else None
    if res is not None and res > 0 and (turn is None or res >= turn):
        tok, basis = res, "result"
    elif turn is not None and turn > 0:
        tok, basis = turn, "turns_lower_bound"
    elif res is not None:
        tok, basis = res, "result"
    else:
        tok, basis = None, "unknown"
    cost = RC.valid_cost(tr.get("cost_usd"))
    return dict(tokens=tok, tokens_basis=basis, result_tokens=res, turn_tokens=turn, cost_usd=cost,
                cost_known=cost is not None)


def account(run_dir, ep, att, tr, kind):
    """one twp_attempts.csv row per attempt (kind final / infra / quota_held), written under agent.loop.IO_LOCK"""
    with RC.IO_LOCK:
        CR.csv_append(Path(run_dir) / "twp_attempts.csv", ATTEMPT_FIELDS, [dict(
            attempt_id=att.attempt_id, episode_id=ep["episode_id"], attempt_no=att.no, kind=kind,
            status=tr.get("status"), **attempt_tokens(tr))])


def attempt_rows(run_dir):
    """twp_attempts.csv, read under IO_LOCK (no writer can replace the file while it is open: Windows)"""
    with RC.IO_LOCK:
        return read_rows(Path(run_dir) / "twp_attempts.csv")


def spent(rows):
    """-> dict(tokens = known + lower bounds, n_attempts, n_lower_bound, n_unknown_tokens)"""
    tok = [r for r in rows if r["tokens"] not in ("", None)]
    return dict(tokens=sum(int(float(r["tokens"])) for r in tok), n_attempts=len(rows),
                n_lower_bound=sum(r["tokens_basis"] == "turns_lower_bound" for r in rows),
                n_unknown_tokens=len(rows) - len(tok))


def spent_tokens(run_dir):
    return spent(attempt_rows(run_dir))["tokens"]


class TokenCap:
    """an ADMISSION threshold: once the main-loop tokens of every attempt so far (twp_attempts.csv: final, infra and
    quota-held; lower bounds where no total was reported) reach the cap, no further episode is admitted. Up to
    `concurrency` (2) attempts already in flight still finish, so the final total can exceed the cap by them."""

    def __init__(self, run_dir, cap):
        self.run_dir, self.cap, self.hit, self.spent = Path(run_dir), cap, False, None

    def check(self):
        if self.cap is None:
            return None
        self.spent = spent_tokens(self.run_dir)
        if self.spent >= self.cap:
            self.hit = True
            return f"token cap: main-loop tokens {self.spent:,} >= {self.cap:,} (admission threshold)"
        return None

def score_check(run_dir, eps):
    """before claude_sdk.runs.score scores a TWP run: the files on disk must give the digest every attempt bound"""
    bad, sha = CR.twp_manifest()
    led = RC.ledger_rows(Path(run_dir) / "ledger.csv")
    used = sorted({r.get("manifest_sha256") or "" for r in led if is_twp_episode(eps[r["episode_id"]])})
    if bad or used != [sha]:
        raise SystemExit(f"TWP score refused: input problems {bad[:3]}; the run bound {used}, the files on disk "
                         f"give {sha}")


def read_rows(p):
    p = Path(p)
    if not p.exists():
        return []
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
