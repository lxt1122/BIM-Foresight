"""Episode runner infrastructure shared by the Qwen (vLLM) and Sonnet (Claude Agent SDK) runners.

  * materialize(): an episode's bank record, baseline IFC, alias map, prompts and query engine, every input checked
    against the sha256 the schedule binds;
  * TracingEngine (agent/tools.py): every tool call passes the tool schema and the hard result cap and is recorded;
  * a JSON journal per run directory: every attempt gets a durable attempt_id and is admitted before dispatch; an
    infrastructure failure (HTTP 408 / 429 / 5xx, transport error, failed health check: is_infra) is archived under
    traces/infra_failed/ and the episode re-runs, at most MAX_ATTEMPTS attempts in all (plus one granted attempt
    after `resolve --retry`); every other outcome is final; a second infrastructure failure in a row stops the batch
    (circuit breaker);
  * traces live in traces/<runner>/<episode_id>.json and are never overwritten.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from bimforesight import common as T
from bimforesight.agent import tools as P
from bimforesight.agent import prompts as PQ
from bimforesight.benchmark import determinability as PR
from bimforesight.kernel import truth as tv
from bimforesight.agent.tools import TracingEngine, attribute_turns  # noqa: F401

RUNS = T.ROOT / "runs"                     # default run directory; set per run with run_dir_paths()
LEDGER = RUNS / "ledger.csv"
TRACES = RUNS / "traces"
STATE_DIR = RUNS / "run_state"
LEDGER_FIELDS = ["time", "runner", "episode_id", "attempt", "attempt_id", "edit", "cond", "repeat",
                 "model_requested", "models", "provider", "status", "terminal_reason", "stop_reason", "infra",
                 "billing", "num_turns", "n_tool_calls", "input_tokens", "cache_creation_input_tokens",
                 "cache_read_input_tokens", "input_tokens_total", "output_tokens", "thinking_tokens", "reserved_usd",
                 "cost_usd", "cost_missing", "latency_s", "git_head", "manifest_sha256"]
# Agent SDK built-in tools that must never be reachable in a Sonnet episode (belt and braces: `tools=[]` already
# removes the whole built-in set; this list is also passed as disallowed_tools and enforced by a PreToolUse hook).
BUILTIN_TOOLS = ["Agent", "Task", "Bash", "BashOutput", "KillShell", "KillBash", "Read", "Write", "Edit", "MultiEdit",
                 "NotebookEdit", "NotebookRead", "Glob", "Grep", "LS", "WebFetch", "WebSearch", "TodoWrite",
                 "TodoRead", "ExitPlanMode", "EnterPlanMode", "Skill", "SlashCommand", "ToolSearch", "Monitor",
                 "PowerShell", "ListMcpResourcesTool", "ReadMcpResourceTool", "AskUserQuestion", "SendMessage",
                 "TaskStop", "CronCreate", "CronDelete", "CronList", "EnterWorktree", "ExitWorktree",
                 "ScheduleWakeup", "RemoteTrigger", "PushNotification", "Artifact"]
INFRA_HTTP = tuple(sorted({408, 429} | set(range(500, 600))))   # 408, 429 and every 5xx
MAX_ATTEMPTS = 2          # an infrastructure-failed episode may be re-run ONCE; every other outcome is final
# scope -> its runners and lock (one journal per scope and run directory)
SCOPES = {"sonnet": dict(runners=("T-sonnet",), lock="usd"),
          "qwen": dict(runners=("T-qwen",), lock="usd"),
          "cluster": dict(runners=("Q-cluster",), lock="cluster"),
          "sonnet_iv": dict(runners=("T-sonnet",), lock="sonnet_iv")}
BUDGET_FLOOR_USD = 0.50   # an attempt with a USD guard is not started with less than this left

IO_LOCK = threading.RLock()     # run_batch concurrency > 1: journal, ledger and run_state writes one at a time


def _locked(f):
    def g(*a, **k):
        with IO_LOCK:
            return f(*a, **k)
    return g


def valid_cost(x):
    """a reported cost -> float if finite and >= 0, else None (an invalid cost is an UNKNOWN cost)"""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


class RunRefused(SystemExit):
    pass


# ----------------------------------------------------------------------------- atomic files
def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_dump(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1, default=str))


def _rel(p):
    ""
    try:
        return T.rel(p)
    except ValueError:
        return str(Path(p).resolve())


def git_head():
    try:
        p = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=str(T.ROOT), timeout=30)
        d = subprocess.run(["git", "status", "--porcelain", "--", "."], capture_output=True, text=True,
                           cwd=str(T.ROOT), timeout=60)
        return p.stdout.strip() or None, bool(d.stdout.strip())
    except Exception:  # noqa: BLE001
        return None, None


def env_info():
    out = dict(python=platform.python_version(), platform=platform.platform(), host=socket.gethostname())
    for mod in ("ifcopenshell", "claude_agent_sdk"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", None) or getattr(__import__(mod), "version", None)
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


# ----------------------------------------------------------------------------- episode inputs
ALIAS_PREFIX = {"IfcWall": "W", "IfcDoor": "D", "IfcWindow": "G", "IfcSpace": "S"}


def alias_problems(alias_file, ifc_path, scene):
    """non-empty, bijective, type-valid and equal to the full-state renderer.make_aliases(<IFC bytes>, scene)"""
    tab = T.load(T.at(alias_file))
    bad = []
    if not tab:
        return ["alias table is empty"]
    guids = [v.get("guid") for v in tab.values()]
    if len(set(guids)) != len(guids) or None in guids:
        bad.append("alias table is not bijective (duplicate or missing guid)")
    f = tv.open_copy(ifc_path)
    cls = {e.GlobalId: e.is_a() for c in P.PROCEDURAL_CLASSES for e in f.by_type(c)}
    for a, v in tab.items():
        c = cls.get(v.get("guid"))
        if c is None:
            bad.append(f"{a}: guid not a queryable element of the scene")
        elif v.get("ifc_class") != c or not a.startswith(ALIAS_PREFIX[c]) or not a[1:].isdigit():
            bad.append(f"{a}: alias / class mismatch ({v.get('ifc_class')} vs {c})")
    if set(guids) != set(cls):
        bad.append("alias table does not cover exactly the walls, doors, windows and spaces")
    want = PR.make_aliases(f, scene)
    if {v["guid"]: a for a, v in tab.items()} != want:
        bad.append("alias table differs from the full-state renderer.make_aliases(<IFC>, scene)")
    return bad[:5]


def materialize(ep):
    """-> dict(rec, aliases, engine, tracer, system_prompt, user_prompt); every input re-checked"""
    if ep.get("contract") == "tuwien_probe":            # TU Wien probe: the prepared real IFC
        from bimforesight.benchmark.twp import build as TW
        return TW.materialize_twp(ep, ep.get("prepared_ifc") or T.at(TW.PREPARED))
    rec = T.load(T.at(ep["bank_record"]))
    base = T.at(ep["baseline"])
    if T.sha_file(base) != ep["baseline_sha256"] or rec["baseline_sha256"] != ep["baseline_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: baseline sha256 mismatch")
    if rec["alias_file"] != ep["alias_file"] or rec["id"] != ep["edit"] or rec["scene"] != ep["scene"]:
        raise RuntimeError(f"{ep['episode_id']}: bank record does not match the scheduled episode")
    user = T.at(ep["prompt"]).read_text(encoding="utf-8")
    if T.sha(user) != ep["prompt_sha256"] or rec["prompts"][ep["cond"]]["sha256"] != ep["prompt_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: prompt sha256 mismatch")
    if T.sha(PQ.SYSTEM_PROMPT) != ep["system_prompt_sha256"]:
        raise RuntimeError(f"{ep['episode_id']}: system prompt sha256 mismatch")
    bad = alias_problems(ep["alias_file"], base, ep["scene"])
    if bad:
        raise RuntimeError(f"{ep['episode_id']}: alias map invalid: {bad}")
    aliases = T.load_aliases(ep["alias_file"])
    engine = P.QueryEngine(base, ep["cond"], aliases=aliases, kind="procedural")
    engine.batched_rel = bool(ep.get("batched_rel"))                # Probe H: get_related_elements(element_ids)
    if engine.kind != "procedural" or P.tool_names(ep["cond"]) != ep["tools"]:
        raise RuntimeError(f"{ep['episode_id']}: engine mode / tool set mismatch")
    return dict(rec=rec, aliases=aliases, engine=engine, tracer=TracingEngine(engine), system_prompt=PQ.SYSTEM_PROMPT,
                user_prompt=user)


# ----------------------------------------------------------------------------- traces and ledger
def trace_path(ep, runner=None):
    return TRACES / (runner or ep["runner"]) / f"{ep['episode_id']}.json"


def infra_dir(runner):
    return TRACES / "infra_failed" / runner


def is_infra(trace):
    """infrastructure failure (API 408/429/5xx, transport error, failed health check) - never a model error,
    never max_turns / budget_abort / truncation"""
    if trace.get("status") != "error":
        return False
    s = str(trace.get("api_error_status") or "")
    return (s.isdigit() and int(s) in INFRA_HTTP) or bool(trace.get("exception_infra"))


def write_trace(ep, trace, att):
    """-> True if this is the episode's final trace; infra failures are archived under traces/infra_failed/"""
    runner = trace["runner"]
    p = trace_path(ep, runner)
    if p.exists():
        raise RuntimeError(f"trace exists (never overwritten): {p}")
    if is_infra(trace):
        q = infra_dir(runner) / f"{ep['episode_id']}.{att.attempt_id}.json"
        if q.exists():
            raise RuntimeError(f"infra archive exists: {q}")
        atomic_dump(q, trace)
        return False
    atomic_dump(p, trace)
    return True


def ledger_rows(path=None):
    p = Path(path or LEDGER)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@_locked
def ledger_append(row, path=None):
    """atomic append (the whole file is rewritten through a temp file + rename)"""
    p = Path(path or LEDGER)
    rows = ledger_rows(p)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEDGER_FIELDS, restval="", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in LEDGER_FIELDS})
    w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
    atomic_write_text(p, buf.getvalue())


def ledger_total():
    return round(sum(float(r.get("cost_usd") or 0) for r in ledger_rows()), 6)


def base_trace(ep, runner, model, provider=None, attempt=1):
    return dict(episode_id=ep["episode_id"], runner=runner, edit=ep["edit"], cond=ep["cond"], repeat=ep["repeat"],
                scene=ep["scene"], attempt=attempt, model_requested=model, provider_requested=provider,
                max_turns=ep["max_turns"], started=datetime.now().isoformat(timespec="seconds"),
                prompt_sha256=ep["prompt_sha256"], system_prompt_sha256=ep["system_prompt_sha256"], tools=ep["tools"],
                turns=[], tool_calls=[], final_text=None, status=None, terminal_reason=None, stop_reason=None,
                models=[], provider=None, cost_usd=None, cost_missing=False, billing=None, usage_total={},
                thinking_tokens=None)


# ----------------------------------------------------------------------------- lock + journal
class Lock:
    """O_CREAT | O_EXCL lock file; a stale lock (crashed process) must be removed by hand after checking that no
    runner is alive - it is never broken automatically"""

    def __init__(self, scope):
        self.path = STATE_DIR / f"{scope}.lock"

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                who = self.path.read_text(encoding="utf-8")
            except OSError:
                who = "?"
            raise RunRefused(f"lock {self.path} is held ({who.strip()}); if no runner is alive, delete it by hand")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(pid=os.getpid(), host=socket.gethostname(),
                                     time=datetime.now().isoformat(timespec="seconds"))))
        return self

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        return False


class Journal:
    """persisted batch state for one scope (atomic JSON). Attempt states: admitted -> dispatched -> finalized."""

    def __init__(self, scope, cap_usd=None):
        self.scope, self.path = scope, STATE_DIR / f"{scope}_state.json"
        if self.path.exists():
            self.d = T.load(self.path)
        else:
            self.d = dict(scope=scope, cap_usd=cap_usd, attempts=[], stop=None, stop_history=[])

    @_locked
    def save(self):
        atomic_dump(self.path, self.d)

    # --- queries
    def attempts(self, runner=None, episode_id=None):
        return [a for a in self.d["attempts"] if (runner is None or a["runner"] == runner)
                and (episode_id is None or a["episode_id"] == episode_id)]

    def get(self, attempt_id):
        return next((a for a in self.d["attempts"] if a["attempt_id"] == attempt_id), None)

    def unresolved(self):
        return [a for a in self.d["attempts"] if a["state"] != "finalized"]

    def unknown_cost(self):
        return [a for a in self.d["attempts"] if a["state"] == "finalized" and a["billing"] == "unknown"
                and not a.get("resolution")]

    def known_spent(self):
        return round(sum(a["cost_usd"] or 0.0 for a in self.d["attempts"] if a["state"] == "finalized"), 6)

    # --- transitions (each one mutates and saves under IO_LOCK)
    @_locked
    def admit(self, ep, runner, attempt_no, reserved_usd, manifest_sha, head):
        a = dict(attempt_id=uuid.uuid4().hex, runner=runner, episode_id=ep["episode_id"], attempt_no=attempt_no,
                 state="admitted", admitted_at=datetime.now().isoformat(timespec="seconds"),
                 reserved_usd=reserved_usd, requests=[], billing="pending", cost_usd=None, status=None, infra=None,
                 final=None, trace=None, manifest_sha256=manifest_sha, git_head=head[0], git_dirty=head[1],
                 env=env_info(), resolution=None)
        self.d["attempts"].append(a)
        self.save()
        return a

    @_locked
    def before_request(self, a, turn, reserved_usd):
        a["state"] = "dispatched"
        a["requests"].append(dict(turn=turn, reserved_usd=reserved_usd, at=datetime.now().isoformat(timespec="seconds"),
                                  billing="pending", cost_usd=None))
        self.save()

    @_locked
    def after_request(self, a, cost_usd, billing, exceeded=False):
        r = a["requests"][-1]
        r.update(cost_usd=cost_usd, billing=billing)
        if exceeded:                                  # persisted with the settlement: survives a crash before the trace
            r["reservation_exceeded"] = True
        self.save()

    @_locked
    def finalize(self, a, trace, final, path):
        a.update(state="finalized", finalized_at=datetime.now().isoformat(timespec="seconds"),
                 status=trace["status"], infra=is_infra(trace), final=final, trace=_rel(path) if path else None,
                 billing=trace["billing"], cost_usd=trace["cost_usd"],
                 reservation_exceeded=bool(trace.get("reservation_exceeded")))
        self.save()

    @_locked
    def set_stop(self, kind, detail, attempt_id=None):
        self.d["stop"] = dict(kind=kind, detail=detail, attempt_id=attempt_id,
                              at=datetime.now().isoformat(timespec="seconds"))
        self.save()


def attempt_billing(requests):
    """per-attempt billing certainty from its dispatched requests"""
    if not requests:
        return "zero"
    if any(r["billing"] in ("unknown", "pending") for r in requests):
        return "unknown"
    if all(r["billing"] == "zero" for r in requests):
        return "zero"
    return "known"


class Attempt:
    """the handle a runner gets for one admitted attempt: reservations and settlement go through the journal.
    cap_usd None = no cap (T-sonnet: API-equivalent USD is recorded, never capped)."""

    def __init__(self, journal, rec, cap_usd, usd):
        self.journal, self.rec, self.cap, self.usd = journal, rec, cap_usd, usd
        self.attempt_id, self.no = rec["attempt_id"], rec["attempt_no"]
        self.cap_hit, self.exceeded = None, None

    def spent_in_attempt(self):
        return round(sum(r["cost_usd"] or 0.0 for r in self.rec["requests"]), 6)

    def remaining(self):
        if not self.usd or self.cap is None:
            return math.inf
        return round(self.cap - self.journal.known_spent() - self.spent_in_attempt(), 6)

    def reserve(self, turn, reserved_usd):
        """-> True if the request may be dispatched (persisted BEFORE dispatch); False = the cap would be crossed"""
        if reserved_usd is not None and reserved_usd > self.remaining():
            self.cap_hit = (f"remaining ${self.remaining():.4f} < reservation ${reserved_usd:.4f} for the next "
                            f"request (cap ${self.cap:.2f})")
            return False
        self.journal.before_request(self.rec, turn, reserved_usd)
        return True

    def settle(self, cost_usd, billing):
        """book the outcome of the last dispatched request; every charged outcome is compared with its reservation"""
        r = self.rec["requests"][-1]
        res = r.get("reserved_usd")
        over = bool(self.usd and cost_usd is not None and res is not None and cost_usd > res + 1e-9)
        if over and self.exceeded is None:
            self.exceeded = dict(turn=r["turn"], reserved_usd=res, cost_usd=cost_usd)
        self.journal.after_request(self.rec, cost_usd, billing, exceeded=over)

    def billing(self):
        return attempt_billing(self.rec["requests"])


def canonicalize(tr, transport, adapter_file, provider=None, revision=None, declared_precision=None):
    """Probe H episode contract (scoring.score.TRACE_CONTRACT): provenance and 4-way token usage from the adapter's own
    fields. Anthropic and OpenAI-style counts both include thinking in output; an OpenAI-compatible usage block has
    no cache split, so cache_read is None (unknown) there."""
    u = tr.get("usage_total") or {}
    if "prompt_tokens" in u or "completion_tokens" in u:
        use = dict(new_input=u.get("prompt_tokens"), cache_read=None, output=u.get("completion_tokens"),
                   thinking=u.get("reasoning_tokens"))
    else:
        new = [u.get(k) for k in ("input_tokens", "cache_creation_input_tokens")]
        use = dict(new_input=sum(new) if all(isinstance(x, int) for x in new) else None,
                   cache_read=u.get("cache_read_input_tokens"), output=u.get("output_tokens"),
                   thinking=tr.get("thinking_tokens"))
    tr["usage"] = dict(use, thinking_in_output=True)
    turns = tr.get("turns") or []
    tr["provenance"] = dict(
        transport=transport, served_models=tr.get("foreground_models") or sorted({t.get("model") or "" for t in turns}),
        provider=provider if provider is not None else sorted({t.get("provider") or "" for t in turns}),
        revision=revision, declared_precision=declared_precision,
        adapter=dict(module=Path(adapter_file).name, sha256=T.sha_file(adapter_file)))


def finish_cost(tr, att):
    """trace cost from the journal: known / zero -> the summed cost; unknown -> None and cost_missing (never $0)"""
    tr["attempt_id"] = att.attempt_id
    tr["reserved_usd"] = round(sum(r["reserved_usd"] or 0 for r in att.rec["requests"]), 6)
    if att.exceeded:
        tr.update(reservation_exceeded=True, reservation_detail=att.exceeded)
    if not att.usd:
        tr["billing"], tr["cost_usd"], tr["cost_missing"] = "not_usd", None, False
        return
    b = att.billing()
    tr["billing"] = b
    if b == "unknown":
        tr["cost_usd"], tr["cost_missing"] = None, True
    else:
        tr["cost_usd"], tr["cost_missing"] = att.spent_in_attempt(), False


# ----------------------------------------------------------------------------- reconcile
def reconcile(journal, runners, ledger=None):
    """-> list of problems (empty = consistent). Traces, infra archives and ledger rows are joined to the journal by
    attempt_id: unresolved dispatches, files / rows without a finalized attempt, finalized attempts without their
    file or ledger row, and per-attempt cost disagreement are all problems."""
    bad = []
    for a in journal.unresolved():
        bad.append(f"unresolved dispatch: attempt {a['attempt_id']} ({a['runner']} {a['episode_id']} #{a['attempt_no']}, "
                   f"state {a['state']}, admitted {a['admitted_at']}) was never finalized -> record it: scripts/run_agent.py qwen|sonnet resolve")
    fin = {a["attempt_id"]: a for a in journal.d["attempts"] if a["state"] == "finalized" and a["runner"] in runners}
    for runner in runners:
        for p in sorted((TRACES / runner).glob("*.json")) if (TRACES / runner).exists() else []:
            tr = T.load(p)
            a = fin.get(tr.get("attempt_id"))
            if not a or not a["final"] or a["episode_id"] != p.stem or a["runner"] != runner:
                bad.append(f"trace {_rel(p)} has no matching finalized final attempt")
            elif any(tr.get(k) not in (None, v) for k, v in (("runner", runner), ("episode_id", p.stem),
                                                              ("status", a["status"]))):
                bad.append(f"trace {_rel(p)}: runner / episode / status disagree with the journal")
        d = infra_dir(runner)
        for p in sorted(d.glob("*.json")) if d.exists() else []:
            a = fin.get(T.load(p).get("attempt_id"))
            if not a or a["final"] or a["runner"] != runner or not p.name.endswith(f".{a['attempt_id']}.json"):
                bad.append(f"infra archive {_rel(p)} has no matching finalized infra attempt")
    for a in fin.values():
        if a.get("trace") and not T.at(a["trace"]).exists():
            bad.append(f"attempt {a['attempt_id']}: file {a['trace']} is missing")
    rows = [r for r in ledger_rows(ledger) if r.get("runner") in runners]
    by_id = {}
    for r in rows:
        if r.get("attempt_id") in by_id:
            bad.append(f"ledger has duplicate rows for attempt {r.get('attempt_id')}")
        by_id[r.get("attempt_id")] = r
    for i in sorted(set(by_id) - set(fin)):
        bad.append(f"ledger row for attempt {i} has no finalized journal attempt")
    for i, a in fin.items():
        r = by_id.get(i)
        if r is None:
            bad.append(f"attempt {i}: no ledger row")
            continue
        if (r.get("runner"), r.get("episode_id")) != (a["runner"], a["episode_id"]) or \
                r.get("status") not in ("", None, a["status"]):
            bad.append(f"attempt {i}: ledger runner / episode / status disagree with the journal")
        lc = None if r.get("cost_usd") in ("", None) else float(r["cost_usd"])   # blank = missing, never $0
        if lc is not None and not (math.isfinite(lc) and lc >= 0):
            bad.append(f"attempt {i}: ledger cost {r['cost_usd']} is not a finite non-negative amount")
        elif (lc is None) != (a["cost_usd"] is None) or (lc is not None and abs(lc - a["cost_usd"]) > 1e-6):
            bad.append(f"attempt {i}: ledger cost {r.get('cost_usd')} != journal cost {a['cost_usd']}")
    return bad


def request_overrun(a):
    """-> (kind, detail) from the attempt's durable request records, or None: a request whose settled charge exceeds
    its reservation, or a settled attempt whose charge could not be attributed to one request (several requests were
    unresolved, so their reservations cannot be checked). Unreserved requests (T-sonnet) are never compared."""
    reqs = a.get("requests") or []
    for r in reqs:
        res, cost = r.get("reserved_usd"), r.get("cost_usd")
        if r.get("reservation_exceeded") or (res is not None and cost is not None and cost > res + 1e-9):
            return "reservation_exceeded", f"{a['episode_id']} turn {r['turn']}: charge ${cost} > reservation ${res}"
    open_ = [r for r in reqs if r["billing"] in ("unknown", "pending")]
    if a.get("resolution") and open_:
        return "cost_unknown", (f"{a['episode_id']}: settlement ${a['cost_usd']} spans {len(open_)} unresolved "
                                f"requests; their reservations cannot be checked")
    return None


INFRA_UNKNOWN_COST_RETRIES = False   # run_policy(): an infra attempt of unknown cost does not stop the batch


@contextlib.contextmanager
def run_policy(max_attempts=2, infra_unknown_cost_retries=False):
    """attempts per episode for one batch (Qwen 2 + one granted attempt, Sonnet 2, Sonnet on TWP 4) and whether an
    infrastructure attempt of unknown cost (a transport failure that reported no usage) may be retried"""
    global MAX_ATTEMPTS, INFRA_UNKNOWN_COST_RETRIES
    old = (MAX_ATTEMPTS, INFRA_UNKNOWN_COST_RETRIES)
    MAX_ATTEMPTS, INFRA_UNKNOWN_COST_RETRIES = max_attempts, infra_unknown_cost_retries
    try:
        yield
    finally:
        MAX_ATTEMPTS, INFRA_UNKNOWN_COST_RETRIES = old


def mandatory_stop(journal, usd):
    """-> (kind, detail, attempt_id) re-derived from the finalized journal and its durable request records, or None.
    A crash between settlement, finalize() and set_stop() therefore never lets the next episode dispatch.
    Circuit breaker: an episode with MAX_ATTEMPTS infrastructure attempts (plus one per grant written by
    `resolve --retry`) and no final attempt stops the batch."""
    atts = journal.d["attempts"]
    if INFRA_UNKNOWN_COST_RETRIES:
        atts = [dict(a, billing="unknown_infra") if a.get("state") == "finalized" and a.get("infra") and
                a.get("billing") == "unknown" and not a.get("final") else a for a in atts]
    fin = [a for a in atts if a["state"] == "finalized"]
    for a in fin:
        if a["status"] == "budget_abort":
            return "budget_abort", f"{a['episode_id']} ended with budget_abort", a["attempt_id"]
        ov = request_overrun(a) if usd else None
        if ov:
            return ov[0], ov[1], a["attempt_id"]
        if a.get("reservation_exceeded"):
            return "reservation_exceeded", f"{a['episode_id']}: a charge exceeded its reservation", a["attempt_id"]
        if usd and a["billing"] == "unknown" and not a.get("resolution"):
            return "cost_unknown", f"attempt {a['attempt_id']} has an unknown cost", a["attempt_id"]
    by, granted = {}, {g["episode_id"] for g in journal.d.get("grants", [])}
    for a in fin:
        by.setdefault((a["runner"], a["episode_id"]), []).append(a)
    for (_, eid), xs in sorted(by.items()):
        if not any(x["final"] for x in xs) and sum(1 for x in xs if x["infra"]) >= MAX_ATTEMPTS + (eid in granted):
            return "circuit_breaker", f"{eid} failed on infrastructure in every attempt", xs[-1]["attempt_id"]
    return None


# ----------------------------------------------------------------------------- the batch loop
def run_batch(plan, episodes, run_attempt, scope, usd=True, cap_usd=None, admission_reserve=None, manifest_sha=None,
              log=print, concurrency=1, may_start=None):
    """shared batch loop under the scope's lock. run_attempt(ep, att) -> trace dict with keys status, final.
    admission_reserve(ep) -> USD reserved for the first dispatch of the attempt (capped scopes only).
    concurrency: episodes in flight at once, admitted in seq order (1 = the serial loop); journal, ledger and
    run_state writes go through IO_LOCK; after a stop or an exception no further episode is admitted.
    may_start() -> reason or None: once it gives a reason (e.g. the session is ending) no further episode is admitted.
    Returns 0 when every episode has a final trace, 2 when the arm is stopped (persisted in its journal), 3 when
    may_start held episodes back (resume them in the next session)."""
    sc = SCOPES[scope]
    runners = list(sc["runners"])
    if any(e["runner"] not in runners for e in episodes):
        raise RunRefused(f"scope {scope} runs only {runners}")
    if concurrency > 1 and usd and cap_usd is not None:
        raise RunRefused("a USD-capped arm runs serially (its reservations are checked one request at a time)")
    head = git_head()
    with Lock(sc["lock"]):
        J = Journal(scope, cap_usd)
        bad = reconcile(J, runners)
        if bad:
            raise RunRefused("reconcile failed: " + " | ".join(bad[:6]))
        if not J.d.get("stop"):
            m = mandatory_stop(J, usd)
            if m:
                J.set_stop(*m)
        if J.d.get("stop"):
            s = J.d["stop"]
            log(f"STOPPED ({s['kind']} at {s['at']}): {s['detail']}")
            return 2
        held, halt, gate = [], threading.Event(), threading.Lock()

        def admit(ep):
            """the one admission gate (first attempts in seq order, infra retries too) -> (rec, att), None when the
            episode is final, False when nothing may start: stopped, crashed, or held (latched for this session)"""
            with gate:
                with IO_LOCK:
                    if halt.is_set() or J.d.get("stop") or held:
                        return False
                    prev = J.attempts(ep["runner"], ep["episode_id"])
                    if any(a["final"] for a in prev):
                        return None
                why = may_start() if may_start else None
                with IO_LOCK:                            # re-checked right before the admission is recorded
                    if why or halt.is_set() or J.d.get("stop"):
                        held.extend([ep["episode_id"]] if why else [])
                        return False
                    attempt_no = len(prev) + 1
                    reserved = None
                    if usd and cap_usd is not None:
                        left = round(cap_usd - J.known_spent(), 6)
                        reserved = admission_reserve(ep) if admission_reserve else 0.0
                        need = max(BUDGET_FLOOR_USD, reserved)
                        if left < need:
                            J.set_stop("budget_cap", f"before {ep['episode_id']} attempt {attempt_no}: remaining "
                                                     f"${left:.4f} < ${need:.4f} (floor ${BUDGET_FLOOR_USD:.2f}, "
                                                     f"reservation ${reserved:.2f}, local cap ${cap_usd:.2f})")
                            log(f"STOP before {ep['episode_id']} attempt {attempt_no}: {J.d['stop']['detail']}")
                            return False
                    rec = J.admit(ep, ep["runner"], attempt_no, reserved, manifest_sha, head)
            att = Attempt(J, rec, cap_usd, usd)
            att.concurrency = concurrency
            return rec, att

        def run(ep, nxt):
            """the admitted attempt, then any infra retry the gate admits, until the episode is final or stops"""
            while nxt:
                rec, att = nxt
                try:
                    tr = run_attempt(ep, att)
                except BaseException:
                    halt.set()                           # in-flight episodes finish; nothing new is admitted
                    raise
                path = trace_path(ep, tr["runner"]) if tr["final"] else \
                    infra_dir(tr["runner"]) / f"{ep['episode_id']}.{att.attempt_id}.json"
                with IO_LOCK:                            # finalize + mandatory stop published atomically: no admission
                    J.finalize(rec, tr, tr["final"], path)   # can see the finalized attempt without its stop
                    m = mandatory_stop(J, usd)            # same rule as on start (budget_abort, overrun, unknown,
                    new_stop = bool(m) and not J.d.get("stop")    # exhausted infrastructure)
                    if new_stop:
                        J.set_stop(*m)
                log(f"{ep['episode_id']:42s} {tr['status']:14s} attempt={rec['attempt_no']} turns={tr.get('num_turns')} "
                    f"cost={tr.get('cost_usd')} billing={tr.get('billing')}")
                if new_stop:
                    log(f"STOP after {ep['episode_id']}: {m[0]} ({m[1]})")
                nxt = None if m or tr["final"] else admit(ep)

        def task(ep, nxt):
            try:
                run(ep, nxt)
            finally:
                slots.release()
        slots, futs = threading.Semaphore(concurrency), []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for ep in sorted(episodes, key=lambda e: e["seq"]):     # admission in order, in this thread
                slots.acquire()
                nxt = admit(ep)
                if nxt is False:
                    break
                if nxt is None:
                    slots.release()
                    continue
                if concurrency == 1:
                    task(ep, nxt)                        # the serial loop: no worker thread
                else:
                    futs.append(pool.submit(task, ep, nxt))
            for f in futs:
                f.result()                               # re-raises a worker's exception after the drain
        if J.d.get("stop"):
            return 2
        if held:
            log(f"PAUSED: {len(held)} episodes not started ({may_start()}); resume them in the next session")
        return 3 if held else 0


def finalize_attempt(ep, tr, att, plan, ledger_row):
    """write the trace (or infra archive) and the ledger row atomically, in that order; the journal entry is
    finalized by run_batch afterwards (a crash in between leaves an unresolved dispatch, never a silent gap)"""
    if ep.get("contract"):                            # Probe H: episodes in flight at once (run_batch concurrency)
        tr["concurrency"] = getattr(att, "concurrency", 1)
    tr["final"] = write_trace(ep, tr, att)
    row = dict(ledger_row, attempt=att.no, attempt_id=att.attempt_id, billing=tr["billing"],
               reserved_usd=tr.get("reserved_usd"), cost_usd=tr["cost_usd"], cost_missing=tr["cost_missing"],
               git_head=att.rec.get("git_head"), manifest_sha256=att.rec.get("manifest_sha256"))
    ledger_append(row)
    return tr


def _rewrite_ledger(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=LEDGER_FIELDS, restval="", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in LEDGER_FIELDS})
    atomic_write_text(LEDGER, buf.getvalue())


@contextlib.contextmanager
def scope_paths(scope):
    """LEDGER / TRACES of the scope for standalone tools (every scope uses the current run directory)"""
    yield


@contextlib.contextmanager
def run_dir_paths(d):
    """journal, lock, ledger and traces of one run directory (a shard or an arm)"""
    global LEDGER, TRACES, STATE_DIR
    old = (LEDGER, TRACES, STATE_DIR)
    d = Path(d)
    LEDGER, TRACES, STATE_DIR = d / "ledger.csv", d / "traces", d / "run_state"
    try:
        yield
    finally:
        LEDGER, TRACES, STATE_DIR = old


def resolve(scope, attempt_id, cost_usd=None, note="", from_trace=False, retry=None, usd=True, log=print):
    """finalize an unresolved dispatch or settle an unknown cost, in the scope's own journal, ledger and trace dir.
    Billing settlement and retry classification are separate: an attempt without a trace needs an explicit
    retry=True (an infrastructure interruption: the one retry is allowed) or retry=False (final, no retry).
    usd=False (runs without USD accounting): no cost is settled, the attempt's billing is not_usd."""
    cost_usd = valid_cost(cost_usd) if cost_usd is not None else None
    with Lock(SCOPES[scope]["lock"]), scope_paths(scope):
        J = Journal(scope)
        a = J.get(attempt_id)
        if a is None:
            raise RunRefused(f"no attempt {attempt_id} in {J.path}")
        tr, path = None, None                         # a published trace / infra archive decides first (H3-1)
        cands = [q for q in [trace_path(dict(episode_id=a["episode_id"]), a["runner"]),
                             infra_dir(a["runner"]) / f"{a['episode_id']}.{attempt_id}.json"] if q.exists()]
        cands = [q for q in cands if T.load(q).get("attempt_id") == attempt_id]
        if from_trace and not cands:
            raise RunRefused("no trace with this attempt_id: pass --cost and --note instead")
        if cands:
            path, tr = cands[0], T.load(cands[0])
        not_usd = not usd or (tr or {}).get("billing") == "not_usd"
        if tr is not None and not not_usd and (from_trace or cost_usd is None):
            if valid_cost(tr.get("cost_usd")) is None:
                raise RunRefused("the trace's cost is unknown: pass --cost (from the provider dashboard) and --note")
            cost_usd = valid_cost(tr["cost_usd"])
        cost_usd = None if not_usd else cost_usd
        if cost_usd is None and not not_usd:
            raise RunRefused("--cost (a finite, non-negative amount) is required")
        # a provider settlement is attributed to the one open request and compared with that request's reservation;
        # with several open requests it cannot be attributed and request_overrun keeps the arm stopped
        open_ = [r for r in a["requests"] if r["billing"] in ("unknown", "pending")]
        known = sum(r["cost_usd"] or 0.0 for r in a["requests"] if r["billing"] not in ("unknown", "pending"))
        if not not_usd and cost_usd < known - 1e-9:
            raise RunRefused(f"--cost {cost_usd} is below the attempt's known charges ${known:.6f}; use the total of "
                             f"the provider's per-request charges")
        if len(open_) == 1 and not not_usd:
            c = round(cost_usd - known, 6)
            res = open_[0]["reserved_usd"]
            open_[0].update(cost_usd=c, billing="resolved")
            if res is not None and c > res + 1e-9:
                open_[0]["reservation_exceeded"] = True
        if a["state"] != "finalized":
            if tr is None and retry is None:
                raise RunRefused("no trace for this attempt: pass --retry (infrastructure interruption, the one retry "
                                 "is allowed) or --final (no retry)")
            infra = is_infra(tr) if tr else bool(retry)
            a.update(state="finalized", finalized_at=datetime.now().isoformat(timespec="seconds"),
                     status=(tr or {}).get("status", "interrupted"), infra=infra,
                     final=(not infra) if tr else (not retry), trace=_rel(path) if path else None,
                     reservation_exceeded=bool((tr or {}).get("reservation_exceeded")))
        rows = ledger_rows()
        row = next((r for r in rows if r.get("attempt_id") == attempt_id), None)
        if row is None:
            rows.append(dict(time=datetime.now().isoformat(timespec="seconds"), runner=a["runner"],
                             episode_id=a["episode_id"], attempt=a["attempt_no"], attempt_id=attempt_id))
            row = rows[-1]
        row.update(status=a["status"], infra=a["infra"], billing="not_usd" if not_usd else "resolved",
                   cost_usd=cost_usd, cost_missing=False, git_head=a.get("git_head"),
                   manifest_sha256=a.get("manifest_sha256"))
        _rewrite_ledger(rows)
        a.update(cost_usd=cost_usd, billing="not_usd" if not_usd else "known",
                 resolution=dict(cost_usd=cost_usd, note=note or ("from trace" if from_trace else ""),
                                 at=datetime.now().isoformat(timespec="seconds")))
        st = J.d.get("stop")
        ov = None if not_usd else request_overrun(a)
        if ov and (not st or st["kind"] == "cost_unknown"):   # settlement is no evidence the charge fit its reservation
            if st:
                J.d["stop_history"].append(dict(st, cleared_at=datetime.now().isoformat(timespec="seconds"),
                                                cleared_by=f"resolve {attempt_id}: {ov[0]}"))
            J.d["stop"] = dict(kind=ov[0], detail=ov[1], attempt_id=attempt_id,
                               at=datetime.now().isoformat(timespec="seconds"))
        elif not ov and st and st["kind"] == "cost_unknown" and not J.unknown_cost():
            J.d["stop_history"].append(dict(st, cleared_at=datetime.now().isoformat(timespec="seconds"),
                                            cleared_by=f"resolve {attempt_id}"))
            J.d["stop"] = None
        J.save()
        log(f"resolved {attempt_id} ({a['status']}, trace {a.get('trace')}): cost {cost_usd} USD; stop now "
            f"{J.d.get('stop')}. Check the job and server logs before relaunching.")
        return 0

