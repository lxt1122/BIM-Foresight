"""One full-state call through the `claude` command-line client in print mode, with infrastructure-only retries.

Command (one fresh subprocess per call, no tools, no session persistence):
  claude -p --model sonnet --effort high --tools "" --safe-mode --strict-mcp-config --no-session-persistence
         --output-format json --system-prompt <SYSTEM_PROMPT>
  * no budget cap; timeout 900 s; serial, in plan order;
  * retries only for infrastructure errors (timeout, client crash or non-JSON stdout, API 408/409/425/429/5xx/529,
    overload, connection errors), at most 3 attempts; a malformed reply or any other error is final;
  * a call whose attempts all fail on infrastructure errors gets no record, so a rerun resumes it; two such calls in a
    row abort the batch (exit status 2);
  * every attempt records latency_s, input_tokens_total (= input + cache creation + cache read), output_tokens,
    thinking_tokens, cost_usd and the resolved model ids.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODEL, EFFORT, TIMEOUT_S, MAX_ATTEMPTS, MAX_CONSECUTIVE_INFRA = "sonnet", "high", 900, 3, 2
INFRA_STOP = "infrastructure error"
INFRA_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
INFRA_RE = re.compile(r"overloaded|rate.?limit|too many requests|internal server error|service unavailable|"
                      r"bad gateway|gateway time|ECONNRESET|ECONNREFUSED|ETIMEDOUT|socket hang up|network error|"
                      r"connection (?:error|reset|refused)|api error: 5\d\d|api error: 429|fetch failed", re.I)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_cmd(exe, system_prompt, model=MODEL, effort=EFFORT):
    return [exe, "-p", "--model", model, "--effort", effort, "--tools", "", "--safe-mode", "--strict-mcp-config",
            "--no-session-persistence", "--output-format", "json", "--system-prompt", system_prompt]


def classify(out, exc=None):
    """-> 'ok' | 'infra' (retry) | 'final_error' (never retried)"""
    if exc is not None:
        return "infra" if isinstance(exc, (subprocess.TimeoutExpired, OSError)) else "final_error"
    if out.get("subtype") == "nonjson_stdout":
        return "infra"
    if out.get("is_error"):
        status = out.get("api_error_status")
        try:
            status = int(status) if status is not None else None
        except (TypeError, ValueError):
            status = None
        text = f"{out.get('result', '')} {out.get('subtype', '')} {out.get('error', '')}"
        return "infra" if status in INFRA_STATUS or INFRA_RE.search(text) else "final_error"
    return "ok" if out.get("result") is not None else "final_error"


def usage_fields(out):
    u = out.get("usage") or {}
    it = int(u.get("input_tokens") or 0)
    cc = int(u.get("cache_creation_input_tokens") or 0)
    cr = int(u.get("cache_read_input_tokens") or 0)
    det = u.get("output_tokens_details") or {}
    th = det.get("thinking_tokens", det.get("reasoning_tokens"))
    return dict(input_tokens=it, cache_creation_input_tokens=cc, cache_read_input_tokens=cr,
                input_tokens_total=it + cc + cr, output_tokens=int(u.get("output_tokens") or 0),
                thinking_tokens=int(th) if th is not None else None)


def cli_once(prompt, system_prompt, cwd=None):
    exe = shutil.which("claude.cmd") or shutil.which("claude")
    if exe is None:
        raise OSError("claude client not found on PATH")
    t0 = time.time()
    p = subprocess.run(build_cmd(exe, system_prompt), input=prompt, capture_output=True, text=True, encoding="utf-8",
                       timeout=TIMEOUT_S, cwd=cwd)
    try:
        out = json.loads(p.stdout)
    except json.JSONDecodeError:
        out = {"is_error": True, "subtype": "nonjson_stdout", "result": p.stdout[-2000:], "stderr": p.stderr[-2000:],
               "returncode": p.returncode}
    return out, round(time.time() - t0, 2)


def run_call(call, system_prompt, out_dir, once=cli_once, sleep=time.sleep):
    """-> the call record; an existing record is returned unchanged (skipped=True). An infrastructure-exhausted call
    gets no record (an audit copy goes to <out_dir>/infra_failed/)."""
    rec_path = Path(out_dir) / f"{call['call_id']}.json"
    if rec_path.exists():
        return dict(json.loads(rec_path.read_text(encoding="utf-8")), skipped=True)
    attempts, final, stop = [], None, ""
    for k in range(1, MAX_ATTEMPTS + 1):
        exc = None
        try:
            out, lat = once(call["prompt"], system_prompt)
        except Exception as ex:  # noqa: BLE001  (classified: only timeouts and OS errors are infrastructure)
            exc, out, lat = ex, {"is_error": True, "subtype": type(ex).__name__, "result": str(ex)[-2000:]}, None
        kind = classify(out, exc)
        attempts.append(dict(attempt=k, outcome=kind, latency_s=lat,
                             cost_usd=round(float(out.get("total_cost_usd") or 0.0), 6),
                             models=" ".join((out.get("modelUsage") or {}).keys()),
                             is_error=bool(out.get("is_error")), subtype=out.get("subtype", ""),
                             api_error_status=out.get("api_error_status", ""), **usage_fields(out)))
        if kind == "ok":
            final = out.get("result")
            break
        if kind == "final_error":
            stop = "non-infrastructure error: not retried"
            break
        stop = INFRA_STOP
        if k < MAX_ATTEMPTS:
            sleep(10 * k)
    rec = dict(call_id=call["call_id"], prompt_sha256=sha(call["prompt"]), system_prompt_sha256=sha(system_prompt),
               model_requested=MODEL, effort=EFFORT, attempts=attempts, response=final, n_attempts=len(attempts),
               stop_reason=stop if final is None else "", infra_exhausted=final is None and stop == INFRA_STOP)
    path = rec_path if not rec["infra_exhausted"] else \
        Path(out_dir) / "infra_failed" / f"{call['call_id']}.{datetime.now().strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(f"{call['call_id']:24s} attempts={len(attempts)} ok={final is not None} "
          f"cost={sum(a['cost_usd'] for a in attempts):.4f} lat={sum(a['latency_s'] or 0 for a in attempts):.1f}s",
          flush=True)
    return rec


def run_batch(calls, system_prompt, out_dir, once=cli_once, sleep=time.sleep):
    consecutive = 0
    for c in calls:
        rec = run_call(c, system_prompt, out_dir, once=once, sleep=sleep)
        if rec.get("skipped"):
            continue
        consecutive = consecutive + 1 if rec["infra_exhausted"] else 0
        if consecutive >= MAX_CONSECUTIVE_INFRA:
            print(f"aborted after {consecutive} consecutive infrastructure-exhausted calls (last {c['call_id']}); "
                  "rerun the same command to resume", file=sys.stderr, flush=True)
            return 2
    return 0
