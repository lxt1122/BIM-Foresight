"""OpenAI-compatible chat-completions wire helpers: tool specs, request posting, response checks,
tool-argument parsing and repair, reasoning-turn flags, and an in-process mock server for offline tests."""
from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import re
import socket
import ssl
import threading
import urllib.error
import urllib.request

from bimforesight.agent import loop as RC
from bimforesight.agent import prompts as PQ
ENDPOINT = "http://127.0.0.1:8000/v1/chat/completions"   # default; runners pass their server's URL
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
TIMEOUT_S = 600
MAX_MODEL_LEN = 262144
MOCK_KEY = "mock-session-key-" + "0" * 32
NEG_FRACTION = re.compile(r"([:\[,]\s*)00\.(\d)")


def _norm(s):
    return "".join(ch for ch in str(s or "").lower() if ch.isalnum())


def served_provider_matches(served, pinned):
    """the served provider label equals the provider part of the pinned tag (case and punctuation ignored)"""
    base = _norm(str(pinned or "").split("/")[0])
    return bool(base) and _norm(served) == base


def openai_tools(cond, batched_rel=False):
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in PQ.tool_specs(cond, batched_rel)]


class CallFailed(Exception):
    def __init__(self, kind, infra, code=None, body=None, detail="", billing="unknown", resp=None):
        super().__init__(f"{kind} {code or ''} {detail}".strip())
        self.kind, self.infra, self.code, self.body, self.detail = kind, infra, code, body, detail
        self.billing, self.resp = billing, resp


def _infra_code(code):
    try:
        return int(code) in RC.INFRA_HTTP
    except (TypeError, ValueError):
        return False


def _never_sent(ex):
    """True only for failures raised while connecting, before any request byte was written"""
    r = getattr(ex, "reason", ex)
    return isinstance(r, (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError))


def post(req, key, opener=urllib.request.urlopen, endpoint=None, timeout=None):
    """-> parsed response dict; raises CallFailed with an infra / final classification and a billing certainty.
    `endpoint` is the server's chat-completions URL."""
    data = json.dumps(req).encode("utf-8")
    headers = {}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    headers["Content-Type"] = "application/json"
    r = urllib.request.Request(endpoint or ENDPOINT, data=data, method="POST", headers=headers)
    try:
        with opener(r, timeout=timeout or TIMEOUT_S) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as ex:              # subclass of URLError: must come first
        try:
            body = ex.read().decode("utf-8", "replace")[-4000:]
        except Exception:  # noqa: BLE001
            body = None
        raise CallFailed("http_error", _infra_code(ex.code), ex.code, body, billing="unknown")
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as ex:  # OSError covers ssl
        raise CallFailed("transport", True, None, None, f"{type(ex).__name__}: {ex}"[-500:],
                         billing="zero" if _never_sent(ex) else "unknown")
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as ex:
        raise CallFailed("malformed_response", False, None, raw[-2000:].decode("utf-8", "replace"), str(ex))
    if not isinstance(obj, dict):
        raise CallFailed("malformed_response", False, None, str(obj)[-2000:], "body is not a JSON object")
    if obj.get("error"):
        err = obj["error"] if isinstance(obj["error"], dict) else {"message": obj["error"]}
        code = err.get("code")
        raise CallFailed("in_body_error", _infra_code(code), code, json.dumps(obj)[-4000:],
                         str(err.get("message"))[-500:], resp=obj)
    return obj


def _count(x):
    return x is None or (isinstance(x, int) and not isinstance(x, bool) and x >= 0)


def response_problem(resp):
    """-> None if the response has the chat-completions shape with valid nested fields and numeric usage, else a
    short reason (status malformed_response). Checked BEFORE any field is converted."""
    ch = resp.get("choices")
    if not isinstance(ch, list) or not ch:
        return "no choices"
    if not isinstance(ch[0], dict) or not isinstance(ch[0].get("message"), dict):
        return "choices[0] is not an object with a message"
    msg = ch[0]["message"]
    if msg.get("role") != "assistant":
        return f"message.role is {msg.get('role')!r}, not 'assistant'"
    if ch[0].get("finish_reason") is not None and not isinstance(ch[0].get("finish_reason"), str):
        return "finish_reason is not a string"
    for k in ("content", "reasoning"):
        if msg.get(k) is not None and not isinstance(msg.get(k), str):
            return f"message.{k} is not a string"
    calls = msg.get("tool_calls")
    if calls is not None:
        if not isinstance(calls, list) or any(not isinstance(c, dict) for c in calls):
            return "tool_calls is not a list of objects"
        for c in calls:
            fn = c.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                return "tool_calls[].function.name is not a string"
            if fn.get("arguments") is not None and not isinstance(fn.get("arguments"), (str, dict)):
                return "tool_calls[].function.arguments is not a string"
            if not isinstance(c.get("id"), str) or not c["id"]:
                return "tool_calls[].id is not a non-empty string"
        if len({c["id"] for c in calls}) != len(calls):
            return "tool_calls[].id is not unique"
    u = resp.get("usage")
    if u is not None:
        if not isinstance(u, dict):
            return "usage is not an object"
        det = u.get("completion_tokens_details")
        if det is not None and not isinstance(det, dict):
            return "usage.completion_tokens_details is not an object"
        for k, v in (("prompt_tokens", u.get("prompt_tokens")), ("completion_tokens", u.get("completion_tokens")),
                     ("reasoning_tokens", u.get("reasoning_tokens")),
                     ("completion_tokens_details.reasoning_tokens", (det or {}).get("reasoning_tokens"))):
            if not _count(v):
                return f"usage.{k} is not a non-negative integer"
    return None


def parse_tool_args(raw):
    """-> (args dict, error or None). No arguments (None, "" or whitespace) = {} (the engine then reports any missing
    required field as a structured tool error)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError):             # JSONDecodeError, an integer beyond the digit limit, depth
        return None, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return None, f"arguments must be a JSON object, got {type(args).__name__}"
    return args, None


def turn_flags(turn_rec, pinned, reasoning_enabled=True, check_provider=True, expect_model=None):
    """-> list of validity flags for one logged turn (empty = clean). check_provider=False for a self-hosted server
    (vllm-forward), whose responses carry no provider field. The scorer surfaces every flag: an episode with a flag
    is not a validated pinned-arm episode."""
    flags = []
    if check_provider and not served_provider_matches(turn_rec.get("provider"), pinned):
        flags.append("provider_mismatch")
    if reasoning_enabled and not str(turn_rec.get("reasoning") or "").strip():
        flags.append("reasoning_missing")
    if expect_model and turn_rec.get("model") != expect_model:
        flags.append("model_mismatch")
    return flags


def wire_messages(msgs):
    """runner message list (T-qwen keys) -> vLLM wire messages"""
    out = []
    for m in msgs:
        if m.get("role") == "assistant":
            w = {k: m[k] for k in ("role", "content", "tool_calls") if k in m}
            if m.get("reasoning") is not None:
                w["reasoning_content"] = m["reasoning"]
            out.append(w)
        else:
            out.append(dict(m))
    return out


def normalize_response(resp):
    """vLLM qwen3 reasoning parser -> `reasoning_content` (newer builds may also send `reasoning`): log it as T-qwen
    does, under message.reasoning"""
    for ch in resp.get("choices") or []:
        msg = ch.get("message") if isinstance(ch, dict) else None
        if isinstance(msg, dict) and not msg.get("reasoning") and msg.get("reasoning_content"):
            msg["reasoning"] = msg["reasoning_content"]
    return resp


def loopback_problem(base_url):
    u = urllib.parse.urlparse(base_url)
    if u.scheme != "http" or u.hostname not in ("127.0.0.1", "localhost", "::1"):
        return f"base URL {base_url!r} is not a loopback http URL "
    if not u.path.rstrip("/").endswith("/v1"):
        return f"base URL {base_url!r} must end with /v1"
    return None


def http_get_json(url, key=None, timeout=20):
    h = {"Authorization": f"Bearer {key}"} if key else {}
    with urllib.request.urlopen(urllib.request.Request(url, method="GET", headers=h), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class _Mock(http.server.BaseHTTPRequestHandler):
    """a local OpenAI-compatible stand-in for vLLM: scripted responses, every request recorded, key required"""
    script, requests, served, mml, key = [], [], "", MAX_MODEL_LEN, MOCK_KEY

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _authed(self):
        return self.headers.get("Authorization") == f"Bearer {type(self).key}"

    def do_GET(self):  # noqa: N802
        if self.path == "/version":
            self._send(200, {"version": "0.34.0"})
        elif not self._authed():
            self._send(401, {"error": "unauthorized"})
        elif self.path == "/v1/models":
            self._send(200, {"object": "list", "data": [{"id": type(self).served, "max_model_len": type(self).mml}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        type(self).requests.append(dict(body=body, auth=self.headers.get("Authorization"),
                                        header_order=[k.lower() for k in self.headers.keys()]))
        if not self._authed():
            self._send(401, {"error": "unauthorized"})
            return
        s = type(self).script
        out = s(body) if callable(s) else s.pop(0)                 # a callable script answers from the request
        if isinstance(out, tuple):                                 # (HTTP status, body): an error answer
            return self._send(*out)
        if isinstance(out, bytes):                                 # a server-sent event stream
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            return self.wfile.write(out)
        self._send(200, out)


@contextlib.contextmanager
def mock_server(served, script, key=MOCK_KEY):
    _Mock.script, _Mock.requests, _Mock.served, _Mock.key = script if callable(script) else list(script), [], served, key
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1", _Mock.requests
    finally:
        srv.shutdown()
        srv.server_close()


def _vllm_resp(served, content=None, calls=None, finish="stop", rfield="reasoning_content", reasoning="thinking..."):
    msg = {"role": "assistant", "content": content, rfield: reasoning}
    if calls:
        msg["tool_calls"] = calls
    return {"id": "chatcmpl-x", "object": "chat.completion", "model": served,
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            "choices": [{"index": 0, "finish_reason": finish, "message": msg}]}


def repair_args(args):
    """-> (arguments, repaired): only a string that fails json.loads and parses once each 00.d token is -0.d"""
    try:
        json.loads(args)
        return args, False
    except (TypeError, ValueError):
        fixed = NEG_FRACTION.sub(r"\1-0.\2", args) if isinstance(args, str) else args
        try:
            json.loads(fixed)
            return fixed, fixed != args
        except (TypeError, ValueError):
            return args, False
