"""I2 compile draws through a vLLM server."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.agent import qwen_vllm as CV
from bimforesight.conditions import rule_map as I2

T, RQ = CV.T, CV.RQ
ROLE = "compile"
COMPILER = "qwen"                                         # conditions.rule_map.compiler_identity: the served Qwen name


def compile_request(server, messages, max_tokens=None):
    """the compile request: no tools, the configured sampling and max_tokens (TWP: its own), thinking on"""
    return dict(model=server.served, messages=CV.VF.wire_messages(messages),
                max_tokens=max_tokens or server.cfg["runner"]["max_tokens"],
                chat_template_kwargs={"enable_thinking": True}, **server.model["sampling"])


def outcome(resp, served):
    """    finish_reason "error" is infrastructure when its code is (as the runner); a reply from another model than the
    served one is kept as the model-side outcome served_model_mismatch (never : conditions.rule_map checks the identity)"""
    bad = RQ.response_problem(resp)
    usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
    model = resp.get("model") if isinstance(resp.get("model"), str) else None
    base = dict(usage=usage, response_model=model, served_models=[model] if model else [])
    if bad:
        return dict(base, status="malformed_response", failure=bad, content=None)
    ch = resp["choices"][0]
    msg, fin = ch["message"], ch.get("finish_reason")
    base.update(finish_reason=fin, content=msg.get("content"), reasoning=msg.get("reasoning"))
    if fin == "error":
        code = (ch.get("error") or {}).get("code") if isinstance(ch.get("error"), dict) else None
        return dict(base, status="error", failure="finish_reason_error", api_error_status=code,
                    infra=RQ._infra_code(code))
    if model != served:
        return dict(base, status="served_model_mismatch")
    return dict(base, status="completed" if fin == "stop" else ("truncated" if fin == "length" else f"finish:{fin}"))


def one(server, messages, n, out_dir, job, deadline=None, max_tokens=None):
    p = Path(out_dir) / f"compile_{n}.json"
    if p.exists():                                        # kept, never re-requested or overwritten
        return T.load(p)
    req = compile_request(server, messages, max_tokens)
    t0 = time.time()
    rec = dict(compiler=COMPILER, model=server.served, model_key=server.model_key, compile_no=n,
               started=datetime.now().isoformat(timespec="seconds"), messages=messages,
               messages_sha256=T.sha(json.dumps(messages, sort_keys=True)),
               request={k: v for k, v in req.items() if k != "messages"}, served=server.served_record(), job=job)
    timeout = server.cfg["runner"]["request_timeout_s"]
    if deadline is not None:                              # end before Slurm kills the job
        timeout = min(timeout, deadline - time.time() - 60)
    if timeout <= 0:                                      # no time left: never dispatched, asked again next job
        rec.update(status="error", failure="deadline", infra=True, content=None, usage={}, served_models=[])
    else:
        try:
            rec.update(outcome(server.send(req, timeout, role=ROLE), server.served))
        except RQ.CallFailed as ex:
            rec.update(status="error", failure=ex.kind, infra=ex.infra, error=str(ex)[-2000:], content=None,
                       served_models=[],
                       usage=((ex.resp or {}).get("usage") if isinstance(ex.resp, dict) else None) or {})
    rec["latency_s"] = round(time.time() - t0, 2)
    rec["tokens"] = I2.tokens_of_openai_usage(rec.get("usage"))
    if rec.get("infra"):                                  # not the model's compile: asked again by the next job
        T.dump(Path(out_dir) / "failed" / f"compile_{n}.{int(t0)}.json", rec)
    else:
        T.dump(p, rec)
    return rec


def target_messages(target):
    """-> (messages, max_tokens): MR48 (conditions.rule_map.compile_input, the configured max_tokens) or TWP"""
    if target == "twp":
        from bimforesight.conditions import rule_map_twp as twp_i2
        return twp_i2.compile_messages(), twp_i2.MAX_TOKENS
    return I2.compile_input(), None


def run(cfg, model_key, base_url, out_dir, n=3, api_key=None, job=None, deadline=None, log=print, target="mr48"):
    """-> rc: 0 when every compile_<n>.json exists (the tables are validated later, locally), 1 when a request failed on
    infrastructure (re-submit: only the missing ones are asked), 4 when the server check fails"""
    server = CV.Server(cfg, model_key, base_url, api_key, job or {})
    h = server.health()
    if not h["ok"]:
        log(f"server check failed: {h}")
        return 4
    messages, max_tokens = target_messages(target)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=n) as ex:
        recs = list(ex.map(lambda k: one(server, messages, k, out_dir, job or {}, deadline, max_tokens), range(1, n + 1)))
    tot = I2.sum_tokens([r["tokens"] for r in recs if not r.get("infra")])
    T.dump(Path(out_dir) / "compile_summary.json", dict(
        model=server.served, target=target, n=n, statuses=[r["status"] for r in recs], retained_draw_tokens=tot,
        failed_attempts=I2.failed_attempts(out_dir),
        latency_s=[r["latency_s"] for r in recs], messages_sha256=recs[0]["messages_sha256"], job=job,
        note="compile tokens are logged separately from the episodes (not amortised in Figure 4)"))
    log(f"compiles: {[r['status'] for r in recs]} tokens {tot}")
    return 0 if all(not r.get("infra") for r in recs) else 1


def main(argv):
    ap = argparse.ArgumentParser()
    for k in ("--config", "--model", "--base-url", "--out-dir", "--job-id", "--node"):
        ap.add_argument(k)
    ap.add_argument("--deadline-epoch", type=float)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--target", choices=("mr48", "twp"), default="mr48")
    a = ap.parse_args(argv)
    cfg = CV.load_config(a.config or T.ROOT / "scripts" / "slurm" / "vllm_config.json")
    rc = run(cfg, a.model, a.base_url, a.out_dir, a.n, os.environ.get("VLLM_API_KEY"),
             dict(job_id=a.job_id, node=a.node), a.deadline_epoch, target=a.target)
    print(f"i2 compile finished rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
