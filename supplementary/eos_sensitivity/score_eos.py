"""EOS diagnostic, Part 1 on the GPU node. Diagnosis only; nothing scored changes.

  tokenize: against the running run-config server, POST /tokenize with each context's request (messages, tools,
            add_generation_prompt, enable_thinking: the serving render) -> prompt ids; the reply's reasoning text ->
            reply ids. Self-checks: len(prompt) = usage.prompt_tokens; len(reply) = completion_tokens - 1 (failing:
            the EOS) or = the logged reasoning_tokens (controls). A context that fails a check is not scored.
  score <F8|BF>: offline vLLM engine with the run's settings (same weights, max_model_len, MTP as served) except the KV
            cache: F8 = kv_cache_dtype fp8 (default scales), BF = auto (BF16). For each checked context: the prompt
            = request + reply ids, max_tokens 1, temperature 0, logprobs 20 (the cut position, the next token) and
            (prompt_logprob_token_ids) and is not read; under top_k 20 an EOS outside the top 20 cannot be sampled.
            Sampled-EOS probability at a position: the top 20 raw logprobs, temperature 0.6 (p^(1/0.6), renormalised
            over the kept top_k 20), top_p 0.95 (the smallest prefix reaching 0.95), the EOS mass inside it (0 when
            EOS is outside). Per context: cut (raw EOS logprob or its censoring bound, sampled P, the top-1 token),
            along the reply (max, p99.9, count > 1e-3 / > 1e-2, the summed hazard = the expected EOS draws).

  python supplementary/eos_sensitivity/score_eos.py tokenize <contexts.json> <out tokens.json> <base_url> <model>
  python supplementary/eos_sensitivity/score_eos.py render <contexts.json> <out tokens.json> <model dir>   # CPU: the checkpoint template via
        transformers (the server's /tokenize did not render the earlier turns' reasoning_content: every prompt was
        shorter than usage.prompt_tokens; the chat endpoint renders it, preserve_thinking defaults to true)
  python supplementary/eos_sensitivity/score_eos.py score <F8|BF> <contexts.json> <tokens.json> <out.json> <model path>"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path



def post(url, body):
    import urllib.request
    import os
    r = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                               headers={"Content-Type": "application/json",
                                        "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', '')}"})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.loads(f.read())


def tokenize(ctx_path, out, base, model):
    C = json.loads(Path(ctx_path).read_text(encoding="utf-8"))
    res = {}
    for c in C["contexts"]:
        p = post(base + "/tokenize", dict(model=model, messages=c["messages"], tools=c["tools"],
                                          add_generation_prompt=True, chat_template_kwargs={"enable_thinking": True}))
        ids = p["tokens"]
        r = post(base + "/tokenize", dict(model=model, prompt=c["reasoning"], add_special_tokens=False))["tokens"]
        want = c["completion_tokens"] - 1 if c["kind"] == "fail" else c["reasoning_tokens"]
        checks = dict(prompt_len_ok=len(ids) == c["prompt_tokens"], reply_len_ok=len(r) == want)
        res[c["id"]] = dict(prompt_ids=ids, reply_ids=r, n_prompt=len(ids), n_reply=len(r),
                            want_prompt=c["prompt_tokens"], want_reply=want, **checks, ok=all(checks.values()))
        print(c["id"], len(ids), c["prompt_tokens"], len(r), want, res[c["id"]]["ok"], flush=True)
    Path(out).write_text(json.dumps(res) + "\n", encoding="utf-8")


def render(ctx_path, out, model_dir):
    """the checkpoint's chat template through transformers (tool-call arguments parsed into a mapping, as vLLM does;
    reasoning_content as sent), the reply's reasoning text tokenized without special tokens; the same self-checks"""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(model_dir)
    C = json.loads(Path(ctx_path).read_text(encoding="utf-8"))
    res = {}
    for c in C["contexts"]:
        msgs = json.loads(json.dumps(c["messages"]))
        for m in msgs:
            for tc in m.get("tool_calls") or []:
                a = tc["function"]["arguments"]
                if isinstance(a, str):
                    try:
                        tc["function"]["arguments"] = json.loads(a)
                    except ValueError:
                        pass
        text = tk.apply_chat_template(msgs, tools=c["tools"], add_generation_prompt=True, enable_thinking=True,
                                      tokenize=False)
        ids = tk(text, add_special_tokens=False)["input_ids"]
        r = tk(c["reasoning"], add_special_tokens=False)["input_ids"]
        want = c["completion_tokens"] - 1 if c["kind"] == "fail" else c["reasoning_tokens"]
        checks = dict(prompt_len_ok=len(ids) == c["prompt_tokens"], reply_len_ok=len(r) == want)
        res[c["id"]] = dict(prompt_ids=ids, reply_ids=r, n_prompt=len(ids), n_reply=len(r), source="transformers",
                            want_prompt=c["prompt_tokens"], want_reply=want, **checks, ok=all(checks.values()))
        print(c["id"], len(ids), c["prompt_tokens"], len(r), want, res[c["id"]]["ok"], flush=True)
    Path(out).write_text(json.dumps(res) + "\n", encoding="utf-8")


def sampled_eos(top):
    """top: [(token_id, raw logprob)] of the top 20 -> the probability that the run's sampler draws an EOS"""
    top = sorted(top, key=lambda x: -x[1])[:TOP_K]
    m = max(lp for _, lp in top)
    w = [(t, math.exp((lp - m) / T_)) for t, lp in top]
    z = sum(x for _, x in w)
    w = [(t, x / z) for t, x in w]
    kept, cum = [], 0.0
    for t, x in w:
        kept.append((t, x))
        cum += x
        if cum >= TOP_P:
            break
    zk = sum(x for _, x in kept)
    return sum(x for t, x in kept if t in EOS) / zk


def stats(vals):
    s = sorted(vals)
    q = s[min(len(s) - 1, int(math.ceil(0.999 * len(s))) - 1)] if s else None
    return dict(n=len(s), max=max(s) if s else None, p999=q, n_gt_1e3=sum(v > 1e-3 for v in s),
                n_gt_1e2=sum(v > 1e-2 for v in s), hazard_sum=sum(s))


def score(cfg, ctx_path, tok_path, out, model):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    C = json.loads(Path(ctx_path).read_text(encoding="utf-8"))
    tok = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    llm = LLM(model=model, max_model_len=262144, gpu_memory_utilization=0.80, kv_cache_dtype="fp8" if cfg == "F8" else "auto",
              speculative_config={"method": "mtp", "num_speculative_tokens": 3}, enable_prefix_caching=False,
              max_num_batched_tokens=2048, max_logprobs=20, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, prompt_logprobs=20)
    res = {}
    for c in C["contexts"]:
        t = tok.get(c["id"])
        if not t or not t["ok"]:
            res[c["id"]] = dict(skipped="self-check failed")
            continue
        ids = t["prompt_ids"] + t["reply_ids"]
        t0 = time.time()
        o = llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)[0]
        start = len(t["prompt_ids"])
        along, raw_max = [], -1e9
        for pos in range(start, len(ids)):
            d = o.prompt_logprobs[pos]
            top = [(k, v.logprob) for k, v in d.items() if v.rank is not None and v.rank <= TOP_K]
            along.append(sampled_eos(top))
            raw_max = max([raw_max] + [v.logprob for k, v in d.items() if k in EOS and v.rank <= TOP_K])
        g = o.outputs[0]
        d = g.logprobs[0]
        top = [(k, v.logprob) for k, v in d.items() if v.rank is not None and v.rank <= TOP_K]
        eos_lp = [v.logprob for k, v in d.items() if k in EOS and v.rank <= TOP_K]
        res[c["id"]] = dict(kind=c["kind"], family=c["family"], run=c["run"], role=c["role"], n_reply=len(t["reply_ids"]),
                            cut=dict(eos_raw_logprob=max(eos_lp) if eos_lp else None,
                                     censor_bound_logprob=None if eos_lp else min(lp for _, lp in top),
                                     sampled_p_eos=sampled_eos(top), top1_token=g.token_ids[0],
                                     top1_logprob=max(lp for _, lp in top)),
                            along=stats(along), along_eos_raw_max_logprob=raw_max if raw_max > -1e9 else None,
                            seconds=round(time.time() - t0, 1))
        print(cfg, c["id"], res[c["id"]]["cut"], res[c["id"]]["along"], flush=True)
        Path(out).write_text(json.dumps(dict(config=cfg, results=res), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "tokenize":
        tokenize(*sys.argv[2:6])
    elif sys.argv[1] == "render":
        render(*sys.argv[2:5])
    else:
        score(*sys.argv[2:7])
