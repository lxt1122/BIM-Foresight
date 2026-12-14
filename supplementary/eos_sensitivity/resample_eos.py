"""EOS diagnostic Part 2: resample the failing turns with and without speculative decoding.

  prep (CPU):      python supplementary/eos_sensitivity/resample_eos.py prep <contexts.json> <tokens.json> <inputs.json>
  generate (GPU):  python supplementary/eos_sensitivity/resample_eos.py generate <F8MTP|F8> <inputs.json> <raw.json> <model>
  summarize (CPU): python supplementary/eos_sensitivity/resample_eos.py summarize [<raw F8MTP.json> <raw F8.json>]
                   [--out FILE] [--check]

From each of the 23 failing contexts that passed the Part 1 self-checks, N = 4 replies are generated from the turn
input (the request's prompt ids, never a partial reply) under two configs that differ only in speculative decoding:
F8MTP (as served: kv_cache_dtype fp8, MTP with 3 speculative tokens) and F8 (kv_cache_dtype fp8, no speculative
decoding). Same weights, max_model_len 262,144, sampling (temperature 0.6, top_p 0.95, top_k 20) and the family
max_tokens (65,536 MR48 / 98,304 TWP). Per reply: finish_reason, vLLM stop_reason (None when the tokenizer's EOS token
stopped it, the token id for another stop token such as 248044), the last generated token id, the number of tokens,
whether </think> (248069) was produced and whether the content after it is empty. Premature EOS = finish stop, no
</think>, empty content.

The stored generations are part2_raw_fp8_mtp.json and part2_raw_fp8.json (the defaults of summarize); --check
compares the summary with the shipped part2_summary.json. Paper numbers: 3/92 premature cuts with MTP on vs 1/92
with MTP off (Fisher exact p = 0.62).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import same_numbers  # noqa: E402

THINK_END = 248069
EOS = (248046, 248044)
CONFIGS = dict(F8MTP=dict(kv_cache_dtype="fp8", speculative_config={"method": "mtp", "num_speculative_tokens": 3}),
               F8=dict(kv_cache_dtype="fp8"))
N = 4
RAW = (HERE / "part2_raw_fp8_mtp.json", HERE / "part2_raw_fp8.json")


def prep(ctx_path, tok_path, out):
    C = json.loads(Path(ctx_path).read_text(encoding="utf-8"))["contexts"]
    tok = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    items = [dict(id=c["id"], family=c["family"], run=c["run"], role=c["role"], max_tokens=c["max_tokens_sent"],
                  prompt_ids=tok[c["id"]]["prompt_ids"]) for c in C if c["kind"] == "fail" and tok[c["id"]]["ok"]]
    Path(out).write_text(json.dumps(dict(n=len(items), items=items)) + "\n", encoding="utf-8")
    print(len(items), "failing contexts")


def generate(cfg, inp, out, model):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    items = json.loads(Path(inp).read_text(encoding="utf-8"))["items"]
    llm = LLM(model=model, max_model_len=262144, gpu_memory_utilization=0.9, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, **CONFIGS[cfg])
    t0 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=i["prompt_ids"]) for i in items],
                        [SamplingParams(n=N, temperature=0.6, top_p=0.95, top_k=20, max_tokens=i["max_tokens"])
                         for i in items])
    secs = round(time.time() - t0)
    res = []
    for i, o in zip(items, outs):
        for k, g in enumerate(o.outputs):
            ids = list(g.token_ids)
            closed = THINK_END in ids
            text = g.text or ""
            content = text.split("</think>", 1)[1] if "</think>" in text else ""
            res.append(dict(context=i["id"], family=i["family"], role=i["role"], sample=k, finish_reason=g.finish_reason,
                            stop_reason=g.stop_reason, last_token=ids[-1] if ids else None, n_tokens=len(ids),
                            think_closed=closed, content_empty=not content.strip(),
                            premature_eos=g.finish_reason == "stop" and not closed and not content.strip(),
                            text_tail=text[-300:]))
    Path(out).write_text(json.dumps(dict(config=cfg, n=N, generate_seconds=secs, replies=res), indent=1) + "\n",
                         encoding="utf-8")
    print(cfg, "replies", len(res), "seconds", secs, "premature", sum(r["premature_eos"] for r in res))


def fisher_two_sided(a, b, c, d):
    """2x2 [[a, b], [c, d]]: two-sided Fisher exact p (sum of tables as or less probable than the observed)"""
    n1, n2, k = a + b, c + d, a + c
    tot = math.comb(n1 + n2, k)
    p = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / tot  # noqa: E731
    obs = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= obs * (1 + 1e-9)))


def summarize(raw_mtp=RAW[0], raw_nomtp=RAW[1]):
    R = {}
    for p in (raw_mtp, raw_nomtp):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        R[d["config"]] = d
    res = dict(configs={}, tests={})
    for cfg, d in R.items():
        reps = d["replies"]
        row = dict(generate_seconds=d["generate_seconds"])
        for fam in ("all", "MR48", "TWP"):
            r = [x for x in reps if fam in ("all", x["family"])]
            pre = [x for x in r if x["premature_eos"]]
            row[fam] = dict(n=len(r), premature=len(pre), rate=round(len(pre) / len(r), 3) if r else None,
                            length=sum(x["finish_reason"] == "length" for x in r),
                            stop_with_answer=sum(x["finish_reason"] == "stop" and x["think_closed"] for x in r),
                            contexts_with_premature=len({x["context"] for x in pre}),
                            premature_stop_reasons=sorted({str(x["stop_reason"]) for x in pre}),
                            premature_last_tokens=sorted({x["last_token"] for x in pre}, key=str),
                            mean_tokens=round(sum(x["n_tokens"] for x in r) / len(r)) if r else None)
        res["configs"][cfg] = row
    for fam in ("all", "MR48", "TWP"):
        a, c = res["configs"]["F8MTP"][fam], res["configs"]["F8"][fam]
        res["tests"][fam] = dict(
            table=[[a["premature"], a["n"] - a["premature"]], [c["premature"], c["n"] - c["premature"]]],
            fisher_two_sided_p=fisher_two_sided(a["premature"], a["n"] - a["premature"],
                                                c["premature"], c["n"] - c["premature"]))
    return res


def summarize_main(argv):
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    paths = [a for a in argv if not a.startswith("--") and a != out] or list(RAW)
    res = summarize(*paths)
    if out:
        Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    a, b = res["configs"]["F8MTP"]["all"], res["configs"]["F8"]["all"]
    print(f"premature cuts: MTP on {a['premature']}/{a['n']}, MTP off {b['premature']}/{b['n']}; "
          f"Fisher p = {res['tests']['all']['fisher_two_sided_p']:.2f}")
    if "--check" in argv:
        return 1 if same_numbers.check(res, HERE / "part2_summary.json") else 0
    return 0


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "summarize":
        sys.exit(summarize_main(args))
    sys.exit({"prep": prep, "generate": generate}[cmd](*args))
