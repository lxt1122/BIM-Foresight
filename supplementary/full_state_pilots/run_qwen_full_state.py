"""Generate Qwen3.5-27B replies to nine three-room prompts (GPU; not needed to reproduce the summary).

  python supplementary/full_state_pilots/run_qwen_full_state.py --out DIR [--models-dir DIR]

Needs one GPU with >= 70 GB (bf16 weights; the run used an 80 GB A100), torch, transformers 5.24.1, accelerate and
huggingface_hub. Writes DIR/qwen_full_state_replies.jsonl (one line per call, the format that
score_qwen_full_state.py reads) and DIR/qwen_full_state_meta.json (environment, load and decoding decisions).

Protocol:
  * calls: the three-room step2_core calls of LD03, JD01 and RD01 under GEO, REL and BEH (data/three_room_calls.json),
    in plan order, each a fresh conversation;
  * system prompt in the chat template's system role, the prompt as the user turn, add_generation_prompt=True,
    thinking mode at the template default (enable_thinking is never passed, so the template opens `<think>`);
  * answer = generated text after the `</think>` token (thinking never closed -> no answer = interface failure);
  * max_new_tokens = 8192; a call whose 8192-token attempt ends without EOS and without a closed JSON object gets one
    retry at 16384. Every sequence is generated once with a 16384 cap: attempt 1 is its first-8192-token prefix (what
    a separate 8192 call returns), the retry is the 16384-cap result; both attempts are logged per call;
  * decoding: greedy first. If the first call in plan order (LD03_GEO) is degenerate under greedy (a trailing block
    of >= 32 characters repeated >= 11 times, or the 16384 cap hit with no closed JSON), every call is generated with
    do_sample=True, temperature=0.6, top_p=0.95, top_k=20, seed 20261112, and the greedy lines go to
    calib_<model>.jsonl only (never scored). In the reported run the sampling fallback fired;
  * the 9 calls run as one left-padded batch (out of memory -> recursive halving); latency_s = time from batch start
    to that sequence's EOS (batched latency).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata as md
import json
import os
import shutil
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALL_IDS = ("LD03_GEO", "LD03_REL", "LD03_BEH", "JD01_GEO", "JD01_REL", "JD01_BEH", "RD01_GEO", "RD01_REL", "RD01_BEH")
SEED = 20261112
MAX_NEW = 8192
RETRY_NEW = 16384
BATCH_SIZE = 9
SAMPLING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
VRAM_BF16_GB = 70.0
THINK_OPEN = "<|im_start|>assistant\n<think>\n"
LOOP_BLOCK, LOOP_REPS, LOOP_MAX_PERIOD = 32, 11, 2000
ALLOW = ["*.json", "*.safetensors", "*.jinja", "*.txt", "tokenizer*"]
MODEL = dict(key="qwen35_27b", repo="Qwen/Qwen3.5-27B", revision="81a287ca484a5e71148f5beb7f367bb5286d70f9",
             out="qwen_full_state_replies.jsonl")
META: dict = dict(protocol=dict(max_new_tokens=MAX_NEW, retry_max_new_tokens=RETRY_NEW, batch_size=BATCH_SIZE,
                                sampling_fallback=dict(SAMPLING, seed=SEED), vram_bf16_gb=VRAM_BF16_GB,
                                loop_rule=f"trailing block >= {LOOP_BLOCK} chars repeated >= {LOOP_REPS}x"),
                  errors=[])


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- pure helpers
def json_candidate_ok(text: str) -> bool:
    """same first-stage extraction as pilotkit.parse: fenced ```json {..}``` block, else the span from the first '{'
    to the last '}'; ok = a JSON object with a `changes` list."""
    import re
    if not text:
        return False
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    cand = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        obj = json.loads(cand)
    except Exception:  # noqa: BLE001
        return False
    return isinstance(obj, dict) and isinstance(obj.get("changes"), list)


def trailing_loop(text: str, block=LOOP_BLOCK, reps=LOOP_REPS, max_period=LOOP_MAX_PERIOD):
    """-> (period, repeated_chars) if the text ends in >= reps repetitions of a unit of >= block chars, else None"""
    n = len(text)
    for p in range(1, min(max_period, n // 2) + 1):
        need = reps * max(p, block)
        if need > n:
            continue
        run, i = 0, n - 1 - p
        while i >= 0 and text[i] == text[i + p]:
            run += 1
            if run + p >= need:
                return p, run + p
            i -= 1
    return None


def max_repeat(text: str, k=LOOP_BLOCK) -> int:
    """descriptive only: highest count of any k-char window (overlapping)"""
    if len(text) < k:
        return 0
    return max(Counter(text[i:i + k] for i in range(len(text) - k + 1)).values())


def split_think(tok, ids, think_end_id):
    """-> (thinking_tokens incl. </think>, think_closed, answer_text). ids exclude EOS and padding."""
    if think_end_id is not None and think_end_id in ids:
        k = ids.index(think_end_id)
        return k + 1, True, tok.decode(ids[k + 1:], skip_special_tokens=True).strip()
    text = tok.decode(ids, skip_special_tokens=True)
    if "</think>" in text:
        head, tail = text.split("</think>", 1)
        return len(tok(head + "</think>", add_special_tokens=False)["input_ids"]), True, tail.strip()
    return len(ids), False, ""


def view(tok, ids, eos_pos, cap, think_end_id):
    """what a generate(max_new_tokens=cap) call would have returned for this sequence"""
    finished = eos_pos is not None and eos_pos < cap
    sub = ids[:cap]
    th, closed, ans = split_think(tok, sub, think_end_id)
    return dict(max_new_tokens=cap, output_tokens=len(sub), finish="eos" if finished else "length",
                thinking_tokens=th, think_closed=closed, answer_tokens=len(sub) - th if closed else 0,
                json_ok=closed and json_candidate_ok(ans)), ans, sub


def outcome(tok, gen_row, eos_ids, think_end_id, max_new=MAX_NEW, retry_new=RETRY_NEW):
    """gen_row: generated token ids (may contain EOS and padding). Applies the 8192 -> 16384 retry rule."""
    eos_pos = next((i for i, t in enumerate(gen_row) if t in eos_ids), None)
    ids = gen_row[:eos_pos] if eos_pos is not None else list(gen_row)
    a1, ans, sub = view(tok, ids, eos_pos, max_new, think_end_id)
    retry = a1["finish"] == "length" and not a1["json_ok"]
    attempts, fin = [a1], a1
    if retry:
        fin, ans, sub = view(tok, ids, eos_pos, retry_new, think_end_id)
        attempts.append(fin)
    raw = tok.decode(sub, skip_special_tokens=True)
    loop = trailing_loop(raw)
    degenerate = bool(loop) or (fin["finish"] == "length" and not fin["json_ok"])
    return dict(attempts=attempts, retry_16384=retry, final=fin, response=ans if fin["think_closed"] else "",
                trailing_loop=loop, max_repeat_32=max_repeat(raw), degenerate=degenerate, eos_pos=eos_pos)


# ----------------------------------------------------------------------------- model
def gpu_info():
    import torch
    if not torch.cuda.is_available():
        return dict(cuda=False)
    p = torch.cuda.get_device_properties(0)
    return dict(cuda=True, name=p.name, total_vram_gb=round(p.total_memory / 1e9, 2))


def download(models_dir):
    from huggingface_hub import HfApi, snapshot_download
    dest = Path(models_dir) / MODEL["key"]
    info = HfApi().model_info(MODEL["repo"], revision=MODEL["revision"])
    if info.sha != MODEL["revision"]:
        raise RuntimeError(f"{MODEL['repo']}: resolved sha {info.sha} != pinned {MODEL['revision']}")
    t = time.time()
    snapshot_download(MODEL["repo"], revision=MODEL["revision"], local_dir=str(dest), allow_patterns=ALLOW,
                      max_workers=16)
    META["download"] = dict(resolved_sha=info.sha, seconds=round(time.time() - t, 1))
    return dest


def load(dest, gpu):
    import torch
    import transformers as T
    if gpu.get("total_vram_gb", 0) < VRAM_BF16_GB:
        raise RuntimeError(f"bf16 needs >= {VRAM_BF16_GB} GB of GPU memory: {gpu}")
    kw = dict(dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": 0})
    cfg = json.loads((Path(dest) / "config.json").read_text(encoding="utf-8"))
    cands = [(a, getattr(T, a, None)) for a in cfg.get("architectures") or []] + \
        [("AutoModelForImageTextToText", getattr(T, "AutoModelForImageTextToText", None)),
         ("AutoModelForCausalLM", T.AutoModelForCausalLM)]
    t = time.time()
    model, used, errs = None, None, []
    for name, cls in cands:
        if cls is None:
            continue
        try:
            model, used = cls.from_pretrained(dest, **kw), name
            break
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{name}: {type(ex).__name__}: {str(ex)[:400]}")
            gc.collect()
            torch.cuda.empty_cache()
    if model is None:
        raise RuntimeError("no loader worked: " + " | ".join(errs))
    model.eval()
    tok = T.AutoTokenizer.from_pretrained(dest)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    meta = dict(loader=used, loader_errors=errs, quantization="bf16", dtype=str(kw["dtype"]),
                load_seconds=round(time.time() - t, 1), transformers=T.__version__)
    META["load"] = meta
    return model, tok, meta


def generate(model, tok, calls, system_prompt, sampling, eos_ids):
    """one left-padded batch -> list of (call, gen_row, timing). Out of memory -> recursive halving."""
    import torch
    from transformers import GenerationConfig, StoppingCriteria, set_seed
    msgs = [[{"role": "system", "content": system_prompt}, {"role": "user", "content": c["prompt"]}] for c in calls]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    if not all(t.endswith(THINK_OPEN) for t in texts):
        raise RuntimeError(f"chat template did not leave a <think> block open: {texts[0][-60:]!r}")
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    gcfg = GenerationConfig(max_new_tokens=RETRY_NEW, eos_token_id=list(eos_ids), pad_token_id=tok.pad_token_id,
                            **(sampling if sampling else dict(do_sample=False)))
    B, plen = len(calls), enc["input_ids"].shape[1]
    done = [None] * B
    t0 = time.time()

    class Hook(StoppingCriteria):
        step = 0

        def __call__(self, input_ids, scores, **kw):
            Hook.step += 1
            for i, tkn in enumerate(input_ids[:, -1].tolist()):
                if done[i] is None and tkn in eos_ids:
                    done[i] = (Hook.step, round(time.time() - t0, 2))
            return torch.zeros(B, dtype=torch.bool, device=input_ids.device)
    torch.cuda.reset_peak_memory_stats()
    set_seed(SEED)
    try:
        with torch.inference_mode():
            out = model.generate(**enc, generation_config=gcfg, stopping_criteria=[Hook()])
    except torch.cuda.OutOfMemoryError:
        del enc
        gc.collect()
        torch.cuda.empty_cache()
        if B == 1:
            raise
        META["errors"].append(f"out of memory at batch {B}")
        h = B // 2
        return (generate(model, tok, calls[:h], system_prompt, sampling, eos_ids)
                + generate(model, tok, calls[h:], system_prompt, sampling, eos_ids))
    wall = time.time() - t0
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    am = enc["attention_mask"]
    res = [(c, out[i, plen:].tolist(), dict(input_tokens=int(am[i].sum()),
                                            latency_s=done[i][1] if done[i] else round(wall, 2),
                                            eos_step=done[i][0] if done[i] else None, batch_size=B,
                                            batch_wall_s=round(wall, 2), batch_peak_vram_gb=peak))
           for i, c in enumerate(calls)]
    del out, enc
    gc.collect()
    torch.cuda.empty_cache()
    return res


def to_lines(meta, res, tok, eos_ids, think_end_id, decoding, gpu):
    lines = []
    for c, row, timing in res:
        o = outcome(tok, row, eos_ids, think_end_id)
        lines.append(dict(call_id=c["call_id"], seq=c["seq"], edit=c["edit"], cond=c["cond"], cls=c["cls"],
                          role=c["role"], scene=c["scene"], step=c["step"], prompt_sha256=c["prompt_sha256"],
                          model_repo=MODEL["repo"], model_revision=MODEL["revision"],
                          quantization=meta["quantization"], dtype=meta["dtype"], loader=meta["loader"],
                          transformers=meta["transformers"], gpu=gpu.get("name", "cpu"), decoding=decoding,
                          thinking_tokens=o["final"]["thinking_tokens"], output_tokens=o["final"]["output_tokens"],
                          answer_tokens=o["final"]["answer_tokens"], think_closed=o["final"]["think_closed"],
                          json_ok=o["final"]["json_ok"], finish=o["final"]["finish"], retry_16384=o["retry_16384"],
                          attempts=o["attempts"], degenerate=o["degenerate"], trailing_loop=o["trailing_loop"],
                          max_repeat_32=o["max_repeat_32"], response=o["response"], **timing))
    return sorted(lines, key=lambda x: x["seq"])


def write_lines(path, lines):
    with open(path, "a", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models-dir", default="models_hf")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / MODEL["out"]
    if out_path.exists() and out_path.stat().st_size > 0:
        raise SystemExit(f"{out_path} already has lines; refusing to append a second run")
    d = json.loads((HERE / "data" / "three_room_calls.json").read_text(encoding="utf-8"))
    calls = sorted((c for c in d["calls"] if c["call_id"] in CALL_IDS), key=lambda c: c["seq"])
    if len(calls) != 9 or any(sha256(c["prompt"]) != c["prompt_sha256"] for c in calls):
        raise SystemExit("prompt integrity failure")
    META.update(started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                versions={p: (md.version(p) if p in {x.metadata["Name"] for x in md.distributions()} else None)
                          for p in ("torch", "transformers", "accelerate", "huggingface_hub")})
    try:
        gpu = gpu_info()
        META["gpu"] = gpu
        dest = download(a.models_dir)
        model, tok, meta = load(dest, gpu)
        eos_ids = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
                         - {None, tok.unk_token_id})
        te = tok.convert_tokens_to_ids("</think>")
        think_end_id = te if isinstance(te, int) and te != tok.unk_token_id else None
        greedy = dict(mode="greedy", do_sample=False, seed=SEED)
        res = []
        for k in range(0, len(calls), BATCH_SIZE):
            res += generate(model, tok, calls[k:k + BATCH_SIZE], d["system_prompt"], None, set(eos_ids))
        lines = to_lines(meta, res, tok, eos_ids, think_end_id, greedy, gpu)
        first = next(x for x in lines if x["call_id"] == calls[0]["call_id"])
        META["greedy_first_call"] = dict(call_id=first["call_id"], degenerate=first["degenerate"],
                                         finish=first["finish"], json_ok=first["json_ok"])
        if first["degenerate"]:
            log(f"greedy first call {first['call_id']} degenerate -> sampling for all calls")
            write_lines(out / f"calib_{MODEL['key']}.jsonl", [dict(x, scored=False) for x in lines])
            dec = dict(mode="sample", **SAMPLING, seed=SEED)
            res = []
            for k in range(0, len(calls), BATCH_SIZE):
                res += generate(model, tok, calls[k:k + BATCH_SIZE], d["system_prompt"], SAMPLING, set(eos_ids))
            lines = to_lines(meta, res, tok, eos_ids, think_end_id, dec, gpu)
            META["decoding"] = dec
        else:
            META["decoding"] = greedy
        write_lines(out_path, lines)
        log(f"{len(lines)} lines -> {out_path}")
    except Exception as ex:  # noqa: BLE001
        META["errors"].append(f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}")
        raise
    finally:
        META["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (out / "qwen_full_state_meta.json").write_text(json.dumps(META, indent=1, default=str), encoding="utf-8")
    if not os.environ.get("KEEP_WEIGHTS"):
        shutil.rmtree(Path(a.models_dir) / MODEL["key"], ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
