"""EOS diagnostic Part 1 summary from the stored score files; no model call.

  python supplementary/eos_sensitivity/summarize_eos.py [--traces DIR] [--out FILE] [--check]

Inputs: score_fp8_kv.json and score_bf16_kv.json (teacher-forced EOS log-probabilities along each reply under the FP8
and BF16 KV cache, score_eos.py score on a GPU), the Release's traces/eos/tokens.json (prompt and reply token ids and
their length self-checks, score_eos.py render) and the Qwen traces (the long replies). Table by config, kind (failing
/ control) and family (MR48 / TWP): the cut (sampled P(EOS), raw EOS logprob when it is in the top 20), along the reply
(max, p99.9, counts > 1e-3 / > 1e-2, the summed hazard), the FP8 top-1 token at each failing cut, and the H1 check: the
controls' per-token hazard (summed hazards / reply tokens) times the reasoning tokens of all long replies in the runs
(every turn with >= 20,000 completion tokens: the shortest failing reply has 20,475) gives the expected number of EOS
draws, against the observed premature turns (premature_eos.py).

--check compares the summary with the shipped part1_summary.json. Paper numbers: 50/50 prompt-length checks match
the chat template, 47 retained turns (23 failing, 24 control), 23/23 identical FP8 vs BF16 top-1 tokens at the cut,
0.0 summed control hazard across the controls' 1.09 M reply tokens.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import premature_eos as PE  # noqa: E402
import same_numbers  # noqa: E402

LONG = 20000
SCORES = {"F8": HERE / "score_fp8_kv.json", "BF": HERE / "score_bf16_kv.json"}


def long_reasoning_tokens(root=None):
    tot, n = {}, {}
    for run in PE.RUN_NAMES:
        fam = PE.FAMILY[run]
        for p in PE.traces(run, root):
            for x in PE.load(p).get("turns") or []:
                u = x.get("usage") or {}
                if (u.get("completion_tokens") or 0) >= LONG:
                    r = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u["completion_tokens"]
                    tot[fam] = tot.get(fam, 0) + r
                    n[fam] = n.get(fam, 0) + 1
    return tot, n


def agg(rows):
    if not rows:
        return None
    cut = [r["cut"]["sampled_p_eos"] for r in rows]
    return dict(n=len(rows), cut_sampled_p_eos_median=st.median(cut), cut_sampled_p_eos_max=max(cut),
                cut_n_eos_in_top20=sum(r["cut"]["eos_raw_logprob"] is not None for r in rows),
                along_max_median=st.median(r["along"]["max"] for r in rows),
                along_p999_median=st.median(r["along"]["p999"] for r in rows),
                along_n_gt_1e3=sum(r["along"]["n_gt_1e3"] for r in rows),
                along_n_gt_1e2=sum(r["along"]["n_gt_1e2"] for r in rows),
                hazard_sum_median=st.median(r["along"]["hazard_sum"] for r in rows),
                hazard_sum_total=sum(r["along"]["hazard_sum"] for r in rows),
                reply_tokens=sum(r["n_reply"] for r in rows))


def summarize(root=None):
    tok = json.loads((Path(root or PE.TRACES) / "eos" / "tokens.json").read_text(encoding="utf-8"))
    checks = dict(n=len(tok), ok=sum(t["ok"] for t in tok.values()),
                  prompt_len_fail=[k for k, t in tok.items() if not t["prompt_len_ok"]],
                  reply_len_fail={k: [t["n_reply"], t["want_reply"]] for k, t in tok.items() if not t["reply_len_ok"]})
    long_tok, long_n = long_reasoning_tokens(root)
    fam = PE.count(root)["families"]
    res = dict(self_checks=checks, long_replies=dict(min_completion_tokens=LONG, n=long_n, reasoning_tokens=long_tok),
               observed_premature=dict(MR48=fam["MR48"]["premature"], TWP=fam["TWP"]["premature"],
                                       total=fam["MR48"]["premature"] + fam["TWP"]["premature"]), configs={})
    for cfg, p in SCORES.items():
        results = json.loads(p.read_text(encoding="utf-8"))["results"]
        R = [r for r in results.values() if "skipped" not in r]
        c = {}
        for kind in ("fail", "control"):
            for f in ("all", "MR48", "TWP"):
                c[f"{kind} {f}"] = agg([r for r in R if r["kind"] == kind and f in ("all", r["family"])])
        ctrl = [r for r in R if r["kind"] == "control"]
        pred = {}
        for f in ("MR48", "TWP"):
            cf = [r for r in ctrl if r["family"] == f]
            rate = sum(r["along"]["hazard_sum"] for r in cf) / max(1, sum(r["n_reply"] for r in cf))
            pred[f] = dict(control_hazard_per_token=rate, expected_eos_draws=rate * long_tok.get(f, 0))
        pred["total_expected"] = sum(v["expected_eos_draws"] for v in pred.values())
        c["H1_prediction_from_controls"] = pred
        c["fail_cut_top1"] = {k: dict(top1=r["cut"]["top1_token"], sampled_p_eos=r["cut"]["sampled_p_eos"])
                              for k, r in results.items() if r.get("kind") == "fail"}
        res["configs"][cfg] = c
    return res


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", default=str(PE.TRACES))
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.traces).is_dir():
        print(f"skip: no traces at {a.traces}")
        return 0
    res = summarize(a.traces)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    sc = res["self_checks"]
    top = res["configs"]
    same = sum(top["F8"]["fail_cut_top1"][k]["top1"] == v["top1"] for k, v in top["BF"]["fail_cut_top1"].items())
    ctl = top["F8"]["control all"]
    print(f"self-checks: {sc['n'] - len(sc['prompt_len_fail'])}/{sc['n']} prompt lengths match, {sc['ok']} contexts "
          f"retained ({top['F8']['fail all']['n']} failing, {ctl['n']} control); FP8 vs BF16 top-1 at the failing cut "
          f"identical in {same}/{len(top['BF']['fail_cut_top1'])}; FP8 control hazard {ctl['hazard_sum_total']} over "
          f"{ctl['reply_tokens']:,} control reply tokens")
    if a.check:
        return 1 if same_numbers.check(res, HERE / "part1_summary.json") else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
