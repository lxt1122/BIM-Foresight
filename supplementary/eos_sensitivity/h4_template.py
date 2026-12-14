"""EOS diagnostic H4 (CPU, needs the checkpoint's tokenizer files): does the request vLLM rendered equal the
checkpoint's own chat template rendering?

For the first 3 failing contexts and their 3 controls: render the request messages with the checkpoint's
chat_template.jinja (transformers apply_chat_template, enable_thinking true, add_generation_prompt; tool-call arguments
parsed into a mapping first, as vLLM does: the template iterates them with |items), compare the token count with
usage.prompt_tokens and, when tokens.json is given, the ids with the server's; count the earlier turns' reasoning that
the rendering keeps (before and after the last user message), and list the template's thinking flags and defaults.

  python supplementary/eos_sensitivity/h4_template.py <contexts.json> <model dir> <out.json> [tokens.json]"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path



def main(ctx_path, model_dir, out, tok_path=None):
    from transformers import AutoTokenizer
    C = json.loads(Path(ctx_path).read_text(encoding="utf-8"))["contexts"]
    tok = AutoTokenizer.from_pretrained(model_dir)
    tfile = Path(model_dir) / "chat_template.jinja"
    tmpl = tfile.read_text(encoding="utf-8") if tfile.exists() else tok.chat_template
    flags = sorted(set(re.findall(r"\b(preserve_thinking|keep_thinking|enable_thinking|reasoning_content|"
                                  r"last_query_index|clear_thinking|thinking_\w+)\b", tmpl)))
    defaults = {f: re.findall(rf"{f}[^\n]{{0,80}}default[^\n]{{0,40}}|{f}\s+is\s+(?:not\s+)?defined[^\n]{{0,60}}", tmpl)
                for f in flags}
    srv = json.loads(Path(tok_path).read_text(encoding="utf-8")) if tok_path and Path(tok_path).exists() else {}
    fails = [c for c in C if c["kind"] == "fail"][:3]
    pick = fails + [c for c in C if c["kind"] == "control" and c["pair"] in {f["pair"] for f in fails}]
    rows = []
    for c in pick:
        msgs = json.loads(json.dumps(c["messages"]))
        for m in msgs:                      # as vLLM does before rendering: tool-call arguments as a mapping
            for tc in m.get("tool_calls") or []:
                a = tc["function"]["arguments"]
                if isinstance(a, str):
                    try:
                        tc["function"]["arguments"] = json.loads(a)
                    except ValueError:
                        pass
        text = tok.apply_chat_template(msgs, tools=c["tools"], add_generation_prompt=True, enable_thinking=True,
                                       tokenize=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        prior = [m.get("reasoning_content") or "" for m in c["messages"] if m["role"] == "assistant"]
        last_user = max(i for i, m in enumerate(c["messages"]) if m["role"] == "user")
        after = [m.get("reasoning_content") or "" for m in c["messages"][last_user + 1:] if m["role"] == "assistant"]
        before = [m.get("reasoning_content") or "" for m in c["messages"][:last_user] if m["role"] == "assistant"]
        rendered = lambda rs: sum(bool(r.strip()) and r.strip()[:200] in text for r in rs)  # noqa: E731
        s = srv.get(c["id"]) or {}
        rows.append(dict(id=c["id"], kind=c["kind"], n_template=len(ids), usage_prompt_tokens=c["prompt_tokens"],
                         count_equal=len(ids) == c["prompt_tokens"],
                         ids_equal_server=(ids == s["prompt_ids"]) if s else None,
                         assistant_turns=len(prior), reasoning_after_last_user=len(after),
                         reasoning_after_last_user_rendered=rendered(after), reasoning_before_last_user=len(before),
                         reasoning_before_last_user_rendered=rendered(before),
                         generation_prompt_tail=text[-40:]))
    res = dict(template_file=tfile.name if tfile.exists() else "tokenizer_config chat_template", template_flags=flags,
               flag_defaults=defaults, rows=rows)
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
