"""I2: compile rule dependencies from the rule text, validate the tables and turn them into candidate lists.

Each model reads only the rule text, the regeneration contract and the generic IFC class / relation vocabulary and
emits two tables: regen_propagation_schema (derived quantities that change along native relations) and
rule_read_schema (the quantities each rule reads). Three draws per model; the union of the schema-valid tables is
fixed before any episode (no cross-model fallback). Deterministic propagation over the unedited model then turns the
tables into candidate check ids per item."""
from __future__ import annotations

from bimforesight import common as T

import json
import sys
from datetime import datetime
from pathlib import Path

from bimforesight.conditions import relation_list as C

T = C.T
ARM_PROMPTS = T.PROMPTS_DIR
COMPILES = T.ROOT / "traces" / "rule_map_compiles"   # raw compile responses (GitHub Release)
VF_REL = "IfcRelVoidsElement+IfcRelFillsElement"
STEPS = (("IfcRelSpaceBoundary", "bounds"), ("IfcRelSpaceBoundary", "bounded_by"), (VF_REL, "hosts"),
         (VF_REL, "hosted_by"), ("IfcRelConnectsPathElements", "connects"))
CLASSES = ("IfcWall", "IfcDoor", "IfcWindow", "IfcSpace")
OBJECT_TYPES = ("ROOM", "CORRIDOR")
OPS = ("move_element", "set_dimension", "create_opening", "delete_opening")
EDITABLE = ("IfcWall", "IfcDoor", "IfcWindow")
DIM_NAMES = ("width", "height", "sill", "thickness")
MAX_STEPS, MAX_RULES, MAX_ENTRIES = 4, 64, 32
KEYS = ("regen_propagation_schema", "rule_read_schema")
RULES_START, RULES_END = "RULES CHECKED:", "EDIT ("


COMPILE_SYSTEM = ("You compile declarative rule-dependency tables for an automated IFC model checker. Reply with the "
                  "JSON object the task asks for.")

VOCABULARY = """THE MODEL VOCABULARY (all the code that applies your tables knows about a model):
Element classes: IfcWall, IfcDoor, IfcWindow, IfcSpace. An IfcSpace has ObjectType ROOM or CORRIDOR.
Native relations, as one hop of get_related_elements returns them ("rel_type", "relation", seen from the element):
  - "IfcRelSpaceBoundary", "bounds": a wall -> each space it bounds
  - "IfcRelSpaceBoundary", "bounded_by": a space -> each of its bounding walls
  - "IfcRelVoidsElement+IfcRelFillsElement", "hosts": a wall -> each door / window in it
  - "IfcRelVoidsElement+IfcRelFillsElement", "hosted_by": a door / window -> its host wall
  - "IfcRelConnectsPathElements", "connects": a wall -> each wall joined to it (at either end)
A path is a list of steps; each step goes one hop from the current elements: {"rel_type": ..., "relation": ...,
"target": {...}} ("target" is optional). The target filter keeps only elements that match all of its keys:
"ifc_class", "object_type" and "has_neighbour". "has_neighbour" is {"rel_type": ..., "relation": ..., "ifc_class": ...,
"object_type": ...} ("ifc_class" and "object_type" optional): it keeps an element only if one hop of that relation from
it reaches an element of that class / type. Example, an IfcWall that hosts an IfcDoor:
{"ifc_class": "IfcWall", "has_neighbour": {"rel_type": "IfcRelVoidsElement+IfcRelFillsElement", "relation": "hosts",
"ifc_class": "IfcDoor"}}. The empty path [] is the start element itself.
The code evaluates no geometry, no attribute value and no quantity: only classes, ObjectType and these relations."""

OUTPUT_SPEC = """TASK: Write two tables for the rules above.
- "regen_propagation_schema": a list of {"trigger": {"op": <"move_element" | "set_dimension" | "create_opening" |
  "delete_opening">, "element_class": <"IfcWall" | "IfcDoor" | "IfcWindow">, "name": <"width" | "height" | "sill" |
  "thickness">}, "changed": [{"path": [...]}, ...]}. "name" is optional and only for set_dimension (without it the
  trigger matches every dimension). The paths start at the edited element (for create_opening: the host wall). Every
  element a path reaches is marked as changed by the edit and the single regeneration that follows it.
- "rule_read_schema": a list of {"family": <"door_width" | "opening_fit" | "corridor_width" | "room_area" |
  "window_ratio" | "egress" | "route_distance">, "reads": [{"path": [...]}, ...]}. The paths start at the check
  instance's subject. A check instance is a candidate for an edit when any of its read paths reaches an element that
  the edit marked as changed.
For an edit, the code lists the candidates on the pre-edit model. The list should contain every check instance whose
status the edit can change, and as few others as possible.
A trigger rule, a "changed" entry, a family entry and a "reads" entry may carry an optional "why" string. No other
keys. At most 4 steps per path.

OUTPUT: one JSON object: {"regen_propagation_schema": [...], "rule_read_schema": [...]}"""


# ----------------------------------------------------------------------------- the compile prompt
def rules_section(prompt_text):
    """the rule section of a REL prompt: from RULES CHECKED up to (not including) the EDIT header"""
    i, j = prompt_text.index(RULES_START), prompt_text.index(RULES_END)
    return prompt_text[i:j].rstrip("\n")


def compile_prompt(prompt_text):
    """the item-free compile input: the rule section (from any REL prompt; identical in all of them), then the
    vocabulary and the output format"""
    return "\n\n".join([rules_section(prompt_text), VOCABULARY, OUTPUT_SPEC])


def compile_messages(prompt_text):
    return [{"role": "system", "content": COMPILE_SYSTEM}, {"role": "user", "content": compile_prompt(prompt_text)}]


# ----------------------------------------------------------------------------- validation
def _keys(obj, allowed, where, bad):
    if not isinstance(obj, dict):
        bad.append(f"{where}: not an object")
        return False
    bad += [f"{where}: unknown key {k!r}" for k in obj if k not in allowed]
    if "why" in obj and not isinstance(obj["why"], str):
        bad.append(f"{where}: why must be a string")
    return True


def _filter(f, where, bad, neighbour=False):
    allowed = ("ifc_class", "object_type") + (("rel_type", "relation") if neighbour else ("has_neighbour",))
    if not _keys(f, allowed, where, bad):
        return
    if "ifc_class" in f and f["ifc_class"] not in CLASSES:
        bad.append(f"{where}: ifc_class {f['ifc_class']!r} not in {CLASSES}")
    if "object_type" in f and (f["object_type"] not in OBJECT_TYPES or f.get("ifc_class", "IfcSpace") != "IfcSpace"):
        bad.append(f"{where}: object_type {f['object_type']!r} needs IfcSpace and one of {OBJECT_TYPES}")
    if neighbour and (f.get("rel_type"), f.get("relation")) not in STEPS:
        bad.append(f"{where}: ({f.get('rel_type')!r}, {f.get('relation')!r}) is not a native relation step")
    if "has_neighbour" in f:
        _filter(f["has_neighbour"], where + ".has_neighbour", bad, neighbour=True)


def _path(entry, where, bad):
    if not _keys(entry, ("path", "why"), where, bad):
        return
    p = entry.get("path")
    if not isinstance(p, list) or len(p) > MAX_STEPS:
        bad.append(f"{where}.path: a list of at most {MAX_STEPS} steps")
        return
    for k, st in enumerate(p):
        w = f"{where}.path[{k}]"
        if not _keys(st, ("rel_type", "relation", "target"), w, bad):
            continue
        if (st.get("rel_type"), st.get("relation")) not in STEPS:
            bad.append(f"{w}: ({st.get('rel_type')!r}, {st.get('relation')!r}) is not a native relation step")
        if "target" in st:
            _filter(st["target"], w + ".target", bad)


def problems(table):
    """-> [problem]; [] when the table follows the vocabulary exactly (closed keys and values, path length)"""
    bad = []
    if not _keys(table, KEYS, "table", bad):
        return bad
    for k in KEYS:
        if not isinstance(table.get(k), list) or not table[k] or len(table[k]) > MAX_RULES:
            bad.append(f"{k}: a non-empty list of at most {MAX_RULES} entries")
    if bad:
        return bad
    for n, r in enumerate(table["regen_propagation_schema"]):
        w = f"regen_propagation_schema[{n}]"
        if not _keys(r, ("trigger", "changed", "why"), w, bad):
            continue
        tg = r.get("trigger")
        if _keys(tg, ("op", "element_class", "name"), w + ".trigger", bad):
            if tg.get("op") not in OPS:
                bad.append(f"{w}.trigger.op {tg.get('op')!r} not in {OPS}")
            if tg.get("element_class") not in EDITABLE:
                bad.append(f"{w}.trigger.element_class {tg.get('element_class')!r} not in {EDITABLE}")
            if "name" in tg and (tg.get("op") != "set_dimension" or tg["name"] not in DIM_NAMES):
                bad.append(f"{w}.trigger.name {tg['name']!r}: set_dimension only, one of {DIM_NAMES}")
        ch = r.get("changed")
        if not isinstance(ch, list) or not ch or len(ch) > MAX_ENTRIES:
            bad.append(f"{w}.changed: a non-empty list of at most {MAX_ENTRIES} entries")
        else:
            for k, e in enumerate(ch):
                _path(e, f"{w}.changed[{k}]", bad)
    for n, r in enumerate(table["rule_read_schema"]):
        w = f"rule_read_schema[{n}]"
        if not _keys(r, ("family", "reads", "why"), w, bad):
            continue
        if r.get("family") not in C.FAMILIES:
            bad.append(f"{w}.family {r.get('family')!r} not in {C.FAMILIES}")
        rd = r.get("reads")
        if not isinstance(rd, list) or not rd or len(rd) > MAX_ENTRIES:
            bad.append(f"{w}.reads: a non-empty list of at most {MAX_ENTRIES} entries")
        else:
            for k, e in enumerate(rd):
                _path(e, f"{w}.reads[{k}]", bad)
    return bad


# ----------------------------------------------------------------------------- extraction, canonical form, union
def extract_table(text):
    """-> (table or None, error): the last JSON object in the reply that holds both table keys (as the answer extraction rule:
    the object around the last occurrence of the key; an earlier object is never used)"""
    if not isinstance(text, str):
        return None, "no text"
    pos = text.rfind('"regen_propagation_schema"')
    if pos < 0:
        return None, "no regen_propagation_schema key"
    dec = json.JSONDecoder()
    for i in range(pos, -1, -1):
        if text[i] != "{":
            continue
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and end > pos and all(k in obj for k in KEYS):   # end is absolute: spans the key
            return obj, None
    return None, "no JSON object holding both table keys decodes"


def _strip(o):
    """canonical form: every "why" dropped"""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k != "why"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _key(o):
    return json.dumps(o, sort_keys=True)


def accepted(tables):
    """the schema-valid compiles as they are, canonical (no "why") and de-duplicated, in compile order. They are never
    merged into one table: merging pairs one compile's propagation with another's reads and creates matches that
    neither compile makes. Stage 2 matches each table on its own and unions the candidate IDs
    (candidates.build_candidates with a list of tables)."""
    out, seen = [], set()
    for t in map(_strip, tables):
        if _key(t) not in seen:
            seen.add(_key(t))
            out.append(t)
    return out


# ----------------------------------------------------------------------------- the table
# The compile input is the rule section of a task prompt (compile_prompt keeps RULES CHECKED: ... up to EDIT), which
# every MR48 prompt shares; this item is the fixed source. compile_messages() of it hashes to the
# compile_messages_sha256 of the shipped rule maps. The same item is the edit on which a freeze checks that the
# tables give a non-empty candidate list.
PLAN_MR48 = "data/mr48/plan.json"
CHECK_EPISODE = "H01_route_1hop__REL-Query__R1"


def check_episode():
    return next(e for e in T.load(T.at(PLAN_MR48))["qwen"]["episodes"] if e["episode_id"] == CHECK_EPISODE)


def compile_input():
    """the compile messages (system + user), built from the fixed item's prompt"""
    return compile_messages(T.at(check_episode()["prompt"]).read_text(encoding="utf-8"))


N_COMPILES = 3
TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens")


def compile_dir(model):
    return COMPILES / model


def tables_path(model):
    return T.DATA / "rule_maps" / f"{model}.json"


def _count(v):
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def tokens_of_openai_usage(u):
    """vLLM usage -> {prompt_tokens, completion_tokens, reasoning_tokens}; a missing count is None (unknown, never 0)"""
    u = u if isinstance(u, dict) else {}
    det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
    out = dict(prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"),
               reasoning_tokens=u.get("reasoning_tokens", det.get("reasoning_tokens")))
    return {k: v if _count(v) else None for k, v in out.items()}


def sum_tokens(xs):
    """sum per key; one unknown count makes that total unknown"""
    out = {k: 0 for k in TOKEN_KEYS}
    for x in xs:
        for k in TOKEN_KEYS:
            v = (x or {}).get(k)
            out[k] = out[k] + v if out[k] is not None and _count(v) else None
    return out


def compile_record_problems(rec):
    """a compile log (compile_{n}.json, written by a compile driver) -> [problem] of its shape"""
    need = ("compiler", "model", "served_models", "compile_no", "messages", "status", "content", "tokens")
    return [f"missing {k}" for k in need if k not in rec]


QWEN_KEY = "Qwen3.8-27B-FP8"


def compiler_identity(model):
    """the model a compile labelled `model` must come from: qwen = the served name of vllm_config.json's
    Qwen3.8-27B-FP8, sonnet = the Probe H Sonnet model (data/mr48/plan.json)"""
    if model == "qwen":
        return T.load(T.at("scripts/slurm/vllm_config.json"))["models"][QWEN_KEY]["served_name"]
    if model == "sonnet":
        return T.load(T.at("data/mr48/plan.json"))["sonnet"]["model"]
    raise SystemExit(f"unknown compiler {model!r} (qwen or sonnet)")


def identity_problems(rec, model, expect):
    """the log was written for this compiler, requested from the expected model, and every reply came from it"""
    bad = [] if rec.get("compiler") == model else [f"compiler {rec.get('compiler')!r} is not {model!r}"]
    bad += [] if rec.get("model") == expect else [f"requested model {rec.get('model')!r} is not {expect!r}"]
    bad += [] if rec.get("served_models") == [expect] else [f"replies came from {rec.get('served_models')}, not "
                                                            f"[{expect!r}]"]
    return bad


def failed_attempts(out_dir):
    """archived infrastructure attempts (failed/): file, status and tokens (unknown stays unknown), never part of
    the retained-draw totals"""
    return [dict(file=q.name, status=r.get("status"), failure=r.get("failure"), tokens=r.get("tokens") or
                 {k: None for k in TOKEN_KEYS}) for q in sorted((Path(out_dir) / "failed").glob("*.json"))
            for r in [T.load(q)]]


def union_tables(compile_paths, model, out_path, write=True):
    """-> the record: every compile log checked (its actual message array hashes to the current
    compile_messages(), compiler label, requested and serving model = compiler_identity(model)), its table extracted
    and validated; the accepted compiles kept as separate tables (accepted()); their candidate list on the check
    edit = the union of each table's own matches. status "ok" only with >= 1 accepted compile and a non-empty list on
    the check edit; otherwise "no_schema_valid_compile" or "empty_on_check_edit" (reported as that model's I2 result;
    never repaired by hand)."""
    ep = check_episode()
    prompt = T.at(ep["prompt"]).read_text(encoding="utf-8")
    want = T.sha(json.dumps(compile_messages(prompt), sort_keys=True))
    expect = compiler_identity(model)
    comps, valid, toks = [], [], []
    for p in compile_paths:
        rec = T.load(p)
        bad = compile_record_problems(rec)
        if rec.get("status") == "refused" or rec.get("refused"):     # a refusal is never a table, even with JSON
            bad.append("refused")
        if not bad:
            bad += [] if T.sha(json.dumps(rec["messages"], sort_keys=True)) == want else [
                "the logged messages are not the current compile_messages()"]
            bad += identity_problems(rec, model, expect)
        table, err = extract_table(rec.get("content")) if not bad else (None, None)
        bad += [f"extract: {err}"] if err else []
        bad += problems(table) if table is not None else []
        toks.append(rec.get("tokens"))
        comps.append(dict(file=T.rel(p), sha256=T.sha_file(p), compile_no=rec.get("compile_no"),
                          status=rec.get("status"), valid=not bad, problems=bad[:20]))
        if not bad:
            valid.append(table)
    tables = accepted(valid)
    check = None
    if tables:
        acts = C.actions_from_prompt(prompt)
        check = C.build_candidates(ep["baseline"], ep["alias_file"], acts, tables)
    status = "no_schema_valid_compile" if not tables else ("empty_on_check_edit" if not check else "ok")
    out = dict(model=model, compiler_identity=expect, status=status, fixed=datetime.now().isoformat(
        timespec="seconds"), compile_messages_sha256=want, compiles=comps, n_valid=len(valid),
        retained_draw_tokens=sum_tokens(toks),
        failed_attempts=failed_attempts(Path(compile_paths[0]).parent) if compile_paths else [],
        check_edit=dict(episode_id=ep["episode_id"], n_candidates=None if check is None else len(check)),
        tables=tables or None, tables_sha256=T.sha(json.dumps(tables, sort_keys=True)) if tables else None,
        rule="every schema-valid compile of the intended model, each matched on its own, candidate IDs unioned; "
             "checked only for schema validity and a non-empty list on the check edit; kernel.rules read "
             "sets are read only after freezing, for accuracy")
    if write:
        T.dump(out_path, out)
    return out


def union(model, n=N_COMPILES, write=True, compiles=None):
    """the fixed table from the compile logs in `compiles` (default traces/rule_map_compiles/<model>); refused while
    a compile log is missing (a compile that failed on infrastructure is asked again first)"""
    d = Path(compiles) if compiles else compile_dir(model)
    paths = [d / f"compile_{k}.json" for k in range(1, n + 1)]
    miss = [T.rel(p) for p in paths if not p.is_file()]
    if miss:
        raise SystemExit(f"missing compile logs {miss}: run the compile driver until all {n} exist")
    if tables_path(model).exists() and write:
        raise SystemExit(f"{T.rel(tables_path(model))} exists: a fixed table is never overwritten")
    return union_tables(paths, model, tables_path(model), write)


CHECKED = ("model", "compiler_identity", "status", "compile_messages_sha256", "n_valid", "retained_draw_tokens",
           "tables", "tables_sha256")


def check(model, compiles=None):
    """re-freeze the shipped rule map from its compile logs (nothing written) -> [difference]: every field in
    CHECKED, and per compile its number, status, validity and problems (the released logs are re-serialised, so
    their file sha256 is not the one the record lists)"""
    rec, shipped = union(model, write=False, compiles=compiles), T.load(tables_path(model))
    bad = [f"{k}: {shipped.get(k)!r} != {rec.get(k)!r}"[:300] for k in CHECKED if shipped.get(k) != rec.get(k)]
    key = lambda c: (c["compile_no"], c["status"], c["valid"], c["problems"])  # noqa: E731
    if [key(c) for c in shipped["compiles"]] != [key(c) for c in rec["compiles"]]:
        bad.append("compiles: compile_no / status / validity / problems differ")
    return bad


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="I2 rule maps: the compile input, a new freeze, or a check of a "
                                             "shipped one against its compile logs")
    ap.add_argument("cmd", choices=("prompt", "union", "check"))
    ap.add_argument("--model")
    ap.add_argument("--compiles", help="folder of compile_<n>.json (default traces/rule_map_compiles/<model>)")
    a = ap.parse_args(argv)
    if a.cmd == "prompt":                                   # the compile input and its sha256
        msgs = compile_input()
        print(msgs[1]["content"])
        print()
        print(f"[messages_sha256 {T.sha(json.dumps(msgs, sort_keys=True))}]")
        return 0
    if a.cmd == "check":
        bad = check(a.model, a.compiles)
        print(json.dumps(dict(model=a.model, n_differences=len(bad), differences=bad), indent=1))
        return 1 if bad else 0
    rec = union(a.model, compiles=a.compiles)
    print(json.dumps({k: v for k, v in rec.items() if k != "tables"}, indent=1))
    return 0 if rec["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
