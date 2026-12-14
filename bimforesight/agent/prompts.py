"""Query-on-demand prompts, tool definitions, answer parser, answer-extraction rule and leakage checks.

get_related_elements tool is listed in the QUERY TOOLS section (and exposed to the agent). The model state is never
in the prompt: the agent sees the pre-edit model only through the tools (agent/tools.py).

Rule text: R1-R6 verbatim from kernel.rules; R7 = the route formula with the registration sentence replaced by the
explicit statement that EVERY room (IfcSpace ObjectType ROOM) is checked for route_distance and how its egress door
and corridor are determined (there is no PASS inventory in this task, so the check universe must be stated).
Operation semantics: the full-state OPS_SEMANTICS with `guid` -> `element`. Check ids are "<family>:<subject id>"
with the tool element id (opaque alias W01.. / D01.. / G01.. / S01.. on procedural buildings, GlobalId on real
models). The Probe H wording (`h_spec`) adds the batched get_related_elements call and two clarifications.
"""
from __future__ import annotations

import json
import math
import re

from bimforesight import common as T
from bimforesight.benchmark import determinability as PR
from bimforesight.kernel import rules
from bimforesight.agent import tools as P

SYSTEM_PROMPT = ("You are a BIM model analysis assistant. You predict how the results of automated model checks change "
                 "when a given edit is applied to an IFC building model. You do not edit the model. You can inspect "
                 "the pre-edit model only through the query tools you are given. When you have finished, reply with a "
                 "single JSON object only.")

_R7_TAIL = rules.REQUIREMENTS_TEXT[rules.REQUIREMENTS_TEXT.index("P is the door midpoint"):]
R7_QOD = ("R7 route_distance: EVERY room (IfcSpace with ObjectType ROOM) is checked for route_distance; corridors "
          "(ObjectType CORRIDOR) are not. A room's egress door is the door in the boundary wall that the room shares "
          "with a corridor, with the door centre within the room's clear extent; the route runs to that corridor. "
          + _R7_TAIL)
RULES_TEXT = rules.REQUIREMENTS_R1_R6 + "\n" + R7_QOD

CHECK_DEFS = """CHECK INSTANCES: one door_width instance per door; one opening_fit instance per door and per window;
one corridor_width instance per corridor; one room_area, one window_ratio, one egress and one route_distance
instance per room. A check id is "<family>:<subject id>" (subject = the door/window for door_width and opening_fit,
the space for all other families; subject id = the element id used by the query tools). There is no check inventory
in this task: the pre-existing FAILING check instances, if any, are listed by get_building_summary, and every other
check instance currently passes."""

OPS_SEMANTICS = (PR.OPS_SEMANTICS.replace("move_element(guid,", "move_element(element,")
                 .replace("set_dimension(guid,", "set_dimension(element,")
                 .replace("delete_opening(guid)", "delete_opening(element)"))

# Probe H wording (Probe T prompts keep the defaults above):
# R5-R7 state the checker's along-axis centre test (kernel.rules), and REGEN_TEXT states the kernel's single
# regeneration, one sentence per code step. GEO and REL get the same text.
ALONG_AXIS = "the opening's centre, measured along its host wall's axis, lies within the room's clear extent along that axis"
REGEN_TEXT = """REGENERATION (the single regeneration after all operations):
  - When a wall moves perpendicular to its axis, the doors/windows hosted in it move with it; their offset along the
      wall axis is unchanged.
  - Wall end points are re-solved from the wall joins: a wall whose start or end is joined to another wall starts /
      ends on that wall's centreline, so it stretches or shrinks when that wall moves; the doors/windows hosted in
      such a wall keep their world coordinate along its axis.
  - Every room / corridor clear extent is bounded by the inner faces of its four bounding walls (wall centreline
      +/- thickness / 2); net floor area = clear x-extent x clear y-extent.
  - Nothing else moves; in particular no door/window is shifted to stay inside a room or a wall segment."""
H_SPEC_FIXES = (("whose centre lies within the room's clear extent", f"for which {ALONG_AXIS}"),        # R5
                ("with the door centre within the room's clear extent", f"where {ALONG_AXIS}"),       # R6, R7
                ("the model is then regenerated once.", "the model is then regenerated once.\n" + REGEN_TEXT))


def h_spec(text):
    """a rendered prompt (QoD or full-state GEO) -> the Probe H wording; every replaced phrase must occur"""
    for old, new in H_SPEC_FIXES:
        assert old in text, old
        text = text.replace(old, new)
    return text

TOOL_SPECS = [
    dict(name="get_building_summary",
         description=("Building overview of the PRE-EDIT model: storeys, number of elements per IFC class, and the "
                      "pre-existing FAILING check issues (BCF-style). Check instances that are not listed as issues "
                      "currently pass."),
         input_schema={"type": "object", "properties": {}, "additionalProperties": False}),
    dict(name="list_elements",
         description=("Page through the element ids of the PRE-EDIT model, optionally filtered by IFC class "
                      "(inheritance-aware, e.g. IfcWall, IfcDoor, IfcWindow, IfcSpace) and storey name. Items are "
                      "{id, ifc_class, storey}. Paged: {total, offset, returned, truncated, hasMore, nextOffset, items}; "
                      "limit <= 50; each response is capped at 20000 characters."),
         input_schema={"type": "object", "properties": {
             "ifc_class": {"type": "string", "description": "IFC class filter, e.g. IfcSpace"},
             "storey": {"type": "string", "description": "storey name filter"},
             "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 50},
             "offset": {"type": "integer", "minimum": 0, "default": 0}}, "additionalProperties": False}),
    dict(name="query_spatial_box",
         description=("Element ids whose axis-aligned bounding box intersects the closed 3D box "
                      "[xmin, xmax] x [ymin, ymax] x [zmin, zmax] (metres, world frame), optionally filtered by IFC "
                      "class. Items are {id, ifc_class, storey}; same paging and 20000-character cap as list_elements."),
         input_schema={"type": "object", "properties": {
             **{k: {"type": "number"} for k in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")},
             "ifc_class": {"type": "string"},
             "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 50},
             "offset": {"type": "integer", "minimum": 0, "default": 0}},
             "required": ["xmin", "ymin", "zmin", "xmax", "ymax", "zmax"], "additionalProperties": False}),
    dict(name="get_elements",
         description=("Full PRE-EDIT geometry and attributes of up to 50 elements by id (4 decimals, metres, world "
                      "frame). Walls: IsExternal, axis, centreline_x | centreline_y, spans_x | spans_y (centreline end "
                      "points along the axis), thickness, height. Doors / windows: axis (of the wall they sit in), "
                      "centre_x, centre_y (centre_y | centre_x lies on that wall's centreline), spans_x | spans_y, "
                      "width, height, sill. Spaces: ObjectType (ROOM | CORRIDOR), clear_x, clear_y (clear extent "
                      "between the inner wall faces), net_floor_area_m2. Every element: ifc_class, storey, bbox "
                      "{min, max}. Real models also return name, model, property sets and port locations. Unknown "
                      "ids are listed in unknown_ids; each response is capped at 20000 characters."),
         input_schema={"type": "object", "properties": {
             "element_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 50}},
             "required": ["element_ids"], "additionalProperties": False}),
    dict(name="get_related_elements",
         description=("Native IFC relationships of one PRE-EDIT element: IfcRelSpaceBoundary (space bounded_by wall / "
                      "wall bounds space, with the boundary description), IfcRelVoidsElement + IfcRelFillsElement "
                      "(reported as rel_type IfcRelVoidsElement+IfcRelFillsElement: wall hosts door/window / "
                      "door/window hosted_by wall), IfcRelConnectsPathElements (wall connects "
                      "wall, with this_end / other_end connection types ATSTART | ATEND | ATPATH); on real models also "
                      "IfcRelConnectsPorts, IfcRelContainedInSpatialStructure and IfcRelAggregates. Optional rel_types "
                      "filter. Items are {rel_type, relation, id, ifc_class, ...}; same paging and 20000-character cap."),
         input_schema={"type": "object", "properties": {
             "element_id": {"type": "string"},
             "rel_types": {"type": "array", "items": {"type": "string"}},
             "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 50},
             "offset": {"type": "integer", "minimum": 0, "default": 0}},
             "required": ["element_id"], "additionalProperties": False}),
]
# Probe H: get_related_elements also takes up to 50 element ids (one hop each, items grouped by source_id). Probe T's
# spec, signature and prompt text above stay the default (batched_rel=False), so its prompt hashes are unchanged.
# REL_DESCRIPTION defines the space-boundary description (bimkit.py:224-227 writes the space's side, keyed W/E/S/N).
REL_DESCRIPTION = "for space boundaries, `description` is the side of the space on which the wall lies (N, S, E or W)"
REL_BATCHED_SPEC = dict(
    name="get_related_elements",
    description=(TOOL_SPECS[-1]["description"].replace("Native IFC relationships of one PRE-EDIT element",
                                                       "Native IFC relationships (one hop) of up to 50 PRE-EDIT "
                                                       "elements, each item tagged with its source_id and grouped by "
                                                       "source in request order")
                 + f" Unknown ids are listed in unknown_ids; {REL_DESCRIPTION}."),
    input_schema={"type": "object", "properties": {
        "element_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 50},
        "rel_types": {"type": "array", "items": {"type": "string"}},
        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 50},
        "offset": {"type": "integer", "minimum": 0, "default": 0}},
        "required": ["element_ids"], "additionalProperties": False})
TOOL_SIGNATURES = {
    "get_building_summary": "get_building_summary()",
    "list_elements": "list_elements(ifc_class=None, storey=None, limit=50, offset=0)",
    "query_spatial_box": "query_spatial_box(xmin, ymin, zmin, xmax, ymax, zmax, ifc_class=None, limit=50, offset=0)",
    "get_elements": "get_elements(element_ids)",
    "get_related_elements": "get_related_elements(element_id, rel_types=None, limit=50, offset=0)",
}
TOOL_LINES = {
    "get_building_summary": "storeys, element counts per IFC class, pre-existing FAILING check issues",
    "list_elements": "paged element ids, optional IFC class / storey filter",
    "query_spatial_box": "paged element ids whose bounding box intersects a 3D box",
    "get_elements": "full geometry and attributes of up to 50 elements",
    "get_related_elements": "native IFC relationships of one element (space boundaries, hosted openings, wall joins)",
}

OUTPUT_TEXT = """OUTPUT: when you have finished querying, reply with ONE JSON object and nothing else:
{"notes": "<at most 3 short sentences>", "changed_checks": ["<family>:<subject id>", ...]}
List EVERY check instance whose pass/fail status after the edit differs from its status before the edit. Check
instances you do not list are taken as UNCHANGED. If you predict that nothing changes, return "changed_checks": []."""


def tool_specs(cond, batched_rel=False):
    names = P.tool_names(cond)
    return [REL_BATCHED_SPEC if batched_rel and t["name"] == "get_related_elements" else t
            for t in TOOL_SPECS if t["name"] in names]


def action_text(actions, aliases):
    """action list with element ids (aliases on procedural scenes)"""
    out = []
    for a in actions:
        d = {}
        for k, v in a.items():
            if k in ("guid", "host"):
                d["element" if k == "guid" else "host"] = aliases.get(v, v) if aliases else v
            else:
                d[k] = v
        out.append(json.dumps(d))
    return "\n".join(out)


def tools_text(cond, batched_rel=False):
    lines = ["QUERY TOOLS (every tool returns the PRE-EDIT model as JSON; element ids such as W01 are arbitrary labels; "
             "coordinates in metres, world frame, 4 decimals):"]
    for n in P.tool_names(cond):
        if batched_rel and n == "get_related_elements":
            lines.append("  - get_related_elements(element_ids, rel_types=None, limit=50, offset=0): native IFC "
                         f"relationships (one hop) of up to 50 elements, grouped by source element; {REL_DESCRIPTION}")
        else:
            lines.append(f"  - {TOOL_SIGNATURES[n]}: {TOOL_LINES[n]}")
    return "\n".join(lines)


def build_user_prompt(actions, cond, aliases, batched_rel=False):
    assert cond in T.CONDS, cond
    parts = ["TASK: The edit below will be applied to the IFC building model behind the query tools. Predict which "
             "automated check instances change status because of the edit (pass -> fail, fail -> pass). The model "
             "itself is not shown here: inspect the pre-edit model with the query tools.", "",
             "RULES CHECKED:", RULES_TEXT, "", CHECK_DEFS, "", OPS_SEMANTICS, "",
             PR.EDIT_HEADER, action_text(actions, aliases), "",
             tools_text(cond, batched_rel), "", OUTPUT_TEXT]
    return "\n".join(parts)


# ----------------------------------------------------------------------------- tool-argument schema
# Shared tool-argument schema boundary for Probe T (zero model calls).

# Every tool call from either runner passes through agent.loop.TracingEngine.call, which validates the arguments
# here against the condition's tool spec (agent.prompts.TOOL_SPECS input_schema) BEFORE the engine runs. The
# checks are exactly the JSON-schema keywords the specs use:
#   type object / string / integer / number / array, properties, required, additionalProperties: false,
#   minimum / maximum, items, minItems / maxItems.
# JSON booleans are never integers or numbers; numbers must be finite and within +/-1e9 (NaN / Infinity and
# overflowing integers are rejected with a bounded error, never an exception). The serialized
# arguments are capped at MAX_ARG_CHARS, and every error text is bounded (bounded()), so a tool error can never

# answers "unknown tool" exactly as before.
MAX_ARG_CHARS = 4000          # serialized tool arguments (the largest valid call, 50 ids, is far below this)
MAX_ERROR_CHARS = 300         # any error text returned to the model
MAX_ABS_NUMBER = 1e9          # numeric arguments (metres, paging): larger magnitudes are out of range


def bounded(text, n=MAX_ERROR_CHARS):
    s = str(text)
    return s if len(s) <= n else s[: n - 15] + "...[truncated]"


def _type_ok(v, t):
    if t == "object":
        return isinstance(v, dict)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and _in_range(v)
    if t == "array":
        return isinstance(v, list)
    if t == "boolean":
        return isinstance(v, bool)
    return False


def _in_range(v):
    """finite and within +/- MAX_ABS_NUMBER; a huge JSON integer never reaches a float conversion that overflows"""
    try:
        return math.isfinite(float(v)) and abs(v) <= MAX_ABS_NUMBER
    except (OverflowError, ValueError):
        return False


def _check(v, schema, path):
    t = schema.get("type")
    if t and not _type_ok(v, t):
        if t in ("number", "integer") and isinstance(v, (int, float)) and not isinstance(v, bool):
            return f"{path} must be a finite number within +/-{MAX_ABS_NUMBER:g}"
        return f"{path} must be of type {t}"
    if t == "integer" and not _in_range(v):
        return f"{path} must be within +/-{MAX_ABS_NUMBER:g}"
    if t in ("number", "integer"):
        if "minimum" in schema and v < schema["minimum"]:
            return f"{path} must be >= {schema['minimum']}"
        if "maximum" in schema and v > schema["maximum"]:
            return f"{path} must be <= {schema['maximum']}"
    if t == "array":
        if "minItems" in schema and len(v) < schema["minItems"]:
            return f"{path} must have at least {schema['minItems']} item(s)"
        if "maxItems" in schema and len(v) > schema["maxItems"]:
            return f"{path} must have at most {schema['maxItems']} items"
        for k, item in enumerate(v):
            err = _check(item, schema.get("items") or {}, f"{path}[{k}]")
            if err:
                return err
    if t == "object":
        props = schema.get("properties") or {}
        for r in schema.get("required") or []:
            if r not in v:
                return f"missing required argument '{r}'"
        if schema.get("additionalProperties") is False:
            extra = sorted(k for k in v if k not in props)
            if extra:
                return f"unexpected argument(s) {extra}"
        for k, sub in props.items():
            if k in v:
                err = _check(v[k], sub, k)
                if err:
                    return err
    return None


def _finite(obj):
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_finite(x) for x in obj.values())
    if isinstance(obj, list):
        return all(_finite(x) for x in obj)
    return True


def validate_tool_args(spec, args):
    """-> None if `args` satisfies the tool spec's input_schema, else a bounded error string"""
    if not isinstance(args, dict):
        return bounded(f"tool arguments must be a JSON object, got {type(args).__name__}")
    if not _finite(args):
        return "arguments contain a non-finite number (NaN / Infinity)"
    try:
        n = len(json.dumps(args, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as ex:
        return bounded(f"arguments are not JSON-serialisable: {ex}")
    if n > MAX_ARG_CHARS:
        return f"arguments too large ({n} > {MAX_ARG_CHARS} characters)"
    err = _check(args, spec["input_schema"], "arguments")
    return bounded(err) if err else None


def spec_for(cond, name, batched_rel=False):
    return next((t for t in tool_specs(cond, batched_rel) if t["name"] == name), None)


# ----------------------------------------------------------------------------- answer parser
CHECK_RE = re.compile(r"^([a-z_]+):(\S+)$")
FAMILIES = set(rules.FAMILIES)


class DuplicateKey(ValueError):
    pass


def _no_constant(name):
    raise ValueError(f"non-standard JSON constant {name}")      # NaN / Infinity / -Infinity are not JSON


def _no_dup_pairs(pairs):
    keys = [k for k, _ in pairs]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    if dup:
        raise DuplicateKey(f"duplicate key(s) {dup}")
    return dict(pairs)


_QUOTED = re.compile(r'"(?:[^"\\\n]|\\.)*"')           # a double-quoted span on one line


def _skip_container(text, i):
    """index just after the container opened at text[i] ('{' or '['), string-aware; len(text) if never closed"""
    stack, n, j, in_str = [], len(text), i, False
    while j < n:
        ch = text[j]
        if in_str:
            if ch == "\\":
                j += 2
                continue
            if ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if stack.pop() != ch or not stack:       # its matching close, or a closer of the wrong type, ends it
                return j + 1
        j += 1
    return n


def _top_level_objects(text):
    """every TOP-LEVEL JSON object in `text` -> [(start, end, obj, duplicate_error)]. The scanner tracks JSON
    container boundaries: a '{' or '[' that decodes as JSON is skipped as a whole (so an object nested in an array or
    in another object is never a candidate); one that does not decode opens a MALFORMED container, which is skipped
    up to its matching close (or to the end of the text if unclosed), so nothing inside a malformed outer envelope
    is a candidate either. Braces inside JSON strings do not count."""
    dec = json.JSONDecoder(parse_constant=_no_constant)
    strict = json.JSONDecoder(object_pairs_hook=_no_dup_pairs, parse_constant=_no_constant)
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i] == '"':                           # quoted prose: a bracket inside it never opens a container
            m = _QUOTED.match(text, i)
            i = m.end() if m else i + 1
            continue
        if text[i] not in "{[":
            i += 1
            continue
        try:
            obj, end = dec.raw_decode(text, i)
        except (ValueError, RecursionError, OverflowError):     # incl. JSONDecodeError and pathological nesting
            i = _skip_container(text, i)
            continue
        if isinstance(obj, dict):
            dup = None
            try:
                strict.raw_decode(text, i)
            except DuplicateKey as ex:
                dup = str(ex)
            out.append((i, end, obj, dup))
        i = end
    return out


def parse_answer(text, families=None):
    """-> dict(ok, error, changed[list], entry_errors[list of (raw, type)], notes).
    The FINAL answer is the LAST top-level JSON object that has a changed_checks key; an object with duplicate keys
    (anywhere inside it) is rejected (parse failure), as is a missing / non-list changed_checks. Entries that are
    not "<known family>:<id>" strings are kept in entry_errors with type "malformed" and scored as false positives;
    membership of the subject in the check universe is validated by the scorer."""
    out = dict(ok=False, error="", changed=[], entry_errors=[], notes="")
    if not text or not str(text).strip():
        out["error"] = "empty"
        return out
    text = str(text)
    try:
        cands = [c for c in _top_level_objects(text) if isinstance(c[2], dict) and "changed_checks" in c[2]]
    except (ValueError, RecursionError, OverflowError) as ex:   # one parse failure for this episode, never a crash
        out["error"] = f"json: {type(ex).__name__}"
        return out
    if not cands:
        out["error"] = "json: no top-level object with changed_checks"
        return out
    _, _, obj, dup = cands[-1]
    if dup:
        out["error"] = f"json: {dup} in the final answer object"
        return out
    if not isinstance(obj.get("changed_checks"), list):
        out["error"] = "missing changed_checks list"
        return out
    out["ok"], out["notes"] = True, str(obj.get("notes", ""))
    seen = []
    for e in obj["changed_checks"]:
        s_ = e.strip() if isinstance(e, str) else None
        mm = CHECK_RE.match(s_) if s_ else None
        if not mm or mm.group(1) not in (FAMILIES if families is None else families):
            out["entry_errors"].append((repr(e)[:200], "malformed"))
            continue
        if s_ not in seen:
            seen.append(s_)
    out["changed"] = seen
    return out


# ----------------------------------------------------------------------------- leakage checks
FORBIDDEN_ALWAYS = list(PR.FORBIDDEN_ALWAYS) + ["Pilot_RouteDistance", "Pilot_", "near_miss", "fan_end", "fan_side",
                                                "join_cut", "Probe T", "T-prep"]


def _name_hits(text, names):
    return [nm for nm in names if re.search(r"(?<![A-Za-z0-9_$\-])" + re.escape(nm) + r"(?![A-Za-z0-9_$\-])", text)]


def scene_secrets(f, sid):
    """native element names (+ the scene id) and every IfcRoot GlobalId of a procedural scene"""
    names = PR.original_names(f, sid)
    guids = sorted({e.GlobalId for e in f.by_type("IfcRoot")})
    return names, guids


def leakage_check_prompt(prompt, cond, secrets):
    names, guids = secrets
    bad = [f"original_name:{n}" for n in _name_hits(prompt, names)]
    bad += [f"guid:{g}" for g in guids if g in prompt]
    bad += [f"forbidden:{s}" for s in FORBIDDEN_ALWAYS if s in prompt]
    has_rel = "get_related_elements" in prompt
    if cond == "GEO-Query" and has_rel:
        bad.append("GEO_lists_get_related_elements")
    if cond == "REL-Query" and not has_rel:
        bad.append("REL_missing_get_related_elements")
    if "EVERY room (IfcSpace with ObjectType ROOM) is checked for route_distance" not in prompt:
        bad.append("missing:R7_every_room_statement")
    if "PRE-EDIT CHECK INVENTORY" in prompt or "| PASS" in prompt:
        bad.append("pass_inventory_present")
    return bad


def leakage_check_output(text, tool, secrets):
    """tool output in alias mode: no native names / scene id, no GlobalIds, no Pilot_* psets, no relation fields
    in get_elements"""
    names, guids = secrets
    bad = [f"original_name:{n}" for n in _name_hits(text, names)]
    bad += [f"guid:{g}" for g in guids if g in text]
    if "Pilot_" in text:
        bad.append("Pilot_pset")
    if tool == "get_elements":
        obj = json.loads(text)
        for el in obj.get("elements", []):
            hit = [k for k in P.RELATION_KEYS if k in el]
            if hit:
                bad.append(f"relation_field:{el.get('id')}:{hit}")
    return bad


# ----------------------------------------------------------------------------- answer extraction
# The intervention runs score the LAST top-level JSON answer that follows any visible prose; Probe H scores
# parse_answer on the raw final text.
_DEC = json.JSONDecoder()


def _decoded(text, i):
    try:
        return _DEC.raw_decode(text, i)
    except (ValueError, RecursionError, OverflowError):
        return None


def locate(text, key="changed_checks"):
    """-> None (no "key" in the text), ("ok", start, end) of the object holding the last "key", or
    ("broken", p, None) with p the position of that last "key" when no object holding it decodes"""
    text = str(text or "")
    p = text.rfind(f'"{key}"')
    if p < 0:
        return None
    k = text.rfind("{", 0, p)
    while k >= 0:
        d = _decoded(text, k)
        if d is not None and isinstance(d[0], dict) and d[1] > p:
            return "ok", k, d[1]
        k = text.rfind("{", 0, k)
    return "broken", p, None


def extract_answer(text, key="changed_checks"):
    """-> the object holding the last "key" (exact substring), the tail from that key when it is in no decodable
    object (a parse failure, never an earlier object), or `text` unchanged when the key does not occur"""
    loc = locate(text, key)
    if loc is None:
        return text
    kind, s, e = loc
    return str(text)[s:e] if kind == "ok" else str(text)[s:]


def answer_text(raw, families=None):
    """-> (text to score, answer_extracted, answer_recovered). answer_extracted: the scored text differs from the raw
    final text beyond surrounding whitespace (common: Qwen often writes prose before the JSON); answer_recovered: the
    parser fails on the raw text and succeeds on the extracted object."""
    if not isinstance(raw, str):
        return raw, False, False
    ext = extract_answer(raw)
    if ext.strip() == raw.strip():
        return raw, False, False
    return ext, True, (not parse_answer(raw, families)["ok"]) and parse_answer(ext, families)["ok"]


def visible_reasoning_chars(raw):
    """characters of plain text before the extracted answer object, with any other decodable JSON value removed and
    whitespace collapsed (P1's written reasoning); None when no answer object is located"""
    loc = locate(raw)
    if loc is None or loc[0] != "ok":
        return None
    pre, out, i = str(raw)[:loc[1]], [], 0
    while i < len(pre):
        d = _decoded(pre, i) if pre[i] in "{[" else None
        if d is not None and d[1] <= len(pre):
            i = d[1]
            continue
        out.append(pre[i])
        i += 1
    return len(" ".join("".join(out).split()))


def scoring_view(tr, families=None):
    """-> (trace with final_text = the extracted answer, dict(answer_extracted, answer_recovered)) for
    scoring.score.score_episode; status and everything else untouched"""
    text, extracted, recovered = answer_text(tr.get("final_text"), families)
    info = dict(answer_extracted=extracted, answer_recovered=recovered)
    return (dict(tr, final_text=text) if extracted else tr), info
