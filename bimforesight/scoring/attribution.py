"""Missed-flip attribution from the tool outputs the agent actually received.

Only DELIVERED tool results count (the result reached a later model turn). Per missed true flip c:
  strict acquisition miss   some element of transitive_inputs(c) was never returned by a delivered get_elements;
  lenient acquisition miss  some element of direct_inputs(c) was never observed (delivered get_elements,
                            list_elements or query_spatial_box ids);
  field acquisition miss    some decisive FIELD was never delivered: for every element of direct_inputs(c) and every
                            edited element, the fields `field_witness` lists for its class must appear in a delivered
                            get_elements record of that element;
  post-acquisition miss     (strict witness) every transitive input was fetched, yet c was missed.
"""
from __future__ import annotations

import json

# field-level witness: the fields of a get_elements record a check reads, per element class 
FIELD_WITNESS = {
    "IfcSpace": (("clear_x",), ("clear_y",)),
    "IfcDoor": (("centre_x",), ("centre_y",), ("width",), ("spans_x", "spans_y")),
    "IfcWindow": (("centre_x",), ("centre_y",), ("width",), ("spans_x", "spans_y")),
    "IfcWall": (("thickness",), ("centreline_x", "centreline_y"), ("spans_x", "spans_y")),
}


def _loads(text):
    try:
        obj = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def delivered_calls(trace):
    """calls whose result reached the model (all calls for an untracked synthetic trace)"""
    calls = trace.get("tool_calls") or []
    if not trace.get("delivery_tracking"):
        return list(calls)
    return [c for c in calls if c.get("delivered")]


def acquisition_sets(trace):
    """-> (fetched ids, observed ids, related ids, records {id: delivered get_elements record})"""
    fetched, listed, related, records = set(), set(), set(), {}
    for c in delivered_calls(trace):
        obj = _loads(c.get("result"))
        if obj is None:
            continue
        if c["name"] == "get_elements":
            for r in obj.get("elements") or []:
                if isinstance(r, dict) and r.get("id"):
                    fetched.add(r["id"])
                    records.setdefault(r["id"], r)
        elif c["name"] in ("list_elements", "query_spatial_box"):
            listed |= {x.get("id") for x in obj.get("items") or [] if isinstance(x, dict) and x.get("id")}
        elif c["name"] == "get_related_elements":
            related |= {x.get("id") for x in obj.get("items") or [] if isinstance(x, dict) and x.get("id")}
    return fetched, fetched | listed, related, records


def _class_of(alias, records):
    r = records.get(alias)
    if r and r.get("ifc_class"):
        return r["ifc_class"]
    return {"W": "IfcWall", "D": "IfcDoor", "G": "IfcWindow", "S": "IfcSpace"}.get(str(alias)[:1])


def fields_ok(record, cls, table=None):
    """the delivered get_elements record holds every decisive field of its class (one of each alternative group)"""
    if record is None:
        return False
    return all(any(k in record for k in alts) for alts in (FIELD_WITNESS if table is None else table).get(cls, ()))


def attribute(missed, rec, trace, field_witness=None):
    """{missed check alias: dict(strict_acquisition, lenient_acquisition, field_acquisition, post_acquisition, ...)}"""
    fetched, observed, related, records = acquisition_sets(trace)
    by_alias = {d["check_alias"]: d for d in rec["decisive_inputs"].values()}
    edited = [x.get("element") for x in rec.get("actions_alias") or [] if x.get("element")]
    out = {}
    for c in missed:
        d = by_alias[c]
        miss_t = [x for x in d["transitive_inputs_alias"] if x not in fetched]
        miss_d = [x for x in d["direct_inputs_alias"] if x not in observed]
        need = sorted(set(d["direct_inputs_alias"]) | set(edited))
        miss_f = [x for x in need if not fields_ok(records.get(x), _class_of(x, records), field_witness)]
        out[c] = dict(strict_acquisition=bool(miss_t), lenient_acquisition=bool(miss_d),
                      field_acquisition=bool(miss_f), post_acquisition=not miss_t, unfetched_transitive=miss_t,
                      unobserved_direct=miss_d, undelivered_fields=miss_f)
    return out
