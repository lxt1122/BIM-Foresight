"""Reply parsers of the full-state pilots (reply schema {"notes", "changes": [{check_id, before, after}]}).

The JSON object is the fenced ```json {..}``` block, else the span from the first '{' to the last '}'. A check that
the reply does not list is read as unchanged by the scorers.
"""
from __future__ import annotations

import json
import re

STATUSES = ("absent", "pass", "fail")
# check families created with a new opening, addressed as "<family>:NEW_<i>" (i = 1-based create_opening index)
NEW_FAMS = {"door": ["door_width", "opening_fit"], "window": ["opening_fit"]}


def _object(text, out):
    if not text:
        out["error"] = "empty"
        return None
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    cand = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    try:
        obj = json.loads(cand)
    except Exception as ex:  # noqa: BLE001
        out["error"] = f"json: {ex}"
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("changes"), list):
        out["error"] = "missing changes list"
        return None
    out["ok"], out["notes"] = True, str(obj.get("notes", ""))
    return obj


def parse(text, res_before, actions):
    """Plan-view pilots (three-room, scale, decoy). res_before = pre-edit check ids; actions = the edit's action
    list. -> dict(ok, error, changes {check_id: (before, after)}, entry_errors [..], notes)"""
    out = dict(ok=False, error="", changes={}, entry_errors=[], notes="")
    obj = _object(text, out)
    if obj is None:
        return out
    kinds = [a.get("kind", "window").lower() for a in actions if a.get("op") == "create_opening"]
    for e in obj["changes"]:
        if not isinstance(e, dict):
            out["entry_errors"].append(f"not an object: {e!r}")
            continue
        cid, b, a = str(e.get("check_id", "")), str(e.get("before", "")).lower(), str(e.get("after", "")).lower()
        if b not in STATUSES or a not in STATUSES:
            out["entry_errors"].append(f"bad status: {e}")
            continue
        mm = re.fullmatch(r"([a-z_]+):NEW_(\d+)", cid)
        if mm:
            i = int(mm.group(2))
            if not (1 <= i <= len(kinds)) or mm.group(1) not in NEW_FAMS.get(kinds[i - 1], []):
                out["entry_errors"].append(f"invalid NEW id: {cid}")
                continue
        elif cid not in res_before:
            out["entry_errors"].append(f"unknown check id: {cid}")
            continue
        if cid in out["changes"]:
            out["entry_errors"].append(f"duplicate: {cid}")
        out["changes"][cid] = (b, a)
    return out


def parse_3d(text, inventory_ids):
    """Multi-layer pilot: no check is created or removed, so every listed id must be a pre-edit check id."""
    out = dict(ok=False, error="", changes={}, entry_errors=[], notes="")
    obj = _object(text, out)
    if obj is None:
        return out
    inv = set(inventory_ids)
    for e in obj["changes"]:
        if not isinstance(e, dict):
            out["entry_errors"].append(f"not an object: {e!r}")
            continue
        cid, b, a = str(e.get("check_id", "")), str(e.get("before", "")).lower(), str(e.get("after", "")).lower()
        if b not in STATUSES or a not in STATUSES:
            out["entry_errors"].append(f"bad status: {e}")
            continue
        if cid not in inv:
            out["entry_errors"].append(f"unknown check id: {cid}")
            continue
        if cid in out["changes"]:
            out["entry_errors"].append(f"duplicate: {cid}")
        out["changes"][cid] = (b, a)
    return out
