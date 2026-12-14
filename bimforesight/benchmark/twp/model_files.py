"""Configured real-model files (path and sha256) and their golden tool outputs."""
from __future__ import annotations

from bimforesight import common as T

import hashlib
import importlib
import sys
from pathlib import Path

REGISTRY = {"tuwien": "tuwien.engine_tw"}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve(cfg, key):
    """-> dict(key, path, source, sha256, problems): the prepared IFC to use, or problems"""
    ent = (cfg.get("real_models") or {}).get(key)
    out = dict(key=key, path=None, source=None, sha256=None, problems=[])
    if ent is None:
        out["problems"].append(f"{key}: not configured in vllm_config.json real_models")
        return out
    cands = [("config", Path(ent["path"]))] + ([("local", T.ROOT / ent["local_path"])] if ent.get("local_path") else [])
    hit = next(((s, p) for s, p in cands if p.is_file()), None)
    if hit is None:
        out["problems"].append(f"{key}: prepared IFC not found at {', '.join(str(p) for _, p in cands)}")
        return out
    out["source"], out["path"] = hit[0], str(hit[1])
    out["sha256"] = _sha(hit[1])
    if out["sha256"] != ent["sha256"]:
        out["problems"].append(f"{key}: sha256 {out['sha256']} != configured {ent['sha256']} ({hit[1]})")
    return out


def model_path(cfg, key):
    """the resolved prepared IFC; raises on any problem (materialize_tw uses this)"""
    r = resolve(cfg, key)
    if r["problems"]:
        raise RuntimeError("; ".join(r["problems"]))
    return Path(r["path"])


def golden(key, path):
    return importlib.import_module(REGISTRY[key]).golden(path)


def env_report(cfg):
    rep = {}
    for key, ent in sorted((cfg.get("real_models") or {}).items()):
        r = resolve(cfg, key)
        r["required"] = bool(ent.get("required"))
        r["golden"] = None
        if not r["problems"]:
            try:
                r["golden"] = golden(key, r["path"])
            except Exception as ex:  # noqa: BLE001  (reported, then compared below)
                r["problems"].append(f"{key}: golden outputs failed: {type(ex).__name__}: {ex}"[:400])
        rep[key] = r
    return rep


def compare(cfg, report, want):
    """-> ['<key>:<call>' | '<key>: <problem>'] differences between the reported golden outputs and `want`"""
    out = []
    for key in sorted(set(want) | set(report)):
        r = report.get(key)
        if r is None:
            out.append(f"{key}: in the golden file but not configured")
            continue
        if r["problems"]:
            if r["required"]:
                out += r["problems"]
            continue
        if key not in want:
            continue                       # a model with no golden yet: recorded in the report, nothing to compare
        got, exp = r["golden"] or {}, want[key]
        out += [f"{key}:{k}" for k in sorted(set(got) | set(exp)) if got.get(k) != exp.get(k)]
    return out
