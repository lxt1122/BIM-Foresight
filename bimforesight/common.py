"""Shared constants, paths and small I/O helpers.

Paths stored inside data files (bank records, plans, alias references) are relative to the repository root and use
forward slashes, for example ``data/mr48/bank/H02_route_2hop.json``. ``at`` turns them into absolute paths.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PKG = Path(__file__).resolve().parent                # bimforesight/
ROOT = PKG.parent                                    # repository root
DATA = ROOT / "data"
PROMPTS_DIR = ROOT / "prompts"

SEED = 20261201          # generator seed of every MR48 building (Probe H and the HX extension)
T_TAG = "probeT"         # scene tag of the Probe T buildings
CONDS = ("GEO-Query", "REL-Query")
MAX_TURNS = 30
CHAR_CAP = 20_000        # largest tool result in characters
PAGE_MAX = 50            # page size of list_elements / query_spatial_box / get_related_elements


def stable_int(*parts) -> int:
    """Deterministic integer from strings (Python's hash() is salted per process)."""
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:12], 16)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p) -> str:
    """path relative to the repository root (posix); absolute posix path outside it"""
    try:
        return Path(p).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


def at(relpath: str) -> Path:
    return ROOT / relpath


def dump(path, obj, compact=False) -> None:
    """atomic JSON write: a temp file in the same directory, then os.replace"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(obj, separators=(",", ":"), default=str) if compact else json.dumps(obj, indent=1, default=str)
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path, txt: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8", newline="\n")


def jnorm(obj):
    """JSON round trip (tuples -> lists, int keys -> str) for exact structural comparison"""
    return json.loads(json.dumps(obj, default=str))


def universe(f):
    """sorted GlobalIds of the queryable universe (walls, doors, windows, spaces) of an open IFC"""
    from bimforesight.agent.tools import PROCEDURAL_CLASSES
    return sorted(e.GlobalId for cls in PROCEDURAL_CLASSES for e in f.by_type(cls))


def load_aliases(alias_file):
    """alias table {alias: {guid, name, ifc_class}} -> {guid: alias}"""
    return {v["guid"]: a for a, v in load(at(alias_file)).items()}
