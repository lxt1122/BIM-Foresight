"""Compare two JSON documents number by number.

  python supplementary/same_numbers.py NEW.json SHIPPED.json [--ignore KEY ...]

Every numeric, boolean and null leaf must be equal at the same path (floats to 1e-9), and both documents must have the
same key paths. Text leaves are not compared (they hold file names and labels, not results). Exit status 1 on any
difference. `differences` is the function the supplementary scripts and tests call.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def _same(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str)
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b or a == b and type(a) is type(b)
    return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(b)))


def differences(new, shipped, ignore=()):
    """-> list of differences between two parsed JSON documents (empty = same numbers). `ignore` = key names whose
    subtrees are skipped (for example the input-file names)."""
    def keep(p):
        return not any(f"/{k}/" in p + "/" or f"/{k}[" in p for k in ignore)
    a = {p: v for p, v in leaves(new) if keep(p)}
    b = {p: v for p, v in leaves(shipped) if keep(p)}
    out = [f"only in new: {p}" for p in a if p not in b] + [f"only in shipped: {p}" for p in b if p not in a]
    out += [f"{p}: {a[p]!r} != {b[p]!r}" for p in a if p in b and not _same(a[p], b[p])]
    return out


def check(new, shipped_path, label=None, ignore=(), ref=None):
    """print a one-line verdict for `new` against the shipped JSON file (or an already parsed `ref`);
    -> number of differences"""
    ref = json.loads(Path(shipped_path).read_text(encoding="utf-8")) if ref is None else ref
    bad = differences(new, ref, ignore)
    name = label or Path(shipped_path).name
    print(f"{name}: {'same numbers' if not bad else f'{len(bad)} differences'}")
    for d in bad[:20]:
        print("  ", d)
    return len(bad)


def main(argv):
    ignore = argv[argv.index("--ignore") + 1:] if "--ignore" in argv else []
    args = argv[:argv.index("--ignore")] if "--ignore" in argv else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    new = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    return 1 if check(new, args[1], ignore=ignore) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
