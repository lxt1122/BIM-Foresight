"""Exploration breadth on the primary items, from tool-call ARGUMENTS
only (never reasoning text, never results). Per arm and cell (route_2hop, route_far):
  - flip_room_named / door_named: share of (episode, truth flip) pairs in which some tool call's arguments name the
    flip room / its egress door (flip_hosts: the bank's decisive inputs); also split by hit and miss (ITT: every flip
    of an unscoreable episode is a miss). On route_2hop each episode has one flip, so these are episode shares;
  - spaces_named / doors_named: mean number of distinct IfcSpace / IfcDoor ids in the arguments per episode (the class
    from the item's alias map).
Episodes: the final rows of each arm's scores.csv on the 64-item subset (A0: the repeats compare_arms uses).

Usage (repo root): python -I paper/trace_breadth.py <flip_hosts.json> <items.json>
       <bank dir[,...]> <traces dir[,...]> <out.json> <ARM>=<scores.csv[,...]> ..."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.stats import frontier as F

PILOT = HERE.parent              # repository root: bank paths are relative to it
CELLS = ("route_2hop", "route_far")


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def named_ids(tr):
    out = set()
    for c in tr.get("tool_calls") or []:
        out |= set(strings(c.get("args")))
    return out


def share(n, d):
    return dict(n=n, of=d, share=round(n / d, 3) if d else None)


def main(flip_hosts, items_json, bank_dirs, trace_dirs, out_path, sources):
    fh = json.load(open(flip_hosts, encoding="utf-8"))
    keep = {e["episode_id"] for e in json.load(open(items_json, encoding="utf-8"))}
    traces = {p.stem: p for d in trace_dirs.split(",") for p in Path(d).rglob("*.json")
              if "traces" in p.parts and "infra_failed" not in p.parts}
    cls = {}
    res = {}
    for arm, src in sources.items():
        eps, flips = {c: [] for c in CELLS}, {c: [] for c in CELLS}
        for s in src.split(","):
            for r in csv.DictReader(open(s, encoding="utf-8", newline="")):
                if r["arm"] != arm or r["item_episode_id"] not in keep or r["role"] != "damaging" \
                        or r["kind"] not in CELLS:
                    continue
                edit = r["edit"]
                if edit not in cls:
                    rec = json.loads(F.bank_path(bank_dirs, edit).read_text(encoding="utf-8"))
                    cls[edit] = {a: v["ifc_class"] for a, v in json.loads(
                        (PILOT / rec["alias_file"]).read_text(encoding="utf-8")).items()}
                tr = json.loads(traces[r["episode_id"]].read_text(encoding="utf-8"))
                ids = named_ids(tr)
                eps[r["kind"]].append((sum(cls[edit].get(i) == "IfcSpace" for i in ids),
                                       sum(cls[edit].get(i) == "IfcDoor" for i in ids)))
                missed = set(r["missed_ids"].split()) if r["scoreable"] == "True" else set(fh[edit])
                for chk, h in fh[edit].items():
                    flips[r["kind"]].append(dict(hit=chk not in missed, room=h["room"] in ids, door=h["door"] in ids))
        res[arm] = {}
        for c in CELLS:
            fl = flips[c]
            row = dict(n_episodes=len(eps[c]), n_flips=len(fl),
                       flip_room_named=share(sum(x["room"] for x in fl), len(fl)),
                       door_named=share(sum(x["door"] for x in fl), len(fl)),
                       spaces_named_mean=round(st.mean(x[0] for x in eps[c]), 1),
                       doors_named_mean=round(st.mean(x[1] for x in eps[c]), 1))
            for lab, sel in (("hit", [x for x in fl if x["hit"]]), ("miss", [x for x in fl if not x["hit"]])):
                row[lab] = dict(n_flips=len(sel), flip_room_named=share(sum(x["room"] for x in sel), len(sel)),
                                door_named=share(sum(x["door"] for x in sel), len(sel)))
            res[arm][c] = row
    out = dict(note="tool-call arguments only; unit for the shares: (episode, truth flip); ITT", arms=res)
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6], dict(a.split("=", 1) for a in sys.argv[6:]))
