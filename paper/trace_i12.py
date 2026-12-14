"""I1 / I2 list and trace analyses, deterministic. The candidate list is a per-item prompt suffix
(prompts/the study design), not a tool: no tool result contains it, so "excluding the candidate tool's result"
changes nothing in trace_pointer.py's pointer-in-hand and is reported as such.

(5)  list size and quality per arm and cell: mean / median list size; recall = targets in the list / targets (truth
     flips on damaging items, near-miss target checks on controls); precision (damaging) = truth flips in the list /
     list size, mean over items and pooled.
(4b) every primary ITT miss flip (route_2hop / route_far damaging; unscoreable: every truth flip): in the list or not;
     if in the list, whether a delivered tool call (any role; there is no candidate tool) has the flip room / its
     egress door id in its arguments or result (as a JSON string), and, stricter, in its arguments.
(4c) I2: for every route_distance target of the 64 items (damaging flips, control target checks), does a
     route_distance read path of each compiled table, followed from the room on the pre-edit model, reach the
     room's route corridor? Damaging items: the bank's decisive corridor. Controls (no decisive inputs in the bank):
     the CORRIDOR spaces bounded by a room wall that hosts a door, from the pre-edit model (the same rule is checked
     against the bank on the damaging items: corridor_mismatch_with_bank). And how often the run's I2 list contained the flipped check ids.

Usage (repo root; needs ifcopenshell for (4c): the analysis environment's python):
  python -I paper/trace_i12.py <flip_hosts.json> <items.json> <bank dir[,...]> <traces dir>
         <scores.csv> <out.json> [--model=sonnet]   (default qwen: data/candidate_lists/candidates_I2_<model>.json, data/rule_maps/<model>.json)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv, json, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.stats import frontier as F

PILOT = HERE.parent              # repository root: bank paths are relative to it
LISTS = dict(I1=PILOT / "data/candidate_lists/candidates_I1.json",
             I2=PILOT / "data/candidate_lists/candidates_I2_qwen.json")
TABLES = PILOT / "data/rule_maps/qwen.json"


def use_model(model):
    """the I2 list and compile tables of one model (I1's list is model-independent); default qwen"""
    global TABLES
    LISTS["I2"] = PILOT / f"data/candidate_lists/candidates_I2_{model}.json"
    TABLES = PILOT / f"data/rule_maps/{model}.json"
PRIMARY_KINDS = ("route_2hop", "route_far")


def load_items(items_json, bank_dirs):
    out = {}
    for e in json.load(open(items_json, encoding="utf-8")):
        iid = e["episode_id"]
        rec = json.loads(F.bank_path(bank_dirs, iid.split("__")[0]).read_text(encoding="utf-8"))
        g2a = {v["guid"]: a for a, v in json.loads((PILOT / rec["alias_file"]).read_text(encoding="utf-8")).items()}
        if rec["role"] == "damaging":
            targets = list(rec["status_changes_alias"])
        else:
            targets = [f'{c.split(":", 1)[0]}:{g2a[c.split(":", 1)[1]]}' for c in rec["target_checks"]]
        out[iid] = dict(rec=rec, role=rec["role"], kind=rec["kind"], targets=targets)
    return out


def cells(it):
    k = it["kind"]
    return ([k, "primary"] if k in PRIMARY_KINDS else [k]) + (["controls"] if it["role"] == "control" else [])


def list_quality(items, lists):
    out = {}
    for arm, L in lists.items():
        acc = {}
        for iid, it in items.items():
            cand = set(L["items"][iid]["candidates"])
            for c in cells(it):
                acc.setdefault(c, []).append((len(cand), len(set(it["targets"]) & cand), len(it["targets"]),
                                              it["role"] == "damaging"))
        out[arm] = {c: dict(n_items=len(v), size_mean=round(st.mean(x[0] for x in v), 1),
                            size_median=st.median(x[0] for x in v), targets_in_list=sum(x[1] for x in v),
                            targets=sum(x[2] for x in v), recall=round(sum(x[1] for x in v) / sum(x[2] for x in v), 3),
                            **(dict(precision_mean=round(st.mean(x[1] / x[0] for x in v), 4),
                                    precision_pooled=round(sum(x[1] for x in v) / sum(x[0] for x in v), 4))
                               if all(x[3] for x in v) else {}))
                    for c, v in acc.items()}
    return out


def calls(tr):
    return [(json.dumps(c.get("args"), ensure_ascii=False), c.get("result") or "")
            for c in tr.get("tool_calls") or [] if c.get("delivered")]


def offered_misses(items, lists, fh, traces, scores_csv):
    acc = {}
    for r in csv.DictReader(open(scores_csv, encoding="utf-8", newline="")):
        arm, iid = r["arm"], r["item_episode_id"]
        if arm not in lists or iid not in items or r["role"] != "damaging" or r["kind"] not in PRIMARY_KINDS:
            continue
        missed = set(r["missed_ids"].split()) if r["scoreable"] == "True" else set(items[iid]["targets"])
        if not missed:
            continue
        cand = set(lists[arm]["items"][iid]["candidates"])
        cs = calls(json.loads(traces[r["episode_id"]].read_text(encoding="utf-8")))
        for m in sorted(missed):
            h = fh[r["edit"]][m]
            room, door = f'"{h["room"]}"', f'"{h["door"]}"'
            row = dict(in_list=m in cand,
                       room_args_or_result=any(room in a or room in res for a, res in cs),
                       door_args_or_result=any(door in a or door in res for a, res in cs),
                       room_args=any(room in a for a, _ in cs), door_args=any(door in a for a, _ in cs))
            for c in (r["kind"], "primary"):
                acc.setdefault(arm, {}).setdefault(c, []).append(row)
    out = {}
    for arm, by in acc.items():
        out[arm] = {}
        for c, rows in by.items():
            inl = [x for x in rows if x["in_list"]]
            out[arm][c] = dict(missed_flips=len(rows), missed_not_in_list=len(rows) - len(inl),
                               missed_in_list=len(inl),
                               **{k: sum(x[k] for x in inl) for k in ("room_args_or_result", "door_args_or_result",
                                                                       "room_args", "door_args")},
                               room_and_door_args_or_result=sum(x["room_args_or_result"] and x["door_args_or_result"]
                                                                for x in inl),
                               room_and_door_args=sum(x["room_args"] and x["door_args"] for x in inl))
    return out


def i2_corridor_reach(items, lists):
    from bimforesight.conditions import relation_list as CA
    rec = json.loads(TABLES.read_text(encoding="utf-8"))
    tables = rec["tables"]
    by, mism = {}, []
    for iid, it in items.items():
        r = it["rec"]
        g = CA.PreEditGraph(r["baseline"], r["alias_file"])
        cand = set(lists["I2"]["items"][iid]["candidates"])
        for t in it["targets"]:
            fam, room = t.split(":", 1)
            if fam != "route_distance":
                continue
            walls = [j for rt, rel, j in g.edges[room] if rel == "bounded_by" and g.cls[j] == "IfcWall"
                     and any(rel2 == "hosts" and g.cls[k] == "IfcDoor" for _, rel2, k in g.edges[j])]
            cor = {k for w in walls for _, rel, k in g.edges[w] if rel == "bounds" and g.otype.get(k) == "CORRIDOR"}
            if it["role"] == "damaging":
                dec = [x for x in r["decisive_inputs"].values() if x["check_alias"] == t][0]["direct_inputs_alias"]
                bank = {x for x in dec if x.startswith("S") and x != room}
                if bank != cor:
                    mism.append(f"{iid} {t}: model corridor {sorted(cor)} vs bank {sorted(bank)}")
                cor = bank                                 # the decisive corridor where the bank names it
            reach = [any(set().union(*(g.reach(room, p) for p in CA.read_paths(tb).get("route_distance", ()))) & {c}
                         for c in cor) for tb in tables]
            row = dict(per_table=reach, any=any(reach), in_list=t in cand)
            for c in cells(it):
                by.setdefault(c, []).append(row)
    out = {c: dict(targets=len(v), corridor_reached_by_table=[sum(x["per_table"][k] for x in v)
                                                              for k in range(len(tables))],
                   corridor_reached_by_any=sum(x["any"] for x in v), target_in_I2_list=sum(x["in_list"] for x in v))
           for c, v in by.items()}
    return dict(tables_sha256=rec["tables_sha256"], n_tables=len(tables), by_cell=out,
                corridor_mismatch_with_bank=mism)


def main(flip_hosts, items_json, bank_dirs, trace_dir, scores_csv, out_path):
    items = load_items(items_json, bank_dirs)
    lists = {a: json.loads(p.read_text(encoding="utf-8")) for a, p in LISTS.items()}
    assert all(set(items) <= set(L["items"]) for L in lists.values())
    fh = json.load(open(flip_hosts, encoding="utf-8"))
    traces = {p.stem: p for p in Path(trace_dir).rglob("*.json") if "infra_failed" not in p.parts and "traces" in p.parts}
    out = dict(note="the candidate list is a prompt suffix, not a tool: no tool result contains it",
               list_quality=list_quality(items, lists),
               offered_misses=offered_misses(items, lists, fh, traces, scores_csv),
               i2_corridor_reach=i2_corridor_reach(items, lists))
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    use_model(next((a.split("=", 1)[1] for a in sys.argv[7:] if a.startswith("--model=")), "qwen"))
    main(*sys.argv[1:7])
