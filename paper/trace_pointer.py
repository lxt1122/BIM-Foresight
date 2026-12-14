"""Deterministic trace analyses of beyond-1-hop misses, from the tool results only.

(a) Pointer in hand (main text). For each primary ITT miss (route_2hop / route_far damaging episode with a missed
    truth flip, or unscoreable: then every truth flip is missed): "pointer in hand" if, for any missed flip, a delivered
    tool call of the episode (every role, so M2's critic counts) delivered the flip room's id or the id of the wall
    that hosts the room's egress door, by the tool-delivery fields of cot_review_p12_codes.csv:
      room_fetched                get_elements returned the flip room;
      host_wall_fetched           get_elements returned the host wall;
      host_wall_related_queried   get_related_elements was called on the host wall;
      corridor_related_returned   get_related_elements on the flip room's corridor returned the host wall.
    On route_2hop these four reproduce the codes CSV episode for episode (the CSV counts flips on route_far). Otherwise
    "no pointer". The flip room is the check's subject, its egress door and corridor the bank's decisive direct inputs,
    the host wall that door's hosted_by relation on the pre-edit model (the relation get_related_elements returns).
    id_in_any_result (side column, not the measure): the room or host wall id occurs as a JSON string in any delivered
    result. It is almost always true, because list_elements, query_spatial_box and wall joins list the host wall.
(b) Answer lost (appendix). Per arm, the unscoreable episodes, split by whether a truth flip's subject id (for these
    items the flip room) occurs as a word anywhere in the episode's reasoning text. Controls have no flip. This is the
    only place where reasoning text is read.

Usage (from the repository root):
  hosts (needs ifcopenshell: run with the analysis environment's python):
    python -I paper/trace_pointer.py hosts <items.json> <bank dir[,bank dir]> <out flip_hosts.json>
  run (stdlib only):
    python -I paper/trace_pointer.py run <flip_hosts.json> <items.json> <bank dir[,...]> <traces dir[,...]> <out prefix>
           <ARM>=<scores.csv[,...]> ...
  writes <out prefix>_episodes.csv (one row per primary miss and per unscoreable episode) and <out prefix>.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import csv, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from bimforesight.stats import frontier as F

PRIMARY_KINDS = ("route_2hop", "route_far")


def item_ids(items_json):
    return {e["episode_id"] for e in json.load(open(items_json, encoding="utf-8"))}


def hosts(items_json, bank_dirs, out):
    from bimforesight.conditions import relation_list as CA
    res = {}
    for iid in sorted(item_ids(items_json)):
        edit = iid.split("__")[0]
        rec = json.loads(F.bank_path(bank_dirs, edit).read_text(encoding="utf-8"))
        if rec["role"] != "damaging" or rec["kind"] not in PRIMARY_KINDS:
            continue
        g = CA.PreEditGraph(rec["baseline"], rec["alias_file"])
        flips = {}
        for v in rec["decisive_inputs"].values():
            room = v["check_alias"].split(":", 1)[1]
            doors = [x for x in v["direct_inputs_alias"] if x.startswith("D")]
            corridors = [x for x in v["direct_inputs_alias"] if x.startswith("S") and x != room]
            assert len(doors) == 1 and len(corridors) == 1, (edit, v)
            walls = [j for _, rel, j in g.edges[doors[0]] if rel == "hosted_by"]
            assert len(walls) == 1, (edit, doors, walls)
            flips[v["check_alias"]] = dict(room=room, door=doors[0], corridor=corridors[0], host_wall=walls[0])
        assert set(flips) == set(rec["status_changes_alias"]), edit
        res[edit] = flips
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(res)} primary items -> {out}")


def delivered(tr):
    """-> (ids returned by get_elements, {get_related_elements source id: ids it returned}, all delivered result text)"""
    got, rel, text = set(), {}, []
    for c in tr.get("tool_calls") or []:
        if not c.get("delivered"):
            continue
        text.append(c.get("result") or "")
        try:
            j = json.loads(c.get("result") or "")
        except ValueError:
            continue
        if not isinstance(j, dict):
            continue
        if c["name"] == "get_elements":
            got |= {e.get("id") for e in j.get("elements") or [] if isinstance(e, dict)}
        elif c["name"] == "get_related_elements":
            for s in (c.get("args") or {}).get("element_ids") or []:
                rel.setdefault(s, set())
            for i in j.get("items") or []:
                if isinstance(i, dict) and i.get("source_id") in rel:
                    rel[i["source_id"]].add(i.get("id"))
    return got, rel, "\n".join(text)


FIELDS = ("room_fetched", "host_wall_fetched", "host_wall_related_queried", "corridor_related_returned")


def rate(n, d):
    return dict(n=n, of=d, rate=round(n / d, 3) if d else None)


def run(flip_hosts, items_json, bank_dirs, trace_dirs, prefix, sources):
    fh = json.load(open(flip_hosts, encoding="utf-8"))
    keep = item_ids(items_json)
    paths = {p.stem: p for d in trace_dirs.split(",") for p in Path(d).rglob("*.json") if "infra_failed" not in p.parts}
    rows = []
    for arm, src in sources.items():
        for s in src.split(","):
            for r in csv.DictReader(open(s, encoding="utf-8", newline="")):
                if r["arm"] != arm or r["item_episode_id"] not in keep:
                    continue
                scoreable = r["scoreable"] == "True"
                prim = r["role"] == "damaging" and r["kind"] in PRIMARY_KINDS
                missed = set(r["missed_ids"].split()) if scoreable else set(
                    json.loads(F.bank_path(bank_dirs, r["edit"]).read_text(encoding="utf-8"))["status_changes_alias"])
                if not ((prim and missed) or not scoreable):
                    continue
                tr = json.loads(paths[r["episode_id"]].read_text(encoding="utf-8"))
                assert tr["episode_id"] == r["episode_id"]
                row = dict(episode_id=r["episode_id"], arm=arm, item_episode_id=r["item_episode_id"],
                           arm_repeat=r["arm_repeat"], role=r["role"], kind=r["kind"], scoreable=scoreable,
                           primary_miss=bool(prim and missed), missed_flips=" ".join(sorted(missed)))
                if prim and missed:
                    got, rel, text = delivered(tr)
                    f = [fh[r["edit"]][m] for m in sorted(missed)]
                    row.update(room_fetched=any(x["room"] in got for x in f),
                               host_wall_fetched=any(x["host_wall"] in got for x in f),
                               host_wall_related_queried=any(x["host_wall"] in rel for x in f),
                               corridor_related_returned=any(x["host_wall"] in rel.get(x["corridor"], ()) for x in f))
                    row["pointer_in_hand"] = any(row[k] for k in FIELDS)
                    row["id_in_any_result"] = any(f'"{x[k]}"' in text for x in f for k in ("room", "host_wall"))
                if not scoreable:
                    subj = {m.split(":", 1)[1] for m in missed}
                    reasoning = "\n".join(t.get("reasoning") or "" for t in tr.get("turns") or [])
                    row["flip_id_in_reasoning"] = (any(re.search(rf"\b{re.escape(x)}\b", reasoning) for x in subj)
                                                   if subj else None)
                    row["final_content_empty"] = not (tr.get("final_text") or "").strip()
                rows.append(row)
    cols = ["episode_id", "arm", "item_episode_id", "arm_repeat", "role", "kind", "scoreable", "primary_miss",
            "missed_flips", *FIELDS, "pointer_in_hand", "id_in_any_result", "flip_id_in_reasoning",
            "final_content_empty"]
    with open(f"{prefix}_episodes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: (x["arm"], x["episode_id"])))
    out = dict(pointer_in_hand={}, answer_lost={})
    for arm in sources:
        pm = [x for x in rows if x["arm"] == arm and x["primary_miss"]]
        out["pointer_in_hand"][arm] = {cell: dict(pointer=rate(sum(x["pointer_in_hand"] for x in sel), len(sel)),
                                                  **{k: sum(x[k] for x in sel) for k in FIELDS},
                                                  id_in_any_result=sum(x["id_in_any_result"] for x in sel),
                                                  unscoreable=sum(not x["scoreable"] for x in sel))
                                       for cell, sel in [("primary", pm)] + [(k, [x for x in pm if x["kind"] == k])
                                                                             for k in PRIMARY_KINDS]}
        un = [x for x in rows if x["arm"] == arm and not x["scoreable"]]
        out["answer_lost"][arm] = dict(n_unscoreable=len(un),
                                       flip_id_in_reasoning=sum(x["flip_id_in_reasoning"] is True for x in un),
                                       flip_id_not_in_reasoning=sum(x["flip_id_in_reasoning"] is False for x in un),
                                       control_no_flip=sum(x["flip_id_in_reasoning"] is None for x in un),
                                       final_content_empty=sum(x["final_content_empty"] for x in un),
                                       episodes=[f'{x["item_episode_id"].split("__")[0]} k{x["arm_repeat"]}'
                                                 f'{" (flip id in reasoning)" if x["flip_id_in_reasoning"] else ""}'
                                                 for x in un])
    Path(f"{prefix}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "hosts":
        hosts(*sys.argv[2:5])
    else:
        run(*sys.argv[2:7], dict(a.split("=", 1) for a in sys.argv[7:]))
