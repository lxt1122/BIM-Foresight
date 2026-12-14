"""Sharded vLLM runs: every shard runs all arms on its subset of items, one ledger per shard.

  python scripts/run_agent.py qwen serve-args --config C --model K --port P
  python scripts/run_agent.py qwen split  --items items.json --arms arms.json --run-name NAME --out DIR
  python scripts/run_agent.py qwen run    --config C --model K --shard DIR/shard_000.json --base-url URL
  python scripts/run_agent.py qwen merge  --run-dir R/NAME --split DIR
  python scripts/run_agent.py qwen score  --run-dir R/NAME --split DIR
  python scripts/run_agent.py qwen resolve --run-dir R/NAME/shard_000 --attempt-id ID --note "<failure type>" --retry

Episode id = <item episode_id>__<arm>__k<r>. Item k lists the arms rotated by k so no arm always runs first.
A shard dir holds ledger.csv, metrics.csv and requests.csv (by attempt_id), traces/, run_state/ (journal) and
jobs/<job_id>.json. A re-submitted shard skips final episodes; an infrastructure attempt is archived and re-run;
`resolve --retry` records an attempt left open by a killed job as an infrastructure attempt, and on the attempt that
holds a circuit-breaker stop grants that episode one more attempt.
"""
from __future__ import annotations

from bimforesight import common as T

import argparse
import contextlib
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from bimforesight.agent import qwen_vllm as CV
from bimforesight.conditions import critic as M2

T, RC = CV.T, CV.RC
SCOPE = "cluster"
ARM_KEYS = ("arm", "repeats", "request", "user_suffix", "system_suffix", "followups", "max_turns", "note",
            "graph", "item_suffix") + M2.GRAPH_ARM_KEYS
METRIC_FIELDS = ["attempt_id", "episode_id", "item_episode_id", "arm", "arm_repeat", "shard", "job_id", "node",
                 "gpu_type", "gpu_name", "model_key", "served_name", "revision", "vllm_version", "kv_cache_dtype",
                 "speculative_config", "sampling", "max_model_len", "concurrency", "n_spatial_queries",
                 "n_relation_queries", "n_inspected", "cached_prompt_tokens", "critical_path_s", "agent_s_sum",
                 "gpu_s_est", "n_answers", "arg_repairs", "roles", "retry_grant_after", "retry_grant_note",
                 *M2.STAGE_FIELDS, "n_candidates", "item_suffix_sha256"]
REQUEST_FIELDS = ["attempt_id", "episode_id", "turn", "role", "model", "served_name", "revision", "prompt_tokens",
                  "completion_tokens", "reasoning_tokens", "cached_prompt_tokens", "latency_s", "finish_reason",
                  "gpu_type", "speculative_config"]


# ----------------------------------------------------------------------------- serving
def serve_args(cfg, model_key, port):
    v, m = cfg["vllm"], cfg["models"][model_key]
    a = [m["path"], "--served-model-name", m["served_name"], "--port", str(port), "--host", "127.0.0.1",
         "--max-model-len", str(v["max_model_len"]), "--gpu-memory-utilization", str(v["gpu_memory_utilization"]),
         "--kv-cache-dtype", v["kv_cache_dtype"], "--enable-auto-tool-choice",
         "--tool-call-parser", v["tool_call_parser"], "--reasoning-parser", v["reasoning_parser"],
         "--limit-mm-per-prompt", json.dumps(v["limit_mm_per_prompt"], separators=(",", ":"))]
    a += ["--enable-prefix-caching"] if v["enable_prefix_caching"] else []
    a += ["--enable-prompt-tokens-details"] if v["enable_prompt_tokens_details"] else []
    a += ["--speculative-config", json.dumps(m["speculative_config"], separators=(",", ":"))] \
        if m.get("speculative_config") else []
    a += ["--reasoning-config", json.dumps(v["reasoning_config"], separators=(",", ":"))] \
        if v.get("reasoning_config") else []
    return a + [str(x) for x in v.get("extra_args") or []]


def serve_cmd(cfg, model_key, port):
    return shlex.join([str(Path(cfg["vllm"]["env"]) / "bin" / "vllm"), "serve", *serve_args(cfg, model_key, port)])


def check_weights(cfg, model_key):
    """-> (ok, message): config.json, safetensors and REVISION present; REVISION == the configured revision unless
    the config still holds a <placeholder>"""
    m = cfg["models"][model_key]
    p = Path(m["path"])
    miss = [x for x in ("config.json", "REVISION") if not (p / x).is_file()]
    if p.is_dir() and not any(p.glob("*.safetensors")):
        miss.append("*.safetensors")
    if not p.is_dir() or miss:
        return False, (f"weights for {model_key} missing at {p} ({', '.join(miss) or 'no directory'}). Download them "
                       f"at the pinned revision and record it: hf download Qwen/{model_key} --revision {m['revision']} "
                       f"--local-dir {p} && echo {m['revision']} > {p / 'REVISION'}")
    rev = (p / "REVISION").read_text(encoding="utf-8").strip()
    if not str(m["revision"]).startswith("<") and rev != m["revision"]:
        return False, f"{p}/REVISION is {rev}, the config pins {m['revision']}"
    return True, f"weights ok: {p} revision {rev}"


def gpu_info():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout
        name, driver, mem = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return dict(gpu_name=name, gpu_driver=driver, gpu_mem_mib=int(mem), gpu_type=CV.gpu_type(name, int(mem)))
    except Exception as ex:  # noqa: BLE001
        return dict(gpu_name=None, gpu_driver=None, gpu_mem_mib=None, gpu_type=None, gpu_error=str(ex)[-200:])


# ----------------------------------------------------------------------------- items, arms, shards
def load_arms(path):
    arms = json.loads(Path(path).read_text(encoding="utf-8"))
    bad = [f"{a.get('arm')}: unknown key {k}" for a in arms for k in a if k not in ARM_KEYS]
    bad += [f"{a.get('arm')}: unknown request key {k}" for a in arms for k in (a.get("request") or {})
            if k not in CV.ARM_REQUEST_KEYS]
    bad += [x for a in arms for x in M2.arm_problems(a)]
    bad += [f"{a.get('arm')}: {k} must be a non-empty string or null" for a in arms
            for k in ("user_suffix", "system_suffix") if a.get(k) is not None and not (isinstance(a[k], str) and a[k])]
    bad += [f"{a.get('arm')}: item_suffix must be {{\"file\": <path from the repository root>, \"sha256\": <64 hex>}}"
            for a in arms if "item_suffix" in a and not (
                isinstance(a["item_suffix"], dict) and set(a["item_suffix"]) == {"file", "sha256"}
                and isinstance(a["item_suffix"]["file"], str) and a["item_suffix"]["file"]
                and CV.SHA_RE.match(str(a["item_suffix"]["sha256"])))]
    names = [a.get("arm") for a in arms]
    bad += ["arm names must be unique non-empty strings"] if len(set(names)) != len(names) or not all(
        isinstance(n, str) and n for n in names) else []
    if bad:
        raise SystemExit("arms file: " + "; ".join(bad))
    return [dict(dict(repeats=1, request={}, user_suffix=None, followups=[], max_turns=None), **a) for a in arms]


def plan_episodes(plan_path, _cache={}):
    if plan_path not in _cache:
        plan = T.load(T.at(plan_path))
        _cache[plan_path] = {e["episode_id"]: e for v in plan.values() if isinstance(v, dict)
                             for e in v.get("episodes") or []}
    return _cache[plan_path]


def item_episode(item):
    eps = plan_episodes(item["plan"])
    if item["episode_id"] not in eps:
        raise SystemExit(f"item {item['episode_id']} is not in {item['plan']}")
    return eps[item["episode_id"]]


I_TEMPLATE = T.PROMPTS_DIR / "I_candidates.txt"


def list_provenance_problems(arm, f, served):
    """the list file was made for this arm, with the shared template (prompts/I_candidates.txt); an I2 list binds
    the table record (status ok) and the tables hash that produced it, its compiler label is the record's, and
    the record was compiled by a model in `served` (the served name(s) this shard may run); an I1 list binds none"""
    bad = [] if f.get("arm") == arm["arm"] else [f"{arm['arm']}: the bound list was made for arm {f.get('arm')!r}"]
    bad += [] if f.get("template") == I_TEMPLATE.read_text(encoding="utf-8") else [
        f"{arm['arm']}: the list's template is not prompts/I_candidates.txt"]
    b = f.get("tables")
    if f.get("arm") != "I2":
        return bad + ([f"{arm['arm']}: an I1 list binds no table"] if b is not None else [])
    p = T.at(b["file"]) if isinstance(b, dict) and isinstance(b.get("file"), str) else None
    fr = T.load(p) if p is not None and p.is_file() and T.sha_file(p) == b.get("sha256") else None
    if fr is None or fr.get("status") != "ok" or fr.get("tables_sha256") != b.get("tables_sha256") or             T.sha(json.dumps(fr.get("tables"), sort_keys=True)) != b.get("tables_sha256"):
        return bad + [f"{arm['arm']}: the list does not bind a fixed I2 table record (file, sha256, status ok, tables)"]
    if b.get("model") != fr.get("model"):
        bad.append(f"{arm['arm']}: the list's compiler label {b.get('model')!r} is not the record's {fr.get('model')!r}")
    if fr.get("compiler_identity") not in served:
        bad.append(f"{arm['arm']}: the I2 table was compiled by {fr.get('compiler_identity')!r}, but this run serves "
                   f"{sorted(served)}: each model runs only its own compile")
    return bad


def item_suffix_problems(arms, items, served):
    """I1 / I2: every arm's bound candidate file loads with its sha256, was made for that arm with the shared template
    (I2: from the table record it binds, list_provenance_problems), and holds an entry for every item, built
    from the item's prompt and pre-edit model (sha256), whose suffix is its candidate list rendered with the
    template (candidates.render_suffix) -> [problem]"""
    from bimforesight.conditions import relation_list as IC
    bad = []
    for a in (a for a in arms if a.get("item_suffix")):
        try:
            f = CV.item_suffix_file(a["item_suffix"])
        except RC.RunRefused as ex:
            bad.append(f"{a['arm']}: {ex}")
            continue
        bad += list_provenance_problems(a, f, served)
        for it in items:
            ep = item_episode(it)
            try:
                d = CV.item_suffix_entry(a, dict(ep, item_episode_id=ep["episode_id"]))
            except RC.RunRefused as ex:
                bad.append(f"{a['arm']}: {ex}")
                continue
            if d["suffix"] != IC.render_suffix(f["template"], d["candidates"]) or T.sha(d["suffix"]) != d["suffix_sha256"]:
                bad.append(f"{a['arm']}: the suffix of {ep['episode_id']} is not its candidate list in the template")
    return bad


def default_items_per_shard(cfg, arms):
    r = cfg["runner"]
    hours = (r["time_limit_s"] - r["startup_s"] - r["admit_margin_s"]) / 3600
    return max(1, math.floor(r["episodes_per_gpu_hour"] * hours / sum(a["repeats"] for a in arms)))


def split(items_path, arms_path, out, run_name, cfg, per_shard=None):
    items = json.loads(Path(items_path).read_text(encoding="utf-8"))
    arms = load_arms(arms_path)
    for it in items:
        item_episode(it)
    ids = [it["episode_id"] for it in items]
    if len(set(ids)) != len(ids):
        raise SystemExit("items file lists an episode twice")
    if len({it["plan"] == PLAN_TWP for it in items}) > 1:
        raise SystemExit("TWP items are never mixed with other items in one split (their attempts bind the TWP digest)")
    bad = item_suffix_problems(arms, items, {m["served_name"] for m in cfg["models"].values()})
    if bad:
        raise SystemExit("item_suffix: " + "; ".join(bad[:5]))
    n = per_shard or default_items_per_shard(cfg, arms)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("shard_*.json")):
        raise SystemExit(f"{out} already holds shards: a split is never overwritten")
    shards = [items[i:i + n] for i in range(0, len(items), n)]
    for k, sub in enumerate(shards):
        T.dump(out / f"shard_{k:03d}.json", dict(run_name=run_name, index=k, items=sub, arms=arms))
    rec = dict(run_name=run_name, created=datetime.now().isoformat(timespec="seconds"), n_items=len(items),
               n_shards=len(shards), items_per_shard=n, arms=[a["arm"] for a in arms],
               episodes_per_shard=[len(s) * sum(a["repeats"] for a in arms) for s in shards],
               items_sha256=T.sha_file(items_path), arms_sha256=T.sha_file(arms_path))
    T.dump(out / "split.json", rec)
    return rec


def shard_episodes(shard):
    """item k lists the arms rotated by k (item k starts at arm k mod n_arms), so no arm always runs first on an
    item (the arms warm the prefix cache for one another); episode ids do not depend on the order"""
    eps, n, arms = [], 0, shard["arms"]
    for k, it in enumerate(shard["items"]):
        ep = item_episode(it)
        for a in arms[k % len(arms):] + arms[:k % len(arms)]:
            for r in range(1, a["repeats"] + 1):
                n += 1
                eps.append(dict(ep, runner=CV.RUNNER, episode_id=f"{ep['episode_id']}__{a['arm']}__k{r}",
                                item_episode_id=ep["episode_id"], arm=a["arm"], arm_repeat=r, seq=n,
                                max_turns=a["max_turns"] or ep["max_turns"]))
    return eps




def csv_append(path, fields, rows):
    with RC.IO_LOCK:
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()})


# ----------------------------------------------------------------------------- run one shard
def run_attempt_factory(server, arms, shard_dir, shard_index, job, deadline=None, concurrency=1):
    def run_attempt(ep, att):
        arm = arms[ep["arm"]]
        h = server.health()
        conv = CV.Conversation(ep, server, arm, deadline=deadline, att=att)
        if not h["ok"]:                                  # infrastructure (archived, re-run once), never a model error
            CV._fail(conv.tr, "error", "health_check", exception=json.dumps(h)[-2000:], exception_infra=True)
        else:
            if arm.get("graph") == "m2":                 # M2: LangGraph answer -> critic -> revise
                M2.run_m2(conv, arm)
            else:                                        # A0 / P1 / P2: no follow-up; P4: stage 2 (own cap)
                M2.run_followups(conv, arm, conv.run_until_answer())
        tr = conv.finish(concurrency)
        cand = CV.item_suffix_entry(arm, ep)             # I1 / I2 only: which candidate list this episode was given
        if cand is not None:
            tr["item_suffix"] = dict(file=arm["item_suffix"]["file"], file_sha256=arm["item_suffix"]["sha256"],
                                     suffix_sha256=T.sha(cand["suffix"]), n_candidates=len(cand["candidates"]))
        tr.update(arm=arm["arm"], arm_spec=arm, arm_sha256=T.sha(json.dumps(arm, sort_keys=True)),
                  item_episode_id=ep["item_episode_id"], arm_repeat=ep["arm_repeat"], shard=shard_index,
                  served=server.served_record(), job=job, tool_host="the GPU node (same job as vLLM, loopback)",
                  retry_grant=next((g for g in att.journal.d.get("grants", []) if g["episode_id"] == ep["episode_id"]
                                    and att.no > g["after_attempt_no"]), None))
        g = tr["retry_grant"] or {}
        RC.finish_cost(tr, att)
        tot, mt, sv = tr["usage_total"], tr["metrics"], tr["served"]
        # metrics / requests rows first: a kill before the ledger row leaves an orphan row that merge never reads
        csv_append(shard_dir / "metrics.csv", METRIC_FIELDS, [dict(
            {k: mt.get(k) for k in METRIC_FIELDS if k in mt}, **M2.stage_metrics(tr), attempt_id=att.attempt_id, episode_id=ep["episode_id"],
            item_episode_id=ep["item_episode_id"], arm=arm["arm"], arm_repeat=ep["arm_repeat"], shard=shard_index,
            job_id=job.get("job_id"), node=job.get("node"), gpu_type=job.get("gpu_type"), gpu_name=job.get("gpu_name"),
            model_key=sv["model_key"], served_name=sv["served_name"], revision=sv["revision"],
            vllm_version=sv["vllm_version"], kv_cache_dtype=sv["kv_cache_dtype"],
            speculative_config=sv["speculative_config"], sampling=sv["sampling"], max_model_len=sv["max_model_len"],
            concurrency=concurrency, retry_grant_after=g.get("after_attempt_id"), retry_grant_note=g.get("note"),
            n_candidates=(tr.get("item_suffix") or {}).get("n_candidates"),
            item_suffix_sha256=(tr.get("item_suffix") or {}).get("suffix_sha256"))])
        csv_append(shard_dir / "requests.csv", REQUEST_FIELDS, [dict(
            attempt_id=att.attempt_id, episode_id=ep["episode_id"], turn=t["turn"], model=t.get("model"),
            finish_reason=t.get("finish_reason") or t.get("failed") or ("malformed" if t.get("malformed") else None),
            reasoning_tokens=u.get("reasoning_tokens", d.get("reasoning_tokens")),
            **{k: u.get(k) for k in ("served_name", "revision", "prompt_tokens", "completion_tokens",
                                     "cached_prompt_tokens", "latency_s", "gpu_type", "speculative_config")},
            role=t.get("role") or u.get("role")) for t in tr["turns"]                # role stamped by the caller
            for u in [t["usage"] if isinstance(t.get("usage"), dict) else {}]      # a malformed reply's usage: {}
            for d in [u["completion_tokens_details"] if isinstance(u.get("completion_tokens_details"), dict) else {}]])
        return RC.finalize_attempt(ep, tr, att, None, dict(
            time=tr["started"], runner=CV.RUNNER, episode_id=ep["episode_id"], edit=ep["edit"], cond=ep["cond"],
            repeat=ep["repeat"], model_requested=server.served, models=" ".join(tr["models"]), provider=CV.PROVIDER,
            status=tr["status"], terminal_reason=tr["terminal_reason"], infra=RC.is_infra(tr),
            num_turns=tr["num_turns"], n_tool_calls=mt["n_tool_calls"], input_tokens_total=tot["prompt_tokens"],
            cache_read_input_tokens=mt["cached_prompt_tokens"], output_tokens=tot["completion_tokens"],
            thinking_tokens=tot["reasoning_tokens"], latency_s=tr["latency_s"]))
    return run_attempt


PLAN_HX = "data/hx/plan.json"           # the route_2hop extension suite
PLAN_TWP = "data/twp/plan.json"         # TU Wien real-building probe


def twp():
    """benchmark.twp.build, imported only when a run touches TWP items"""
    from bimforesight.benchmark.twp import build as TW
    return TW


def twp_problems(cfg):
    """-> (problems, prepared IFC path or None): the prepared TU Wien IFC resolved from the config, with its sha256"""
    from bimforesight.benchmark.twp import model_files as RM
    r = RM.resolve(cfg, "tuwien")
    if r["problems"]:
        return r["problems"], None
    if r["sha256"] != twp().PREPARED_SHA256:
        return [f"tuwien: sha256 {r['sha256']} != the TWP bank's {twp().PREPARED_SHA256}"], None
    return [], Path(r["path"])


def data_problems(items, extra=()):
    """-> (problems, digest): every bank record, prompt and baseline IFC the items bind (and every file in `extra`) is
    present, with its sha256 where one is bound; the digest (sha256 over the files' hashes) is recorded with every
    attempt of the run"""
    files, bad = {}, []
    for it in items:
        ep = item_episode(it)
        for f, h in ((ep["prompt"], ep["prompt_sha256"]), (ep["baseline"], ep["baseline_sha256"])):
            q = T.at(f)
            if ep.get("contract") == "tuwien_probe" and f == ep["baseline"]:
                continue                                  # the prepared IFC is checked by twp_problems
            if not q.is_file() or T.sha_file(q) != h:
                bad.append(f"changed or missing: {f}")
            files[f] = h
        files[ep["bank_record"]] = T.sha_file(T.at(ep["bank_record"]))
    for f in extra:
        q = T.at(f)
        if not q.is_file():
            bad.append(f"missing: {f}")
            continue
        files[f] = T.sha_file(q)
    return bad, T.sha(json.dumps(files, sort_keys=True))


def twp_manifest():
    """-> (problems, digest) of the whole TWP suite: every item of the TWP plan, the plan, the alias, room and space
    polygon files. Every TWP attempt binds this digest, so shards and resumed runs can be checked against each other
    and against the files on disk when the run is scored."""
    TW = twp()
    items = [dict(plan=PLAN_TWP, episode_id=e) for e in sorted(plan_episodes(PLAN_TWP))]
    return data_problems(items, extra=(PLAN_TWP, TW.ALIAS_FILE, TW.ROOMS_FILE, "data/twp/space_polygons.json"))


def bound_digest_problems(ledger, digest, what="this run dir"):
    """earlier attempts recorded in `ledger` must bind `digest` (a resumed TWP run never mixes inputs)"""
    old = sorted({r.get("manifest_sha256") or "" for r in RC.ledger_rows(ledger)} - {digest}) \
        if Path(ledger).exists() else []
    return [f"earlier attempts in {what} bind TWP digest(s) {old}, not {digest}"] if old else []




def resolve(shard_dir, attempt_id, note, log=print):
    """--retry: an open attempt (job killed mid-episode) -> RC.resolve as an infrastructure attempt (archived; the
    episode re-runs when the shard is resubmitted). The attempt that holds the shard's circuit-breaker stop -> one
    granted third attempt for its episode (journal `grants`; the stop moves to stop_history). The note states the
    failure type read in the job and vLLM logs."""
    if not (note or "").strip():
        raise RC.RunRefused("--note '<the failure type, from the job and vLLM logs>' is required")
    with RC.run_dir_paths(Path(shard_dir)):
        a = RC.Journal(SCOPE).get(attempt_id)
        if a is None or a["state"] != "finalized":
            return RC.resolve(SCOPE, attempt_id, note=note, retry=True, usd=False, log=log)
        with RC.Lock(RC.SCOPES[SCOPE]["lock"]):
            J = RC.Journal(SCOPE)
            st, grants = J.d.get("stop") or {}, J.d.setdefault("grants", [])
            if st.get("kind") != "circuit_breaker" or st.get("attempt_id") != attempt_id:
                raise RC.RunRefused(f"{attempt_id} does not hold the shard's circuit-breaker stop (stop: {st or None})")
            if any(g["episode_id"] == a["episode_id"] for g in grants):
                raise RC.RunRefused(f"{a['episode_id']} already had its third attempt: at most 3 attempts per episode")
            now = datetime.now().isoformat(timespec="seconds")
            grants.append(dict(episode_id=a["episode_id"], after_attempt_id=attempt_id, after_attempt_no=a["attempt_no"],
                               note=note.strip(), at=now))
            J.d["stop_history"].append(dict(st, cleared_at=now, cleared_by=f"grant {attempt_id}: {note.strip()}"))
            J.d["stop"] = None
            J.save()
    log(f"granted a third attempt to {a['episode_id']} ({note.strip()}). Then resubmit the shard.")
    return 0


def run_shard(cfg, model_key, shard_path, base_url, api_key=None, job=None, out_root=None, log=print):
    """-> run_batch's rc (0 all final, 2 stopped, 3 held: resubmit), 4 when the server check fails at start, 5 when
    an input check fails (bank records, prompts, scenes; for TWP items the suite digest, the prepared IFC and the
    digest earlier attempts of the shard bound), a candidate list does not check, or an M2 arm cannot run (tracing
    on, or not the pinned langgraph) (nothing dispatched).
    The job record (jobs/<job_id>.json) and a /metrics snapshot are written however the shard ends."""
    shard = T.load(shard_path)
    root = Path(out_root or cfg["output_root"])
    d = root / shard["run_name"] / f"shard_{shard['index']:03d}"
    job = dict(job or {})
    jid = str(job.get("job_id") or f"local-{int(time.time())}")
    job.update(job_id=jid, started=datetime.now().isoformat(timespec="seconds"), model_key=model_key,
               shard=str(shard_path))
    start = job.get("job_start_epoch")
    deadline = float(start) + cfg["runner"]["time_limit_s"] if start else None
    server = CV.Server(cfg, model_key, base_url, api_key, job)
    h = server.health()
    port = base_url.split(":")[-1].split("/")[0]
    job.update(deadline_epoch=deadline, vllm_version=server.version, health_at_start=h,
               serve_cmd=serve_cmd(cfg, model_key, port), config=cfg)
    jdir = d / "jobs"
    rc = 4
    try:
        T.dump(jdir / f"{jid}.json", job)
        if not h["ok"]:
            log(f"server check failed: {h}")
            return rc
        bad, sha = data_problems(shard["items"])
        job.update(inputs_sha256=sha, input_problems=bad)
        ifc_twp = None
        run_sha = sha                                    # the digest bound to this shard's attempts
        if any(it["plan"] == PLAN_TWP for it in shard["items"]):    # TU Wien probe: suite digest, prepared IFC
            bad_m, run_sha = twp_manifest()
            bad_tw, ifc_twp = twp_problems(cfg)
            bad_tw = bad_m + bad_tw + bound_digest_problems(d / "ledger.csv", run_sha, "this shard")
            job.update(inputs_twp_sha256=run_sha, input_problems_twp=bad_tw,
                       real_model_tuwien=str(ifc_twp) if ifc_twp else None)
            bad = bad + bad_tw
        if bad:                                          # inputs changed or missing: nothing is dispatched
            log(f"REFUSED: input check failed: {bad[:5]}")
            rc = 5
            return rc
        bad = item_suffix_problems(shard["arms"], shard["items"],  # I1 / I2: the bound candidate files
                                   {cfg["models"][model_key]["served_name"]})
        job.update(item_suffix_problems=bad)
        if bad:
            log(f"REFUSED: item_suffix check failed: {bad[:5]}")
            rc = 5
            return rc
        if any(a.get("graph") == "m2" for a in shard["arms"]):     # M2: pinned LangGraph, no tracing off the node
            lg = _dist_version("langgraph")
            why = M2.tracing_problem() or (None if lg == M2.LANGGRAPH else f"langgraph {lg}, M2 needs {M2.LANGGRAPH}")
            job.update(langgraph=lg, m2_problem=why)
            if why:
                log(f"REFUSED: {why}")
                rc = 5
                return rc
        arms = {a["arm"]: a for a in shard["arms"]}
        eps = shard_episodes(shard)
        conc = cfg["runner"]["concurrency"]

        def may_start():
            if deadline is not None and time.time() > deadline - cfg["runner"]["admit_margin_s"]:
                return "the job deadline is near"
            return None if server.health()["ok"] else "the vLLM server is not healthy"
        if ifc_twp:
            eps = [dict(e, prepared_ifc=str(ifc_twp)) if e.get("contract") == "tuwien_probe" else e for e in eps]
        with RC.run_dir_paths(d), RC.run_policy(max_attempts=RC.MAX_ATTEMPTS):
            rc = RC.run_batch(None, eps, run_attempt_factory(server, arms, d, shard["index"], job, deadline, conc),
                              scope=SCOPE, usd=False, manifest_sha=run_sha, log=log, concurrency=conc,
                              may_start=may_start)
        return rc
    finally:
        try:
            r = urllib.request.Request(base_url.rstrip("/").rsplit("/v1", 1)[0] + "/metrics",
                                       headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
            with urllib.request.urlopen(r, timeout=30) as resp:
                (jdir / f"{jid}.metrics.txt").write_bytes(resp.read())
        except Exception as ex:  # noqa: BLE001
            job["metrics_snapshot_error"] = str(ex)[-300:]
        job.update(finished=datetime.now().isoformat(timespec="seconds"), rc=rc,
                   gpu_s_job=round(time.time() - float(start), 1) if start else None)
        T.dump(jdir / f"{jid}.json", job)


# ----------------------------------------------------------------------------- merge
SERVING_FIELDS = ("revision", "vllm_version", "speculative_config", "sampling", "max_model_len", "kv_cache_dtype")
NOTE_FIELDS = ("gpu_type",)


def split_episodes(split_dir):
    """{episode id: the scheduled episode} over every shard file of a split"""
    return {e["episode_id"]: e for p in sorted(Path(split_dir).glob("shard_*.json")) for e in shard_episodes(T.load(p))}


def merge(run_dir, split_dir):
    """-> (rc, report): every shard reconciled; one final row per episode across shards; every episode of the split
    final; one serving condition per shard (SERVING_FIELDS over its final rows; a mixed NOTE_FIELDS value is listed
    under notes, rc unaffected); merged/ledger.csv = ledger.csv + shard + metrics.csv columns (by attempt_id);
    merged/jobs.json"""
    run_dir = Path(run_dir)
    rows, jobs, bad, notes, finals = [], [], [], [], {}
    for d in sorted(p for p in run_dir.glob("shard_*") if p.is_dir()):
        with RC.run_dir_paths(d):
            bad += [f"{d.name}: {x}" for x in RC.reconcile(RC.Journal(SCOPE), [CV.RUNNER])]
        met = {r["attempt_id"]: r for r in RC.ledger_rows(d / "metrics.csv")}
        fin = []
        for r in RC.ledger_rows(d / "ledger.csv"):
            m = met.get(r["attempt_id"])
            if m is None and r["infra"] == "False":      # an infra row may lack one (`resolve` writes only the ledger)
                bad.append(f"{d.name}: no metrics row for final attempt {r['attempt_id']}")
            if r["infra"] == "False":
                if r["episode_id"] in finals:
                    bad.append(f"{r['episode_id']} is final in {finals[r['episode_id']]} and {d.name}")
                finals[r["episode_id"]] = d.name
                fin.append(m or {})
            rows.append(dict(m or {}, **r, shard=d.name))
        for f in SERVING_FIELDS + NOTE_FIELDS:
            vals = sorted({x.get(f) or "" for x in fin})
            if len(vals) > 1:
                (notes if f in NOTE_FIELDS else bad).append(f"{d.name}: mixed {f} among final rows: {vals}")
        jobs += [T.load(p) for p in sorted((d / "jobs").glob("*.json"))]
    expected = split_episodes(split_dir)
    tw = sorted({r.get("manifest_sha256") or "" for r in rows
                 if expected.get(r["episode_id"], {}).get("contract") == "tuwien_probe"})
    if len(tw) > 1:
        bad.append(f"TWP attempts bind more than one manifest digest: {tw}")
    missing = sorted(set(expected) - set(finals))
    bad += [f"no final row for scheduled episode {e}" for e in missing]
    rep = dict(run_dir=str(run_dir), n_rows=len(rows), n_final=len(finals), n_jobs=len(jobs),
               n_expected=len(expected), n_missing=len(missing), problems=bad, notes=notes)
    if bad:
        return 1, rep
    out = run_dir / "merged"
    out.mkdir(parents=True, exist_ok=True)
    fields = RC.LEDGER_FIELDS + ["shard"] + [f for f in METRIC_FIELDS if f not in RC.LEDGER_FIELDS + ["shard"]]
    with open(out / "ledger.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    T.dump(out / "jobs.json", jobs)
    return 0, rep


def score(run_dir, split_dir):
    """merged/scores.csv (run `merge` first): every final row of merged/ledger.csv scored from its trace and the item's
    bank record (scoring.score.score_row, the answer extraction rule; TWP records with the TU Wien profile), with
    item_episode_id, arm and arm_repeat; I1 / I2 add the candidate-list columns. TWP runs are refused unless every TWP
    attempt bound the digest the files on disk give now."""
    from bimforesight.conditions import candidates_io as CI
    run_dir, eps = Path(run_dir), split_episodes(split_dir)
    led_path = run_dir / "merged" / "ledger.csv"
    if not led_path.is_file():
        raise SystemExit(f"no {led_path}: run `merge` first")
    led = RC.ledger_rows(led_path)
    unknown = sorted({r["episode_id"] for r in led} - set(eps))
    if unknown:
        raise SystemExit(f"{len(unknown)} ledger rows are not episodes of this split, e.g. {unknown[0]}")
    if any(e.get("contract") == "tuwien_probe" for e in eps.values()):
        bad, sha = twp_manifest()
        used = sorted({r.get("manifest_sha256") or "" for r in led if eps[r["episode_id"]].get("contract")
                       == "tuwien_probe"})
        if bad or used != [sha]:
            raise SystemExit(f"TWP score refused: input problems {bad[:3]}; the run bound {used}, the files on disk "
                             f"give {sha}")
    rows = []
    for r in led:
        if r["infra"] != "False":
            continue
        ep = eps[r["episode_id"]]
        tr = T.load(run_dir / r["shard"] / "traces" / CV.RUNNER / f"{r['episode_id']}.json")
        rec = T.load(T.at(ep["bank_record"]))
        prof = CV.S.profile_of(rec)
        row = dict(CV.S.score_row(rec, tr, **prof), item_episode_id=ep["item_episode_id"], arm=ep["arm"],
                   arm_repeat=ep["arm_repeat"])
        rows.append(dict(row, **CI.candidate_columns(rec, tr, row, prof.get("families"))))
    CV.S.write_csv(run_dir / "merged" / "scores.csv", rows)
    return rows


def _dist_version(name):
    """installed version of a distribution, None when absent (M2 needs langgraph, requirements.txt)"""
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None

