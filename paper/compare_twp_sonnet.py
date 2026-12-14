"""TWP A0: Sonnet (results/twp/sonnet/a0) next to Qwen (results/twp/qwen/a0_m2, arm A0); descriptive, outside the MR48 Holm
family. Same layout and rules as compare_twp.py / answer_lost_twp.py (Qwen), so the two columns read alike.

ITT: an unscoreable damaging episode is a miss of every truth flip; an unscoreable control is no false positive.
Per cell (corridor_width d<=1, route_distance d<=1, served_area d=2, served_area d>=3, all damaging): episodes with
>= 1 truth flip missed, split into unscoreable and genuine misses (scoreable, a flip missed). Controls: episodes with
>= 1 false positive or invalid entry (near-miss, zero-shift).
Unscoreable episodes by cause (both models, one vocabulary):
  empty_final_message  the episode completed and its final message is empty;
  parse_error          completed, final message not empty, no parseable answer (answer extraction rule);
  output_cap           a turn hit the per-turn output limit (Sonnet: truncated, stop max_tokens; Qwen: truncated,
                       finish_reason length);
  context_or_compaction  the context was exhausted (Sonnet: truncated with model_context_window_exceeded, or an
                       error naming the context / prompt length; Qwen: context_exhausted);
  turn_cap             30 turns without a final answer (max_turns);
  other:<status>       anything else (delivery_unverified, a non-infra error, ...).
Answer loss: for every unscoreable damaging episode, "flip subject or host observed" (answer_lost_twp.py's
tools_delivered rule, renamed for what it shows: the flip subject, or a door exit's host wall, was returned by
get_elements, used as a get_related_elements source or returned by it; ID delivery alone does not show that every
decisive input was seen). Sonnet traces carry no reasoning text (thinking is kept as a character count only), so the
Qwen column's flip_id_in_reasoning has no Sonnet counterpart.
Attempt accounting (Sonnet): claude_sdk.twp.attempt_tokens over twp_attempts.csv, the rule behind --token-cap: every
attempt (final, infra, quota-held); a result total, else the observed turns' usage as a lower bound; unknown tokens or
USD are counted as unknown, never 0.
Cost: Sonnet main-loop tokens (claude_sdk.stages.token_axes: ResultMessage.usage, input + cache read + cache write +
output of the requested model) per final episode; compactions (Agent SDK compact_boundary frames); latency (wall
seconds per episode, metrics.csv latency_s). Qwen: tokens_total (prompt + completion over the episode's requests) and
critical_path_s. Limits differ and are reported, not equalised: Sonnet 1M context / 128k output per
turn; Qwen 262,144 context / 98,304 max_tokens per request (clamped to the context left).

Usage (repository root, the analysis environment's python):
  python -I -X utf8 paper/compare_twp_sonnet.py <sonnet run dir> <qwen run dir> <out.json>
         [<out.md>]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import csv, json, math, re, statistics as st, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import answer_lost_twp as AL  # noqa: E402  (delivered(), the TWP pre-edit graph)
from bimforesight.agent.claude_sdk import twp as SX

W, T = AL.W, AL.T
CELLS = ("corridor_width d<=1", "route_distance d<=1", "served_area d=2", "served_area d>=3")
CAUSES = ("empty_final_message", "parse_error", "output_cap", "context_or_compaction", "turn_cap")
CONTEXT_TEXT = re.compile(r"prompt is too long|context window|context length|context_window", re.I)


def rows(p):
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def cause(status, tr):
    """the unscoreable cause of one episode (status as in scores.csv; tr its trace)"""
    if status == "completed":
        return "empty_final_message" if not (tr.get("final_text") or "").strip() else "parse_error"
    if status == "truncated":
        last = tr.get("final_stop_reason") or tr.get("terminal_reason")
        if last == "model_context_window_exceeded":
            return "context_or_compaction"
        return "output_cap"
    if status == "context_exhausted":
        return "context_or_compaction"
    if status == "max_turns":
        return "turn_cap"
    txt = " ".join(str(x) for x in [tr.get("final_text"), tr.get("exception"), *(tr.get("result_errors") or [])] if x)
    if status == "error" and CONTEXT_TEXT.search(txt):
        return "context_or_compaction"
    return f"other:{status}"


def answer_loss(rec, tr, g):
    """    flip subject or a door exit's host wall was OBSERVED (returned by get_elements, used as a get_related_elements
    source or returned by it). ID delivery alone does not show that every decisive input was seen."""
    subj = [c.split(":", 1)[1] for c in rec["status_changes_alias"]]
    got, src, ret, _ = AL.delivered(tr)
    ids = set(subj) | {j for s in subj for _, rel, j in g.edges.get(s, ()) if rel == "hosted_by"}
    return dict(subject_fetched=bool(ids & got), flip_subject_or_host_observed=bool(ids & (got | src | ret)))


def table(scored, bank, traces, g):
    """scored: scores.csv rows of one arm; traces: episode_id -> trace -> the ITT table, causes and answer loss"""
    dmg = {c: [] for c in CELLS}
    ctl = dict(near_miss=[], zero_shift=[])
    un, lost = {}, []
    for r in scored:
        rec, tr = bank[r["edit"]], traces[r["episode_id"]]
        ok = r["scoreable"] == "True"
        cz = None if ok else cause(r["status"], tr)
        if cz:
            un[cz] = un.get(cz, 0) + 1
        if rec["role"] == "damaging":
            c = f"{rec['cell']['family']} {rec['cell']['hop_class']}"
            dmg[c].append(dict(miss=(not ok) or int(r["misses"] or 0) > 0, unscoreable=not ok))
            if not ok:
                lost.append(dict(episode=r["episode_id"], cell=c, cause=cz, n_compactions=tr.get("n_compactions"),
                                 **answer_loss(rec, tr, g)))
        else:
            ctl["zero_shift" if rec.get("zero_shift") else "near_miss"].append(
                dict(fp=ok and int(r["false_pos"] or 0) > 0, unscoreable=not ok))

    def cell(v):
        m, u = sum(x["miss"] for x in v), sum(x["unscoreable"] for x in v)
        return dict(n_episodes=len(v), misses=m, rate=round(m / len(v), 3) if v else None, of_which_unscoreable=u,
                    genuine_misses=m - u)
    out = dict(n_episodes=len(scored), miss_by_cell={c: cell(v) for c, v in dmg.items()},
               miss_damaging_all=cell([x for v in dmg.values() for x in v]),
               control_fp={k: dict(n_episodes=len(v), fp=sum(x["fp"] for x in v),
                                   rate=round(sum(x["fp"] for x in v) / len(v), 3) if v else None,
                                   unscoreable=sum(x["unscoreable"] for x in v)) for k, v in ctl.items()},
               unscoreable=dict(n=sum(un.values()), by_cause=dict(sorted(un.items()))),
               answer_loss=dict(n=len(lost),
                                flip_subject_or_host_observed=sum(x["flip_subject_or_host_observed"] for x in lost),
                                subject_fetched=sum(x["subject_fetched"] for x in lost), episodes=lost))
    return out


def dist(v):
    """    with a known value; mean and median are over the known values; `total` is the full-sample total only when every
    value is known (else None = unavailable), and `known_subtotal` is the sum over the known values"""
    v = list(v)
    known = [float(x) for x in v if x not in (None, "", "None") and not (isinstance(x, float) and math.isnan(x))]
    full = len(known) == len(v) and bool(v)
    return dict(n=len(v), n_known=len(known), mean=round(st.mean(known)) if known else None,
                median=round(st.median(known)) if known else None, total=round(sum(known)) if full else None,
                known_subtotal=round(sum(known)) if known else None)


def sonnet(run_dir, bank, g, trace_dir):
    run_dir = Path(run_dir)
    sc = [r for r in rows(run_dir / "scores.csv") if r["arm"] == "A0"]
    tp = C.trace_index(trace_dir)
    traces = {r["episode_id"]: T.load(tp[r["episode_id"]]) for r in sc}
    res = table(sc, bank, traces, g)
    final_att = {r["attempt_id"] for r in rows(run_dir / "ledger.csv") if r["infra"] == "False"}
    tw = [r for r in rows(run_dir / "twp_episodes.csv") if r["attempt_id"] in final_att]
    met = [r for r in rows(run_dir / "metrics.csv") if r["attempt_id"] in final_att]
    led = rows(run_dir / "ledger.csv")
    acc = SX.spent(rows(run_dir / "twp_attempts.csv"))       # the --token-cap accounting (claude_sdk.twp.attempt_tokens)
    comp = [int(r["n_compactions"] or 0) for r in tw]
    res.update(
        compactions=dict(episodes_compacted=sum(c > 0 for c in comp), compactions=sum(comp),
                         unscoreable_compacted=sum(1 for x in res["answer_loss"]["episodes"] if x["n_compactions"])),
        main_loop_tokens_per_episode=dist(r["main_loop_total"] for r in tw),
        main_loop_complete=sum(r["main_loop_complete"] == "True" for r in tw),
        latency_s_per_episode=dist(r["latency_s"] for r in met),
        attempts=dict(n_ledger=len(led), infra=sum(r["infra"] != "False" for r in led),
                      accounting=acc),
        statuses={s: sum(r["status"] == s for r in sc) for s in sorted({r["status"] for r in sc})},
        limits="1M context, 128k output per turn (Claude Agent SDK defaults; not changed)")
    return res


def qwen(run_dir, bank, g, trace_dir):
    run_dir = Path(run_dir)
    sc = [r for r in rows(run_dir / "scores.csv") if r["arm"] == "A0"]
    tp = C.trace_index(trace_dir)
    traces = {r["episode_id"]: T.load(tp[r["episode_id"]]) for r in sc}
    res = table(sc, bank, traces, g)
    met = {r["episode_id"]: r for r in rows(run_dir / "metrics.csv")}
    led = [r for r in rows(run_dir / "ledger.csv") if "__A0__" in r["episode_id"]]
    res.update(
        compactions=None, context_exhausted_episodes=sum(r["status"] == "context_exhausted" for r in sc),
        tokens_total_per_episode=dist(r["tokens_total"] for r in sc),
        latency_s_per_episode=dist(met[r["episode_id"]]["critical_path_s"] for r in sc),
        attempts=dict(n=len(led), infra=sum(r["infra"] != "False" for r in led)),
        statuses={s: sum(r["status"] == s for r in sc) for s in sorted({r["status"] for r in sc})},
        limits="262,144 context (max_model_len), request max_tokens 98,304 clamped to the context left")
    return res


def num(x):
    return "unavailable" if x is None else f"{x:,}"


def cov(d):
    return f"known {d['n_known']}/{d['n']}"


def tot(d):
    """the full-sample total, or "unavailable" with the known subtotal and its coverage"""
    if d["total"] is not None:
        return f"{d['total']:,} ({cov(d)})"
    return f"unavailable; known subtotal {num(d['known_subtotal'])} ({cov(d)})"


def md(res):
    S, Q = res["sonnet"], res["qwen"]

    def mc(x):
        return f"{x['misses']}/{x['n_episodes']} ({x['rate']:.2f}); unsc {x['of_which_unscoreable']}, genuine " \
               f"{x['genuine_misses']}" if x["n_episodes"] else "-"

    def fc(x):
        return f"{x['fp']}/{x['n_episodes']} ({x['rate']:.2f}); unsc {x['unscoreable']}" if x["n_episodes"] else "-"
    L = ["| TWP A0, ITT | Sonnet 5.5 | Qwen |", "|---|---|---|"]
    for c in CELLS:
        L.append(f"| miss, {c} | {mc(S['miss_by_cell'][c])} | {mc(Q['miss_by_cell'][c])} |")
    L.append(f"| miss, all damaging | {mc(S['miss_damaging_all'])} | {mc(Q['miss_damaging_all'])} |")
    for k in ("near_miss", "zero_shift"):
        L.append(f"| control FP, {k.replace('_', '-')} | {fc(S['control_fp'][k])} | {fc(Q['control_fp'][k])} |")
    causes = sorted(set(S["unscoreable"]["by_cause"]) | set(Q["unscoreable"]["by_cause"]) | set(CAUSES))
    L.append(f"| unscoreable, all | {S['unscoreable']['n']} | {Q['unscoreable']['n']} |")
    for c in causes:
        L.append(f"| unscoreable, {c} | {S['unscoreable']['by_cause'].get(c, 0)} | "
                 f"{Q['unscoreable']['by_cause'].get(c, 0)} |")
    for k, lab in (("flip_subject_or_host_observed", "flip subject or host observed"),
                   ("subject_fetched", "flip subject returned by get_elements")):
        L.append(f"| answer loss (damaging): {lab} | {S['answer_loss'][k]}/{S['answer_loss']['n']} | "
                 f"{Q['answer_loss'][k]}/{Q['answer_loss']['n']} |")
    L.append(f"| compactions (episodes / frames) | {S['compactions']['episodes_compacted']} / "
             f"{S['compactions']['compactions']} | n/a (context_exhausted {Q['context_exhausted_episodes']}) |")
    a, b = S["main_loop_tokens_per_episode"], Q["tokens_total_per_episode"]
    L.append(f"| tokens per episode, mean / median | {num(a['mean'])} / {num(a['median'])} (main loop; {cov(a)}) | "
             f"{num(b['mean'])} / {num(b['median'])} (prompt + completion; {cov(b)}) |")
    L.append(f"| tokens, all final episodes | {tot(a)} | {tot(b)} |")
    acc = S["attempts"]["accounting"]
    L.append(f"| tokens, every attempt (final, infra, quota-held) | {num(acc['tokens'])}"
             f"{' (incl. ' + str(acc['n_lower_bound']) + ' lower bounds)' if acc['n_lower_bound'] else ''}"
             f"{'; ' + str(acc['n_unknown_tokens']) + ' attempts unknown' if acc['n_unknown_tokens'] else ''} | - |")
    a, b = S["latency_s_per_episode"], Q["latency_s_per_episode"]
    L.append(f"| seconds per episode, mean / median | {num(a['mean'])} / {num(a['median'])} ({cov(a)}) | "
             f"{num(b['mean'])} / {num(b['median'])} ({cov(b)}) |")
    L.append(f"| limits | {S['limits']} | {Q['limits']} |")
    return "\n".join(L) + "\n"


def main(sonnet_dir, qwen_dir, out, sonnet_traces, qwen_traces, out_md=None):
    bank = {p.stem: T.load(p) for p in (W.TWP_DIR / "bank").glob("*.json")}
    g = W.TwpGraph()
    res = dict(policy="ITT", note=__doc__.split("\n\n")[0], sonnet=sonnet(sonnet_dir, bank, g, sonnet_traces),
               qwen=qwen(qwen_dir, bank, g, qwen_traces))
    Path(out).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    if out_md:
        Path(out_md).write_text(md(res), encoding="utf-8")
    print(md(res))
    return res


if __name__ == "__main__":
    main(*sys.argv[1:7])
