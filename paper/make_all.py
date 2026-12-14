"""Rebuild every table, figure and summary JSON of the paper from results/ (CPU only, no model calls).

  python paper/make_all.py [--traces DIR] [--check] [--out OUT]

DIR is the traces folder of the GitHub Release (same layout as results/: DIR/mr48/qwen/a0/traces/...). Without it the
trace-derived summaries (pointer-in-hand, list use, query breadth, TWP lost answers) are not recomputed and the
figures read the shipped copies in results/summary/. The TWP summaries (twp_i2_feasibility, twp_i2_accuracy, and with
DIR compare_twp_qwen, compare_twp_sonnet, answer_lost_twp_qwen) need the prepared TU Wien IFC
(scripts/download_models.py tuwien-prepared) and are read from results/summary/ without it.

Outputs go to OUT (default paper/out/, or the environment variable BIMFORESIGHT_PAPER_OUT; every paper script reads
and writes there). The arguments, the traces folder and OUT are checked first: OUT, and every folder between it and
the repository root, must not be a symbolic link or junction; resolved, OUT must not be, contain or lie inside a
shipped input folder (results/, data/, prompts/, bimforesight/, scripts/, supplementary/, tests/) or the traces
folder, nor be or contain the repository root; and none of the build's output names in OUT may be a link. Then the
files this build writes (ARTIFACTS, by name) are removed from OUT, and nothing else, so a table or figure reads either
a summary regenerated in the same run or the shipped copy, never a file left by an earlier run. --check compares every
summary JSON regenerated in this run with its shipped copy in results/summary/, lists the shipped summaries read in
its place, and exits 1 on any difference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_ENV = "BIMFORESIGHT_PAPER_OUT"
OUT = Path(os.environ.get(OUT_ENV) or HERE / "out")
R = ROOT / "results"
# every file this build writes into OUT, and the only files it ever removes there
ARTIFACTS = (
    "compare_qwen.json", "compare_sonnet.json", "score_sonnet.json", "fp_gate.json", "tableA_fp_gate.csv",
    "tableA_fp_gate.tex", "flip_hosts_p12subset.json",
    *(f"trace_pointer_{m}{s}{x}" for m in ("qwen", "sonnet") for s in ("", "_i12") for x in (".json", "_episodes.csv")),
    *(f"trace_{k}_{m}.json" for k in ("breadth", "i12") for m in ("qwen", "sonnet")),
    "compare_twp_qwen.json", "compare_twp_sonnet.json", "answer_lost_twp_qwen.json", "twp_i2_feasibility.json",
    "twp_i2_accuracy.json",
    *(f"{n}.{x}" for n in ("fig1_teaser", "fig3_baseline", "fig4_main_frontier", "fig5_attribution",
                           "fig_i12_mechanism") for x in ("pdf", "png")),
    "table2_benchmark.json", "table2_benchmark.tex", "table4_main_results.csv", "table4_main_results.tex",
    "tableA3_twp.tex", "probe_h.json")
BANKS = f"{ROOT / 'data/mr48/bank'},{ROOT / 'data/hx/bank'}"
ITEMS = ROOT / "data/items/mr48_subset64.json"
QWEN = {"A0": [R / "mr48/qwen/a0", R / "hx/qwen/a0"], "P1": [R / "mr48/qwen/p1_p2"], "P2": [R / "mr48/qwen/p1_p2"],
        "P4": [R / "mr48/qwen/p4_m2"], "M2": [R / "mr48/qwen/p4_m2"], "I1": [R / "mr48/qwen/i1_i2"],
        "I2": [R / "mr48/qwen/i1_i2"]}
PREPARED_IFC = ROOT / "models/tuwien/prepared/tuwien_prepared.ifc"
PREPARED_SHA256 = "ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4"
SONNET = {"A0": [R / "mr48/sonnet/a0"], "P2": [R / "mr48/sonnet/p2"], "P4": [R / "mr48/sonnet/p4_m2"],
          "M2": [R / "mr48/sonnet/p4_m2"], "I1": [R / "mr48/sonnet/i1_i2"], "I2": [R / "mr48/sonnet/i1_i2"]}


def py(*args):
    cmd = [sys.executable, "-X", "utf8", *map(str, args)]
    print("$", " ".join(Path(a).name if i == 2 else str(a) for i, a in enumerate(cmd[2:], 2)), flush=True)
    r = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, **{OUT_ENV: str(OUT)}))
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {args[0]}")


def scores(dirs):
    return ",".join(str(d / "scores.csv") for d in dirs)


def sources(arms):
    return [f"{a}={scores(d)}" for a, d in arms.items()]


def traces_of(tdir, arms):
    return ",".join(sorted({str(tdir / d.relative_to(R)) for ds in arms.values() for d in ds}))


def prepared_ifc_ok():
    return PREPARED_IFC.is_file() and hashlib.sha256(PREPARED_IFC.read_bytes()).hexdigest() == PREPARED_SHA256


def is_link(p):
    """a symbolic link, a junction, or any other reparse point (Windows)"""
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(st.st_mode) or (hasattr(Path, "is_junction") and Path(p).is_junction()):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


INPUTS = ("results", "data", "prompts", "bimforesight", "scripts", "supplementary", "tests")   # shipped input folders


def out_problem(out, traces=None):
    """-> why `out` may not be the output root, or None: it (or a folder between it and the repository root) is a
    link or junction; resolved (os.path.realpath, so a link anywhere in either path is followed) it equals, contains or
    lies inside a shipped input folder or the traces folder, or equals or contains the repository root; or it exists
    and is not a folder. The default paper/out and folders outside the repository are allowed."""
    out = Path(os.path.abspath(out))
    roots = {ROOT, Path(os.path.abspath(__file__)).parents[1]}      # resolved and as given (mapped drives)
    chain = [out] + [q for q in out.parents if any(q.is_relative_to(r) and q != r for r in roots)]
    for q in chain:
        if is_link(q):
            return f"{q} is a symbolic link or junction: refused (pass a real folder with --out)"
    real = Path(os.path.realpath(out))
    root = Path(os.path.realpath(ROOT))
    if real == root or root.is_relative_to(real):
        return f"{out} is or contains the repository root: refused (pass paper/out or a folder outside the repository)"
    guarded = [root / d for d in INPUTS] + ([Path(os.path.realpath(traces))] if traces else [])
    for g in guarded:
        if real == g or real.is_relative_to(g) or g.is_relative_to(real):
            return (f"{out} resolves to {real}, which is, contains or lies inside the input folder {g}: refused "
                    f"(pass paper/out or a folder outside the repository)")
    if out.exists() and not out.is_dir():
        return f"{out} is not a folder"
    linked = [n for n in ARTIFACTS if is_link(out / n)]
    if linked:
        return f"{out} holds output names that are links or junctions ({', '.join(linked)}): refused, nothing written"
    return None


def clear_outputs():
    """remove the files of ARTIFACTS from OUT (nothing else): this run reads only what it regenerates"""
    OUT.mkdir(parents=True, exist_ok=True)
    old = [OUT / n for n in ARTIFACTS if (OUT / n).is_file()]           # out_problem refused any linked name
    for p in old:
        p.unlink()
    return len(old)


def check_summaries():
    """-> (differing, compared, shipped_read): the summary JSONs regenerated in this run that differ from
    results/summary/, the ones compared, and the shipped summaries that this run did not regenerate"""
    names = sorted(n for n in ARTIFACTS if n.endswith(".json") and (OUT / n).is_file()
                   and (R / "summary" / n).is_file())
    bad = [n for n in names if json.loads((OUT / n).read_text(encoding="utf-8"))
           != json.loads((R / "summary" / n).read_text(encoding="utf-8"))]
    shipped = sorted(p.name for p in (R / "summary").glob("*.json") if not (OUT / p.name).exists())
    return bad, names, shipped


def main(argv):
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--traces", help="the traces folder of the GitHub Release")
    ap.add_argument("--check", action="store_true",
                    help="compare the regenerated summary JSONs with results/summary/; exit 1 on a difference")
    ap.add_argument("--out", help=f"output folder (default: ${OUT_ENV} or paper/out); must not be a link or junction, "
                                  "an input folder of the repository or the traces folder")
    a = ap.parse_args(argv)
    t = Path(a.traces).resolve() if a.traces else None
    if t is not None and not t.is_dir():
        raise SystemExit(f"no traces folder at {t}")
    out = Path(os.path.abspath(a.out)) if a.out else Path(os.path.abspath(OUT))
    why = out_problem(out, t)
    if why:
        raise SystemExit(why)
    OUT = out
    print(f"cleared {clear_outputs()} files from {OUT}")
    py("scripts/compare_arms.py", "qwen", ITEMS, BANKS, *sources(QWEN), "--spread=I2:167161",
       f"--out={OUT / 'compare_qwen.json'}")
    py("scripts/compare_arms.py", "sonnet", ITEMS, BANKS, *sources(SONNET), "--tokens=token_axes:main_loop_total",
       "--spread=I2:95252", f"--out={OUT / 'compare_sonnet.json'}")
    py("paper/score_sonnet.py", "A0", "P2", "P4", "M2", "I1", "I2")
    py("paper/fp_gate.py")
    if t is not None:
        hosts = OUT / "flip_hosts_p12subset.json"
        py("paper/trace_pointer.py", "hosts", ITEMS, BANKS, hosts)
        for model, arms in (("qwen", QWEN), ("sonnet", SONNET)):
            main_arms = {k: v for k, v in arms.items() if k not in ("I1", "I2")}
            list_arms = {k: v for k, v in arms.items() if k in ("I1", "I2")}
            py("paper/trace_pointer.py", "run", hosts, ITEMS, BANKS, traces_of(t, main_arms),
               OUT / f"trace_pointer_{model}", *sources(main_arms))
            py("paper/trace_pointer.py", "run", hosts, ITEMS, BANKS, traces_of(t, list_arms),
               OUT / f"trace_pointer_{model}_i12", *sources(list_arms))
            py("paper/trace_breadth.py", hosts, ITEMS, BANKS, traces_of(t, arms), OUT / f"trace_breadth_{model}.json",
               *sources({k: v for k, v in arms.items() if k in ("A0", "I1", "I2")}))
            py("paper/trace_i12.py", hosts, ITEMS, BANKS, traces_of(t, list_arms), scores(arms["I1"]),
               OUT / f"trace_i12_{model}.json", f"--model={model}")
        if prepared_ifc_ok():                            # the TWP comparisons read the TU Wien query engine
            py("paper/compare_twp.py", R / "twp/qwen/a0_m2", ROOT / "data/twp/bank", OUT / "compare_twp_qwen.json",
               t / "twp/qwen/a0_m2")
            py("paper/compare_twp_sonnet.py", R / "twp/sonnet/a0", R / "twp/qwen/a0_m2",
               OUT / "compare_twp_sonnet.json", t / "twp/sonnet/a0", t / "twp/qwen/a0_m2")
            py("paper/answer_lost_twp.py", R / "twp/qwen/a0_m2", OUT / "answer_lost_twp_qwen.json",
               t / "twp/qwen/a0_m2")
        else:
            print("skip: no prepared TU Wien IFC; compare_twp_*, answer_lost_twp_qwen are read from results/summary/")
    else:
        print("skip: no --traces; trace-derived summaries are read from results/summary/")
    if prepared_ifc_ok():
        py("paper/twp_i2_feasibility.py", OUT / "twp_i2_feasibility.json")
        py("paper/twp_i2_accuracy.py", OUT / "twp_i2_accuracy.json")
    else:
        print("skip: no prepared TU Wien IFC; twp_i2_feasibility / twp_i2_accuracy are read from results/summary/")
    for s in ("fig1_teaser.py", "fig3_baseline.py", "fig4_frontier.py", "fig5_attribution.py", "fig5_mechanism.py",
              "tab_benchmark.py", "tab_main.py", "tab_twp.py", "probe_h.py"):
        if (HERE / s).exists():
            py("paper/" + s)
    print(f"done: {OUT}")
    if a.check:
        bad, names, shipped = check_summaries()
        print(f"check: {len(names) - len(bad)} of {len(names)} regenerated summary JSONs equal results/summary/"
              + (f"; differ: {bad}" if bad else ""))
        print(f"read from results/summary/ (not regenerated in this run): {shipped}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
