# BIM-Foresight: Why LLM Agents Miss Side Effects of Building Model Edits, and Which Remedies Work

Code, benchmark data and per-episode results of the paper: a diagnostic benchmark that asks an LLM agent to foresee,
before an edit runs, which compliance checks of an IFC building model the edit will break.

Paper: [paper/BIM-Foresight.pdf](paper/BIM-Foresight.pdf)

![Pipeline (Figure 2)](paper/fig2_pipeline.png)

## Overview

An agent receives read-only query tools over an unedited IFC building, threshold compliance rules (R1-R7, and R8 on the
TU Wien building), a contract that states how geometry regenerates after an edit, and one edit (for example: move wall
W49 by +0.20 m along y). It must name every check instance whose pass/fail status will change. Ground truth is exact:
the kernel applies the edit with IfcOpenShell, re-solves joined walls, hosted openings and room polygons, and re-runs
every rule. Each damaging edit of four of the six edit types has a paired control edit that moves a check toward its
limit without crossing it. Every missed flip is attributed from the tool outputs the agent actually received: an
input that was never fetched (acquisition miss) or one that was fetched and misjudged (post-acquisition miss).

The benchmark has three suites: MR48 (12 procedural buildings, 64 edits; Probe H), its 16-building extension (HX,
32 cross-corridor items) and a 23-item probe on a real permit building from TU Wien (TWP). The study compares six
inference-time conditions (P1, P2, P4, M2, I1, I2) with the baseline A0 and with equal-token re-running (A1) on
Qwen3.8-27B and Claude Sonnet 5.5.

## Repository layout

```
bimforesight/   kernel (model, rules R1-R7, truth), benchmark (MR48, HX, TWP, bank), agent (query tools, prompts,
                episode loop, vLLM runner, Claude Agent SDK runner), conditions (P1/P2, P4/M2, I1, I2), scoring, stats
data/           MR48 and HX scenes, aliases, banks and prompts; TWP bank and prompts; item lists; arm definitions;
                compiled I2 rule maps; I1/I2 candidate lists
prompts/        system prompt and every arm's prompt text, verbatim
results/        per-episode scores behind every number (probe_h, mr48, hx, twp), the summary JSONs, and examples/:
                four example traces (one hit and one miss per model on H01_route_2hop)
scripts/        build_benchmark, run_agent, score_run, compare_arms, download_models, slurm/ templates
paper/          the paper (BIM-Foresight.pdf) and one script per table and figure; make_all.py rebuilds them into
                paper/out/
supplementary/  appendix numbers: full-state pilots, Probe T, real-model audit, engine cross-check, EOS diagnostic,
                rule consistency (scripts, stored inputs and result JSONs)
tests/          unit and regression tests
```

## Setup

Analysis and benchmark code: Python 3.13.

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
```

Serving Qwen needs a separate Python 3.12 environment with `requirements-serving.txt` (vLLM 0.32.0, CUDA GPU). It
runs vLLM only; every other step of a Slurm job (weights check, server arguments, the episode runner) runs with the
analysis environment above, whose interpreter the job takes from `ANALYSIS_PY` (an absolute path).

## Reproduce the paper

All commands run from the repository root, on CPU, without model calls.

| Paper element | Command | Output (paper/out/) | GPU / API |
|---|---|---|---|
| Figure 1 | `python paper/fig1_teaser.py` | `fig1_teaser.{pdf,png}` | no |
| Figure 2 | drawn diagram, shipped as `paper/fig2_pipeline.{pdf,png}` (no source script) | - | - |
| Table 2 (benchmark suites) | `python paper/tab_benchmark.py` | `table2_benchmark.{tex,json}` | no |
| Section 4.2 (Probe H numbers, annotator kappa) | `python paper/probe_h.py` | `probe_h.json` | no |
| Figure 3 | `python paper/fig3_baseline.py` | `fig3_baseline.{pdf,png}` | no |
| Holm family, permutation tests, bootstrap CIs, matched A1 | `python scripts/compare_arms.py ...` (called by make_all) | `compare_{qwen,sonnet}.json` | no |
| Figure 4, Table 4 | `python paper/fig4_frontier.py`, `python paper/tab_main.py` | `fig4_main_frontier.*`, `table4_main_results.{tex,csv}` | no |
| 5% over-reporting gate (Figure 4 b, d; Gate column of Table 4) | `python paper/fp_gate.py` | `fp_gate.json` (all 13 rows) | no |
| Figure 5 | `python paper/fig5_attribution.py`, `python paper/fig5_mechanism.py` | `fig5_attribution.*`, `fig_i12_mechanism.*` | no |
| Section 4.3 trace numbers | `python paper/make_all.py --traces <traces>` | `trace_pointer_*`, `trace_i12_*`, `trace_breadth_*` | no (needs traces) |
| Table A3, Section 4.4 | `python paper/tab_twp.py` (TWP summaries: `make_all --traces`) | `tableA3_twp.tex`, `compare_twp_*.json`, `answer_lost_twp_qwen.json` | no |
| TWP I2 feasibility and list accuracy (Section 4.4) | `python paper/twp_i2_feasibility.py paper/out/twp_i2_feasibility.json`, `python paper/twp_i2_accuracy.py paper/out/twp_i2_accuracy.json` (called by make_all when the prepared TU Wien IFC is present) | `twp_i2_{feasibility,accuracy}.json` | no |
| Table 3 token multiples | `compare_{qwen,sonnet}.json` `matched_budget.<arm>.ratio` | - | no |
| Tables A1, A2 | rule thresholds in `bimforesight/kernel/rules.py`; serving setup in `scripts/slurm/vllm_config.json` and `bimforesight/agent/claude_sdk/` | - | - |
| Everything above | `python paper/make_all.py [--traces <traces>] [--check] [--out OUT]` | `paper/out/` (or OUT) | no |
| Rebuild the benchmark | `python scripts/build_benchmark.py mr48 --out OUT` (also `hx`), then `compare OUT data/mr48` | bank, scenes, prompts | no |
| Rebuild the I1 / I2 candidate lists | `python scripts/build_benchmark.py lists --out OUT` (compares every list byte for byte with `data/candidate_lists/`; the TWP list needs the prepared TU Wien IFC) | `OUT/candidates_*.json` | no |
| Re-freeze the I2 rule maps from their compiles | `python -m bimforesight.conditions.rule_map check --model qwen --compiles <traces>/rule_map_compiles/qwen` (also `sonnet`) | - | no |
| Re-score a run | `python scripts/score_run.py results/mr48/qwen/a0 --traces <traces>/mr48/qwen/a0 --check` (`--out FILE` writes the re-scored rows) | - | no |
| Appendix: pilots, Probe T, audits, engine cross-check, EOS, rule consistency | see [Supplementary material](#supplementary-material) | `supplementary/<folder>/` | see there |

Without `--traces`, the trace-derived summaries are read from `results/summary/`; without the prepared TU Wien IFC
(see [Data and licenses](#data-and-licenses)), so are the TWP summaries (the two TWP I2 summaries and, with
`--traces`, `compare_twp_*` and `answer_lost_twp_qwen`). `make_all.py` writes to `paper/out/` or to `--out OUT` (also
`BIMFORESIGHT_PAPER_OUT`); it checks its arguments, the traces folder and the output folder first, refuses an output
folder that is (or lies inside the repository below) a symbolic link or junction, and then removes from it only the
files it writes itself, by name, so every run reads either what it regenerated or the shipped copy. `--check` compares
every summary JSON it regenerated with its copy in `results/summary/` and exits 1 on a difference. The generated
`.tex` files hold the table bodies as the paper prints them; figure captions are not generated. `score_run.py` exits 1
when the traces folder or a run's trace is missing, and with `--check` on any outcome difference.

`python -m unittest discover -s tests` (set `BIMFORESIGHT_TRACES=<traces>` for the trace tests) checks: one MR48
building (H02) rebuilt from the seed against the shipped bank, the episode schedules, the first six MR48 and the first
six HX bank records in file order recomputed from their IFC, and that no control record flips a check
(`test_bank_golden`; `python scripts/build_benchmark.py replay --suite mr48` and `--suite hx` recompute every record;
MR48 alone takes more than 40 minutes on one desktop CPU); the runners' attempt rules and request contents
(`test_runtime`); a new Qwen run end to end through a mock vLLM server, scoring of a Sonnet run dir and the TWP digest
check (`test_new_run`); the Slurm job script with an inert serving environment, up to vLLM startup
(`test_slurm_script`, needs bash); a `make_all` run into a temporary output folder that ignores a stale summary and
keeps unrelated files, and the refusal of a linked output folder (`test_paper_cache`; the repository's `paper/out/` is
not touched); the Release URLs and the `--from` path of `download_models.py`, offline (`test_download_models`); the
offline supplementary steps (`test_supplementary`); and, with the traces, the re-scoring of every shipped run
(`test_rescore`), the replay of recorded Qwen episodes (`test_replay`) and the tool outputs and prompts against the
recorded traces (`test_tools_prompts`). Figures are not compared by the tests.

### Supplementary material

Each folder of `supplementary/` holds the scripts behind its appendix numbers and the shipped result JSON. `--check`
re-derives the result and compares every number with the shipped file (`supplementary/same_numbers.py`);
`tests/test_supplementary.py` runs the fast offline steps. Commands run from the repository root; a script named
without a path lies in the row's folder (`supplementary/<folder>/`). The real-model audit reads the third-party IFCs
listed in `supplementary/real_model_audit/models.json` (`AUDIT_MODELS` or `--models`; `python
scripts/download_models.py audit` puts them in `models/`, the default) and writes to `AUDIT_OUT`.

| Folder: paper numbers | Re-derive (no model call) | Needs a model or GPU |
|---|---|---|
| `full_state_pilots`: 7/118 misses; three-room GEO 18/18, REL 16/18, BEH 17/18, 0/27 FP; Probe S 22/24, 0/8 FP; Probe D 11/12 vs 12/12; Probe M 3D 7/8, 2D 8/8, 0/6 FP; Qwen3.5-27B 8/8 parseable (1/9 truncated) | `python supplementary/full_state_pilots/score_<pilot>.py --check`, pilot = `three_room`, `scale`, `decoy`, `multilayer`, `qwen_full_state` (stored prompts, replies and truth in `data/`) | `run_sonnet.py <pilot> --out DIR --execute`; `run_qwen_full_state.py --out DIR` (GPU >= 70 GB) |
| `probe_t`: 5/22 genuine misses on MR48, 0/6 FP | `python supplementary/probe_t/score.py --check`; rebuild of buildings, bank, prompts and schedule: `python supplementary/probe_t/build.py --out OUT --compare` (3 min) | `run_sonnet.py --run --run-dir DIR` (`--check` is offline) |
| `real_model_audit`: RWTH DigitalHub 4,892 elements, 11,540,018 characters (about 2.9 M tokens) | `python supplementary/real_model_audit/dump_size.py --models DIR --check` (DIR: the IFCs of `models.json`; MR18 and MR48 need none) | - |
| `real_model_audit`: 0 regeneration errors in 146 moves; full pass 40/45, 20/20, 51/72, 0/9 | with `AUDIT_MODELS=DIR`: `regeneration/profile.py`, `regeneration/check1.py`, `regeneration/check2.py` (single walls), `check2.py rwth tuwien schep --all-candidates`, `check2.py dcr --all-candidates --cap=20`, then `regeneration/sweep_summary.py --check` (about 1 h) | - |
| `real_model_audit`: 1,660 TU Wien moves, 1,043 admissible, 277 / 59 with a change at d = 2 / d >= 3; about 5-8 items beyond one hop | `mining/impact.py --ruleset A --procs 12` (and `B`), `mining/travel_sweep.py`, `mining/remine.py`, `mining/yield_rwth.py --procs 12` then `--relaxed`, then `mining/check.py` (about 1 h; prepared TU Wien IFC from `scripts/download_models.py tuwien-prepared`) | - |
| `engine_crosscheck`: IfcOpenShell's wall regeneration gives the kernel's flips and margins on 96/96 MR48 items (64 + 32) | `python supplementary/engine_crosscheck/crosscheck.py --procs 16 --check` | - |
| `eos_sensitivity`: premature EOS 14/14,098 MR48 and 11/1,417 TWP turns; 50/50 prompt-length checks, 47 retained turns, 23/23 identical top-1, 0.0 control hazard over 1.09 M tokens; MTP on/off 3/92 vs 1/92 (p = 0.62); M2 vs P4 Holm p 0.050 -> 0.078 without the 14 episodes | `premature_eos.py --check`, `contexts.py --check <traces>/eos/contexts.json`, `summarize_eos.py --check` (these three need the traces); `resample_eos.py summarize --check`; `sensitivity.py --check` | `score_eos.py score` and `resample_eos.py generate` (GPU, vLLM); `score_eos.py render`, `h4_template.py` (checkpoint tokenizer) |
| `rule_consistency`: 0/576 baseline and 0/6,144 R7 prompt-to-checker mismatches (Table A1) | `python supplementary/rule_consistency/audit.py --check` | - |

## Run new episodes

```
# 1. items and arms (suites: mr48, mr48_a0, hx, twp; arms A0 P1 P2 P4 M2 I1 I2, on twp A0 and M2; --k repeats)
python scripts/run_agent.py prepare --model qwen --arm I2 --suite mr48 --k 2 --out runs/qwen_i2

# 2a. Qwen on Slurm: one array task per shard; fill in the <placeholders> of scripts/slurm/ and
#     scripts/slurm/vllm_config.json first (output_root "runs": the shard dirs go to runs/<run-name>/shard_NNN)
export CODE=$PWD                                     # the repository root
export ANALYSIS_PY=$PWD/.venv/bin/python             # absolute path: the analysis environment (requirements.txt)
export VLLM_VENV=<the serving environment>           # requirements-serving.txt; used for vLLM only
python scripts/run_agent.py qwen split --items runs/qwen_i2/items.json --arms runs/qwen_i2/arms.json --run-name qwen_i2 --out runs/qwen_i2/shards
N=$(python -c "import json; print(json.load(open('runs/qwen_i2/shards/split.json'))['n_shards'])")
sbatch --array=0-$((N-1)) scripts/slurm/shard.sbatch runs/qwen_i2/shards Qwen3.8-27B-FP8
python scripts/run_agent.py qwen merge --run-dir runs/qwen_i2 --split runs/qwen_i2/shards
python scripts/run_agent.py qwen score --run-dir runs/qwen_i2 --split runs/qwen_i2/shards

# 2b. Sonnet through the Claude Agent SDK (TWP runs: add --token-cap N)
python scripts/run_agent.py prepare --model sonnet --arm A0 --suite mr48 --k 5 --out runs/sonnet_a0
python scripts/run_agent.py sonnet run --items runs/sonnet_a0/items.json --arms runs/sonnet_a0/arms.json --run-dir runs/sonnet_a0
python scripts/run_agent.py sonnet score --items runs/sonnet_a0/items.json --arms runs/sonnet_a0/arms.json --run-dir runs/sonnet_a0
```

`score` writes `<run-dir>/merged/scores.csv` with the columns of the shipped `results/*/scores.csv`. A TWP run also
needs the prepared TU Wien IFC (`python scripts/download_models.py tuwien-prepared`); every TWP attempt binds a digest
of the TWP suite files, and a resumed run or `score` is refused when the files on disk give another one.

Qwen runs use an OpenAI-compatible vLLM server (`Qwen/Qwen3.8-27B-FP8`, revision c3a462cc, T=0.6, top-p 0.95,
top-k 20, 262K context). Fetch the weights at the pinned revision and record it; each job checks the `REVISION` file
before it starts vLLM (`python scripts/run_agent.py qwen check-weights`):

```
hf download Qwen/Qwen3.8-27B-FP8 --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81 --local-dir <MODEL_DIR>/Qwen3.8-27B-FP8
echo c3a462cc3d38cf351f3b26cbd763469eeb74ef81 > <MODEL_DIR>/Qwen3.8-27B-FP8/REVISION
```

Sonnet runs use the Claude Agent SDK 0.2.189 with an in-process MCP tool server, no built-in tools, and the SDK options
`setting_sources=[]`, `skills=[]`, `plugins=[]` that keep the tested model isolated; they need a Claude account login
for the SDK. A usage-limit signal holds the run: the affected episode is voided (no attempt used) and `sonnet run` exits
3; run it again after the reset.

An infrastructure failure (HTTP 408/429/5xx, transport error) is archived and the episode re-runs: Qwen 2 attempts,
then the shard stops (exit 2) and `qwen resolve --run-dir <shard dir> --attempt-id ID --note "<failure>" --retry` on the
attempt that holds the stop grants one third attempt; Sonnet 2 attempts, Sonnet on TWP 4. An attempt left open by a
killed job or process is recorded as an infrastructure attempt with `qwen resolve ... --retry` or `sonnet resolve
--run-dir DIR --attempt-id ID --note "..."`, then the shard or run is started again. Every other outcome is final (an
unscoreable answer counts as a miss). Cost is counted in tokens only; the runners keep no USD budget. The runners
were tested offline with fakes and by replaying recorded episodes; no live model call was made while packaging this
repository.

## Data and licenses

MR48 and HX buildings are generated by this code (fixed generator seed 20261201); their IFC files ship in `data/`.
The Probe H miss causes in `results/probe_h/annotations/` were labelled by two LLM annotators. The third-party models
are not redistributed in this repository (one modified file is a Release asset, below); `scripts/download_models.py`
fetches each one from its source and checks its sha256:

| Model (path under `models/`) | Source | License and attribution | Used by |
|---|---|---|---|
| TU Wien permit building, `tuwien/RealWorldTestModel-EscapeRouteAnalysis-ZDB-v2.ifc` | https://researchdata.tuwien.ac.at/records/wzp90-dmf60 | CC-BY-4.0; S. Fischer, C. Schranz, H. Urban, D. Pfeiffer, L. Flamm, "Real-World Test Model for Escape Route Analysis in IFC format", version 2.0.0, TU Wien Research Data, 2024, https://doi.org/10.48436/wzp90-dmf60 (paper: Fischer et al. 2023, Automation in Construction 156, 105092) | TWP (prepared copy), real-model audit |
| RWTH DigitalHub, `rwth/DigitalHub_FM-{ARC,HZG,LFT,SAN}_v2.ifc`, `rwth/FM_ARC_DigitalHub_with_SB_v1.ifc` | https://github.com/RWTH-E3D/DigitalHub | MIT; copyright notice in the repository | real-model audit |
| DURAARK DC Riverside office, `dcr/NVW_DCR-LOD_ifc.zip` (unpacked into `dcr/`) | https://tib.eu/data/duraark/BuildingData/01_IFC/NVW_DCR-LOD_ifc.zip | as stated on the DURAARK data page; downloaded from its source, not redistributed | real-model audit |
| Schependomlaan, `schependomlaan/IFC Schependomlaan.ifc` | https://github.com/jakob-beetz/DataSetSchependomlaan | CC-BY-4.0; attribution as given in the dataset repository | real-model audit |

The TWP probe binds the prepared TU Wien model `tuwien_prepared.ifc` (sha256 ac3ba702ced52f789c1aa4115e91a82c8a0dd27af774cdc68810c68c477bb1d4),
a modified copy of the TU Wien model under CC-BY-4.0 (attribution above): wall axes, wall joins
(IfcRelConnectsPathElements) and material layer sets were re-authored so that walls regenerate after an edit; no
spaces, doors or windows were added or removed. Two ways to obtain it:

1. `python scripts/download_models.py tuwien-prepared` downloads it from the latest Release
   (https://github.com/lxt1122/BIM-Foresight/releases/latest/download/tuwien_prepared.ifc) into
   `models/tuwien/prepared/`, or `... tuwien-prepared --from FILE` takes a copy downloaded by hand; the sha256 is
   checked either way.
2. `python scripts/download_models.py tuwien` downloads the original model and prepares it locally into
   `models/tuwien/local/`. The geometry is the same, but the file differs in IfcOwnerHistory timestamps and in the
   GlobalIds of newly created relation entities, so its sha256 differs from the one the TWP bank binds and the TWP
   runners refuse it.

`python scripts/download_models.py audit` fetches every model of the real-model audit
(`supplementary/real_model_audit/models.json`).

## Traces

Full episode traces (every request, reply and tool result) are the asset `BIM-Foresight-traces.zip` of the latest
Release (https://github.com/lxt1122/BIM-Foresight/releases). Four of them ship in `results/examples/`. Download and
unpack them (into `traces/`, which git ignores; `traces/SHA256SUMS` lists the sha256 of every file):

```
curl -L -o BIM-Foresight-traces.zip https://github.com/lxt1122/BIM-Foresight/releases/latest/download/BIM-Foresight-traces.zip
python -m zipfile -e BIM-Foresight-traces.zip .
```

Unpacked, they mirror `results/`: `traces/<suite>/<model>/<arm>/traces/<runner>/<episode_id>.json`, plus
`traces/rule_map_compiles/` (the raw I2 compile responses). Pass the folder to `paper/make_all.py --traces traces`,
`scripts/score_run.py --traces` and `tests/` (environment variable `BIMFORESIGHT_TRACES=traces`).

## Citation

See `CITATION.bib`.

## License

MIT, for the code and for the benchmark data, results and traces in this repository and its Release (see
[LICENSE](LICENSE)). Third-party building models keep their own licenses (see [Data and licenses](#data-and-licenses)).
