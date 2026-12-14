#!/bin/bash
# One array task = one shard: start vLLM on a per-job loopback port with a per-job key, wait for /health, run every
# arm of the shard's items, stop vLLM and exit with the runner's rc.
#   run_shard.sh <shards_dir> <model_key> [config]
# Environment: CODE (repository root), ANALYSIS_PY (absolute path of the Python of the analysis environment,
# requirements.txt: every run_agent.py call), VLLM_VENV (the serving environment, requirements-serving.txt: vLLM only).
# Exit before vLLM starts: 2 = refused (ANALYSIS_PY or the weights check), 3 = no shard file; 4 = vLLM did not start.
set -uo pipefail
SHARDS=${1:?shards dir}
MODEL=${2:?model key}
CODE=${CODE:?set CODE to the repository root}
CFG=${3:-$CODE/scripts/slurm/vllm_config.json}
PY=${ANALYSIS_PY:-}
case "$PY" in
  /*|[A-Za-z]:[\\/]*) ;;
  *) echo "REFUSED: set ANALYSIS_PY to the absolute path of the analysis environment's python (requirements.txt)"
     exit 2 ;;
esac
[ -f "$PY" ] && [ -x "$PY" ] || { echo "REFUSED: ANALYSIS_PY=$PY is not an executable file"; exit 2; }
VENV=${VLLM_VENV:?set VLLM_VENV to the Python 3.12 environment with vllm 0.32.0}
LOGS=${LOG_DIR:-.}
JOB_T0=$(date +%s)
IDX=$(printf '%03d' "${SLURM_ARRAY_TASK_ID:?submit with --array=<shard indices>}")
SHARD=$SHARDS/shard_$IDX.json
JOB=${SLURM_JOB_ID:?not in a Slurm job}
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost HF_HUB_OFFLINE=1
[ -f "$SHARD" ] || { echo "REFUSED: no shard file $SHARD"; exit 3; }
"$PY" "$CODE/scripts/run_agent.py" qwen check-weights --config "$CFG" --model "$MODEL" || exit 2
PORT=$(( 20000 + JOB % 20000 ))
export VLLM_API_KEY=$("$PY" -c 'import secrets; print(secrets.token_hex(24))')
mapfile -t ARGS < <("$PY" "$CODE/scripts/run_agent.py" qwen serve-args --config "$CFG" --model "$MODEL" --port "$PORT" | tr -d '\r')
SLOG=$LOGS/vllm-server-$MODEL-$JOB.log
T0=$(date +%s)
PATH="$VENV/bin:$PATH" "$VENV/bin/vllm" serve "${ARGS[@]}" > "$SLOG" 2>&1 &      # only vLLM sees the serving env
SERVER=$!
stop_server() { kill "$SERVER" 2>/dev/null; for _ in $(seq 60); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -9 "$SERVER" 2>/dev/null; wait "$SERVER" 2>/dev/null; }
trap stop_server EXIT
until curl -sf --max-time 10 "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 "$SERVER" 2>/dev/null || { echo "STARTUP FAILED"; tail -40 "$SLOG"; exit 4; }
  [ $(( $(date +%s) - T0 )) -gt 900 ] && { echo "STARTUP TIMEOUT"; tail -40 "$SLOG"; exit 4; }
  sleep 5
done
STARTUP_S=$(( $(date +%s) - T0 ))
"$PY" "$CODE/scripts/run_agent.py" qwen run --config "$CFG" --model "$MODEL" --shard "$SHARD" \
  --base-url "http://127.0.0.1:$PORT/v1" --job-id "$JOB" --startup-s "$STARTUP_S" --job-start-epoch "$JOB_T0"
RC=$?
echo "runner_rc=$RC (0 = shard final, 3 = held: resubmit this index, 2 = stopped: inspect, 5 = input check failed)"
exit $RC
