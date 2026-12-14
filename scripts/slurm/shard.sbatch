#!/bin/bash
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<GPU_PARTITION>
#SBATCH --gres=gpu:<GPU_TYPE>:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --job-name=bimforesight-shard
#SBATCH --output=<LOG_DIR>/%x-%A_%a.out
# One array task = one shard on one GPU (A100 80 GB or H200). --time must equal vllm_config.json runner.time_limit_s.
#   sbatch --array=<shard indices> scripts/slurm/shard.sbatch <shards dir> Qwen3.8-27B-FP8
# On H200 the FP8 weights run as W8A8; vLLM's DeepGEMM kernel needs nvcc >= 12.9, so the CUTLASS kernel is used.
export VLLM_USE_DEEP_GEMM=0
exec bash "${CODE:?set CODE to the repository root}/scripts/slurm/run_shard.sh" "$@"
