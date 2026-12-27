#!/usr/bin/env bash
set -euo pipefail

# At most six physical GPUs. The caller may choose another six-card subset,
# e.g. DEVICES=0,1,3,4,6,7; no phase is allowed to spill to unselected cards.
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: bash scripts/start_6gpu.sh WORK_DIR TOTAL_NEW_GPU_HOURS [MODELS_CONFIG]" >&2
  exit 2
fi
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_dir"
work_dir="$1"
budget_hours="$2"
models_config="${3:-configs/models.json}"
devices="${DEVICES:-0,1,2,3,4,5}"
python -B -m zqbench plan --devices "$devices"
python -B -m zqbench verify-inputs
if [[ ! -f "$work_dir/memory_profile.json" ]]; then
  python -B -m zqbench profile --work-dir "$work_dir" --models-config "$models_config" --devices "$devices" --budget-gpu-hours "$budget_hours"
fi
if [[ ! -f "$work_dir/calibration.json" ]]; then
  python -B -m zqbench calibrate --work-dir "$work_dir" --models-config "$models_config" --devices "$devices" --budget-gpu-hours "$budget_hours"
fi
python -B -m zqbench run --work-dir "$work_dir" --models-config "$models_config" --devices "$devices" --budget-gpu-hours "$budget_hours"
if [[ ! -f "$work_dir/candidate_seal.json" ]]; then
  echo "Generation paused/incomplete. Check status and resume with the same cumulative ledger." >&2
  exit 1
fi
python -B -m zqbench score --work-dir "$work_dir" --models-config "$models_config" --devices "$devices" --budget-gpu-hours "$budget_hours"
python -B -m zqbench analyse --work-dir "$work_dir" --models-config "$models_config" --devices "$devices"
