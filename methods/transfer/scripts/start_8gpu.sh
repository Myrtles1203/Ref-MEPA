#!/usr/bin/env bash
set -euo pipefail

# Usage: bash scripts/start_8gpu.sh WORK_DIR GPU_HOURS [CONFIG] [MODELS_CONFIG]
# GPU_HOURS is the cumulative cap for this work directory, including retries.
if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: bash scripts/start_8gpu.sh WORK_DIR GPU_HOURS [CONFIG] [MODELS_CONFIG]" >&2
  exit 2
fi
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
work_dir="$(realpath -m -- "$1")"
gpu_hours="$2"
config="${3:-${CONFIG:-$repo_dir/configs/three_transfer.json}}"
models_config="${4:-${MODELS_CONFIG:-$repo_dir/configs/models.json}}"
devices="${DEVICES:-auto}"
config="$(realpath -m -- "$config")"
models_config="$(realpath -m -- "$models_config")"
python_bin="${PYTHON:-python}"
stages="${STAGES:-verify-inputs prepare-inputs profile calibrate run seal score analyse}"

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
cd -- "$repo_dir"

# Each invocation verifies the frozen inputs and ledger. Downloads, parameter
# changes and budget increases are explicit operations outside this script.
for stage in $stages; do
  if [[ "$stage" == prepare-inputs ]]; then
    mapfile -t preparation_paths < <("$python_bin" - "$config" <<'PY'
from pathlib import Path
import sys
from transferbench.common import ROOT, read_json
config = read_json(sys.argv[1])
for key in ("auxiliary_config", "prepared_inputs", "manifest", "calibration_manifest"):
    path = Path(config[key]).expanduser()
    print((path if path.is_absolute() else ROOT / path).resolve())
PY
    )
    if "$python_bin" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p.get("sealed") is True else 1)' \
        "${preparation_paths[1]}" 2>/dev/null; then
      # Verification is read-only: a new CPU receipt would change the frozen SHA.
      "$python_bin" - "$config" "$models_config" <<'PY'
import sys
from transferbench.common import load_config
from transferbench.runtime import verify_prepared_inputs
verify_prepared_inputs(load_config(sys.argv[1], sys.argv[2]))
print("Prepared source phonemes are sealed and verified.")
PY
    else
      if [[ -f "$work_dir/workspace_identity.json" ]]; then
        echo "Frozen workspace has no sealed phoneme input; preserve it and inspect status before preparing a new artifact." >&2
        exit 1
      fi
      "$python_bin" -B scripts/prepare_inputs.py --device cpu \
        --auxiliary-config "${preparation_paths[0]}" --output "${preparation_paths[1]}" \
        --manifest "${preparation_paths[2]}" --calibration-manifest "${preparation_paths[3]}"
    fi
    continue
  fi
  "$python_bin" -B -m transferbench "$stage" \
    --config "$config" --models-config "$models_config" \
    --work-dir "$work_dir" --devices "$devices" --budget-gpu-hours "$gpu_hours"
  case "$stage" in
    profile)
      "$python_bin" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p.get("status")=="complete" else "Memory profile is incomplete; inspect status and resume with the same cap.")' \
        "$work_dir/memory_profile.json"
      ;;
    calibrate)
      "$python_bin" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p.get("implementation_gate_passed") is True else "Calibration diagnostics block formal generation; inspect calibration.json.")' \
        "$work_dir/calibration.json"
      ;;
    run)
      if [[ ! -f "$work_dir/candidate_seal.json" ]]; then
        echo "Generation is incomplete; inspect status and resume with the same cap." >&2
        exit 1
      fi
      ;;
    score)
      "$python_bin" - "$work_dir/scoring/rows.jsonl" <<'PY'
import json
import sys
with open(sys.argv[1]) as stream:
    pending = [row for row in map(json.loads, stream) if row.get("status") == "infra_unknown"
               and row.get("missing_reason") != "generation_not_complete"]
if pending:
    sys.exit("Scoring is incomplete; resume with the same cap before writing final analysis.")
PY
      ;;
  esac
done
