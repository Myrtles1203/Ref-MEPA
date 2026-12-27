#!/usr/bin/env python3
"""Verify the actual bytes of all frozen model files without using CUDA."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transferbench.common import ROOT, load_config, verify_models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/three_transfer.json")
    parser.add_argument("--models-config", type=Path, default=ROOT / "configs/models.json")
    args = parser.parse_args()
    report = verify_models(load_config(args.config, args.models_config), force=True)
    print(json.dumps({"status": report["status"], "verification": report["initial_verification"],
                      "receipt_path": report["receipt_path"],
                      "models": {name: len(files) for name, files in report["expected_model_files"].items()}}, indent=2))
