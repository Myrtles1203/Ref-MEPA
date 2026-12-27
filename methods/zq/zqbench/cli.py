"""Command line entry; planning and verification do not initialize CUDA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .common import ROOT, load_config, parse_devices, read_json, verify_inputs
from . import runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "verify-inputs", "profile", "calibrate", "run",
                                            "status", "score", "analyse", "_worker"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/fair_whisper.json")
    parser.add_argument("--models-config", type=Path)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs/librispeech100")
    parser.add_argument("--devices", default=None, help="1–6 physical GPU indices or full UUIDs, comma separated")
    parser.add_argument("--budget-gpu-hours", type=float,
                        help="Cumulative new-work-directory cap, shared by profile/calibration/generation/scoring")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=50000)
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        if args.job is None:
            parser.error("Worker needs --job")
        return runtime.worker(args.job)
    if args.command == "status":
        result = runtime.status(args.work_dir)
    elif args.command == "verify-inputs":
        # This remains useful before a local models.json exists.
        result = verify_inputs()
    else:
        if args.command == "plan" and args.models_config is None:
            config = read_json(args.config)
            for key in ("manifest", "calibration_manifest"):
                path = Path(config[key])
                config[key] = str(path if path.is_absolute() else ROOT/path)
        else:
            config = load_config(args.config, args.models_config)
        devices = parse_devices(args.devices or config["devices"])
        if args.command in ("profile", "calibrate", "run", "score") and args.budget_gpu_hours is None:
            parser.error("GPU execution requires an explicit --budget-gpu-hours cap")
        if args.command == "plan":
            result = runtime.plan(config, devices)
        elif args.command == "profile":
            result = runtime.profile(config, args.work_dir, devices, args.budget_gpu_hours)
        elif args.command == "calibrate":
            result = runtime.calibrate(config, args.work_dir, devices, args.budget_gpu_hours)
        elif args.command == "run":
            result = runtime.run_comparison(config, args.work_dir, devices, args.budget_gpu_hours)
        elif args.command == "score":
            result = runtime.score(config, args.work_dir, devices, args.budget_gpu_hours)
        elif args.command == "analyse":
            from .analysis import analyse
            result = analyse(args.work_dir, config["manifest"],
                             args.output_dir or args.work_dir/"analysis", bootstrap=args.bootstrap)
        else:
            raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0
