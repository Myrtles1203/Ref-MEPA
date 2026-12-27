#!/usr/bin/env python3
"""Freeze source-reference phoneme boundaries using local models and CPU only.

Requires phonemizer and the system espeak-ng library (apt install espeak-ng).
No model is downloaded.  Both the frozen 100-pair manifest and original six
calibration pairs are prepared by default; failures leave an INCOMPLETE file
and a nonzero exit status.  Rerunning resumes verified successful records.
CTC blanks are assigned to neighboring phones; acoustic silence is not inferred.
"""
from pathlib import Path
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transferbench.common import ROOT, write_json
from transferbench.preparation import prepare_inputs


class _Tee:
    def __init__(self, stream, transcript):
        self.stream, self.transcript = stream, transcript

    def write(self, value):
        self.stream.write(value)
        self.transcript.write(value)
        self.transcript.flush()
        return len(value)

    def flush(self):
        self.stream.flush()
        self.transcript.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auxiliary-config", type=Path, default=ROOT / "configs/auxiliary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/prepared_inputs.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    parser.add_argument("--calibration-manifest", type=Path, default=ROOT / "data/calibration/manifest.json")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    log_path = args.output.with_suffix(args.output.suffix + ".stdout.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as transcript:
        with redirect_stdout(_Tee(sys.stdout, transcript)), redirect_stderr(_Tee(sys.stderr, transcript)):
            try:
                report = prepare_inputs(args.auxiliary_config, args.output, manifest=args.manifest,
                                        calibration_manifest=args.calibration_manifest, device=args.device,
                                        threads=args.threads, stdout_log=log_path)
            except Exception as error:
                failure = {"status": "FAIL", "error_type": type(error).__name__, "message": str(error),
                           "traceback": traceback.format_exc(), "output": str(args.output.resolve()),
                           "stdout_log": str(log_path.resolve())}
                # Keep an existing artifact intact when its frozen bindings do
                # not match.  The separate error report makes that refusal durable.
                write_json(args.output.with_suffix(args.output.suffix + ".failure.json"), failure)
                print(json.dumps(failure, ensure_ascii=False), file=sys.stderr, flush=True)
                return 1
            return 0 if report["sealed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
