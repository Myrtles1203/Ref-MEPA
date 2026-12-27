"""Materialize one self-contained experiment outside the source checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
PATHS = {"five": ".", "zq": ".", "transfer": ".", "native_snr": "project"}


def check_name(name):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Unexpected input path")


def copy_inputs(files, destination, path, read):
    check_name(path)
    data = read()
    if hashlib.sha256(data).hexdigest() != files[path]:
        raise ValueError(f"Input differs from the frozen SHA-256 for {path}")
    out = destination / path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)


def restore(project, assets):
    lock = json.loads((ROOT / "shared_inputs.json").read_text())
    files, revision = lock["files"], lock["revision"]
    if assets:
        for name in files:
            copy_inputs(files, project, name, (assets / name).read_bytes)
        return
    with tempfile.TemporaryFile() as tmp:
        command = ["git", "-C", str(SOURCE), "archive", "--format=tar",
                   revision, "data", "configs/model_metadata"]
        if subprocess.run(command, stdout=tmp).returncode:
            raise SystemExit(f"Missing input revision. Run git fetch origin {revision} or pass --assets PATH.")
        tmp.seek(0)
        with tarfile.open(fileobj=tmp, mode="r:") as archive:
            for name in files:
                entry = archive.getmember(name)
                if not entry.isfile():
                    raise ValueError(name)
                copy_inputs(files, project, name, archive.extractfile(entry).read)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method", choices=PATHS)
    ap.add_argument("output", type=Path, help="New directory outside the Git repository")
    ap.add_argument("--assets", type=Path, help="Local root containing data/ and configs/model_metadata/")
    ap.add_argument("--models", type=Path, help="Optional existing Whisper models.json")
    args = ap.parse_args()
    target = args.output.expanduser().resolve()
    if target.exists() or target.is_relative_to(SOURCE):
        raise SystemExit("Use a new work directory outside the repository. Resume in an existing work directory directly.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        workspace = Path(tmp) / "workspace"
        shutil.copytree(ROOT / args.method, workspace, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        project = workspace / PATHS[args.method]
        restore(project, args.assets)
        if args.models:
            mapping = args.models.expanduser().resolve()
            raw = json.loads(mapping.read_text())
            if set(raw) != {"base", "small", "medium", "large-v3"}:
                raise ValueError("Expected base, small, medium, large-v3 model paths")
            paths = {k: str((mapping.parent / Path(v).expanduser()).resolve()) for k,v in raw.items()}
            for k, v in paths.items():
                if not Path(v).is_dir():
                    raise ValueError(f"Missing model directory for {k}")
            (project / "configs/models.json").write_text(json.dumps(paths, indent=2) + "\n")
        workspace.rename(target)
    print(f"Prepared {target} with verified input and model metadata. No GPU work started.")


if __name__ == "__main__":
    main()
