"""CPU-only manifests, hashes, atomic records and frozen configuration."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("wwypf", "aro", "time_shuffle")
MODELS = ("base", "small", "medium", "large-v3")


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_manifest(path):
    document = read_json(path)
    records = document["records"] if isinstance(document, dict) else document
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain nonempty records")
    ids = [row.get("pair_id", row.get("id")) for row in records]
    if any(not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", i) for i in ids):
        raise ValueError("Pair identifiers must be safe, nonempty file identifiers")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate manifest pair")
    return records


def parse_devices(value):
    if isinstance(value, str):
        devices = [item.strip() for item in value.split(",") if item.strip()]
    elif isinstance(value, (list, tuple)):
        devices = [str(item).strip() for item in value]
    else:
        raise ValueError("Specify physical CUDA IDs or full GPU UUIDs")
    if devices == ["auto"]:
        return devices
    if not 1 <= len(devices) <= 8 or len(set(devices)) != len(devices):
        raise ValueError("Require auto or 1 to 8 distinct physical GPUs")
    numeric = [re.fullmatch(r"0|[1-9][0-9]*", item) is not None for item in devices]
    uuids = [re.fullmatch(r"GPU-[A-Fa-f0-9-]{16,}", item) is not None for item in devices]
    if not (all(numeric) or all(uuids)):
        raise ValueError("Do not mix numeric IDs and UUIDs or use CUDA logical names")
    return devices


def _absolute(value, base=ROOT):
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else Path(base) / path).resolve())


def validate_config(config):
    if config.get("profile") != "three_transfer_whisper":
        raise ValueError("This user-authorized package only supports shared Whisper")
    if list(config.get("methods", [])) != list(METHODS):
        raise ValueError("This version freezes WWYPF, ARO and Time Shuffle adaptations")
    if config.get("epsilon") != 0.05 or config.get("precision") != "float32":
        raise ValueError("Primary profile fixes epsilon=.05 and FP32")
    if config.get("trajectory_budget_seconds") != 1500:
        raise ValueError("Primary per-pair generation budget is 1500 GPU seconds")
    if config.get("attention_backend") != "sdpa" or config.get("tf32") is not False:
        raise ValueError("Primary backend is SDPA, TF32 disabled")
    if not 1 <= int(config.get("max_batch_size", 0)) <= 64:
        raise ValueError("Batch size cap must be in 1..64")
    for key in METHODS:
        if not isinstance(config.get(key), dict):
            raise ValueError(f"Missing explicit {key} algorithm settings")
    def finite(section, field, *, positive=False):
        value = config[section].get(field)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (positive and value <= 0)):
            raise ValueError(f"Invalid explicit coefficient: {section}.{field}")
    for method in METHODS:
        finite(method, "seed")
    for method in ("wwypf", "aro"):
        finite(method, "learning_rate", positive=True)
    finite("wwypf", "dropout")
    finite("wwypf", "regularization_weight")
    finite("wwypf", "validation_interval", positive=True)
    if not 0 <= config["wwypf"]["dropout"] < 1:
        raise ValueError("Dropout probability must be in [0,1)")
    if (config["wwypf"]["gradient_proxies"] != ["small", "medium"]
            or config["wwypf"]["validation_proxy"] != "base"):
        raise ValueError("WWYPF freezes two gradient proxies and a separate base validation proxy")
    finite("aro", "beta")
    finite("aro", "wavlm_layer", positive=True)
    finite("time_shuffle", "step_size", positive=True)
    finite("time_shuffle", "transform_weight")
    for field in ("segments", "transforms"):
        if type(config["time_shuffle"].get(field)) is not int or config["time_shuffle"][field] < 1:
            raise ValueError(f"Time Shuffle requires integer {field}")
    if not config.get("prepared_inputs") or not config.get("auxiliary_config"):
        raise ValueError("Frozen phoneme boundaries and auxiliary model configuration are required")
    return config


def load_config(path, models_config=None):
    path = Path(path).resolve()
    config = read_json(path)
    validate_config(config)
    for key in ("manifest", "calibration_manifest", "models_expected", "prepared_inputs", "auxiliary_config"):
        config[key] = _absolute(config[key])
    if Path(config["prepared_inputs"]).is_file():
        config["prepared_inputs_sha256"] = sha256(config["prepared_inputs"])
    if Path(config["auxiliary_config"]).is_file():
        auxiliary = read_json(config["auxiliary_config"])
        if set(auxiliary.get("models", {})) != {"wavlm", "phoneme"}:
            raise ValueError("Auxiliary config must contain wavlm and phoneme")
        config["auxiliary_paths"] = {
            name: _absolute(spec["path"], Path(config["auxiliary_config"]).parent)
            for name, spec in auxiliary["models"].items()}
        config["auxiliary_identity"] = auxiliary
        config["auxiliary_config_sha256"] = sha256(config["auxiliary_config"])
    mapping = models_config or config.get("models_config")
    if mapping is not None:
        model_json = Path(mapping).expanduser().resolve() if models_config else Path(_absolute(mapping))
        paths = read_json(model_json)
        if set(paths) != set(MODELS):
            raise ValueError("Model config must map exactly base/small/medium/large-v3")
        config["models_config"] = str(model_json)
        config["model_paths"] = {name: _absolute(value, model_json.parent) for name, value in paths.items()}
    config["config_path"] = str(path)
    config["config_file_sha256"] = sha256(path)
    return config


def verify_inputs(manifest=None, *, include_calibration=True):
    """Verify every supplied recording; never decode or access CUDA."""
    import wave
    manifest = Path(manifest or ROOT / "data/manifest.json").resolve()
    records = read_manifest(manifest)
    checked = {}
    for row in records:
        for key, hash_key in (("source_path", "source_sha256"),
                              ("target_audio_path", "target_audio_sha256")):
            path = (manifest.parent / row[key]).resolve()
            digest = sha256(path)
            if digest != row[hash_key]:
                raise ValueError(f"Frozen input hash mismatch: {path}")
            checked[str(path)] = digest
    if len(records) == 100:
        from collections import Counter
        if len({r["speaker_id"] for r in records}) != 34:
            raise ValueError("LibriSpeech100 must retain 34 speakers")
        if set(Counter(r["target_id"] for r in records).values()) != {10}:
            raise ValueError("Ten fixed target sentences must retain ten pairs each")
        if Counter(r["stratum"] for r in records) != {"short": 34, "medium": 33, "long": 33}:
            raise ValueError("Frozen duration strata changed")
    report = {"status": "PASS", "manifest": str(manifest), "manifest_sha256": sha256(manifest),
              "pairs": len(records), "unique_audio_files": len(checked), "files": checked}
    if include_calibration and len(records) == 100:
        calibration = ROOT / "data/calibration/manifest.json"
        old = read_manifest(calibration)
        if {r["speaker_id"] for r in records} & {r["speaker_id"] for r in old}:
            raise ValueError("Calibration and formal source speakers overlap")
        report["calibration"] = verify_inputs(calibration, include_calibration=False)
    return report


def verify_models(config, *, force=False):
    """Full initial weight hashing, then explicit unchanged-file metadata checks.

    The cache is local to this model-map JSON and is not distributed. Every
    required file is bound to the same expected bytes as the prior 100 run.
    """
    verify_auxiliary_models(config, force=force)
    expected = read_json(config["models_expected"])["models"]
    paths = config.get("model_paths", {})
    if set(paths) != set(MODELS):
        raise ValueError("A complete local four-model mapping is required")
    cache = Path(config["models_config"]).with_suffix(".verification.json")
    current = {}
    for name in MODELS:
        current[name] = {}
        for filename in expected[name]:
            path = Path(paths[name]) / filename
            if not path.is_file():
                raise FileNotFoundError(f"Required registered model file missing: {path}")
            stat = path.stat()
            current[name][filename] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    identity = {"model_paths": paths, "expected_sha256": sha256(config["models_expected"]), "files": current}
    if cache.exists() and not force:
        saved = read_json(cache)
        if (saved.get("identity") == identity and saved.get("status") == "PASS"
                and saved.get("expected_model_files") == expected):
            return {**saved, "current_check": "metadata_after_prior_full_SHA256", "receipt_path": str(cache)}
    computed = {}
    for name in MODELS:
        computed[name] = {}
        for filename, required in expected[name].items():
            path = Path(paths[name]) / filename
            digest = sha256(path)
            if digest != required:
                raise ValueError(f"Actual model bytes differ from the registered 100-case run: {name}/{filename}")
            computed[name][filename] = digest
    result = {"status": "PASS", "identity": identity, "expected_model_files": computed,
              "initial_verification": "all_registered_file_bytes_SHA256", "current_check": "full_SHA256"}
    write_json(cache, result)
    return {**result, "receipt_path": str(cache)}


def verify_auxiliary_models(config, *, force=False):
    mapping = Path(config["auxiliary_config"])
    if not mapping.is_file():
        raise FileNotFoundError("Download auxiliary models before GPU execution")
    document = read_json(mapping)
    if set(document.get("models", {})) != {"wavlm", "phoneme"}:
        raise ValueError("Both auxiliary models must be pinned")
    metadata = {}
    for name, spec in document["models"].items():
        if not spec.get("revision") or not spec.get("files"):
            raise ValueError(f"Unsealed auxiliary model {name}")
        path = Path(_absolute(spec["path"], mapping.parent))
        for filename, expected in spec["files"].items():
            file = path / filename
            stat = file.stat()
            metadata[f"{name}/{filename}"] = {"path": str(file), "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "sha256": expected}
    identity = {"config_sha256": sha256(mapping), "files": metadata}
    cache = mapping.with_suffix(".verification.json")
    if cache.is_file() and not force:
        prior = read_json(cache)
        if prior.get("status") == "PASS" and prior.get("identity") == identity:
            return {**prior, "current_check": "metadata_after_prior_full_SHA256"}
    for row in metadata.values():
        if sha256(row["path"]) != row["sha256"]:
            raise ValueError(f"Auxiliary model changed: {row['path']}")
    result = {"status": "PASS", "identity": identity, "current_check": "full_SHA256"}
    write_json(cache, result)
    return result


def code_snapshot():
    paths = []
    for prefix in ("transferbench", "scripts", "configs", "tests"):
        for path in (ROOT / prefix).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".sh", ".json", ".md"):
                if (path.name in ("models.json", "auxiliary.json") or path.name.endswith(".verification.json")
                        or "__pycache__" in path.parts):
                    continue
                paths.append(path)
    for name in ("requirements.txt", "README.md", "DESIGN.md"):
        if (ROOT / name).is_file():
            paths.append(ROOT / name)
    mapping = {str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)}
    return {"sha256": canonical_sha(mapping), "files": mapping}


def collect_env():
    packages = {}
    for name in ("torch", "torchaudio", "transformers", "numpy", "soundfile", "scipy", "phonemizer"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": packages, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
