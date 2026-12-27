"""Offline, CPU-only source-reference phoneme forced alignment.

Only ``Wav2Vec2PhonemeAligner`` imports PyTorch and Transformers.  Importing
this module, inspecting prepared inputs, and running the CTC dynamic program
do not load a model.  The aligner requires local, SHA-pinned model files,
``phonemizer``, and the system ``espeak-ng`` library (apt install espeak-ng).
There is no download, target-text alignment, or uniform-window fallback.
CTC blank frames are assigned to neighboring phones, without inferring
acoustic silence.  The default forced alignment partitions the entire source.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from numbers import Integral
from pathlib import Path
import platform
import re
import resource
import shutil
import subprocess
import time
import traceback

from .common import ROOT, read_json, read_manifest, sha256, write_json


SCHEMA = 1
SILENCE = "<sil>"
PHONEME_REPO = "facebook/wav2vec2-lv-60-espeak-cv-ft"
ALGORITHM = "source_reference_ctc_viterbi_v2"
SAMPLE_RATE = 16000


class AlignmentError(ValueError):
    """The reference has no valid, complete CTC alignment."""


@dataclass(frozen=True)
class CTCAlignment:
    """Token occurrences in output-frame units and their full-path score."""

    token_spans: tuple[tuple[int, int, int], ...]
    states: tuple[int, ...]
    log_probability: float


def ctc_viterbi(log_probs, token_ids, blank_id=0):
    """Maximize a complete monotone CTC path for the supplied token sequence.

    ``log_probs`` has shape [frames, vocabulary].  Each target occurrence has
    its own state, with blank states before, between, and after occurrences.
    A two-state skip is allowed only into a different nonblank token, so two
    adjacent equal target tokens must consume an intervening blank frame.
    Empty targets align to all blanks; impossible paths raise AlignmentError.
    """
    import numpy as np

    values = np.asarray(log_probs, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("CTC log probabilities must have shape [frames, vocabulary]")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("CTC log probabilities contain NaN or positive infinity")
    vocabulary = values.shape[1]
    if isinstance(blank_id, bool) or not isinstance(blank_id, Integral) or not 0 <= blank_id < vocabulary:
        raise ValueError("CTC blank ID is outside the vocabulary")
    tokens = list(token_ids)
    if any(isinstance(t, bool) or not isinstance(t, Integral) or not 0 <= t < vocabulary for t in tokens):
        raise ValueError("CTC reference IDs must be integer vocabulary IDs")
    tokens = [int(t) for t in tokens]
    if blank_id in tokens:
        raise ValueError("The CTC reference must not contain the blank token")
    frames = values.shape[0]
    minimum = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
    if frames < minimum:
        raise AlignmentError(f"CTC reference needs at least {minimum} frames, received {frames}")
    if not tokens:
        score = float(values[:, blank_id].sum())
        if not math.isfinite(score):
            raise AlignmentError("No finite all-blank CTC alignment exists")
        return CTCAlignment((), (0,) * frames, score)

    labels = np.full(2 * len(tokens) + 1, int(blank_id), dtype=np.int64)
    labels[1::2] = tokens
    skip = np.zeros(len(labels), dtype=bool)
    skip[2:] = (labels[2:] != blank_id) & (labels[2:] != labels[:-2])
    previous = np.full(len(labels), -np.inf)
    previous[0] = 0.0
    back = np.zeros((frames, len(labels)), dtype=np.int8)
    for frame in range(frames):
        candidates = np.full((3, len(labels)), -np.inf)
        candidates[0] = previous
        candidates[1, 1:] = previous[:-1]
        candidates[2, 2:] = np.where(skip[2:], previous[:-2], -np.inf)
        step = candidates.argmax(axis=0)
        previous = candidates[step, np.arange(len(labels))] + values[frame, labels]
        back[frame] = step

    # The final reference occurrence is mandatory; a trailing blank is optional.
    state = len(labels) - 2 + int(previous[-1] > previous[-2])
    score = float(previous[state])
    if not math.isfinite(score):
        raise AlignmentError("No finite CTC path covers the entire source reference")
    states = [0] * frames
    for frame in range(frames - 1, -1, -1):
        states[frame] = state
        state -= int(back[frame, state])
    if state != 0:
        raise AlignmentError("CTC backtracking did not reach the initial blank state")
    spans = []
    state_array = np.asarray(states)
    for index, token in enumerate(tokens):
        occupied = np.flatnonzero(state_array == 2 * index + 1)
        if not len(occupied):
            raise AlignmentError("CTC backtracking omitted a reference token")
        spans.append((int(occupied[0]), int(occupied[-1]) + 1, token))
    return CTCAlignment(tuple(spans), tuple(states), score)


def validate_phoneme_spans(spans, source_samples):
    """Require integer, positive spans that exactly partition the real source."""
    if isinstance(source_samples, bool) or not isinstance(source_samples, Integral) or source_samples <= 0:
        raise ValueError("Source sample count must be a positive integer")
    if not isinstance(spans, (list, tuple)) or not spans:
        raise ValueError("A nonempty phoneme/silence partition is required")
    cursor = 0
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 3:
            raise ValueError("Each phoneme span must be [start_sample, end_sample, label]")
        start, end, label = span
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (start, end)):
            raise ValueError("Phoneme boundaries must be integer source-sample offsets")
        if start != cursor or not start < end <= source_samples:
            raise ValueError("Phoneme spans must be ordered, contiguous and cover the source exactly")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Each phoneme span needs a nonempty label")
        cursor = end
    if cursor != source_samples:
        raise ValueError("Phoneme spans do not cover the full source recording")
    return spans


def alignment_to_sample_spans(alignment, labels, source_samples, *, stride, receptive_field):
    """Partition the source at midpoints between neighboring phone emissions.

    Each internal boundary is the sample midpoint between the last emission
    frame center of one phone and the first emission frame center of the next.
    Internal blanks belong to the nearest phone; endpoint blanks belong to
    the first/last phone.  CTC blanks are not evidence of acoustic silence, so
    this mapping never emits a silence span.  Phone identity and timing come
    from reference-forced CTC emissions and the model convolution geometry.
    """
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v <= 0
           for v in (source_samples, stride, receptive_field)):
        raise ValueError("Sample count, convolution stride and receptive field must be positive integers")
    frames = len(alignment.states)
    expected_frames = 1 + (source_samples - receptive_field) // stride
    if frames < 1 or frames != expected_frames:
        raise ValueError("CTC frame count does not match the unpadded source convolution geometry")
    if len(labels) != len(alignment.token_spans):
        raise ValueError("A phoneme label is required for every reference token occurrence")
    if not labels:
        raise AlignmentError("An empty CTC reference cannot define source phone boundaries")
    if SILENCE in labels:
        raise ValueError("A reference phone cannot use the reserved silence label")
    boundaries = [0]
    for previous, following in zip(alignment.token_spans, alignment.token_spans[1:]):
        # Frame f has center (receptive_field - 1) / 2 + f * stride.
        # Round the midpoint down once, keeping integer source-sample units.
        last_frame, next_frame = previous[1] - 1, following[0]
        boundaries.append((receptive_field - 1 + (last_frame + next_frame) * stride) // 2)
    boundaries.append(int(source_samples))
    result = [[start, end, label] for start, end, label in zip(boundaries, boundaries[1:], labels)]
    return validate_phoneme_spans(result, source_samples)


def source_reference(row):
    """Read clean source text only; target_text is intentionally never a fallback."""
    for field in ("source_reference", "source_text"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value, field
    raise ValueError("Missing clean source_reference/source_text; target text cannot be aligned")


def reference_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "numpy", "soundfile", "phonemizer"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    executable = shutil.which("espeak-ng")
    result["espeak-ng"] = None
    if executable:
        completed = subprocess.run([executable, "--version"], capture_output=True, text=True,
                                   check=True, timeout=10)
        result["espeak-ng"] = completed.stdout.strip().splitlines()[0]
    return result


def alignment_model_identity(auxiliary_config):
    """Verify pinned files and hash all local model files without loading weights."""
    auxiliary_config = Path(auxiliary_config).resolve()
    config = read_json(auxiliary_config)
    if config.get("schema") != SCHEMA:
        raise ValueError("Auxiliary configuration must use schema 1")
    spec = config.get("models", {}).get("phoneme")
    if not isinstance(spec, dict) or spec.get("repo_id") != PHONEME_REPO:
        raise ValueError(f"The registered phoneme model must be {PHONEME_REPO}")
    if not isinstance(spec.get("revision"), str) or not re.fullmatch(r"[0-9a-fA-F]{40}", spec["revision"]):
        raise ValueError("The phoneme model revision must be a pinned 40-character commit SHA")
    if not isinstance(spec.get("path"), str) or not spec["path"]:
        raise ValueError("A local phoneme model directory is required; downloads are disabled")
    model_path = Path(spec["path"]).expanduser()
    model_path = (model_path if model_path.is_absolute() else auxiliary_config.parent / model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local phoneme model directory does not exist: {model_path}")
    required = spec.get("files")
    if not isinstance(required, dict) or not required:
        raise ValueError("All local phoneme model inputs must have registered SHA256 hashes")
    for name, digest in required.items():
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError(f"Invalid phoneme model file/hash registration: {name}")
    files = {}
    for path in sorted(model_path.rglob("*")):
        relative = path.relative_to(model_path)
        if path.is_file() and not {".git", ".cache"}.intersection(relative.parts):
            files[relative.as_posix()] = sha256(path)
    for name, digest in required.items():
        if files.get(name) != digest:
            raise ValueError(f"Frozen phoneme model file missing or SHA256 mismatch: {name}")
    essential = {"config.json", "preprocessor_config.json", "tokenizer_config.json", "vocab.json"}
    consumed = essential | {name for name in files if name.endswith((".bin", ".safetensors", ".index.json"))}
    if not consumed.issubset(required):
        raise ValueError(f"Phoneme model inputs have no pinned SHA256: {sorted(consumed - required.keys())}")
    if not any(name.endswith((".bin", ".safetensors")) for name in required):
        raise ValueError("No locally pinned phoneme model weights were supplied")
    return {**spec, "path": str(model_path), "files": files,
            "auxiliary_config_sha256": sha256(auxiliary_config), "versions": _versions(),
            "algorithm": ALGORITHM, "device": "cpu", "precision": "float32",
            "tokenizer_class": "Wav2Vec2PhonemeCTCTokenizer",
            "silence_label": SILENCE,
            "frame_mapping": "adjacent_forced_phone_emission_midpoints_with_source_endpoints_v2",
            "blank_assignment": "nearest_phone_without_acoustic_silence_inference",
            "alignment_score_definition": "full_CTC_path_log_probability_per_frame"}


def _load_alignment_components(model_path):
    # API verified against the official Transformers v4.51.3 sources:
    # models/wav2vec2_phoneme/tokenization_wav2vec2_phoneme.py and
    # models/wav2vec2/processing_wav2vec2.py.  token=False also prevents reading
    # saved Hub credentials; all loads use a local directory and local-only IO.
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC, Wav2Vec2PhonemeCTCTokenizer

    try:
        processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
                                                 trust_remote_code=False, token=False)
    except (ImportError, RuntimeError, OSError) as error:
        raise RuntimeError("Cannot load local phoneme processor. Install phonemizer and the system "
                           f"espeak-ng library (apt install espeak-ng). Original error: {error}") from error
    if not isinstance(processor.tokenizer, Wav2Vec2PhonemeCTCTokenizer):
        raise ValueError("The local processor is not a Wav2Vec2 phoneme processor")
    model = Wav2Vec2ForCTC.from_pretrained(model_path, local_files_only=True, token=False,
                                        torch_dtype=torch.float32)
    model = model.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
    return model, processor


class Wav2Vec2PhonemeAligner:
    """Frozen local phone model plus source-reference CTC Viterbi, on CPU only."""

    def __init__(self, model_path, *, device="cpu", threads=8):
        if device != "cpu":
            raise ValueError("Offline phoneme preparation permits only --device cpu")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("CPU thread count must be a positive integer")
        import torch

        torch.set_num_threads(threads)
        self.model, self.processor = _load_alignment_components(str(model_path))
        self.tokenizer = self.processor.tokenizer
        self.blank = self.tokenizer.pad_token_id
        if self.blank is None or self.model.config.pad_token_id != self.blank:
            raise ValueError("Model and phoneme tokenizer CTC blank IDs differ")
        if self.processor.feature_extractor.sampling_rate != SAMPLE_RATE:
            raise ValueError("The registered phoneme model must consume 16 kHz audio")
        self.stride, self.receptive_field = 1, 1
        for kernel, stride in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            self.receptive_field += (kernel - 1) * self.stride
            self.stride *= stride
        if getattr(self.model.config, "add_adapter", False):
            raise ValueError("Extra model adapters are outside the registered convolution frame mapping")

    def align(self, waveform, text):
        import torch

        # add_special_tokens=False is necessary: bos/eos are not source phones.
        encoded = self.tokenizer(text, add_special_tokens=False, do_phonemize=True)
        ids = list(encoded["input_ids"])
        if not ids or any(token in self.tokenizer.all_special_ids for token in ids):
            raise AlignmentError("Source phonemization is empty or contains unknown/special tokens")
        labels = self.tokenizer.convert_ids_to_tokens(ids)
        inputs = self.processor(audio=waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {name: tensor.to(device="cpu") for name, tensor in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
            log_probs = logits.float().log_softmax(dim=-1).cpu().numpy()
        alignment = ctc_viterbi(log_probs, ids, self.blank)
        spans = alignment_to_sample_spans(alignment, labels, len(waveform),
                                          stride=self.stride, receptive_field=self.receptive_field)
        return {"phoneme_spans": spans, "alignment_score": alignment.log_probability / len(log_probs),
                "alignment_log_probability": alignment.log_probability, "alignment_frames": len(log_probs),
                "phoneme_count": len(ids), "reference_phonemes": labels,
                "reference_phoneme_ids": ids, "convolution_stride_samples": self.stride,
                "convolution_receptive_field_samples": self.receptive_field}


def _source_audio(row, manifest):
    import numpy as np
    import soundfile as sf

    path = (manifest.parent / row["source_path"]).resolve()
    digest = sha256(path)
    if digest != row.get("source_sha256"):
        raise ValueError(f"Frozen source SHA256 mismatch: {path}")
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE or waveform.shape[1] != 1 or not len(waveform):
        raise ValueError("Source recording must be nonempty mono 16 kHz; no resampling/cropping is allowed")
    waveform = waveform[:, 0]
    if not np.isfinite(waveform).all():
        raise ValueError("Source recording contains nonfinite samples")
    sample_digest = hashlib.sha256(waveform.astype("<f4", copy=False).tobytes()).hexdigest()
    registered_samples = row.get("source_float32_le_samples_sha256")
    if registered_samples is not None and sample_digest != registered_samples:
        raise ValueError(f"Frozen source float32 sample SHA256 mismatch: {path}")
    return waveform, {"source_sha256": digest, "source_samples": len(waveform),
                      "source_float32_le_samples_sha256": sample_digest, "sample_rate_hz": SAMPLE_RATE}


def _clock():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return time.perf_counter(), usage.ru_utime, usage.ru_stime


def _elapsed(start):
    now = _clock()
    return dict(zip(("wall_seconds", "user_seconds", "system_seconds"),
                    (max(0.0, end - begin) for begin, end in zip(start, now))))


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _event(event, **fields):
    print(json.dumps({"event": event, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def prepare_inputs(auxiliary_config, output, *, manifest=None, calibration_manifest=None,
                   device="cpu", threads=8, stdout_log=None):
    """Prepare every requested pair, checkpointing successes and failures atomically.

    Failed pairs are retried on the next invocation.  Successful checkpoints
    are reused only after manifest, model, source bytes, source reference and
    the complete sample partition have been checked again.  A changed frozen
    manifest/model requires a new output path, so old results cannot mix.
    """
    if device != "cpu":
        raise ValueError("Offline phoneme preparation permits only --device cpu")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("CPU thread count must be a positive integer")
    started = _clock()
    manifest = Path(manifest or ROOT / "data/manifest.json").resolve()
    calibration_manifest = Path(calibration_manifest or ROOT / "data/calibration/manifest.json").resolve()
    output = Path(output).resolve()
    requests = [(row.get("pair_id", row.get("id")), row, path)
                for path in (manifest, calibration_manifest) for row in read_manifest(path)]
    ids = [pid for pid, _, _ in requests]
    if len(ids) != len(set(ids)):
        raise ValueError("Formal and calibration manifests contain duplicate pair identifiers")
    binding = {"schema": SCHEMA, "manifest_sha256": sha256(manifest),
               "calibration_manifest_sha256": sha256(calibration_manifest),
               "algorithm": ALGORITHM, "requested_pair_ids": ids}
    document = read_json(output) if output.exists() else {
        **binding, "alignment_model_identity": None, "records": {}, "failures": {}, "runs": []}
    if any(document.get(key) != value for key, value in binding.items()):
        raise ValueError("Existing preparation belongs to different frozen inputs; select a new output path")
    run = {"started_utc": _utc(), "device": device, "threads": threads,
           "stdout_log": str(Path(stdout_log).resolve()) if stdout_log else None,
           "implementation_sha256": sha256(__file__)}
    document.setdefault("runs", []).append(run)
    document.update(sealed=False, status="INCOMPLETE", expected_record_count=len(ids))

    def checkpoint():
        run["cpu_time"] = _elapsed(started)
        document["record_count"] = len(document["records"])
        document["updated_utc"] = _utc()
        write_json(output, document)

    try:
        _event("verifying_local_model", requested_records=len(ids), device=device, threads=threads)
        identity = alignment_model_identity(auxiliary_config)
    except Exception as error:
        failure = {"stage": "model_identity", "error_type": type(error).__name__,
                   "message": str(error), "traceback": traceback.format_exc(), "utc": _utc()}
        document["failures"] = {pid: dict(failure) for pid in ids}
        run["finished_utc"] = _utc()
        checkpoint()
        _event("preparation_failed", stage="model_identity", message=str(error), failures=len(ids))
        return document
    saved_identity = document.get("alignment_model_identity")
    if saved_identity is not None and saved_identity != identity:
        raise ValueError("Existing preparation has a different model identity or versions; select a new output path")
    document["alignment_model_identity"] = identity
    checkpoint()
    aligner = None
    model_error = None
    reused = {}
    for index, (pid, row, path) in enumerate(requests, start=1):
        row_started = _clock()
        stage = "source_validation"
        try:
            text, reference_field = source_reference(row)
            waveform, source = _source_audio(row, path)
            source.update(source_reference_sha256=reference_sha256(text),
                          source_reference_field=reference_field)
            saved = document["records"].get(pid)
            if saved is not None:
                if any(saved.get(key) != value for key, value in source.items()):
                    raise ValueError("Saved source audio/reference identity differs from the frozen input")
                validate_phoneme_spans(saved.get("phoneme_spans"), len(waveform))
                if not any(span[2] != SILENCE for span in saved["phoneme_spans"]):
                    raise ValueError("Saved alignment contains no reference phonemes")
                document["failures"].pop(pid, None)
                _event("record_resumed", pair_id=pid, index=index, total=len(ids))
                checkpoint()
                continue
            stage = "phoneme_alignment"
            cache_key = (source["source_sha256"], source["source_reference_sha256"])
            if cache_key in reused:
                first_pid, alignment = reused[cache_key]
                alignment = {**alignment, "reused_alignment_from": first_pid}
            else:
                if model_error is not None:
                    raise RuntimeError(model_error)
                if aligner is None:
                    try:
                        aligner = Wav2Vec2PhonemeAligner(identity["path"], device=device, threads=threads)
                    except Exception as error:
                        model_error = str(error)
                        raise
                alignment = aligner.align(waveform, text)
                validate_phoneme_spans(alignment["phoneme_spans"], len(waveform))
                if not any(span[2] != SILENCE for span in alignment["phoneme_spans"]):
                    raise AlignmentError("No source-reference phonemes were aligned")
                reused[cache_key] = (pid, alignment)
            document["records"][pid] = {**source, **alignment, "cpu_time": _elapsed(row_started)}
            document["failures"].pop(pid, None)
            _event("record_prepared", pair_id=pid, index=index, total=len(ids),
                   phonemes=alignment["phoneme_count"], score=alignment["alignment_score"],
                   cpu_time=document["records"][pid]["cpu_time"])
        except Exception as error:
            # A corrupt resumed record is no longer a success.  Every requested
            # ID remains represented by either a success or a concrete failure.
            document["records"].pop(pid, None)
            document["failures"][pid] = {"stage": stage, "error_type": type(error).__name__,
                "message": str(error), "traceback": traceback.format_exc(), "utc": _utc(),
                "cpu_time": _elapsed(row_started)}
            _event("record_failed", pair_id=pid, index=index, total=len(ids), stage=stage, message=str(error))
        checkpoint()
    document["sealed"] = not document["failures"] and set(document["records"]) == set(ids)
    document["status"] = "SEALED" if document["sealed"] else "INCOMPLETE"
    run["finished_utc"] = _utc()
    checkpoint()
    _event("preparation_finished", status=document["status"], records=len(document["records"]),
           failures=len(document["failures"]), output=str(output), cpu_time=run["cpu_time"])
    return document
