"""Frozen, local Whisper models with independent per-example objectives.

Importing this module neither loads weights nor imports Transformers or
torchaudio.  Those dependencies are resolved only when a bank/scorer is
constructed.  Generation banks deliberately load only base/small/medium;
the held-out model has a separate scorer class.

The differentiable frontend follows the archived UTLSA frontend, with its
dynamic-range maximum and losses reduced *within* each example.  The scoring
frontend remains the frozen Hugging Face WhisperProcessor used by the previous
LibriSpeech100 experiment.  Native output strings are never stripped.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path
import time
from typing import Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F


PROXY_NAMES = ("base", "small", "medium")
SAMPLE_RATE = 16000
MAX_SAMPLES = 480000
DECODING = {
    "language": "en",
    "task": "transcribe",
    "do_sample": False,
    "num_beams": 1,
    "max_new_tokens": 128,
    "return_timestamps": False,
}
EXPECTED_PREFIX = [
    "<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"
]


def _precision(precision: str) -> None:
    if precision != "float32":
        raise ValueError("This comparison freezes float32; AMP/TF32 require a separate protocol")


def _freeze(model: nn.Module, device: torch.device) -> nn.Module:
    model = model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return model


@contextmanager
def _evaluation(model: nn.Module):
    """Evaluation is local to this call, including deliberately mixed modes."""
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def _validate_waves(waves: torch.Tensor) -> None:
    if not isinstance(waves, torch.Tensor) or waves.ndim != 2:
        raise ValueError("Audio must be a tensor with shape [batch, samples]")
    if waves.shape[0] < 1 or not 0 < waves.shape[1] <= MAX_SAMPLES:
        raise ValueError("Require a nonempty batch of audio no longer than 30 seconds")
    if waves.dtype != torch.float32:
        raise ValueError("The frozen waveform/frontend precision is float32")


def _lengths(values, batch: int, maximum: int, device: torch.device) -> torch.Tensor:
    lengths = torch.as_tensor(values, device=device)
    if lengths.ndim != 1 or len(lengths) != batch or lengths.dtype == torch.bool:
        raise ValueError("Audio lengths must be an integer vector with one entry per example")
    if lengths.is_floating_point() or lengths.is_complex():
        raise ValueError("Audio lengths must use integer samples")
    lengths = lengths.to(dtype=torch.long)
    if bool(((lengths <= 0) | (lengths > maximum)).any().item()):
        raise ValueError("Audio lengths are outside the supplied waveform")
    return lengths


def _mask_audio(waves: torch.Tensor, lengths) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_waves(waves)
    lens = _lengths(lengths, len(waves), waves.shape[-1], waves.device)
    mask = torch.arange(waves.shape[-1], device=waves.device)[None, :] < lens[:, None]
    # The mask also makes gradients on padding exactly zero.
    return waves * mask.to(waves.dtype), lens


class WhisperFrontend(nn.Module):
    """Archived Slaney Mel/log frontend with per-example dynamic ranges."""

    def __init__(self, feature_size: int, device):
        super().__init__()
        try:
            import torchaudio
        except (ImportError, OSError) as error:
            raise RuntimeError("Install CUDA-matched torch/torchaudio before constructing Whisper models") from error
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=400,
            win_length=400,
            hop_length=160,
            n_mels=feature_size,
            center=True,
            pad_mode="reflect",
            power=2.0,
            norm="slaney",
            mel_scale="slaney",
        ).to(device)

    def forward(self, waves: torch.Tensor) -> torch.Tensor:
        _validate_waves(waves)
        padded = F.pad(waves, (0, MAX_SAMPLES - waves.shape[-1]))
        spectrogram = self.mel(padded).clamp_min(1e-10).log10()
        # A global .max() would let another example alter this sample and its
        # gradient.  The old batch-one frontend is preserved for every row.
        peak = spectrogram.amax(dim=(-2, -1), keepdim=True)
        spectrogram = torch.maximum(spectrogram, peak - 8.0)
        return ((spectrogram + 4.0) / 4.0)[..., :3000]

    features = forward


def _load_components(path: Path, device: torch.device):
    """The only pretrained-loading boundary, always local/offline."""
    try:
        from transformers import (
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
            WhisperProcessor,
            WhisperTokenizer,
        )
    except ImportError as error:
        raise RuntimeError("Install the pinned Transformers dependency before loading Whisper") from error
    extractor = WhisperFeatureExtractor.from_pretrained(path, local_files_only=True)
    tokenizer = WhisperTokenizer.from_pretrained(
        path, local_files_only=True, language="en", task="transcribe", predict_timestamps=False
    )
    processor = WhisperProcessor(feature_extractor=extractor, tokenizer=tokenizer)
    model = WhisperForConditionalGeneration.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa"
    )
    model = _freeze(model, device)
    frontend = WhisperFrontend(extractor.feature_size, device)
    return model, tokenizer, processor, frontend


def _token_spec(tokenizer, text: str) -> dict:
    if not isinstance(text, str) or not text:
        raise ValueError("Target text must be nonempty")
    prefix = list(tokenizer.prefix_tokens)
    if len(prefix) != 4 or tokenizer.convert_ids_to_tokens(prefix) != EXPECTED_PREFIX:
        raise ValueError("Whisper must use the frozen English/transcribe/no-timestamps prefix")
    ids = list(tokenizer(text, add_special_tokens=False).input_ids)
    special = set(tokenizer.all_special_ids)
    if not ids or any(type(value) is not int or value < 0 or value in special for value in ids):
        raise ValueError("Target text must produce ordinary, nonempty Whisper tokens")
    sequence = prefix + ids + [int(tokenizer.eos_token_id)]
    if list(tokenizer(text).input_ids) != sequence or tokenizer.decode(ids) != text:
        raise ValueError("Target tokenization failed the archived prefix/EOS/round-trip checks")
    decoder = sequence[:-1]
    labels = [-100] * (len(prefix) - 1) + ids + [int(tokenizer.eos_token_id)]
    if len(labels) != len(decoder):
        raise ValueError("Teacher-forcing labels are misaligned")
    if len(decoder) > 448:
        raise ValueError("Target exceeds the frozen Whisper decoder context")
    return {"decoder_input_ids": decoder, "labels": labels, "text_ids": ids}


def _teacher_tensors(tokenizer, specs: list[dict], device: torch.device):
    maximum = max(len(row["labels"]) for row in specs)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    decoder = torch.full((len(specs), maximum), int(pad), dtype=torch.long, device=device)
    labels = torch.full_like(decoder, -100)
    attention = torch.zeros_like(decoder)
    for i, row in enumerate(specs):
        length = len(row["labels"])
        decoder[i, :length] = torch.tensor(row["decoder_input_ids"], dtype=torch.long, device=device)
        labels[i, :length] = torch.tensor(row["labels"], dtype=torch.long, device=device)
        attention[i, :length] = 1
    return decoder, labels, attention


def _decode(model, processor, waves: torch.Tensor, lengths, device: torch.device) -> list[dict]:
    masked, lens = _mask_audio(waves, lengths)
    # Use the exact scoring frontend, rather than substituting the attack's
    # differentiable frontend.  Audio is individually cropped before processor
    # padding, so batching cannot turn padding into real trailing speech.
    audio = [masked[i, :n].detach().cpu().numpy() for i, n in enumerate(lens.detach().cpu().tolist())]
    with _evaluation(model), torch.inference_mode():
        features = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(
            device=device, dtype=torch.float32
        )
        ids = model.generate(features, **DECODING)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
    if ids.ndim != 2 or len(ids) != len(waves) or len(texts) != len(waves):
        raise RuntimeError("Whisper returned a different number of sequences than requested")
    result = []
    eos = int(model.config.eos_token_id)
    for text, row in zip(texts, ids.detach().cpu().tolist()):
        result.append({
            "text": text,
            "token_ids": row,
            # This is the same conservative convention as the archived runner;
            # the actual generated IDs (including native batch padding) stay.
            "possibly_truncated": len(row) >= DECODING["max_new_tokens"] and row[-1] != eos,
        })
    return result


class WhisperBank:
    """Three frozen proxies, shared by UTLSA and the named ZQ adaptation."""

    names = list(PROXY_NAMES)

    def __init__(self, paths: Mapping[str, str | Path], device, precision="float32", checkpointing=False,
                 auxiliary=None, method_settings=None):
        _precision(precision)
        self.device = torch.device(device)
        self.precision = precision
        self.checkpointing = bool(checkpointing)
        self.auxiliary_paths = dict(auxiliary or {})
        self.method_settings = dict(method_settings or {})
        self._wavlm_banks = {}
        self.names = list(PROXY_NAMES)
        self.paths = {}
        self.models, self.tokenizers, self.processors, self.frontends = {}, {}, {}, {}
        self._target_cache = {}
        self._target_requests = OrderedDict()
        self._token_cache = {}
        self._teacher_cache = OrderedDict()
        self.metadata = {
            "model_names": list(PROXY_NAMES), "precision": precision,
            "attention": "sdpa", "tf32": False, "checkpointing": self.checkpointing,
            "local_files_only": True, "device": str(self.device),
            "per_example_frontend_and_reductions": True, "load_seconds": {},
            "decoding": dict(DECODING),
        }
        for name in PROXY_NAMES:
            if name not in paths:
                raise ValueError(f"Missing local Whisper proxy path: {name}")
            path = Path(paths[name]).expanduser().resolve()
            if not path.is_dir():
                raise FileNotFoundError(f"Local Whisper proxy directory does not exist: {path}")
            self.paths[name] = path
            started = time.perf_counter()
            model, tokenizer, processor, frontend = _load_components(path, self.device)
            self.models[name] = model
            self.tokenizers[name] = tokenizer
            self.processors[name] = processor
            self.frontends[name] = frontend
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.metadata["load_seconds"][name] = time.perf_counter() - started
        self.metadata["total_load_seconds"] = sum(self.metadata["load_seconds"].values())

    def _check_name(self, name):
        if name not in PROXY_NAMES:
            raise ValueError("Generation banks can access only base/small/medium; use the sealed scorer for large-v3")

    @contextmanager
    def evaluation(self, names=PROXY_NAMES):
        with ExitStack() as stack:
            for name in names:
                self._check_name(name)
                stack.enter_context(_evaluation(self.models[name]))
            yield

    @contextmanager
    def stochastic_dropout(self, names=("small", "medium"), probability=0.1):
        """Enable actual Whisper dropout while keeping parameters frozen.

        Whisper stores probabilities as floats, rather than nn.Dropout modules.
        Pinned WhisperSdpaAttention passes its .dropout to SDPA in train mode;
        changing only config or calling train() would leave the default p=0.
        LayerDrop remains disabled. All fields and modes are restored even if
        forward/backward fails; backward must occur inside this context.
        """
        if not 0 <= float(probability) < 1:
            raise ValueError("Dropout probability must lie in [0, 1)")
        modes, attributes, seen = [], [], set()
        try:
            for name in names:
                self._check_name(name)
                model = self.models[name]
                for module in model.modules():
                    modes.append((module, module.training))
                    for key in ("dropout", "attention_dropout", "activation_dropout", "layerdrop"):
                        value = getattr(module, key, None)
                        if isinstance(value, (float, int)) and not isinstance(value, bool):
                            attributes.append((module, key, value))
                            setattr(module, key, 0.0 if key == "layerdrop" else float(probability))
                    config = getattr(module, "config", None)
                    if config is not None and id(config) not in seen:
                        seen.add(id(config))
                        for key in ("dropout", "attention_dropout", "activation_dropout",
                                    "encoder_layerdrop", "decoder_layerdrop"):
                            if hasattr(config, key):
                                attributes.append((config, key, getattr(config, key)))
                                setattr(config, key, 0.0 if key.endswith("layerdrop") else float(probability))
                model.train()
            yield
        finally:
            for owner, key, value in reversed(attributes):
                setattr(owner, key, value)
            for module, training in modes:
                module.training = training

    def wavlm_feature_bank(self, path=None, layer=1):
        """Only ARO requests this auxiliary model; other methods never load it."""
        path = path or self.auxiliary_paths.get("wavlm")
        if path is None:
            raise ValueError("ARO requires a frozen local WavLM directory")
        key = (str(Path(path).expanduser().resolve()), int(layer))
        if key not in self._wavlm_banks:
            self._wavlm_banks[key] = WavLMFeatureBank(key[0], self.device, layer=layer)
        return self._wavlm_banks[key]

    def _encode(self, name, features):
        function = lambda value: self.models[name].model.encoder(value).last_hidden_state
        if self.checkpointing and features.requires_grad and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(function, features, use_reentrant=False)
        return function(features)

    def clear_target_cache(self):
        self._target_cache.clear()
        self._target_requests.clear()

    def _targets(self, name, target_waves, target_lengths):
        _validate_waves(target_waves)
        lens = _lengths(target_lengths, len(target_waves), target_waves.shape[-1], target_waves.device)
        # Immutable repeated target batches avoid CPU transfers at every update.
        # Keep strong references and tensor versions to invalidate in-place edits
        # and prevent id reuse. Actual cross-batch cache keys use waveform bytes.
        length_identity = ((id(target_lengths), target_lengths._version)
                           if isinstance(target_lengths, torch.Tensor)
                           else tuple(lens.detach().cpu().tolist()))
        request = (name, id(target_waves), target_waves._version, length_identity)
        cached = self._target_requests.get(request)
        if cached is not None and cached[0] is target_waves and cached[1] is target_lengths:
            self._target_requests.move_to_end(request)
            return cached[2], cached[3]
        lengths_cpu = lens.detach().cpu().tolist()
        keys, missing = [], {}
        for i, length in enumerate(lengths_cpu):
            samples = target_waves[i, :length].detach().cpu().contiguous().numpy().tobytes()
            content = hashlib.sha256(samples).hexdigest()
            key = (name, content, length, str(self.device), self.precision)
            keys.append(key)
            if key not in self._target_cache:
                missing.setdefault(key, i)
        if missing:
            with torch.no_grad():
                indices = list(missing.values())
                values = target_waves[indices].to(device=self.device)
                needed_lengths = lens[indices].to(device=self.device)
                values, _ = _mask_audio(values, needed_lengths)
                encoded = self._encode(name, self.frontends[name](values))
                normalized = F.normalize(encoded, dim=-1)
                for j, key in enumerate(missing):
                    self._target_cache[key] = normalized[j].detach().clone()
        normalized = torch.stack([self._target_cache[key] for key in keys], dim=0)
        valid_frames = (lens.to(device=self.device) // 320 + 10).clamp(max=1500)
        value = (target_waves, target_lengths, normalized, valid_frames)
        self._target_requests[request] = value
        self._target_requests.move_to_end(request)
        while len(self._target_requests) > 8:
            self._target_requests.popitem(last=False)
        return normalized, valid_frames

    def encoder_loss(self, name, waves, target_waves, target_lengths):
        self._check_name(name)
        _validate_waves(waves)
        if len(waves) != len(target_waves):
            raise ValueError("Each source waveform needs its own target waveform")
        target, frames = self._targets(name, target_waves, target_lengths)
        hidden = self._encode(name, self.frontends[name](waves))
        if hidden.shape != target.shape:
            raise ValueError("Whisper source/target encoder shapes differ")
        similarity = (F.normalize(hidden, dim=-1) * target).sum(dim=-1)
        mask = torch.arange(similarity.shape[-1], device=waves.device)[None, :] < frames[:, None]
        mean = (similarity * mask.to(similarity.dtype)).sum(dim=-1) / (frames.to(similarity.dtype) + 1e-8)
        return (1.0 - mean) * 1000.0

    def _teacher(self, name, texts):
        tokenizer = self.tokenizers[name]
        key = (name, tuple(texts))
        if key not in self._teacher_cache:
            specs = []
            for text in texts:
                token_key = (name, text)
                if token_key not in self._token_cache:
                    self._token_cache[token_key] = _token_spec(tokenizer, text)
                specs.append(self._token_cache[token_key])
            self._teacher_cache[key] = _teacher_tensors(tokenizer, specs, self.device)
            while len(self._teacher_cache) > 32:
                self._teacher_cache.popitem(last=False)
        self._teacher_cache.move_to_end(key)
        return self._teacher_cache[key]

    def text_loss(self, name, waves, lengths, texts: Sequence[str]):
        self._check_name(name)
        masked, _ = _mask_audio(waves, lengths)
        if len(texts) != len(waves):
            raise ValueError("Each waveform requires exactly one target text")
        decoder, labels, attention = self._teacher(name, texts)
        features = self.frontends[name](masked)
        def forward(value):
            return self.models[name](
                input_features=value,
                decoder_input_ids=decoder,
                decoder_attention_mask=attention,
                use_cache=False,
                return_dict=True,
            ).logits
        if self.checkpointing and features.requires_grad and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            logits = checkpoint(forward, features, use_reentrant=False)
        else:
            logits = forward(features)
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none"
        )
        denominator = (labels != -100).sum(dim=-1)
        if bool((denominator == 0).any().item()):
            raise ValueError("A target has no predicted tokens")
        # Raw per-target CE, including EOS. No factor 1000 and no batch mean.
        return token_loss.sum(dim=-1) / denominator.to(token_loss.dtype)

    def decode(self, name, waves, lengths):
        self._check_name(name)
        return _decode(self.models[name], self.processors[name], waves, lengths, self.device)


class WavLMFeatureBank:
    """Frozen local shallow features with a differentiable waveform frontend.

    Each recording is cropped and normalized separately before extraction.
    Target time axes are explicitly linearly resampled to the source feature
    length, then channel-normalized for per-frame cosine similarity. Target
    features are detached; source features retain the input gradient.
    """

    def __init__(self, path, device, precision="float32", layer=1):
        _precision(precision)
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_dir():
            raise FileNotFoundError(f"Local WavLM directory does not exist: {self.path}")
        if type(layer) is not int or layer < 1:
            raise ValueError("WavLM shallow layer must be a positive transformer-layer index")
        self.device, self.layer = torch.device(device), layer
        try:
            from transformers import Wav2Vec2FeatureExtractor, WavLMModel
        except ImportError as error:
            raise RuntimeError("Install the pinned Transformers dependency before loading WavLM") from error
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.path, local_files_only=True)
        if int(extractor.sampling_rate) != SAMPLE_RATE:
            raise ValueError("WavLM feature extractor must use 16kHz audio")
        self.do_normalize = bool(extractor.do_normalize)
        self.model = _freeze(WavLMModel.from_pretrained(
            self.path, local_files_only=True, token=False, use_safetensors=False,
            torch_dtype=torch.float32
        ), self.device)
        if layer > int(self.model.config.num_hidden_layers):
            raise ValueError("WavLM shallow layer exceeds the local model depth")
        self.metadata = {"path": str(self.path), "layer": layer, "precision": precision,
                         "local_files_only": True, "input_normalization": self.do_normalize,
                         "weight_file_policy": "registered_pytorch_model_bin_only",
                         "attention": "native_wavlm_transformers_4_51_no_sdpa_support",
                         "target_time_alignment": "linear_to_source_frames_align_corners_false",
                         "cosine_reduction": "channel_cosine_then_mean_true_source_frames"}

    def features(self, waves, lengths):
        masked, lens = _mask_audio(waves, lengths)
        result = []
        for index, length in enumerate(lens.detach().cpu().tolist()):
            value = masked[index:index + 1, :length].to(self.device)
            if self.do_normalize:
                # Match Wav2Vec2FeatureExtractor without its NumPy/detach path.
                value = (value - value.mean(dim=-1, keepdim=True)) / torch.sqrt(
                    value.var(dim=-1, unbiased=False, keepdim=True) + 1e-7
                )
            with _evaluation(self.model):
                output = self.model(value, output_hidden_states=True, return_dict=True)
            feature = output.hidden_states[self.layer]
            if feature.ndim != 3 or feature.shape[0] != 1 or feature.shape[1] < 1:
                raise ValueError("WavLM returned an invalid shallow feature sequence")
            result.append(feature[0])
        return result

    def prepare_targets(self, waves, lengths):
        with torch.no_grad():
            return [value.detach().clone() for value in self.features(waves, lengths)]

    def cosine_loss(self, waves, lengths, targets):
        if len(targets) != len(waves):
            raise ValueError("Each ARO source needs its own WavLM target features")
        losses = []
        for source, target in zip(self.features(waves, lengths), targets):
            target = target.detach().to(source.device)
            if source.shape[-1] != target.shape[-1]:
                raise ValueError("WavLM source/target channel dimensions differ")
            if target.shape[0] != source.shape[0]:
                target = F.interpolate(target.T[None], size=source.shape[0],
                                       mode="linear", align_corners=False)[0].T
            similarity = (F.normalize(source, dim=-1) * F.normalize(target, dim=-1)).sum(dim=-1)
            losses.append(1.0 - similarity.mean())
        return torch.stack(losses)


class WhisperScorer:
    """Separately constructed held-out model; never instantiated by generators."""

    def __init__(self, path, device, precision="float32"):
        _precision(precision)
        self.device = torch.device(device)
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_dir():
            raise FileNotFoundError(f"Local Whisper scorer directory does not exist: {self.path}")
        started = time.perf_counter()
        self.model, self.tokenizer, self.processor, _ = _load_components(self.path, self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.metadata = {
            "precision": precision, "attention": "sdpa", "tf32": False,
            "local_files_only": True, "device": str(self.device),
            "load_seconds": time.perf_counter() - started, "decoding": dict(DECODING),
        }

    def decode(self, waves, lengths):
        return _decode(self.model, self.processor, waves, lengths, self.device)
