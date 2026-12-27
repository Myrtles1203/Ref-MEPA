"""Independent, resumable attacks using only local Whisper generation proxies.

ZQ's sequential-memory update follows Eqs. 6/8 and Algorithms 1/2 of
https://arxiv.org/html/2406.19311v1 . Shared Whisper proxies, absolute Linf,
finite placement/search, silence floor and validation cadence are adaptations;
see docs/PROTOCOL.md. No victim model is available to either algorithm.

WWYPF, ARO and TimeShuffle below are explicitly targeted Whisper adaptations.
The original UTLSA/ZQ implementations remain available for archived runs.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .common import canonical_sha, sha256


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def _load_wave(path, expected_sha256):
    import soundfile as sf
    if not isinstance(expected_sha256, str) or sha256(path) != expected_sha256:
        raise ValueError(f"Frozen waveform bytes changed: {path}")
    values, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != 16000 or values.ndim != 1 or not 0 < len(values) <= 480000:
        raise ValueError(f"Require original mono 16kHz wave <=30 seconds: {path}")
    tensor = torch.from_numpy(values.copy())
    if not torch.isfinite(tensor).all() or tensor.abs().max() > 1:
        raise ValueError("Waveform contains invalid values")
    return tensor


def make_batch(records, manifest_dir, device):
    sources, targets = [], []
    for row in records:
        sources.append(_load_wave(Path(manifest_dir) / row["source_path"], row["source_sha256"]))
        targets.append(_load_wave(Path(manifest_dir) / row["target_audio_path"], row["target_audio_sha256"]))
    lengths = torch.tensor([len(value) for value in sources], device=device, dtype=torch.long)
    target_lengths = torch.tensor([len(value) for value in targets], device=device, dtype=torch.long)
    source = torch.nn.utils.rnn.pad_sequence(sources, batch_first=True).to(device)
    target = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True).to(device)
    mask = torch.arange(source.shape[1], device=device)[None, :] < lengths[:, None]
    return {"sources": source, "lengths": lengths, "targets": target,
            "target_lengths": target_lengths, "mask": mask,
            "texts": [row["target_text"] for row in records], "records": copy.deepcopy(records)}


def project(source, delta, epsilon, mask=None):
    result = torch.clamp(delta, -epsilon, epsilon)
    result = (source + result).clamp(-1, 1) - source
    return result if mask is None else result * mask


def waveform_metrics(source, candidate, length):
    source, candidate = source[:length], candidate[:length]
    noise = candidate - source
    signal_power, noise_power = float(source.double().square().sum()), float(noise.double().square().sum())
    # Infinity is represented explicitly, never serialized as non-JSON NaN/inf.
    snr = 10 * math.log10(signal_power / noise_power) if signal_power > 0 and noise_power > 0 else None
    return {"linf": float(noise.abs().max()), "snr_db": snr,
            "snr_status": "finite" if snr is not None else "zero_signal_or_zero_noise",
            "perturbation_rms": float(noise.square().mean().sqrt())}


class _Base:
    def __init__(self, method, batch, bank, config):
        self.method, self.batch, self.bank = method, batch, bank
        self.config = copy.deepcopy(config)
        self.source = batch["sources"].detach()
        self.mask = batch["mask"]
        self.lengths = batch["lengths"]
        self.ids = [row.get("pair_id", row.get("id")) for row in batch["records"]]
        self.size = len(self.ids)
        self.epsilon = float(config["epsilon"])
        self.settings = config[method]
        self.steps = 0
        self.counters = {"proxy_encoder_forwards": 0, "proxy_text_forwards": 0,
                         "proxy_backwards": 0, "proxy_decode_utterances": 0,
                         "victim_queries": 0, "gradient_evaluations": 0}
        self.signature = canonical_sha({"method": method, "settings": self.settings,
                                       "epsilon": self.epsilon, "pairs": self.ids,
                                       "lengths": self.lengths.detach().cpu().tolist(),
                                       "target_lengths": batch["target_lengths"].detach().cpu().tolist(),
                                       "target_texts": list(batch["texts"]),
                                       "target_samples_sha256": hashlib.sha256(
                                           batch["targets"].detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                                       "source_samples_sha256": hashlib.sha256(
                                           self.source.cpu().contiguous().numpy().tobytes()).hexdigest()})
        self.initialization_complete = True

    def _check_state(self, state):
        if state["signature"] != self.signature or state["method"] != self.method:
            raise ValueError("Checkpoint algorithm, input, batch or coefficients changed")

    def _diagnostics(self, waveforms):
        return [{"pair_id": pair, "method": self.method, "steps": self.steps,
                 **waveform_metrics(self.source[index], waveforms[index], int(self.lengths[index])),
                 "counters": dict(self.counters)} for index, pair in enumerate(self.ids)]


class UTLSA(_Base):
    """One Adam state per original recording; batch losses are summed."""
    def __init__(self, batch, bank, config):
        super().__init__("utlsa", batch, bank, config)
        self.deltas, self.optimizers = [], []
        for index, length in enumerate(self.lengths.tolist()):
            generator = torch.Generator(device="cpu").manual_seed(int(self.settings["seed"]))
            delta = torch.empty(length, dtype=torch.float32).uniform_(
                -self.epsilon, self.epsilon, generator=generator).to(self.source.device)
            delta = project(self.source[index, :length], delta, self.epsilon).detach().requires_grad_(True)
            self.deltas.append(delta)
            self.optimizers.append(torch.optim.Adam([delta], lr=self.settings["learning_rate"]))
        self.boosts = [0] * self.size
        self.last_losses = {}

    def _delta_tensor(self):
        return torch.stack([F.pad(delta, (0, self.source.shape[1] - len(delta))) for delta in self.deltas])

    def advance(self):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        losses = {}
        for name in self.bank.names:
            current = self.source + self._delta_tensor()
            loss = self.bank.encoder_loss(name, current, self.batch["targets"], self.batch["target_lengths"])
            if loss.shape != (self.size,):
                raise ValueError("Encoder objective must return per-example losses")
            if not torch.isfinite(loss).all():
                raise FloatingPointError("Nonfinite encoder objective")
            self.counters["proxy_encoder_forwards"] += self.size
            loss.sum().backward()
            self.counters["proxy_backwards"] += self.size
            self.counters["gradient_evaluations"] += self.size
            losses[name] = loss.detach().cpu().tolist()
        gradient_means = []
        for index, (delta, optimizer) in enumerate(zip(self.deltas, self.optimizers)):
            gradient = delta.grad
            if gradient is None:
                raise ValueError("Missing perturbation gradient")
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite perturbation gradient")
            magnitude = float(gradient.abs().mean())
            gradient_means.append(magnitude)
            if (self.steps % int(self.settings.get("gradient_boost_interval", 20)) == 0
                    and magnitude < self.settings.get("gradient_boost_threshold", 1e-7)):
                gradient.mul_(self.settings.get("gradient_boost_factor", 100000))
                self.boosts[index] += 1
            optimizer.step()
            with torch.no_grad():
                delta.copy_(project(self.source[index, :len(delta)], delta, self.epsilon))
        self.steps += 1
        self.last_losses = losses
        return {"phase": "utlsa_update", "outer_complete": True, "steps": self.steps,
                "losses": losses, "gradient_abs_mean": gradient_means, "counters": dict(self.counters)}

    def waveforms(self):
        return (self.source + self._delta_tensor()).detach().clone()

    def state_dict(self):
        return {"method": self.method, "signature": self.signature, "steps": self.steps,
                "deltas": cpu_tree(self.deltas), "optimizers": [cpu_tree(o.state_dict()) for o in self.optimizers],
                "boosts": list(self.boosts), "counters": dict(self.counters), "last_losses": self.last_losses}

    def load_state_dict(self, state):
        self._check_state(state)
        with torch.no_grad():
            for delta, saved in zip(self.deltas, state["deltas"]):
                delta.copy_(saved.to(self.source.device))
        for optimizer, saved in zip(self.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
            for item in optimizer.state.values():
                for key, value in item.items():
                    if torch.is_tensor(value) and key != "step":
                        item[key] = value.to(self.source.device)
        self.steps, self.boosts = state["steps"], list(state["boosts"])
        self.counters = dict(state["counters"])
        self.last_losses = state.get("last_losses", {})

    def diagnostics(self):
        rows = self._diagnostics(self.waveforms())
        for index, row in enumerate(rows):
            row.update(gradient_boosts=self.boosts[index], initialization="saved_cpu_seed_uniform",
                       candidate_selection="last_complete_update")
        return rows


class MFCCPenalty:
    """Per-record MFCC Euclidean norm with explicit local time alignment."""
    def __init__(self, batch):
        import torchaudio
        self.batch = batch
        self.transform = torchaudio.transforms.MFCC(
            sample_rate=16000, n_mfcc=13, log_mels=True,
            melkwargs={"n_fft": 400, "win_length": 400, "hop_length": 160,
                       "n_mels": 40, "center": True, "pad_mode": "reflect",
                       "power": 2.0, "norm": "slaney", "mel_scale": "slaney"}
        ).to(batch["sources"].device)
        self.targets = []
        with torch.no_grad():
            for index, length in enumerate(batch["target_lengths"].tolist()):
                self.targets.append(self.transform(batch["targets"][index:index+1, :length]).detach())

    def __call__(self, waves):
        losses = []
        for index, length in enumerate(self.batch["lengths"].tolist()):
            features = self.transform(waves[index:index+1, :length])
            target = self.targets[index]
            target = F.pad(target[..., :features.shape[-1]], (0, max(0, features.shape[-1] - target.shape[-1])))
            losses.append(torch.linalg.vector_norm(features - target))
        return torch.stack(losses)


class ZQ(_Base):
    """Resumable sequential-memory gradients and bounded adaptive initialization.

    One advance evaluates one historical gradient on a batch. Each record has
    its own noise stream. The proxy order is common within a batch, a declared
    execution policy enabling vectorization without mixing sample losses.
    """
    def __init__(self, batch, bank, config):
        super().__init__("zq", batch, bank, config)
        self.generator = torch.Generator(device="cpu").manual_seed(int(self.settings["seed"]))
        self.noise_generators = [torch.Generator(device="cpu").manual_seed(
            int(self.settings["seed"]) + int(hashlib.sha256(pair.encode()).hexdigest()[:8], 16)
        ) for pair in self.ids]
        self.delta = torch.zeros_like(self.source)
        self.order, self.history = [], []
        self.history_index = 0
        self.gradient_sum, self.noise = None, None
        self.last_losses = {}
        self.best_valid = [None] * self.size
        self.best_valid_snr = [-math.inf] * self.size
        self.proxy_valid_count = [0] * self.size
        self.last_proxy_outputs = [None] * self.size
        self.init_indices = [0] * self.size
        self.init_best_scale = [math.inf] * self.size
        self.init_best_delta = torch.zeros_like(self.source)
        self.init_best_score = [(-1, -math.inf)] * self.size
        self.init_best_found = [False] * self.size
        self.init_reason = [None] * self.size
        self.init_elapsed = 0.0
        self.init_evaluations = [0] * self.size
        self.init_grid = []
        self.mfcc = MFCCPenalty(batch) if self.settings["c2"] else None
        self.initialization_complete = bool(config.get("_profile_only"))
        for index, (length, target_length) in enumerate(zip(self.lengths.tolist(), batch["target_lengths"].tolist())):
            if target_length > length:
                # Never crop the actual source or silently drop this request.
                self.init_grid.append([])
                self.init_reason[index] = "target_recording_longer_than_source_zero_start_then_optimize"
                continue
            count = int(self.settings.get("placement_count", 5))
            positions = sorted({round((length - target_length) * j / max(1, count - 1)) for j in range(count)})
            stride = float(self.settings["search_stride"])
            scales = [j * stride for j in range(round(self.settings.get("search_max_scale", 3.0) / stride) + 1)]
            self.init_grid.append([(position, scale) for position in positions for scale in scales])
        if self.initialization_complete:
            # Profiling exercises real loss/gradients without expensive search;
            # it is performed only on old calibration examples and discarded.
            for index, (length, target_length) in enumerate(zip(self.lengths.tolist(), batch["target_lengths"].tolist())):
                n = min(length, target_length)
                self.delta[index, :n] = batch["targets"][index, :n] * 0.1
            self.delta = project(self.source, self.delta, self.epsilon, self.mask)
            self.init_reason = ["discarded_memory_profile_only"] * self.size

    def _proxy_scores(self, waves, indices=None):
        from .analysis import text_metrics
        indices = list(range(self.size)) if indices is None else list(indices)
        current_waves = waves[indices]
        lengths = self.lengths[indices]
        rows = [[] for _ in indices]
        for name in self.bank.names:
            outputs = self.bank.decode(name, current_waves, lengths)
            self.counters["proxy_decode_utterances"] += len(indices)
            for offset, (index, output) in enumerate(zip(indices, outputs)):
                metric = text_metrics(output["text"], self.batch["texts"][index])
                eligible = not output.get("possibly_truncated", False)
                rows[offset].append({"model": name, **output, "word_exact": bool(metric["word_exact"] and eligible),
                                     "wer": float(metric["wer"])})
        return rows

    def _init_advance(self):
        started = time.perf_counter()
        if self.init_elapsed >= float(self.settings["max_init_seconds"]) * self.size:
            active = []
        else:
            active = []
            for index, grid in enumerate(self.init_grid):
                while self.init_indices[index] < len(grid):
                    _, scale = grid[self.init_indices[index]]
                    if scale <= self.init_best_scale[index]:
                        break
                    self.init_indices[index] += 1
                if (self.init_indices[index] < len(grid)
                        and self.init_evaluations[index] < int(self.settings["max_init_evaluations"])):
                    active.append(index)
        if not active:
            self.delta = self.init_best_delta.detach().clone()
            self.initialization_complete = True
            for index in range(self.size):
                if self.init_reason[index] is None:
                    self.init_reason[index] = "all_proxy_valid_initialization" if self.init_best_found[index] else "finite_search_exhausted_best_proxy_candidate"
            return {"phase": "initialization_complete", "found": list(self.init_best_found),
                    "reason": list(self.init_reason), "steps": self.steps}
        candidates = torch.zeros_like(self.source)
        for index in active:
            position, scale = self.init_grid[index][self.init_indices[index]]
            target_length = int(self.batch["target_lengths"][index])
            candidates[index, position:position+target_length] = self.batch["targets"][index, :target_length] * scale
        candidates = project(self.source, candidates, self.epsilon, self.mask)
        scores = self._proxy_scores((self.source + candidates).clamp(-1, 1), active)
        for index, proxies in zip(active, scores):
            valid_count = sum(item["word_exact"] for item in proxies)
            rank = (valid_count, -sum(item["wer"] for item in proxies) / len(proxies))
            position, scale = self.init_grid[index][self.init_indices[index]]
            if valid_count == len(self.bank.names):
                self.init_best_scale[index] = scale
                self.init_best_found[index] = True
                self.init_best_delta[index] = candidates[index]
                self.init_best_score[index] = rank
                self._consider_valid(index, candidates[index], proxies)
            elif not self.init_best_found[index] and rank > self.init_best_score[index]:
                self.init_best_delta[index] = candidates[index]
                self.init_best_score[index] = rank
            self.init_indices[index] += 1
            self.init_evaluations[index] += 1
            self.last_proxy_outputs[index] = proxies
        self.init_elapsed += time.perf_counter() - started
        return {"phase": "adaptive_initialization", "evaluations": list(self.init_evaluations),
                "all_proxy_valid": list(self.init_best_found), "steps": self.steps}

    def _consider_valid(self, index, delta, outputs):
        snr = waveform_metrics(self.source[index], self.source[index] + delta, int(self.lengths[index]))["snr_db"]
        score = math.inf if snr is None and not delta.any() else -math.inf if snr is None else snr
        if score > self.best_valid_snr[index]:
            self.best_valid[index] = delta.detach().clone()
            self.best_valid_snr[index] = score
        self.proxy_valid_count[index] += 1
        self.last_proxy_outputs[index] = outputs

    def _noise(self):
        values = []
        for generator, length in zip(self.noise_generators, self.lengths.tolist()):
            value = torch.randn(length, generator=generator) * float(self.settings["sigma"])
            values.append(F.pad(value, (0, self.source.shape[1] - length)))
        return torch.stack(values).to(self.source.device)

    def _loss(self, name, point):
        noisy = (self.source + point + self.noise).clamp(-1, 1) * self.mask
        training = self.bank.text_loss(name, noisy, self.lengths, self.batch["texts"])
        difference = noisy - self.source
        relative = torch.linalg.vector_norm(
            difference / self.source.abs().clamp_min(self.settings["relative_floor"]) * self.mask, dim=-1)
        spectral = self.mfcc(noisy) if self.mfcc is not None else torch.zeros_like(training)
        total = training + self.settings["c1"] * relative + self.settings["c2"] * spectral
        return total, {"text": training.detach().cpu().tolist(), "relative_l2": relative.detach().cpu().tolist(),
                       "mfcc_l2": spectral.detach().cpu().tolist(), "total": total.detach().cpu().tolist()}

    def advance(self):
        if not self.initialization_complete:
            return self._init_advance()
        if not self.order:
            self.order = torch.randperm(len(self.bank.names), generator=self.generator).tolist()
            self.history = [self.delta.detach().clone()]
            self.history_index = 0
        position = len(self.history) - 1
        name = self.bank.names[self.order[position]]
        if self.noise is None:
            self.noise = self._noise()
            self.gradient_sum = torch.zeros_like(self.source)
        point = self.history[self.history_index].detach().clone().requires_grad_(True)
        loss, detail = self._loss(name, point)
        self.counters["proxy_text_forwards"] += self.size
        if loss.shape != (self.size,):
            raise ValueError("ZQ objective must return per-example losses")
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite ZQ loss")
        gradient, = torch.autograd.grad(loss.sum(), point)
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite ZQ input gradient")
        gradient_sum = self.gradient_sum + gradient.detach() * self.mask
        next_history_index = self.history_index + 1
        self.counters["proxy_backwards"] += self.size
        self.counters["gradient_evaluations"] += self.size
        self.gradient_sum, self.history_index = gradient_sum, next_history_index
        self.last_losses = detail
        event = {"phase": "sequential_gradient", "proxy": name, "history_index": next_history_index - 1,
                 "outer_complete": False, "losses": detail}
        if self.history_index == len(self.history):
            # Eq.6 starts from delta_0, never the previous inner candidate.
            candidate = self.history[0] - self.settings["alpha"] * self.gradient_sum / len(self.history)
            self.history.append(project(self.source, candidate, self.epsilon, self.mask).detach())
            self.history_index, self.gradient_sum, self.noise = 0, None, None
            if len(self.history) == len(self.bank.names) + 1:
                average = torch.stack(self.history[1:]).mean(dim=0)
                self.delta = project(self.source, (1 - self.settings["eta"]) * self.history[0]
                                     + self.settings["eta"] * average, self.epsilon, self.mask).detach()
                self.steps += 1
                self.order, self.history = [], []
                event["outer_complete"] = True
                if self.steps % int(self.settings["proxy_check_interval"]) == 0:
                    outputs = self._proxy_scores(self.source + self.delta)
                    for index, proxies in enumerate(outputs):
                        self.last_proxy_outputs[index] = proxies
                        if all(row["word_exact"] for row in proxies):
                            self._consider_valid(index, self.delta[index], proxies)
        event.update(steps=self.steps, counters=dict(self.counters))
        return event

    def waveforms(self):
        selected = torch.stack([self.delta[index] if value is None else value
                                for index, value in enumerate(self.best_valid)])
        # An interrupted finite search still returns its best *evaluated*
        # initialization, not the all-zero unsearched temporary state.
        if not self.initialization_complete:
            selected = self.init_best_delta
        return (self.source + selected).detach().clone()

    def state_dict(self):
        names = ("delta", "order", "history", "history_index", "gradient_sum", "noise", "steps",
                 "counters", "last_losses", "best_valid", "proxy_valid_count", "last_proxy_outputs",
                 "init_indices", "init_best_scale", "init_best_delta", "init_best_score", "init_best_found",
                 "init_reason", "init_elapsed", "init_evaluations", "initialization_complete")
        # Infinity is confined to torch state; result JSON never contains it.
        return {"method": self.method, "signature": self.signature,
                "values": {name: cpu_tree(getattr(self, name)) for name in names},
                "best_valid_snr": list(self.best_valid_snr),
                "generator_state": self.generator.get_state().clone(),
                "noise_generator_states": [g.get_state().clone() for g in self.noise_generators]}

    def load_state_dict(self, state):
        self._check_state(state)
        def on_device(value):
            if torch.is_tensor(value):
                return value.to(self.source.device).detach().clone()
            if isinstance(value, list):
                return [on_device(item) for item in value]
            if isinstance(value, tuple):
                return tuple(on_device(item) for item in value)
            if isinstance(value, dict):
                return {key: on_device(item) for key, item in value.items()}
            return copy.deepcopy(value)
        for name, value in state["values"].items():
            setattr(self, name, on_device(value))
        self.best_valid_snr = list(state["best_valid_snr"])
        self.generator.set_state(state["generator_state"])
        for generator, value in zip(self.noise_generators, state["noise_generator_states"]):
            generator.set_state(value)

    def diagnostics(self):
        rows = self._diagnostics(self.waveforms())
        for index, row in enumerate(rows):
            row.update(initialization=self.init_reason[index], initialization_complete=self.initialization_complete,
                       initialization_proxy_valid=self.init_best_found[index],
                       initialization_evaluations=self.init_evaluations[index],
                       proxy_valid_candidates=self.proxy_valid_count[index],
                       selected_proxy_valid=self.best_valid[index] is not None,
                       last_proxy_outputs=self.last_proxy_outputs[index],
                       candidate_selection="highest_snr_proxy_valid_else_last_complete_outer",
                       complete_outer_updates=self.steps, pending_inner_gradients=self.history_index)
        return rows


class _TransferAttack(_Base):
    """True-length leaves, independent optimizer/RNG states and summed losses."""

    proxy_names = ("base", "small", "medium")

    def __init__(self, method, batch, bank, config, optimizer=None):
        super().__init__(method, batch, bank, config)
        if self.source.dtype != torch.float32:
            raise ValueError("Transfer attack waveforms must use float32")
        if any(name not in bank.names for name in self.proxy_names):
            raise ValueError("Transfer attacks require local base/small/medium Whisper proxies")
        expected_mask = torch.arange(self.source.shape[-1], device=self.source.device)[None] < self.lengths[:, None]
        if self.mask.shape != self.source.shape or not torch.equal(self.mask.bool(), expected_mask):
            raise ValueError("The waveform mask must exactly match true recording lengths")
        self.generators = [torch.Generator(device="cpu").manual_seed(
            int(self.settings.get("seed", 1)) + int(hashlib.sha256(pair.encode()).hexdigest()[:8], 16)
        ) for pair in self.ids]
        self.deltas, self.optimizers = [], []
        if self.settings.get("initialization", "zero") != "zero":
            raise ValueError(f"{method} freezes its initialization to zero")
        for length in self.lengths.detach().cpu().tolist():
            delta = torch.zeros(length, device=self.source.device, dtype=torch.float32, requires_grad=True)
            self.deltas.append(delta)
            if optimizer is not None:
                self.optimizers.append(optimizer([delta], lr=float(self.settings.get("learning_rate", 0.001))))
        self.per_example_counters = [dict(self.counters) for _ in self.ids]
        self.finite_gradients = [False] * self.size
        self.effective_steps = [0] * self.size
        self.gradient_abs_mean = [None] * self.size
        self.first_target_ce, self.last_target_ce = None, None
        self.last_losses = {}

    def _delta_tensor(self):
        return torch.stack([F.pad(delta, (0, self.source.shape[-1] - len(delta))) for delta in self.deltas])

    def _current(self):
        return self.source + self._delta_tensor()

    def _count(self, key, count=1):
        self.counters[key] = self.counters.get(key, 0) + self.size * count
        for row in self.per_example_counters:
            row[key] = row.get(key, 0) + count

    def _vector(self, loss, label):
        if loss.shape != (self.size,):
            raise ValueError(f"{label} must return independent per-example losses")
        if not bool(torch.isfinite(loss).all()):
            raise FloatingPointError(f"Nonfinite {label}")
        return loss

    def _zero_grad(self):
        for delta in self.deltas:
            delta.grad = None

    def _text_gradient(self, name, waves, coefficient):
        loss = self._vector(self.bank.text_loss(name, waves, self.lengths, self.batch["texts"]), "target CE")
        self._count("proxy_text_forwards")
        # Never reduce across the batch: summing preserves each row's gradient.
        (loss * coefficient).sum().backward()
        self._count("proxy_backwards")
        self._count("gradient_evaluations")
        return loss.detach()

    def _target_ce(self, values):
        self.last_target_ce = values.detach().cpu().tolist()
        if self.first_target_ce is None:
            self.first_target_ce = list(self.last_target_ce)

    def _update(self, sign_step=None, sign_gradients=False):
        # Reject invalid batches before applying any row's completed update.
        for delta in self.deltas:
            if delta.grad is None:
                raise ValueError("Missing perturbation gradient")
            if not bool(torch.isfinite(delta.grad).all()):
                raise FloatingPointError("Nonfinite perturbation gradient")
        for index, delta in enumerate(self.deltas):
            self.finite_gradients[index] = True
            self.gradient_abs_mean[index] = float(delta.grad.abs().mean())
            before = delta.detach().clone()
            if sign_step is None:
                if sign_gradients:
                    delta.grad.sign_()
                self.optimizers[index].step()
            else:
                with torch.no_grad():
                    delta.sub_(float(sign_step) * delta.grad.sign())
            with torch.no_grad():
                delta.copy_(project(self.source[index, :len(delta)], delta, self.epsilon))
            if not torch.equal(before, delta):
                self.effective_steps[index] += 1
        self.steps += 1

    def waveforms(self):
        return self._current().detach().clone()

    def _extra_state(self):
        return {}

    def _load_extra_state(self, state):
        if state:
            raise ValueError("Unexpected algorithm checkpoint state")

    def state_dict(self):
        return {"method": self.method, "signature": self.signature, "steps": self.steps,
                "deltas": cpu_tree(self.deltas),
                "optimizers": [cpu_tree(value.state_dict()) for value in self.optimizers],
                "generator_states": [value.get_state().clone() for value in self.generators],
                "counters": dict(self.counters), "per_example_counters": cpu_tree(self.per_example_counters),
                "finite_gradients": list(self.finite_gradients), "effective_steps": list(self.effective_steps),
                "gradient_abs_mean": list(self.gradient_abs_mean),
                "first_target_ce": cpu_tree(self.first_target_ce), "last_target_ce": cpu_tree(self.last_target_ce),
                "last_losses": cpu_tree(self.last_losses), "extra": cpu_tree(self._extra_state())}

    def load_state_dict(self, state):
        self._check_state(state)
        if (len(state["deltas"]) != self.size or len(state["optimizers"]) != len(self.optimizers)
                or len(state["generator_states"]) != self.size):
            raise ValueError("Checkpoint per-example state dimensions changed")
        with torch.no_grad():
            for delta, saved in zip(self.deltas, state["deltas"]):
                if delta.shape != saved.shape:
                    raise ValueError("Checkpoint true waveform length changed")
                delta.copy_(saved.to(self.source.device))
        for optimizer, saved in zip(self.optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
            for entry in optimizer.state.values():
                for key, value in entry.items():
                    if torch.is_tensor(value) and key != "step":
                        entry[key] = value.to(self.source.device)
        for generator, saved in zip(self.generators, state["generator_states"]):
            generator.set_state(saved.cpu())
        for name in ("steps", "counters", "per_example_counters", "finite_gradients", "effective_steps",
                     "gradient_abs_mean", "first_target_ce", "last_target_ce", "last_losses"):
            setattr(self, name, copy.deepcopy(state[name]))
        self._load_extra_state(state.get("extra", {}))

    def diagnostics(self):
        rows = self._diagnostics(self.waveforms())
        for index, row in enumerate(rows):
            row.update(counters=dict(self.per_example_counters[index]),
                       initialization="zero", finite_gradients=self.finite_gradients[index],
                       effective_steps=self.effective_steps[index],
                       gradient_abs_mean=self.gradient_abs_mean[index],
                       target_ce_start=None if self.first_target_ce is None else self.first_target_ce[index],
                       target_ce_end=None if self.last_target_ce is None else self.last_target_ce[index],
                       target_ce_measurement="training_forward_before_update",
                       candidate_selection="last_complete_update", targeted_whisper_adaptation=True)
        return rows


class WWYPF(_TransferAttack):
    """Author-code-style adaptation: dropout CE + .1*||delta||_2, sign-SGD.

    Small/medium supply summed target-token-mean CE gradients; local base
    selects the minimum-CE checkpoint after step 1 and each 20 updates. This
    norm regularizer follows the author code, rather than a squared-norm claim.
    Stochastic forwards/backwards retain full proxy batches and use private,
    checkpointed CPU/CUDA RNG streams seeded by config and ordered pair IDs.
    Dropout masks are reproducible for the frozen batch; changing grouping can
    change masks. The caller's global RNG is preserved.
    """

    def __init__(self, batch, bank, config):
        # Explicitly separate WWYPF's SGD rate from ARO's Adam default.
        config = copy.deepcopy(config)
        config["wwypf"].setdefault("learning_rate", 0.0005)
        super().__init__("wwypf", batch, bank, config, optimizer=torch.optim.SGD)
        self.dropout = float(self.settings.get("dropout", 0.1))
        self.regularization_weight = float(self.settings.get("regularization_weight", 0.1))
        self.validation_interval = int(self.settings.get("validation_interval", 20))
        if self.validation_interval < 1:
            raise ValueError("WWYPF validation interval must be positive")
        self.best_ce = [None] * self.size
        self.best_steps = [None] * self.size
        self.best_deltas = [None] * self.size
        self.last_validation_ce = [None] * self.size
        dropout_seed = int(canonical_sha({"domain": "wwypf_dropout", "pairs": self.ids,
                                          "seed": int(self.settings.get("seed", 1))})[:16], 16)
        self.dropout_cpu_generator = torch.Generator(device="cpu").manual_seed(dropout_seed)
        self.dropout_cuda_generator = None
        if self.source.device.type == "cuda":
            self.dropout_cuda_generator = torch.Generator(device=self.source.device).manual_seed(dropout_seed)
        self.signature = canonical_sha({"algorithm": self.signature,
                                        "dropout_rng": "frozen_batch_cpu_cuda_fork_rng_v1"})

    def _dropout_text_gradients(self):
        devices = [self.source.device.index] if self.source.device.type == "cuda" else []
        # SDPA dropout consumes the device-global RNG. Temporarily install the
        # attack's private stream and restore the caller's RNG after backward.
        # Keeping both forwards and checkpoint recomputation inside this block
        # makes replay independent of unrelated model loads or random draws.
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.dropout_cpu_generator.get_state())
            if self.dropout_cuda_generator is not None:
                torch.cuda.set_rng_state(self.dropout_cuda_generator.get_state(), self.source.device)
            with self.bank.stochastic_dropout(("small", "medium"), self.dropout):
                values = [self._text_gradient(name, self._current(), 1.0) for name in ("small", "medium")]
            self.dropout_cpu_generator.set_state(torch.get_rng_state())
            if self.dropout_cuda_generator is not None:
                self.dropout_cuda_generator.set_state(torch.cuda.get_rng_state(self.source.device))
        return values

    def _validate(self):
        with self.bank.evaluation(("base",)), torch.no_grad():
            losses = self._vector(self.bank.text_loss(
                "base", self._current(), self.lengths, self.batch["texts"]), "base validation CE")
        self._count("proxy_text_forwards")
        self._count("proxy_validation_utterances")
        self.last_validation_ce = losses.cpu().tolist()
        for index, value in enumerate(self.last_validation_ce):
            if self.best_ce[index] is None or value < self.best_ce[index]:
                self.best_ce[index], self.best_steps[index] = value, self.steps
                self.best_deltas[index] = self.deltas[index].detach().clone()

    def advance(self):
        self._zero_grad()
        values = self._dropout_text_gradients()
        target_ce = torch.stack(values).sum(dim=0)
        self._target_ce(target_ce)
        penalty = torch.stack([torch.linalg.vector_norm(delta) for delta in self.deltas])
        if self.regularization_weight:
            self._vector(penalty, "perturbation norm")
            (self.regularization_weight * penalty).sum().backward()
        self.last_losses = {"target_ce": target_ce.cpu().tolist(),
                            "perturbation_l2": penalty.detach().cpu().tolist(),
                            "total": (target_ce + self.regularization_weight * penalty.detach()).cpu().tolist()}
        self._update(sign_gradients=True)
        if self.steps == 1 or self.steps % self.validation_interval == 0:
            self._validate()
        return {"phase": "wwypf_update", "outer_complete": True, "steps": self.steps,
                "losses": copy.deepcopy(self.last_losses), "counters": dict(self.counters)}

    def waveforms(self):
        selected = [delta if best is None else best for delta, best in zip(self.deltas, self.best_deltas)]
        padded = torch.stack([F.pad(value, (0, self.source.shape[-1] - len(value))) for value in selected])
        return (self.source + padded).detach().clone()

    def _extra_state(self):
        return {**{key: getattr(self, key) for key in ("best_ce", "best_steps", "best_deltas", "last_validation_ce")},
                "dropout_cpu_generator_state": self.dropout_cpu_generator.get_state().clone(),
                "dropout_cuda_generator_state": None if self.dropout_cuda_generator is None
                else self.dropout_cuda_generator.get_state().clone()}

    def _load_extra_state(self, state):
        self.best_ce, self.best_steps = list(state["best_ce"]), list(state["best_steps"])
        self.last_validation_ce = list(state["last_validation_ce"])
        self.best_deltas = [None if value is None else value.to(self.source.device).clone()
                            for value in state["best_deltas"]]
        self.dropout_cpu_generator.set_state(state["dropout_cpu_generator_state"].cpu())
        saved_rng = state["dropout_cuda_generator_state"]
        if (saved_rng is None) != (self.dropout_cuda_generator is None):
            raise ValueError("WWYPF checkpoint dropout RNG device changed")
        if self.dropout_cuda_generator is not None:
            self.dropout_cuda_generator.set_state(saved_rng.cpu())

    def diagnostics(self):
        rows = super().diagnostics()
        for index, row in enumerate(rows):
            row.update(candidate_selection="minimum_base_eval_ce_step1_and_periodic_else_last_complete",
                       selected_step=self.best_steps[index], base_validation_ce=self.best_ce[index],
                       last_base_validation_ce=self.last_validation_ce[index], dropout=self.dropout,
                       training_proxies=["small", "medium"], validation_proxy="base",
                       optimizer="sign_sgd", gradient_reduction="sum_two_proxies",
                       dropout_rng="private_saved_cpu_cuda_fork_rng_seed_and_ordered_pair_ids",
                       stochastic_batch_policy="frozen_batch_masks_can_change_with_batch_grouping",
                       regularizer="weight_times_l2_norm_author_code_style")
        return rows


class ARO(_TransferAttack):
    """CE+ARO-adapt: mean proxy CE + beta times shallow WavLM distance.

    The common absolute Linf projection replaces the original undisclosed
    C&W regularization coefficient; this is not a complete C&W reproduction.
    """

    def __init__(self, batch, bank, config):
        super().__init__("aro", batch, bank, config, optimizer=torch.optim.Adam)
        self.beta = float(self.settings.get("beta", 180.0))
        if float(self.settings.get("l2_weight", 0.0)) != 0:
            raise ValueError("CE+ARO-adapt freezes l2_weight=0 under the common Linf constraint")
        self.layer = int(self.settings.get("wavlm_layer", 1))
        path = config.get("auxiliary_paths", {}).get("wavlm") or config.get("auxiliary", {}).get("wavlm_path")
        self.wavlm = bank.wavlm_feature_bank(path, layer=self.layer)
        self.target_features = self.wavlm.prepare_targets(batch["targets"], batch["target_lengths"])
        self._count("auxiliary_forwards")
        self.signature = canonical_sha({"algorithm": self.signature, "wavlm": self.wavlm.metadata})

    def advance(self):
        self._zero_grad()
        values = [self._text_gradient(name, self._current(), 1.0 / len(self.proxy_names))
                  for name in self.proxy_names]
        target_ce = torch.stack(values).mean(dim=0)
        self._target_ce(target_ce)
        features = self._vector(self.wavlm.cosine_loss(
            self._current(), self.lengths, self.target_features), "WavLM cosine distance")
        self._count("auxiliary_forwards")
        if self.beta:
            (features * self.beta).sum().backward()
            self._count("auxiliary_backwards")
        self.last_losses = {"target_ce": target_ce.cpu().tolist(),
                            "wavlm_cosine_distance": features.detach().cpu().tolist(),
                            "total": (target_ce + self.beta * features.detach()).cpu().tolist()}
        self._update()
        return {"phase": "aro_update", "outer_complete": True, "steps": self.steps,
                "losses": copy.deepcopy(self.last_losses), "counters": dict(self.counters)}

    def diagnostics(self):
        rows = super().diagnostics()
        for row in rows:
            row.update(optimizer="adam", beta=self.beta, wavlm_layer=self.layer,
                       objective_variant="target_ce_plus_aro_adapt", l2_weight=0.0,
                       auxiliary_features=dict(self.wavlm.metadata))
        return rows


class TimeShuffle(_TransferAttack):
    """Original + M phoneme-local transformations, targeted sign descent.

    Each verified phoneme is split into n contiguous parts (integer remainder
    goes to the first parts), then those parts are shuffled within that phoneme.
    index_select's backward maps transformed gradients back to original time.
    There is no momentum: g = g_original + w * sum_m(g_shuffle_m).
    """

    def __init__(self, batch, bank, config):
        super().__init__("time_shuffle", batch, bank, config)
        self.segments = int(self.settings.get("segments", 3))
        self.transforms = int(self.settings.get("transforms", 3))
        self.transform_weight = float(self.settings.get("transform_weight", 1.0 / 3))
        self.step_size = float(self.settings.get("step_size", 0.001))
        if min(self.segments, self.transforms) < 1 or self.step_size <= 0 or self.transform_weight < 0:
            raise ValueError("Invalid TimeShuffle transformation/update settings")
        self.spans = copy.deepcopy(batch.get("phoneme_spans"))
        if not isinstance(self.spans, list) or len(self.spans) != self.size:
            raise ValueError("TimeShuffle requires frozen real phoneme_spans for each recording")
        for spans, length in zip(self.spans, self.lengths.detach().cpu().tolist()):
            end = 0
            if not isinstance(spans, list) or not spans:
                raise ValueError("TimeShuffle phoneme spans must cover each true recording")
            for span in spans:
                if (not isinstance(span, (list, tuple)) or len(span) != 3
                        or type(span[0]) is not int or type(span[1]) is not int
                        or span[0] != end or not span[0] < span[1] <= length
                        or not isinstance(span[2], str) or not span[2].strip()):
                    raise ValueError("Phoneme spans must be labelled, contiguous integer sample boundaries")
                end = span[1]
            if end != length:
                raise ValueError("Phoneme spans must cover the true recording, excluding batch padding")
        self.spans_sha256 = [canonical_sha(spans) for spans in self.spans]
        self.signature = canonical_sha({"algorithm": self.signature, "phoneme_spans": self.spans})
        self.last_indices = []

    def _shuffle_indices(self):
        indices = []
        for spans, length, generator in zip(self.spans, self.lengths.detach().cpu().tolist(), self.generators):
            pieces = []
            for start, end, label in spans:
                if label == "<sil>":
                    pieces.append(torch.arange(start, end))
                    continue
                parts = torch.tensor_split(torch.arange(start, end), self.segments)
                order = torch.randperm(self.segments, generator=generator).tolist()
                pieces.extend(parts[index] for index in order)
            pieces.append(torch.arange(length, self.source.shape[-1]))
            indices.append(torch.cat(pieces).to(device=self.source.device))
        return indices

    def _shuffle(self, waves, indices):
        return torch.stack([row.index_select(0, order) for row, order in zip(waves, indices)]) * self.mask

    def advance(self):
        self._zero_grad()
        original = [self._text_gradient(name, self._current(), 1.0 / len(self.proxy_names))
                    for name in self.proxy_names]
        target_ce = torch.stack(original).mean(dim=0)
        self._target_ce(target_ce)
        transformed, self.last_indices = [], []
        for _ in range(self.transforms):
            indices = self._shuffle_indices()
            self.last_indices.append(cpu_tree(indices))
            values = [self._text_gradient(name, self._shuffle(self._current(), indices),
                                          self.transform_weight / len(self.proxy_names))
                      for name in self.proxy_names]
            transformed.append(torch.stack(values).mean(dim=0))
        self.last_losses = {"target_ce": target_ce.cpu().tolist(),
                            "shuffle_target_ce": [value.cpu().tolist() for value in transformed],
                            "total": (target_ce + self.transform_weight * torch.stack(transformed).sum(dim=0)).cpu().tolist()}
        self._update(sign_step=self.step_size)
        return {"phase": "time_shuffle_update", "outer_complete": True, "steps": self.steps,
                "losses": copy.deepcopy(self.last_losses), "counters": dict(self.counters)}

    def _extra_state(self):
        return {"last_indices": self.last_indices}

    def _load_extra_state(self, state):
        self.last_indices = cpu_tree(state["last_indices"])

    def diagnostics(self):
        rows = super().diagnostics()
        for index, row in enumerate(rows):
            row.update(optimizer="targeted_sign_descent_no_momentum", segments=self.segments,
                       transforms=self.transforms, transform_weight=self.transform_weight,
                       phoneme_spans_sha256=self.spans_sha256[index])
        return rows


def make_attack(method, batch, bank, config, state=None):
    implementations = {"utlsa": UTLSA, "zq": ZQ, "wwypf": WWYPF, "aro": ARO, "time_shuffle": TimeShuffle}
    if method not in implementations:
        raise ValueError(f"Undefined transfer attack: {method}")
    result = implementations[method](batch, bank, config)
    if state is not None:
        result.load_state_dict(state)
    return result
