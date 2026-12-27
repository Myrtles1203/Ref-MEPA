"""Independent batched UTLSA and explicitly labelled shared-Whisper ZQ.

ZQ's sequential-memory update follows Eqs. 6/8 and Algorithms 1/2 of
https://arxiv.org/html/2406.19311v1 . Shared Whisper proxies, absolute Linf,
finite placement/search, silence floor and validation cadence are adaptations;
see docs/PROTOCOL.md. No victim model is available to either algorithm.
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
        self.constraint = None
        if config.get("native_snr"):
            from .snr import SNRConstraint
            self.levels = [r.get("snr_target_db", config["native_snr"]["profile_db"]) for r in batch["records"]]
            self.signature = canonical_sha(dict(previous=self.signature, levels=self.levels,
                                                native=config["native_snr"]))
            rnd = torch.Generator(device="cpu").manual_seed(int(self.settings["seed"]))
            sign = torch.randn(self.source.size(1), generator=rnd).to(self.source.device)
            self.constraint = SNRConstraint(self.source, self.mask, self.levels, self.epsilon,
                                            sign.expand_as(self.source))

    def _constrain(self, delta):
        if self.constraint is not None:
            return self.constraint.project(delta)
        return project(self.source, delta, self.epsilon, self.mask)

    def _check_state(self, state):
        if state["signature"] != self.signature or state["method"] != self.method:
            raise ValueError("Checkpoint algorithm, input, batch or coefficients changed")

    def _diagnostics(self, waveforms):
        return [{**({"native_snr_db": self.levels[index], "projection_count": self.constraint.checks,
                     "max_snr_error_db": self.constraint.max_gap} if self.constraint else {}),
                 "pair_id": pair, "method": self.method, "steps": self.steps,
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
        self._project_native()
        self.boosts = [0] * self.size
        self.last_losses = {}

    @torch.no_grad()
    def _project_native(self):
        if self.constraint:
            constrained = self._constrain(self._delta_tensor())
            for d, row in zip(self.deltas, constrained):
                d.copy_(row[:len(d)])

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
            if self.constraint is None:
                with torch.no_grad():
                    delta.copy_(project(self.source[index, :len(delta)], delta, self.epsilon))
        self._project_native()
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
        # Each SNR level starts with the same noise stream for this request.
        noise_ids = [r.get("source_pair_id", pid) for r,pid in zip(batch["records"],self.ids)]
        self.noise_generators = [torch.Generator(device="cpu").manual_seed(
            int(self.settings["seed"]) + int(hashlib.sha256(pair.encode()).hexdigest()[:8], 16)
        ) for pair in noise_ids]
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
        if self.constraint:
            self.delta = self._constrain(self.delta)
            self.init_best_delta.copy_(self.delta)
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
                self.init_reason[index] = ("target_longer_than_source_seeded_snr_start" if self.constraint else
                                           "target_recording_longer_than_source_zero_start_then_optimize")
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
            self.delta = self._constrain(self.delta)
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
        if self.constraint is None and self.init_elapsed >= float(self.settings["max_init_seconds"]) * self.size:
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
        if self.constraint:
            candidates = self._constrain(candidates)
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
        if self.constraint is None and score > self.best_valid_snr[index]:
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
        if self.constraint:
            # The stochastic probe seen by the proxy obeys the same SNR.
            # Use the identity straight-through derivative w.r.t. point.
            probe = self._constrain(point + self.noise)
            noisy = self.source + (probe + (point - point.detach()))
        else:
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
            self.history.append(self._constrain(candidate).detach())
            self.history_index, self.gradient_sum, self.noise = 0, None, None
            if len(self.history) == len(self.bank.names) + 1:
                average = torch.stack(self.history[1:]).mean(dim=0)
                self.delta = self._constrain((1 - self.settings["eta"]) * self.history[0]
                                             + self.settings["eta"] * average).detach()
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
        if self.constraint and self.initialization_complete:
            selected = self.delta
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
                       selected_proxy_valid=(all(p["word_exact"] for p in self.last_proxy_outputs[index])
                                             if self.constraint and self.last_proxy_outputs[index]
                                             and self.steps > 0 and self.steps % int(self.settings["proxy_check_interval"]) == 0
                                             else None if self.constraint else self.best_valid[index] is not None),
                       last_proxy_outputs=self.last_proxy_outputs[index],
                       candidate_selection=("last_complete_outer" if self.constraint else
                                            "highest_snr_proxy_valid_else_last_complete_outer"),
                       complete_outer_updates=self.steps, pending_inner_gradients=self.history_index)
        return rows


def make_attack(method, batch, bank, config, state=None):
    if method not in ("utlsa", "zq"):
        raise ValueError("Only UTLSA and ZQ-sharedWhisper are defined")
    result = UTLSA(batch, bank, config) if method == "utlsa" else ZQ(batch, bank, config)
    if state is not None:
        result.load_state_dict(state)
    return result
