"""Batch-one bridge to the four frozen LibriSpeech100 round-one controls.

The original adapters and objectives are imported unchanged.  They are used
one pair at a time: RGE/DGWE require [1, N], and the old frontend's global
maximum is only independent across recordings at batch size one.  The VCTK
worker owns the wall clock and checkpoint publication; this module performs
no decoding and never loads the held-out model.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "five/utlsa_core"
REFERENCE_CONFIG = ROOT / "vctk/reference_config.json"
METHODS = ("rge", "dgwe", "ce_sum", "full_frame")
PROXIES = ("base", "small", "medium")
MAX_BATCH_SIZE = 1
_PACKAGE = "_vctk_round1_utlsa_core"
_CORE_FILES = ("__init__.py", "backend.py", "encoder.py", "update.py",
               "loss_backend.py", "rge_adapter/__init__.py", "rge_adapter/adapter.py")


def configure(method):
    """Return only the already-used formal parameters, with their provenance."""
    if method not in METHODS:
        raise ValueError(f"Unregistered legacy method: {method}")
    raw = REFERENCE_CONFIG.read_bytes()
    old = json.loads(raw)
    if (old["surrogates"] != list(PROXIES) or old["epsilon"] != .05
            or old["dtype"] != "float32" or old["attention"] != "sdpa" or old["tf32"]):
        raise ValueError("The archived round-one numerical contract changed")
    settings = dict(seed=old["seeds"][method], learning_rate=old["learning_rates"][method],
                    objective="full_encoder" if method == "full_frame" else "decoder_ce",
                    initialization="zero" if method in ("rge", "dgwe") else "projected_cpu_uniform")
    if method in ("rge", "dgwe"):
        settings["ensemble_config"] = copy.deepcopy(old["ensemble_configs"][method])
    return dict(method=method, epsilon=old["epsilon"], surrogates=list(PROXIES),
                precision=old["dtype"], attention=old["attention"], tf32=old["tf32"],
                max_batch_size=MAX_BATCH_SIZE,
                initialization_version=old["initialization_version"],
                implementation=str(CORE.relative_to(ROOT)),
                reference_config=str(REFERENCE_CONFIG.relative_to(ROOT)),
                reference_config_sha256=old["source_sha256"],
                reference_version=old["version"], **{method: settings})


def dependencies():
    """Nonstandard numerical code and the actual returned formal configuration."""
    return ([CORE / name for name in _CORE_FILES]
            + [CORE / "PROVENANCE.json", REFERENCE_CONFIG]
            + [ROOT / "zq/zqbench" / name
               for name in ("__init__.py", "algorithms.py", "common.py")])


def _modules():
    # Isolate the portable package from another checkout's absolute
    # ``utlsa_core`` imports without changing sys.path or any archived file.
    if _PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            _PACKAGE, CORE / "__init__.py", submodule_search_locations=[str(CORE)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[_PACKAGE] = package
        spec.loader.exec_module(package)
    return SimpleNamespace(**{name: importlib.import_module(f"{_PACKAGE}.{name}")
                              for name in ("encoder", "backend", "loss_backend", "rge_adapter")})


class _WorkerClock:
    def check(self, reserve):
        # The existing worker charges loading, updates, and complete ACK I/O.
        pass


class LegacyBank:
    """One resident set of the original three fp32/SDPA Whisper proxies."""

    def __init__(self, paths, device):
        modules = _modules()
        self.device = modules.backend.torch.device(device)
        self.names = list(PROXIES)
        self.paths = {name: Path(paths[name]).expanduser().resolve() for name in PROXIES}
        self.models = modules.encoder.load_models(self.names, self.device, model_paths=self.paths)
        if set(self.models) != set(PROXIES):
            raise ValueError("Legacy generation requires exactly base/small/medium")
        self.tokenizers = {name: modules.encoder.tokenizer_for(name, self.paths) for name in PROXIES}
        self._objectives = []
        self.metadata = dict(model_names=self.names.copy(), precision="float32", attention="sdpa",
                             tf32=False, local_files_only=True, device=str(self.device),
                             max_batch_size=MAX_BATCH_SIZE, implementation=str(CORE))

    def objectives(self, method, batch, record):
        modules = _modules()
        backend = modules.loss_backend if method in ("ce_sum", "full_frame") else modules.backend
        pair = batch["records"][0].get("pair_id", batch["records"][0].get("id"))
        tokens = {name: {pair: modules.encoder.build_tokens(self.tokenizers[name], batch["texts"][0])}
                  for name in PROXIES}
        # SharedProxy's unchanged constructor resolves its local feature
        # extractor through encoder.MODELS.  Scope that map to this bank's
        # constructor call, so a second bank cannot redirect an existing one.
        previous = modules.encoder.MODELS
        try:
            modules.encoder.MODELS = self.paths
            objectives = backend.Objectives(self.models, self.device, tokens, record,
                                            _WorkerClock(), minimum_reserve=0.)
        finally:
            modules.encoder.MODELS = previous
        self._objectives.append(objectives)
        objectives.setup(method, batch["targets"], pair)
        return objectives

    def clear_target_cache(self):
        for objectives in self._objectives:
            for proxy in objectives.proxies.values():
                proxy.target = None
                proxy.valid_frames = None
        self._objectives.clear()


def load_bank(paths, device):
    """Ignore other assets in ``paths``; load only the three declared proxies."""
    return LegacyBank(paths, device)


def make_batch(records, root, device):
    from zqbench.algorithms import make_batch as original_make_batch
    if len(records) != MAX_BATCH_SIZE:
        raise ValueError("Frozen legacy methods require exactly one pair per batch (capacity=1)")
    return original_make_batch(records, root, device)


class LegacyAttack:
    """Expose the archived single-pair state through the existing worker API."""

    def __init__(self, method, batch, bank, config):
        from zqbench.common import canonical_sha
        self.method, self.batch, self.bank = method, batch, bank
        self.config = copy.deepcopy(config)
        modules = _modules()
        self.backend = modules.backend
        self.source = batch["sources"].detach()
        self.settings = self.config[method]
        self.counters = dict(proxy_encoder_forwards=0, proxy_text_forwards=0, proxy_backwards=0,
                             proxy_decode_utterances=0, victim_queries=0, gradient_evaluations=0,
                             target_encoder_forwards=0)
        self.last_event = None
        self.signature = canonical_sha(dict(method=method, config=self.config,
            pairs=[row.get("pair_id", row.get("id")) for row in batch["records"]],
            source_samples_sha256=modules.encoder.tensor_sha(self.source),
            target_samples_sha256=modules.encoder.tensor_sha(batch["targets"]),
            lengths=batch["lengths"].cpu().tolist(), target_lengths=batch["target_lengths"].cpu().tolist(),
            target_texts=list(batch["texts"])))
        if method in ("rge", "dgwe"):
            constructor = {"rge": modules.rge_adapter.RGEAdapter,
                           "dgwe": modules.rge_adapter.DGWEAdapter}[method]
            self.adapter = constructor(self.source,
                config=modules.rge_adapter.EnsembleConfig(**self.settings["ensemble_config"]),
                seed=self.settings["seed"], names=PROXIES)
        else:
            # Same per-pair CPU generator, draw shape, and projection as
            # archived engine.cpu_prepare, with pristine Adam moments.
            torch = self.backend.torch
            source_cpu = self.source.cpu()
            generator = torch.Generator(device="cpu").manual_seed(self.settings["seed"])
            raw = torch.empty_like(source_cpu).uniform_(
                -self.config["epsilon"], self.config["epsilon"], generator=generator)
            delta = (source_cpu + raw).clamp(-1, 1) - source_cpu
            self.adapter = modules.loss_backend.LossAdapter(method, self.source, delta,
                dict(epsilon=self.config["epsilon"], surrogates=list(PROXIES),
                     utlsa_step_size=self.settings["learning_rate"], seed=self.settings["seed"]))
        self.objectives = bank.objectives(method, batch, self._record)
        # As in the archived trajectory, target setup precedes restoring the
        # trajectory's process RNG.  RGE/DGWE also retain their own native RNGs.
        self.backend.seed_rng(self.settings["seed"], self.source.device)
        self.initialization_complete = True

    @property
    def steps(self):
        return self.adapter.steps

    def _record(self, event, name, **details):
        if name not in PROXIES:
            raise ValueError("A legacy objective requested an undeclared model")
        if event == "objective_forward_started":
            key = "proxy_text_forwards" if details["arm"] == "decoder_ce" else "proxy_encoder_forwards"
            self.counters[key] += details.get("calls", 1)
        elif event == "objective_backward_started":
            self.counters["proxy_backwards"] += details.get("calls", 1)
            self.counters["gradient_evaluations"] += details.get("calls", 1)
        elif event == "target_encoder_forward_started":
            self.counters["target_encoder_forwards"] += details.get("calls", 1)

    def advance(self):
        try:
            diagnostics = self.adapter.step(
                lambda name, waveform: self.objectives.loss(name, "decoder_ce", waveform))
        except Exception as error:
            cause = error
            while cause.__cause__ is not None:
                cause = cause.__cause__
            gradient_assertion = isinstance(cause, AssertionError) and any(
                frame.name == "update" and frame.filename == str(CORE / "update.py")
                and frame.line and ("gradient" in frame.line or "magnitude" in frame.line)
                for frame in traceback.extract_tb(cause.__traceback__))
            if ((isinstance(cause, (ValueError, FloatingPointError)) and "nonfinite" in str(cause).lower())
                    or gradient_assertion):
                # The VCTK worker uses FloatingPointError for algorithm
                # failures; preserve the archived cause and its diagnostics.
                raise FloatingPointError(f"Legacy {self.method} numerical update failed: {cause}") from error
            raise
        self.last_event = dict(phase=self.method + "_update", outer_complete=True,
                               steps=self.steps, diagnostics=diagnostics, counters=dict(self.counters))
        return copy.deepcopy(self.last_event)

    def waveforms(self):
        return self.adapter.waveform()

    def state_dict(self):
        return self.backend.all_cpu(dict(schema=1, method=self.method, signature=self.signature,
            steps=self.steps, adapter=self.adapter.state_dict(),
            rng=self.backend.rng_state(self.source.device), counters=dict(self.counters),
            last_event=copy.deepcopy(self.last_event)))

    def load_state_dict(self, state):
        if (state["schema"] != 1 or state["method"] != self.method
                or state["signature"] != self.signature or state["steps"] != state["adapter"]["steps"]):
            raise ValueError("Legacy checkpoint method, input, configuration, or update count changed")
        if state["counters"]["victim_queries"] != 0:
            raise ValueError("Legacy generation state contains a victim query")
        self.adapter.load_state_dict(state["adapter"])
        if self.method in ("ce_sum", "full_frame") and any(
                group["lr"] != self.settings["learning_rate"] for group in self.adapter.optimizer.param_groups):
            raise ValueError("Saved legacy optimizer learning rate changed")
        self.counters = dict(state["counters"])
        self.last_event = copy.deepcopy(state["last_event"])
        self.backend.restore_rng(state["rng"], self.source.device)

    def diagnostics(self):
        from zqbench.algorithms import waveform_metrics
        row = self.batch["records"][0]
        return [dict(pair_id=row.get("pair_id", row.get("id")), method=self.method, steps=self.steps,
            **waveform_metrics(self.source[0], self.waveforms()[0], int(self.batch["lengths"][0])),
            counters=dict(self.counters), initialization=self.settings["initialization"],
            max_batch_size=MAX_BATCH_SIZE, candidate_selection="last_complete_update",
            native_diagnostics=copy.deepcopy(self.last_event))]


def make_attack(method, batch, bank, cfg):
    if len(batch["records"]) != MAX_BATCH_SIZE or batch["sources"].shape[0] != MAX_BATCH_SIZE:
        raise ValueError("Frozen legacy methods require exactly one pair per batch (capacity=1)")
    if list(bank.names) != list(PROXIES) or set(bank.models) != set(PROXIES):
        raise ValueError("Legacy generation requires exactly base/small/medium")
    selected = copy.deepcopy(cfg)
    selected.pop("_profile_only", None)
    if selected != configure(method):
        raise ValueError("Legacy method settings differ from the actual LibriSpeech100 round-one configuration")
    return LegacyAttack(method, batch, bank, selected)
