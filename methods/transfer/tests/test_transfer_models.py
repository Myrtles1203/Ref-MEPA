"""CPU-only real tiny Whisper dropout and local fake-WavLM gradient checks."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from transferbench.models import WavLMFeatureBank, WhisperBank
from transferbench.algorithms import make_attack
from test_models import ToyProcessor, ToyTokenizer, components
from test_transfer_algorithms import batch, config as attack_config


class TinyFrontend(nn.Module):
    def forward(self, waves):
        value = F.adaptive_avg_pool1d(waves[:, None], 16)
        return value * torch.tensor([0.3, 0.8, 1.4], device=waves.device)[None, :, None]


class TinyWavLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor([[1.0, 0.2, -0.4], [0.3, 0.9, 0.1], [-0.1, 0.2, 0.7]]))
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.inputs, self.modes = [], []

    def forward(self, values, output_hidden_states, return_dict):
        self.inputs.append(values.detach().clone())
        self.modes.append(self.training)
        assert output_hidden_states and return_dict
        values = values[:, ::2]
        projected = self.projection(torch.stack([values, values.square() + 0.5, values.sin()], dim=-1))
        shallow = torch.tanh(projected + 0.2)
        return SimpleNamespace(hidden_states=(projected, shallow, shallow + 10))


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers not installed")
class TransferModelTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.paths = {}
        for name in ("base", "small", "medium", "wavlm"):
            path = Path(self.directory.name) / name
            path.mkdir()
            self.paths[name] = path

    def tiny_bank(self):
        from transformers import WhisperConfig, WhisperForConditionalGeneration
        config = WhisperConfig(
            vocab_size=16, num_mel_bins=3, d_model=8,
            encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=16,
            decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=16,
            max_source_positions=8, max_target_positions=448,
            pad_token_id=0, bos_token_id=1, eos_token_id=0, decoder_start_token_id=1,
            suppress_tokens=[], begin_suppress_tokens=[],
            dropout=0, attention_dropout=0, activation_dropout=0,
            encoder_layerdrop=0.4, decoder_layerdrop=0.6,
        )
        config._attn_implementation = "sdpa"

        def load(path, device):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(72)
                model = WhisperForConditionalGeneration(copy.deepcopy(config)).to(device).eval().requires_grad_(False)
            return model, ToyTokenizer(), ToyProcessor(), TinyFrontend()

        with patch("transferbench.models._load_components", side_effect=load):
            return WhisperBank(self.paths, "cpu")

    def test_real_whisper_sdpa_receives_nonzero_dropout_and_restores_fields_and_modes(self):
        bank = self.tiny_bank()
        model = bank.models["small"]
        waves = torch.linspace(-0.2, 0.3, 41)[None].requires_grad_(True)
        original_sdpa = F.scaled_dot_product_attention
        probabilities = []

        def attention(*args, **kwargs):
            probabilities.append(kwargs.get("dropout_p", 0))
            return original_sdpa(*args, **kwargs)

        with patch("torch.nn.functional.scaled_dot_product_attention", side_effect=attention):
            with bank.stochastic_dropout(("small", "medium"), 0.1):
                self.assertTrue(model.training)
                self.assertFalse(bank.models["base"].training)
                for submodel in (model.model.encoder, model.model.decoder):
                    self.assertEqual(submodel.dropout, 0.1)
                    self.assertEqual(submodel.layerdrop, 0)
                    self.assertEqual(submodel.layers[0].dropout, 0.1)
                    self.assertEqual(submodel.layers[0].activation_dropout, 0.1)
                    self.assertEqual(submodel.layers[0].self_attn.dropout, 0.1)
                self.assertEqual(model.model.decoder.layers[0].encoder_attn.dropout, 0.1)
                self.assertEqual(model.config.attention_dropout, 0.1)
                self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
                loss = bank.text_loss("small", waves, [41], ["hello"])
                gradient, = torch.autograd.grad(loss.sum(), waves)
            self.assertTrue(probabilities)
            self.assertTrue(all(value == 0.1 for value in probabilities))
            self.assertGreater(float(gradient.abs().sum()), 0)
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            probabilities.clear()
            bank.text_loss("small", waves, [41], ["hello"])
            self.assertTrue(all(value == 0 for value in probabilities))
        self.assertFalse(model.training)
        self.assertEqual(model.model.encoder.dropout, 0)
        self.assertEqual(model.model.decoder.layers[0].self_attn.dropout, 0)
        self.assertEqual(model.config.activation_dropout, 0)
        self.assertEqual(model.model.encoder.layerdrop, 0.4)
        self.assertEqual(model.model.decoder.layerdrop, 0.6)
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with bank.stochastic_dropout(("small",), 0.1):
                raise RuntimeError("deliberate")
        self.assertFalse(model.training)
        self.assertEqual(model.model.encoder.dropout, 0)

    def test_decode_runs_eval_even_inside_dropout_and_restores_surrounding_mode(self):
        bank = self.tiny_bank()
        model = bank.models["small"]
        observed = []

        def generate(features, **kwargs):
            observed.append([module.training for module in model.modules()])
            return torch.tensor([[1, 2, 3, 4, 5, 0]])

        with patch.object(model, "generate", side_effect=generate):
            with bank.stochastic_dropout(("small",), 0.1):
                output = bank.decode("small", torch.ones(1, 41), [29])
                self.assertTrue(model.training)
            bank.decode("small", torch.ones(1, 41), [41])
        self.assertFalse(any(any(modes) for modes in observed))
        self.assertFalse(any(module.training for module in model.modules()))
        self.assertEqual(output[0]["text"], " hello.\n")

    def test_dropout_checkpoint_recomputation_matches_restored_global_rng(self):
        bank = self.tiny_bank()
        bank.checkpointing = True
        waves = torch.linspace(-0.2, 0.3, 41)[None]
        state = torch.get_rng_state().clone()

        def gradient():
            point = waves.clone().requires_grad_(True)
            with bank.stochastic_dropout(("small",), 0.1):
                loss = bank.text_loss("small", point, [41], ["hello"])
                return torch.autograd.grad(loss.sum(), point)[0]

        first = gradient()
        torch.set_rng_state(state)
        second = gradient()
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def stochastic_batch(self):
        values = batch()
        values["texts"] = ["hello", "blue book"]
        return values

    def assert_same_attack(self, first, second):
        torch.testing.assert_close(first._current(), second._current(), rtol=0, atol=0)
        torch.testing.assert_close(first.waveforms(), second.waveforms(), rtol=0, atol=0)
        self.assertEqual(first.last_losses, second.last_losses)
        self.assertEqual(first.diagnostics(), second.diagnostics())
        for actual, expected in zip(first.state_dict()["generator_states"], second.state_dict()["generator_states"]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(first.state_dict()["extra"]["dropout_cpu_generator_state"],
                                   second.state_dict()["extra"]["dropout_cpu_generator_state"], rtol=0, atol=0)

    def test_wwypf_real_dropout_restores_from_checkpoint_independently_of_global_rng(self):
        for checkpointing in (False, True):
            with self.subTest(checkpointing=checkpointing):
                bank = self.tiny_bank()
                bank.checkpointing = checkpointing
                values, settings = self.stochastic_batch(), attack_config()
                first = make_attack("wwypf", values, bank, settings)
                initial = first.state_dict()["extra"]["dropout_cpu_generator_state"]
                global_rng = torch.get_rng_state().clone()
                for _ in range(2):
                    first.advance()
                torch.testing.assert_close(torch.get_rng_state(), global_rng, rtol=0, atol=0)
                saved = first.state_dict()
                self.assertFalse(torch.equal(initial, saved["extra"]["dropout_cpu_generator_state"]))
                expected_events = [first.advance() for _ in range(3)]
                # A resumed worker can have consumed arbitrary global random
                # numbers before model/attack construction or after checkpoint.
                torch.rand(123)
                resumed = make_attack("wwypf", values, bank, settings, state=saved)
                resumed_global_rng = torch.get_rng_state().clone()
                actual_events = [resumed.advance() for _ in range(3)]
                torch.testing.assert_close(torch.get_rng_state(), resumed_global_rng, rtol=0, atol=0)
                self.assertEqual(actual_events, expected_events)
                self.assert_same_attack(first, resumed)
                # The configured seed must control actual masks, not merely
                # an unused generator stored beside a global stochastic path.
                changed_settings = copy.deepcopy(settings)
                changed_settings["wwypf"]["seed"] = 2
                other_seed = make_attack("wwypf", values, bank, changed_settings)
                other_seed.advance()
                fresh = make_attack("wwypf", values, bank, settings)
                fresh.advance()
                self.assertNotEqual(other_seed.last_losses["target_ce"], fresh.last_losses["target_ce"])

    def test_wwypf_batch_rng_freezes_ordered_pair_ids_and_keeps_full_proxy_batches(self):
        for checkpointing in (False, True):
            with self.subTest(checkpointing=checkpointing):
                bank = self.tiny_bank()
                bank.checkpointing = checkpointing
                values, settings = self.stochastic_batch(), attack_config()
                combined = make_attack("wwypf", values, bank, settings)
                same_batch = make_attack("wwypf", values, bank, settings)
                reversed_values = {key: value.flip(0) if torch.is_tensor(value) else list(reversed(value))
                                   for key, value in values.items()}
                reversed_attack = make_attack("wwypf", reversed_values, bank, settings)
                torch.testing.assert_close(combined.dropout_cpu_generator.get_state(),
                                           same_batch.dropout_cpu_generator.get_state(), rtol=0, atol=0)
                self.assertFalse(torch.equal(combined.dropout_cpu_generator.get_state(),
                                             reversed_attack.dropout_cpu_generator.get_state()))
                with patch.object(bank, "text_loss", wraps=bank.text_loss) as text_loss:
                    combined.advance()
                self.assertEqual([call.args[0] for call in text_loss.call_args_list], ["small", "medium", "base"])
                self.assertTrue(all(call.args[1].shape == (2, 17) for call in text_loss.call_args_list))
                same_batch.advance()
                self.assert_same_attack(combined, same_batch)
                self.assertEqual(combined.diagnostics()[0]["stochastic_batch_policy"],
                                 "frozen_batch_masks_can_change_with_batch_grouping")
                self.assertEqual(float(combined._current()[0, 11:].abs().sum()), 0)
                with self.assertRaises(ValueError):
                    reversed_attack.load_state_dict(combined.state_dict())

    def test_wwypf_real_dropout_checkpointing_preserves_streams_and_replayed_gradient(self):
        plain_bank, checkpoint_bank = self.tiny_bank(), self.tiny_bank()
        checkpoint_bank.checkpointing = True
        values, settings = self.stochastic_batch(), attack_config()
        plain = make_attack("wwypf", values, plain_bank, settings)
        checkpointed = make_attack("wwypf", values, checkpoint_bank, settings)
        for _ in range(3):
            plain.advance()
            checkpointed.advance()
            self.assert_same_attack(plain, checkpointed)
            for actual, expected in zip(plain.deltas, checkpointed.deltas):
                torch.testing.assert_close(actual.grad, expected.grad, rtol=0, atol=0)

    def test_wavlm_is_lazy_local_only_cached_and_frozen(self):
        from transformers import Wav2Vec2FeatureExtractor, WavLMModel
        with patch("transferbench.models._load_components", side_effect=components), \
                patch.object(WavLMModel, "from_pretrained", side_effect=lambda *a, **k: TinyWavLM()) as loader, \
                patch.object(Wav2Vec2FeatureExtractor, "from_pretrained",
                             return_value=SimpleNamespace(sampling_rate=16000, do_normalize=True)) as extractor:
            bank = WhisperBank(self.paths, "cpu", auxiliary={"wavlm": self.paths["wavlm"]}, method_settings={})
            loader.assert_not_called()
            feature_bank = bank.wavlm_feature_bank(layer=1)
            self.assertIs(bank.wavlm_feature_bank(self.paths["wavlm"], layer=1), feature_bank)
            self.assertEqual(loader.call_count, 1)
            self.assertTrue(loader.call_args.kwargs["local_files_only"])
            self.assertIs(loader.call_args.kwargs["use_safetensors"], False)
            self.assertIs(loader.call_args.kwargs["token"], False)
            self.assertTrue(extractor.call_args.kwargs["local_files_only"])
            self.assertFalse(feature_bank.model.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in feature_bank.model.parameters()))
            with self.assertRaises(FileNotFoundError):
                bank.wavlm_feature_bank(self.paths["wavlm"] / "missing")
            self.assertEqual(loader.call_count, 1)

    def fake_wavlm_bank(self):
        # Exercise the production differentiable frontend/loss with a tiny model,
        # without constructing, downloading or loading pretrained weights.
        bank = WavLMFeatureBank.__new__(WavLMFeatureBank)
        bank.device, bank.layer, bank.do_normalize = torch.device("cpu"), 1, True
        bank.model = TinyWavLM().eval().requires_grad_(False)
        return bank

    def test_wavlm_true_lengths_normalization_time_alignment_and_input_gradient(self):
        bank = self.fake_wavlm_bank()
        source = torch.stack([torch.linspace(-0.4, 0.1, 17), torch.linspace(0.5, -0.1, 17)]).requires_grad_(True)
        target = torch.stack([torch.linspace(0.1, 0.6, 21), torch.linspace(-0.3, 0.4, 21)])
        source_lengths, target_lengths = torch.tensor([11, 17]), torch.tensor([21, 13])
        targets = bank.prepare_targets(target, target_lengths)
        self.assertEqual([len(value) for value in targets], [11, 7])
        self.assertTrue(all(not value.requires_grad for value in targets))
        losses = bank.cosine_loss(source, source_lengths, targets)
        gradient, = torch.autograd.grad(losses.sum(), source)
        self.assertEqual(tuple(losses.shape), (2,))
        self.assertGreater(float(gradient.abs().sum()), 0)
        self.assertEqual(float(gradient[0, 11:].abs().sum()), 0)
        self.assertFalse(any(bank.model.modes))
        self.assertEqual([value.shape[-1] for value in bank.model.inputs[:4]], [21, 13, 11, 17])
        for normalized in bank.model.inputs:
            torch.testing.assert_close(normalized.mean(), torch.tensor(0.0), rtol=0, atol=5e-7)
            self.assertLess(abs(float(normalized.var(unbiased=False)) - 1), 2e-5)
        for i in range(2):
            one = source[i:i + 1].detach().clone().requires_grad_(True)
            alone = bank.cosine_loss(one, source_lengths[i:i + 1], targets[i:i + 1])
            alone_gradient, = torch.autograd.grad(alone.sum(), one)
            torch.testing.assert_close(alone[0], losses[i], rtol=0, atol=0)
            torch.testing.assert_close(alone_gradient[0], gradient[i], rtol=0, atol=0)
        shallow = bank.features(source, source_lengths)
        aligned = F.interpolate(targets[0].T[None], size=6, mode="linear", align_corners=False)[0].T
        expected = 1 - F.cosine_similarity(shallow[0], aligned, dim=-1).mean()
        torch.testing.assert_close(losses[0], expected)


if __name__ == "__main__":
    unittest.main()
