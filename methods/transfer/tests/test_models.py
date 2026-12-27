"""CPU-only, weight-free checks of the shared Whisper batch semantics."""

from pathlib import Path
from types import SimpleNamespace
import importlib.util
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from transferbench.models import (
    DECODING, EXPECTED_PREFIX, WhisperBank, WhisperFrontend, WhisperScorer,
    _teacher_tensors, _token_spec,
)


class ToyMel(nn.Module):
    def forward(self, values):
        # Positive differentiable spectra, including deliberately tiny bins to
        # exercise Whisper's dynamic-range clipping independently per row.
        energy = values.square().sum(dim=-1, keepdim=True) + 1e-5
        time = torch.linspace(1e-11, 2, 3001, device=values.device)[None, None, :]
        mel = torch.tensor([1e-10, 1.0, 2.0], device=values.device)[None, :, None]
        return energy[:, :, None] * time * mel


def toy_frontend():
    frontend = WhisperFrontend.__new__(WhisperFrontend)
    nn.Module.__init__(frontend)
    frontend.mel = ToyMel()
    return frontend


class ToyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 4, bias=True)
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor([
                [0.2, 0.1, 0.4], [0.3, -0.5, 0.2], [-0.1, 0.3, 0.4], [0.4, 0.2, -0.2]
            ]))
            self.projection.bias.copy_(torch.tensor([0.1, -0.2, 0.3, 0.4]))
        self.calls = 0

    def forward(self, values):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=self.projection(values[:, :, ::2].transpose(1, 2)))


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.encoder = ToyEncoder()
        self.config = SimpleNamespace(eos_token_id=0)
        self.last_forward = None
        self.last_generation = None

    def forward(self, input_features, decoder_input_ids, decoder_attention_mask,
                use_cache, return_dict):
        self.last_forward = {
            "decoder": decoder_input_ids.detach().clone(),
            "attention": decoder_attention_mask.detach().clone(),
            "use_cache": use_cache,
        }
        value = input_features.mean(dim=(1, 2))[:, None, None]
        coefficients = torch.linspace(-0.7, 0.8, 16)[None, None, :]
        context = decoder_input_ids.float().cumsum(dim=-1)[:, :, None]
        logits = coefficients * (value + context * 0.01)
        return SimpleNamespace(logits=logits)

    def generate(self, features, **kwargs):
        self.last_generation = (features, kwargs)
        return torch.tensor([[1, 2, 3, 4, 5, 0] for _ in range(len(features))], device=features.device)


class ToyTokenizer:
    prefix_tokens = [1, 2, 3, 4]
    eos_token_id = 0
    pad_token_id = 0
    all_special_ids = [0, 1, 2, 3, 4]
    vocab = {"hello": 5, "blue": 6, "book": 7, "warm": 8, "bread": 9}

    def convert_ids_to_tokens(self, ids):
        return EXPECTED_PREFIX if ids == self.prefix_tokens else [str(value) for value in ids]

    def __call__(self, text, add_special_tokens=True):
        ids = [self.vocab[word] for word in text.split()]
        if add_special_tokens:
            ids = self.prefix_tokens + ids + [self.eos_token_id]
        return SimpleNamespace(input_ids=ids)

    def decode(self, ids):
        reverse = {value: key for key, value in self.vocab.items()}
        return " ".join(reverse[value] for value in ids)


class ToyProcessor:
    def __init__(self):
        self.audio = None

    def __call__(self, audio, sampling_rate, return_tensors):
        self.audio = audio
        assert sampling_rate == 16000 and return_tensors == "pt"
        return SimpleNamespace(input_features=torch.zeros(len(audio), 3, 3000))

    def batch_decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return [" hello.\n" for _ in ids]


def components(path, device):
    model = ToyModel().to(device).eval().requires_grad_(False)
    return model, ToyTokenizer(), ToyProcessor(), toy_frontend()


class ModelSemanticsTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.paths = {}
        for name in ("base", "small", "medium", "large-v3"):
            value = Path(self.directory.name) / name
            value.mkdir()
            self.paths[name] = value
        self.patcher = patch("transferbench.models._load_components", side_effect=components)
        self.loader = self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.bank = WhisperBank(self.paths, "cpu")

    def test_generation_loads_exactly_three_proxies_and_rejects_victim(self):
        self.assertEqual(self.bank.names, ["base", "small", "medium"])
        self.assertEqual([call.args[0].name for call in self.loader.call_args_list], self.bank.names)
        with self.assertRaises(ValueError):
            self.bank.decode("large-v3", torch.ones(1, 16), [16])
        for model in self.bank.models.values():
            self.assertFalse(model.training)
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_precision_changes_are_rejected(self):
        with self.assertRaises(ValueError):
            WhisperBank(self.paths, "cpu", precision="float16")
        with self.assertRaises(ValueError):
            self.bank.text_loss("base", torch.ones(1, 16, dtype=torch.float64), [16], ["hello"])

    def test_frontend_batch_is_independent_for_values_and_gradients(self):
        frontend = toy_frontend()
        first = torch.linspace(0.001, 0.002, 41).unsqueeze(0).requires_grad_(True)
        loud = torch.full_like(first, 0.9)
        combined = torch.cat([first.detach(), loud], dim=0).requires_grad_(True)
        alone = frontend(first)
        batched = frontend(combined)
        torch.testing.assert_close(alone[0], batched[0], atol=0, rtol=0)
        grad_alone, = torch.autograd.grad(alone.sum(), first)
        grad_batch, = torch.autograd.grad(batched[0].sum(), combined)
        torch.testing.assert_close(grad_alone[0], grad_batch[0], atol=1e-5, rtol=1e-6)
        self.assertEqual(float(grad_batch[1].abs().max()), 0.0)

    def test_encoder_loss_batch_matches_separate_examples(self):
        waves = torch.stack([torch.linspace(0.02, 0.08, 64), torch.linspace(-0.2, 0.3, 64)]).requires_grad_(True)
        target = torch.stack([torch.linspace(0.1, 0.4, 96), torch.linspace(-0.1, 0.2, 96)])
        lengths = torch.tensor([43, 96])
        batch_loss = self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(batch_loss.shape, (2,))
        grad, = torch.autograd.grad(batch_loss.sum(), waves)
        for i in range(2):
            one = waves[i:i + 1].detach().clone().requires_grad_(True)
            loss = self.bank.encoder_loss("base", one, target[i:i + 1], lengths[i:i + 1])
            one_grad, = torch.autograd.grad(loss.sum(), one)
            torch.testing.assert_close(loss[0], batch_loss[i], atol=2e-4, rtol=1e-5)
            torch.testing.assert_close(one_grad[0], grad[i], atol=2e-3, rtol=2e-4)

    def test_target_cache_uses_content_length_and_tensor_version(self):
        waves = torch.ones(1, 64) * 0.04
        target = torch.ones(1, 80) * 0.1
        lengths = torch.tensor([40])
        encoder = self.bank.models["base"].model.encoder
        first = self.bank.encoder_loss("base", waves, target, lengths)
        calls = encoder.calls
        second = self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(encoder.calls, calls + 1)  # current source only
        torch.testing.assert_close(first, second)
        target[0, 70] = 0.9  # outside true length, same target content
        self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(encoder.calls, calls + 2)
        target[0, 0] = 0.8
        changed = self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(encoder.calls, calls + 4)  # changed target and source
        self.assertFalse(torch.equal(first, changed))
        lengths[0] = 80
        self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(encoder.calls, calls + 6)

    def test_mutating_length_list_does_not_reuse_stale_targets(self):
        waves, target, lengths = torch.ones(1, 64) * 0.1, torch.ones(1, 80) * 0.2, [40]
        self.bank.encoder_loss("base", waves, target, lengths)
        lengths[0] = 80
        self.bank.encoder_loss("base", waves, target, lengths)
        self.assertEqual(len(self.bank._target_cache), 2)

    def test_teacher_prefix_shift_eos_and_variable_length_padding(self):
        tokenizer = ToyTokenizer()
        first, second = _token_spec(tokenizer, "hello"), _token_spec(tokenizer, "blue book")
        decoder, labels, mask = _teacher_tensors(tokenizer, [first, second], torch.device("cpu"))
        self.assertEqual(decoder.tolist(), [[1, 2, 3, 4, 5, 0], [1, 2, 3, 4, 6, 7]])
        self.assertEqual(labels.tolist(), [[-100, -100, -100, 5, 0, -100], [-100, -100, -100, 6, 7, 0]])
        self.assertEqual(mask.tolist(), [[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])

    def test_text_loss_batch_matches_separate_rows_and_zeroes_padding_gradient(self):
        waves = torch.stack([torch.linspace(0.1, 0.2, 64), torch.linspace(-0.3, 0.4, 64)]).requires_grad_(True)
        lengths, texts = torch.tensor([37, 64]), ["hello", "blue book"]
        losses = self.bank.text_loss("small", waves, lengths, texts)
        grad, = torch.autograd.grad(losses.sum(), waves)
        self.assertEqual(losses.shape, (2,))
        self.assertEqual(float(grad[0, 37:].abs().max()), 0.0)
        for i in range(2):
            one = waves[i:i + 1].detach().clone().requires_grad_(True)
            loss = self.bank.text_loss("small", one, lengths[i:i + 1], texts[i:i + 1])
            one_grad, = torch.autograd.grad(loss.sum(), one)
            torch.testing.assert_close(loss[0], losses[i], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(one_grad[0], grad[i], atol=1e-7, rtol=1e-5)

    def test_text_loss_is_per_row_ce_including_eos_not_scaled_or_pooled(self):
        waves, lengths, texts = torch.ones(2, 31) * 0.1, [20, 31], ["hello", "blue book"]
        actual = self.bank.text_loss("medium", waves, lengths, texts)
        masked = waves.clone()
        masked[0, 20:] = 0
        decoder, labels, mask = self.bank._teacher("medium", texts)
        logits = self.bank.models["medium"](
            self.bank.frontends["medium"](masked), decoder, mask, False, True
        ).logits
        expected = torch.stack([
            F.cross_entropy(logits[i][labels[i] != -100], labels[i][labels[i] != -100])
            for i in range(2)
        ])
        torch.testing.assert_close(actual, expected)
        self.assertLess(float(actual.max()), 10.0)  # not the historical CE*1000

    def test_decode_uses_original_processor_and_preserves_raw_text_and_ids(self):
        waves = torch.ones(2, 64)
        rows = self.bank.decode("base", waves, [17, 64])
        self.assertEqual([len(a) for a in self.bank.processors["base"].audio], [17, 64])
        self.assertEqual(rows[0], {"text": " hello.\n", "token_ids": [1, 2, 3, 4, 5, 0], "possibly_truncated": False})
        self.assertEqual(self.bank.models["base"].last_generation[1], DECODING)

    def test_held_out_scorer_has_separate_loading_boundary(self):
        scorer = WhisperScorer(self.paths["large-v3"], "cpu")
        self.assertEqual(self.loader.call_args_list[-1].args[0].name, "large-v3")
        self.assertEqual(scorer.decode(torch.ones(1, 20), [20])[0]["text"], " hello.\n")

    def test_checkpointed_frozen_models_still_propagate_input_gradients(self):
        self.bank.checkpointing = True
        waves = (torch.ones(1, 33) * 0.1).requires_grad_(True)
        loss = self.bank.text_loss("base", waves, [33], ["hello"])
        grad, = torch.autograd.grad(loss.sum(), waves)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)
        target = torch.ones(1, 31) * 0.2
        waves = (torch.ones(1, 33) * 0.1).requires_grad_(True)
        loss = self.bank.encoder_loss("base", waves, target, [31])
        grad, = torch.autograd.grad(loss.sum(), waves)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_invalid_lengths_do_not_become_silently_padded_audio(self):
        for lengths in ([0], [65], [4.5]):
            with self.assertRaises(ValueError):
                self.bank.text_loss("base", torch.ones(1, 64), lengths, ["hello"])

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers not installed")
    def test_random_tiny_whisper_forward_and_input_gradient_without_pretrained_weights(self):
        # A real Transformers Whisper implementation checks the forward API and
        # teacher alignment beyond our mocks.  This model is constructed from
        # a tiny random config on CPU; no pretrained weight/network/GPU access.
        from transformers import WhisperConfig, WhisperForConditionalGeneration
        config = WhisperConfig(
            vocab_size=16, num_mel_bins=3, d_model=8,
            encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=16,
            decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=16,
            max_source_positions=1500, max_target_positions=448,
            pad_token_id=0, bos_token_id=1, eos_token_id=0, decoder_start_token_id=1,
            suppress_tokens=[], begin_suppress_tokens=[],
        )
        def real_components(path, device):
            torch.manual_seed(77)
            model = WhisperForConditionalGeneration(config).to(device).eval().requires_grad_(False)
            return model, ToyTokenizer(), ToyProcessor(), toy_frontend()
        with patch("transferbench.models._load_components", side_effect=real_components):
            bank = WhisperBank(self.paths, "cpu")
        waves = torch.stack([torch.linspace(0.1, 0.2, 64), torch.linspace(-0.3, 0.4, 64)]).requires_grad_(True)
        lengths, texts = [37, 64], ["hello", "blue book"]
        losses = bank.text_loss("base", waves, lengths, texts)
        gradients, = torch.autograd.grad(losses.sum(), waves)
        self.assertEqual(float(gradients[0, 37:].abs().max()), 0.0)
        self.assertGreater(float(gradients.abs().sum()), 0.0)
        for i, length in enumerate(lengths):
            one = waves[i:i + 1, :length].detach()
            decoder, labels, _ = bank._teacher("base", [texts[i]])
            expected = bank.models["base"](
                input_features=bank.frontends["base"](one), decoder_input_ids=decoder,
                labels=labels, use_cache=False, return_dict=True,
            ).loss
            torch.testing.assert_close(losses[i], expected, atol=1e-6, rtol=1e-6)
        target = torch.stack([torch.linspace(0.05, 0.2, 64), torch.linspace(0.1, 0.2, 64)])
        source = waves.detach().clone().requires_grad_(True)
        encoder = bank.encoder_loss("base", source, target, [40, 64])
        gradient, = torch.autograd.grad(encoder.sum(), source)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
