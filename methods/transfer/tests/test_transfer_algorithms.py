"""Weight-free CPU checks of targeted transfer updates and exact restoration."""
from contextlib import contextmanager
import copy
import unittest

import torch
import torch.nn.functional as F

from transferbench.algorithms import make_attack


def config():
    return {"epsilon": 0.05,
            "wwypf": {"seed": 1, "initialization": "zero", "learning_rate": 0.0005,
                       "dropout": 0.1, "regularization_weight": 0.1, "validation_interval": 2},
            "aro": {"seed": 1, "initialization": "zero", "learning_rate": 0.001,
                     "beta": 180, "wavlm_layer": 1, "l2_weight": 0},
            "time_shuffle": {"seed": 1, "initialization": "zero", "segments": 3,
                              "transforms": 3, "transform_weight": 1 / 3, "step_size": 0.001},
            "auxiliary_paths": {"wavlm": "/frozen/local/wavlm"}}


def batch():
    sources = torch.stack([torch.linspace(-0.35, 0.28, 17), torch.linspace(0.3, -0.2, 17)])
    lengths = torch.tensor([11, 17])
    mask = torch.arange(17)[None] < lengths[:, None]
    sources *= mask
    return {"sources": sources, "lengths": lengths, "mask": mask,
            "targets": torch.stack([torch.linspace(0.2, -0.4, 19), torch.linspace(-0.1, 0.3, 19)]),
            "target_lengths": torch.tensor([19, 13]), "texts": ["a", "b"],
            "records": [{"pair_id": "pair_a"}, {"pair_id": "pair_b"}],
            "phoneme_spans": [[[0, 2, "<sil>"], [2, 8, "AH"], [8, 11, "T"]],
                               [[0, 5, "K"], [5, 8, "<sil>"], [8, 17, "AE"]]]}


def one_row(values, index):
    return {key: value[index:index + 1].clone() if torch.is_tensor(value)
            else copy.deepcopy(value[index:index + 1]) for key, value in values.items()}


class FakeWavLM:
    metadata = {"path": "/frozen/local/wavlm", "layer": 1, "alignment": "linear"}

    def prepare_targets(self, waves, lengths):
        return [waves[i, :int(length)].detach().clone() for i, length in enumerate(lengths)]

    def cosine_loss(self, waves, lengths, targets):
        losses = []
        for i, length in enumerate(lengths.tolist()):
            source = torch.stack([waves[i, :length], waves[i, :length].square() + 0.5], dim=-1)
            target = F.interpolate(targets[i][None, None], size=length, mode="linear", align_corners=False)[0, 0]
            target = torch.stack([target, target.square() + 0.5], dim=-1)
            losses.append(1 - F.cosine_similarity(source, target, dim=-1).mean())
        return torch.stack(losses)


class FakeBank:
    names = ["base", "small", "medium"]

    def __init__(self, zero_ce=False):
        self.zero_ce = zero_ce
        self.training = {name: False for name in self.names}
        self.calls, self.dropout_calls = [], []
        self.wavlm = FakeWavLM()

    def text_loss(self, name, waves, lengths, texts):
        self.calls.append((name, self.training[name]))
        weights = torch.linspace(0.2, 1.4, waves.shape[-1], device=waves.device)
        # Fixed sample positions make an incorrect shuffle backward detectable.
        targets = torch.tensor([1.4 if text == "a" else -1.4 for text in texts], device=waves.device)
        mask = torch.arange(waves.shape[-1], device=waves.device)[None] < lengths[:, None]
        scale = {"base": 0.7, "small": 1.3, "medium": 2.1}[name]
        losses = ((waves - targets[:, None]).square() * weights * mask).sum(dim=-1) * scale
        return losses * (0 if self.zero_ce else 1)

    @contextmanager
    def stochastic_dropout(self, names, probability):
        self.dropout_calls.append((tuple(names), probability))
        original = dict(self.training)
        for name in names:
            self.training[name] = True
        try:
            yield
        finally:
            self.training = original

    @contextmanager
    def evaluation(self, names):
        original = dict(self.training)
        for name in names:
            self.training[name] = False
        try:
            yield
        finally:
            self.training = original

    def wavlm_feature_bank(self, path, layer):
        if path != "/frozen/local/wavlm" or layer != 1:
            raise AssertionError("WavLM path/layer changed")
        return self.wavlm


class TransferAlgorithmTests(unittest.TestCase):
    methods = ("wwypf", "aro", "time_shuffle")

    def test_independent_rows_match_single_example_gradients_and_updates(self):
        values = batch()
        for method in self.methods:
            with self.subTest(method=method):
                combined = make_attack(method, values, FakeBank(), config())
                separate = [make_attack(method, one_row(values, i), FakeBank(), config()) for i in range(2)]
                for _ in range(3):
                    event = combined.advance()
                    self.assertTrue(event["outer_complete"])
                    for attack in separate:
                        attack.advance()
                    for i, attack in enumerate(separate):
                        torch.testing.assert_close(combined.deltas[i], attack.deltas[0], rtol=0, atol=0)
                        torch.testing.assert_close(combined.deltas[i].grad, attack.deltas[0].grad, rtol=0, atol=0)
                        torch.testing.assert_close(combined.waveforms()[i], attack.waveforms()[0], rtol=0, atol=0)
                        self.assertEqual(combined.diagnostics()[i]["counters"], attack.diagnostics()[0]["counters"])
                self.assertEqual(float(combined.waveforms()[0, 11:].abs().sum()), 0)
                self.assertTrue(all(row["finite_gradients"] for row in combined.diagnostics()))

    def test_updates_project_both_linf_and_waveform_range_and_leave_padding_zero(self):
        values = batch()
        values["sources"][0, :11] = 0.99
        values["sources"][1] = -0.99
        settings = config()
        settings["wwypf"]["learning_rate"] = 0.4
        settings["aro"]["learning_rate"] = 0.4
        settings["time_shuffle"]["step_size"] = 0.4
        for method in self.methods:
            with self.subTest(method=method):
                attack = make_attack(method, values, FakeBank(), settings)
                for _ in range(4):
                    attack.advance()
                current = attack._current().detach()
                self.assertLessEqual(float((current - values["sources"]).abs().max()), 0.05000002)
                self.assertLessEqual(float(current.abs().max()), 1.0)
                self.assertEqual(float(current[~values["mask"]].abs().sum()), 0)

    def test_checkpoint_restores_optimizer_selection_and_per_sample_shuffle_rng(self):
        for method in self.methods:
            with self.subTest(method=method):
                first = make_attack(method, batch(), FakeBank(), config())
                for _ in range(2):
                    first.advance()
                saved = first.state_dict()
                for _ in range(3):
                    first.advance()
                resumed = make_attack(method, batch(), FakeBank(), config(), state=saved)
                for _ in range(3):
                    resumed.advance()
                torch.testing.assert_close(resumed._current(), first._current(), rtol=0, atol=0)
                torch.testing.assert_close(resumed.waveforms(), first.waveforms(), rtol=0, atol=0)
                self.assertEqual(resumed.diagnostics(), first.diagnostics())
                for actual, expected in zip(resumed.state_dict()["generator_states"], first.state_dict()["generator_states"]):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_wwypf_uses_sign_sum_two_proxies_and_restores_eval(self):
        settings, values, bank = config(), batch(), FakeBank()
        attack = make_attack("wwypf", values, bank, settings)
        event = attack.advance()
        for delta, text in zip(attack.deltas, values["texts"]):
            expected = 0.0005 if text == "a" else -0.0005
            torch.testing.assert_close(delta, torch.full_like(delta, expected), rtol=0, atol=2e-8)
        reference = FakeBank()
        expected_ce = sum(reference.text_loss(name, values["sources"], values["lengths"], values["texts"])
                          for name in ("small", "medium"))
        torch.testing.assert_close(torch.tensor(event["losses"]["target_ce"]), expected_ce)
        self.assertEqual(bank.calls, [("small", True), ("medium", True), ("base", False)])
        self.assertEqual(bank.dropout_calls, [(("small", "medium"), 0.1)])
        self.assertFalse(any(bank.training.values()))
        # waveforms/state/diagnostics are read-only and never add endpoint GPU work.
        before = len(bank.calls)
        attack.waveforms(), attack.state_dict(), attack.diagnostics()
        self.assertEqual(len(bank.calls), before)

    def test_wwypf_selects_each_rows_own_minimum_validation_ce(self):
        bank = FakeBank()
        original = bank.text_loss
        validation = iter(([5.0, 1.0], [2.0, 4.0]))

        def loss(name, waves, lengths, texts):
            return waves.sum(dim=-1) * 0 + torch.tensor(next(validation)) if name == "base" else original(name, waves, lengths, texts)

        bank.text_loss = loss
        attack = make_attack("wwypf", batch(), bank, config())
        attack.advance()
        first_wave = attack.waveforms()
        attack.advance()
        torch.testing.assert_close(attack.waveforms()[0], attack._current()[0])
        torch.testing.assert_close(attack.waveforms()[1], first_wave[1])
        self.assertEqual([row["selected_step"] for row in attack.diagnostics()], [2, 1])

    def test_aro_auxiliary_features_propagate_to_waveform_when_ce_gradient_is_zero(self):
        values = batch()
        attack = make_attack("aro", values, FakeBank(zero_ce=True), config())
        self.assertTrue(all(not target.requires_grad for target in attack.target_features))
        attack.advance()
        self.assertGreater(float((attack.waveforms() - values["sources"]).abs().sum()), 0)
        self.assertTrue(all(float(delta.grad.abs().sum()) > 0 for delta in attack.deltas))
        self.assertEqual(attack.diagnostics()[0]["counters"]["auxiliary_backwards"], 1)

    def test_shuffle_respects_each_phoneme_silence_and_true_length_and_inverse_gradient(self):
        values = batch()
        attack = make_attack("time_shuffle", values, FakeBank(), config())
        orders = attack._shuffle_indices()
        for i, (spans, order) in enumerate(zip(values["phoneme_spans"], orders)):
            self.assertEqual(order.sort().values.tolist(), list(range(17)))
            for start, end, label in spans:
                self.assertEqual(order[start:end].sort().values.tolist(), list(range(start, end)))
                if label == "<sil>":
                    self.assertEqual(order[start:end].tolist(), list(range(start, end)))
            length = int(values["lengths"][i])
            self.assertEqual(order[length:].tolist(), list(range(length, 17)))
        waves = values["sources"].clone().requires_grad_(True)
        weights = torch.arange(1.0, 18)[None].expand_as(waves)
        gradient, = torch.autograd.grad((attack._shuffle(waves, orders) * weights).sum(), waves)
        expected = torch.stack([torch.zeros(17).scatter(0, order, weights[i] * values["mask"][i])
                                for i, order in enumerate(orders)])
        torch.testing.assert_close(gradient, expected, rtol=0, atol=0)

    def test_timeshuffle_gradient_is_original_plus_weighted_three_transform_gradients(self):
        values, settings, bank = batch(), config(), FakeBank()
        attack = make_attack("time_shuffle", values, bank, settings)
        event = attack.advance()
        point = values["sources"].clone().requires_grad_(True)
        objective = sum(bank.text_loss(name, point, values["lengths"], values["texts"]) for name in bank.names) / 3
        for orders in attack.last_indices:
            transformed = attack._shuffle(point, orders)
            objective = objective + sum(bank.text_loss(name, transformed, values["lengths"], values["texts"])
                                        for name in bank.names) / 9
        expected, = torch.autograd.grad(objective.sum(), point)
        for i, length in enumerate(values["lengths"].tolist()):
            torch.testing.assert_close(attack.deltas[i].grad, expected[i, :length], rtol=2e-7, atol=2e-6)
            torch.testing.assert_close(attack.deltas[i], -0.001 * expected[i, :length].sign(), rtol=0, atol=2e-8)
        self.assertEqual(event["counters"]["proxy_text_forwards"], 24)
        self.assertEqual(attack.diagnostics()[0]["counters"]["proxy_text_forwards"], 12)

    def test_phoneme_boundaries_are_required_and_checkpoint_bound(self):
        for invalid in (None, [], [[[0, 10, "AH"]], [[0, 17, "AE"]]],
                        [[[0, 4, "AH"], [5, 11, "T"]], [[0, 17, "AE"]]]):
            values = batch()
            values["phoneme_spans"] = invalid
            with self.assertRaises(ValueError):
                make_attack("time_shuffle", values, FakeBank(), config())
        attack = make_attack("time_shuffle", batch(), FakeBank(), config())
        changed = batch()
        changed["phoneme_spans"][0][1][2] = "CH"
        with self.assertRaises(ValueError):
            make_attack("time_shuffle", changed, FakeBank(), config(), state=attack.state_dict())


if __name__ == "__main__":
    unittest.main()
