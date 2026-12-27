import copy
import unittest

import torch

from zqbench.algorithms import make_attack, waveform_metrics
from zqbench.common import ROOT, read_json


class ToyBank:
    names = ["base", "small", "medium"]

    def encoder_loss(self, name, waves, targets, target_lengths):
        # Independent convex objective, with different proxy optima.
        index = self.names.index(name)
        desired = targets.mean(dim=-1) + index * 0.01
        return (waves.sum(dim=-1) - desired).square()

    def text_loss(self, name, waves, lengths, texts):
        index = self.names.index(name)
        desired = 0.04 + index * 0.02
        mask = torch.arange(waves.shape[1])[None, :] < lengths[:, None]
        return ((waves - desired).square() * mask).sum(dim=-1) / lengths

    def decode(self, name, waves, lengths):
        return [{"text": "Target words.", "token_ids": [3, 4, 2], "possibly_truncated": False}
                for _ in waves]


def batch(sizes=(7, 4)):
    width = max(sizes)
    sources = torch.zeros(len(sizes), width)
    lengths = torch.tensor(sizes)
    mask = torch.arange(width)[None, :] < lengths[:, None]
    return {"sources": sources, "lengths": lengths, "mask": mask,
            "targets": torch.full((len(sizes), 3), 0.03),
            "target_lengths": torch.tensor([3] * len(sizes)),
            "texts": ["Target words."] * len(sizes),
            "records": [{"pair_id": f"toy-{i}"} for i in range(len(sizes))]}


def singleton(value, index):
    length = int(value["lengths"][index])
    return {"sources": value["sources"][index:index+1, :length],
            "lengths": value["lengths"][index:index+1],
            "mask": value["mask"][index:index+1, :length],
            "targets": value["targets"][index:index+1],
            "target_lengths": value["target_lengths"][index:index+1],
            "texts": [value["texts"][index]], "records": [value["records"][index]]}


def configuration():
    value = read_json(ROOT / "configs/fair_whisper.json")
    value["zq"].update(c1=0.0, c2=0.0, sigma=0.0, proxy_check_interval=100)
    value["_profile_only"] = True
    return value


class AlgorithmTests(unittest.TestCase):
    def test_batched_utlsa_matches_independent_adam_and_padding(self):
        data, config, bank = batch(), configuration(), ToyBank()
        together = make_attack("utlsa", data, bank, config)
        singles = [make_attack("utlsa", singleton(data, i), bank, config) for i in range(2)]
        for _ in range(5):
            together.advance()
            for value in singles:
                value.advance()
        waves = together.waveforms()
        for i, value in enumerate(singles):
            torch.testing.assert_close(waves[i, :int(data["lengths"][i])], value.waveforms()[0], rtol=0, atol=1e-8)
        self.assertEqual(float(waves[1, 4:].abs().max()), 0)

    def test_utlsa_resume_keeps_adam_moments(self):
        config, data, bank = configuration(), batch(), ToyBank()
        original = make_attack("utlsa", data, bank, config)
        for _ in range(3):
            original.advance()
        resumed = make_attack("utlsa", data, bank, config, original.state_dict())
        for _ in range(3):
            original.advance()
            resumed.advance()
        torch.testing.assert_close(original.waveforms(), resumed.waveforms(), rtol=0, atol=0)

    def test_zq_closed_form_sequential_memory(self):
        config, data, bank = configuration(), batch((5,)), ToyBank()
        config["zq"].update(alpha=0.1, eta=0.7)
        attack = make_attack("zq", data, bank, config)
        initial = attack.delta.clone()
        attack.advance()
        order = list(attack.order)
        # Calculate analytic derivatives of the toy quadratic independently.
        history = [initial.clone()]
        for proxy_index in order:
            optimum = 0.04 + proxy_index * 0.02
            gradient = sum(2 * (point - optimum) / 5 for point in history) / len(history)
            candidate = (initial - 0.1 * gradient).clamp(-0.05, 0.05)
            history.append(candidate)
        expected = 0.3 * initial + 0.7 * torch.stack(history[1:]).mean(dim=0)
        while attack.steps < 1:
            attack.advance()
        torch.testing.assert_close(attack.delta, expected, rtol=0, atol=1e-8)
        self.assertEqual(attack.counters["gradient_evaluations"], 6)

    def test_zq_partial_inner_resume_restores_noise_and_history(self):
        config, data, bank = configuration(), batch(), ToyBank()
        config["zq"]["sigma"] = 0.002
        original = make_attack("zq", data, bank, config)
        for _ in range(4):
            original.advance()
        state = original.state_dict()
        resumed = make_attack("zq", data, bank, config, state)
        for _ in range(14):
            original.advance()
            resumed.advance()
        torch.testing.assert_close(original.delta, resumed.delta, rtol=0, atol=0)
        self.assertEqual(original.counters, resumed.counters)
        self.assertEqual(original.order, resumed.order)
        self.assertEqual(original.history_index, resumed.history_index)

    def test_zq_init_is_bounded_records_feasibility_and_does_not_call_victim(self):
        config, data, bank = configuration(), batch(), ToyBank()
        config.pop("_profile_only")
        config["zq"].update(max_init_evaluations=2, placement_count=2)
        attack = make_attack("zq", data, bank, config)
        for _ in range(4):
            attack.advance()
            if attack.initialization_complete:
                break
        self.assertTrue(attack.initialization_complete)
        self.assertTrue(all(attack.init_best_found))
        self.assertTrue(all(value <= 2 for value in attack.init_evaluations))
        self.assertEqual(attack.counters["victim_queries"], 0)

    def test_zq_long_target_is_not_silently_cropped(self):
        config, data, bank = configuration(), batch((2,)), ToyBank()
        config.pop("_profile_only")
        attack = make_attack("zq", data, bank, config)
        attack.advance()
        self.assertTrue(attack.initialization_complete)
        self.assertIn("longer_than_source", attack.init_reason[0])
        self.assertEqual(data["targets"].shape[-1], 3)

    def test_checkpoint_rejects_different_source(self):
        config, data, bank = configuration(), batch(), ToyBank()
        original = make_attack("zq", data, bank, config)
        changed = copy.deepcopy(data)
        changed["sources"][0, 0] = 0.1
        with self.assertRaises(ValueError):
            make_attack("zq", changed, bank, config, original.state_dict())

    def test_checkpoint_rejects_changed_target_audio_text_or_length(self):
        config, data, bank = configuration(), batch(), ToyBank()
        saved = make_attack("zq", data, bank, config).state_dict()
        for change in ("audio", "text", "length"):
            changed = copy.deepcopy(data)
            if change == "audio":
                changed["targets"][0, 0] += 0.01
            elif change == "text":
                changed["texts"][0] = "A different target."
            else:
                changed["target_lengths"][0] -= 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                make_attack("zq", changed, bank, config, saved)

    def test_waveform_metrics_ignore_padding_and_serialize_zero_noise(self):
        source = torch.tensor([1.0, 1.0, 0.0])
        candidate = torch.tensor([0.9, 0.9, 1.0])
        metrics = waveform_metrics(source, candidate, 2)
        self.assertAlmostEqual(metrics["snr_db"], 20.0, places=5)
        self.assertIsNone(waveform_metrics(source, source, 2)["snr_db"])


if __name__ == "__main__":
    unittest.main()
