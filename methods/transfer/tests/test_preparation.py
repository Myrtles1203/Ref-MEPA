"""CPU-only synthetic CTC and offline preparation checks; no model downloads."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import itertools
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from transferbench.common import ROOT, read_json, sha256, write_json
from transferbench.preparation import (
    AlignmentError, PHONEME_REPO, SILENCE, Wav2Vec2PhonemeAligner,
    _load_alignment_components, alignment_model_identity, alignment_to_sample_spans, ctc_viterbi,
    prepare_inputs, reference_sha256, source_reference, validate_phoneme_spans,
)


def log_probs_for_path(path, vocabulary=4):
    logits = np.full((len(path), vocabulary), -8.0)
    logits[np.arange(len(path)), path] = 8.0
    return logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)


def collapse(path, blank=0):
    return [token for index, token in enumerate(path)
            if token != blank and (index == 0 or path[index - 1] != token)]


class ViterbiTests(unittest.TestCase):
    def test_repeated_phones_require_a_blank_and_remain_distinct(self):
        values = log_probs_for_path([0, 1, 1, 0, 1, 2, 0])
        result = ctc_viterbi(values, [1, 1, 2])
        self.assertEqual(result.token_spans, ((1, 3, 1), (4, 5, 1), (5, 6, 2)))
        self.assertEqual(result.states[3], 2)
        self.assertAlmostEqual(result.log_probability, float(values[np.arange(7), [0, 1, 1, 0, 1, 2, 0]].sum()))

    def test_viterbi_matches_exhaustive_ctc_paths(self):
        # An independent CTC collapse enumerates all 3**5 acoustic paths.
        random = np.random.default_rng(42).normal(size=(5, 3))
        values = random - np.logaddexp.reduce(random, axis=1, keepdims=True)
        for target in ([1, 2], [1, 1], [2], []):
            candidates = [sum(values[t, label] for t, label in enumerate(path))
                          for path in itertools.product(range(3), repeat=5) if collapse(path) == target]
            result = ctc_viterbi(values, target)
            self.assertAlmostEqual(result.log_probability, max(candidates), places=12)
            self.assertEqual([span[2] for span in result.token_spans], target)

    def test_reference_is_forced_even_when_greedy_output_disagrees(self):
        values = log_probs_for_path([2, 2, 2, 2])
        result = ctc_viterbi(values, [1, 1])
        self.assertEqual([span[2] for span in result.token_spans], [1, 1])
        self.assertLess(result.token_spans[0][1], result.token_spans[1][0])

    def test_empty_targets_and_empty_frames(self):
        result = ctc_viterbi(log_probs_for_path([0, 0, 0]), [])
        self.assertEqual(result.token_spans, ())
        self.assertEqual(result.states, (0, 0, 0))
        self.assertEqual(ctc_viterbi(np.empty((0, 3)), []).log_probability, 0.0)
        with self.assertRaises(AlignmentError):
            ctc_viterbi(np.empty((0, 3)), [1])

    def test_impossible_or_invalid_alignments_fail_explicitly(self):
        with self.assertRaises(AlignmentError):
            ctc_viterbi(log_probs_for_path([1, 1]), [1, 1])
        with self.assertRaises(AlignmentError):
            ctc_viterbi(np.array([[0.0, -np.inf], [0.0, -np.inf]]), [1])
        with self.assertRaises(AlignmentError):
            ctc_viterbi(np.array([[-np.inf, 0.0]]), [])
        for values, target in ((np.array([[np.nan, 0]]), [1]), (np.zeros((2, 2)), [0]),
                               (np.zeros((2, 2)), [4]), (np.zeros((2, 2)), [True])):
            with self.assertRaises(ValueError):
                ctc_viterbi(values, target)

    def test_sample_mapping_partitions_source_at_phone_emission_midpoints(self):
        alignment = ctc_viterbi(log_probs_for_path([0, 1, 0, 2, 0]), [1, 2])
        spans = alignment_to_sample_spans(alignment, ["h", "a"], 1700, stride=320, receptive_field=400)
        self.assertEqual(spans, [[0, 839, "h"], [839, 1700, "a"]])
        self.assertEqual(validate_phoneme_spans(spans, 1700), spans)
        with self.assertRaises(ValueError):
            alignment_to_sample_spans(alignment, ["h", "a"], 100, stride=320, receptive_field=400)

    def test_long_ctc_blanks_belong_to_phones_without_invented_silence(self):
        path = [0] * 10 + [1] + [0] * 20 + [2] + [0] * 7
        alignment = ctc_viterbi(log_probs_for_path(path), [1, 2])
        spans = alignment_to_sample_spans(alignment, ["h", "a"], 12600, stride=320, receptive_field=400)
        self.assertEqual(spans, [[0, 6759, "h"], [6759, 12600, "a"]])
        self.assertNotIn(SILENCE, [span[2] for span in spans])
        self.assertEqual(sum(end - start for start, end, _ in spans), 12600)

    def test_repeated_phone_occurrences_remain_separate_in_full_partition(self):
        alignment = ctc_viterbi(log_probs_for_path([0, 1, 0, 0, 0, 1, 0]), [1, 1])
        spans = alignment_to_sample_spans(alignment, ["h", "h"], 15, stride=2, receptive_field=3)
        self.assertEqual(spans, [[0, 7, "h"], [7, 15, "h"]])

    def test_empty_reference_cannot_be_mapped_to_invented_silence(self):
        alignment = ctc_viterbi(log_probs_for_path([0, 0, 0]), [])
        with self.assertRaises(AlignmentError):
            alignment_to_sample_spans(alignment, [], 7, stride=2, receptive_field=3)

    def test_explicit_acoustic_silence_is_still_a_valid_imported_partition(self):
        spans = [[0, 2, SILENCE], [2, 8, "h"], [8, 10, SILENCE]]
        self.assertEqual(validate_phoneme_spans(spans, 10), spans)

    def test_partition_rejects_gaps_overlaps_floats_and_padding(self):
        for spans in ([[0, 3, "h"], [4, 10, "a"]], [[0, 6, "h"], [5, 10, "a"]],
                      [[0, 10.0, "h"]], [[0, 11, "h"]], [[0, 5, "h"]], []):
            with self.assertRaises(ValueError):
                validate_phoneme_spans(spans, 10)

    def test_source_reference_never_uses_target_text(self):
        self.assertEqual(source_reference({"source_text": "source", "target_text": "target"}),
                         ("source", "source_text"))
        self.assertEqual(source_reference({"source_reference": "reference", "source_text": "other"}),
                         ("reference", "source_reference"))
        with self.assertRaises(ValueError):
            source_reference({"target_text": "target"})


class AlignerAPITests(unittest.TestCase):
    def test_component_loading_is_local_credential_free_cpu_and_frozen(self):
        import torch
        from torch import nn

        class PhoneTokenizer:
            pass

        api = ModuleType("transformers")
        api.Wav2Vec2PhonemeCTCTokenizer = PhoneTokenizer
        processor = SimpleNamespace(tokenizer=PhoneTokenizer())
        model = nn.Linear(2, 2, dtype=torch.float64)
        api.AutoProcessor = SimpleNamespace(from_pretrained=Mock(return_value=processor))
        api.Wav2Vec2ForCTC = SimpleNamespace(from_pretrained=Mock(return_value=model))
        with patch.dict("sys.modules", {"transformers": api}), \
                patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA must not initialize")):
            loaded, processed = _load_alignment_components("/explicit/local/model")
        api.AutoProcessor.from_pretrained.assert_called_once_with(
            "/explicit/local/model", local_files_only=True, trust_remote_code=False, token=False)
        api.Wav2Vec2ForCTC.from_pretrained.assert_called_once_with(
            "/explicit/local/model", local_files_only=True, token=False, torch_dtype=torch.float32)
        self.assertIs(loaded, model)
        self.assertIs(processed, processor)
        self.assertFalse(loaded.training)
        self.assertTrue(all(p.device.type == "cpu" and p.dtype == torch.float32 and not p.requires_grad
                            for p in loaded.parameters()))

    def test_cpu_fake_model_uses_phonemized_source_and_full_reference(self):
        import torch
        from torch import nn

        class Tokenizer:
            pad_token_id = 0
            all_special_ids = [0, 3]

            def __call__(self, text, **kwargs):
                self.call = (text, kwargs)
                return {"input_ids": [1, 1, 2]}

            def convert_ids_to_tokens(self, ids):
                return ["h" if token == 1 else "a" for token in ids]

        class Processor:
            tokenizer = Tokenizer()
            feature_extractor = SimpleNamespace(sampling_rate=16000)

            def __call__(self, **kwargs):
                self.call = kwargs
                return {"input_values": torch.as_tensor(kwargs["audio"])[None, :]}

        class Model(nn.Module):
            config = SimpleNamespace(pad_token_id=0, conv_kernel=[3], conv_stride=[2])

            def forward(self, input_values):
                assert input_values.device.type == "cpu" and not torch.is_grad_enabled()
                return SimpleNamespace(logits=torch.tensor(log_probs_for_path([0, 1, 0, 1, 2, 2, 0]))[None])

        processor = Processor()
        prior_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, prior_threads)
        with patch("transferbench.preparation._load_alignment_components", return_value=(Model(), processor)), \
                patch("torch.cuda._lazy_init", side_effect=AssertionError("CUDA must not initialize")):
            aligner = Wav2Vec2PhonemeAligner("/unused/local", threads=1)
            result = aligner.align(np.zeros(15, dtype=np.float32), "CLEAN SOURCE REFERENCE")
        self.assertEqual(processor.tokenizer.call,
                         ("CLEAN SOURCE REFERENCE", {"add_special_tokens": False, "do_phonemize": True}))
        self.assertEqual(result["reference_phoneme_ids"], [1, 1, 2])
        self.assertEqual(result["phoneme_spans"], [[0, 5, "h"], [5, 8, "h"], [8, 15, "a"]])
        self.assertEqual(processor.call["sampling_rate"], 16000)
        self.assertEqual(processor.call["return_tensors"], "pt")
        with self.assertRaises(ValueError):
            Wav2Vec2PhonemeAligner("/unused/local", device="cuda:0")


class FakeAligner:
    def __init__(self, *, fail_text=None, interrupt_text=None):
        self.calls = []
        self.fail_text, self.interrupt_text = fail_text, interrupt_text

    def align(self, waveform, text):
        self.calls.append(text)
        if text == self.interrupt_text:
            raise KeyboardInterrupt("synthetic interruption")
        if text == self.fail_text:
            raise AlignmentError("synthetic unsatisfiable source reference")
        return {"phoneme_spans": [[0, len(waveform), "h"]],
                "alignment_score": -0.25, "alignment_log_probability": -1.75,
                "alignment_frames": 7, "phoneme_count": 1, "reference_phonemes": ["h"],
                "reference_phoneme_ids": [1]}


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model_path = self.root / "phone-model"
        self.model_path.mkdir()
        for name in ("config.json", "vocab.json", "tokenizer_config.json", "preprocessor_config.json"):
            (self.model_path / name).write_text("{}", encoding="utf-8")
        (self.model_path / "pytorch_model.bin").write_bytes(b"synthetic CPU weights, never loaded")
        self.auxiliary = self.root / "auxiliary.json"
        write_json(self.auxiliary, {"schema": 1, "models": {"phoneme": {
            "path": str(self.model_path), "repo_id": PHONEME_REPO, "revision": "a" * 40,
            "files": {p.name: sha256(p) for p in self.model_path.iterdir()}}}})
        self.rows = []
        for pid, reference in (("p1", "SOURCE ONE"), ("p2", "SOURCE TWO"), ("c1", "OLD CALIBRATION")):
            wav = self.root / (pid + ".wav")
            sf.write(wav, np.linspace(-0.1, 0.1, 15, dtype=np.float32), 16000, subtype="FLOAT")
            self.rows.append({"pair_id": pid, "source_path": wav.name, "source_sha256": sha256(wav),
                              "source_reference": reference, "target_text": "DO NOT ALIGN THIS TARGET"})
        self.manifest = self.root / "manifest.json"
        self.calibration = self.root / "calibration.json"
        self.output = self.root / "prepared.json"
        self.write_manifests()
        self.versions = patch("transferbench.preparation._versions", return_value={"transformers": "4.51.3"})
        self.versions.start()
        self.addCleanup(self.versions.stop)

    def write_manifests(self):
        write_json(self.manifest, {"records": self.rows[:2]})
        write_json(self.calibration, {"records": self.rows[2:]})

    def prepare(self, fake=None):
        fake = fake or FakeAligner()
        with patch("transferbench.preparation.Wav2Vec2PhonemeAligner", return_value=fake), redirect_stdout(io.StringIO()):
            return prepare_inputs(self.auxiliary, self.output, manifest=self.manifest,
                                  calibration_manifest=self.calibration), fake

    def test_all_pairs_have_separate_records_and_source_identity(self):
        report, fake = self.prepare()
        self.assertTrue(report["sealed"])
        self.assertEqual(report["status"], "SEALED")
        self.assertEqual(set(report["records"]), {"p1", "p2", "c1"})
        self.assertEqual(fake.calls, [row["source_reference"] for row in self.rows])
        self.assertEqual(report["manifest_sha256"], sha256(self.manifest))
        self.assertEqual(report["calibration_manifest_sha256"], sha256(self.calibration))
        for row in self.rows:
            record = report["records"][row["pair_id"]]
            self.assertEqual(record["source_sha256"], row["source_sha256"])
            self.assertEqual(record["source_samples"], 15)
            self.assertEqual(record["source_reference_sha256"], reference_sha256(row["source_reference"]))
            self.assertEqual(set(record["cpu_time"]), {"wall_seconds", "user_seconds", "system_seconds"})
            validate_phoneme_spans(record["phoneme_spans"], 15)
        self.assertEqual(read_json(self.output), report)

    def test_repeated_source_is_reused_but_every_pair_is_saved(self):
        self.rows[1]["source_reference"] = self.rows[0]["source_reference"]
        self.write_manifests()
        report, fake = self.prepare()
        self.assertTrue(report["sealed"])
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(report["records"]["p2"]["reused_alignment_from"], "p1")

    def test_failure_is_durable_and_resume_retries_only_failed_pairs(self):
        report, _ = self.prepare(FakeAligner(fail_text="SOURCE TWO"))
        self.assertFalse(report["sealed"])
        self.assertEqual(set(report["failures"]), {"p2"})
        self.assertEqual(set(read_json(self.output)["records"]), {"p1", "c1"})
        resumed, fake = self.prepare()
        self.assertTrue(resumed["sealed"])
        self.assertEqual(fake.calls, ["SOURCE TWO"])
        self.assertEqual(resumed["failures"], {})

    def test_interruption_keeps_last_atomic_record_checkpoint(self):
        with self.assertRaises(KeyboardInterrupt):
            self.prepare(FakeAligner(interrupt_text="SOURCE TWO"))
        partial = read_json(self.output)
        self.assertFalse(partial["sealed"])
        self.assertEqual(set(partial["records"]), {"p1"})
        self.assertEqual(partial["requested_pair_ids"], ["p1", "p2", "c1"])
        resumed, fake = self.prepare()
        self.assertTrue(resumed["sealed"])
        self.assertEqual(fake.calls, ["SOURCE TWO", "OLD CALIBRATION"])

    def test_missing_model_is_an_explicit_failure_for_every_requested_pair(self):
        (self.model_path / "vocab.json").unlink()
        report, fake = self.prepare()
        self.assertFalse(report["sealed"])
        self.assertEqual(set(report["failures"]), {"p1", "p2", "c1"})
        self.assertEqual(fake.calls, [])
        self.assertIn("vocab.json", report["failures"]["p1"]["message"])

    def test_source_hash_change_invalidates_resumed_record(self):
        self.prepare()
        sf.write(self.root / "p1.wav", np.zeros(15, dtype=np.float32), 16000, subtype="FLOAT")
        report, fake = self.prepare()
        self.assertFalse(report["sealed"])
        self.assertEqual(set(report["records"]), {"p2", "c1"})
        self.assertEqual(set(report["failures"]), {"p1"})
        self.assertEqual(fake.calls, [])

    def test_changed_frozen_manifest_cannot_mix_with_saved_results(self):
        self.prepare()
        before = self.output.read_bytes()
        self.rows[0]["source_reference"] = "CHANGED SOURCE"
        self.write_manifests()
        with self.assertRaisesRegex(ValueError, "different frozen inputs"):
            self.prepare()
        self.assertEqual(self.output.read_bytes(), before)

    def test_missing_reference_fails_instead_of_using_target(self):
        self.rows[0].pop("source_reference")
        self.write_manifests()
        report, fake = self.prepare()
        self.assertFalse(report["sealed"])
        self.assertEqual(set(report["failures"]), {"p1"})
        self.assertNotIn("DO NOT ALIGN THIS TARGET", fake.calls)

    def test_unregistered_alternative_weights_are_rejected(self):
        (self.model_path / "model.safetensors").write_bytes(b"unregistered alternate weights")
        with self.assertRaisesRegex(ValueError, "no pinned SHA256"):
            alignment_model_identity(self.auxiliary)

    def test_cli_has_nonzero_exit_and_saved_stdout_on_partial_output(self):
        spec = importlib.util.spec_from_file_location("prepare_cli_test", ROOT / "scripts/prepare_inputs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fake = FakeAligner(fail_text="SOURCE TWO")
        with patch("transferbench.preparation.Wav2Vec2PhonemeAligner", return_value=fake), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = module.main(["--auxiliary-config", str(self.auxiliary), "--output", str(self.output),
                                  "--manifest", str(self.manifest), "--calibration-manifest", str(self.calibration)])
        self.assertEqual(result, 1)
        transcript = self.output.with_suffix(".json.stdout.log").read_text(encoding="utf-8")
        self.assertIn('"event": "record_failed"', transcript)
        self.assertIn('"pair_id": "p2"', transcript)
        self.assertFalse(read_json(self.output)["sealed"])


if __name__ == "__main__":
    unittest.main()
