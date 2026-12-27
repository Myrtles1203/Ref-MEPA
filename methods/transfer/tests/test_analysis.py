"""CPU-only verification with synthetic, temporary outputs, never study results."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from transferbench import analysis


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


class SyntheticPanel:
    """Use the frozen identities, but create independent fake data in a temp dir."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.run = self.root / "run"
        self.manifest = self.root / "manifest.json"
        self.document = json.loads((ROOT / "data/manifest.json").read_text())
        write_json(self.manifest, self.document)
        self.records = self.document["records"]
        self.entries, self.scores = [], []
        for index, record in enumerate(self.records):
            pid = record["pair_id"]
            for method_index, method in enumerate(analysis.METHODS):
                candidate = self.run / "candidates" / method / pid / "candidate.wav"
                candidate.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(candidate), "wb") as stream:
                    stream.setparams((1, 2, 16000, 8, "NONE", "not compressed"))
                    stream.writeframes((index + method_index).to_bytes(2, "little") * 8)
                relative = str(candidate.relative_to(self.run))
                generation = {
                    "pair_id": pid, "method": method, "status": "complete", "terminal": True,
                    "candidate_path": relative, "candidate_sha256": digest(candidate),
                    "linf": 0.04, "perturbation_rms": 0.01, "snr_db": 12.0,
                    "steps": 10, "charged_seconds": 15.0,
                }
                result_path = candidate.with_name("result.json")
                write_json(result_path, generation)
                self.entries.append({**generation, "result_path": str(result_path.relative_to(self.run)),
                                     "result_sha256": digest(result_path)})
                hit = index % 4 in {"wwypf": (0, 1), "aro": (0, 2), "time_shuffle": (0, 1, 2)}[method]
                target = record["target_text"]
                # Token match versus raw match must remain distinct.
                text = (target.lower().rstrip(".") if method == "wwypf" else target) if hit else target + " extra"
                for model in analysis.MODELS:
                    self.scores.append({
                        "pair_id": pid, "method": method, "model": model, "status": "complete",
                        "target_text": target, "text": text, "token_ids": [50258, 7, 50257],
                        "possibly_truncated": False, "candidate_sha256": digest(candidate),
                    })
        self.seal = {"manifest_sha256": digest(self.manifest), "entries": self.entries,
                     "config_sha256": "1" * 64, "code_sha256": "2" * 64}
        write_json(self.run / "candidate_seal.json", self.seal)
        self.write_scores()

    def write_scores(self):
        path = self.run / "scoring/rows.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in self.scores), encoding="utf-8")

    def analyse(self):
        return analysis.analyse(self.run, self.manifest, self.root / "analysis", bootstrap=211)


class TextMetricTests(unittest.TestCase):
    def test_full_ordered_token_sequence_and_raw_sensitivity(self):
        target = "Open the door behind you."
        punctuation = analysis.text_metrics("  OPEN, the door behind you!", target)
        self.assertTrue(punctuation["word_exact"])
        self.assertFalse(punctuation["raw_exact"])
        self.assertEqual(punctuation["wer"], 0)
        extra = analysis.text_metrics(target + " please", target)
        self.assertFalse(extra["word_exact"])
        self.assertEqual(extra["edit_distance"], 1)
        self.assertAlmostEqual(extra["wer"], 1 / 5)
        reordered = analysis.text_metrics("Open behind you the door", target)
        self.assertFalse(reordered["word_exact"])
        self.assertGreater(reordered["wer"], 0)
        self.assertEqual(analysis.text_metrics("a b c", "a")["wer"], 2.0)
        with self.assertRaises(ValueError):
            analysis.text_metrics("anything", "... !")

    def test_unknown_and_truncated_are_not_misses(self):
        pair = {"target_text": "A short target."}
        generation = {"pair_id": "one", "method": "aro", "status": "complete", "candidate_sha256": "a" * 64}
        raw = {"status": "complete", "text": pair["target_text"], "token_ids": [1, 2],
               "possibly_truncated": False, "candidate_sha256": "a" * 64}
        self.assertTrue(analysis._outcome(raw, generation, pair)["hit"])
        for row in (None, {**raw, "possibly_truncated": True}, {**raw, "token_ids": None},
                    {**raw, "status": "infra_unknown"}):
            with self.subTest(row=row):
                outcome = analysis._outcome(row, generation, pair)
                self.assertIsNone(outcome["hit"])
                self.assertEqual(outcome["status"], "infra_unknown")
        known_failure = {**generation, "status": "failed", "failure_category": "algorithm"}
        self.assertFalse(analysis._outcome(None, known_failure, pair)["hit"])


class PairedStatisticsTests(unittest.TestCase):
    def test_all_cells_and_left_right_generalization(self):
        rows = [{"speaker_id": f"s{i}", "wwypf": a, "aro": b, "time_shuffle": not a}
                for i, (a, b) in enumerate([(True, True)] * 3 + [(True, False)] * 6
                                           + [(False, True)] * 5 + [(False, False)] * 4)]
        forward = analysis.paired_statistics(rows, bootstrap=101)
        self.assertEqual([forward[k] for k in ("both_hit", "left_only", "right_only", "both_miss")], [3, 6, 5, 4])
        self.assertEqual(forward["n"], 18)
        self.assertAlmostEqual(forward["difference"], 1 / 18)
        reverse = analysis.paired_statistics(rows, bootstrap=101, left="aro", right="wwypf")
        self.assertAlmostEqual(reverse["difference"], -forward["difference"])
        self.assertEqual(reverse["left_only"], forward["right_only"])
        third = analysis.paired_statistics(rows, bootstrap=101, left="time_shuffle", right="aro")
        self.assertAlmostEqual(third["difference"], sum(int(row["time_shuffle"]) - int(row["aro"]) for row in rows) / 18)

    def test_intervals_resample_whole_unequal_speakers(self):
        rows = []
        groups = defaultdict(list)
        for speaker in range(20):
            for position in range(1 + speaker % 5):
                delta = (speaker + position) % 3 - 1
                row = {"speaker_id": f"s{speaker:02d}", "wwypf": delta > 0, "aro": delta < 0}
                rows.append(row)
                groups[row["speaker_id"]].append(delta)
        repeats = 137
        result = analysis.paired_statistics(rows, bootstrap=repeats)
        self.assertEqual(result["speakers_with_known_pairs"], 20)
        self.assertIsNotNone(result["ci95"])
        keys = sorted(groups)
        rng = np.random.default_rng(analysis.BOOTSTRAP_SEED)
        selected = rng.choice(keys, size=(repeats, len(keys)), replace=True)
        # Flatten every selected speaker's complete paired records. A per-record
        # bootstrap or unweighted mean of speaker rates gives different values.
        draws = []
        for replicate in selected:
            values = [value for speaker in replicate for value in groups[speaker]]
            draws.append(sum(values) / len(values))
        expected = np.quantile(draws, [0.025, 0.975])
        np.testing.assert_array_equal(result["ci95"], expected)

    def test_unknown_bounds_keep_every_request_and_suppress_interval(self):
        rows = [{"speaker_id": str(i), "wwypf": a, "aro": b}
                for i, (a, b) in enumerate([(True, None), (None, False), (None, None), (False, True)])]
        result = analysis.paired_statistics(rows, bootstrap=101)
        self.assertEqual((result["n"], result["known_pairs"], result["unknown_pairs"]), (4, 1, 3))
        self.assertEqual((result["logical_lower"], result["logical_upper"]), (-0.5, 0.5))
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["ci95"])
        self.assertEqual(result["reason"], "unresolved_unknowns_no_primary_ci")

    def test_sparse_or_degenerate_samples_do_not_claim_support(self):
        sparse = [{"speaker_id": str(i), "wwypf": i < 9, "aro": False} for i in range(12)]
        a = analysis.paired_statistics(sparse, bootstrap=101)
        self.assertEqual(a["reason"], "fewer_than_10_discordant_speakers")
        degenerate = [{"speaker_id": str(i), "wwypf": True, "aro": False} for i in range(12)]
        b = analysis.paired_statistics(degenerate, bootstrap=101)
        self.assertEqual(b["reason"], "degenerate_cluster_bootstrap_interval")
        self.assertIsNone(b["ci95"])
        self.assertEqual(b["verdict"], "insufficient_evidence")


class AnalysisIntegrationTests(unittest.TestCase):
    def test_sealed_100_panel_produces_1200_readouts_and_three_primary_comparisons(self):
        with tempfile.TemporaryDirectory() as temporary:
            panel = SyntheticPanel(temporary)
            result = panel.analyse()
            self.assertEqual((result["n_requested_pairs"], result["n_requested_candidates"],
                              result["n_speakers"], result["n_targets"]), (100, 300, 34, 10))
            self.assertTrue(result["not_independent_confirmation"])
            self.assertEqual(len(result["method_model_metrics"]), 12)
            self.assertEqual(len(result["paired_comparisons"]), 12)
            self.assertEqual(len(result["large_v3_comparisons"]), 3)
            for metric in result["method_model_metrics"]:
                self.assertEqual(metric["n"], 100)
                self.assertEqual(metric["known_hits"], 75 if metric["method"] == "time_shuffle" else 50)
                self.assertEqual(metric["unknown"], 0)
                self.assertEqual(metric["raw_exact_hits"], 0 if metric["method"] == "wwypf" else metric["known_hits"])
            primary = result["large_v3_comparisons"][0]
            self.assertEqual([primary[k] for k in ("both_hit", "left_only", "right_only", "both_miss")], [25] * 4)
            self.assertEqual(primary["difference"], 0)
            with (Path(temporary) / "analysis/per_pair.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1200)
            for name in ("summary.json", "RESULTS.md", "method_model_metrics.csv", "paired_table.csv",
                         "generation_metrics.csv", "subgroup_metrics.csv"):
                self.assertTrue((Path(temporary) / "analysis" / name).is_file())
            with self.assertRaises(FileExistsError):
                panel.analyse()

    def test_one_truncated_request_stays_in_100_denominator(self):
        with tempfile.TemporaryDirectory() as temporary:
            panel = SyntheticPanel(temporary)
            selected = next(row for row in panel.scores if row["method"] == "aro" and row["model"] == "large-v3")
            selected["possibly_truncated"] = True
            panel.write_scores()
            result = panel.analyse()
            metric = next(row for row in result["method_model_metrics"] if row["method"] == "aro" and row["model"] == "large-v3")
            self.assertEqual((metric["n"], metric["known_hits"], metric["known_misses"], metric["unknown"]), (100, 49, 50, 1))
            self.assertEqual((metric["rate_lower"], metric["rate_upper"]), (0.49, 0.50))
            affected = [row for row in result["large_v3_comparisons"] if "aro" in (row["left_method"], row["right_method"])]
            self.assertEqual(len(affected), 2)
            self.assertTrue(all(row["n"] == 100 and row["unknown_pairs"] == 1 and row["ci95"] is None for row in affected))

    def test_changed_candidate_or_result_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            panel = SyntheticPanel(temporary)
            candidate = panel.run / panel.entries[0]["candidate_path"]
            original = candidate.read_bytes()
            candidate.write_bytes(original + b"changed")
            with self.assertRaisesRegex(ValueError, "waveform SHA mismatch"):
                panel.analyse()
            candidate.write_bytes(original)
            result_path = panel.run / panel.entries[0]["result_path"]
            result_path.write_text(result_path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "result SHA mismatch"):
                panel.analyse()

    def test_missing_seal_slot_and_conflicting_score_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            panel = SyntheticPanel(temporary)
            write_json(panel.run / "candidate_seal.json", {**panel.seal, "entries": panel.entries[:-1]})
            with self.assertRaisesRegex(ValueError, "all 300"):
                panel.analyse()
            write_json(panel.run / "candidate_seal.json", panel.seal)
            panel.scores.append({**panel.scores[0], "text": "conflicting readout"})
            panel.write_scores()
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                panel.analyse()


if __name__ == "__main__":
    unittest.main()
