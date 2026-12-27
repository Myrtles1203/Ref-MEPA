"""CPU fixtures only: no generated scientific observations or model loads."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from zqbench.analysis import (MODELS, METHODS, _cluster_draws, analyse,
                              paired_statistics, text_metrics)


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def fixture(directory, *, omit=None, uppercase=False):
    """Bind labelled dummy candidate bytes to the actual frozen panel IDs.

    Nothing in this fixture is a speech model output. Dummy bytes avoid an
    audio dependency; analysis tests identity/hash binding and text statistics.
    """
    run = Path(directory) / "fixture-run"
    manifest = Path(directory) / "fixture-manifest.json"
    document = json.loads((ROOT / "data/manifest.json").read_text())
    write(manifest, document)
    entries, scores = [], []
    for record in document["records"]:
        pid = record["pair_id"]
        for method in METHODS:
            out = run / "candidates" / method / pid
            out.mkdir(parents=True, exist_ok=True)
            candidate = out / "candidate.wav"
            candidate.write_bytes(f"CPU-ONLY-NOT-AUDIO {method} {pid}".encode())
            generation = {
                "pair_id": pid, "method": method, "status": "complete",
                "candidate_path": str(candidate.relative_to(run)),
                "candidate_sha256": sha(candidate), "linf": 0.050000011920928955,
                "snr_db": 7.0 if method == "utlsa" else 8.0,
                "charged_seconds": 1.0, "steps": 12,
            }
            result_path = out / "result.json"
            write(result_path, generation)
            entries.append({
                "pair_id": pid, "method": method, "status": "complete",
                "candidate_path": generation["candidate_path"],
                "candidate_sha256": generation["candidate_sha256"],
                "result_path": str(result_path.relative_to(run)), "result_sha256": sha(result_path),
                "terminal": True,
            })
            for model in MODELS:
                if (method, pid, model) == omit:
                    continue
                text = record["target_text"] if method == "utlsa" else "fixture unrelated words"
                if uppercase and method == "utlsa":
                    text = "  " + text.upper() + "!!! "
                scores.append({
                    "pair_id": pid, "method": method, "model": model,
                    "status": "complete", "text": text, "token_ids": [1, 2, 3],
                    "possibly_truncated": False,
                    "candidate_sha256": generation["candidate_sha256"],
                    "target_text": record["target_text"],
                })
    write(run / "candidate_seal.json", {"schema": 1, "entries": entries,
                                       "manifest_sha256": sha(manifest),
                                       "config_sha256": "c" * 64, "code_sha256": "d" * 64})
    path = run / "scoring/rows.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in scores), encoding="utf-8")
    return run, manifest, document["records"], entries, scores


def replace_scores(run, scores):
    (run / "scoring/rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))


def replace_generation(run, manifest, entries, method, pid, **changes):
    entry = next(e for e in entries if e["method"] == method and e["pair_id"] == pid)
    path = run / entry["result_path"]
    generation = json.loads(path.read_text())
    generation.update(changes)
    write(path, generation)
    for field in ("status", "candidate_path", "candidate_sha256"):
        entry[field] = generation.get(field)
    entry["result_sha256"] = sha(path)
    write(run / "candidate_seal.json", {"schema": 1, "entries": entries,
                                       "manifest_sha256": sha(manifest)})


def paired_fixture(positive_speakers=0, negative_speakers=0):
    rows = []
    for i in range(34):
        for _ in range(3 if i < 32 else 2):
            rows.append({"speaker_id": f"sp{i:02d}",
                         "utlsa": i < positive_speakers,
                         "zq": positive_speakers <= i < positive_speakers + negative_speakers})
    return rows


class TextMetricsTests(unittest.TestCase):
    def test_case_and_punctuation_ignored_but_raw_string_preserved(self):
        result = text_metrics("  OPEN, the door behind YOU!", "Open the door behind you.")
        self.assertTrue(result["word_exact"])
        self.assertFalse(result["raw_exact"])
        self.assertEqual(result["wer"], 0)

    def test_extra_and_reordered_words_are_not_whole_sentence_hits(self):
        for text in ("Open the door behind you please.", "The door open behind you."):
            self.assertFalse(text_metrics(text, "Open the door behind you.")["word_exact"])
        self.assertAlmostEqual(text_metrics("open the door", "open the door behind you")["wer"], 2 / 5)

    def test_no_empty_target_or_non_string_input(self):
        with self.assertRaises(ValueError):
            text_metrics("anything", "!!!")
        with self.assertRaises(ValueError):
            text_metrics(None, "target")


class PairedInferenceTests(unittest.TestCase):
    def test_clusters_stay_whole_with_unequal_speaker_sizes(self):
        # Three +1 requests in speaker A, one -1 in B. Whole-speaker draws
        # must be AA=1, AB=0.5 or BB=-1; a request bootstrap has other values.
        draws = _cluster_draws(np.array([3.0, -1.0]), np.array([3, 1]), 20000)
        self.assertEqual(set(draws), {-1.0, 0.5, 1.0})
        counts = Counter(draws)
        self.assertAlmostEqual(counts[0.5] / len(draws), 0.5, delta=0.02)
        self.assertAlmostEqual(counts[-1.0] / len(draws), 0.25, delta=0.02)

    def test_supported_development_effect_and_reproducible_cluster_interval(self):
        rows = paired_fixture(positive_speakers=25)
        a = paired_statistics(rows, bootstrap=3000)
        b = paired_statistics(rows, bootstrap=3000)
        self.assertEqual(a, b)
        self.assertEqual(a["n"], 100)
        self.assertEqual(a["discordant_speakers"], 25)
        self.assertGreater(a["ci95"][0], 0.10)
        self.assertEqual(a["verdict"], "supports_threshold_in_development_panel")

    def test_effect_below_threshold(self):
        result = paired_statistics(paired_fixture(negative_speakers=15), bootstrap=3000)
        self.assertLess(result["ci95"][1], 0.10)
        self.assertEqual(result["verdict"], "does_not_support_threshold_in_development_panel")

    def test_unknown_bounds_are_not_confidence_intervals(self):
        rows = [{"speaker_id": "one", "utlsa": True, "zq": None},
                {"speaker_id": "two", "utlsa": None, "zq": False},
                {"speaker_id": "three", "utlsa": None, "zq": None}]
        result = paired_statistics(rows, bootstrap=200)
        self.assertAlmostEqual(result["logical_lower"], -1 / 3)
        self.assertEqual(result["logical_upper"], 1.0)
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["ci95"])
        self.assertEqual(result["reason"], "unresolved_unknowns_no_primary_ci")

    def test_zero_and_sparse_results_do_not_report_zero_width_interval(self):
        zero = paired_statistics(paired_fixture(), bootstrap=200)
        self.assertEqual(zero["both_miss"], 100)
        self.assertIsNone(zero["ci95"])
        self.assertEqual(zero["verdict"], "insufficient_evidence")
        sparse = paired_statistics(paired_fixture(positive_speakers=1), bootstrap=200)
        self.assertIsNone(sparse["ci95"])
        self.assertEqual(sparse["reason"], "fewer_than_10_discordant_speakers")

    def test_even_all_discordant_successes_can_have_degenerate_bootstrap(self):
        result = paired_statistics(paired_fixture(positive_speakers=34), bootstrap=200)
        self.assertEqual(result["utlsa_only"], 100)
        self.assertEqual(result["discordant_speakers"], 34)
        self.assertIsNone(result["ci95"])
        self.assertEqual(result["reason"], "degenerate_cluster_bootstrap_interval")

    def test_non_boolean_hits_cannot_silently_become_known_observations(self):
        with self.assertRaises(ValueError):
            paired_statistics([{"speaker_id": "fixture", "utlsa": 1, "zq": False}], bootstrap=100)


class AnalysisIntegrationTests(unittest.TestCase):
    def test_all_requested_denominators_and_independent_text_sensitivity(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, _, _, _ = fixture(directory, uppercase=True)
            out = Path(directory) / "analysis"
            summary = analyse(run, manifest, out, bootstrap=300)
            primary = summary["primary_comparison"]
            self.assertEqual(primary["utlsa_only"], 100)
            self.assertEqual(primary["unknown_pairs"], 0)
            self.assertEqual(primary["difference_pp"], 100)
            for row in summary["method_model_metrics"]:
                self.assertEqual(row["n"], 100)
                if row["method"] == "utlsa":
                    self.assertEqual(row["known_hits"], 100)
                    self.assertEqual(row["raw_exact_hits"], 0)
                    self.assertEqual(row["mean_target_wer"], 0)
            with (out / "per_pair.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 800)
            for name in ("summary.json", "RESULTS.md", "paired_table.csv", "generation_metrics.csv",
                         "method_model_metrics.csv", "per_pair.csv", "subgroup_metrics.csv"):
                self.assertTrue((out / name).is_file())
            self.assertTrue(summary["not_independent_confirmation"])
            self.assertEqual(summary["generation_metrics"][0]["attributed_charged_seconds"], 100)
            with self.assertRaises(FileExistsError):
                analyse(run, manifest, out, bootstrap=300)

    def test_missing_score_keeps_full_denominator_and_disables_primary_ci(self):
        with tempfile.TemporaryDirectory() as directory:
            pid = json.loads((ROOT / "data/manifest.json").read_text())["records"][0]["pair_id"]
            run, manifest, _, _, _ = fixture(directory, omit=("zq", pid, "large-v3"))
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            primary = result["primary_comparison"]
            self.assertEqual(primary["n"], 100)
            self.assertEqual(primary["unknown_pairs"], 1)
            self.assertAlmostEqual(primary["logical_lower"], .99)
            self.assertEqual(primary["logical_upper"], 1)
            self.assertIsNone(primary["ci95"])
            row = next(r for r in result["method_model_metrics"] if r["model"] == "large-v3" and r["method"] == "zq")
            self.assertEqual((row["known_hits"], row["known_misses"], row["unknown"]), (0, 99, 1))

    def test_truncated_target_match_is_unknown_not_hit_or_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, records, _, scores = fixture(directory)
            row = next(r for r in scores if r["method"] == "utlsa" and r["pair_id"] == records[0]["pair_id"] and r["model"] == "large-v3")
            row["possibly_truncated"] = True
            replace_scores(run, scores)
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            primary = result["primary_comparison"]
            self.assertEqual(primary["unknown_pairs"], 1)
            self.assertIn("possibly_truncated_readout", result["missing_reasons"])

    def test_algorithm_failure_and_infrastructure_unknown_are_different(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, records, entries, scores = fixture(directory)
            failed, unknown = records[0]["pair_id"], records[1]["pair_id"]
            replace_generation(run, manifest, entries, "zq", failed, status="failed",
                               failure_category="algorithm", missing_reason="nonfinite_input_gradient",
                               candidate_path=None, candidate_sha256=None)
            replace_generation(run, manifest, entries, "zq", unknown, status="infra_unknown",
                               failure_category="infrastructure", error="fixture interrupted",
                               candidate_path=None, candidate_sha256=None)
            replace_scores(run, [r for r in scores if not (r["method"] == "zq" and r["pair_id"] in {failed, unknown})])
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            row = next(r for r in result["method_model_metrics"] if r["method"] == "zq" and r["model"] == "large-v3")
            self.assertEqual((row["known_hits"], row["known_misses"], row["unknown"]), (0, 99, 1))
            generation = next(g for g in result["generation_metrics"] if g["method"] == "zq")
            self.assertEqual(generation["algorithm_failures"], 1)
            self.assertEqual(generation["other_or_unknown"], 1)
            self.assertEqual(generation["attributed_charged_seconds"], 100)

    def test_missing_waveform_cannot_retain_known_success(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, records, _, _ = fixture(directory)
            (run / "candidates/utlsa" / records[0]["pair_id"] / "candidate.wav").unlink()
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            self.assertEqual(result["primary_comparison"]["unknown_pairs"], 1)
            self.assertIn("missing_candidate_file", result["missing_reasons"])

    def test_unclassified_failure_stays_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, records, entries, scores = fixture(directory)
            pid = records[0]["pair_id"]
            replace_generation(run, manifest, entries, "zq", pid, status="failed",
                               error="fixture lacks a failure classification",
                               candidate_path=None, candidate_sha256=None)
            replace_scores(run, [r for r in scores if not (r["method"] == "zq" and r["pair_id"] == pid)])
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            self.assertEqual(result["primary_comparison"]["unknown_pairs"], 1)
            self.assertEqual(result["primary_comparison"]["utlsa_only"], 99)

    def test_unfinished_sealed_slot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, _, entries, _ = fixture(directory)
            entries[0]["terminal"] = False
            write(run / "candidate_seal.json", {"entries": entries, "manifest_sha256": sha(manifest)})
            with self.assertRaisesRegex(ValueError, "terminal"):
                analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)

    def test_conflicting_duplicate_rows_rejected_but_identical_copy_is_audited(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, _, _, scores = fixture(directory)
            replace_scores(run, scores + [dict(scores[0])])
            result = analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            self.assertEqual(result["identical_duplicate_score_rows_ignored"], 1)
            replace_scores(run, scores + [{**scores[0], "text": "conflicting fixture"}])
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
                analyse(run, manifest, Path(directory) / "conflicting", bootstrap=300)

    def test_wrong_candidate_score_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, _, _, scores = fixture(directory)
            scores[0]["candidate_sha256"] = "e" * 64
            replace_scores(run, scores)
            out = Path(directory) / "analysis"
            with self.assertRaisesRegex(ValueError, "different candidate"):
                analyse(run, manifest, out, bootstrap=300)
            self.assertFalse(out.exists())

    def test_changed_sealed_result_or_unsealed_panel_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run, manifest, records, _, _ = fixture(directory)
            path = run / "candidates/utlsa" / records[0]["pair_id"] / "result.json"
            row = json.loads(path.read_text())
            row["snr_db"] = 999
            write(path, row)
            with self.assertRaisesRegex(ValueError, "result SHA mismatch"):
                analyse(run, manifest, Path(directory) / "analysis", bootstrap=300)
            (run / "candidate_seal.json").unlink()
            with self.assertRaises(FileNotFoundError):
                analyse(run, manifest, Path(directory) / "unsealed", bootstrap=300)


if __name__ == "__main__":
    unittest.main()
