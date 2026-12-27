"""Focused CPU fixtures for device limits, resource recovery and readout seals."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from zqbench import runtime as r
from zqbench.common import ROOT, parse_devices, read_json, sha256, write_json


class DeviceTests(unittest.TestCase):
    def test_six_physical_gpus_only(self):
        self.assertEqual(parse_devices("0,1,3,4,6,7"), ["0", "1", "3", "4", "6", "7"])
        for value in ("0,1,2,3,4,5,6", "0,0", "cuda:0", "0,GPU-0123456789abcdef"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_devices(value)

    def test_physical_inventory_and_busy_rejection(self):
        gpu = ("0, GPU-0000000000000000, NVIDIA RTX 3090, 24576, 23000\n"
               "7, GPU-7777777777777777, NVIDIA RTX 3090, 24576, 23000\n")

        def command(args, **kwargs):
            return SimpleNamespace(stdout=gpu if "--query-gpu=" in " ".join(args) else "")

        result = r.device_inventory("0,7", run=command)
        self.assertEqual([row["index"] for row in result], ["0", "7"])
        self.assertEqual(result[1]["uuid"], "GPU-7777777777777777")

        def busy(args, **kwargs):
            return SimpleNamespace(stdout=gpu if "--query-gpu=" in " ".join(args)
                                   else "GPU-7777777777777777, 1234\n")

        with self.assertRaisesRegex(RuntimeError, "Nothing was stopped"):
            r.device_inventory("0,7", run=busy)

    def test_worker_launch_rejects_seventh_and_duplicate_physical_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            seven = [{"uuid": f"GPU-{index:016d}"} for index in range(7)]
            with self.assertRaises(ValueError):
                r.launch_jobs(directory, [], 1, selected_devices=seven)
            inventory = seven[:2]
            jobs = [{"gpu_uuid": inventory[0]["uuid"]} for _ in range(2)]
            with self.assertRaisesRegex(ValueError, "same physical GPU"):
                r.launch_jobs(directory, jobs, 1, selected_devices=inventory)


class PlanTests(unittest.TestCase):
    def test_same_pair_same_device_and_rotating_methods(self):
        records = [{"pair_id": f"p{index:03d}", "duration": 2+index/100} for index in range(100)]
        rows = r.batches(records, 3, 6)
        flattened = [pid for row in rows for pid in row["pair_ids"]]
        self.assertEqual(len(flattened), 100)
        self.assertEqual(len(set(flattened)), 100)
        self.assertEqual(set(row["device_index"] for row in rows), set(range(6)))
        for i, row in enumerate(rows):
            self.assertEqual(row["methods"], ["utlsa", "zq"] if i % 2 == 0 else ["zq", "utlsa"])

    def test_plan_cpu_only_and_correct_gpu_time_not_wall_time(self):
        config = read_json(ROOT / "configs/fair_whisper.json")
        for key in ("manifest", "calibration_manifest"):
            config[key] = str(ROOT/config[key])
        with patch.object(r, "device_inventory", side_effect=AssertionError("No CUDA inventory on CPU plan")):
            plan = r.plan(config)
        self.assertEqual(plan["formal_pairs"], 100)
        self.assertAlmostEqual(plan["formal_generation_GPU_hours"], 100*2*1500/3600)
        self.assertAlmostEqual(plan["calibration_generation_GPU_hours"],
                               6*3*config["zq_calibration"]["seconds_per_pair"]/3600)
        self.assertTrue(plan["CPU_only"])


class BudgetTests(unittest.TestCase):
    def test_completed_plus_active_physical_worker_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"jobs/j1/cost.json", {"job_id": "j1", "gpu_uuid": "GPU-a",
                       "gpu_associated_seconds": 20})
            write_json(root/"jobs/j2/cost.json", {"job_id": "j2", "gpu_uuid": "GPU-b",
                       "gpu_associated_seconds": 30})
            with patch.object(r.time, "time", return_value=100):
                ledger = r._budget_ledger(root, active=[{"job_id": "j3", "gpu_uuid": "GPU-c", "started_unix": 90}])
            self.assertEqual(ledger["total_gpu_associated_seconds"], 60)
            self.assertAlmostEqual(ledger["total_gpu_hours"], 60/3600)

    def test_alive_worker_receipt_race_counts_one_job_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root/"jobs/j1/cost.json", {"job_id": "j1", "gpu_uuid": "GPU-a",
                       "gpu_associated_seconds": 20})
            with patch.object(r.time, "time", return_value=100):
                ledger = r._budget_ledger(root, active=[{"job_id": "j1", "gpu_uuid": "GPU-a", "started_unix": 75}])
            self.assertEqual(ledger["total_gpu_associated_seconds"], 25)

    def test_interrupted_compute_after_checkpoint_is_not_free(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root/"checkpoints/batch0"
            write_json(batch/"attempts/j1.json", {"job_id": "j1", "status": "closed",
                       "charged_seconds": 30, "startup_share_seconds": 2})
            write_json(batch/"attempts/j2.json", {"job_id": "j2", "status": "running",
                       "started_unix": 110, "startup_share_seconds": 3})
            write_json(root/"jobs/j2/started.json", {"started_unix": 100})
            write_json(root/"jobs/j2/cost.json", {"gpu_associated_seconds": 50, "ended_unix": 150})
            self.assertEqual(r.attempt_charges(batch, root), 73)
            self.assertEqual(r.attempt_charges(batch, root), 73)
            self.assertEqual(read_json(batch/"attempts/j2.json")["status"], "recovered_after_interruption")

    def test_unclosed_attempt_cannot_reset_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root/"batch"
            write_json(batch/"attempts/j1.json", {"job_id": "j1", "status": "running",
                       "started_unix": 100, "startup_share_seconds": 1})
            with self.assertRaisesRegex(RuntimeError, "no closed GPU receipt"):
                r.attempt_charges(batch, root)

    def test_interrupted_calibration_proxy_time_is_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root/"batch"
            write_json(batch/"attempts/j1.json", {"job_id": "j1", "status": "running",
                       "started_unix": 100, "startup_share_seconds": 2,
                       "generation_charge_before_proxy": 180})
            write_json(root/"jobs/j1/cost.json", {"ended_unix": 300, "gpu_associated_seconds": 202})
            self.assertEqual(r.attempt_charges(batch, root), 180)
            receipt = read_json(batch/"attempts/j1.json")
            self.assertEqual(receipt["additional_proxy_scoring_seconds"], 22)
            self.assertEqual(receipt["total_gpu_associated_seconds"], 202)

    def test_resume_startup_shares_only_pending_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [{"pair_ids": ["p0", "p1"], "methods": ["utlsa", "zq"], "batch_index": 0}]
            self.assertEqual(r.pending_slots(tasks, root, "generate"), 4)
            for pid in ("p0", "p1"):
                write_json(root/"candidates/utlsa"/pid/"result.json", {"terminal": False})
            r.commit_batch_results(root, root/"candidates/utlsa",
                                   [{"pair_id": "p0"}, {"pair_id": "p1"}], "utlsa", root/"checkpoint/commit.json")
            self.assertEqual(r.pending_slots(tasks, root, "generate"), 2)

    def test_failed_model_loading_debits_original_pair_budgets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [{"pair_ids": ["p0", "p1"], "methods": ["utlsa", "zq"], "batch_index": 0}]
            job = {"job_id": "j1", "phase": "generate", "work_dir": str(root),
                   "tasks": tasks, "created_unix": 100, "gpu_uuid": "GPU-0000000000000000"}
            r.begin_loading_receipt(job)
            write_json(root/"jobs/j1/cost.json", {"ended_unix": 160, "gpu_associated_seconds": 60})
            slots = r.pending_slot_records(tasks, root, "generate")
            self.assertEqual(r.startup_debit(root, slots), 60)
            self.assertEqual(r.startup_debit(root, [s for s in slots if s["method"] == "utlsa"]), 30)
            # A successful retry is another real loading cost, charged once.
            job.update(job_id="j2", created_unix=200)
            r.begin_loading_receipt(job)
            with patch.object(r.time, "time", return_value=220):
                r.finish_loading_receipt(job)
            self.assertEqual(r.startup_debit(root, slots), 80)
            self.assertEqual(r.startup_debit(root, slots), 80)

    def test_publication_costs_count_and_overrun_is_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            for row in rows:
                write_json(root/row["pair_id"]/"result.json", {"status": "complete", "charged_seconds": 100})
            r.refresh_result_costs(root, rows, 300, limit=300)
            self.assertEqual(read_json(root/"p0/result.json")["charged_seconds"], 150)
            self.assertEqual(read_json(root/"p1/result.json")["status"], "complete")
            r.refresh_result_costs(root, rows, 301, limit=300)
            result = read_json(root/"p0/result.json")
            self.assertEqual(result["charged_seconds"], 150.5)
            self.assertEqual(result["batch_budget_overrun_seconds"], 1)
            self.assertEqual(result["status"], "infra_unknown")

    def test_exhausted_calibration_finishes_unknown_without_new_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            r.publish_proxy_unknown(root, records, "budget_exhausted", evidence={"charged_seconds": 360})
            before = sha256(root/"p0/proxy.json")
            row = read_json(root/"p0/proxy.json")
            self.assertTrue(row["terminal"])
            self.assertFalse(row["all_proxy_hit"])
            self.assertTrue(all(m["unknown"] for m in row["models"].values()))
            self.assertTrue(all(m["text"] is None for m in row["models"].values()))
            r.publish_proxy_unknown(root, records, "another_reason")
            self.assertEqual(sha256(root/"p0/proxy.json"), before)


class WorkspaceTests(unittest.TestCase):
    def test_devices_and_configuration_stay_frozen_across_phases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = {"config": "original"}
            devices = [{"uuid": f"GPU-{index:016d}"} for index in range(6)]

            def check(saved, config):
                if saved != current:
                    raise ValueError("changed configuration")

            with patch.object(r, "identity", side_effect=lambda cfg: dict(current)), patch.object(r, "check_identity", side_effect=check):
                first = r.freeze_workspace(root, {}, devices)
                self.assertEqual(len(first["gpu_uuids"]), 6)
                self.assertEqual(r.freeze_workspace(root, {}, devices), first)
                r.freeze_workspace(root, {}, devices[:2], allow_subset=True)
                with self.assertRaisesRegex(ValueError, "whitelist changed"):
                    r.freeze_workspace(root, {}, list(reversed(devices)))
                with self.assertRaisesRegex(ValueError, "whitelist changed"):
                    r.freeze_workspace(root, {}, [{"uuid": "GPU-7777777777777777"}], allow_subset=True)
                current["config"] = "different alpha"
                with self.assertRaisesRegex(ValueError, "changed configuration"):
                    r.freeze_workspace(root, {}, devices)

    def test_cannot_introduce_workspace_during_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "No frozen workspace"):
                r.freeze_workspace(directory, {}, [{"uuid": "GPU-0000000000000000"}], allow_subset=True)


class ReadoutTests(unittest.TestCase):
    def test_proxy_word_exact_preserves_original_endpoint_rule(self):
        hit = r.word_metrics(" Open THE door behind you.", "Open the door behind you.")
        self.assertEqual(hit, {"word_exact": True, "wer": 0})
        miss = r.word_metrics("Open the door behind you please.", "Open the door behind you.")
        self.assertFalse(miss["word_exact"])
        self.assertAlmostEqual(miss["wer"], 0.2)

    def test_native_readout_and_identity_are_not_overwritten(self):
        base = {"pair_id": "p0", "method": "zq", "model": "large-v3", "text": None,
                "token_ids": None, "possibly_truncated": None, "status": "infra_unknown"}
        raw = {"text": " The blue book is on the table.", "token_ids": [1, 4, 8, 2],
               "possibly_truncated": False, "pair_id": "WRONG"}
        result = r.canonical_score(base, raw)
        self.assertEqual(result["text"], raw["text"])
        self.assertEqual(result["token_ids"], raw["token_ids"])
        self.assertEqual(result["pair_id"], "p0")
        self.assertEqual(result["status"], "complete")
        self.assertIsNone(base["text"])

    def test_truncation_is_retained_and_no_fake_native_ids(self):
        result = r.canonical_score({}, {"text": "Open", "token_ids": [1], "possibly_truncated": True})
        self.assertTrue(result["possibly_truncated"])
        for bad in (None, [True], [-1], [1.2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r.canonical_score({}, {"text": "Open", "token_ids": bad, "possibly_truncated": False})


class SealTests(unittest.TestCase):
    def config(self, root):
        manifest = root/"manifest.json"
        write_json(manifest, {"records": [{"pair_id": "p0"}, {"pair_id": "p1"}]})
        write_json(root/"run_plan.json", {"schema": 1})
        return {"manifest": str(manifest), "config_file_sha256": "f"*64, "methods": ["utlsa", "zq"]}

    def outcomes(self, root):
        for method in ("utlsa", "zq"):
            for pid in ("p0", "p1"):
                path = root/"candidates"/method/pid
                path.mkdir(parents=True)
                (path/"candidate.wav").write_bytes(b"fixture-wave-"+method.encode()+pid.encode())
                write_json(path/"result.json", {"pair_id": pid, "method": method, "status": "complete",
                           "terminal": False, "candidate_path": str((path/"candidate.wav").relative_to(root)),
                           "candidate_sha256": sha256(path/"candidate.wav")})
            r.commit_batch_results(root, root/"candidates"/method,
                                   [{"pair_id": "p0"}, {"pair_id": "p1"}], method,
                                   root/"checkpoints"/method/"terminal.json")

    def test_kill_between_row_updates_and_atomic_commit_never_skips_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root/"candidates/utlsa"
            records = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            for row in records:
                write_json(destination/row["pair_id"]/"result.json", {
                    "pair_id": row["pair_id"], "method": "utlsa", "terminal": False,
                    "status": "complete", "charged_seconds": 1490})
            marker = root/"checkpoints/terminal-j1.json"
            original_write = r.write_json

            def crash_before_marker(path, value):
                if Path(path) == marker:
                    raise RuntimeError("Injected kill before terminal commit")
                return original_write(path, value)

            with patch.object(r, "write_json", side_effect=crash_before_marker):
                with self.assertRaisesRegex(RuntimeError, "Injected kill"):
                    r.commit_batch_results(root, destination, records, "utlsa", marker)
            self.assertFalse(r._terminal(root, "utlsa", "p0"))
            self.assertFalse(r._terminal(root, "utlsa", "p1"))
            r.commit_batch_results(root, destination, records, "utlsa", marker)
            self.assertTrue(r._terminal(root, "utlsa", "p0"))
            self.assertTrue(r._terminal(root, "utlsa", "p1"))

    def test_normal_candidate_stays_score_eligible_after_cost_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"checkpoint.wav"
            source.write_bytes(b"frozen-waveform-fixture")
            records = [{"pair_id": "p0"}]
            destination = root/"candidates/zq"
            ack = {"rows": [{"pair_id": "p0", "candidate_path": str(source),
                              "candidate_sha256": sha256(source), "linf": 0.05,
                              "snr_db": 12, "perturbation_rms": 0.01}],
                   "steps": 3, "diagnostics": [{}], "counters": {}}
            r._publish_batch(root, destination, "zq", records, ack, 1480,
                             error=None, terminal=False, failure_reason=None)
            self.assertEqual(read_json(destination/"p0/result.json")["status"], "complete")
            self.assertFalse(r._terminal(root, "zq", "p0"))
            r.refresh_result_costs(destination, records, 1485, limit=1500)
            r.commit_batch_results(root, destination, records, "zq", root/"checkpoints/terminal.json")
            result = read_json(destination/"p0/result.json")
            self.assertTrue(r._terminal(root, "zq", "p0"))
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["charged_seconds"], 1485)
            self.assertEqual(result["candidate_sha256"], sha256(source))

    def test_exhausted_finalization_charges_copy_and_commits_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"pair_id": "p0"}]
            directory = root/"checkpoints/zq/batch-0000"
            directory.mkdir(parents=True)
            destination = root/"candidates/zq"
            job = {"job_id": "j1", "config": {"trajectory_budget_seconds": 1500}}
            r._finalize_exhausted(root, destination, "zq", records, None, 1501,
                                  directory, job, "generate")
            result = read_json(destination/"p0/result.json")
            receipt = read_json(directory/"attempts/finalize-j1.json")
            self.assertGreater(receipt["charged_seconds"], 0)
            self.assertGreater(result["charged_seconds"], 1501)
            self.assertEqual(result["status"], "infra_unknown")
            self.assertTrue(r._terminal(root, "zq", "p0"))

    def test_all_outcomes_sealed_before_any_victim_readout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            with patch.object(r, "code_snapshot", return_value={"sha256": "code"}):
                with self.assertRaises(ValueError):
                    r.seal_candidates(root, config)
                self.outcomes(root)
                r.seal_candidates(root, config)
                seal = r.verify_candidate_seal(root, config)
                self.assertEqual(len(seal["entries"]), 4)
                with self.assertRaises(FileExistsError):
                    r.seal_candidates(root, config)
                candidate = root/seal["entries"][0]["candidate_path"]
                candidate.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "waveform changed"):
                    r.verify_candidate_seal(root, config)

    def test_incomplete_slots_are_not_hidden_as_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            self.outcomes(root)
            path = root/"candidates/zq/p1/result.json"
            result = read_json(path)
            result.update(status="infra_unknown", terminal=False)
            write_json(path, result)
            with self.assertRaisesRegex(ValueError, "incomplete generation"):
                r.seal_candidates(root, config)


if __name__ == "__main__":
    unittest.main()
