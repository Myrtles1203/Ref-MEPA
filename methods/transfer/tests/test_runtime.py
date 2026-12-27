"""CPU fixtures for shared-memory scheduling, recovery and offline seals."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from transferbench import runtime as r
from transferbench.common import METHODS, ROOT, parse_devices, read_json, sha256, write_json


def gpu(index, free=23000):
    return {"index": str(index), "uuid": f"GPU-{index:016d}", "name": "shared GPU",
            "total_mib": 24576, "free_mib": free}


def close_task(root, task, phase="generate"):
    records = [{"pair_id": pid} for pid in task["pair_ids"]]
    for method in task["methods"]:
        if phase == "calibrate":
            for record in records:
                write_json(root / "calibration" / method / record["pair_id"] / "proxy.json", {})
            continue
        for record in records:
            write_json(root / "candidates" / method / record["pair_id"] / "result.json",
                       {"terminal": False})
        r.commit_batch_results(root, root / "candidates" / method, records, method,
                               root / "checkpoints" / method / f"batch-{task['batch_index']}.json")


def allocation_plan(devices, pairs=100):
    return {"identity": {}, "devices": devices, "methods": list(METHODS), "batches": [],
            "pending_pair_ids": [f"p{i:03d}" for i in range(pairs)], "seconds_per_pair": 1500}


class DeviceTests(unittest.TestCase):
    def test_all_eight_and_auto_are_allowed(self):
        self.assertEqual(parse_devices("0,1,2,3,4,5,6,7"), [str(i) for i in range(8)])
        self.assertEqual(parse_devices("auto"), ["auto"])
        for invalid in ("0,0", "cuda:0", "0,1,2,3,4,5,6,7,8", "auto,0"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_devices(invalid)

    def test_busy_gpu_is_allowed_without_process_query(self):
        calls = []

        def command(args, **kwargs):
            calls.append(args)
            self.assertIn("--query-gpu=index,uuid,name,memory.total,memory.free", args)
            return SimpleNamespace(stdout="0, GPU-0000000000000000, shared, 24576, 17000\n"
                                          "7, GPU-0000000000000007, shared, 24576, 9000\n")

        rows = r.device_inventory("0,7", run=command)
        self.assertEqual(rows[0]["free_mib"], 17000)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(r.device_inventory("auto", run=command)), 2)

    def test_auto_whitelist_is_physical_and_capped(self):
        output = "".join(f"{i}, GPU-{i:016d}, shared, 24576, 100\n" for i in range(10))
        rows = r.device_inventory("auto", run=lambda *args, **kw: SimpleNamespace(stdout=output))
        self.assertEqual([row["index"] for row in rows], [str(i) for i in range(8)])
        self.assertTrue(all(row["free_mib"] == 100 for row in rows))

    def test_headroom_uses_current_free_memory(self):
        allowance = r.memory_allowance(gpu(0, 10000))
        self.assertEqual(allowance["headroom_mib"], 1024)
        self.assertEqual(allowance["usable_mib"], 8976)
        self.assertAlmostEqual(allowance["per_process_memory_fraction"], 8976/24576)
        self.assertEqual(r.memory_allowance(gpu(0, 20000))["headroom_mib"], 2000)
        self.assertFalse(r._memory_ready(gpu(0, 2000), {"min_free_mib": 6144}))

    def test_worker_limit_and_duplicate_card_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "eight"):
                r.launch_jobs(directory, [], 1, selected_devices=[gpu(i) for i in range(9)])
            with self.assertRaisesRegex(ValueError, "same physical GPU"):
                r.launch_jobs(directory, [{"gpu_uuid": gpu(0)["uuid"]}]*2, 1,
                              selected_devices=[gpu(0), gpu(1)])


class PackingTests(unittest.TestCase):
    def test_per_device_capacity_and_three_method_rotation(self):
        records = [{"pair_id": f"p{i:03d}", "duration": 2+i/100} for i in range(100)]
        rows = r.batches(records, [32, 2, 16])
        self.assertEqual([len(row["pair_ids"]) for row in rows[:3]], [32, 2, 16])
        flat = [pid for row in rows for pid in row["pair_ids"]]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(len(flat), 100)
        for index, row in enumerate(rows):
            methods = list(METHODS)
            rotation = index % len(methods)
            self.assertEqual(row["methods"], methods[rotation:]+methods[:rotation])

    def test_claims_freeze_card_and_independent_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            devices = [gpu(0), gpu(1)]
            write_json(root / "run_plan.json", allocation_plan(devices))
            first = r._claim_task(root, "generate", devices[0]["uuid"], 32)
            second = r._claim_task(root, "generate", devices[1]["uuid"], 2)
            self.assertEqual(len(first["pair_ids"]), 32)
            self.assertEqual(len(second["pair_ids"]), 2)
            self.assertEqual(first["seconds_per_method"], 32*1500)
            self.assertEqual(first["independent_denominator"], 32)
            # A smaller current allowance never splits a previously claimed batch.
            self.assertEqual(r._claim_task(root, "generate", devices[0]["uuid"], 1), first)
            close_task(root, first)
            third = r._claim_task(root, "generate", devices[0]["uuid"], 32)
            self.assertEqual(len(third["pair_ids"]), 32)
            self.assertEqual(third["gpu_uuid"], first["gpu_uuid"])
            self.assertFalse(set(first["pair_ids"]) & set(third["pair_ids"]))

    def test_low_free_card_is_skipped_without_changing_its_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = gpu(0, 2000)
            plan = allocation_plan([device], pairs=2)
            write_json(root / "run_plan.json", plan)
            claimed = r._claim_task(root, "generate", device["uuid"], 2)
            memory = {"devices": [{"gpu_uuid": device["uuid"], "batch_size": 2, "required_mib": 8000}]}
            with patch.object(r, "device_inventory", return_value=[device]), patch.object(r, "launch_jobs") as launch:
                result = r._run_phase({"wait_timeout_seconds": 0}, root, memory, [device], "generate", 1)
            launch.assert_not_called()
            self.assertEqual(result["status"], "waiting_memory")
            self.assertTrue(result["timed_out"])
            self.assertEqual(read_json(root / "run_plan.json")["batches"], [claimed])
            self.assertFalse((root / "jobs").exists())

    def test_ready_cards_get_different_full_batches_and_resident_queues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            devices = [gpu(0), gpu(1)]
            write_json(root / "run_plan.json", allocation_plan(devices, pairs=70))
            profiles = [{"gpu_uuid": dev["uuid"], "batch_size": size, "required_mib": 8000}
                        for dev, size in zip(devices, [32, 2])]
            launches = []

            def launch(work_dir, jobs, cap, **kwargs):
                launches.append(deepcopy(jobs))
                for job in jobs:
                    task = job["tasks"][0]
                    while task:
                        self.assertEqual(task["gpu_uuid"], job["gpu_uuid"])
                        close_task(root, task)
                        task = r._claim_task(root, "generate", job["gpu_uuid"], job["batch_size"])
                return [{"job_id": str(i), "result": {"status": "complete"}} for i in range(len(jobs))]

            with patch.object(r, "device_inventory", return_value=devices), patch.object(r, "launch_jobs", side_effect=launch):
                result = r._run_phase({}, root, {"devices": profiles}, devices, "generate", 1)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(len(launches), 1)
            jobs = launches[0]
            self.assertEqual([len(job["tasks"][0]["pair_ids"]) for job in jobs], [32, 2])
            self.assertEqual(len({job["gpu_uuid"] for job in jobs}), len(jobs))
            self.assertTrue(all(job["dynamic_tasks"] for job in jobs))

    def test_plan_is_cpu_only_and_counts_all_methods(self):
        config = read_json(ROOT / "configs/three_transfer.json")
        for key in ("manifest", "calibration_manifest"):
            config[key] = str(ROOT / config[key])
        with patch.object(r, "device_inventory", side_effect=AssertionError("CPU plan")):
            plan = r.plan(config)
        self.assertEqual(plan["formal_pairs"], 100)
        self.assertAlmostEqual(plan["formal_generation_GPU_hours"], 100*3*1500/3600)
        self.assertAlmostEqual(plan["calibration_generation_GPU_hours"], 6*3*300/3600)
        self.assertTrue(plan["CPU_only"])


class CalibrationTests(unittest.TestCase):
    def prepared_fixture(self, root):
        import wave
        from transferbench.preparation import ALGORITHM, reference_sha256
        source = root / "source.wav"
        with wave.open(str(source), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(b"\0\0"*100)
        rows = [{"pair_id": pid, "source_path": "source.wav", "source_sha256": sha256(source),
                 "source_text": "clean source reference"} for pid in ("original", "old")]
        write_json(root / "manifest.json", rows[:1])
        write_json(root / "calibration.json", rows[1:])
        config = {"manifest": str(root / "manifest.json"), "calibration_manifest": str(root / "calibration.json"),
                  "prepared_inputs": str(root / "prepared.json")}
        document = {"sealed": True, "status": "SEALED", "failures": {}, "algorithm": ALGORITHM,
                    "manifest_sha256": sha256(config["manifest"]),
                    "calibration_manifest_sha256": sha256(config["calibration_manifest"]),
                    "alignment_model_identity": {}, "records": {
                        row["pair_id"]: {"source_sha256": row["source_sha256"], "source_samples": 100,
                            "source_reference_sha256": reference_sha256(row["source_text"]),
                            "source_reference_field": "source_text",
                            "phoneme_spans": [[0, 50, "a"], [50, 100, "<sil>"]]}
                        for row in rows}}
        write_json(config["prepared_inputs"], document)
        return config, document, rows

    def test_no_exact_sentence_threshold_but_finite_updates_and_known_ce_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "old.json"
            records = [{"pair_id": f"p{i}"} for i in range(6)]
            write_json(manifest, records)
            config = {"calibration_manifest": str(manifest), "methods": list(METHODS),
                      "calibration": {"seconds_per_pair": 300}, **{method: {} for method in METHODS}}
            for method in METHODS:
                for row in records:
                    write_json(root / "calibration" / method / row["pair_id"] / "proxy.json", {
                        "all_proxy_hit": False, "target_ce_optimizable": True,
                        "diagnostics": {"finite_gradients": True, "effective_steps": 2},
                        "models": {name: {"word_exact": False, "wer": 1, "unknown": False}
                                   for name in ("base", "small", "medium")}})
            with patch.object(r, "_load_profile", return_value=({}, [gpu(0)])), \
                    patch.object(r, "_phase_plan", return_value={}), \
                    patch.object(r, "_run_phase", return_value={"status": "complete"}), \
                    patch.object(r, "identity", return_value={}):
                summary = r.calibrate(config, root, "auto", 1)
            self.assertTrue(summary["implementation_gate_passed"])
            self.assertFalse(summary["parameter_selection"])
            self.assertTrue(all(row["all_proxy_hits"] == 0 for row in summary["method_results"]))
            self.assertNotIn("selected_zq", summary)
            path = root / "calibration/aro/p0/proxy.json"
            bad = read_json(path)
            bad["target_ce_optimizable"] = False
            bad["diagnostics"]["finite_gradients"] = False
            bad["models"]["base"]["unknown"] = True
            write_json(path, bad)
            (root / "calibration.json").unlink()
            (root / "calibration_plan.json").unlink()
            with patch.object(r, "_load_profile", return_value=({}, [gpu(0)])), \
                    patch.object(r, "_phase_plan", return_value={}), \
                    patch.object(r, "_run_phase", return_value={"status": "complete"}), \
                    patch.object(r, "identity", return_value={}):
                summary = r.calibrate(config, root, "auto", 1)
            self.assertFalse(summary["implementation_gate_passed"])
            with patch.object(r, "_load_profile", return_value=({}, [gpu(0)])), patch.object(r, "check_identity"):
                with self.assertRaisesRegex(ValueError, "implementation gate failed"):
                    r.run_comparison(config, root, "auto", 1)

    def test_prepared_alignment_survives_profile_replication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, document, rows = self.prepared_fixture(root)
            spans = [[0, 50, "a"], [50, 100, "<sil>"]]
            batch = {"records": [{"pair_id": f"memory-{i}", "_prepared_pair_id": "original",
                                   "source_sha256": rows[0]["source_sha256"]} for i in range(32)],
                     "lengths": [100]*32}
            r._prepared_batch(batch, config)
            self.assertEqual(batch["phoneme_spans"], [spans]*32)
            batch["records"][0]["source_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "source identity"):
                r._prepared_batch(batch, config)

    def test_prepared_artifact_rejects_partial_or_different_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, document, _ = self.prepared_fixture(root)
            self.assertEqual(r.verify_prepared_inputs(config)["sha256"], sha256(config["prepared_inputs"]))
            changes = [
                lambda doc: doc.update(sealed=False),
                lambda doc: doc.update(status="INCOMPLETE"),
                lambda doc: doc.update(algorithm="source_reference_ctc_viterbi_v1"),
                lambda doc: doc.update(failures={"original": {"message": "alignment failed"}}),
                lambda doc: doc.update(manifest_sha256="changed"),
                lambda doc: doc["records"].pop("old"),
                lambda doc: doc["records"]["original"].update(source_samples=101),
                lambda doc: doc["records"]["original"].update(source_reference_sha256="wrong"),
                lambda doc: doc["records"]["original"].update(phoneme_spans=[[0, 100, "<sil>"]]),
                lambda doc: doc["records"]["original"].update(phoneme_spans=[[0, 20, "a"], [40, 100, "b"]]),
            ]
            for index, mutate in enumerate(changes):
                altered = deepcopy(document)
                mutate(altered)
                write_json(config["prepared_inputs"], altered)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    r.verify_prepared_inputs(config)

    def test_profile_search_uses_longest_existing_development_shape_through_batch32(self):
        import torch
        from transferbench import algorithms
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "old.json"
            write_json(manifest, [{"pair_id": "short", "duration": 1}, {"pair_id": "long", "duration": 2}])
            write_json(root / "seen/manifest.json", [{"pair_id": "longest", "duration": 3}])
            config = {"calibration_manifest": str(manifest), "manifest": str(root / "seen/manifest.json"),
                      "max_batch_size": 32, "methods": list(METHODS),
                      "profile_steps": 2, "profile_max_seconds": 360}
            job = {"config": config, "gpu_uuid": gpu(0)["uuid"], "device_info": gpu(0),
                   "job_id": "profile1", "work_dir": str(root), "output": str(root / "jobs/profile1"),
                   "identity": {}, "hard_limit_seconds": 500}
            observed = []
            active = {"size": 0}

            def make_batch(records, directory, device):
                active["size"] = len(records)
                self.assertTrue(all(row["_prepared_pair_id"] == "longest" for row in records))
                self.assertEqual(directory, root / "seen")
                self.assertEqual(len({row["pair_id"] for row in records}), len(records))
                return {"lengths": [100]*len(records)}

            def make_attack(method, batch, bank, local):
                observed.append((method, active["size"]))
                if active["size"] > 23:
                    raise torch.cuda.OutOfMemoryError("real forward cannot fit")
                return SimpleNamespace(advance=lambda: None, waveforms=lambda: None)

            bank = SimpleNamespace(decode=lambda *args: None)
            with patch.object(r, "_make_bank", return_value=bank), \
                    patch.object(r, "_prepared_batch", side_effect=lambda batch, config: batch), \
                    patch.object(r, "_checkpoint_batch", return_value={}), \
                    patch.object(algorithms, "make_batch", side_effect=make_batch), \
                    patch.object(algorithms, "make_attack", side_effect=make_attack), \
                    patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "reset_peak_memory_stats"), \
                    patch.object(torch.cuda, "synchronize"), \
                    patch.object(torch.cuda, "max_memory_reserved", side_effect=lambda: (3000+active["size"]*500)*1024**2), \
                    patch.object(r, "_STOP", False):
                result = r._profile_worker(job, time.perf_counter())
            self.assertEqual(result["batch_size"], 23)
            self.assertTrue(result["capacity_search_complete"])
            self.assertTrue(any(size == 32 for _, size in observed))
            self.assertTrue(all((method, 23) in observed for method in METHODS))
            self.assertEqual(set(result["method_timings"]), set(METHODS))

    def test_target_ce_checks_real_finite_input_gradient_on_cpu(self):
        import torch
        bank = SimpleNamespace(names=["base", "small", "medium"],
                               text_loss=lambda name, waves, lengths, texts: (waves-0.5).square().mean(dim=1))
        batch = {"records": [{}, {}], "sources": torch.zeros(2, 100),
                 "mask": torch.ones(2, 100), "lengths": torch.tensor([100, 100]), "texts": ["a", "b"]}
        rows = r._target_ce_preflight(bank, batch, 0.05)
        self.assertTrue(all(row["target_ce_optimizable"] for row in rows))
        self.assertEqual(set(rows[0]["models"]), set(bank.names))
        bank.text_loss = lambda name, waves, lengths, texts: waves.square().mean(dim=1)
        self.assertFalse(any(row["target_ce_optimizable"] for row in r._target_ce_preflight(bank, batch, 0.05)))


class CostTests(unittest.TestCase):
    def test_whole_update_prediction_stops_before_last_fifteen_seconds(self):
        self.assertFalse(r._update_fits({"max_update_seconds": 20, "checkpoint_seconds": 1}, 15, 100))
        self.assertTrue(r._update_fits({"max_update_seconds": 20, "checkpoint_seconds": 1}, 100, 100))

    def generation_near_limit(self, root, *, previous_charge, worker_limit):
        import torch
        from transferbench import algorithms
        records = [{"pair_id": "p0"}]
        manifest = root / "manifest.json"
        write_json(manifest, records)
        config = {"manifest": str(manifest), "trajectory_budget_seconds": 1500,
                  "checkpoint_interval_seconds": 60, "epsilon": 0.05}
        job = {"phase": "generate", "config": config, "work_dir": str(root), "job_id": "j1",
               "gpu_uuid": gpu(0)["uuid"], "device_info": gpu(0),
               "tasks": [{"pair_ids": ["p0"], "methods": ["aro"], "batch_index": 0}],
               "hard_limit_seconds": worker_limit,
               "profile_timing": {"aro": {"max_update_seconds": 20, "checkpoint_seconds": 1}}}
        directory = root / "checkpoints/aro/batch-0000"
        fingerprint = r.canonical_sha({"pairs": ["p0"], "method": "aro", "config": config,
                                      "manifest_sha256": sha256(manifest), "gpu_uuid": job["gpu_uuid"]})
        checkpoint = root / "seed.pt"
        checkpoint.write_bytes(b"fixture-state")
        write_json(directory / "ack-00000.json", {"fingerprint": fingerprint, "eligible": True,
            "checkpoint_path": str(checkpoint), "checkpoint_sha256": sha256(checkpoint), "rows": [],
            "timing": {"max_update_seconds": 20, "checkpoint_seconds": 1}})
        write_json(directory / "attempts/j0.json", {"job_id": "j0", "status": "closed",
                   "charged_seconds": previous_charge})
        clock = [100.0]
        batch = {"records": records, "sources": torch.zeros(1, 100), "lengths": torch.tensor([100])}
        calls = []

        def advance():
            calls.append(True)
            clock[0] += 20
            return {}

        attack = SimpleNamespace(advance=advance, steps=4, counters={},
                                 state_dict=lambda: {}, load_state_dict=lambda state: None,
                                 diagnostics=lambda: [{"finite_gradients": True, "effective_steps": 4}],
                                 waveforms=lambda: batch["sources"]+0.001)
        original_checkpoint = r._checkpoint_batch
        original_publish = r._publish_batch

        def save(*args, **kwargs):
            clock[0] += 1
            return original_checkpoint(*args, **kwargs)

        def publish(*args, **kwargs):
            clock[0] += 0.2
            return original_publish(*args, **kwargs)

        with patch.object(r, "_make_bank", return_value=SimpleNamespace()), \
                patch.object(r, "_prepared_batch", side_effect=lambda batch, cfg: batch), \
                patch.object(algorithms, "make_batch", return_value=batch), \
                patch.object(algorithms, "make_attack", return_value=attack), \
                patch.object(torch, "load", return_value={"fingerprint": fingerprint, "state": {}}), \
                patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "synchronize"), \
                patch.object(r, "_checkpoint_batch", side_effect=save), \
                patch.object(r, "_publish_batch", side_effect=publish), \
                patch.object(r.time, "perf_counter", side_effect=lambda: clock[0]), patch.object(r, "_STOP", False):
            result = r._generation_worker(job, 100)
        return result, calls

    def test_last_slow_update_is_not_started_and_eligible_candidate_stays_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, calls = self.generation_near_limit(root, previous_charge=1485, worker_limit=3600)
            self.assertEqual(calls, [])
            self.assertEqual(result["status"], "complete")
            row = read_json(root / "candidates/aro/p0/result.json")
            self.assertEqual(row["status"], "complete")
            self.assertLess(row["charged_seconds"], 1500)
            self.assertGreater(row["charged_seconds"], 1485)
            self.assertTrue(r._terminal(root, "aro", "p0"))

    def test_worker_limit_pause_does_not_commit_a_partial_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result, calls = self.generation_near_limit(root, previous_charge=0, worker_limit=15)
            self.assertEqual(calls, [])
            self.assertEqual(result["status"], "interrupted_or_failed")
            self.assertFalse(r._terminal(root, "aro", "p0"))

    def test_impossible_free_memory_recovery_reports_full_card_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            device = gpu(0, 24576)
            job = {"work_dir": str(root), "device_info": device, "gpu_uuid": device["uuid"], "job_id": "j1"}
            r._mark_oom(job, "full-free batch OOM")
            requirement = read_json(root / "memory_wait" / f"{device['uuid']}.json")
            self.assertFalse(requirement["can_recover_by_free_memory"])
            self.assertIn("new profile and work directory", requirement["policy"])
            write_json(root / "run_plan.json", allocation_plan([device], pairs=1))
            memory = {"devices": [{"gpu_uuid": device["uuid"], "batch_size": 1, "required_mib": 8000}]}
            with patch.object(r, "device_inventory", return_value=[device]), patch.object(r, "launch_jobs") as launch:
                result = r._run_phase({}, root, memory, [device], "generate", 1)
            launch.assert_not_called()
            self.assertTrue(result["requires_new_profile"])

    def test_active_receipt_race_deduplicates_physical_worker_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "jobs/j1/cost.json", {"job_id": "j1", "gpu_uuid": "GPU-a", "gpu_associated_seconds": 20})
            with patch.object(r.time, "time", return_value=100):
                ledger = r._budget_ledger(root, active=[{"job_id": "j1", "gpu_uuid": "GPU-a", "started_unix": 75}])
            self.assertEqual(ledger["total_gpu_associated_seconds"], 25)

    def test_unacknowledged_replayed_compute_is_not_free(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "checkpoints/batch0"
            write_json(batch / "attempts/j1.json", {"job_id": "j1", "status": "closed", "charged_seconds": 30})
            write_json(batch / "attempts/j2.json", {"job_id": "j2", "status": "running", "started_unix": 110,
                                                   "startup_share_seconds": 3})
            write_json(root / "jobs/j2/cost.json", {"ended_unix": 150, "gpu_associated_seconds": 50})
            self.assertEqual(r.attempt_charges(batch, root), 73)
            self.assertEqual(r.attempt_charges(batch, root), 73)
            self.assertEqual(read_json(batch / "attempts/j2.json")["status"], "recovered_after_interruption")

    def test_failed_model_load_and_retry_debit_original_pending_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [{"pair_ids": ["p0", "p1"], "methods": list(METHODS), "batch_index": 0}]
            job = {"job_id": "j1", "phase": "generate", "work_dir": str(root), "tasks": tasks,
                   "created_unix": 100, "gpu_uuid": gpu(0)["uuid"]}
            r.begin_loading_receipt(job)
            write_json(root / "jobs/j1/cost.json", {"ended_unix": 160, "gpu_associated_seconds": 60})
            slots = r.pending_slot_records(tasks, root, "generate")
            self.assertEqual(len(slots), 6)
            self.assertEqual(r.startup_debit(root, slots), 60)
            self.assertEqual(r.startup_debit(root, [slot for slot in slots if slot["method"] == "aro"]), 20)
            job.update(job_id="j2", created_unix=200)
            r.begin_loading_receipt(job)
            with patch.object(r.time, "time", return_value=220):
                r.finish_loading_receipt(job)
            self.assertEqual(r.startup_debit(root, slots), 80)
            self.assertEqual(r.startup_debit(root, slots), 80)

    def test_unclosed_attempt_has_to_recover_worker_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "attempts/j1.json", {"job_id": "j1", "status": "running",
                                                   "started_unix": 100, "startup_share_seconds": 1})
            with self.assertRaisesRegex(RuntimeError, "no closed GPU receipt"):
                r.attempt_charges(root, root)

    def test_proxy_scoring_cost_does_not_replenish_generation_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "batch"
            write_json(batch / "attempts/j1.json", {"job_id": "j1", "status": "running", "started_unix": 100,
                     "startup_share_seconds": 2, "generation_charge_before_proxy": 180})
            write_json(root / "jobs/j1/cost.json", {"ended_unix": 300, "gpu_associated_seconds": 202})
            self.assertEqual(r.attempt_charges(batch, root), 180)
            self.assertEqual(read_json(batch / "attempts/j1.json")["additional_proxy_scoring_seconds"], 22)

    def test_oom_preserves_ack_and_card_and_charges_each_retry(self):
        import torch
        from transferbench import algorithms
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            manifest = root / "manifest.json"
            write_json(manifest, records)
            config = {"manifest": str(manifest), "trajectory_budget_seconds": 1500,
                      "checkpoint_interval_seconds": 60, "epsilon": 0.05}
            task = {"pair_ids": ["p0", "p1"], "methods": ["aro"], "batch_index": 0}
            job = {"phase": "generate", "config": config, "work_dir": str(root), "job_id": "j1",
                   "gpu_uuid": gpu(0)["uuid"], "device_info": gpu(0), "tasks": [task], "hard_limit_seconds": 3000}
            batch_dir = root / "checkpoints/aro/batch-0000"
            candidate = root / "ack.wav"
            candidate.write_bytes(b"preserved acknowledged candidate")
            ack = {"fingerprint": r.canonical_sha({"pairs": task["pair_ids"], "method": "aro", "config": config,
                        "manifest_sha256": sha256(manifest), "gpu_uuid": job["gpu_uuid"]}),
                   "eligible": True, "steps": 4, "counters": {}, "diagnostics": [{}, {}],
                   "rows": [{"pair_id": pid, "candidate_path": str(candidate), "candidate_sha256": sha256(candidate),
                             "linf": 0.05, "snr_db": 10, "perturbation_rms": 0.01} for pid in task["pair_ids"]]}
            write_json(batch_dir / "ack-00000.json", ack)
            ack_sha = sha256(batch_dir / "ack-00000.json")
            with patch.object(r, "_make_bank", return_value=SimpleNamespace()), \
                    patch.object(r, "_prepared_batch", side_effect=lambda batch, cfg: batch), \
                    patch.object(algorithms, "make_batch", return_value={}), \
                    patch.object(algorithms, "make_attack", side_effect=torch.cuda.OutOfMemoryError("external free fell")), \
                    patch.object(torch.cuda, "empty_cache"), patch.object(r, "_STOP", False):
                result = r._generation_worker(job, time.perf_counter())
                first_cost = r.attempt_charges(batch_dir, root)
                job["job_id"] = "j2"
                r._generation_worker(job, time.perf_counter())
            self.assertEqual(result["status"], "waiting_memory")
            self.assertGreater(first_cost, 0)
            self.assertGreater(r.attempt_charges(batch_dir, root), first_cost)
            self.assertEqual(sha256(batch_dir / "ack-00000.json"), ack_sha)
            self.assertFalse(r._terminal(root, "aro", "p0"))
            saved = read_json(root / "candidates/aro/p0/result.json")
            self.assertEqual(saved["status"], "infra_unknown")
            self.assertEqual(saved["candidate_sha256"], sha256(candidate))
            self.assertAlmostEqual(saved["charged_seconds"], r.attempt_charges(batch_dir, root)/2)
            self.assertEqual(read_json(root / "memory_wait" / f"{gpu(0)['uuid']}.json")["gpu_uuid"], gpu(0)["uuid"])

    def test_publication_overrun_is_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            for record in records:
                write_json(root / record["pair_id"] / "result.json", {"status": "complete"})
            r.refresh_result_costs(root, records, 301, limit=300)
            saved = read_json(root / "p0/result.json")
            self.assertEqual(saved["charged_seconds"], 150.5)
            self.assertEqual(saved["status"], "infra_unknown")


class SealTests(unittest.TestCase):
    def config(self, root):
        manifest = root / "manifest.json"
        write_json(manifest, [{"pair_id": "p0"}, {"pair_id": "p1"}])
        write_json(root / "run_plan.json", {"schema": 2})
        return {"manifest": str(manifest), "config_file_sha256": "f"*64, "methods": list(METHODS)}

    def outcomes(self, root):
        for method in METHODS:
            for pid in ("p0", "p1"):
                directory = root / "candidates" / method / pid
                directory.mkdir(parents=True)
                wave = directory / "candidate.wav"
                wave.write_bytes(b"fixture-"+method.encode()+pid.encode())
                write_json(directory / "result.json", {"pair_id": pid, "method": method, "status": "complete",
                    "terminal": False, "candidate_path": str(wave.relative_to(root)), "candidate_sha256": sha256(wave)})
            r.commit_batch_results(root, root / "candidates" / method, [{"pair_id": "p0"}, {"pair_id": "p1"}],
                                   method, root / "checkpoints" / method / "terminal.json")

    def test_scoring_is_rejected_before_seal_and_before_device_access(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(r, "device_inventory") as inventory:
            with self.assertRaisesRegex(ValueError, "Seal all generation"):
                r.score({}, directory, "auto", 1)
            inventory.assert_not_called()

    def test_every_method_and_pair_sealed_before_readout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.config(root)
            with patch.object(r, "code_snapshot", return_value={"sha256": "code"}):
                with self.assertRaises(ValueError):
                    r.seal_candidates(root, config)
                self.outcomes(root)
                r.seal_candidates(root, config)
                seal = r.verify_candidate_seal(root, config)
                self.assertEqual(len(seal["entries"]), 6)
                with self.assertRaises(FileExistsError):
                    r.seal_candidates(root, config)
                (root / seal["entries"][0]["candidate_path"]).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "waveform changed"):
                    r.verify_candidate_seal(root, config)

    def test_atomic_batch_commit_survives_interrupted_row_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "candidates/aro"
            records = [{"pair_id": "p0"}, {"pair_id": "p1"}]
            for record in records:
                write_json(destination / record["pair_id"] / "result.json", {"terminal": False})
            marker = root / "checkpoints/terminal.json"
            original = r.write_json

            def interrupted(path, value):
                if Path(path) == marker:
                    raise RuntimeError("Interrupted before marker")
                original(path, value)

            with patch.object(r, "write_json", side_effect=interrupted), self.assertRaises(RuntimeError):
                r.commit_batch_results(root, destination, records, "aro", marker)
            self.assertFalse(r._terminal(root, "aro", "p0"))
            self.assertFalse(r._terminal(root, "aro", "p1"))
            r.commit_batch_results(root, destination, records, "aro", marker)
            self.assertTrue(r._terminal(root, "aro", "p0"))
            self.assertTrue(r._terminal(root, "aro", "p1"))

    def test_workspace_allows_eight_but_not_another_uuid(self):
        with tempfile.TemporaryDirectory() as directory:
            devices = [gpu(i) for i in range(8)]
            with patch.object(r, "identity", return_value={"frozen": True}), patch.object(r, "check_identity"):
                first = r.freeze_workspace(directory, {}, devices)
                self.assertEqual(len(first["gpu_uuids"]), 8)
                r.freeze_workspace(directory, {}, devices[:2], allow_subset=True)
                with self.assertRaisesRegex(ValueError, "whitelist changed"):
                    r.freeze_workspace(directory, {}, [gpu(9)], allow_subset=True)

    def test_raw_native_readout_identity_retained(self):
        base = {"pair_id": "p0", "method": "aro", "text": None, "token_ids": None}
        raw = {"text": " Raw ASR Text.", "token_ids": [1, 8, 2], "possibly_truncated": False, "pair_id": "wrong"}
        result = r.canonical_score(base, raw)
        self.assertEqual(result["pair_id"], "p0")
        self.assertEqual(result["text"], raw["text"])
        self.assertEqual(result["token_ids"], raw["token_ids"])
        self.assertIsNone(base["text"])


if __name__ == "__main__":
    unittest.main()
