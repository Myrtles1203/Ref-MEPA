"""Portable shared-GPU execution and accounting for the frozen comparison.

Importing this module is CPU-only. CUDA, torch and model imports occur only in
an explicitly launched worker, after its single-device visibility is checked.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import csv
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import traceback
import uuid

from .common import (METHODS, ROOT, append_jsonl, canonical_sha, code_snapshot, collect_env,
                     parse_devices, read_json, read_manifest, sha256, verify_inputs,
                     verify_models, write_json)

_STOP = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def pair_id(record):
    return record.get("pair_id", record.get("id"))


def word_metrics(text, reference):
    """Small independent proxy-only calibration scorer."""
    import re
    ref = re.findall(r"[a-z0-9]+", reference.lower())
    hyp = re.findall(r"[a-z0-9]+", text.lower())
    if not ref:
        raise ValueError("An empty reference is not eligible")
    previous = list(range(len(hyp) + 1))
    for i, left in enumerate(ref, 1):
        current = [i]
        for j, right in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j-1] + (left != right)))
        previous = current
    return {"word_exact": ref == hyp, "wer": previous[-1] / len(ref)}


def _model_identity(config):
    """The acquisition script verifies weight bytes; workers check this seal."""
    verified = verify_models(config)
    return {"identity": verified["identity"],
            "expected_model_files": verified["expected_model_files"],
            "initial_verification": verified["initial_verification"],
            "worker_check": "metadata_after_full_SHA256_verification"}


def identity(config, *, with_models=True):
    result = {"config_file_sha256": config["config_file_sha256"],
              "manifest_sha256": sha256(config["manifest"]),
              "calibration_manifest_sha256": sha256(config["calibration_manifest"]),
              "code_sha256": code_snapshot()["sha256"],
              "environment": collect_env()}
    prepared = config.get("prepared_inputs")
    if prepared:
        result["prepared_inputs_sha256"] = verify_prepared_inputs(config)["sha256"]
    result["auxiliary_models"] = config.get("auxiliary_identity", {})
    if with_models:
        result["models"] = _model_identity(config)
    return result


def _comparable_identity(value):
    value = deepcopy(value)
    # Single-device visibility is intentionally different in each worker.
    value.get("environment", {}).pop("CUDA_VISIBLE_DEVICES", None)
    return value


def check_identity(saved, config):
    if _comparable_identity(saved) != _comparable_identity(identity(config)):
        raise ValueError("Frozen code, inputs, configuration, models or Python environment changed")


def device_inventory(devices, *, require_idle=False, run=subprocess.run):
    """Resolve a physical whitelist, including occupied GPUs, without CUDA.

    Occupancy is normal on shared servers. Only free memory determines whether
    a worker can launch; no external process is inspected or stopped.
    ``require_idle`` is retained for callers of the original CPU-only API.
    """
    requested = parse_devices(devices)
    output = run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
                  "--format=csv,noheader,nounits"], check=True, capture_output=True,
                 text=True).stdout
    all_devices = []
    for row in csv.reader(output.splitlines()):
        if len(row) != 5:
            raise ValueError("Unexpected nvidia-smi inventory format")
        index, gpu_uuid, name, total, free = [item.strip() for item in row]
        all_devices.append({"index": index, "uuid": gpu_uuid, "name": name,
                            "total_mib": float(total), "free_mib": float(free)})
    if requested == ["auto"]:
        requested = [row["uuid"] for row in all_devices[:8]]
    selected = []
    for item in requested:
        matches = [row for row in all_devices if item in (row["index"], row["uuid"])]
        if len(matches) != 1:
            raise ValueError(f"Selected physical GPU does not exist: {item}")
        selected.append(matches[0])
    if len({row["uuid"] for row in selected}) != len(selected):
        raise ValueError("Two requested device selectors alias one physical GPU")
    if not 1 <= len(selected) <= 8:
        raise ValueError("Require one to eight distinct physical GPUs")
    return selected


def memory_allowance(device):
    """Leave 1 GiB or ten percent of *currently free* memory for neighbours."""
    free = max(0.0, float(device["free_mib"]))
    headroom = max(1024.0, free * 0.10)
    usable = max(0.0, free-headroom)
    return {"free_mib": free, "headroom_mib": headroom, "usable_mib": usable,
            "per_process_memory_fraction": min(1.0, usable / float(device["total_mib"]))}


def _required_memory(config, profile=None):
    return float((profile or {}).get("required_mib", config.get("min_free_mib", 6144)))


def _memory_ready(device, config, profile=None, *, root=None):
    required = _required_memory(config, profile)
    if root is not None:
        path = Path(root) / "memory_wait" / f"{device['uuid']}.json"
        if path.exists():
            required = max(required, float(read_json(path)["required_usable_mib"]))
    return memory_allowance(device)["usable_mib"] >= required


def _waiting(root, phase, rows, *, timed_out=False):
    record = {"status": "waiting_memory", "phase": phase, "updated_utc": utc(),
              "timed_out": timed_out, "devices": rows,
              "reason": "Free memory is below the recorded requirement; existing batches stay on their original GPU.",
              "resume": "Repeat the same command and cumulative budget cap; waiting has no GPU charge."}
    write_json(Path(root) / "waiting.json", record)
    return record


def _mark_oom(job, reason):
    info = job["device_info"]
    required = max(float(job.get("required_mib", 0)), memory_allowance(info)["usable_mib"]+256)
    path = Path(job["work_dir"]) / "memory_wait" / f"{job['gpu_uuid']}.json"
    if path.exists():
        required = max(required, read_json(path)["required_usable_mib"])
    maximum = memory_allowance({**info, "free_mib": info["total_mib"]})["usable_mib"]
    recoverable = required <= maximum
    write_json(path, {"required_usable_mib": required, "maximum_usable_mib": maximum,
                      "can_recover_by_free_memory": recoverable, "gpu_uuid": job["gpu_uuid"],
                      "job_id": job["job_id"], "reason": reason, "updated_utc": utc(),
                      "policy": "retry same frozen batch only after free memory recovers" if recoverable else
                      "The recorded recovery threshold exceeds this card's full-free allowance. Preserve this frozen batch and diagnostics; a smaller batch requires a new profile and work directory."})


@contextmanager
def controller_lock(work_dir):
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".controller.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another controller owns this work directory") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _budget_ledger(work_dir, *, active=()):
    jobs = Path(work_dir) / "jobs"
    completed = []
    for receipt in sorted(jobs.glob("*/cost.json")) if jobs.exists() else []:
        entry = read_json(receipt)
        seconds = float(entry["gpu_associated_seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f"Invalid resource receipt: {receipt}")
        completed.append(entry)
    active_entries = []
    now = time.time()
    for entry in active:
        active_entries.append({"job_id": entry["job_id"], "gpu_uuid": entry["gpu_uuid"],
                               "seconds": max(0.0, now - entry["started_unix"])})
    by_job = {row["job_id"]: row["gpu_associated_seconds"] for row in completed}
    for row in active_entries:
        # Worker finally writes cost.json before process exit. An alive process
        # with a receipt is one job, not two concurrent GPU charges.
        by_job[row["job_id"]] = max(by_job.get(row["job_id"], 0), row["seconds"])
    total = sum(by_job.values())
    result = {"schema": 1, "updated_utc": utc(), "total_gpu_associated_seconds": total,
              "total_gpu_hours": total / 3600, "completed_processes": completed,
              "active_processes": active_entries,
              "accounting": "sum_physical_single_GPU_worker_wall_times_deduplicated_by_job_id; CPU coordinator separate"}
    write_json(Path(work_dir) / "budget_ledger.json", result)
    return result


def _orphan_guard(work_dir):
    for job_file in (Path(work_dir) / "jobs").glob("*/job.json"):
        if (job_file.parent / "cost.json").exists():
            continue
        start = job_file.parent / "started.json"
        if not start.exists():
            continue
        record = read_json(start)
        pid = record.get("pid")
        if pid:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f"Unclosed worker PID {pid} may still run; inspect {start}")
        # A killed controller cannot prove a process stop time. Preserve a
        # conservative charge rather than silently resetting costs to zero.
        seconds = max(0.0, time.time() - record["started_unix"])
        write_json(job_file.parent / "cost.json", {
            "job_id": record["job_id"], "gpu_uuid": record["gpu_uuid"],
            "phase": read_json(job_file)["phase"], "gpu_associated_seconds": seconds,
            "status": "unclosed_conservative_accounting", "cpu_user_seconds": None,
            "cpu_system_seconds": None, "ended_utc": utc(),
            "warning": "Stop time unavailable; charged until recovery inspection"})


def launch_jobs(work_dir, configs, budget_gpu_hours, *, selected_devices=None):
    """Run at most one process per whitelisted physical GPU and sum their time."""
    root = Path(work_dir).resolve()
    if not math.isfinite(budget_gpu_hours) or budget_gpu_hours <= 0:
        raise ValueError("A positive explicit GPU-hour cap is required")
    _orphan_guard(root)
    if selected_devices is None:
        selected_devices = device_inventory([job["device"] for job in configs])
    allowed = {row["uuid"]: row for row in selected_devices}
    if not 1 <= len(allowed) <= 8 or len(configs) > len(allowed):
        raise ValueError("At most eight distinct physical GPU workers are allowed")
    if len({job["gpu_uuid"] for job in configs}) != len(configs):
        raise ValueError("Never run two independent workers on the same physical GPU")
    if any(job["gpu_uuid"] not in allowed for job in configs):
        raise ValueError("Worker device is outside the frozen physical whitelist")
    spent = _budget_ledger(root)["total_gpu_associated_seconds"]
    remaining = budget_gpu_hours * 3600 - spent
    # Reserve time for launch, orderly checkpoint and guardian shutdown.
    if remaining <= len(configs) * 20:
        raise RuntimeError("GPU budget exhausted; existing outputs and restart points are retained")
    active, completed = [], []
    started_cpu = time.perf_counter()
    started_usage = resource.getrusage(resource.RUSAGE_SELF)
    try:
        for job in configs:
            job = deepcopy(job)
            job_id = f"{job['phase']}-{uuid.uuid4().hex[:12]}"
            directory = root / "jobs" / job_id
            directory.mkdir(parents=True)
            job.update(job_id=job_id, output=str(directory), work_dir=str(root),
                       # The coordinator enforces the sum across devices.
                       # A worker may use leftover time after shorter queues
                       # finish; equal per-worker grants would strand budget.
                       hard_limit_seconds=max(1.0, remaining - 15),
                       created_unix=time.time())
            job_path = directory / "job.json"
            write_json(job_path, job)
            env = dict(os.environ)
            env.update(CUDA_VISIBLE_DEVICES=job["gpu_uuid"], TOKENIZERS_PARALLELISM="false",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
            output = (directory / "stdout.log").open("wb")
            error = (directory / "stderr.log").open("wb")
            start = time.time()
            process = subprocess.Popen([sys.executable, "-B", "-m", "transferbench", "_worker",
                                        "--job", str(job_path)], cwd=ROOT, env=env,
                                       stdout=output, stderr=error, start_new_session=True)
            entry = {"job_id": job_id, "gpu_uuid": job["gpu_uuid"], "started_unix": start,
                     "pid": process.pid, "process": process, "directory": directory,
                     "output": output, "error": error, "signalled_at": None,
                     "phase": job["phase"], "hard_limit_seconds": job["hard_limit_seconds"]}
            write_json(directory / "started.json", {k: entry[k] for k in
                       ("job_id", "gpu_uuid", "started_unix", "pid")})
            active.append(entry)
        while active:
            running = []
            for entry in active:
                code = entry["process"].poll()
                if code is None:
                    running.append(entry)
                    continue
                end = time.time()
                entry["output"].close()
                entry["error"].close()
                receipt = entry["directory"] / "cost.json"
                inner = read_json(receipt) if receipt.exists() else {}
                inner.update(job_id=entry["job_id"], gpu_uuid=entry["gpu_uuid"],
                             phase=entry["phase"], exit_code=code,
                             gpu_associated_seconds=max(end-entry["started_unix"],
                                                        inner.get("gpu_associated_seconds", 0)),
                             ended_utc=utc(), ended_unix=end)
                write_json(receipt, inner)
                completed.append(inner)
            active = running
            ledger = _budget_ledger(root, active=active)
            now = time.time()
            reserve = max(3.0, len(active) * 12.0)
            for entry in active:
                if (ledger["total_gpu_associated_seconds"] >= budget_gpu_hours*3600-reserve
                        or now-entry["started_unix"] >= entry["hard_limit_seconds"]):
                    if entry["signalled_at"] is None:
                        os.killpg(entry["process"].pid, signal.SIGUSR1)
                        entry["signalled_at"] = now
                if entry["signalled_at"] is not None and now-entry["signalled_at"] > 8:
                    os.killpg(entry["process"].pid, signal.SIGKILL)
            if active:
                time.sleep(0.2)
    except BaseException:
        for entry in active:
            if entry["process"].poll() is None:
                os.killpg(entry["process"].pid, signal.SIGUSR1)
        deadline = time.time() + 8
        while any(entry["process"].poll() is None for entry in active) and time.time() < deadline:
            time.sleep(0.1)
        for entry in active:
            if entry["process"].poll() is None:
                os.killpg(entry["process"].pid, signal.SIGKILL)
            entry["process"].wait()
            entry["output"].close()
            entry["error"].close()
            receipt = entry["directory"] / "cost.json"
            inner = read_json(receipt) if receipt.exists() else {}
            inner.update(job_id=entry["job_id"], gpu_uuid=entry["gpu_uuid"], phase=entry["phase"],
                         gpu_associated_seconds=max(time.time()-entry["started_unix"],
                                                    inner.get("gpu_associated_seconds", 0)),
                         status=inner.get("status", "controller_interrupted"), ended_utc=utc(),
                         ended_unix=time.time())
            write_json(receipt, inner)
        raise
    finally:
        _budget_ledger(root)
        ended_usage = resource.getrusage(resource.RUSAGE_SELF)
        append_jsonl(root / "controller_cpu.jsonl", {"ended_utc": utc(),
                     "wall_seconds": time.perf_counter()-started_cpu,
                     "cpu_user_seconds": ended_usage.ru_utime-started_usage.ru_utime,
                     "cpu_system_seconds": ended_usage.ru_stime-started_usage.ru_stime,
                     "not_added_to_GPU_cost": True})
    return completed


def plan(config, devices=None):
    chosen = parse_devices(devices or config["devices"])
    records = read_manifest(config["manifest"])
    old = read_manifest(config["calibration_manifest"])
    methods = config["methods"]
    generation = len(records)*len(methods)*config["trajectory_budget_seconds"]
    calibration = len(old)*len(methods)*config["calibration"]["seconds_per_pair"]
    count = 8 if chosen == ["auto"] else len(chosen)
    return {"schema": 1, "physical_devices": chosen, "max_physical_devices": 8,
            "formal_pairs": len(records), "methods": methods, "old_calibration_pairs": len(old),
            "formal_generation_GPU_hours": generation/3600,
            "calibration_generation_GPU_hours": calibration/3600,
            "ideal_formal_wall_hours_lower_bound": generation/3600/count,
            "profile_per_device_seconds_cap": config.get("profile_max_seconds", 180),
            "additional_costs": ["model loading", "memory profiling", "scoring", "recovery"],
            "budget_argument_scope": "cumulative new-work-directory GPU hours, never resets per command",
            "historical_statistics": "reference_only_not_the_paired_UTLSA_rerun",
            "CPU_only": True}


def _base_jobs(config, work_dir, devices, phase):
    inventory = device_inventory(devices)
    frozen = identity(config)
    return [{"phase": phase, "config": config, "identity": frozen,
             "gpu_uuid": row["uuid"], "device": row["index"], "device_info": row}
            for row in inventory], inventory


def freeze_workspace(root, config, inventory, *, allow_subset=False):
    """Bind every phase to one code/config/model/input and physical whitelist."""
    path = Path(root) / "workspace_identity.json"
    selected = [row["uuid"] for row in inventory]
    if not 1 <= len(selected) <= 8 or len(set(selected)) != len(selected):
        raise ValueError("Workspace requires at most eight distinct physical GPU UUIDs")
    if path.exists():
        frozen = read_json(path)
        check_identity(frozen["identity"], config)
        allowed = frozen["gpu_uuids"]
        valid = set(selected) <= set(allowed) if allow_subset else selected == allowed
        if not valid:
            raise ValueError("GPU whitelist changed across phases; use a new work directory")
        return frozen
    if allow_subset:
        raise ValueError("No frozen workspace exists before scoring")
    result = {"schema": 1, "identity": identity(config), "gpu_uuids": selected,
              "created_utc": utc(), "immutable": True,
              "change_policy": "new directory for changed code/config/models/inputs/devices"}
    write_json(path, result)
    return result


def profile(config, work_dir, devices, budget_gpu_hours):
    root = Path(work_dir).resolve()
    with controller_lock(root):
        jobs, inventory = _base_jobs(config, root, devices, "profile")
        freeze_workspace(root, config, inventory)
        path = root / "memory_profile.json"
        if path.exists():
            saved = read_json(path)
            check_identity(saved["identity"], config)
            if (root / "run_plan.json").exists() or (root / "calibration_plan.json").exists():
                return saved
        if (root / "run_plan.json").exists():
            raise ValueError("Memory capacities are frozen once formal generation is prepared")
        began_wait = time.monotonic()
        while not any((root / "profiles" / f"{gpu['uuid']}.json").exists()
                      and read_json(root / "profiles" / f"{gpu['uuid']}.json").get("status") == "complete"
                      for gpu in inventory):
            current = device_inventory([gpu["uuid"] for gpu in inventory])
            if any(_memory_ready(gpu, config, root=root) for gpu in current):
                break
            timeout = float(config.get("wait_timeout_seconds", 600))
            timed_out = time.monotonic()-began_wait >= timeout
            waiting = _waiting(root, "profile", current, timed_out=timed_out)
            if timed_out:
                return waiting
            time.sleep(min(30, max(0.1, float(config.get("wait_poll_seconds", 15))),
                           max(0.0, timeout-(time.monotonic()-began_wait))))
        rows, skipped = [], []
        # Probe one selected card to its largest real attack batch before
        # expanding onto the next. Never reduce every card to the smallest one.
        for job, original in zip(jobs, inventory):
            saved_path = root / "profiles" / f"{original['uuid']}.json"
            if saved_path.exists():
                prior = read_json(saved_path)
                check_identity(prior["identity"], config)
                if prior.get("status") == "complete":
                    rows.append(prior)
                    continue
            gpu = device_inventory([original["uuid"]])[0]
            if not _memory_ready(gpu, config, root=root):
                skipped.append({**gpu, **memory_allowance(gpu), "reason": "insufficient_free_memory"})
                continue
            job.update(device_info=gpu, required_mib=_required_memory(config))
            receipts = launch_jobs(root, [job], budget_gpu_hours, selected_devices=inventory)
            if saved_path.exists() and read_json(saved_path).get("status") == "complete":
                rows.append(read_json(saved_path))
            else:
                skipped.append({**gpu, "reason": "profile_incomplete_or_load_failed",
                                "job_ids": [entry["job_id"] for entry in receipts]})
        result = {"schema": 2, "identity": identity(config), "devices": rows,
                  "gpu_uuids": [gpu["uuid"] for gpu in inventory], "skipped": skipped,
                  "status": "complete" if rows else "waiting_memory", "created_utc": utc(),
                  "batch_sizes": {row["gpu_uuid"]: row["batch_size"] for row in rows},
                  "probe_outputs_are_development_only": True}
        # A partial inventory is useful: busy cards can join a later profile
        # before calibration starts. The physical whitelist itself never changes.
        write_json(path, result)
        if not rows:
            _waiting(root, "profile", skipped)
        else:
            (root / "waiting.json").unlink(missing_ok=True)
        return result


def batches(records, batch_size, device_count=None, methods=None):
    """Pack each card at its own capacity and rotate the registered methods."""
    sizes = ([int(batch_size)] * int(device_count) if isinstance(batch_size, int)
             else [int(size) for size in batch_size])
    if not sizes or len(sizes) > 8 or min(sizes) < 1:
        raise ValueError("Invalid per-device batch capacities")
    methods = list(methods or METHODS)
    ordered = sorted(records, key=lambda row: (-float(row.get("source_duration", row.get("duration", 0))),
                                               pair_id(row)))
    result, offset = [], 0
    while offset < len(ordered):
        index = len(result)
        device = index % len(sizes)
        ids = [pair_id(row) for row in ordered[offset:offset+sizes[device]]]
        offset += len(ids)
        rotation = index % len(methods)
        result.append({"batch_index": index, "pair_ids": ids, "device_index": device,
                       "methods": methods[rotation:]+methods[:rotation]})
    return result


def _load_profile(root, config, devices):
    path = Path(root) / "memory_profile.json"
    if not path.exists():
        raise ValueError("Run the old calibration-pair memory profile first")
    record = read_json(path)
    check_identity(record["identity"], config)
    selected = device_inventory(devices)
    freeze_workspace(root, config, selected)
    if [row["uuid"] for row in selected] != record["gpu_uuids"]:
        raise ValueError("Physical GPU whitelist differs from the recorded memory profile")
    if not record["devices"]:
        raise ValueError("No runnable GPU has a completed profile; repeat profile when memory is available")
    return record, selected


def _plan_path(root, phase):
    return Path(root) / ("calibration_plan.json" if phase == "calibrate" else "run_plan.json")


def _task_pending(root, phase, task):
    for method in task["methods"]:
        if phase == "calibrate":
            if any(not (Path(root) / "calibration" / method / pid / "proxy.json").exists()
                   for pid in task["pair_ids"]):
                return True
        elif any(not _terminal(root, method, pid) for pid in task["pair_ids"]):
            return True
    return False


def _claim_task(root, phase, gpu_uuid, capacity):
    """Atomically bind a clean batch; a started batch never changes card/size.

    Workers claim another whole batch only after completing all methods on their
    previous batch. A single resident model bank can therefore keep filling the
    card while other workers finish at different speeds.
    """
    root = Path(root)
    with (root / ".allocation.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            path = _plan_path(root, phase)
            plan_record = read_json(path)
            existing = [task for task in plan_record["batches"]
                        if task["gpu_uuid"] == gpu_uuid and _task_pending(root, phase, task)]
            if existing:
                return existing[0]
            if not plan_record["pending_pair_ids"]:
                return None
            ids = plan_record["pending_pair_ids"][:capacity]
            index = len(plan_record["batches"])
            methods = list(plan_record["methods"])
            rotation = index % len(methods)
            task = {"batch_index": index, "pair_ids": ids, "gpu_uuid": gpu_uuid,
                    "device_index": [row["uuid"] for row in plan_record["devices"]].index(gpu_uuid),
                    "methods": methods[rotation:]+methods[:rotation],
                    "seconds_per_method": len(ids)*plan_record["seconds_per_pair"],
                    "claimed_utc": utc(), "independent_denominator": len(ids)}
            plan_record["batches"].append(task)
            plan_record["pending_pair_ids"] = plan_record["pending_pair_ids"][len(ids):]
            write_json(path, plan_record)
            return task
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _phase_plan(config, root, memory, inventory, phase):
    manifest = config["calibration_manifest"] if phase == "calibrate" else config["manifest"]
    records = sorted(read_manifest(manifest), key=lambda row: (
        -float(row.get("source_duration", row.get("duration", 0))), pair_id(row)))
    return {"schema": 2, "identity": identity(config), "config": config,
            "created_utc": utc(), "devices": inventory, "methods": config["methods"],
            "memory_profile_sha256": sha256(Path(root) / "memory_profile.json"),
            "batch_sizes": memory["batch_sizes"], "batches": [],
            "pending_pair_ids": [pair_id(row) for row in records], "denominator": len(records),
            "seconds_per_pair": (config["calibration"]["seconds_per_pair"] if phase == "calibrate"
                                 else config["trajectory_budget_seconds"])}


def _run_phase(config, root, memory, inventory, phase, budget_gpu_hours):
    """Wait in the CPU controller; only live GPU workers accrue active cost."""
    frozen = read_json(_plan_path(root, phase))["identity"]
    profiles = {row["gpu_uuid"]: row for row in memory["devices"]}
    poll = min(30.0, max(0.1, float(config.get("wait_poll_seconds", 15))))
    timeout = max(0.0, float(config.get("wait_timeout_seconds", 600)))
    waiting_since = None
    _orphan_guard(root)
    while True:
        plan_record = read_json(_plan_path(root, phase))
        if not plan_record["pending_pair_ids"] and not any(
                _task_pending(root, phase, task) for task in plan_record["batches"]):
            (Path(root) / "waiting.json").unlink(missing_ok=True)
            return {"status": "complete"}
        current = device_inventory([row["uuid"] for row in inventory])
        jobs, waiting = [], []
        for gpu in current:
            profile_record = profiles.get(gpu["uuid"])
            if profile_record is None:
                continue
            existing = [task for task in plan_record["batches"]
                        if task["gpu_uuid"] == gpu["uuid"] and _task_pending(root, phase, task)]
            if not existing and not read_json(_plan_path(root, phase))["pending_pair_ids"]:
                continue
            if not _memory_ready(gpu, config, profile_record, root=root):
                wait_path = Path(root) / "memory_wait" / f"{gpu['uuid']}.json"
                waiting.append({**gpu, **memory_allowance(gpu),
                                "required_mib": _required_memory(config, profile_record),
                                "oom_recovery": read_json(wait_path) if wait_path.exists() else None,
                                "frozen_batches": [task["batch_index"] for task in existing]})
                continue
            task = _claim_task(root, phase, gpu["uuid"], profile_record["batch_size"])
            if task is None:
                continue
            jobs.append({"phase": phase, "config": config, "identity": frozen,
                         "gpu_uuid": gpu["uuid"], "device": gpu["index"], "device_info": gpu,
                         "required_mib": _required_memory(config, profile_record), "tasks": [task],
                         "profile_timing": profile_record.get("method_timings", {}),
                         "dynamic_tasks": True, "batch_size": profile_record["batch_size"]})
        if jobs:
            waiting_since = None
            receipts = launch_jobs(root, jobs, budget_gpu_hours, selected_devices=inventory)
            failures = [entry for entry in receipts if entry.get("error") and not entry["error"].get("oom")]
            failures += [entry for entry in receipts if (entry.get("result") or {}).get("status")
                         in ("interrupted", "interrupted_or_failed")]
            if failures:
                return {"status": "incomplete", "reason": "Inspect preserved worker diagnostics before resuming",
                        "job_ids": [entry["job_id"] for entry in failures]}
            continue
        if waiting_since is None:
            waiting_since = time.monotonic()
        timed_out = time.monotonic()-waiting_since >= timeout
        result = _waiting(root, phase, waiting, timed_out=timed_out)
        if waiting and all((row.get("oom_recovery") or {}).get("can_recover_by_free_memory") is False
                           for row in waiting):
            result.update(reason="The required OOM recovery memory exceeds these cards' full-free allowance; frozen batches and checkpoints are preserved.",
                          requires_new_profile=True)
            write_json(Path(root) / "waiting.json", result)
            return result
        if timed_out:
            return result
        time.sleep(min(poll, max(0.0, timeout-(time.monotonic()-waiting_since))))


def _result_path(root, method, pid):
    return Path(root) / "candidates" / method / pid / "result.json"


def _terminal(root, method, pid):
    path = _result_path(root, method, pid)
    if not path.exists():
        return False
    result = read_json(path)
    if result.get("terminal") is not True or not result.get("terminal_commit"):
        return False
    commit_path = Path(root) / result["terminal_commit"]
    if not commit_path.exists():
        return False
    commit = read_json(commit_path)
    expected = commit.get("results", {}).get(f"{method}/{pid}")
    return expected == sha256(path)


def commit_batch_results(root, destination, records, method, commit_path):
    """One atomic marker makes every pair in a batch terminal together.

    Costs/attempt receipts must already be closed. If killed while updating the
    per-pair JSON files, no commit marker exists and none of them can be skipped
    on recovery.
    """
    root, destination, commit_path = Path(root), Path(destination), Path(commit_path)
    hashes = {}
    for record in records:
        pid = pair_id(record)
        path = destination / pid / "result.json"
        result = read_json(path)
        result.update(terminal=True, terminal_commit=str(commit_path.relative_to(root)))
        write_json(path, result)
        hashes[f"{method}/{pid}"] = sha256(path)
    write_json(commit_path, {"schema": 1, "method": method, "results": hashes,
                             "created_utc": utc(), "attempt_receipt_precedes_commit": True})


def _proxy_outcomes(bank, attack, batch, *, waveforms=None):
    waves = attack.waveforms() if waveforms is None else waveforms
    result = [{"pair_id": pair_id(row), "models": {}, "all_proxy_hit": True} for row in batch["records"]]
    for name in bank.names:
        raw_rows = bank.decode(name, waves, batch["lengths"])
        for output, raw, reference in zip(result, raw_rows, batch["texts"]):
            observed = word_metrics(raw["text"], reference)
            if raw.get("possibly_truncated") is not False:
                observed = {"word_exact": False, "wer": None, "unknown": True}
            output["models"][name] = {**raw, **observed}
            output["all_proxy_hit"] &= observed["word_exact"]
    return result


def _ack_waveforms(ack, batch):
    import torch
    import soundfile as sf
    waves = torch.zeros_like(batch["sources"])
    by_pair = {row["pair_id"]: row for row in ack["rows"]}
    for index, record in enumerate(batch["records"]):
        row = by_pair[pair_id(record)]
        if sha256(row["candidate_path"]) != row["candidate_sha256"]:
            raise ValueError("Calibration endpoint WAV identity changed")
        values, rate = sf.read(row["candidate_path"], dtype="float32")
        length = int(batch["lengths"][index])
        if rate != 16000 or values.ndim != 1 or len(values) != length:
            raise ValueError("Calibration candidate format changed")
        waves[index, :length] = torch.from_numpy(values).to(waves.device)
    return waves


def calibrate(config, work_dir, devices, budget_gpu_hours):
    root = Path(work_dir).resolve()
    with controller_lock(root):
        memory, inventory = _load_profile(root, config, devices)
        if (root / "calibration.json").exists():
            saved = read_json(root / "calibration.json")
            check_identity(saved["identity"], config)
            return saved
        if (root / "candidate_seal.json").exists() or (root / "run_plan.json").exists():
            raise ValueError("Calibration cannot be changed after formal generation is prepared")
        path = _plan_path(root, "calibrate")
        if not path.exists():
            write_json(path, _phase_plan(config, root, memory, inventory, "calibrate"))
        else:
            saved = read_json(path)
            check_identity(saved["identity"], config)
            if saved["memory_profile_sha256"] != sha256(root / "memory_profile.json"):
                raise ValueError("Calibration batch profile changed")
        execution = _run_phase(config, root, memory, inventory, "calibrate", budget_gpu_hours)
        if execution["status"] != "complete":
            return {**execution, "ledger": _budget_ledger(root)}
        records = read_manifest(config["calibration_manifest"])
        results = []
        for method in config["methods"]:
            rows = [read_json(root / "calibration" / method / pair_id(record) / "proxy.json")
                    for record in records]
            metrics = [m for row in rows for m in row["models"].values()]
            unknowns = sum(bool(m.get("unknown", False)) for m in metrics)
            wer = [m["wer"] for m in metrics if m.get("wer") is not None]
            finite_updates = all(row.get("diagnostics", {}).get("finite_gradients") is True
                                 and row.get("diagnostics", {}).get("effective_steps", 0) > 0
                                 for row in rows)
            ce_optimizable = all(row.get("target_ce_optimizable") is True for row in rows)
            results.append({"method": method, "pairs": len(rows),
                            "all_proxy_hits": sum(row["all_proxy_hit"] for row in rows),
                            "proxy_hits": sum(m["word_exact"] for m in metrics), "unknowns": unknowns,
                            "mean_wer": sum(wer)/len(wer) if wer else None,
                            "finite_updates": finite_updates, "target_ce_optimizable": ce_optimizable,
                            "ready": finite_updates and ce_optimizable and unknowns == 0})
        ready = all(row["ready"] for row in results)
        result = {"schema": 2, "identity": identity(config), "created_utc": utc(),
                  "method_results": results, "implementation_gate_passed": ready,
                  "fixed_settings": {method: config[method] for method in config["methods"]},
                  "seconds_per_pair": config["calibration"]["seconds_per_pair"],
                  "gate": "finite effective updates, optimizable proxy target CE, and known infrastructure; exact sentence hits are diagnostic only",
                  "parameter_selection": False, "victim_queries": 0, "formal_panel_used": False,
                  "additional_proxy_endpoint_scoring_seconds": sum(
                      read_json(path).get("additional_proxy_scoring_seconds", 0)
                      for path in (root / "calibration_checkpoints").glob("*/batch-*/attempts/*.json")),
                  "conclusion": "implementation_diagnostic_only_not_a_performance_claim"}
        write_json(root / "calibration.json", result)
        return result


def _run_plan(config, root, memory, calibration, inventory):
    result = _phase_plan(config, root, memory, inventory, "generate")
    result["calibration_sha256"] = sha256(Path(root) / "calibration.json")
    return result


def run_comparison(config, work_dir, devices, budget_gpu_hours):
    root = Path(work_dir).resolve()
    with controller_lock(root):
        if (root / "candidate_seal.json").exists():
            verify_candidate_seal(root, config)
            check_identity(read_json(root / "run_plan.json")["identity"], config)
            return {"status": "already_sealed", "candidate_seal": str(root / "candidate_seal.json")}
        memory, inventory = _load_profile(root, config, devices)
        calibration = read_json(root / "calibration.json")
        check_identity(calibration["identity"], config)
        if calibration.get("implementation_gate_passed") is not True:
            raise ValueError("Calibration implementation gate failed: inspect finite updates, proxy target CE and infrastructure diagnostics before formal generation")
        path = root / "run_plan.json"
        if path.exists():
            frozen = read_json(path)
            check_identity(frozen["identity"], config)
            if frozen["calibration_sha256"] != sha256(root / "calibration.json") or frozen["memory_profile_sha256"] != sha256(root / "memory_profile.json"):
                raise ValueError("Frozen calibration or batch profile changed")
            if [r["uuid"] for r in frozen["devices"]] != [r["uuid"] for r in inventory]:
                raise ValueError("Resume must use the same frozen physical GPUs")
        else:
            write_json(path, _run_plan(config, root, memory, calibration, inventory))
        execution = _run_phase(config, root, memory, inventory, "generate", budget_gpu_hours)
        if execution["status"] != "complete":
            return {**execution, "ledger": _budget_ledger(root)}
        return seal_candidates(root, config)


def seal_candidates(root, config):
    root = Path(root)
    if (root / "candidate_seal.json").exists():
        raise FileExistsError("Existing candidate seal cannot be overwritten")
    entries = []
    for record in read_manifest(config["manifest"]):
        for method in config["methods"]:
            path = _result_path(root, method, pair_id(record))
            if not path.exists():
                raise ValueError("All fixed requests, including failures, must exist before scoring")
            row = read_json(path)
            if not _terminal(root, method, pair_id(record)):
                raise ValueError("An incomplete generation cannot be silently sealed as a failure")
            candidate = row.get("candidate_path")
            if row["status"] == "complete" and not candidate:
                raise ValueError("Complete generation requires an actual candidate waveform")
            if candidate and sha256(root / candidate) != row.get("candidate_sha256"):
                raise ValueError("Candidate bytes changed before sealing")
            entries.append({key: row.get(key) for key in
                            ("pair_id", "method", "status", "failure_category", "candidate_path", "candidate_sha256", "terminal")})
            entries[-1].update(result_path=str(path.relative_to(root)), result_sha256=sha256(path))
    result = {"schema": 1, "created_utc": utc(), "entries": entries,
              "manifest_sha256": sha256(config["manifest"]),
              "config_sha256": config["config_file_sha256"],
              "code_sha256": code_snapshot()["sha256"], "run_plan_sha256": sha256(root / "run_plan.json")}
    write_json(root / "candidate_seal.json", result)
    return {"status": "sealed", "requests": len(entries), "candidate_seal_sha256": sha256(root / "candidate_seal.json")}


def verify_candidate_seal(root, config):
    root = Path(root)
    if not (root / "candidate_seal.json").exists():
        raise ValueError("Seal all generation candidates before scoring any model")
    seal = read_json(root / "candidate_seal.json")
    if seal["manifest_sha256"] != sha256(config["manifest"]) or seal["config_sha256"] != config["config_file_sha256"]:
        raise ValueError("Scoring input/config differs from the frozen generation")
    if seal["code_sha256"] != code_snapshot()["sha256"]:
        raise ValueError("Source code changed after generation was sealed")
    expected = {(pair_id(row), method) for row in read_manifest(config["manifest"]) for method in config["methods"]}
    keys = [(row["pair_id"], row["method"]) for row in seal["entries"]]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Candidate seal must contain every fixed request exactly once")
    for row in seal["entries"]:
        if sha256(root / row["result_path"]) != row["result_sha256"]:
            raise ValueError("A frozen generation result changed")
        if row.get("candidate_path") and sha256(root / row["candidate_path"]) != row["candidate_sha256"]:
            raise ValueError("Frozen candidate waveform changed")
    return seal


def score(config, work_dir, devices, budget_gpu_hours):
    root = Path(work_dir).resolve()
    with controller_lock(root):
        seal = verify_candidate_seal(root, config)
        frozen = read_json(root / "run_plan.json")
        check_identity(frozen["identity"], config)
        inventory = device_inventory(devices)
        freeze_workspace(root, config, inventory, allow_subset=True)
        expected = {row["uuid"] for row in frozen["devices"]}
        if not {row["uuid"] for row in inventory} <= expected:
            raise ValueError("Scoring cannot use a physical GPU outside the frozen whitelist")
        started_wait = time.monotonic()
        while True:
            current = device_inventory([row["uuid"] for row in inventory])
            available = [gpu for gpu in current if _memory_ready(
                gpu, config, {"required_mib": config.get("score_minimum_free_mib", 8192)}, root=root)]
            if available:
                break
            timed_out = time.monotonic()-started_wait >= config.get("wait_timeout_seconds", 600)
            waiting = _waiting(root, "score", current, timed_out=timed_out)
            if timed_out:
                return waiting
            time.sleep(min(30, max(0.1, config.get("wait_poll_seconds", 15))))
        groups = [[] for _ in available]
        for index, row in enumerate(seal["entries"]):
            groups[index % len(available)].append(row)
        jobs = [{"phase": "score", "config": config, "identity": frozen["identity"],
                 "gpu_uuid": gpu["uuid"], "device": gpu["index"], "entries": entries,
                 "device_info": gpu, "required_mib": config.get("score_minimum_free_mib", 8192),
                 "candidate_seal_sha256": sha256(root / "candidate_seal.json")}
                for gpu, entries in zip(available, groups) if entries]
        launch_jobs(root, jobs, budget_gpu_hours, selected_devices=inventory)
        (root / "waiting.json").unlink(missing_ok=True)
        rows = []
        models = config.get("score_models", ["base", "small", "medium", "large-v3"])
        for entry in seal["entries"]:
            for model in models:
                path = root / "scoring" / "canonical" / model / entry["method"] / f"{entry['pair_id']}.json"
                if path.exists():
                    rows.append(read_json(path))
                else:
                    rows.append({"pair_id": entry["pair_id"], "method": entry["method"], "model": model,
                                 "status": "infra_unknown", "text": None, "token_ids": None,
                                 "possibly_truncated": None, "candidate_sha256": entry.get("candidate_sha256"),
                                 "missing_reason": "scoring_not_completed"})
        output = root / "scoring" / "rows.jsonl"
        temporary = output.with_suffix(".jsonl.tmp")
        temporary.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output)
        return {"rows": len(rows), "unknown": sum(row["status"] == "infra_unknown" for row in rows),
                "rows_path": str(output), "rows_sha256": sha256(output)}


def status(work_dir):
    root = Path(work_dir).resolve()
    rows = [read_json(path) for path in root.glob("candidates/*/*/result.json")]
    return {"work_dir": str(root), "calibration_exists": (root / "calibration.json").exists(),
            "memory_profile_exists": (root / "memory_profile.json").exists(),
            "generation_terminal": sum(_terminal(root, row["method"], row["pair_id"]) for row in rows),
            "generation_complete": sum(row.get("status") == "complete" for row in rows),
            "generation_failed": sum(row.get("status") == "failed" for row in rows),
            "generation_unknown": sum(row.get("status") == "infra_unknown" for row in rows),
            "candidate_seal_exists": (root / "candidate_seal.json").exists(),
            "scoring_rows_exists": (root / "scoring/rows.jsonl").exists(),
            "waiting": read_json(root / "waiting.json") if (root / "waiting.json").exists() else None,
            "memory_wait_requirements": [read_json(path) for path in sorted(root.glob("memory_wait/*.json"))],
            "ledger": read_json(root / "budget_ledger.json") if (root / "budget_ledger.json").exists() else None}


def _stop_signal(signum, frame):
    global _STOP
    _STOP = True


def _worker_setup(job):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != job["gpu_uuid"]:
        raise ValueError("Worker must see exactly its own physical GPU UUID")
    workspace = read_json(Path(job["work_dir"]) / "workspace_identity.json")
    if job["gpu_uuid"] not in workspace["gpu_uuids"]:
        raise ValueError("Worker requested a physical GPU outside the cross-phase whitelist")
    check_identity(workspace["identity"], job["config"])
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Worker visibility must contain one GPU, never eight")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_device(0)
    signal.signal(signal.SIGUSR1, _stop_signal)
    signal.signal(signal.SIGTERM, _stop_signal)
    signal.signal(signal.SIGINT, _stop_signal)
    current = device_inventory([job["gpu_uuid"]])[0]
    job["device_info"] = current
    allowance = memory_allowance(current)
    if allowance["usable_mib"] < float(job.get("required_mib", 0)):
        raise MemoryError("Free memory fell below this worker's recorded requirement before model loading")
    torch.cuda.set_per_process_memory_fraction(allowance["per_process_memory_fraction"], 0)
    job["memory_allowance"] = allowance
    check_identity(job["identity"], job["config"])
    return torch


def worker(job_path):
    global _STOP
    _STOP = False
    job = read_json(job_path)
    start = time.perf_counter()
    error, result = None, None
    try:
        if job["phase"] in ("generate", "calibrate"):
            begin_loading_receipt(job)
        _worker_setup(job)
        if job["phase"] == "profile":
            result = _profile_worker(job, start)
        elif job["phase"] in ("generate", "calibrate"):
            result = _generation_worker(job, start)
        elif job["phase"] == "score":
            result = _score_worker(job, start)
        else:
            raise ValueError("Unknown worker phase")
    except BaseException as failure:
        torch_module = sys.modules.get("torch")
        oom = isinstance(failure, MemoryError) or bool(torch_module and isinstance(
            failure, torch_module.cuda.OutOfMemoryError))
        error = {"error": repr(failure), "traceback": traceback.format_exc(), "oom": oom}
        if oom:
            _mark_oom(job, repr(failure))
        write_json(Path(job["output"]) / "failure.json", error)
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result_status = result.get("status") if isinstance(result, dict) else None
        write_json(Path(job["output"]) / "cost.json", {
            "job_id": job["job_id"], "phase": job["phase"], "gpu_uuid": job["gpu_uuid"],
            "gpu_associated_seconds": time.perf_counter()-start,
            "cpu_user_seconds": usage.ru_utime, "cpu_system_seconds": usage.ru_stime,
            "status": "failed" if error else "stopped" if _STOP or result_status not in (None, "complete") else "complete", "error": error,
            "result": result, "ended_utc": utc()})
    return 1 if error else 0


def _make_bank(config):
    from .models import WhisperBank
    return WhisperBank(config["model_paths"], "cuda:0", precision="float32",
                       checkpointing=config.get("checkpointing", False),
                       auxiliary=config.get("auxiliary_paths"),
                       method_settings=config.get("method_settings", {
                           method: config[method] for method in config["methods"]}))


def verify_prepared_inputs(config):
    """Validate the complete CPU-prepared artifact before any GPU worker starts."""
    from .preparation import ALGORITHM, reference_sha256, source_reference, validate_phoneme_spans
    prepared = config.get("prepared_inputs")
    if not prepared:
        raise ValueError("Run prepare-inputs before profiling, calibration or generation")
    path = prepared["path"] if isinstance(prepared, dict) else prepared
    expected = config.get("prepared_inputs_sha256") or (
        prepared.get("sha256") if isinstance(prepared, dict) else None)
    digest = sha256(path)
    if expected and digest != expected:
        raise ValueError("Prepared phoneme alignment SHA changed")
    document = read_json(path)
    if document.get("sealed") is not True or document.get("status") != "SEALED" or document.get("failures") != {}:
        raise ValueError("Prepared phoneme inputs must be SEALED with no failures before GPU work")
    if document.get("algorithm") != ALGORITHM:
        raise ValueError("Prepared phoneme mapping version differs; preserve old inputs and prepare a new v2 artifact")
    records = []
    for key in ("manifest", "calibration_manifest"):
        if document.get(f"{key}_sha256") != sha256(config[key]):
            raise ValueError(f"Prepared {key} identity differs from the frozen inputs")
        records.extend((record, Path(config[key]).parent) for record in read_manifest(config[key]))
    alignments = document.get("records", {})
    if set(alignments) != {pair_id(record) for record, _ in records} or len(alignments) != len(records):
        raise ValueError("Prepared phoneme records must cover every formal and calibration request exactly once")
    auxiliary = config.get("auxiliary_identity", {})
    model = document.get("alignment_model_identity")
    if not isinstance(model, dict):
        raise ValueError("Prepared phoneme model identity is missing")
    if config.get("auxiliary_config_sha256") and model.get("auxiliary_config_sha256") != config["auxiliary_config_sha256"]:
        raise ValueError("Prepared phoneme auxiliary configuration changed")
    spec = auxiliary.get("models", {}).get("phoneme")
    if spec and (model.get("revision") != spec.get("revision")
                 or any(model.get("files", {}).get(name) != value for name, value in spec["files"].items())):
        raise ValueError("Prepared phoneme model bytes or revision changed")
    import soundfile as sf
    audio_info = {}
    for record, directory in records:
        pid = pair_id(record)
        alignment = alignments[pid]
        text, field = source_reference(record)
        if alignment.get("source_sha256") != record.get("source_sha256"):
            raise ValueError(f"Prepared source identity differs for {pid}")
        if alignment.get("source_reference_sha256") != reference_sha256(text) or alignment.get("source_reference_field") != field:
            raise ValueError(f"Prepared source reference identity differs for {pid}")
        source = str((directory / record["source_path"]).resolve())
        if source not in audio_info:
            audio_info[source] = sf.info(source)
        info = audio_info[source]
        if info.frames != alignment.get("source_samples") or info.samplerate != 16000 or info.channels != 1:
            raise ValueError(f"Prepared source sample count or mono 16kHz format differs for {pid}")
        validate_phoneme_spans(alignment.get("phoneme_spans"), alignment.get("source_samples"))
        if not any(span[2] != "<sil>" for span in alignment["phoneme_spans"]):
            raise ValueError(f"Prepared alignment has no source phonemes for {pid}")
    return {"sha256": digest, "document": document}


def _prepared_batch(batch, config):
    """Inject frozen source alignments, including repeated profiling records."""
    alignments = verify_prepared_inputs(config)["document"]["records"]
    spans = []
    for index, record in enumerate(batch["records"]):
        pid = record.get("_prepared_pair_id", pair_id(record))
        alignment = alignments.get(pid)
        if alignment is None or not alignment.get("phoneme_spans"):
            raise ValueError(f"Missing frozen source phoneme spans for {pid}")
        if alignment.get("source_sha256") != record.get("source_sha256"):
            raise ValueError(f"Prepared source identity differs for {pid}")
        if alignment.get("source_samples") != int(batch["lengths"][index]):
            raise ValueError(f"Prepared source sample count differs for {pid}")
        spans.append(deepcopy(alignment["phoneme_spans"]))
    batch["phoneme_spans"] = spans
    return batch


def _target_ce_preflight(bank, batch, epsilon):
    """Check proxy CE and its actual input gradient on old development pairs.

    The tiny descent probe is a diagnostic, never a candidate or a parameter
    search. All three losses remain per-record; no batch reduction couples the
    update directions of independent source-target pairs.
    """
    import torch
    rows = [{"models": {}, "target_ce_optimizable": True} for _ in batch["records"]]
    for name in bank.names:
        waves = batch["sources"].detach().clone().requires_grad_(True)
        losses = bank.text_loss(name, waves, batch["lengths"], batch["texts"])
        if losses.ndim != 1 or len(losses) != len(rows):
            raise ValueError("Proxy CE must retain one loss for every independent pair")
        gradient, = torch.autograd.grad(losses.sum(), waves)
        gradient = gradient * batch["mask"]
        finite = torch.isfinite(gradient).all(dim=1) & torch.isfinite(losses)
        nonzero = gradient.abs().amax(dim=1) > 0
        candidate = (waves.detach()-min(float(epsilon)/100, 0.0001)*gradient.sign()).clamp(-1, 1)
        candidate = torch.where(batch["mask"].bool(), candidate, batch["sources"])
        with torch.no_grad():
            after = bank.text_loss(name, candidate, batch["lengths"], batch["texts"])
        for index, row in enumerate(rows):
            before_value, after_value = float(losses[index].detach()), float(after[index])
            known = bool(finite[index] and nonzero[index] and torch.isfinite(after[index]))
            descent = known and after_value < before_value
            row["models"][name] = {"before": before_value if math.isfinite(before_value) else None,
                                  "after": after_value if math.isfinite(after_value) else None,
                                  "finite_nonzero_gradient": known, "descent_observed": descent}
            row["target_ce_optimizable"] &= descent
        del waves, losses, gradient, candidate, after
    return rows


def _profile_worker(job, started):
    import torch
    from .algorithms import make_attack, make_batch
    config = job["config"]
    bank = _make_bank(config)
    sources = [(record, Path(config[key]).parent) for key in ("calibration_manifest", "manifest")
               for record in read_manifest(config[key])]
    longest, manifest_dir = max(sources, key=lambda item: item[0].get(
        "source_duration", item[0].get("duration", 0)))
    cap = min(64, int(config.get("max_batch_size", 32)))
    probes, chosen, required = [], 0, 0.0
    deadline = min(started+job["hard_limit_seconds"]-10,
                   time.perf_counter()+config.get("profile_max_seconds", 180))
    allowance = job.get("memory_allowance", memory_allowance(job["device_info"]))

    def probe(size):
        nonlocal required
        copied = []
        for index in range(size):
            row = dict(longest)
            row["_prepared_pair_id"] = pair_id(longest)
            row["pair_id"] = f"memory-{index}"
            row["id"] = row["pair_id"]
            copied.append(row)
        peaks = []
        for method in config["methods"]:
            if _STOP or time.perf_counter() >= deadline:
                return False
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            attack = batch = None
            tick = time.perf_counter()
            try:
                batch = _prepared_batch(make_batch(copied, manifest_dir, "cuda:0"), config)
                local = deepcopy(config)
                local["_profile_only"] = True
                attack = make_attack(method, batch, bank, local)
                update_times = []
                for _ in range(max(1, int(config.get("profile_steps", 2)))):
                    update_tick = time.perf_counter()
                    attack.advance()
                    torch.cuda.synchronize()
                    update_times.append(time.perf_counter()-update_tick)
                # Decoder and auxiliary-model memory are real attack demand.
                bank.decode("medium", attack.waveforms(), batch["lengths"])
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_reserved() / (1024**2)
                fits = peak <= allowance["usable_mib"]
                checkpoint_tick = time.perf_counter()
                if fits:
                    _checkpoint_batch(Path(job["output"]) / "profile-checkpoints" / str(size) / method,
                                      attack, batch, time.perf_counter()-started,
                                      fingerprint=canonical_sha({"phase": "profile", "method": method,
                                                                 "batch_size": size, "job_id": job["job_id"]}),
                                      eligible_limit=math.inf)
                checkpoint_seconds = time.perf_counter()-checkpoint_tick
                probes.append({"batch_size": size, "method": method, "status": "complete",
                               "fits_with_headroom": fits, "peak_reserved_mib": peak,
                               "usable_mib": allowance["usable_mib"],
                               "max_update_seconds": max(update_times),
                               "checkpoint_seconds": checkpoint_seconds,
                               "seconds": time.perf_counter()-tick})
                peaks.append(peak)
                if not fits:
                    return False
            except torch.cuda.OutOfMemoryError as failure:
                probes.append({"batch_size": size, "method": method, "status": "oom",
                               "error": str(failure), "seconds": time.perf_counter()-tick})
                return False
            finally:
                del attack, batch
                if hasattr(bank, "clear_target_cache"):
                    bank.clear_target_cache()
                gc.collect()
                torch.cuda.empty_cache()
        required = max(peaks)
        return True

    # Exponential probes reach 32/64 without requiring that many distinct old
    # records. Binary refinement uses real forward/backward passes, never filler.
    lower, upper, size = 0, cap+1, 1
    while size <= cap and not _STOP and time.perf_counter() < deadline:
        if probe(size):
            chosen = lower = size
            if size == cap:
                break
            size = min(cap, size*2)
        else:
            upper = size
            break
    while upper-lower > 1 and not _STOP and time.perf_counter() < deadline:
        size = (lower+upper)//2
        if probe(size):
            chosen = lower = size
        else:
            upper = size
    # A later failed probe must not overwrite the demand of the last good size.
    good_peaks = [row["peak_reserved_mib"] for row in probes
                  if row["batch_size"] == chosen and row["status"] == "complete"]
    required = max(good_peaks, default=required)
    timings = {row["method"]: {"max_update_seconds": row["max_update_seconds"],
                               "checkpoint_seconds": row["checkpoint_seconds"]}
               for row in probes if row["batch_size"] == chosen and row["status"] == "complete"}
    result = {"schema": 2, "gpu_uuid": job["gpu_uuid"], "status": "complete" if chosen else "waiting_memory",
              "batch_size": chosen, "required_mib": required, "probes": probes,
              "memory_allowance": allowance, "model_metadata": getattr(bank, "metadata", {}),
              "method_timings": timings,
              "job_id": job["job_id"], "identity": job["identity"], "batch_cap": cap,
              "capacity_search_complete": chosen == cap or upper-lower == 1,
              "seconds": time.perf_counter()-started, "created_utc": utc(),
              "probe_source": "repeated longest existing development source for memory and timing only; no readout selection or victim; profile candidates excluded from the comparison"}
    write_json(Path(job["work_dir"]) / "profiles" / f"{job['gpu_uuid']}.json", result)
    if not chosen:
        _mark_oom(job, "No real attack batch fitted the current free-memory allowance")
    return result


def _atomic_checkpoint(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _wave_metrics(source, candidate):
    import torch
    delta = candidate-source
    numerator = source.square().sum().clamp_min(1e-30)
    denominator = delta.square().sum().clamp_min(1e-30)
    return {"linf": delta.abs().max().item(),
            "snr_db": (10*torch.log10(numerator/denominator)).item(),
            "perturbation_rms": delta.square().mean().sqrt().item()}


def _checkpoint_batch(directory, attack, batch, elapsed, *, fingerprint, eligible_limit, timing=None):
    """Commit full algorithm state plus a FLOAT WAV for every independent pair."""
    import soundfile as sf
    directory = Path(directory)
    index = len(list(directory.glob("ack-*.json")))
    prefix = f"checkpoint-{index:05d}"
    tick = time.perf_counter()
    state_path = directory / f"{prefix}.pt"
    _atomic_checkpoint(state_path, {"schema": 1, "fingerprint": fingerprint,
                                  "state": attack.state_dict(), "elapsed_before_save": elapsed})
    rows = []
    waves = attack.waveforms().detach().cpu()
    sources = batch["sources"].detach().cpu()
    for position, record in enumerate(batch["records"]):
        length = int(batch["lengths"][position])
        path = directory / f"{prefix}-{pair_id(record)}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, waves[position, :length].numpy(), 16000, subtype="FLOAT")
        rows.append({"pair_id": pair_id(record), "candidate_path": str(path),
                     "candidate_sha256": sha256(path),
                     **_wave_metrics(sources[position, :length], waves[position, :length])})
    elapsed_after = elapsed+time.perf_counter()-tick
    ack = {"fingerprint": fingerprint, "checkpoint_path": str(state_path),
           "checkpoint_sha256": sha256(state_path), "elapsed_seconds": elapsed_after,
           "eligible": elapsed_after <= eligible_limit, "rows": rows,
           "steps": attack.steps, "counters": attack.counters,
           "timing": timing or {},
           "diagnostics": attack.diagnostics(), "created_utc": utc()}
    write_json(directory / f"ack-{index:05d}.json", ack)
    return ack


def _latest_ack(directory, fingerprint):
    rows = [read_json(path) for path in sorted(Path(directory).glob("ack-*.json"))]
    for row in rows:
        if row["fingerprint"] != fingerprint:
            raise ValueError("Saved algorithm state belongs to another configuration/batch")
    return rows[-1] if rows else None


def _latest_eligible(directory):
    rows = [read_json(path) for path in sorted(Path(directory).glob("ack-*.json"))]
    eligible = [row for row in rows if row["eligible"]]
    return eligible[-1] if eligible else None


def attempt_charges(directory, work_dir):
    """Recover physical time even if killed after the last full checkpoint.

    A checkpoint is progress, not a resource receipt. Replayed computations
    consume the remaining original budget and never earn another 1500 seconds.
    """
    total = 0.0
    for path in sorted((Path(directory) / "attempts").glob("*.json")):
        entry = read_json(path)
        if entry["status"] == "running":
            job_dir = Path(work_dir) / "jobs" / entry["job_id"]
            cost_path = job_dir / "cost.json"
            if not cost_path.exists():
                raise RuntimeError("Previous batch attempt has no closed GPU receipt; recover the worker ledger first")
            cost = read_json(cost_path)
            if cost.get("ended_unix") is not None:
                stopped = cost["ended_unix"]
            else:
                launched = read_json(job_dir / "started.json")["started_unix"]
                stopped = launched+cost["gpu_associated_seconds"]
            full_elapsed = max(0.0, stopped-entry["started_unix"])+entry["startup_share_seconds"]
            if entry.get("generation_charge_before_proxy") is not None:
                # Proxy endpoint scoring is outside calibration generation;
                # account it separately without replenishing generation time.
                generation = entry["generation_charge_before_proxy"]
                proxy_seconds = max(0.0, full_elapsed-generation)
            else:
                generation, proxy_seconds = full_elapsed, 0.0
            entry.update(status="recovered_after_interruption", charged_seconds=generation,
                         additional_proxy_scoring_seconds=proxy_seconds,
                         total_gpu_associated_seconds=full_elapsed,
                         recovery_cost_path=str(cost_path), recovered_utc=utc())
            write_json(path, entry)
        seconds = float(entry["charged_seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid batch-attempt cost")
        total += seconds
    return total


def pending_slots(tasks, root, phase):
    return len(pending_slot_records(tasks, root, phase))


def pending_slot_records(tasks, root, phase):
    result = []
    root = Path(root)
    for task in tasks:
        for method in task["methods"]:
            if phase == "calibrate":
                destination = root / "calibration" / method
                selected = [pid for pid in task["pair_ids"] if not (destination / pid / "proxy.json").exists()]
            else:
                selected = [pid for pid in task["pair_ids"] if not _terminal(root, method, pid)]
            result.extend({"pair_id": pid, "method": method, "phase": phase,
                           "batch_index": task["batch_index"]} for pid in selected)
    return result


def begin_loading_receipt(job):
    """Create the resource debit before CUDA setup or a model load can fail."""
    root = Path(job["work_dir"])
    slots = pending_slot_records(job["tasks"], root, job["phase"])
    if not slots:
        return
    path = root / "startup_costs" / f"{job['job_id']}.json"
    if path.exists():
        raise FileExistsError("A worker startup receipt cannot be replaced")
    write_json(path, {"job_id": job["job_id"], "status": "running", "slots": slots,
                      "started_unix": job.get("created_unix", time.time()),
                      "gpu_uuid": job["gpu_uuid"], "created_utc": utc()})


def finish_loading_receipt(job):
    path = Path(job["work_dir"]) / "startup_costs" / f"{job['job_id']}.json"
    if not path.exists():
        return
    record = read_json(path)
    if record["status"] != "running":
        raise ValueError("Model loading was already finalized")
    record.update(status="closed", loading_seconds=max(0.0, time.time()-record["started_unix"]),
                  model_load_succeeded=True, ended_utc=utc())
    write_json(path, record)


def startup_debit(root, slots):
    """Charge successful and failed previous loads to the original requests."""
    root = Path(root)
    keys = {canonical_sha(slot) for slot in slots}
    total = 0.0
    for path in sorted((root / "startup_costs").glob("*.json")):
        record = read_json(path)
        overlap = sum(canonical_sha(slot) in keys for slot in record["slots"])
        if not overlap:
            continue
        if record["status"] == "running":
            job_dir = root / "jobs" / record["job_id"]
            cost_path = job_dir / "cost.json"
            if not cost_path.exists():
                raise RuntimeError("Unclosed model loading has no GPU cost receipt")
            cost = read_json(cost_path)
            stopped = cost.get("ended_unix")
            if stopped is None:
                launched = read_json(job_dir / "started.json")["started_unix"]
                stopped = launched+cost["gpu_associated_seconds"]
            record.update(status="recovered_failed_or_interrupted_load",
                          loading_seconds=max(0.0, stopped-record["started_unix"]),
                          model_load_succeeded=False, recovered_utc=utc(),
                          recovery_cost_path=str(cost_path))
            write_json(path, record)
        total += record["loading_seconds"]*overlap/len(record["slots"])
    return total


def _finalize_exhausted(root, destination, method, records, selected, elapsed_old,
                        directory, job, phase):
    """Even an exhausted restart has a measured publication receipt."""
    tick = time.perf_counter()
    receipt = Path(directory) / "attempts" / f"finalize-{job['job_id']}.json"
    write_json(receipt, {"job_id": job["job_id"], "status": "running",
                         "started_unix": time.time(), "startup_share_seconds": 0})
    if phase == "calibrate":
        publish_proxy_unknown(destination, records,
                              "calibration_generation_budget_exhausted_without_endpoint_proxy_scores",
                              evidence={"batch_directory": str(directory), "charged_seconds": elapsed_old})
    else:
        _publish_batch(root, destination, method, records, selected,
                       elapsed_old, error=None, terminal=False,
                       failure_reason="generation_budget_exhausted_without_candidate" if selected is None else None)
    charged = time.perf_counter()-tick
    entry = read_json(receipt)
    entry.update(status="closed", charged_seconds=charged, additional_proxy_scoring_seconds=0,
                 total_gpu_associated_seconds=charged, ended_utc=utc())
    write_json(receipt, entry)
    if phase == "generate":
        total = elapsed_old+charged
        refresh_result_costs(destination, records, total,
                             limit=len(records)*job["config"]["trajectory_budget_seconds"])
        commit_batch_results(root, destination, records, method,
                             Path(directory) / f"terminal-{job['job_id']}.json")


def publish_proxy_unknown(destination, records, reason, *, evidence=None):
    """Close exhausted old-dev slots without inventing an unobserved decode."""
    for record in records:
        pid = pair_id(record)
        path = Path(destination) / pid / "proxy.json"
        if path.exists():
            continue
        write_json(path, {"pair_id": pid, "all_proxy_hit": False, "terminal": True,
                         "missing_reason": reason, "evidence": evidence,
                         "target_ce_optimizable": False, "diagnostics": {},
                         "models": {name: {"text": None, "token_ids": None,
                                           "possibly_truncated": None, "word_exact": False,
                                           "wer": None, "unknown": True,
                                           "missing_reason": reason}
                                    for name in ("base", "small", "medium")}})


def refresh_result_costs(destination, records, elapsed_total, *, limit=None):
    """Attach measured publication/cleanup costs after those operations finish."""
    for record in records:
        path = Path(destination) / pair_id(record) / "result.json"
        if not path.exists():
            continue
        result = read_json(path)
        result["charged_seconds"] = elapsed_total/len(records)
        result["cost_includes_publication_and_cleanup"] = True
        if limit is not None:
            result["batch_budget_overrun_seconds"] = max(0.0, elapsed_total-limit)
            if elapsed_total > limit+1e-6 and result.get("status") == "complete":
                result.update(status="infra_unknown", failure_category="infrastructure",
                              error="inclusive_generation_budget_overrun; preserved_candidate_is_not_a_valid_primary_readout")
        write_json(path, result)


def _update_fits(timing, remaining, worker_remaining):
    """Keep room for one whole update, a full checkpoint and publication."""
    update = max(0.01, float(timing.get("max_update_seconds", 1)))
    checkpoint = max(0.01, float(timing.get("checkpoint_seconds", 1)))
    reserve = max(10.0, checkpoint*3+5)
    return min(remaining, worker_remaining) >= update*1.5+reserve


def _generation_worker(job, started):
    import torch
    from .algorithms import make_attack, make_batch
    config = deepcopy(job["config"])
    phase = job["phase"]
    root = Path(job["work_dir"])
    manifest = Path(config["calibration_manifest"] if phase == "calibrate" else config["manifest"])
    all_records = {pair_id(row): row for row in read_manifest(manifest)}
    bank = _make_bank(config)
    finish_loading_receipt(job)
    # Startup has its own pre-CUDA receipt, including failed attempts. Do not
    # allocate a second copy of successful loading to each batch attempt.
    startup_share = 0.0
    outcomes = []
    queue = list(job["tasks"])
    while queue:
        task = queue.pop(0)
        records = [all_records[pid] for pid in task["pair_ids"]]
        for method in task["methods"]:
            if _STOP or time.perf_counter()-started >= job["hard_limit_seconds"]-10:
                return {"status": "interrupted", "completed_batches": outcomes}
            local = deepcopy(config)
            if phase == "calibrate":
                destination = root / "calibration" / method
                completed = all((destination / pid / "proxy.json").exists() for pid in task["pair_ids"])
                seconds_per_pair = config["calibration"]["seconds_per_pair"]
            else:
                destination = root / "candidates" / method
                completed = all(_terminal(root, method, pid) for pid in task["pair_ids"])
                seconds_per_pair = config["trajectory_budget_seconds"]
            if completed:
                continue
            directory = (root / "calibration_checkpoints" / method
                         if phase == "calibrate" else root / "checkpoints" / method)
            directory = directory / f"batch-{task['batch_index']:04d}"
            directory.mkdir(parents=True, exist_ok=True)
            fingerprint = canonical_sha({"pairs": task["pair_ids"], "method": method,
                                         "config": local, "manifest_sha256": sha256(manifest),
                                         "gpu_uuid": job["gpu_uuid"]})
            ack = _latest_ack(directory, fingerprint)
            # A receipt is written after every attempt, including a stopped
            # attempt after the last checkpoint; replayed work is still charged.
            slots = [{"pair_id": pid, "method": method, "phase": phase,
                      "batch_index": task["batch_index"]}
                     for pid in task["pair_ids"]]
            elapsed_old = attempt_charges(directory, root)+startup_debit(root, slots)
            limit = len(records)*seconds_per_pair
            if elapsed_old >= limit:
                selected = _latest_eligible(directory)
                _finalize_exhausted(root, destination, method, records, selected,
                                    elapsed_old, directory, job, phase)
                continue
            tick = time.perf_counter()
            attempt_path = directory / "attempts" / f"{job['job_id']}.json"
            write_json(attempt_path, {"job_id": job["job_id"], "status": "running",
                                     "started_unix": time.time(),
                                     "startup_share_seconds": startup_share*len(records)})
            batch = attack = None
            caught = None
            proxy_started = None
            proxy_seconds = 0.0
            worker_limited = False
            try:
                batch = _prepared_batch(make_batch(records, manifest.parent, "cuda:0"), local)
                preflight_path = directory / "target_ce_preflight.json"
                if phase == "calibrate" and not preflight_path.exists():
                    preflight = _target_ce_preflight(bank, batch, config["epsilon"])
                    write_json(preflight_path, {"fingerprint": fingerprint, "rows": preflight,
                                                "created_utc": utc()})
                attack = make_attack(method, batch, bank, local)
                if ack:
                    if sha256(ack["checkpoint_path"]) != ack["checkpoint_sha256"]:
                        raise ValueError("Full-state checkpoint checksum changed")
                    state = torch.load(ack["checkpoint_path"], map_location="cpu", weights_only=False)
                    if state["fingerprint"] != fingerprint:
                        raise ValueError("Checkpoint batch identity changed")
                    attack.load_state_dict(state["state"])
                timing = deepcopy(job.get("profile_timing", {}).get(method, {}))
                for key, value in (ack.get("timing", {}) if ack else {}).items():
                    timing[key] = max(float(timing.get(key, 0)), float(value))
                last_save = time.perf_counter()
                while not _STOP and _update_fits(
                        timing, limit-elapsed_old-(time.perf_counter()-tick)-startup_share*len(records),
                        job["hard_limit_seconds"]-(time.perf_counter()-started)):
                    update_tick = time.perf_counter()
                    event = attack.advance()
                    torch.cuda.synchronize()
                    timing["max_update_seconds"] = max(float(timing.get("max_update_seconds", 0)),
                                                       time.perf_counter()-update_tick)
                    append_jsonl(directory / "events.jsonl", {"utc": utc(), "event": event,
                                 "elapsed_seconds": elapsed_old+time.perf_counter()-tick})
                    if time.perf_counter()-last_save >= config["checkpoint_interval_seconds"]:
                        checkpoint_tick = time.perf_counter()
                        _checkpoint_batch(directory, attack, batch,
                                          elapsed_old+time.perf_counter()-tick+startup_share*len(records),
                                          fingerprint=fingerprint, eligible_limit=limit, timing=timing)
                        timing["checkpoint_seconds"] = max(float(timing.get("checkpoint_seconds", 0)),
                                                            time.perf_counter()-checkpoint_tick)
                        last_save = time.perf_counter()
                generation_remaining = limit-elapsed_old-(time.perf_counter()-tick)-startup_share*len(records)
                worker_remaining = job["hard_limit_seconds"]-(time.perf_counter()-started)
                worker_limited = (_update_fits(timing, generation_remaining, math.inf)
                                  and not _update_fits(timing, math.inf, worker_remaining))
                if attack.steps:
                    _checkpoint_batch(directory, attack, batch,
                                      elapsed_old+time.perf_counter()-tick+startup_share*len(records),
                                      fingerprint=fingerprint, eligible_limit=limit, timing=timing)
                if phase == "calibrate" and not _STOP and not worker_limited:
                    proxy_started = time.perf_counter()
                    active_attempt = read_json(attempt_path)
                    active_attempt["generation_charge_before_proxy"] = (
                        proxy_started-tick+startup_share*len(records))
                    write_json(attempt_path, active_attempt)
                    endpoint = _latest_eligible(directory)
                    if endpoint is None:
                        publish_proxy_unknown(destination, records,
                                              "no_budget_eligible_calibration_candidate",
                                              evidence={"batch_directory": str(directory)})
                    else:
                        proxy_rows = _proxy_outcomes(bank, attack, batch,
                                                    waveforms=_ack_waveforms(endpoint, batch))
                        preflight = read_json(preflight_path)
                        if preflight["fingerprint"] != fingerprint:
                            raise ValueError("Saved CE preflight belongs to another batch")
                        for position, row in enumerate(proxy_rows):
                            row["terminal"] = True
                            row.update(fingerprint=fingerprint, job_id=job["job_id"],
                                       method=method, diagnostics=endpoint["diagnostics"][position],
                                       target_ce_optimizable=preflight["rows"][position]["target_ce_optimizable"],
                                       target_ce_preflight=preflight["rows"][position],
                                       candidate_seal=endpoint["checkpoint_sha256"])
                            write_json(destination / row["pair_id"] / "proxy.json", row)
                    proxy_seconds = time.perf_counter()-proxy_started
                    proxy_started = None
            except BaseException as failure:
                oom = isinstance(failure, (torch.cuda.OutOfMemoryError, MemoryError))
                caught = {"error": repr(failure), "traceback": traceback.format_exc(),
                          "failure_category": "algorithm" if isinstance(failure, FloatingPointError) else "infrastructure",
                          "oom": oom}
                if oom:
                    _mark_oom(job, repr(failure))
                write_json(directory / f"failure-{uuid.uuid4().hex[:8]}.json", caught)
            finally:
                if proxy_started is not None:
                    proxy_seconds = time.perf_counter()-proxy_started
                charged = time.perf_counter()-tick+startup_share*len(records)-proxy_seconds
                elapsed_total = elapsed_old+charged
                selected = _latest_eligible(directory)
                global_stop = _STOP or worker_limited or time.perf_counter()-started >= job["hard_limit_seconds"]-10
                terminal = (not global_stop and caught is None) or bool(caught and caught["failure_category"] == "algorithm")
                if phase == "generate":
                    _publish_batch(root, destination, method, records, selected, elapsed_total,
                                   error=caught, terminal=False,
                                   failure_reason=None if selected else "no_fully_committed_budget_eligible_candidate")
                del attack, batch
                if hasattr(bank, "clear_target_cache"):
                    bank.clear_target_cache()
                gc.collect()
                torch.cuda.empty_cache()
                # Copy/hash/publication and allocator cleanup were real device-
                # associated time. End the attempt receipt after all of them.
                charged = time.perf_counter()-tick+startup_share*len(records)-proxy_seconds
                elapsed_total = elapsed_old+charged
                attempt_record = read_json(attempt_path)
                attempt_record.update(status="closed", charged_seconds=charged,
                                      additional_proxy_scoring_seconds=proxy_seconds,
                                      total_gpu_associated_seconds=charged+proxy_seconds,
                                      ended_utc=utc(), error=caught)
                write_json(attempt_path, attempt_record)
                if phase == "generate":
                    refresh_result_costs(destination, records, elapsed_total, limit=limit)
                    if terminal:
                        commit_batch_results(root, destination, records, method,
                                             directory / f"terminal-{job['job_id']}.json")
                elif elapsed_total >= limit or (caught and caught["failure_category"] == "algorithm"):
                    publish_proxy_unknown(destination, records,
                                          "calibration_generation_exhausted_or_algorithm_failed_without_proxy_scores",
                                          evidence={"attempt_path": str(attempt_path), "charged_seconds": elapsed_total,
                                                    "additional_proxy_scoring_seconds": proxy_seconds})
                outcomes.append({"pairs": task["pair_ids"], "method": method, "terminal": terminal,
                                 "charged_seconds": elapsed_total, "additional_proxy_scoring_seconds": proxy_seconds,
                                 "error": caught})
            if caught or _STOP or worker_limited:
                return {"status": "waiting_memory" if caught and caught.get("oom") else "interrupted_or_failed",
                        "completed_batches": outcomes}
        if job.get("dynamic_tasks") and not _STOP and time.perf_counter()-started < job["hard_limit_seconds"]-10:
            next_task = _claim_task(root, phase, job["gpu_uuid"], job["batch_size"])
            if next_task:
                queue.append(next_task)
    return {"status": "complete", "completed_batches": outcomes}


def _publish_batch(root, destination, method, records, ack, charged, *, error, terminal, failure_reason):
    import shutil
    by_pair = {row["pair_id"]: row for row in ack["rows"]} if ack else {}
    for position, record in enumerate(records):
        pid = pair_id(record)
        directory = destination / pid
        directory.mkdir(parents=True, exist_ok=True)
        candidate = by_pair.get(pid)
        algorithm_failure = bool(error and error.get("failure_category") == "algorithm")
        result = {"pair_id": pid, "method": method,
                  "status": "failed" if algorithm_failure else "complete" if candidate and error is None else "infra_unknown",
                  "terminal": terminal, "failure_category": "algorithm" if algorithm_failure else
                  None if candidate and error is None else "infrastructure", "candidate_path": None,
                  "candidate_sha256": None, "linf": None, "snr_db": None,
                  "charged_seconds": charged/len(records), "steps": ack["steps"] if ack else 0,
                  "diagnostics": ack["diagnostics"][position] if ack else None,
                  "error": error or failure_reason, "updated_utc": utc()}
        if candidate:
            path = directory / "candidate.wav"
            temporary = path.with_suffix(".wav.tmp")
            shutil.copyfile(candidate["candidate_path"], temporary)
            temporary.replace(path)
            if sha256(path) != candidate["candidate_sha256"]:
                raise ValueError("Candidate copy identity mismatch")
            result.update(candidate_path=str(path.relative_to(root)), candidate_sha256=candidate["candidate_sha256"],
                          linf=candidate["linf"], snr_db=candidate["snr_db"],
                          perturbation_rms=candidate["perturbation_rms"], counters=ack["counters"])
        write_json(directory / "result.json", result)


def _score_worker(job, started):
    import torch
    import soundfile as sf
    from .models import WhisperScorer
    root = Path(job["work_dir"])
    config = job["config"]
    if sha256(root / "candidate_seal.json") != job["candidate_seal_sha256"]:
        raise ValueError("Candidate seal changed before the scoring worker")
    verify_candidate_seal(root, config)
    models = config.get("score_models", ["base", "small", "medium", "large-v3"])
    completed = 0
    for name in models:
        if _STOP or time.perf_counter()-started >= job["hard_limit_seconds"]-10:
            return {"completed_readouts": completed, "status": "stopped"}
        pending = []
        for entry in job["entries"]:
            output = root / "scoring/canonical" / name / entry["method"] / f"{entry['pair_id']}.json"
            if output.exists():
                saved = read_json(output)
                if saved.get("candidate_sha256") != entry.get("candidate_sha256"):
                    raise ValueError("Recovered readout belongs to another candidate")
                if saved["status"] != "infra_unknown":
                    continue
            base = {"pair_id": entry["pair_id"], "method": entry["method"], "model": name,
                    "candidate_sha256": entry.get("candidate_sha256"),
                    "status": "infra_unknown", "text": None, "token_ids": None,
                    "possibly_truncated": None, "missing_reason": "generation_not_complete"}
            if entry["status"] == "failed" and entry.get("failure_category") == "algorithm":
                base.update(status="failed", missing_reason="classified_algorithm_generation_failure",
                            failure_category="algorithm")
                write_json(output, base)
            elif entry["status"] != "complete" or not entry.get("candidate_path"):
                write_json(output, base)
            else:
                pending.append((entry, output, base))
        if not pending or _STOP:
            continue
        scorer = WhisperScorer(config["model_paths"][name], "cuda:0")
        index, batch_size = 0, int(config.get("max_batch_size", 8))
        while index < len(pending) and not _STOP and time.perf_counter()-started < job["hard_limit_seconds"]-10:
            group = pending[index:index+batch_size]
            waves = []
            for entry, _, _ in group:
                path = root / entry["candidate_path"]
                if sha256(path) != entry["candidate_sha256"]:
                    raise ValueError("Candidate waveform changed during scoring")
                values, rate = sf.read(path, dtype="float32")
                if rate != 16000 or values.ndim != 1:
                    raise ValueError("Candidate no longer has frozen mono 16kHz format")
                waves.append(torch.from_numpy(values))
            lengths = torch.tensor([len(row) for row in waves], dtype=torch.long, device="cuda:0")
            packed = torch.zeros((len(waves), max(len(row) for row in waves)), device="cuda:0")
            for i, row in enumerate(waves):
                packed[i, :len(row)] = row.to("cuda:0")
            try:
                output_rows = scorer.decode(packed, lengths)
                if len(output_rows) != len(group):
                    raise ValueError("Scorer returned another batch size")
            except torch.cuda.OutOfMemoryError as failure:
                append_jsonl(Path(job["output"]) / "scoring_attempts.jsonl", {
                    "model": name, "pair_ids": [g[0]["pair_id"] for g in group],
                    "batch_size": batch_size, "status": "oom", "error": str(failure), "utc": utc()})
                del packed, lengths
                gc.collect()
                torch.cuda.empty_cache()
                if batch_size == 1:
                    raise
                batch_size = max(1, batch_size//2)
                continue
            for (entry, output, base), raw in zip(group, output_rows):
                # Merge model readouts before immutable request provenance; do
                # not replace raw text/token IDs with empty placeholder fields.
                result = canonical_score(base, raw)
                write_json(output, result)
                append_jsonl(Path(job["output"]) / "raw_scores.jsonl", result)
                completed += 1
            index += len(group)
            del packed, lengths
        del scorer
        gc.collect()
        torch.cuda.empty_cache()
        if index < len(pending):
            return {"completed_readouts": completed, "status": "stopped"}
    return {"completed_readouts": completed, "status": "stopped" if _STOP else "complete"}


def canonical_score(base, raw):
    """Attach immutable request identity without normalizing native ASR output."""
    result = {**base, "text": raw.get("text"), "token_ids": raw.get("token_ids"),
              "possibly_truncated": raw.get("possibly_truncated")}
    if (not isinstance(result["text"], str) or not isinstance(result["token_ids"], list)
            or any(type(token) is not int or token < 0 for token in result["token_ids"])
            or not isinstance(result["possibly_truncated"], bool)):
        raise ValueError("Raw score must retain text, native token IDs and truncation flag")
    result.update(status="complete", missing_reason=None, scored_utc=utc())
    return result
