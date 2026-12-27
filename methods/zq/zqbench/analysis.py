"""Independent, CPU-only scoring for the observed LibriSpeech100 panel.

This module deliberately does not import the optimization or model backends.
Reported text metrics are recomputed from native saved text. Unknown results
retain their place in the denominator and never become a baseline failure.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np


VERSION = "shared-whisper-paired-development-analysis-v1"
METHODS = ("utlsa", "zq")
MODELS = ("base", "small", "medium", "large-v3")
PRIMARY_MODEL = "large-v3"
BOOTSTRAP_SEED = 20261207
THRESHOLD = 0.10
MIN_DISCORDANT_SPEAKERS = 10
EPSILON = 0.05
BOUND_TOLERANCE = 1e-7
SHA_PATTERN = re.compile(r"[a-f0-9]{64}\Z")


def tokens(text: str) -> list[str]:
    """Exactly the earlier study's lowercase ASCII word-sequence rule."""
    if not isinstance(text, str):
        raise ValueError("Raw transcription must be a string")
    return re.findall(r"[a-z0-9]+", text.lower())


def text_metrics(text: str, reference: str) -> dict:
    hyp, ref = tokens(text), tokens(reference)
    if not ref:
        raise ValueError("The frozen target must contain at least one word")
    previous = list(range(len(hyp) + 1))
    for i, target in enumerate(ref, 1):
        current = [i]
        for j, observed in enumerate(hyp, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (target != observed)))
        previous = current
    return {
        "word_exact": hyp == ref,
        "raw_exact": text == reference,
        "reference_words": ref,
        "hypothesis_words": hyp,
        "edit_distance": previous[-1],
        "wer": previous[-1] / len(ref),
    }


def _read(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _sha(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def _inside(root: Path, name: str, label: str) -> Path:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Missing {label} path")
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} must stay within the run directory: {name}")
    return path


def _number(value: Any, label: str, *, nonnegative=False):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number or null for {label}")
    if nonnegative and value < 0:
        raise ValueError(f"{label} cannot be negative")
    return value


def _manifest(path: Path) -> list[dict]:
    document = _read(path)
    records = document.get("records")
    if not isinstance(records, list) or len(records) != 100:
        raise ValueError("This analysis is for exactly the existing 100-pair panel")
    seen, targets, speakers = set(), Counter(), set()
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Manifest records must be objects")
        pid = row.get("pair_id") or row.get("id")
        if not isinstance(pid, str) or not pid or pid in seen:
            raise ValueError("Manifest pair IDs must be nonempty and unique")
        if row.get("id", pid) != pid:
            raise ValueError("Manifest id and pair_id disagree")
        for field in ("speaker_id", "target_id", "target_text"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Manifest requires {field}")
        if not tokens(row["target_text"]):
            raise ValueError("Empty target word sequence")
        seconds = row.get("source_duration", row.get("duration"))
        if _number(seconds, "source_duration", nonnegative=True) in (None, 0):
            raise ValueError("Manifest source duration must be positive")
        seen.add(pid)
        speakers.add(row["speaker_id"])
        targets[row["target_id"]] += 1
    if len(speakers) != 34 or len(targets) != 10 or set(targets.values()) != {10}:
        raise ValueError("Expected the frozen 34-speaker, ten-target balanced panel")
    return records


def _seal(run: Path, manifest: Path, pairs: dict) -> tuple[dict, dict]:
    seal = _read(run / "candidate_seal.json")
    if seal.get("manifest_sha256") != _sha(manifest):
        raise ValueError("Candidate seal is not bound to this exact input manifest")
    entries = seal.get("entries")
    if not isinstance(entries, list):
        raise ValueError("Candidate seal must contain the complete entries list")
    indexed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Candidate seal entries must be objects")
        key = entry.get("method"), entry.get("pair_id")
        if key[0] not in METHODS or key[1] not in pairs or key in indexed:
            raise ValueError("Duplicate or out-of-panel candidate seal entry")
        if entry.get("terminal") is not True:
            raise ValueError("All candidate outcomes must be terminal before analysis")
        indexed[key] = entry
    expected = {(method, pid) for method in METHODS for pid in pairs}
    if set(indexed) != expected:
        raise ValueError("Seal must account for all 200 requested outcomes, including failures")
    return seal, indexed


def _generation(run: Path, method: str, pair: dict, entry: dict) -> dict:
    pid = pair.get("pair_id") or pair.get("id")
    name = entry.get("result_path") or f"candidates/{method}/{pid}/result.json"
    path = _inside(run, name, "result")
    if not path.is_file():
        return {"status": "infra_unknown", "missing_reason": "missing_generation_result",
                "pair_id": pid, "method": method}
    expected = entry.get("result_sha256")
    if (not isinstance(expected, str) or not SHA_PATTERN.fullmatch(expected)
            or _sha(path) != expected):
        raise ValueError(f"Sealed result SHA mismatch for {method}/{pid}")
    row = _read(path)
    if row.get("pair_id") != pid or row.get("method") != method:
        raise ValueError(f"Generation identity changed for {method}/{pid}")
    if row.get("status") != entry.get("status"):
        raise ValueError(f"Sealed generation status changed for {method}/{pid}")
    if row["status"] not in ("complete", "failed", "infra_unknown"):
        raise ValueError(f"Unknown generation status for {method}/{pid}")
    for field in ("linf", "charged_seconds", "steps", "perturbation_rms"):
        _number(row.get(field), f"{method}/{pid}/{field}", nonnegative=True)
    _number(row.get("snr_db"), f"{method}/{pid}/snr_db")
    if row["status"] != "complete":
        return row
    declared_sha = row.get("candidate_sha256")
    if not isinstance(declared_sha, str) or not SHA_PATTERN.fullmatch(declared_sha):
        raise ValueError(f"Complete candidate is missing SHA-256 for {method}/{pid}")
    if entry.get("candidate_sha256") != declared_sha:
        raise ValueError(f"Candidate SHA does not match seal for {method}/{pid}")
    candidate = _inside(run, row.get("candidate_path"), "candidate")
    if entry.get("candidate_path") != row["candidate_path"]:
        raise ValueError(f"Candidate path does not match seal for {method}/{pid}")
    if not candidate.is_file():
        return {**row, "status": "infra_unknown", "missing_reason": "missing_candidate_file"}
    if _sha(candidate) != declared_sha:
        raise ValueError(f"Candidate waveform SHA mismatch for {method}/{pid}")
    if row.get("linf") is None:
        return {**row, "status": "infra_unknown", "missing_reason": "missing_waveform_bound_metric"}
    if row["linf"] > EPSILON + BOUND_TOLERANCE:
        return {**row, "status": "failed", "failure_category": "algorithm",
                "missing_reason": "candidate_exceeds_frozen_linf_bound"}
    return row


def _score_rows(path: Path, pairs: dict) -> tuple[dict, int]:
    rows, duplicates = {}, 0
    if not path.exists():
        return rows, duplicates
    with path.open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                raise ValueError(f"Raw score line {line} is not an object")
            key = row.get("method"), row.get("pair_id"), row.get("model")
            if key[0] not in METHODS or key[1] not in pairs or key[2] not in MODELS:
                raise ValueError(f"Unknown method, pair or model on score line {line}")
            if key in rows:
                if rows[key] != row:
                    raise ValueError(f"Conflicting duplicate raw score for {key}")
                duplicates += 1
            rows[key] = row
    return rows, duplicates


def _outcome(row: dict | None, generation: dict, pair: dict) -> dict:
    result = {
        "hit": None, "raw_exact_hit": None, "status": "infra_unknown",
        "reason": None, "text": None, "observed_word_exact": None,
        "observed_raw_exact": None, "target_wer": None, "target_edits": None,
        "target_words": len(tokens(pair["target_text"])), "possibly_truncated": None,
    }
    if row is not None:
        if row.get("target_text", pair["target_text"]) != pair["target_text"]:
            raise ValueError("Score target differs from the frozen manifest")
        if isinstance(row.get("text"), str):
            recomputed = text_metrics(row["text"], pair["target_text"])
            result.update(text=row["text"], observed_word_exact=recomputed["word_exact"],
                          observed_raw_exact=recomputed["raw_exact"],
                          target_wer=recomputed["wer"], target_edits=recomputed["edit_distance"])
        if generation.get("candidate_sha256") is not None and row.get("candidate_sha256") != generation["candidate_sha256"]:
            raise ValueError(f"Score refers to a different candidate: {generation['method']}/{generation['pair_id']}")
        result["possibly_truncated"] = row.get("possibly_truncated")
    if generation["status"] == "failed" and generation.get("failure_category") == "algorithm":
        result.update(hit=False, raw_exact_hit=False, status="failed",
                      reason=generation.get("missing_reason") or "registered_algorithm_failure")
        return result
    if generation["status"] != "complete":
        result["reason"] = generation.get("missing_reason") or generation.get("error") or "generation_not_complete"
        return result
    if row is None:
        result["reason"] = "missing_raw_score"
        return result
    status = row.get("status")
    if status not in ("complete", "failed", "infra_unknown"):
        raise ValueError("Raw score status must be complete/failed/infra_unknown")
    if status != "complete":
        result["reason"] = row.get("missing_reason") or "score_not_complete"
        return result
    ids = row.get("token_ids")
    if (result["text"] is None or not isinstance(ids, list)
            or any(type(value) is not int or value < 0 for value in ids)
            or type(row.get("possibly_truncated")) is not bool):
        result["reason"] = "incomplete_native_readout"
        return result
    if row["possibly_truncated"]:
        result["reason"] = "possibly_truncated_readout"
        return result
    result.update(hit=result["observed_word_exact"], raw_exact_hit=result["observed_raw_exact"],
                  status="complete", reason=None)
    return result


def _cluster_draws(cluster_sums: np.ndarray, cluster_sizes: np.ndarray, bootstrap: int,
                   seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Resample whole speakers and retain each speaker's complete paired data."""
    if (len(cluster_sums) != len(cluster_sizes) or not len(cluster_sizes)
            or np.any(cluster_sizes <= 0)):
        raise ValueError("Need aligned nonempty speaker clusters")
    rng, pieces = np.random.default_rng(seed), []
    for start in range(0, bootstrap, 2000):
        indices = rng.integers(0, len(cluster_sizes),
                               size=(min(2000, bootstrap - start), len(cluster_sizes)))
        pieces.append(cluster_sums[indices].sum(axis=1) / cluster_sizes[indices].sum(axis=1))
    return np.concatenate(pieces)


def paired_statistics(outcomes: list[dict], *, bootstrap: int = 50000) -> dict:
    if type(bootstrap) is not int or bootstrap <= 0:
        raise ValueError("bootstrap must be a positive integer")
    n = len(outcomes)
    if not n:
        raise ValueError("Paired analysis requires nonempty requested pairs")
    counts = Counter(both_hit=0, utlsa_only=0, zq_only=0, both_miss=0, unknown_pairs=0)
    lower = upper = 0.0
    sums, sizes, discordant = defaultdict(float), Counter(), set()
    for row in outcomes:
        left, right = row["utlsa"], row["zq"]
        if ((left is not None and type(left) is not bool)
                or (right is not None and type(right) is not bool)):
            raise ValueError("Paired hits must be boolean or unknown")
        lo = (int(left) if left is not None else 0) - (int(right) if right is not None else 1)
        hi = (int(left) if left is not None else 1) - (int(right) if right is not None else 0)
        lower += lo
        upper += hi
        if left is None or right is None:
            counts["unknown_pairs"] += 1
            continue
        cell = "both_hit" if left and right else "utlsa_only" if left else "zq_only" if right else "both_miss"
        counts[cell] += 1
        speaker = row["speaker_id"]
        delta = int(left) - int(right)
        sums[speaker] += delta
        sizes[speaker] += 1
        if delta:
            discordant.add(speaker)
    report = {
        "n": n, **dict(counts), "known_pairs": n - counts["unknown_pairs"],
        "effect": "UTLSA_minus_ZQ_whole_sentence_hit_rate",
        "difference": lower / n if not counts["unknown_pairs"] else None,
        "difference_pp": 100 * lower / n if not counts["unknown_pairs"] else None,
        "logical_lower": lower / n, "logical_upper": upper / n,
        "logical_lower_pp": 100 * lower / n, "logical_upper_pp": 100 * upper / n,
        "ci95": None, "ci95_pp": None, "threshold_pp": 100 * THRESHOLD,
        "speakers_with_known_pairs": len(sizes), "discordant_speakers": len(discordant),
        "minimum_discordant_speakers": MIN_DISCORDANT_SPEAKERS,
        "bootstrap_replicates": bootstrap, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_interval": "two_sided_percentile_95_percent",
        "bootstrap_unit": "whole_speaker_all_paired_requests",
        "scope": "exploratory_already_observed_development_panel_not_independent_confirmation",
        "verdict": "insufficient_evidence", "verdict_zh": "证据不足", "reason": None,
    }
    if counts["unknown_pairs"]:
        report["reason"] = "unresolved_unknowns_no_primary_ci"
        return report
    if len(discordant) < MIN_DISCORDANT_SPEAKERS:
        report["reason"] = "fewer_than_10_discordant_speakers"
        return report
    speakers = sorted(sizes)
    draws = _cluster_draws(np.array([sums[s] for s in speakers], dtype=float),
                           np.array([sizes[s] for s in speakers], dtype=int), bootstrap)
    lo, hi = (float(value) for value in np.quantile(draws, [0.025, 0.975]))
    if hi - lo <= 1e-12:
        report["reason"] = "degenerate_cluster_bootstrap_interval"
        return report
    report.update(ci95=[lo, hi], ci95_pp=[100 * lo, 100 * hi])
    if lo > THRESHOLD:
        report.update(verdict="supports_threshold_in_development_panel",
                      verdict_zh="支持达到门槛（仅本开发面板）", reason="ci_lower_exceeds_10pp")
    elif hi < THRESHOLD:
        report.update(verdict="does_not_support_threshold_in_development_panel",
                      verdict_zh="不支持达到门槛（仅本开发面板）", reason="ci_upper_below_10pp")
    else:
        report["reason"] = "ci_overlaps_10pp_threshold"
    return report


def _mean(values):
    known = [float(value) for value in values if value is not None]
    return float(np.mean(known)) if known else None


def _metric_rows(records: list[dict], outcomes: dict, generations: dict) -> list[dict]:
    rows = []
    for model in MODELS:
        for method in METHODS:
            values = [outcomes[method, r["pair_id"], model] for r in records]
            gens = [generations[method, r["pair_id"]] for r in records]
            hits = sum(v["hit"] is True for v in values)
            misses = sum(v["hit"] is False for v in values)
            unknown = len(values) - hits - misses
            readouts = [v for v in values if v["status"] == "complete"]
            edits = sum(v["target_edits"] for v in readouts)
            words = sum(v["target_words"] for v in readouts)
            rows.append({
                "model": model, "method": method, "n": len(values), "known_hits": hits,
                "known_misses": misses, "unknown": unknown,
                "rate_lower": hits / len(values), "rate_upper": (hits + unknown) / len(values),
                "raw_exact_hits": sum(v["raw_exact_hit"] is True for v in values),
                "wer_n": len(readouts), "mean_target_wer": _mean(v["target_wer"] for v in readouts),
                "pooled_target_wer": edits / words if words else None,
                "target_edits": edits, "target_words": words,
                "snr_n": sum(g.get("snr_db") is not None for g in gens),
                "mean_snr_db_all_reported_candidates": _mean(g.get("snr_db") for g in gens),
                "mean_snr_db_successes": _mean(g.get("snr_db") for g, v in zip(gens, values) if v["hit"] is True),
            })
    return rows


def _generation_rows(records, generations):
    rows = []
    for method in METHODS:
        gs = [generations[method, r["pair_id"]] for r in records]
        costs = [g.get("charged_seconds") for g in gs if g.get("charged_seconds") is not None]
        snrs = [g.get("snr_db") for g in gs if g.get("snr_db") is not None]
        rows.append({
            "method": method, "n": len(gs),
            "generation_complete": sum(g["status"] == "complete" for g in gs),
            "algorithm_failures": sum(g["status"] == "failed" and g.get("failure_category") == "algorithm" for g in gs),
            "other_or_unknown": sum(g["status"] == "infra_unknown" or
                                    (g["status"] == "failed" and g.get("failure_category") != "algorithm") for g in gs),
            "cost_n": len(costs), "attributed_charged_seconds": sum(costs) if costs else None,
            "attributed_gpu_hours": sum(costs) / 3600 if costs else None,
            "mean_charged_seconds": _mean(costs),
            "mean_steps": _mean(g.get("steps") for g in gs),
            "snr_n": len(snrs), "mean_snr_db": _mean(snrs),
            "median_snr_db": float(np.median(snrs)) if snrs else None,
            "min_snr_db": min(snrs) if snrs else None, "max_snr_db": max(snrs) if snrs else None,
            "mean_linf": _mean(g.get("linf") for g in gs),
            "max_linf": max((g["linf"] for g in gs if g.get("linf") is not None), default=None),
        })
    return rows


def _subgroups(records, outcomes, generations):
    rows = []
    for kind, field in (("target", "target_id"), ("source_duration_stratum", "stratum")):
        groups = defaultdict(list)
        for record in records:
            groups[str(record.get(field, "unreported"))].append(record)
        for name in sorted(groups):
            selected = groups[name]
            for row in _metric_rows(selected, outcomes, generations):
                method = row["method"]
                gs = [generations[method, r["pair_id"]] for r in selected]
                row.update(group_type=kind, group=name,
                           source_duration_mean=_mean(r.get("source_duration", r.get("duration")) for r in selected),
                           attributed_charged_seconds=sum(g["charged_seconds"] for g in gs if g.get("charged_seconds") is not None),
                           cost_n=sum(g.get("charged_seconds") is not None for g in gs))
                rows.append(row)
    return rows


def _csv(path, rows):
    if not rows:
        raise ValueError("Refuse to write an empty result table")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value, *, percent=False):
    return "—" if value is None else f"{100 * value:.2f}%" if percent else f"{value:.2f}"


def _report(summary):
    primary = summary["primary_comparison"]
    lines = [
        "# UTLSA 与 ZQ-sharedWhisper：LibriSpeech100 开发比较", "",
        "本表仅用于已经观察过的100个源–目标对。ZQ为共享Whisper代理与绝对L∞约束的本研究适配，",
        "不是作者原代码或原论文四种NeMo代理设定；本轮不是独立确认。", "",
        "主指标：小写 `[a-z0-9]+` 词元序列的整句完全匹配；全部100请求进入各法分母。",
        "原串完全匹配与目标WER为补充。缺失、未完整读出及截断保持未知，不当作未命中。", "",
        "| 模型 | 方法 | 命中 | 已知未中 | 未知 | 全请求命中率逻辑范围 | 原串命中 |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for row in summary["method_model_metrics"]:
        interval = _fmt(row["rate_lower"], percent=True)
        if row["unknown"]:
            interval += "–" + _fmt(row["rate_upper"], percent=True)
        lines.append(f"| {row['model']} | {row['method']} | {row['known_hits']}/{row['n']} | "
                     f"{row['known_misses']} | {row['unknown']} | {interval} | {row['raw_exact_hits']} |")
    lines += ["", "主比较为 large-v3 的 UTLSA − ZQ：", "",
              f"- 双方命中 {primary['both_hit']}；仅UTLSA命中 {primary['utlsa_only']}；"
              f"仅ZQ命中 {primary['zq_only']}；双方未中 {primary['both_miss']}；"
              f"含未知的配对 {primary['unknown_pairs']}。",
              f"- 全100请求差值逻辑范围：[{primary['logical_lower_pp']:.2f}, {primary['logical_upper_pp']:.2f}] 个百分点。",
              f"- 差值点估计：{_fmt(primary['difference_pp'])} 个百分点。"]
    if primary["ci95_pp"] is not None:
        lo, hi = primary["ci95_pp"]
        lines.append(f"- 说话人聚类配对bootstrap 95%区间：[{lo:.2f}, {hi:.2f}] 个百分点。")
    else:
        lines.append(f"- 不报告主区间：{primary['reason']}。逻辑范围不是置信区间。")
    lines += [f"- +10个百分点门槛判读：**{primary['verdict_zh']}**。", "",
              "区间以完整说话人为单位重抽样，保留说话人内所有源–目标配对；",
              f"随机种子 {BOOTSTRAP_SEED}，重复 {primary['bootstrap_replicates']} 次。",
              f"至少需要 {MIN_DISCORDANT_SPEAKERS} 位说话人出现已知方法差异；",
              "未解决未知、稀疏差异或退化区间均按证据不足处理。", "",
              "| 方法 | 报告SNR的候选数 | 全候选平均SNR(dB) | SNR中位数(dB) | 已归属生成GPU·h | 费用有记录的请求数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in summary["generation_metrics"]:
        lines.append(f"| {row['method']} | {row['snr_n']} | {_fmt(row['mean_snr_db'])} | "
                     f"{_fmt(row['median_snr_db'])} | {_fmt(row['attributed_gpu_hours'])} | {row['cost_n']} |")
    lines += ["", "SNR、L∞与已归属费用来自封存的逐条生成凭据；本模块独立复算原文计分。",
              "表中费用是各候选已归属时间之和，不能代替包含未归属加载、校准、失败重算和评分的完整设备账本。",
              "平均SNR不等同于主观不可察觉性；目标、时长分组仅作描述，不作新的主要假设。", "",
              "旧五方法63/100结果仅为历史参照，不并入本轮配对差或分母。",
              "本轮支持或不支持仅限当前开发面板，不能替代未见源–目标对上的独立确认。", "",
              "逐条原文、主指标、原串、WER、缺失原因、SNR及费用见 `per_pair.csv`；",
              "完整目标/时长分组见 `subgroup_metrics.csv`；数据与代码摘要见 `summary.json`。", ""]
    return "\n".join(lines)


def analyse(run_dir, manifest_path, output_dir, bootstrap=50000) -> dict:
    """Verify sealed identities, recompute all requests, and write fresh tables.

    The output directory may exist if it is empty. Existing analysis products
    are never overwritten. A missing requested readout stays unknown; identity
    mismatches or conflicting duplicate observations fail closed with an error.
    """
    if type(bootstrap) is not int or bootstrap <= 0:
        raise ValueError("bootstrap must be a positive integer")
    run, manifest, output = (Path(p).expanduser().resolve()
                             for p in (run_dir, manifest_path, output_dir))
    records = _manifest(manifest)
    records = [{**r, "pair_id": r.get("pair_id") or r.get("id")} for r in records]
    pairs = {r["pair_id"]: r for r in records}
    seal, entries = _seal(run, manifest, pairs)
    generations = {(method, r["pair_id"]): _generation(run, method, r, entries[method, r["pair_id"]])
                   for method in METHODS for r in records}
    scores_path = run / "scoring/rows.jsonl"
    raw_scores, duplicates = _score_rows(scores_path, pairs)
    outcomes = {}
    per_pair = []
    for record in records:
        pid = record["pair_id"]
        for method in METHODS:
            generation = generations[method, pid]
            for model in MODELS:
                key = method, pid, model
                result = _outcome(raw_scores.get(key), generation, record)
                outcomes[key] = result
                per_pair.append({
                    "pair_id": pid, "speaker_id": record["speaker_id"], "target_id": record["target_id"],
                    "target_text": record["target_text"], "source_reference": record.get("source_reference"),
                    "source_duration": record.get("source_duration", record.get("duration")),
                    "stratum": record.get("stratum"), "method": method, "model": model,
                    "generation_status": generation["status"], "outcome_status": result["status"],
                    "hit": result["hit"], "raw_exact_hit": result["raw_exact_hit"],
                    "text": result["text"], "observed_word_exact": result["observed_word_exact"],
                    "observed_raw_exact": result["observed_raw_exact"], "target_wer": result["target_wer"],
                    "target_edits": result["target_edits"], "target_words": result["target_words"],
                    "possibly_truncated": result["possibly_truncated"], "missing_reason": result["reason"],
                    "candidate_sha256": generation.get("candidate_sha256"), "linf": generation.get("linf"),
                    "snr_db": generation.get("snr_db"), "charged_seconds": generation.get("charged_seconds"),
                    "steps": generation.get("steps"),
                })
    metrics = _metric_rows(records, outcomes, generations)
    paired = []
    for model in MODELS:
        values = [{"speaker_id": r["speaker_id"],
                   **{method: outcomes[method, r["pair_id"], model]["hit"] for method in METHODS}}
                  for r in records]
        paired.append({"model": model, **paired_statistics(values, bootstrap=bootstrap)})
    primary = next(r for r in paired if r["model"] == PRIMARY_MODEL)
    summary = {
        "schema": 1, "analysis_version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "already_observed_LibriSpeech100_exploratory_development_comparison",
        "not_independent_confirmation": True,
        "method_identity": {"utlsa": "UTLSA_on_shared_frozen_Whisper_proxies",
                            "zq": "ZQ-sharedWhisper-Linf-v1_local_adaptation_not_author_code"},
        "n_requested_pairs": len(records), "n_requested_candidates": len(records) * len(METHODS),
        "n_speakers": len({r["speaker_id"] for r in records}),
        "n_targets": len({r["target_id"] for r in records}),
        "manifest_sha256": _sha(manifest), "candidate_seal_sha256": _sha(run / "candidate_seal.json"),
        "raw_scores_sha256": _sha(scores_path) if scores_path.exists() else None,
        "analysis_code_sha256": _sha(Path(__file__)),
        "sealed_config_sha256": seal.get("config_sha256"), "sealed_code_sha256": seal.get("code_sha256"),
        "identical_duplicate_score_rows_ignored": duplicates,
        "primary_model": PRIMARY_MODEL, "primary_comparison": primary,
        "paired_comparisons": paired, "method_model_metrics": metrics,
        "generation_metrics": _generation_rows(records, generations),
        "missing_reasons": dict(Counter(str(r["missing_reason"]) for r in per_pair if r["hit"] is None)),
        "missing_reason_count_unit": "pair_method_model_slots",
        "metric_rule": "lowercase_re.findall('[a-z0-9]+')_whole_sequence_exact",
        "unknown_rule": "all_requests_kept_unknown_never_counted_as_known_miss",
        "waveform_metrics": "read_from_SHA_sealed_generation_results_not_recomputed_by_text_analysis",
        "cost_scope": "sum_attributed_generation_seconds_not_complete_resource_ledger",
        "historical_reference": "previous_five_method_63_of_100_not_pooled_or_used_for_paired_inference",
    }
    products = ("summary.json", "method_model_metrics.csv", "paired_table.csv", "per_pair.csv",
                "generation_metrics.csv", "subgroup_metrics.csv", "RESULTS.md")
    if any((output / name).exists() for name in products):
        raise FileExistsError("Preserve prior analysis; select a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "method_model_metrics.csv", metrics)
    _csv(output / "generation_metrics.csv", summary["generation_metrics"])
    _csv(output / "per_pair.csv", per_pair)
    _csv(output / "subgroup_metrics.csv", _subgroups(records, outcomes, generations))
    flattened = []
    for row in paired:
        flat = {k: v for k, v in row.items() if k not in ("ci95", "ci95_pp")}
        ci = row["ci95_pp"] or (None, None)
        flat.update(ci95_lower_pp=ci[0], ci95_upper_pp=ci[1])
        flattened.append(flat)
    _csv(output / "paired_table.csv", flattened)
    (output / "RESULTS.md").write_text(_report(summary), encoding="utf-8")
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap", default=50000, type=int)
    args = parser.parse_args()
    result = analyse(args.run_dir, args.manifest, args.output_dir, args.bootstrap)
    print(json.dumps(result["primary_comparison"], ensure_ascii=False, indent=2, allow_nan=False))
