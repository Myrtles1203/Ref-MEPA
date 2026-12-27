#!/usr/bin/env python3
"""Recompute the 2026-12-26 study using the Python standard library."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from check_results import require, score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/2026-12-26"
METHODS = ("utlsa", "zq")
LEVELS = (4, 7, 10, 15, 20)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, key, n):
    mapping = {key(r): r for r in rows}
    require(len(mapping) == len(rows) == n, "Missing or duplicate record")
    return mapping


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(x, y):
    require(math.isclose(float(x), float(y), abs_tol=1e-9, rel_tol=1e-10), (x, y))


def wilson(k, n):
    z = statistics.NormalDist().inv_cdf(0.975)
    delta = z * math.sqrt(k * (1 - k/n) + z*z/4)
    return [100*(k + z*z/2 + sign*delta)/(n + z*z) for sign in (-1, 1)]


def main():
    for name, h in load("provenance.json")["sha256"].items():
        require(digest(DATA / name) == h, name)
    for line in (DATA / "MODELSCOPE_SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if name.startswith("analysis/") and (DATA / Path(name).name).is_file():
            require(digest(DATA / Path(name).name) == h, name)
    project = ROOT / "methods/native_snr/project"
    snapshot = json.loads((project.parent / "original_code_snapshot.json").read_text())
    for name, h in snapshot['files'].items():
        if name.startswith("zqbench/") or name in ("configs/curve.json","configs/curve_selection.json","scripts/design_curve.py"):
            require(digest(project / name) == h, name)
    seal = load("candidate_seal.json")
    require(digest(DATA / "requests.json") == seal["manifest_sha256"] == digest(project / "data/curve.json"), "Input manifest")
    require(digest(DATA / "protocol.json") == seal["config_sha256"] == digest(project / "configs/curve.json"), "Config")
    records = index(load("requests.json")["records"], lambda r:r["pair_id"], 150)
    expected = {(i,m) for i in records for m in METHODS}
    def key(r):
        return r["pair_id"], r["method"]
    def slot(r):
        return r["source_id"] + "-snr%02d" % int(r["level"]), r["method"]
    scores = index([json.loads(s) for s in (DATA / "heldout_scores.jsonl").read_text().splitlines()], key, 300)
    audio = index(table("audio_index.csv"), key, 300)
    replay = index(load("replay.json")["records"], key, 300)
    candidates = index(seal["entries"], key, 300)
    checked = index(table("waveform_recheck.csv"), key, 300)
    metrics = index(table("measurements.csv"), slot, 300)
    for mapping in (scores, audio, replay, candidates, checked, metrics):
        require(set(mapping) == expected, "Candidate key coverage")
    pairs = index(table("paired.csv"), lambda r:r["source_id"] + "-snr%02d" % int(r["level_db"]), 150)
    hits, gaps = {}, []
    for k in sorted(expected):
        pid, m = k
        rec, s, c, a, x = records[pid], scores[k], candidates[k], audio[k], metrics[k]
        require(c["terminal"] and c["status"] == s["status"] == x["status"] == "complete", k)
        require(s["model"] == "large-v3" and seal["created_utc"] < s["scored_utc"] and not s["possibly_truncated"], k)
        require(c["candidate_sha256"] == a["candidate_sha256"] == s["candidate_sha256"] == x["wav_sha256"] == replay[k]["candidate_sha256"], k)
        require(a["source_sha256"] == rec["source_sha256"] and a["target_audio_sha256"] == rec["target_audio_sha256"], k)
        require(all(s[z] == replay[k][z] for z in ("text", "token_ids", "possibly_truncated")), k)
        result = score(s["text"], rec["target_text"])
        hits[k] = result["hit"]
        label = "ref_mepa" if m == "utlsa" else "zq"
        require(str(hits[k]) == x["hit"] == pairs[pid][label+"_hit"] and hits[k] == replay[k]["hit"], k)
        require(s["text"].strip() == pairs[pid][label+"_text"] and rec["target_text"] == pairs[pid]["target"], k)
        require(int(x["gradients"]) == 6000 and int(x["steps"]) == (2000 if m=="utlsa" else 1000), k)
        close(result["wer"], x["target_wer"])
        for f in ("snr_db", "stoi", "target_wer"):
            close(pairs[pid][label + "_" + f], x[f])
        gap = abs(float(pairs[pid]["ref_mepa_snr_db"]) - float(pairs[pid]["zq_snr_db"]))
        close(gap, pairs[pid]["abs_snr_gap_db"])
        for f in ("stoi", "linf", "snr_db"):
            close(checked[k][f], x[f])
        require(float(x["linf"]) < 0.0500001 and abs(float(x["snr_db"])-rec["snr_target_db"])<0.0005, k)
    summary = index(load("summary.json"), lambda r:r["target_db"], 5)
    exported = index(table("summary.csv"), lambda r:int(r["target_db"]), 5)
    tests = index(table("paired_mcnemar_exploratory.csv"), lambda r:int(r["snr_db"]), 5)
    probs = {}
    panel = None
    for t in LEVELS:
        r, test = summary[t], tests[t]
        require(set(exported[t]) == set(r), (t, "summary columns"))
        for name, value in r.items():
            if value is None:
                require(not exported[t][name], (t, name))
            else:
                close(exported[t][name], value)
        close(r["difference_pp"], test["difference_pp"])
        require(int(test["n_pairs"]) == r["n_pairs"] and int(test["holm_family_size"]) == len(LEVELS), t)
        ids = [i for i, row in records.items() if row["snr_target_db"] == t]
        sources = {(records[i]["source_pair_id"],records[i]["target_id"]) for i in ids}
        if panel is None:
            panel = sources
        n = len(ids)
        require(sources == panel and n == len(sources) == len({records[i]["speaker_id"] for i in ids}) == r["n_pairs"] == 30, t)
        cells = Counter((hits[i,"utlsa"], hits[i,"zq"]) for i in ids)
        for tag, truth in zip(("both","ref_only","zq_only","neither"), ((1,1),(1,0),(0,1),(0,0))):
            require(cells[truth] == r[tag] == int(test[tag]), (t,tag))
            for i in ids:
                if (hits[i,"utlsa"], hits[i,"zq"]) == truth:
                    require(pairs[i]["outcome"] == tag, (i,tag))
        for m in METHODS:
            k = sum(hits[i,m] for i in ids)
            require(k == r[m+"_hits"], t)
            close(100*k/n, r[m+"_rate_pct"])
            lo, hi = wilson(k,n)
            close(lo, r[m+"_ci_low"])
            close(hi, r[m+"_ci_high"])
            for raw, field in (("stoi","mean_stoi"), ("snr_db","measured_db")):
                close(statistics.mean(float(metrics[i,m][raw]) for i in ids), r[m+"_"+field])
        gap = max(abs(float(metrics[i,"utlsa"]["snr_db"])-float(metrics[i,"zq"]["snr_db"])) for i in ids)
        close(gap, r["max_pair_gap_db"])
        gaps.append(gap)
        a,b = cells[1,0],cells[0,1]
        close((a-b)*100/n, r["difference_pp"])
        d = a+b
        probs[t] = min(1.,2*sum(math.comb(d,k) for k in range(min(a,b)+1))/2**d)
        if d:
            close(probs[t], test["mcnemar_two_sided_exact_p"])
        else:
            require(not test["mcnemar_two_sided_exact_p"] and not test["holm_adjusted_p"], t)
        print(f"{t:2} dB   Ref-MEPA {r['utlsa_hits']:2}/{n}   ZQ {r['zq_hits']:2}/{n}")
    prev = 0
    for rank,t in enumerate(sorted(probs,key=probs.get)):
        prev = max(prev,min(1.,(len(probs)-rank)*probs[t]))
        if tests[t]["holm_adjusted_p"]:
            close(prev,tests[t]["holm_adjusted_p"])
    for row in table("method_cost_quality.csv"):
        selected = [r for r in metrics.values() if r["method"]==row["method"] and row["snr_db"] in ("all",r["level"])]
        success = [r for r in selected if r["hit"]=="True"]
        require(len(selected)==int(row["n"]) and len(success)==int(row["hits"]),row["method"])
        require(len({r["source_id"] for r in success})==int(row["distinct_sources_with_hit"]),row["method"])
        close(sum(float(r["seconds"]) for r in selected)/3600,row["charged_gpu_hours"])
        for name in ("stoi","target_wer"):
            close(statistics.mean(float(r[name]) for r in selected), row["mean_" + name])
        close(sum(int(r["gradients"]) for r in selected), row["gradients_total"])
        close(100*len(success)/len(selected), row["rate_pct"])
    examples = json.loads((ROOT/"examples/cases.json").read_text())
    require(len({e["pair_id"] for e in examples})==len(examples)==8,"case count")
    for e in examples:
        pid = e["pair_id"]
        require(e["outcome"]==pairs[pid]["outcome"] and e["target"]==records[pid]["target_text"],pid)
        for label,m,field in [("source","utlsa","source"),("target_audio","utlsa","target_audio"),
                              ("ref_mepa","utlsa","candidate"),("zq","zq","candidate")]:
            require(digest(ROOT/"examples"/e[label+"_path"])==audio[pid,m][field+"_sha256"],pid)
            if field=="candidate":
                require(e[label+"_text"]==scores[pid,m]["text"].strip(),pid)
    print(f"PASS  300 held-out scores and replays, 150 pairs, 8 audio examples, max paired gap {max(gaps):.8f} dB")


if __name__ == "__main__":
    main()
