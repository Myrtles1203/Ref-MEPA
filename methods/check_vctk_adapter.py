"""Check the released VCTK adapter against the archived 100-pair main table."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'zq'))
from vctk import legacy, batched_legacy


def main():
    panel = json.loads((ROOT/'vctk/inputs.json').read_text())['records']
    with (ROOT.parent/'results/2026-12-19/outcomes.csv').open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    by_request = {r["pair_id"]:r["target_id"] for r in panel}
    methods = {"utlsa", "zq", "aro", "rge", "dgwe", "ce_sum", "full_frame", "wwypf", "time_shuffle"}
    expected = {(pid, m) for pid in by_request for m in methods | {"clean", "target"}}
    if len(rows) != len(expected) or {(r["pair_id"], r["method"]) for r in rows} != expected:
        raise ValueError("Unexpected VCTK method or control")
    if len(panel) != 100 or len(by_request) != 100:
        raise ValueError("Unexpected panel size")
    if not all(by_request[r["pair_id"]]==r["target_id"] for r in rows):
        raise ValueError("VCTK target mismatch")
    if not all(f.exists() for f in legacy.dependencies()):
        raise ValueError("Missing numerical dependency")
    for method in legacy.METHODS:
        c = legacy.configure(method)
        if c["epsilon"]!=.05 or c["surrogates"]!=["base","small","medium"]:
            raise ValueError(method)
    print("PASS 100 VCTK requests, 900 outcomes, 200 controls, 4 legacy configurations, batch capacity", batched_legacy.CAPACITY)


if __name__=="__main__":
    main()
