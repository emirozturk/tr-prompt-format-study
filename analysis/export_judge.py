#!/usr/bin/env python3
"""
Collect the judge scores of all scored runs into data/judge_export.json.

Usage:  python analysis/export_judge.py
Input:  results/<run>/judge.json (summary) and results/<run>/judge.partial.jsonl (per-example scores)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "data" / "judge_export.json"

export = {}
for run in sorted(RES.iterdir()):
    summ, part = run / "judge.json", run / "judge.partial.jsonl"
    if not (run.is_dir() and summ.exists() and part.exists()):
        continue
    rows = [json.loads(line) for line in part.read_text(encoding="utf-8").splitlines() if line.strip()]
    export[run.name] = {"summary": json.loads(summ.read_text(encoding="utf-8")), "per_example": rows}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(export, ensure_ascii=False), encoding="utf-8")
print(f"{len(export)} runs -> {OUT}")
