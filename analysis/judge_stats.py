#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-as-judge summaries and significance against the default format.

Usage:   python analysis/export_judge.py   (collects results/*/judge*.json[l] into data/judge_export.json)
         python analysis/judge_stats.py
Input:   data/judge_export.json
Output:  data/judge_summary.csv                    mean score per model and format (four axes + mean)
         data/judge_significance_vs_default.csv   each TR format vs default (paired bootstrap + Holm)

Test: the same test example is scored in every format, so examples are paired. The example score is
the mean of the four axes. Both datasets are pooled (n = 400). 10,000 bootstrap resamples with the same
p definition as format_study.py. Holm correction over 4 models x 4 formats = 16 tests.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AXES = ["correctness", "relevance", "fluency_tr", "faithfulness"]
MODELS = ["gemma3_270m", "qwen3_0.6b", "gemma3_1b", "qwen3_1.7b"]


def paired_p(x, n_boot=10000, seed=12345):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    pos = 0.0
    for s in range(0, n_boot, 500):
        mb = x[rng.integers(0, len(x), size=(min(500, n_boot - s), len(x)))].mean(axis=1)
        pos += float((mb > 0).sum()) + 0.5 * float((mb == 0).sum())
    f = pos / n_boot
    return float(x.mean()), min(1.0, max(2 * min(f, 1 - f), 1.0 / n_boot))


def holm(ps):
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def load():
    J = json.loads((DATA / "judge_export.json").read_text(encoding="utf-8"))
    rows = []
    for run, v in J.items():
        _, model, ds, fmt, _, _ = run.split("__")
        for r in v["per_example"]:
            row = {"model": model, "dataset": ds, "format": fmt, "i": r["i"]}
            if r["scores"]:
                row.update(r["scores"])
                row["mean"] = float(np.mean([r["scores"][a] for a in AXES]))
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    d = load()
    summ = d.groupby(["model", "format"])[AXES + ["mean"]].mean()
    summ["n_valid"] = d.groupby(["model", "format"])["mean"].count()
    summ["n_attempted"] = d.groupby(["model", "format"]).size()
    summ.round(4).to_csv(DATA / "judge_summary.csv")
    res = []
    for m in MODELS:
        base = d[(d.model == m) & (d.format == "default")].set_index(["dataset", "i"])["mean"]
        for f in ["TR1", "TR2", "TR3", "TR4"]:
            t = d[(d.model == m) & (d.format == f)].set_index(["dataset", "i"])["mean"]
            j = pd.concat([t, base], axis=1, keys=["t", "b"]).dropna()
            diff = j.t - j.b
            mu, p = paired_p(diff)
            per_ds = " ".join(f"{diff.xs(ds, level=0).mean():.3f}" for ds in ["novus", "yudum"])
            res.append({"model": m, "format": f, "n_pairs": len(j), "diff_vs_default": round(mu, 4),
                        "diff_per_dataset": per_ds, "p": round(p, 4)})
    for r, ph in zip(res, holm([r["p"] for r in res])):
        r["p_holm"] = round(ph, 4)
    pd.DataFrame(res).to_csv(DATA / "judge_significance_vs_default.csv", index=False)
    print(summ.round(3).to_string())
    print(pd.DataFrame(res).to_string())


if __name__ == "__main__":
    main()
