"""F3 (POST HOC, CPU; numpy+scipy -> envs/cvsec): re-watermarking equivalence on detection RATES.

Data: saved paired records (200 docs/model; copy/paraphrase/summarize; race and plain arms).
Per (model, op) cell, per model pooled over the three operations, and pooled over everything:
 * detection = inherited-key -ln p >= -ln(0.01) (the paper's alpha = 0.01 threshold);
 * paired race-minus-plain difference in detection rate; 90% CI by document bootstrap (5000, seed
   1729; pooled cells resample DOCUMENTS, keeping each document's operations together) and Wald;
 * TOST at margins 5 and 10 percentage points (equivalent iff the 90% CI is inside +-margin);
 * exact ties: documents whose race and plain -ln p are identical (and whose texts are identical);
 * surviving fraction of the inherited signal above the null mean 1:
     S = (mean_race - 1) / (mean_plain - 1), 90% two-sided paired-bootstrap CI (lower = 5th pct);
   also the reviewer's simplified form 1 + lower90(mean diff)/(mean_plain - 1).
usage: python f3_detect_equiv.py > f3_detect_equiv.json
"""
from __future__ import annotations

import glob
import json
import math
import sys

import numpy as np

RUN = "/path/to/scratch/tcwm_supplements/run-20260924-confirmatory-flex-v1"
LN10 = math.log(10)
THRESH = -math.log(0.01)
B, SEED = 5000, 1729


def load():
    data = {}
    for path in glob.glob(f"{RUN}/results/*/paired/offset-*/records.jsonl"):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["kind"] == "operation":
                data.setdefault(r["model"], {}).setdefault(r["op"], {}).setdefault(r["doc_id"], {})[r["arm"]] = \
                    (-LN10 * r["retain"]["log10_p"], r["text"])
    return data


def stats_for(race, plain, docs_idx):
    """race, plain: arrays shape (n_docs, n_ops); bootstrap over documents (rows)."""
    n, k = race.shape
    dr, dp = race >= THRESH, plain >= THRESH
    diff = (dr.astype(float) - dp.astype(float))
    obs = diff.mean()
    # Wald for paired proportions over all (doc, op) units, cluster-robust over documents
    per_doc = diff.mean(axis=1)
    se = per_doc.std(ddof=1) / math.sqrt(n)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    bd = diff[idx].mean(axis=(1, 2))
    lo, hi = np.quantile(bd, [0.05, 0.95])
    mr, mp = race.mean(), plain.mean()
    br, bp = race[idx].mean(axis=(1, 2)), plain[idx].mean(axis=(1, 2))
    S = (mr - 1) / (mp - 1)
    bS = (br - 1) / (bp - 1)
    dmean = race - plain
    bdm = dmean[idx].mean(axis=(1, 2))
    out = {"n_docs": n, "n_ops": k, "n_pairs": n * k,
           "plain_detect": int(dp.sum()), "race_detect": int(dr.sum()),
           "race_only": int((dr & ~dp).sum()), "plain_only": int((~dr & dp).sum()),
           "rate_diff": float(obs), "ci90_boot": [float(lo), float(hi)],
           "ci90_wald": [float(obs - 1.645 * se), float(obs + 1.645 * se)]}
    for m in (0.05, 0.10):
        out[f"tost_{int(m * 100)}pp_boot"] = bool(-m < lo and hi < m)
        out[f"tost_{int(m * 100)}pp_wald"] = bool(-m < out["ci90_wald"][0] and out["ci90_wald"][1] < m)
    out.update(plain_mean=float(mp), race_mean=float(mr), plain_excess_over_null=float(mp - 1),
               surviving_fraction=float(S), surviving_fraction_ci90=[float(np.quantile(bS, 0.05)),
                                                                    float(np.quantile(bS, 0.95))],
               surviving_fraction_reviewer_form=float(1 + np.quantile(bdm, 0.05) / (mp - 1)))
    return out


def main():
    data = load()
    res = {"cells": [], "pooled_model": [], "pooled_all": None}
    all_r, all_p = [], []
    for model in sorted(data):
        ops = sorted(data[model])
        docs = sorted(set.intersection(*[set(data[model][o]) for o in ops]))
        R = np.array([[data[model][o][d]["race"][0] for o in ops] for d in docs])
        P = np.array([[data[model][o][d]["plain"][0] for o in ops] for d in docs])
        for j, o in enumerate(ops):
            ties = sum(data[model][o][d]["race"][0] == data[model][o][d]["plain"][0] for d in docs)
            tie_text = sum(data[model][o][d]["race"][1] == data[model][o][d]["plain"][1] for d in docs)
            res["cells"].append({"model": model, "op": o, "exact_score_ties": f"{ties}/{len(docs)}",
                                 "identical_text_pairs": f"{tie_text}/{len(docs)}",
                                 **stats_for(R[:, [j]], P[:, [j]], docs)})
        res["pooled_model"].append({"model": model, "ops": ops, **stats_for(R, P, docs)})
        all_r.append(R)
        all_p.append(P)
    if len(all_r) == 2 and all_r[0].shape[0] == all_r[1].shape[0]:
        # different models use different documents; stack them as separate documents
        res["pooled_all"] = stats_for(np.vstack(all_r), np.vstack(all_p), None)
    json.dump(res, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
