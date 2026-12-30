"""E1-regen, stage 2 (CPU; numpy+scipy -> envs/cvsec).
usage: python e1_regen_analyze.py e1_regen_sims.jsonl > e1_regen_summary.json

Candidate 0 = REGENERATED true-key text; 1..15 = decoy-key texts (all 16 generated the same way).
Rank of the true key r in 1..16 (ties count half), exact p = r/16, top-1 = (r == 1).
Scorers: bge cosine (sims_regen) and word-unigram Jaccard on the same texts.
Splits: all / regen tokens == stored tokens / regen != stored.
Certificate: d(TPR || 1/16) in nats with TPR at its 95% Clopper-Pearson lower bound
(R_ret >= d(TPR||FPR), detector inequality; capped at ln 16 = 2.77 by design).
Null: rewrites of an unrelated key's text ranked against the same 16 candidates.
Consistency: CPU-recomputed sims for the stored-text candidate set vs the original GPU sims.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

K = 16
THRESH = -math.log(0.01)


def rank0(s):
    s = np.asarray(s, float)
    return 1 + float((s[1:] > s[0]).sum()) + 0.5 * float((s[1:] == s[0]).sum())


def words(t):
    return set(re.findall(r"\w+", t.lower()))


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def cp(k, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else stats.beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a, k + 1, n - k)
    return [float(lo), float(hi)]


def bkl(p, q=1 / K):
    if p <= q:
        return 0.0
    f = lambda x, y: 0.0 if x == 0 else x * math.log(x / y)
    return f(p, q) + f(1 - p, 1 - q)


def summ(ranks, lp=None):
    r = np.asarray(ranks, float)
    n = len(r)
    if n == 0:
        return None
    k = int((r == 1).sum())
    ci = cp(k, n)
    out = {"n": n, "top1": k, "top1_rate": k / n, "top1_cp95": ci, "mean_rank": float(r.mean()),
           "frac_p_le_1_16": float((r / K <= 1 / K).mean()), "mean_auc": float(((K - r) / (K - 1)).mean()),
           "cert_nats_cp_lower": bkl(ci[0])}
    if n >= 32:
        obs = np.bincount(np.clip(np.ceil(r).astype(int), 1, K), minlength=K + 1)[1:]
        out["uniform_chi2_p"] = float(stats.chisquare(obs).pvalue)
    if lp is not None:
        nl = -math.log(10) * np.asarray([x for x in lp if x is not None])
        if len(nl):
            out["token_detect"] = int((nl >= THRESH).sum())
            out["token_mean_neglnp"] = float(nl.mean())
    return out


def main():
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    groups = defaultdict(list)
    maxdiff, docs = 0.0, {}
    for r in rows:
        docs[(r["suite"], r["doc_id"])] = r["regen_match"]
        maxdiff = max(maxdiff, float(np.max(np.abs(np.asarray(r["sims_stored_cpu"]) - np.asarray(r["sims_gpu"])))))
        ww = words(r["rewrite_text"])
        cand_regen = [words(r["regen_text"])] + [words(t) for t in r["decoy_texts"]]
        cand_stored = [words(r["stored_text"])] + [words(t) for t in r["decoy_texts"]]
        rec = {"bge": rank0(r["sims_regen"]), "lex": rank0([jacc(ww, w) for w in cand_regen]),
               "bge_stored": rank0(r["sims_stored_cpu"]), "lex_stored": rank0([jacc(ww, w) for w in cand_stored]),
               "lp": r["retain_log10_p"], "match": r["regen_match"]}
        if r["kind"] == "null_upstream":
            key = ("null", "upstream-itself", None, None)
        elif r["kind"] == "null":
            key = ("null", f"{r['suite']}:{r['op']}", r["arm"], r["hop"])
        else:
            key = ("saved", f"{r['suite']}:{r['op']}", r["arm"], r["hop"])
        groups[key].append(rec)
    n_match = sum(docs.values())
    out = {"n_docs": len(docs), "regen_match_docs": n_match, "regen_mismatch_docs": len(docs) - n_match,
           "max_abs_diff_cpu_vs_gpu_sims_stored_set": maxdiff, "groups": []}

    def block(recs):
        res = {}
        for split, sel in (("all", recs), ("match", [x for x in recs if x["match"]]),
                           ("mismatch", [x for x in recs if not x["match"]])):
            res[split] = {"bge": summ([x["bge"] for x in sel], [x["lp"] for x in sel]),
                          "lex": summ([x["lex"] for x in sel]),
                          "bge_stored_candidate": summ([x["bge_stored"] for x in sel]),
                          "lex_stored_candidate": summ([x["lex_stored"] for x in sel])}
        return res

    for key, recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        out["groups"].append({"kind": key[0], "op": key[1], "arm": key[2], "hop": key[3], **block(recs)})
    out["pooled_null_rewrites"] = block([x for k, v in groups.items() if k[0] == "null" and k[1] != "upstream-itself"
                                         for x in v])
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
