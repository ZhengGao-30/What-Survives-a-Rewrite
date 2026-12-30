"""E1 analysis (CPU; needs numpy+scipy -> Katana envs/cvsec).

usage: python e1_analyze.py RESULT_DIR [RESULT_DIR ...] > e1_summary.json
Each RESULT_DIR holds sims.jsonl + candidates.jsonl from e1_decoys.py.

For every rewrite, the 16 candidates (0 = true key, 1..15 = decoy keys) are ranked by cosine
similarity (bge) to the rewrite; rank of the true key r in 1..16 (ties count half), exact
p = r/16 under the null that the rewrite carries no information about which key generated
A's text (the decoy keys are drawn from the same key law). AUC = (16 - r)/15.
Lexical baseline: word-unigram Jaccard instead of cosine.
Null rows: rewrite of an unrelated key's output; rank of the TRUE key should be uniform.
Token detector: saved -ln p of the same rewrite under the true key; detection at alpha = 0.01.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

THRESH = -math.log(0.01)
K = 16


def rank_of_true(s):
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


def bkl(p, q):
    """Binary KL d(p||q) in nats (the detector-inequality lower bound on retention)."""
    f = lambda x, y: 0.0 if x == 0 else x * math.log(x / y)
    return f(p, q) + f(1 - p, 1 - q) if p > q else 0.0


def summarize(rows):
    n = len(rows)
    r = np.array([x["rank"] for x in rows])
    rl = np.array([x["rank_lex"] for x in rows])
    top1 = int((r == 1).sum())
    out = {"n": n, "top1": top1, "top1_rate": top1 / n, "top1_cp95": cp(top1, n),
           "mean_rank": float(r.mean()), "frac_p_le_1_16": float((r / K <= 1 / K).mean()),
           "frac_rank_le_2": float((r <= 2).mean()), "mean_auc": float(((K - r) / (K - 1)).mean()),
           "bkl_lower_nats_at_cp_lower": bkl(cp(top1, n)[0], 1 / K),
           "lex_top1_rate": float((rl == 1).mean()), "lex_mean_rank": float(rl.mean()),
           "uniform_rank_chi2_p": None}
    ints = np.clip(np.ceil(r).astype(int), 1, K)
    if n >= 32:
        obs = np.bincount(ints, minlength=K + 1)[1:]
        out["uniform_rank_chi2_p"] = float(stats.chisquare(obs).pvalue)
    lp = [x["retain_log10_p"] for x in rows if x["retain_log10_p"] is not None]
    if lp:
        nl = -math.log(10) * np.array(lp)
        out.update(token_detect=int((nl >= THRESH).sum()), token_detect_rate=float((nl >= THRESH).mean()),
                   token_mean_neglnp=float(nl.mean()))
    return out


def main():
    groups = defaultdict(list)
    repro, divs, ndoc, cand_collide, upstream_null = [], [], 0, 0, []
    for d in sys.argv[1:]:
        d = Path(d)
        suite = d.parent.name
        cands = {}
        for line in open(d / "candidates.jsonl", encoding="utf-8"):
            c = json.loads(line)
            ndoc += 1
            cands[c["doc_id"]] = [words(x["text"]) for x in c["candidates"]]
            repro.append(bool(c["candidates"][0]["regen_tokens_match_saved"]))
            divs.append(c["candidates"][0].get("regen_first_divergence"))
            toks = [tuple(x["tokens"]) for x in c["candidates"]]
            cand_collide += len(toks) - len(set(toks))
            upstream_null.append({"rank": rank_of_true(c["null_sims_to_cands"]),
                                  "rank_lex": rank_of_true([jacc(words(c["null_text"]), w)
                                                            for w in cands[c["doc_id"]]]),
                                  "retain_log10_p": None})
        for line in open(d / "sims.jsonl", encoding="utf-8"):
            s = json.loads(line)
            ww = words(s["rewrite_text"])
            row = {"rank": rank_of_true(s["sims"]),
                   "rank_lex": rank_of_true([jacc(ww, w) for w in cands[s["doc_id"]]]),
                   "retain_log10_p": s["retain_log10_p"]}
            groups[(suite, s["kind"], s["op"], s["arm"], s["hop"])].append(row)
    out = {"n_docs": ndoc, "true_key_regen_matches_saved": f"{sum(repro)}/{len(repro)}",
           "regen_first_divergence_token": {"median": float(np.median([x for x in divs if x is not None])) if any(x is not None for x in divs) else None,
                                            "values": divs},
           "identical_candidate_token_sequences": cand_collide,
           "null_upstream_itself": summarize(upstream_null), "groups": []}
    for key, rows in sorted(groups.items(), key=lambda kv: str(kv[0])):
        out["groups"].append({"suite": key[0], "kind": key[1], "op": key[2], "arm": key[3], "hop": key[4],
                              **summarize(rows)})
    for kind in ("saved", "null"):
        rows = [r for k, v in groups.items() if k[1] == kind for r in v]
        if rows:
            out[f"pooled_{kind}"] = summarize(rows)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
