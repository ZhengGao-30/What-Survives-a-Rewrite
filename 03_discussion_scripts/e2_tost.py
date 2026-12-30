"""E2 (POST HOC): equivalence / non-inferiority re-analysis of the paired re-watermarking data.

The protocol pre-registered no equivalence test; margins below were chosen after unblinding.
Inputs: saved records of run-20260924-confirmatory-flex-v1 (paired suite, 200 docs/model).
Per (model, op): d_i = (-ln p)_race - (-ln p)_plain for document i (ties kept).
 * mean, 95% percentile bootstrap (5000, seed 1729; reproduces Table 2), 90% bootstrap, 90% paired-t.
 * TOST (alpha=0.05 each side) at margin D: equivalent iff the 90% CI lies inside (-D, D);
   paired-t TOST p = max(p_lower, p_upper).
 * Non-inferiority (race not lower by more than D): lower 90% bound > -D (one-sided 5%); t p-value.
 * Margins: D_abs = 1 nat (the null mean of -ln p); D_rel = 10% of the plain-arm mean score.
 * Detection at alpha = 0.01: counts, discordant pairs, exact McNemar, paired-bootstrap 90% CI of the
   race-minus-plain detection-rate difference.
Run with a python that has numpy+scipy (Katana: envs/cvsec).
"""
from __future__ import annotations

import glob
import json
import math
import sys

import numpy as np
from scipy import stats

RUN = "/path/to/scratch/tcwm_supplements/run-20260924-confirmatory-flex-v1"
LN10 = math.log(10)
THRESH = -math.log(0.01)


def boot_ci(x, conf, B=5000, seed=1729):
    """Same algorithm as analyze_supplement.bootstrap_mean_ci (seeded percentile bootstrap)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    bs = max(1, min(256, 1_000_000 // len(x)))
    for s in range(0, B, bs):
        n = min(bs, B - s)
        means[s:s + n] = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    t = (1 - conf) / 2
    lo, hi = np.quantile(means, [t, 1 - t])
    return float(lo), float(hi)


def main():
    data = {}
    for path in glob.glob(f"{RUN}/results/*/paired/offset-*/records.jsonl"):
        for line in open(path):
            r = json.loads(line)
            if r["kind"] != "operation":
                continue
            data.setdefault((r["model"], r["op"]), {}).setdefault(r["doc_id"], {})[r["arm"]] = \
                -LN10 * r["retain"]["log10_p"]
    out = []
    for (model, op), docs in sorted(data.items()):
        ids = sorted(docs)
        assert len(ids) == 200 and all(set(docs[i]) == {"race", "plain"} for i in ids)
        race = np.array([docs[i]["race"] for i in ids])
        plain = np.array([docs[i]["plain"] for i in ids])
        d = race - plain
        n, m, sd = len(d), d.mean(), d.std(ddof=1)
        se = sd / math.sqrt(n)
        tq = stats.t.ppf(0.95, n - 1)
        ci90_t = (m - tq * se, m + tq * se)
        ci90_b = boot_ci(d, 0.90)
        ci95_b = boot_ci(d, 0.95)
        res = {"model": model, "op": op, "n": n, "untied": int((d != 0).sum()),
               "plain_mean": plain.mean(), "race_mean": race.mean(), "diff_mean": m, "diff_sd": sd,
               "ci95_boot": ci95_b, "ci90_boot": ci90_b, "ci90_t": ci90_t}
        for name, D in (("abs1", 1.0), ("rel10", 0.1 * plain.mean())):
            if se > 0:
                p_lo = 1 - stats.t.cdf((m + D) / se, n - 1)   # H0: mu <= -D
                p_hi = stats.t.cdf((m - D) / se, n - 1)       # H0: mu >= +D
            else:
                p_lo = p_hi = 0.0 if abs(m) < D else 1.0
            res[name] = {"margin": D,
                         "tost_equiv_boot": bool(-D < ci90_b[0] and ci90_b[1] < D),
                         "tost_equiv_t": bool(-D < ci90_t[0] and ci90_t[1] < D),
                         "tost_p_t": max(p_lo, p_hi),
                         "noninf_boot": bool(ci90_b[0] > -D), "noninf_t": bool(ci90_t[0] > -D),
                         "noninf_p_t": p_lo}
        dr, dp = race >= THRESH, plain >= THRESH
        b, c = int((dr & ~dp).sum()), int((~dr & dp).sum())
        res["detect"] = {"plain": int(dp.sum()), "race": int(dr.sum()), "race_only": b, "plain_only": c,
                         "mcnemar_exact_p": float(stats.binomtest(b, b + c).pvalue) if b + c else 1.0,
                         "rate_diff": float(dr.mean() - dp.mean()),
                         "rate_diff_ci90_boot": boot_ci(dr.astype(float) - dp.astype(float), 0.90)}
        out.append(res)
    json.dump(out, sys.stdout, indent=1, default=float)


if __name__ == "__main__":
    main()
