"""F3, interim (local, CPU): what can be computed from analysis/e2_tost.json alone, which already holds
the DOCUMENT-LEVEL paired-bootstrap 90% CI of the race-minus-plain detection-rate difference per cell
(computed on Katana from the per-document records, 5000 resamples, seed 1729).

Per cell: TOST at 5 and 10 pp from that CI; exact ties = 200 - untied; the reviewer's surviving
fraction 1 + lower90(mean -ln p difference)/(plain mean - 1) using the saved doc-level bootstrap CI.
Pooled detection-rate CIs are computed from the 2x2 tables ASSUMING independent pairs (operations on
the same document are not independent): an approximation, superseded by f3_detect_equiv.py.
usage: python f3_from_e2.py analysis/e2_tost.json > analysis/f3_interim.json
"""
import json
import math
import sys

import numpy as np

cells = json.load(open(sys.argv[1]))
out = {"cells": [], "pooled_approx": []}


def table_ci(b, c, n, B=5000, seed=1729):
    """multinomial bootstrap of the paired difference from a 2x2 table (independent pairs)."""
    rng = np.random.default_rng(seed)
    x = rng.multinomial(n, [b / n, c / n, 1 - (b + c) / n], size=B)
    d = (x[:, 0] - x[:, 1]) / n
    lo, hi = np.quantile(d, [0.05, 0.95])
    est = (b - c) / n
    se = math.sqrt(max(0.0, (b + c) / n ** 2 - (b - c) ** 2 / n ** 3))
    return est, [float(lo), float(hi)], [est - 1.645 * se, est + 1.645 * se]


groups = {}
for r in cells:
    d = r["detect"]
    lo, hi = d["rate_diff_ci90_boot"]
    excess = r["plain_mean"] - 1
    out["cells"].append({
        "model": r["model"], "op": r["op"], "n": r["n"], "exact_score_ties": f"{r['n'] - r['untied']}/{r['n']}",
        "plain_detect": d["plain"], "race_detect": d["race"], "race_only": d["race_only"],
        "plain_only": d["plain_only"], "rate_diff": d["rate_diff"], "ci90_boot_doclevel": [lo, hi],
        "tost_5pp": bool(-0.05 < lo and hi < 0.05), "tost_10pp": bool(-0.10 < lo and hi < 0.10),
        "plain_excess_over_null": excess,
        "surviving_fraction_reviewer_form": 1 + r["ci90_boot"][0] / excess,
        "surviving_fraction_point": (r["race_mean"] - 1) / excess})
    for key in (r["model"], "ALL"):
        g = groups.setdefault(key, [0, 0, 0, 0, 0])
        g[0] += d["race_only"]; g[1] += d["plain_only"]; g[2] += r["n"]; g[3] += d["plain"]; g[4] += d["race"]
for key, (b, c, n, p, rr) in groups.items():
    est, cib, ciw = table_ci(b, c, n)
    out["pooled_approx"].append({"pool": key, "pairs": n, "plain_detect": p, "race_detect": rr,
                                 "race_only": b, "plain_only": c, "rate_diff": est,
                                 "ci90_boot_indep": cib, "ci90_wald_indep": ciw,
                                 "tost_5pp": bool(-0.05 < cib[0] and cib[1] < 0.05),
                                 "tost_10pp": bool(-0.10 < cib[0] and cib[1] < 0.10)})
json.dump(out, sys.stdout, indent=1)
