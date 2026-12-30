"""E3: Table 6 under one key model (63-bit key, I(K1;Y) <= 63 ln 2 = 43.67 nats). CPU only.

Reads tcwm/results/appendix_<model>.json (a3_removal rows: edit_rate, m_mean, n_mean,
priced_budget_nats, evidence_nats, detect_rate_1e6, certified_nats; I_YK1_nats = H_path).
Corollary 3 floor on retained key information after m random substitutions:
    floor = [ I - m log(e n V / m) ]_+
with I = H_path (as printed in the paper) or I = min(H_path, 63 ln 2) (63-bit key model).
Also solves m log(e n V / m) = 43.67 for m (bisection) to give the edit count/rate at
which the floor becomes vacuous.
"""
from __future__ import annotations

import json
import math
import sys

CAP = 63 * math.log(2)
MODELS = {"llama-3.2-3b-instruct": 128256, "qwen3-1.7b": 151936, "qwen3-4b": 151936}
BASE = "/path/to/scratch/tcwm/results/appendix_{}.json"


def price(m, n, V):
    return m * math.log(math.e * n * V / m) if m > 0 else 0.0


def solve(target, n, V):
    lo, hi = 1e-9, n
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if price(mid, n, V) < target else (lo, mid)
    return (lo + hi) / 2


def main():
    out = {}
    for model, V in MODELS.items():
        d = json.load(open(BASE.format(model)))
        H = d["I_YK1_nats"]
        I63 = min(H, CAP)
        rows = []
        for r in d["a3_removal"]:
            p = r["priced_budget_nats"]
            rows.append({"edit_rate": r["edit_rate"], "m": r["m_mean"], "n": r["n_mean"],
                         "priced": p, "priced_recomputed": price(r["m_mean"], r["n_mean"], V),
                         "floor_Hpath": max(0.0, H - p), "floor_63bit": max(0.0, I63 - p),
                         "evidence": r["evidence_nats"], "detect_1e6": r["detect_rate_1e6"],
                         "certified_nats": r["certified_nats"], "n_trials": r["n_trials"]})
        n = d["a3_removal"][0]["n_mean"]
        m63, mH = solve(I63, n, V), solve(H, n, V)
        out[model] = {"n_docs": d["n_docs"], "H_path": H, "I_63bit": I63, "vocab": V, "rows": rows,
                      "vacuous_at_m_63bit": m63, "vacuous_at_rate_63bit": m63 / n,
                      "vacuous_at_m_Hpath": mH, "vacuous_at_rate_Hpath": mH / n}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
