"""E1b analysis (CPU; numpy+scipy). usage: python e1b_analyze.py RESULT_DIR [...] > e1b_summary.json

Identification: candidates whose strictly parsed field tuple equals the rewrite's tuple form
the match set S; the key is chosen uniformly from S (seeded draw; ties reported). Empty S or
an unparseable rewrite is a failure. 'expected' = mean 1[true in S]/|S| (tie-break averaged).
Field preservation: rewrite tuple == true-key upstream tuple (all attempts in denominator).
Token detector: -ln p of the rewrite under the true key, alpha = 0.01; the false-positive rate
is checked with the 15 decoy keys on the same rewrites.
Entropy: per document, the 16 key-specific tuples (invalid outputs pooled as one category);
number of distinct tuples, plug-in entropy (nats, capped at ln 16 = 2.77), and the decoy match
rate with the true tuple (= chance level of exact-match identification).
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

THRESH = -math.log(0.01)
FIELDS = ("organizer", "city", "year", "attendees")
MENU = {"organizer": {"Alder Society", "Birch Institute", "Cedar Council", "Maple Trust"},
        "city": {"Adelaide", "Bristol", "Calgary", "Dunedin", "Leeds", "Perth"}}


def tup(f):
    return None if f is None else tuple(f[k] for k in FIELDS)


def in_menu(f):
    return f is not None and f["organizer"] in MENU["organizer"] and f["city"] in MENU["city"] \
        and 2001 <= f["year"] <= 2025 and 31 <= f["attendees"] <= 250


def cp(k, n, conf=0.95):
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else stats.beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a, k + 1, n - k)
    return [float(lo), float(hi)]


def main():
    rows = [json.loads(l) for d in sys.argv[1:] for l in open(Path(d) / "keyfacts.jsonl", encoding="utf-8")]
    rows.sort(key=lambda r: r["doc_id"])
    rng = random.Random(0)
    n = len(rows)
    ent, distinct, decoy_match, valid_up, menu_ok, up_det = [], [], [], 0, 0, 0
    per_field_distinct = {k: [] for k in FIELDS}
    arms = {}
    for r in rows:
        tuples = [tup(c["facts"]) for c in r["candidates"]]
        t0 = tuples[0]
        valid_up += t0 is not None
        menu_ok += in_menu(r["candidates"][0]["facts"])
        up_det += -math.log(10) * r["candidates"][0]["score"]["true"] >= THRESH
        cats = Counter("INVALID" if t is None else t for t in tuples)
        p = np.array(list(cats.values())) / len(tuples)
        ent.append(float(-(p * np.log(p)).sum()))
        distinct.append(len(cats))
        for i, k in enumerate(FIELDS):
            per_field_distinct[k].append(len({"INVALID" if t is None else t[i] for t in tuples}))
        if t0 is not None:
            decoy_match.append(sum(t == t0 for t in tuples[1:]) / (len(tuples) - 1))
        for w in r["rewrites"]:
            a = arms.setdefault(w["arm"], {"n": 0, "parse": 0, "preserved": 0, 
                                           "fields_correct": 0, "id_real": 0, "id_expected": 0.0, "ties": 0,
                                           "match_set_sizes": [], "neglnp": [], "det": 0, "fp": 0, "fp_n": 0})
            tw = tup(w["facts"])
            a["n"] += 1
            a["parse"] += tw is not None
            # preservation relative to the input the rewriter saw (true-key upstream for plain/race,
            # null-key upstream for the null arm)
            src = t0 if w["arm"] != "null-plain" else tup(r["null_facts"])
            if tw is not None and src is not None:
                a["fields_correct"] += sum(x == y for x, y in zip(tw, src))
                a["preserved"] += tw == src
            S = [i for i, t in enumerate(tuples) if tw is not None and t == tw]
            a["match_set_sizes"].append(len(S))
            if S:
                a["id_expected"] += (0 in S) / len(S)
                a["ties"] += (0 in S and len(S) > 1)
                a["id_real"] += rng.choice(S) == 0
            nl = -math.log(10) * w["score"]["true"]
            a["neglnp"].append(nl)
            a["det"] += nl >= THRESH
            a["fp"] += sum(-math.log(10) * x >= THRESH for x in w["score"]["decoys"])
            a["fp_n"] += len(w["score"]["decoys"])
    out = {"n_docs": n, "upstream_valid_json": valid_up, "upstream_in_menu": menu_ok,
           "upstream_token_detect": up_det,
           "distinct_tuples_per_doc": {"mean": float(np.mean(distinct)), "median": float(np.median(distinct)),
                                       "min": int(min(distinct)), "max": int(max(distinct))},
           "plugin_entropy_nats_per_doc": {"mean": float(np.mean(ent)), "median": float(np.median(ent))},
           "per_field_distinct_mean": {k: float(np.mean(v)) for k, v in per_field_distinct.items()},
           "decoy_matches_true_tuple_rate": float(np.mean(decoy_match)) if decoy_match else None,
           "arms": {}}
    for arm, a in arms.items():
        m = a["n"]
        out["arms"][arm] = {"n": m, "parse_ok": a["parse"], "preserved_all4": a["preserved"],
                            "preserved_cp95": cp(a["preserved"], m),
                            "mean_fields_correct": a["fields_correct"] / m,
                            "id_realized": a["id_real"], "id_realized_rate": a["id_real"] / m,
                            "id_realized_cp95": cp(a["id_real"], m),
                            "id_expected_rate": a["id_expected"] / m, "true_in_match_set_with_ties": a["ties"],
                            "mean_match_set_size": float(np.mean(a["match_set_sizes"])),
                            "empty_match_set": int(sum(s == 0 for s in a["match_set_sizes"])),
                            "token_detect": a["det"], "token_detect_rate": a["det"] / m,
                            "token_detect_cp95": cp(a["det"], m),
                            "token_mean_neglnp": float(np.mean(a["neglnp"])),
                            "token_fpr_decoy_keys": a["fp"] / max(1, a["fp_n"])}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
