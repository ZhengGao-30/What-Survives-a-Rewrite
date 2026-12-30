"""F2 analysis (CPU; numpy+scipy).  usage: python f2_analyze.py DIR [DIR ...] > f2_summary.json

Per regeneration condition (dtype x GPU): how many mismatched documents now reproduce the stored
tokens exactly; then setting-(b) identification with the NEW regeneration as candidate 0 for copy,
paraphrase, summary and 3-hop paraphrase (hops 1-3), bge and Jaccard, split now-match / still-diverge,
plus the null rewrites as calibration.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from e1_regen_analyze import jacc, rank0, summ, words


def main():
    rows = [json.loads(l) for d in sys.argv[1:] for l in open(Path(d) / "f2_rows.jsonl", encoding="utf-8")]
    out = {"conditions": []}
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[(r["dtype"], r["gpu"])].append(r)
    for (dtype, gpu), rs in sorted(by_cond.items()):
        docs = {}
        for r in rs:
            docs[(r["suite"], r["doc_id"])] = (r["now_match"], r["first_divergence"], r["first_e1_divergence"],
                                               r["orig_gpu_model"])
        cond = {"dtype": dtype, "gpu": gpu, "n_docs": len(docs),
                "now_match": sum(v[0] for v in docs.values()),
                "orig_gpu_models": sorted({str(v[3]) for v in docs.values()}),
                "median_first_divergence_new": sorted(v[1] for v in docs.values())[len(docs) // 2],
                "median_first_divergence_e1": sorted(v[2] for v in docs.values() if v[2] is not None)[len(docs) // 2]
                if docs else None, "groups": []}
        g = defaultdict(list)
        for r in rs:
            g[(r["suite"], r["kind"], r["op"], r["arm"], r["hop"])].append({
                "match": r["now_match"], "lp": r["retain_log10_p"],
                "bge": rank0(r["sims_b_new"]),
                "jac": rank0([jacc(words(r["rewrite_text"]), words(t))
                              for t in [r["new_regen_text"]] + r["decoy_texts"]])})
        for key, recs in sorted(g.items(), key=lambda kv: str(kv[0])):
            e = {"suite": key[0], "kind": key[1], "op": key[2], "arm": key[3], "hop": key[4]}
            for split, sel in (("all", recs), ("now_match", [x for x in recs if x["match"]]),
                               ("still_diverge", [x for x in recs if not x["match"]])):
                if sel:
                    e[split] = {"bge": summ([x["bge"] for x in sel], [x["lp"] for x in sel]),
                                "jac": summ([x["jac"] for x in sel])}
            cond["groups"].append(e)
        out["conditions"].append(cond)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
