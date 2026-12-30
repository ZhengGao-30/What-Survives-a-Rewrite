"""F2 add-on (CPU; numpy+scipy -> envs/cvsec), written 2026-11-11 for the [y]/[z] placeholders.

[y]/[z] are setting-(b) bge top-1 counts over ALL 64 paired documents (paraphrase / copy, per arm).
f2_analyze.py only covers the 99 mismatched documents, so here, per F2 condition (dtype x GPU), each
paired document's rank is taken from the F2 regeneration when that document was regenerated in the
condition, and otherwise from E1-regen (analysis/e1_regen_sims.jsonl, sims_regen). Also reports the
same counts restricted to documents whose regeneration (F2 or E1-regen) reproduces the stored tokens.
usage: python f2_combine.py [--pool-gpus] e1_regen_sims.jsonl DIR [DIR ...] > f2_combined.json
(--pool-gpus: one condition per dtype, merging the GPUs the parts ran on; parts cover disjoint docs)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from e1_regen_analyze import rank0, summ


def main():
    args = sys.argv[1:]
    pool = args[0] == "--pool-gpus"
    if pool:
        args = args[1:]
    base = {}
    for l in open(args[0], encoding="utf-8"):
        r = json.loads(l)
        if r["suite"] == "paired" and r["kind"] == "saved":
            base[(r["doc_id"], r["op"], r["arm"])] = (rank0(r["sims_regen"]), bool(r["regen_match"]))
    conds = defaultdict(dict)
    for d in args[1:]:
        for l in open(Path(d) / "f2_rows.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["suite"] == "paired" and r["kind"] == "saved":
                cond = (r["dtype"], "pooled" if pool else r["gpu"])
                conds[cond][(r["doc_id"], r["op"], r["arm"])] = (rank0(r["sims_b_new"]), bool(r["now_match"]))
    out = {"e1_regen_only": {}, "conditions": []}
    for op in ("copy", "paraphrase", "summarize"):
        for arm in ("plain", "race"):
            ks = sorted(k for k in base if k[1] == op and k[2] == arm)
            out["e1_regen_only"][f"{op}/{arm}"] = {
                "all": summ([base[k][0] for k in ks]),
                "match_only": summ([base[k][0] for k in ks if base[k][1]])}
    for (dtype, gpu), rows in sorted(conds.items()):
        c = {"dtype": dtype, "gpu": gpu,
             "paired_docs_regenerated": len({k[0] for k in rows}),
             "paired_docs_regenerated_now_match": len({k[0] for k, v in rows.items() if v[1]}),
             "groups": {}}
        for op in ("copy", "paraphrase", "summarize"):
            for arm in ("plain", "race"):
                ks = sorted(k for k in base if k[1] == op and k[2] == arm)
                comb = [rows.get(k, base[k]) for k in ks]
                c["groups"][f"{op}/{arm}"] = {
                    "n_from_f2": sum(k in rows for k in ks),
                    "all64": summ([v[0] for v in comb]),
                    "match_only": summ([v[0] for v in comb if v[1]])}
        out["conditions"].append(c)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
