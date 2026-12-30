"""F1 / F4 analysis (CPU; numpy+scipy -> envs/cvsec).  usage: python f_ab_analyze.py DIR [DIR ...]

Reads f_e1ab.py outputs. For every rewrite group (kind, op, arm, hop), setting (a) logged output
and (b) key-only regeneration, scorers bge and word-unigram Jaccard (for the structured suite also the
narrative-only views), splits all / regen-match / regen-mismatch: top-1 k/n with 95% CP, mean rank,
fraction p<=1/16 (= top-1), AUC, certificate d(CP-lower || 1/16), chi-square uniformity for nulls,
and the saved token detector (alpha=0.01) on the same rewrites, plus strict four-field success for
structured rewrites.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from e1_regen_analyze import jacc, rank0, summ, words


def narrative(text):
    try:
        from run_supplement import parse_report  # noqa: needs ../source on sys.path
    except Exception:
        parse_report = None
    if parse_report is None:
        try:
            obj = json.loads(text)
            return obj["narrative"] if isinstance(obj, dict) and isinstance(obj.get("narrative"), str) else text
        except Exception:
            return text
    rep = parse_report(text)
    return rep["narrative"] if rep is not None else text


def main():
    try:
        import common  # noqa: F401  (adds ../source to sys.path for the strict parser)
    except Exception:
        pass
    groups = defaultdict(list)
    meta = {"docs": 0, "match": 0}
    for d in map(Path, sys.argv[1:]):
        cands = {}
        for line in open(d / "candidates.jsonl", encoding="utf-8"):
            c = json.loads(line)
            cands[c["doc_id"]] = c
            meta["docs"] += 1
            meta["match"] += bool(c["regen_match"])
            suite = c["suite"]
        for line in open(d / "sims.jsonl", encoding="utf-8"):
            s = json.loads(line)
            c = cands[s["doc_id"]]
            structured = "sims_a_narr" in s
            rw = s["rewrite_text"]
            A = [c["stored_text"]] + c["decoy_texts"]
            B = [c["regen_text"]] + c["decoy_texts"]
            rec = {"match": c["regen_match"], "lp": s["retain_log10_p"],
                   "fields_ok": (s.get("task_fidelity") or {}).get("task_exact"),
                   "a_bge": rank0(s["sims_a"]), "b_bge": rank0(s["sims_b"]),
                   "a_jac": rank0([jacc(words(rw), words(t)) for t in A]),
                   "b_jac": rank0([jacc(words(rw), words(t)) for t in B])}
            if structured:
                nw = words(narrative(rw))
                rec.update(a_bge_narr=rank0(s["sims_a_narr"]), b_bge_narr=rank0(s["sims_b_narr"]),
                           a_jac_narr=rank0([jacc(nw, words(narrative(t))) for t in A]),
                           b_jac_narr=rank0([jacc(nw, words(narrative(t))) for t in B]))
            groups[(suite, s["kind"], s["op"], s["arm"], s["hop"])].append(rec)
    out = {**meta, "groups": []}
    for key, recs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        g = {"suite": key[0], "kind": key[1], "op": key[2], "arm": key[3], "hop": key[4]}
        fo = [r["fields_ok"] for r in recs if r["fields_ok"] is not None]
        if fo:
            g["four_field_success"] = f"{sum(fo)}/{len(recs)}"
        for split, sel in (("all", recs), ("match", [r for r in recs if r["match"]]),
                           ("mismatch", [r for r in recs if not r["match"]])):
            if not sel:
                continue
            g[split] = {}
            for col in [k for k in sel[0] if k[:2] in ("a_", "b_")]:
                g[split][col] = summ([r[col] for r in sel], [r["lp"] for r in sel] if col == "a_bge" else None)
        out["groups"].append(g)
    nulls = [r for k, v in groups.items() if k[1] == "null" for r in v]
    if nulls:
        out["pooled_null"] = {col: summ([r[col] for r in nulls]) for col in nulls[0] if col[:2] in ("a_", "b_")}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
