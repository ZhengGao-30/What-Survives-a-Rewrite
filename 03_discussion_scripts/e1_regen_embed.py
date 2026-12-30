"""E1-regen, stage 1 (CPU): re-embed E1 candidates with the REGENERATED true-key text.

A real verifier holds only (key, prompt, model) and must regenerate A's text. e1_decoys.py
saved that regeneration (candidates[0].regen_text), the 15 decoy texts and every rewrite.
This script re-embeds, on CPU and in one pass so that all vectors share one numeric path:
  candidate 0 = regen_text (true key, regenerated), candidates 1..15 = saved decoy texts,
  plus the stored true-key text (for a consistency check against the original GPU sims),
  every saved rewrite (copy/paraphrase/summary; 3-hop paraphrase) and every null rewrite.
Output: one JSON line per rewrite with bge cosine similarities to the 16 regen-based candidates
(sims_regen), to the stored-text candidate set (sims_stored_cpu), and the original GPU sims.
usage: python e1_regen_embed.py OUT.jsonl RESULT_DIR [RESULT_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import Embedder

KEEP_OPS = {"copy", "paraphrase", "summarize"}   # translate excluded (English embedder)


def main():
    import torch
    torch.set_num_threads(4)
    out_path = Path(sys.argv[1])
    emb = Embedder()
    assert emb.device == "cpu", "E1-regen embedding is meant to run on CPU"
    rows = []
    for d in map(Path, sys.argv[2:]):
        suite = d.parent.name
        sims = {}
        for line in open(d / "sims.jsonl", encoding="utf-8"):
            s = json.loads(line)
            if s["op"] in KEEP_OPS:
                sims.setdefault(s["doc_id"], []).append(s)
        for line in open(d / "candidates.jsonl", encoding="utf-8"):
            c = json.loads(line)
            c0 = c["candidates"][0]
            rw = sims.get(c["doc_id"], [])
            texts = ([c0["regen_text"], c0["text"]] + [x["text"] for x in c["candidates"][1:]]
                     + [c["null_text"]] + [s["rewrite_text"] for s in rw])
            v = emb(texts)
            regen, stored, decoys, null_up, rv = v[0], v[1], v[2:17], v[17], v[18:]
            cand_regen = np.vstack([regen, decoys])
            cand_stored = np.vstack([stored, decoys])
            base = {"suite": suite, "doc_id": c["doc_id"], "regen_match": bool(c0["regen_tokens_match_saved"]),
                    "regen_first_divergence": c0.get("regen_first_divergence"),
                    "regen_text": c0["regen_text"], "stored_text": c0["text"],
                    "decoy_texts": [x["text"] for x in c["candidates"][1:]]}
            rows.append({**base, "kind": "null_upstream", "op": None, "arm": None, "hop": None,
                         "rewrite_text": c["null_text"], "retain_log10_p": None,
                         "sims_regen": (cand_regen @ null_up).tolist(),
                         "sims_stored_cpu": (cand_stored @ null_up).tolist(),
                         "sims_gpu": c["null_sims_to_cands"]})
            for s, vec in zip(rw, rv):
                rows.append({**base, "kind": s["kind"], "op": s["op"], "arm": s["arm"], "hop": s["hop"],
                             "rewrite_text": s["rewrite_text"], "retain_log10_p": s["retain_log10_p"],
                             "sims_regen": (cand_regen @ vec).tolist(),
                             "sims_stored_cpu": (cand_stored @ vec).tolist(), "sims_gpu": s["sims"]})
            print(f"{suite} doc {c['doc_id']} match={c0['regen_tokens_match_saved']} rewrites={len(rw)}", flush=True)
    with out_path.open("x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
