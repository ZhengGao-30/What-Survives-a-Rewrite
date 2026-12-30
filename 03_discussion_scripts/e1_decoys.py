"""E1: semantic key identification after rewriting (GPU job payload).

For saved documents of the confirmatory run, regenerate model A's upstream output under
the TRUE key (reproducibility check) and under M=15 decoy keys = saved wrong_keys[0:15]
(same prompt, model, race decoding, width 4, 192-token budget). One extra unrelated key,
wrong_keys[15], gives a NULL upstream output that is NOT a candidate; it is rewritten by
B with the same operation prompts (plain sampling). Every saved rewrite and every null
rewrite is embedded with bge-base-en-v1.5 together with the 16 candidate upstream texts;
cosine similarities are written out. Ranking/statistics are done in e1_analyze.py (CPU).

Candidate 0 is always the true key; its text is the SAVED upstream text (the one B saw).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common
from common import Embedder, load_saved, write_jsonl, WIDTH

SEED = 20261109
M = 15
NULL_OPS = {"paired": [("copy", 1), ("paraphrase", 1), ("summarize", 1)],
            "multihop": [("paraphrase", 1)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", choices=["qwen", "llama"], default="qwen")
    ap.add_argument("--suite", choices=["paired", "multihop"], required=True)
    ap.add_argument("--doc-offset", type=int, required=True)
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from run_supplement import ModelEngine, operation_prompt, stable_seed

    model_path = common.QWEN if args.model_tag == "qwen" else common.LLAMA
    model_name = "Qwen3-4B" if args.model_tag == "qwen" else "Llama-3.2-3B-Instruct"
    args.out.mkdir(parents=True, exist_ok=False)
    docs = list(range(args.doc_offset, args.doc_offset + args.n_docs))
    up, ops = load_saved(args.model_tag, args.suite, set(docs))
    t0 = time.monotonic()
    engine = ModelEngine(model_path, "bfloat16", require_gpu=True)
    emb = Embedder()
    import torch
    status = {"model": model_name, "suite": args.suite, "docs": docs, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "state": "RUNNING"}
    cand_rows, sim_rows = [], []
    for d in docs:
        u = up[d]
        key1, wrong = u["key1"], u["wrong_keys"]
        decoys, null_key = wrong[:M], wrong[M]
        limit = 192
        regen = engine.generate(u["prompt"], key1, u["sampling_seed"], limit, WIDTH)
        repro = regen["tokens"] == u["tokens"]
        div = next((i for i, (a, b) in enumerate(zip(regen["tokens"], u["tokens"])) if a != b),
                   min(len(regen["tokens"]), len(u["tokens"])))
        cands = [{"cand": 0, "key": key1, "true": True, "text": u["text"], "tokens": u["tokens"],
                  "regen_tokens_match_saved": repro, "regen_first_divergence": div,
                  "regen_len": len(regen["tokens"]), "regen_text": regen["text"]}]
        for j, k in enumerate(decoys):
            g = engine.generate(u["prompt"], k, stable_seed(SEED, args.suite, d, "decoy-rng", j), limit, WIDTH)
            cands.append({"cand": j + 1, "key": k, "true": False, "text": g["text"], "tokens": g["tokens"],
                          "hit_token_limit": g["hit_token_limit"]})
        g0 = engine.generate(u["prompt"], null_key, stable_seed(SEED, args.suite, d, "null-rng"), limit, WIDTH)
        rewrites = []
        for r in ops.get(d, []):
            rewrites.append({"kind": "saved", "op": r["op"], "arm": r["arm"], "hop": r["hop"], "text": r["text"],
                             "retain_log10_p": r["retain"]["log10_p"], "retain_n": r["retain"]["n"]})
        prev = g0
        for op, hop in NULL_OPS[args.suite]:
            src = g0 if args.suite == "paired" else prev
            out = engine.generate(operation_prompt(args.suite, op, src["text"]), None,
                                  stable_seed(SEED, args.suite, d, op, hop, "null-sampling"), 384, WIDTH)
            rewrites.append({"kind": "null", "op": op, "arm": "plain", "hop": hop, "text": out["text"],
                             "retain_log10_p": None, "retain_n": None})
            prev = out
        vecs = emb([c["text"] for c in cands] + [w["text"] for w in rewrites] + [g0["text"]])
        cv, rv, nv = vecs[:M + 1], vecs[M + 1:-1], vecs[-1]
        for w, v in zip(rewrites, rv):
            sim_rows.append({"doc_id": d, **{k: w[k] for k in ("kind", "op", "arm", "hop", "retain_log10_p",
                                                               "retain_n")},
                             "sims": [float(x) for x in cv @ v], "rewrite_text": w["text"]})
        cand_rows.append({"doc_id": d, "prompt": u["prompt"], "null_key": null_key, "null_text": g0["text"],
                          "null_sims_to_cands": [float(x) for x in cv @ nv], "candidates": cands})
        print(f"doc {d}: repro={repro} rewrites={len(rewrites)} t={time.monotonic() - t0:.0f}s", flush=True)
    write_jsonl(args.out / "candidates.jsonl", cand_rows)
    write_jsonl(args.out / "sims.jsonl", sim_rows)
    status.update(state="COMPLETED", elapsed_seconds=time.monotonic() - t0)
    (args.out / "completion.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
