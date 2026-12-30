"""F1 / F4 GPU payload: E1 key identification in settings (a) and (b).

(a) "logged output": candidate 0 = the STORED true-key upstream text (what rewriter B saw).
(b) "key-only":      candidate 0 = the true-key upstream text REGENERATED here from (key, prompt, model).
Candidates 1..15 = upstream outputs regenerated under the saved wrong_keys[0:15] (decoys), identical
in both settings. A null key wrong_keys[15] gives an upstream text that is never a candidate; its own
rewrites (same operation prompts, plain sampling) calibrate the rank distribution.

Suites: paired (copy/paraphrase/summarize), multihop (paraphrase/translate, 3 hops) and structured
(the paper's factual-report task: copy / paraphrase = full-context rewrite / task_resample = task-only).
For structured outputs the narrative-only view (parsed "narrative" field, else the full text) is
embedded as well, since the four fields are key-independent and shared by all 16 candidates.

usage: python f_e1ab.py --model-tag qwen --suite structured --doc-offset 0 --n-docs 8 --out DIR
       [--model-path SNAPSHOT]   (needed for Llama: the re-downloaded snapshot)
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
            "multihop": [("paraphrase", 1), ("paraphrase", 2), ("paraphrase", 3)],   # chained
            "structured": [("copy", 1), ("paraphrase", 1), ("task_resample", 1)]}
LIMIT = {"paired": 192, "multihop": 192, "structured": 256}


def narrative_view(text: str) -> str:
    from run_supplement import parse_report
    rep = parse_report(text)
    return rep["narrative"] if rep is not None else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", choices=["qwen", "llama"], required=True)
    ap.add_argument("--suite", choices=["paired", "multihop", "structured"], required=True)
    ap.add_argument("--doc-offset", type=int, required=True)
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from run_supplement import ModelEngine, operation_prompt, stable_seed

    model_path = args.model_path or (common.QWEN if args.model_tag == "qwen" else common.LLAMA)
    args.out.mkdir(parents=True, exist_ok=False)
    docs = list(range(args.doc_offset, args.doc_offset + args.n_docs))
    up, ops = load_saved(args.model_tag, args.suite, set(docs))
    missing = [d for d in docs if d not in up]
    if missing:
        raise RuntimeError(f"no saved upstream records for docs {missing}")
    t0 = time.monotonic()
    engine = ModelEngine(model_path, "bfloat16", require_gpu=True)
    emb = Embedder()
    import torch
    status = {"model_tag": args.model_tag, "model_path": model_path, "suite": args.suite, "docs": docs,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "state": "RUNNING"}
    structured = args.suite == "structured"
    limit = LIMIT[args.suite]
    cand_rows, sim_rows = [], []
    for d in docs:
        u = up[d]
        key1, wrong = u["key1"], u["wrong_keys"]
        decoys, null_key = wrong[:M], wrong[M]
        regen = engine.generate(u["prompt"], key1, u["sampling_seed"], limit, WIDTH)
        match = regen["tokens"] == u["tokens"]
        div = next((i for i, (a, b) in enumerate(zip(regen["tokens"], u["tokens"])) if a != b),
                   min(len(regen["tokens"]), len(u["tokens"])))
        dec = [engine.generate(u["prompt"], k, stable_seed(SEED, "f1f4", args.suite, d, "decoy-rng", j), limit, WIDTH)
               for j, k in enumerate(decoys)]
        g0 = engine.generate(u["prompt"], null_key, stable_seed(SEED, "f1f4", args.suite, d, "null-rng"), limit, WIDTH)
        rewrites = [{"kind": "saved", "op": r["op"], "arm": r["arm"], "hop": r["hop"], "text": r["text"],
                     "retain_log10_p": r["retain"]["log10_p"], "retain_n": r["retain"]["n"],
                     "task_fidelity": r.get("task_fidelity")} for r in ops.get(d, [])]
        prev = g0
        for op, hop in NULL_OPS[args.suite]:
            src = prev if args.suite == "multihop" else g0
            out = engine.generate(operation_prompt(args.suite, op, src["text"]), None,
                                  stable_seed(SEED, "f1f4", args.suite, d, op, hop, "null-sampling"),
                                  384 if not structured else 256, WIDTH)
            rewrites.append({"kind": "null", "op": op, "arm": "plain", "hop": hop, "text": out["text"],
                             "retain_log10_p": None, "retain_n": None, "task_fidelity": None})
            prev = out
        cand_texts = [u["text"], regen["text"]] + [x["text"] for x in dec]
        views = [lambda t: t] + ([narrative_view] if structured else [])
        sims = []
        for view in views:
            v = emb([view(t) for t in cand_texts] + [view(w["text"]) for w in rewrites])
            stored0, regen0, dv, rv = v[0], v[1], v[2:2 + M], v[2 + M:]
            ca, cb = np.vstack([stored0, dv]), np.vstack([regen0, dv])
            sims.append([((ca @ x).tolist(), (cb @ x).tolist()) for x in rv])
        for i, w in enumerate(rewrites):
            row = {"doc_id": d, **{k: w[k] for k in ("kind", "op", "arm", "hop", "retain_log10_p", "retain_n",
                                                    "task_fidelity")},
                   "rewrite_text": w["text"], "sims_a": sims[0][i][0], "sims_b": sims[0][i][1]}
            if structured:
                row["sims_a_narr"], row["sims_b_narr"] = sims[1][i]
            sim_rows.append(row)
        cand_rows.append({"doc_id": d, "suite": args.suite, "prompt": u["prompt"], "key1": key1,
                          "stored_text": u["text"], "regen_text": regen["text"], "regen_match": match,
                          "regen_first_divergence": div, "decoy_keys": decoys,
                          "decoy_texts": [x["text"] for x in dec], "null_key": null_key, "null_text": g0["text"]})
        print(f"doc {d}: match={match} div={div} rewrites={len(rewrites)} t={time.monotonic() - t0:.0f}s", flush=True)
    write_jsonl(args.out / "candidates.jsonl", cand_rows)
    write_jsonl(args.out / "sims.jsonl", sim_rows)
    status.update(state="COMPLETED", elapsed_seconds=time.monotonic() - t0)
    (args.out / "completion.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
