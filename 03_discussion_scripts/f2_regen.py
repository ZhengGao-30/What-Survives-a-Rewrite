"""F2 GPU payload: regeneration-fidelity test for the Qwen E1 documents whose first regeneration
(bf16, on a different GPU type) did not reproduce the stored true-key tokens.

For each listed (suite, doc_id): regenerate the true-key upstream text with the given --dtype
(float32, or bfloat16 when the job is placed on the ORIGINAL GPU model), compare tokens with the
stored text, then re-embed [new regeneration, stored text, the 15 E1 decoy texts] and every saved
rewrite and null rewrite of that document (from E1 sims.jsonl), and write setting-(b) similarities
with the NEW regeneration as candidate 0 (decoys unchanged).
usage: python f2_regen.py --docs f2_docs.json --dtype float32 [--gpu-model A100] --out DIR
       (--gpu-model filters the doc list to docs whose original run used that GPU model)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import common
from common import Embedder, load_saved, write_jsonl, WIDTH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], required=True)
    ap.add_argument("--gpu-model", default=None)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--n-parts", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from run_supplement import ModelEngine

    todo = json.loads(args.docs.read_text())
    if args.gpu_model:
        todo = [t for t in todo if t["orig_gpu_model"] == args.gpu_model]
    todo = todo[args.part::args.n_parts]
    args.out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    engine = ModelEngine(common.QWEN, args.dtype, require_gpu=True)
    emb = Embedder()
    import torch
    gpu = torch.cuda.get_device_name(0)
    status = {"dtype": args.dtype, "gpu": gpu, "gpu_model_filter": args.gpu_model, "n": len(todo),
              "state": "RUNNING"}
    rows = []
    for suite in ("paired", "multihop"):
        sub = [t for t in todo if t["suite"] == suite]
        if not sub:
            continue
        up, _ = load_saved("qwen", suite, {t["doc_id"] for t in sub})
        for t in sub:
            d = t["doc_id"]
            u = up[d]
            cand = sims = None
            for line in open(Path(t["e1_regen_gpu_dir"]) / "candidates.jsonl", encoding="utf-8"):
                c = json.loads(line)
                if c["doc_id"] == d:
                    cand = c
            sims = [json.loads(l) for l in open(Path(t["e1_regen_gpu_dir"]) / "sims.jsonl", encoding="utf-8")]
            sims = [s for s in sims if s["doc_id"] == d and s["op"] != "translate"]
            g = engine.generate(u["prompt"], u["key1"], u["sampling_seed"], 192, WIDTH)
            match = g["tokens"] == u["tokens"]
            div = next((i for i, (a, b) in enumerate(zip(g["tokens"], u["tokens"])) if a != b),
                       min(len(g["tokens"]), len(u["tokens"])))
            decoys = [x["text"] for x in cand["candidates"][1:]]
            v = emb([g["text"], u["text"]] + decoys + [s["rewrite_text"] for s in sims])
            new0, stored0, dv, rv = v[0], v[1], v[2:17], v[17:]
            cb = np.vstack([new0, dv])
            for s, x in zip(sims, rv):
                rows.append({"suite": suite, "doc_id": d, "dtype": args.dtype, "gpu": gpu,
                             "orig_gpu_model": t["orig_gpu_model"], "now_match": match,
                             "first_divergence": div, "first_e1_divergence": cand["candidates"][0].get(
                                 "regen_first_divergence"),
                             "kind": s["kind"], "op": s["op"], "arm": s["arm"], "hop": s["hop"],
                             "retain_log10_p": s["retain_log10_p"], "rewrite_text": s["rewrite_text"],
                             "new_regen_text": g["text"], "decoy_texts": decoys,
                             "sims_b_new": (cb @ x).tolist()})
            print(f"{suite} doc {d}: {args.dtype} on {gpu} match={match} div={div} "
                  f"(orig {t['orig_gpu_model']}) t={time.monotonic() - t0:.0f}s", flush=True)
    write_jsonl(args.out / "f2_rows.jsonl", rows)
    status.update(state="COMPLETED", elapsed_seconds=time.monotonic() - t0)
    (args.out / "completion.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
