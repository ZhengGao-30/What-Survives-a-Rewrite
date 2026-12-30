"""E1b: key-chosen facts (GPU job payload). Not in the paper; new rebuttal experiment.

The watermarked upstream model A CHOOSES the four fields itself (from the same menu as
the paper's factual task: 4 organizers x 6 cities x 25 years x 220 attendance values),
so the fields T are a function of (key, prompt) under race decoding and I(K1;T) = H(T|X)
can be positive. Each document has its own prompt (a WikiText theme) and its own keys.

Per document: upstream under the true key, under M=15 decoy keys and under one extra
null key (not a candidate). Rewriter B (same model) applies the paper's factual-task
rewrite prompt (operation_prompt("structured", "paraphrase", ...)) in the plain arm and
in the race arm (fresh key) to the true-key upstream, and in the plain arm to the null
upstream. Every output is parsed with the paper's strict parser and scored by the race
detector under the true key and the 15 decoy keys. Statistics: e1b_analyze.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import common
from common import write_jsonl, WIDTH

SEED = 20261109
M = 15
CHOOSE = ("Write a short report about a community event related to this theme: {topic}. "
          "You choose the facts yourself: pick the organizer from Alder Society, Birch Institute, "
          "Cedar Council or Maple Trust; pick the city from Adelaide, Bristol, Calgary, Dunedin, Leeds "
          "or Perth; pick the year as an integer from 2001 to 2025; pick the number of attendees as an "
          "integer from 31 to 250. ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", choices=["qwen", "llama"], default="qwen")
    ap.add_argument("--doc-offset", type=int, required=True)
    ap.add_argument("--n-docs", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from run_supplement import (REPORT_SPEC, ModelEngine, detect_race_fast, operation_prompt,
                                parse_report, stable_seed)
    from tcwm.tasks import _topic, load_sources

    model_path = common.QWEN if args.model_tag == "qwen" else common.LLAMA
    args.out.mkdir(parents=True, exist_ok=False)
    docs = list(range(args.doc_offset, args.doc_offset + args.n_docs))
    sources = load_sources(common.CORPUS, n=max(200, docs[-1] + 1))
    t0 = time.monotonic()
    engine = ModelEngine(model_path, "bfloat16", require_gpu=True)
    import torch
    status = {"model_tag": args.model_tag, "docs": docs, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "state": "RUNNING"}

    def facts_of(text):
        rep = parse_report(text)
        return None if rep is None else rep["facts"]

    rows = []
    for d in docs:
        prompt = CHOOSE.format(topic=_topic(sources[d])) + REPORT_SPEC
        key1 = stable_seed(SEED, "keyfacts", d, "upstream-key")
        decoys = [stable_seed(SEED, "keyfacts", d, "decoy-key", j) for j in range(M)]
        null_key = stable_seed(SEED, "keyfacts", d, "null-key")
        fresh = stable_seed(SEED, "keyfacts", d, "fresh-key")
        if len({key1, null_key, fresh, *decoys}) != M + 3:
            raise RuntimeError("key collision")

        def score(out):
            toks, ctx = out["tokens"], out["prompt_tail"]
            return {"true": detect_race_fast(toks, ctx, key1, WIDTH)["log10_p"],
                    "decoys": [detect_race_fast(toks, ctx, k, WIDTH)["log10_p"] for k in decoys]}

        cands = []
        for j, k in enumerate([key1] + decoys):
            g = engine.generate(prompt, k, stable_seed(SEED, "keyfacts", d, "up-rng", j), 256, WIDTH)
            cands.append({"cand": j, "true": j == 0, "key": k, "text": g["text"], "facts": facts_of(g["text"]),
                          "hit_token_limit": g["hit_token_limit"],
                          "score": score(g) if j == 0 else None})
        g0 = engine.generate(prompt, null_key, stable_seed(SEED, "keyfacts", d, "null-rng"), 256, WIDTH)
        rewrites = []
        for arm, src, key in (("plain", cands[0]["text"], None), ("race", cands[0]["text"], fresh),
                              ("null-plain", g0["text"], None)):
            out = engine.generate(operation_prompt("structured", "paraphrase", src), key,
                                  stable_seed(SEED, "keyfacts", d, arm, "sampling"), 256, WIDTH)
            rewrites.append({"arm": arm, "text": out["text"], "facts": facts_of(out["text"]),
                             "hit_token_limit": out["hit_token_limit"], "score": score(out)})
        rows.append({"doc_id": d, "prompt": prompt, "key1": key1, "null_key": null_key,
                     "null_text": g0["text"], "null_facts": facts_of(g0["text"]),
                     "candidates": cands, "rewrites": rewrites})
        print(f"doc {d}: t={time.monotonic() - t0:.0f}s facts={cands[0]['facts']} "
              f"rw={[r['facts'] for r in rewrites]}", flush=True)
    write_jsonl(args.out / "keyfacts.jsonl", rows)
    status.update(state="COMPLETED", elapsed_seconds=time.monotonic() - t0)
    (args.out / "completion.json").write_text(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
