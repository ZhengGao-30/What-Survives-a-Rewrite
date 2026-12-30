"""Enlarge the empirical null by replaying the detector under many wrong keys, on CPU.

The certified bound d(TPR || FPR) is only as tight as the upper confidence bound on FPR, and with two
wrong-key replicates per generation a cell has ~40 nulls, so an exact 97.5% upper bound with zero
observed false positives is still about 0.09 -- which caps the certificate near 1.5 nats however
strong the retention actually is.  Because every generation's token ids are recorded, the detector can
be replayed offline with as many independent wrong keys as we like, at no GPU cost.

    python -m tcwm.replay_nulls --results results --keys 100 --out results/nulls.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from .watermark import Gumbel, detect_gumbel

VOCAB = {"qwen3": 151936, "llama": 128256}


def vocab_of(model: str) -> int:
    for k, v in VOCAB.items():
        if model.lower().startswith(k):
            return v
    return 151936


def _one(job):
    row, n_keys, base_key, ctx_width = job
    V = vocab_of(row["model"])
    toks, ctx = row["out_tok"], row.get("out_ctx", [])
    rng = np.random.default_rng(abs(hash((row["model"], row["op"], row["doc"], row["hop"]))) % 2**31)
    out = []
    for j in range(n_keys):
        # keys well separated from the real K1 and from each other
        k = int(base_key + 1_000_003 * (j + 1) + int(rng.integers(1, 10**6)))
        g = Gumbel(vocab_size=V, key=k, beta=1.0, context_width=ctx_width)
        out.append(detect_gumbel(toks, ctx, g)["log10_p"])
    return {"model": row["model"], "op": row["op"], "doc": row["doc"], "hop": row["hop"],
            "stage2": row["stage2"], "null_log10_p": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/nulls.jsonl")
    ap.add_argument("--keys", type=int, default=100)
    ap.add_argument("--key1", type=int, default=15485863)
    ap.add_argument("--context-width", type=int, default=4)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--hop", type=int, default=1)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results, "retention_*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("out_tok") and r["hop"] == args.hop and r["stage2"] == "wm2":
                    rows.append(r)
    print(f"replaying {args.keys} wrong keys on {len(rows)} generations "
          f"({len(rows) * args.keys} detections)", flush=True)
    jobs = [(r, args.keys, args.key1 + 500_000_000, args.context_width) for r in rows]
    with open(args.out, "w") as fh, Pool(args.procs) as pool:
        for i, res in enumerate(pool.imap_unordered(_one, jobs, chunksize=1)):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(rows)}", flush=True)
    print("done ->", args.out, flush=True)


if __name__ == "__main__":
    main()
