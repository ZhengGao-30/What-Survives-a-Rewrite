"""F2 prep (login node, read-only, seconds): list the Qwen E1 documents whose true-key regeneration did
not reproduce the stored tokens, and find the GPU model of the ORIGINAL run for each one.

The original shard of (suite, doc) is offset 8*(doc//8) (flex plan, 8-doc shards). Its PBS usage log
logs/pbs-qwen-<suite>-<offset:06d>.log names the node ("| kNNN  <gpu-id> |"); `pbsnodes <node>` gives
resources_available.gpu_model. Output JSON: [{suite, doc_id, orig_node, orig_gpu_model, node_state}].
usage: python f2_docs.py OUT.json
"""
import glob
import json
import re
import subprocess
import sys

R = "/path/to/scratch/tcwm-rebuttal-20261109"
RUN = "/path/to/scratch/tcwm_supplements/run-20260924-confirmatory-flex-v1"


def node_info(node, cache={}):
    if node not in cache:
        out = subprocess.run(["pbsnodes", node], capture_output=True, text=True).stdout
        model = re.search(r"resources_available\.gpu_model = (\S+)", out)
        state = re.search(r"^\s*state = (.+)$", out, re.M)
        cache[node] = (model.group(1) if model else None, state.group(1).strip() if state else None)
    return cache[node]


rows = []
for d in sorted(glob.glob(f"{R}/results/e1/*/offset-*-n8")):
    suite = d.split("/")[-2]
    for line in open(f"{d}/candidates.jsonl", encoding="utf-8"):
        c = json.loads(line)
        c0 = c["candidates"][0]
        if c0["regen_tokens_match_saved"]:
            continue
        off = 8 * (c["doc_id"] // 8)
        log = f"{RUN}/logs/pbs-qwen-{suite}-{off:06d}.log"
        node = None
        try:
            m = re.search(r"^\|\s+(k\d+)\s+\d+\s+\|", open(log).read(), re.M)
            node = m.group(1) if m else None
        except OSError:
            pass
        model, state = node_info(node) if node else (None, None)
        rows.append({"suite": suite, "doc_id": c["doc_id"], "orig_node": node, "orig_gpu_model": model,
                     "node_state": state, "e1_regen_gpu_dir": d})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
from collections import Counter
print(len(rows), "mismatched docs;", Counter((r["orig_gpu_model"], r["node_state"]) for r in rows))
