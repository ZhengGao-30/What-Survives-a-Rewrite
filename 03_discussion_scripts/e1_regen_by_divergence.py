"""E1-regen supplement (CPU): bge/Jaccard top-1 vs the first token at which the regenerated
true-key text diverges from the stored one (mismatched documents only), saved rewrites of the
four requested operations. usage: python e1_regen_by_divergence.py e1_regen_sims.jsonl"""
import json, re, sys
import numpy as np

def rank0(s):
    s = np.asarray(s, float); return 1 + (s[1:] > s[0]).sum() + 0.5 * (s[1:] == s[0]).sum()

def words(t): return set(re.findall(r"\w+", t.lower()))
def jacc(a, b): return len(a & b) / max(1, len(a | b))

BINS = [(0, 16), (16, 48), (48, 96), (96, 144), (144, 999)]
acc = {}
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["kind"] != "saved" or r["regen_match"]:
        continue
    op = f"{r['suite']}:{r['op']}"
    d = r["regen_first_divergence"]
    b = next(i for i, (lo, hi) in enumerate(BINS) if lo <= d < hi)
    ww = words(r["rewrite_text"])
    lex = rank0([jacc(ww, words(t)) for t in [r["regen_text"]] + r["decoy_texts"]])
    a = acc.setdefault((op, b), [0, 0, 0])
    a[0] += 1; a[1] += rank0(r["sims_regen"]) == 1; a[2] += lex == 1
for (op, b), (n, kb, kl) in sorted(acc.items()):
    print(f"{op:22s} diverge@[{BINS[b][0]},{BINS[b][1]}) n={n:3d} bge_top1={kb/n:.2f} lex_top1={kl/n:.2f}")
