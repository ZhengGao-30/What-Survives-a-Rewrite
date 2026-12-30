"""Appendix experiments that need no GPU: everything recomputable from the stored token ids.

    python -m tcwm.appendix_offline --results results --out results/appendix.json

Each recorded row keeps `out_tok` (the emitted token ids) and `out_ctx` (the prompt tokens that seed
the first context window), which is enough to re-run any context-hashed detector offline.  That buys
four experiments for free:

  A1  detection-length curve   -- evidence as a function of how much of the document is observed
  A2  detector context width   -- what a detector with the wrong w recovers
  A3  removal at a controlled edit budget -- the robustness curve, priced in the theory's own units
  A4  bootstrap intervals      -- resampling documents, for the main table

A3 deserves a word on what it can and cannot show.  \\Cref{cor:removal} lower-bounds C_ret, and the
detector's evidence is also a lower bound on C_ret (data processing).  Two lower bounds cannot
contradict each other, so this experiment is *not* a falsification test of the corollary.  What it does
measure is the gap of Remark `honest`: how far below the information budget the deployed detector gives
out.  That gap is the paper's own headline caveat, and this quantifies it on real documents.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from .analysis import certified_evidence
from .watermark import context_seed, gamma_log10_sf

LN10 = math.log(10.0)


# ---------------------------------------------------------------- fast single-uniform extraction

def u_at(seed: int, tok: int) -> float:
    """The `tok`-th element of ``default_rng(seed).random(V)``, without materialising the array.

    ``Generator.random()`` consumes exactly one 64-bit PCG64 output per double, so advancing the bit
    generator by `tok` steps and drawing once lands on the same element.  This is a pure speedup --
    `verify_fast_path` asserts it is bit-identical to the reference implementation -- and it is what
    makes a sweep over edit rates, context widths and prefix lengths affordable on a CPU: the naive
    path draws 150k doubles per token scored.
    """
    bg = np.random.PCG64(seed)
    bg.advance(tok)
    return float(np.random.Generator(bg).random())


def verify_fast_path(vocab: int, n: int = 200, seed: int = 12345) -> None:
    """Assert the O(1) path agrees with the reference array indexing, bit for bit."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = int(rng.integers(0, 2 ** 62))
        t = int(rng.integers(0, vocab))
        ref = float(np.random.default_rng(s).random(vocab)[t])
        if u_at(s, t) != ref:
            raise AssertionError(f"fast uniform path diverged at seed={s} tok={t}")


# ---------------------------------------------------------------- the detector, position by position

def race_terms(tokens, prompt_tokens, key: int, width: int) -> list[float]:
    """Per-position contributions to the exponential-race statistic, in emission order.

    A position contributes 0 when its (context-seed, token) pair has already been scored: repeated
    n-grams re-use the identical pseudorandom draw, and scoring them twice is what invalidates the
    nominal null on repetitive text.  Returning the terms rather than the total lets every prefix
    length be read off a single cumulative sum.
    """
    ctx = list(prompt_tokens)
    seen: set = set()
    terms = []
    for tok in tokens:
        tok = int(tok)
        s = context_seed(key, ctx, width)
        if (s, tok) in seen:
            terms.append(0.0)
        else:
            seen.add((s, tok))
            terms.append(-math.log1p(-u_at(s, tok)))
        ctx.append(tok)
    return terms


def certified(lps, alpha: float = 1e-6) -> float:
    """d(TPR_lower95 || alpha) in nats: the certified lower bound on I(Y';K1) via data processing."""
    c = certified_evidence([{"log10_p": lp} for lp in lps], alpha)
    return float(c.get("certified_nats", 0.0))


def log10p_from(terms) -> tuple[float, int]:
    """(log10 p-value, effective n) for a set of per-position terms under the Gamma(n,1) null."""
    scored = [t for t in terms if t > 0.0]
    n = len(scored)
    if n == 0:
        return 0.0, 0
    return gamma_log10_sf(float(sum(scored)), n), n


# ---------------------------------------------------------------- A1 / A2 / A3 / A4

def a1_detection_length(rows, key: int, width: int, grid) -> list[dict]:
    """Evidence vs observed prefix length.  One detector pass per document serves every length."""
    out = []
    per_len = defaultdict(list)
    for r in rows:
        terms = race_terms(r["out_tok"], r["out_ctx"], key, width)
        for L in grid:
            if L > len(terms):
                continue
            lp, n = log10p_from(terms[:L])
            per_len[L].append((lp, n))
    for L in sorted(per_len):
        vals = per_len[L]
        out.append({
            "prefix_len": L, "n_docs": len(vals),
            "evidence_nats": float(np.mean([-LN10 * v[0] for v in vals])),
            "detect_rate_1e6": float(np.mean([v[0] < -6 for v in vals])),
            "detect_rate_05": float(np.mean([v[0] < math.log10(0.05) for v in vals])),
            "certified_nats": certified([v[0] for v in vals]),
        })
    return out


def a2_context_width(rows, key: int, widths, gen_width: int) -> list[dict]:
    """What a detector recovers when its context width does not match the generator's."""
    out = []
    for w in widths:
        ev, det, lps = [], [], []
        for r in rows:
            lp, _ = log10p_from(race_terms(r["out_tok"], r["out_ctx"], key, w))
            ev.append(-LN10 * lp); det.append(lp < -6); lps.append(lp)
        out.append({"width": w, "matches_generator": w == gen_width, "n_docs": len(ev),
                    "evidence_nats": float(np.mean(ev)),
                    "detect_rate_1e6": float(np.mean(det)),
                    "certified_nats": certified(lps)})
    return out


def a3_removal(rows, key: int, width: int, vocab: int, rates, n_seeds: int,
               I_YK1: float) -> list[dict]:
    """Random-substitution attack at a controlled edit budget m = round(rate * n).

    V_eps = vocab: a substitution attacker unconstrained by any task may put ANY token at a position,
    which is the worst case for the pricing in Corollary `removal`.  The priced budget
    m*log(e*n*V_eps/m) is reported alongside the measured detector evidence so the two can be read in
    the same units; see the module docstring for why this is a gap measurement, not a falsification.
    """
    out = []
    for rate in rates:
        ev, det, ms, lps = [], [], [], []
        for si in range(n_seeds):
            rng = np.random.default_rng(1000 + si)
            for r in rows:
                toks = list(r["out_tok"])
                n = len(toks)
                m = int(round(rate * n))
                if m:
                    pos = rng.choice(n, size=m, replace=False)
                    for p in pos:
                        toks[int(p)] = int(rng.integers(0, vocab))
                lp, _ = log10p_from(race_terms(toks, r["out_ctx"], key, width))
                ev.append(-LN10 * lp); det.append(lp < -6); ms.append(m); lps.append(lp)
        m_bar = float(np.mean(ms))
        n_bar = float(np.mean([len(r["out_tok"]) for r in rows]))
        priced = (m_bar * math.log(math.e * n_bar * vocab / m_bar)) if m_bar >= 1 else 0.0
        out.append({"edit_rate": rate, "m_mean": m_bar, "n_mean": n_bar,
                    "n_trials": len(ev),
                    "evidence_nats": float(np.mean(ev)),
                    "detect_rate_1e6": float(np.mean(det)),
                    "certified_nats": certified(lps),
                    "priced_budget_nats": priced,
                    "I_YK1_nats": I_YK1,
                    "budget_covers_I": bool(priced >= I_YK1)})
    return out


def a4_bootstrap(rows, fields, n_boot: int = 2000, seed: int = 7) -> dict:
    """Percentile bootstrap over documents for the quantities quoted in the main table."""
    rng = np.random.default_rng(seed)
    out = {}
    for f in fields:
        vals = np.array([r[f] for r in rows if isinstance(r.get(f), (int, float))], dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 3:
            continue
        idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
        bs = vals[idx].mean(axis=1)
        out[f] = {"mean": float(vals.mean()), "n": int(len(vals)),
                  "lo95": float(np.percentile(bs, 2.5)),
                  "hi95": float(np.percentile(bs, 97.5))}
    return out


# ---------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/appendix.json")
    ap.add_argument("--model", default="qwen3-4b")
    ap.add_argument("--key1", type=int, default=15485863)
    ap.add_argument("--context-width", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--source", default="floor", help="which run to read: floor | retention")
    args = ap.parse_args()

    print("verifying the fast uniform path against the reference implementation...", flush=True)
    verify_fast_path(args.vocab)
    print("  bit-identical on 200 random (seed, token) pairs", flush=True)

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results, f"{args.source}_*.jsonl"))):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    sel = [r for r in rows if r["model"] == args.model and r["op"] == "copy"
           and r["hop"] == 1 and r["stage2"] == "wm2" and r.get("out_tok")]
    print(f"{len(sel)} documents for {args.model}/copy/hop1/wm2", flush=True)
    if not sel:
        raise SystemExit("no rows selected")

    I_YK1 = float(np.mean([r["doc_H_total"] for r in sel]))
    res = {"model": args.model, "n_docs": len(sel), "I_YK1_nats": I_YK1,
           "context_width_generated": args.context_width}

    print("A1 detection-length curve...", flush=True)
    res["a1_detection_length"] = a1_detection_length(
        sel, args.key1, args.context_width, [8, 16, 24, 32, 48, 64, 96, 128, 160, 192])

    print("A2 detector context width...", flush=True)
    res["a2_context_width"] = a2_context_width(
        sel, args.key1, [1, 2, 3, 4, 6, 8], args.context_width)

    print("A3 removal at a controlled edit budget...", flush=True)
    res["a3_removal"] = a3_removal(
        sel, args.key1, args.context_width, args.vocab,
        [0.0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5], n_seeds=3, I_YK1=I_YK1)

    print("A4 bootstrap intervals...", flush=True)
    res["a4_bootstrap"] = a4_bootstrap(
        sel, ["doc_H_total", "doc_evidence_nats", "F_A_nats", "survival_vs_doc0", "M_A_hat_nats"])

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"done -> {args.out}", flush=True)

    print("\n--- A1 detection length ---")
    for d in res["a1_detection_length"]:
        print(f"  L={d['prefix_len']:4d}  evidence={d['evidence_nats']:8.1f} nats  "
              f"detect@1e-6={d['detect_rate_1e6']:.3f}  certified={d['certified_nats']:6.2f}")
    print("--- A2 detector context width (generated at w=%d) ---" % args.context_width)
    for d in res["a2_context_width"]:
        print(f"  w={d['width']}{'*' if d['matches_generator'] else ' '}  "
              f"evidence={d['evidence_nats']:8.1f} nats  detect@1e-6={d['detect_rate_1e6']:.3f}  "
              f"certified={d['certified_nats']:6.2f}")
    print("--- A3 removal (I(Y;K1)=%.0f nats) ---" % I_YK1)
    for d in res["a3_removal"]:
        print(f"  rate={d['edit_rate']:.3f} m={d['m_mean']:6.1f}  "
              f"evidence={d['evidence_nats']:8.1f}  detect@1e-6={d['detect_rate_1e6']:.3f}  "
              f"certified={d['certified_nats']:5.2f}  "
              f"priced={d['priced_budget_nats']:8.1f}  covers_I={d['budget_covers_I']}")


if __name__ == "__main__":
    main()
