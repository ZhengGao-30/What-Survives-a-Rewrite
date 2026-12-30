"""Main experiment: the injection / retention frontier of LLM operations.

Stage 1 writes a document D0 with key K1 (exponential-race / Gumbel).  An operation A is then
applied to it, optionally injecting a fresh independent key K2, and applied again, and again --
a pipeline.  At every hop we measure, against the ORIGINAL key K1:

    retention/injection : the K1 and K2 detectors' operating points on the hop's output.  These are
                  NOT mutual informations.  The analysis converts them into a certified lower bound
                  on I(Y';K) via the binary-KL data-processing bound d(TPR||FPR), with FPR read off
                  an empirical null built by replaying the detector under wrong keys.
    F_A_nats    : sum_t H(p_t) along the hop's own generation.  This equals H(Y'|Y,X) only when the
                  stage-2 scheme is distortion free (the exponential race); for the KGW arm the
                  correct quantity is sum_t H(qbar_t), recorded separately as F_A_qbar_nats.
    F_A_sd      : sd of sum_t -log p_t(y_t), so that "realised injection vs F_A" is reported as a
                  z-statistic.  For a race, L2 forces C_inj = F_A exactly, so their difference is
                  zero-mean noise and is a distortion-freeness diagnostic, not a test of L1.
    survival_vs_doc0 / _prev : fraction of output positions re-using a (context-seed, token) pair
                  from D0 / from the previous hop.  The second gives the per-hop rho of L5, so the
                  multi-hop decay can be PREDICTED from single hops rather than fitted to them.
    retain_cap_nats : sum of the entropies of the re-used D0 positions -- the actual L4 bound.
    M_A_hat_nats: entropy of the previous hop's positions surviving BOTH the alignment and the seed
                  replay: the surrogate for I(Y;Y') that L1's retention bound is stated against.
    log_N_eps   : a property of the TASK, not of the run (0 for copy/local_edit, None elsewhere).
                  Computing it from what the operation did would make L1 and L3 the same expression.

Controls: `story` ignores its input and is built from a source paragraph DISJOINT from the document,
so it must show zero retention; `copy` should retain everything and inject nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from .runner import chat_prompt, generate, load_model, stop_ids, summarise, teacher_H
from .tasks import Example, chrf, load_sources, verify, _apply_edit, _build_one
from .watermark import KGW, Gumbel, context_seed, detect_gumbel, detect_kgw

OPERATIONS = ["copy", "local_edit", "constrained_rewrite", "paraphrase", "translate",
              "summarize", "story"]

# Operations whose output is required to determine the input up to a small set.  log N_epsilon is a
# property of the TASK SPECIFICATION and must be computed without looking at what the operation did
# -- otherwise the L3 lower bound and the L1 upper bound collapse into the same recorded expression.
#   copy / local_edit : the reference output is a deterministic function of the input, so a faithful
#                       output pins the input exactly: N_epsilon = 1, log N_epsilon = 0.
#   constrained_rewrite: sentence count, sentence-initial words and proper nouns are pinned; we do
#                       not have a defensible cardinality bound, so we do not report one.
#   the rest          : no argument bounds N_epsilon below |Y|, so L3 is vacuous and we say so.
LOG_N_EPS = {"copy": 0.0, "local_edit": 0.0}
INPUT_INDEPENDENT = {"story"}   # controls: must be built from a source disjoint from the document


def op_example(op: str, doc: str) -> Example:
    """Build the operation's prompt with the document as its input."""
    ex = _build_one(op, 0, doc)
    if ex is None:  # local_edit needs a word that actually occurs; fall back to a fixed one
        ex = Example("local_edit", 0,
                     "In the passage below, replace every occurrence of the word \"the\" with "
                     "\"th3\". Change nothing else at all: reproduce every other character "
                     "exactly. Write only the resulting passage.\n\nPassage:\n" + doc,
                     doc, reference=_apply_edit(doc, "the", "th3"),
                     meta={"word": "the", "repl": "th3"})
    return ex


def survival_map(doc_tokens, doc_prompt_ids, out_tokens, out_prompt_ids,
                 width: int, key: int):
    """Return (fraction, doc_positions_reused).

    The set S* of Proposition L4 is the set of OUTPUT positions that re-use a (context-seed, token)
    pair from the document -- the only positions at which the upstream key's pseudorandomness can
    still influence the output.  We also return WHICH document positions were re-used, because the
    L4 bound is the sum of those positions' entropies, not their count: surviving positions are
    systematically low-entropy (they are the ones a rewrite finds no reason to change), so an
    unweighted fraction overstates the bound by close to an order of magnitude.
    """
    seen: dict = {}
    ctx = list(doc_prompt_ids)
    for j, t in enumerate(doc_tokens):
        seen.setdefault((context_seed(key, ctx, width), int(t)), j)
        ctx.append(int(t))
    ctx = list(out_prompt_ids)
    hits = []
    for t in out_tokens:
        k = (context_seed(key, ctx, width), int(t))
        if k in seen:
            hits.append(seen[k])
        ctx.append(int(t))
    return len(hits) / max(1, len(out_tokens)), sorted(set(hits))


def token_edit(a, b) -> dict:
    """Levenshtein distance between two token sequences, plus which positions of `a` survive.

    Returns the distance m, the normalised distance, and the index set of positions of `a` that are
    matched (unchanged) in the optimal alignment -- used to score which entropy the operation spent.
    """
    n, mlen = len(a), len(b)
    if n == 0 or mlen == 0:
        return {"m": max(n, mlen), "norm": 1.0, "matched": []}
    # full DP with backtrace; sequences here are <= a few hundred tokens
    D = np.zeros((n + 1, mlen + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(mlen + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, mlen + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1,
                          D[i - 1, j - 1] + (0 if ai == b[j - 1] else 1))
    i, j, matched = n, mlen, []
    while i > 0 and j > 0:
        if a[i - 1] == b[j - 1] and D[i, j] == D[i - 1, j - 1]:
            matched.append(i - 1)
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j - 1] + 1:
            i, j = i - 1, j - 1
        elif D[i, j] == D[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return {"m": int(D[n, mlen]), "norm": float(D[n, mlen]) / max(n, mlen),
            "matched": sorted(matched)}


def kept_entropy(H_list, keep_idx) -> float:
    """Sum of per-token entropies at the positions in ``keep_idx``."""
    keep = set(keep_idx)
    return float(sum(h for t, h in enumerate(H_list) if t in keep))


def spent_entropy(H_list, keep_idx) -> float:
    """Sum of per-token entropies at the positions NOT in ``keep_idx``."""
    return float(sum(H_list)) - kept_entropy(H_list, keep_idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-docs", type=int, default=20)
    ap.add_argument("--doc-tokens", type=int, default=192)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--key1", type=int, default=15485863)
    ap.add_argument("--key2", type=int, default=32452843)
    ap.add_argument("--context-width", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--ops", default=",".join(OPERATIONS))
    ap.add_argument("--wrong-keys", type=int, default=2)
    args = ap.parse_args()

    tok, model = load_model(args.model, args.dtype)
    vocab = int(model.get_output_embeddings().weight.shape[0])
    stops = stop_ids(tok)
    sources = load_sources(args.sources, n=max(200, args.n_docs * 4))
    device = next(model.parameters()).device
    gen = torch.Generator(device=device)

    wm1 = Gumbel(vocab_size=vocab, key=args.key1, beta=1.0, context_width=args.context_width)
    wm2 = Gumbel(vocab_size=vocab, key=args.key2, beta=1.0, context_width=args.context_width)
    kgw2 = KGW(vocab_size=vocab, key=args.key2, gamma=0.25, delta_wm=2.0,
               context_width=args.context_width)
    NOGRID = 10 ** 9  # disable the beta-grid subsampling: not needed here

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w")
    t0 = time.time()

    for i in range(args.n_docs):
        # A source paragraph disjoint from the document, used to build the input-independent
        # control prompts so that they cannot leak document tokens back into the output.
        ctrl_source = sources[len(sources) - 1 - i]
        # ---- stage 1: write a watermarked document under K1
        ex0 = _build_one("story", i, sources[i])
        pids0 = tok(chat_prompt(tok, ex0.prompt), add_special_tokens=False)["input_ids"]
        gen.manual_seed(args.seed + 7919 * i)
        d0 = generate(tok, model, pids0, wm1, args.doc_tokens, gen, stops,
                      beta_grid_every=NOGRID, drift_every=NOGRID)
        doc0 = tok.decode(d0["tokens"], skip_special_tokens=True)
        if len(doc0.strip()) < 120 or d0["n"] < 32:
            continue
        det0 = detect_gumbel(d0["tokens"], pids0, wm1)
        base_row = {
            "model": args.model_name, "doc": i,
            "doc_tokens": d0["n"],
            "doc_evidence_nats": float(np.sum(d0["LLR"])),      # I(Y;K1) realised
            "doc_H_total": float(np.sum(d0["H"])),
            "doc_log10p": det0["log10_p"],
            # Token ids are recorded so that every detector -- including an arbitrary number of
            # wrong-key null replicates and every prefix length -- can be replayed offline without
            # re-running the model.  ~1 kB per row, and it is the difference between being able to
            # calibrate an empirical null and having to trust the analytic one.
            "doc_tok": [int(t) for t in d0["tokens"]],
            "doc_ctx": [int(t) for t in pids0[-8:]],
        }

        for op in [o for o in args.ops.split(",") if o]:
            for tag, stage_wm in (("wm2", wm2), ("plain", None), ("kgw", kgw2)):
                # kgw is the arm in which the L1 injection bound has genuine slack: it SAMPLES,
                # so C_inj = E[llr] - drift < H(qbar) strictly, unlike the race for which L2
                # forces equality.  One hop is enough for that comparison.
                # Input-independent controls are re-run from the same prompt each hop, and the race
                # is deterministic given the key, so extra hops would emit byte-identical rows and
                # be counted as independent samples.  One row is the honest number.
                hops = 1 if (tag == "kgw" or op in INPUT_INDEPENDENT) else args.hops
                cur_text, cur_tokens, cur_pids, cur_H = doc0, d0["tokens"], pids0, d0["H"]
                prev_wm = None
                for hop in range(1, hops + 1):
                    # A FRESH key at every hop.  Re-using one K2 down the chain breaks both
                    # hypotheses of the rigid split at hop >= 2: the hop-2 input was itself written
                    # under K2, so I(Y;K2) > 0 and the injection cap no longer applies, and the
                    # intermediate text becomes a collider that couples K1 and K2, so K1 -> Y -> Y'
                    # is no longer Markov.  Both failures are visible in the data when the key is
                    # shared (injection evidence exceeding F_A at hops 2-3 on near-fixed-point
                    # operations), which is what forced this fix.
                    if tag == "wm2":
                        stage_wm = Gumbel(vocab_size=vocab, key=args.key2 + 104729 * hop,
                                          beta=1.0, context_width=args.context_width)
                    elif tag == "kgw":
                        stage_wm = KGW(vocab_size=vocab, key=args.key2 + 104729 * hop,
                                       gamma=0.25, delta_wm=2.0,
                                       context_width=args.context_width)
                    if op in INPUT_INDEPENDENT:
                        # Control: must not see the document at all, or it leaks tokens back
                        # (the seed's first sentence would otherwise be pasted into the prompt).
                        ex = _build_one(op, i, ctrl_source)
                    else:
                        ex = op_example(op, cur_text)
                    pids = tok(chat_prompt(tok, ex.prompt),
                               add_special_tokens=False)["input_ids"]
                    gen.manual_seed(args.seed + 104729 * i
                                    + zlib.crc32(f"{op}|{tag}|{hop}".encode()) % 100003)
                    want_qbar = (tag == "kgw")
                    d = generate(tok, model, pids, stage_wm, args.max_new_tokens, gen, stops,
                                 beta_grid_every=NOGRID,
                                 drift_every=8 if want_qbar else NOGRID,
                                 drift_keys=8)
                    out_text = tok.decode(d["tokens"], skip_special_tokens=True)
                    ed = token_edit(cur_tokens, d["tokens"])
                    surv0, hits0 = survival_map(d0["tokens"], pids0, d["tokens"], pids,
                                                args.context_width, args.key1)
                    survp, hitsp = survival_map(cur_tokens, cur_pids, d["tokens"], pids,
                                                args.context_width, args.key1)
                    # L4's bound is entropy weighted over the RE-USED document positions.
                    retain_cap = kept_entropy(d0["H"], hits0)
                    # I(Y;Y') surrogate: entropy of the previous hop's positions that survived
                    # BOTH the alignment and the seed replay (coincidental token matches do not
                    # transmit the key).
                    keep_prev = sorted(set(ed["matched"]) & set(hitsp))
                    M_A_hat = kept_entropy(cur_H, keep_prev)
                    row = dict(base_row)
                    row.update({
                        "op": op, "stage2": tag, "hop": hop,
                        "input_independent": op in INPUT_INDEPENDENT,
                        "log_N_eps": LOG_N_EPS.get(op),          # None where not defensible
                        # --- the operation's own quantities (Theorem L1)
                        "F_A_nats": float(np.sum(d["H"])),       # = H(Y'|Y) iff distortion free
                        "F_A_qbar_nats": (float(np.mean(d["qbar_H"])) * d["n"]
                                          if d.get("qbar_H") else None),
                        "F_A_sd": float(np.sqrt(np.sum(d["VAR"]))) if d.get("VAR") else None,
                        "drift_nats": (float(np.mean(d["drift"])) * d["n"]
                                       if d.get("drift") else 0.0),
                        "inj_realised_nats": float(np.sum(d["LLR"])),
                        "n_out": d["n"],
                        "prev_H_total": float(np.sum(cur_H)),
                        "M_A_hat_nats": M_A_hat,
                        "retain_cap_nats": retain_cap,
                        # --- detectors (few wrong keys in-job; more are replayed offline from
                        #     the recorded token ids)
                        "retain": detect_gumbel(d["tokens"], pids, wm1),
                        # this hop's own key
                        "inject": (detect_gumbel(d["tokens"], pids, stage_wm)
                                   if tag == "wm2" else detect_gumbel(d["tokens"], pids, wm2)),
                        # the PREVIOUS hop's key: a second, free measurement of retention, this time
                        # of a mark the operation itself wrote one hop earlier
                        "inject_prev": (detect_gumbel(d["tokens"], pids, prev_wm)
                                        if (tag == "wm2" and prev_wm is not None) else None),
                        "inject_kgw": (detect_kgw(d["tokens"], pids, stage_wm)
                                       if tag == "kgw" else None),
                        "retain_wrong": [detect_gumbel(d["tokens"], pids, wm1,
                                                       key=args.key1 + 104743 * (j + 1))
                                         for j in range(args.wrong_keys)],
                        # --- structure (Prop L4, per-hop rho for L5)
                        "survival_vs_doc0": surv0,
                        "survival_vs_prev": survp,
                        "edit_m": ed["m"], "edit_norm": ed["norm"],
                        "spent_entropy_nats": spent_entropy(cur_H, keep_prev),
                        # --- fidelity and replay
                        "out_tok": [int(t) for t in d["tokens"]],
                        "out_ctx": [int(t) for t in pids[-8:]],
                        "chrf_to_prev": chrf(out_text, cur_text),
                        "chrf_to_doc0": chrf(out_text, doc0),
                        "fidelity": verify(ex, out_text),
                        "text": out_text[:1500],
                    })
                    fixed_point = (list(d["tokens"]) == list(cur_tokens))
                    row["fixed_point"] = fixed_point
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    cur_text, cur_tokens, cur_pids = out_text, d["tokens"], pids
                    # NOT d["H"]: that is the entropy of this text as a REWRITE (its sum is F_A).
                    # The next hop needs its entropy as a DOCUMENT, conditioned on the same prompt
                    # every other quantity in the row is conditioned on.
                    cur_H = teacher_H(model, pids0, d["tokens"])
                    prev_wm = stage_wm if tag == "wm2" else None
                    # A hop that reproduces its input exactly is a fixed point; further hops would
                    # be byte-identical rows, not independent samples.
                    if fixed_point or len(cur_text.strip()) < 40:
                        break
        print(f"[doc {i}] {time.time()-t0:.0f}s", flush=True)
    fh.close()
    print(f"done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
