"""Experiment: does an operation that reads what it discards lose injection capacity?

This is the only experiment that tests the paper's one genuinely novel result, Theorem 2's deficit
  C_inj = F_A - H(Y'|Y,K2) - I(Y;K2|Y'),
and its Corollary: truncate-and-continue attains the corner, a rewriter provably cannot.

DESIGN.  The two arms are matched as tightly as possible: BOTH force-feed the same prefix of the
inherited document as the opening of the operation's output, BOTH generate the same number of tokens,
BOTH use the same key.  The single difference is what the PROMPT contains:

  TC  (truncate-and-continue)  prompt = task instruction + prefix.   The discarded suffix is absent.
  FR  (full rewrite)           prompt = task instruction + WHOLE document + prefix.

Theorem 2 says the regenerated block is Z = f_{K2}(Y_S) in TC and Z = f_{K2}(Y_S, Y_R) in FR, so the
deficit is zero in the first and positive in the second.

THE OBSERVABLE.  kb/exp/tests/test_deficit_observable.py settles by exhaustive enumeration that the
deficit is real (Q1), that it separates the arms at matched F_A (Q2), and -- decisively -- that the
exponential-race DETECTOR CANNOT SEE IT (Q3): d(TPR||FPR) is only a lower bound on C_inj and does not
realise the gap.  The observable we use instead comes from the identity (Q4, verified to 4e-15)
  I(Y;K2|Y') = I(Y;Y'|K2) - I(Y;Y'),
i.e. the deficit is how much the output still varies with the input once the KEY IS HELD FIXED.  So
we run PAIRED documents that share a prefix and differ only in the suffix, under the SAME key:

  TC must emit byte-identical output for both  (Z depends on the prefix alone).
  FR must not, and the size of the divergence is the deficit.

The TC side is near-tautological by construction -- its two prompts are literally identical -- and is
run anyway as an implementation check: if TC ever diverges, the prefix is leaking into the prompt and
the whole comparison is invalid.  The measurement is the FR side.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from .retention import token_edit
from .runner import chat_prompt, generate, load_model, stop_ids
from .tasks import _build_one, load_sources
from .watermark import Gumbel, detect_gumbel

LAMBDAS = [0.25, 0.375, 0.5, 0.625, 0.75]


def continue_prompt(tok, instruction: str, prefix_ids, whole_doc: str | None):
    """Prompt that force-feeds `prefix_ids` as the opening of the assistant's answer.

    `whole_doc` is None for TC and the full document text for FR: that, and only that, is what
    differs between the arms.  The prefix is appended as raw token ids rather than decoded and
    re-encoded, so both arms are conditioned on exactly the same token sequence and no
    tokenisation drift can enter the comparison.
    """
    instr = instruction if whole_doc is None else (
        instruction + "\n\nFor reference, here is the full passage you are working from:\n"
        + whole_doc)
    head = tok(chat_prompt(tok, instr), add_special_tokens=False)["input_ids"]
    return head + [int(t) for t in prefix_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pairs", type=int, default=24)
    ap.add_argument("--doc-tokens", type=int, default=192)
    ap.add_argument("--lambdas", default=",".join(str(x) for x in LAMBDAS))
    ap.add_argument("--key1", type=int, default=15485863)
    ap.add_argument("--key2", type=int, default=32452843)
    # The observable is conditional on K2, so a single key is an anecdote: we repeat the whole paired
    # comparison under several independent keys and report a rate across them.
    ap.add_argument("--n-keys", type=int, default=3)
    ap.add_argument("--context-width", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    args = ap.parse_args()

    tok, model = load_model(args.model, args.dtype)
    vocab = int(model.get_output_embeddings().weight.shape[0])
    stops = stop_ids(tok)
    sources = load_sources(args.sources, n=max(200, args.n_pairs * 4))
    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    wm1 = Gumbel(vocab_size=vocab, key=args.key1, beta=1.0, context_width=args.context_width)
    wm2s = [Gumbel(vocab_size=vocab, key=args.key2 + 7919 * j, beta=1.0,
                   context_width=args.context_width) for j in range(args.n_keys)]
    lambdas = [float(x) for x in args.lambdas.split(",") if x]
    NOGRID = 10 ** 9

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w")
    t0 = time.time()

    for i in range(args.n_pairs):
        # ---- build a PAIR of documents sharing a prefix and differing in the suffix.
        # Both halves are genuine model output: we generate one document under K1, then re-generate
        # its tail from the same prefix under a different upstream key, so the two documents are
        # equally natural and differ only where we need them to.
        ex0 = _build_one("story", i, sources[i])
        pids0 = tok(chat_prompt(tok, ex0.prompt), add_special_tokens=False)["input_ids"]
        gen.manual_seed(args.seed + 7919 * i)
        dA = generate(tok, model, pids0, wm1, args.doc_tokens, gen, stops,
                      beta_grid_every=NOGRID, drift_every=NOGRID)
        if dA["n"] < args.doc_tokens // 2:
            continue

        for lam in lambdas:
            cut = max(1, int(round(lam * dA["n"])))
            if cut >= dA["n"] - 4:
                continue
            prefix = dA["tokens"][:cut]

            # document B: same prefix, different suffix, produced by a different upstream key
            wmB = Gumbel(vocab_size=vocab, key=args.key1 + 900001, beta=1.0,
                         context_width=args.context_width)
            gen.manual_seed(args.seed + 7919 * i + 31)
            dB = generate(tok, model, pids0 + prefix, wmB, dA["n"] - cut, gen, stops,
                          beta_grid_every=NOGRID, drift_every=NOGRID)
            docA = tok.decode(dA["tokens"], skip_special_tokens=True)
            docB = tok.decode(prefix + dB["tokens"], skip_special_tokens=True)
            if dB["n"] < 4:
                continue

            n_new = dA["n"] - cut
            if dA["tokens"][cut:] == dB["tokens"] or docA == docB:
                # degenerate: the resampled suffix reproduced the original, so the pair
                # carries no contrast for FR to see.  Skip rather than record a vacuous row.
                continue

            row_base = {"model": args.model_name, "pair": i, "lam": lam, "cut": cut,
                        "n_new": n_new, "doc_tokens": dA["n"],
                        "suffix_differs": int(dA["tokens"][cut:] != dB["tokens"])}

            for kidx, wm2 in enumerate(wm2s):
                for arm, sees_whole in (("TC", False), ("FR", True)):
                    outs = []
                    for which, doc in (("A", docA), ("B", docB)):
                        pids = continue_prompt(tok, ex0.prompt, prefix,
                                               doc if sees_whole else None)
                        # SAME key and SAME seed for both members of the pair: any divergence is caused
                        # by the prompt differing, which is the whole point.
                        gen.manual_seed(args.seed + 104729 * i
                                        + zlib.crc32(f"{arm}|{lam}|{kidx}".encode()) % 100003)
                        d = generate(tok, model, pids, wm2, n_new, gen, stops,
                                     beta_grid_every=NOGRID, drift_every=NOGRID)
                        outs.append((which, pids, d))
                    (_, pA, gA), (_, pB, gB) = outs
                    # The comparison is only meaningful if the two prompts really do differ in FR and
                    # really are identical in TC.  Record it rather than assume it: without this, a model
                    # that silently ignores the reference passage is indistinguishable from no deficit.
                    prompt_same = int(list(pA) == list(pB))
                    assert prompt_same == (0 if sees_whole else 1), (
                        f"arm {arm} prompt_same={prompt_same}: the arms are not what they claim to be")
                    ed = token_edit(gA["tokens"], gB["tokens"])
                    identical = int(list(gA["tokens"]) == list(gB["tokens"]))
                    # entropy-weighted divergence: the entropy sitting at positions that changed
                    keep = set(ed["matched"])
                    div_nats = float(sum(h for t, h in enumerate(gA["H"]) if t not in keep))
                    row = dict(row_base)
                    row.update({
                        "arm": arm, "key_idx": kidx, "key2": int(wm2.key),
                        "prompt_same": prompt_same,
                        "prompt_sha_A": zlib.crc32(bytes(str(list(pA)), "utf8")),
                        "prompt_sha_B": zlib.crc32(bytes(str(list(pB)), "utf8")),
                        "identical": identical,
                        "edit_m": ed["m"], "edit_norm": ed["norm"],
                        "divergence_nats": div_nats,
                        "F_A_nats": float(np.sum(gA["H"])),
                        "F_A_nats_B": float(np.sum(gB["H"])),
                        "inj_realised_nats": float(np.sum(gA["LLR"])),
                        "n_out_A": gA["n"], "n_out_B": gB["n"],
                        "inject_A": detect_gumbel(gA["tokens"], pA, wm2),
                        "inject_B": detect_gumbel(gB["tokens"], pB, wm2),
                        "retain_A": detect_gumbel(gA["tokens"], pA, wm1),
                        "prompt_len_A": len(pA), "prompt_len_B": len(pB),
                        "out_tok_A": [int(t) for t in gA["tokens"]],
                        "out_tok_B": [int(t) for t in gB["tokens"]],
                        "text_A": tok.decode(gA["tokens"], skip_special_tokens=True)[:800],
                        "text_B": tok.decode(gB["tokens"], skip_special_tokens=True)[:800],
                    })
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
        print(f"[pair {i}] {time.time()-t0:.0f}s", flush=True)
    fh.close()
    print(f"done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
