"""Main experiment: measure task-conditioned capacity and watermark evidence side by side.

For each (model, task, example, scheme) we generate one continuation token by token and record,
per step, the base-model entropy H(p_t), the realised evidence llr_t, the tempered capacity
curve (H(q_beta), KL(q_beta||p)) on a beta grid, and the public drift.  We then run every
detector on the result, both with the true key and with wrong keys (an empirical null).

Everything is single-sequence and deterministic given --seed, which is deliberate: correctness
and reproducibility matter more here than throughput.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib

import numpy as np
import torch

from .capacity import entropy_nats, log_softmax32, tempered_entropy_kl
from .tasks import Example, TASK_ORDER, build_examples, load_sources, verify
from .watermark import KGW, Gumbel, detect_gumbel, detect_kgw

BETAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


# --------------------------------------------------------------------------------------

def load_model(path: str, dtype: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if dtype == "auto":
        td = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() \
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
    else:
        td = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=td, local_files_only=True)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
    return tok, model


def chat_prompt(tok, prompt: str) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt + "\n\n"


def stop_ids(tok) -> set:
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for s in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>"):
        i = tok.convert_tokens_to_ids(s)
        if i is not None and i >= 0 and i != getattr(tok, "unk_token_id", -1):
            ids.add(int(i))
    return ids


# --------------------------------------------------------------------------------------

@torch.no_grad()
def generate(tok, model, prompt_ids, scheme, max_new_tokens, gen: torch.Generator,
             stops: set, beta_grid_every: int = 4, drift_every: int = 8,
             drift_keys: int = 16):
    """One watermarked (or base) generation with full per-step accounting."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], device=device)
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1, :]

    ctx = list(prompt_ids)
    toks, H, LLR, SURP, VAR = [], [], [], [], []
    curve_H, curve_KL, drift, qbar_H = [], [], [], []
    n_bad_rows = 0
    seeds_seen = {}
    collisions = 0

    # Restrict every logits row to the ids the scheme may sample, which is also the set the next
    # forward pass can embed (see `model_vocab`).  Slicing here rather than in each scheme keeps the
    # invariant in one place: len(logits) == scheme.vocab_size at every call site below.
    vsz = getattr(scheme, "vocab_size", None)
    if vsz is not None and logits.shape[-1] > vsz:
        logits = logits[:vsz]

    for step in range(max_new_tokens):
        # A blown-up LM head (whole row nan/inf) would be sanitised into a uniform distribution and
        # silently reported as the MAXIMUM possible per-token capacity, log|V|.  That is the single
        # most flattering wrong answer, so count it rather than average it in.  Unreachable with the
        # bf16 this cluster selects, but the guard is free.
        if not bool(torch.isfinite(logits).any()) or bool(torch.isposinf(logits).any()):
            n_bad_rows += 1

        if scheme is None:  # base model, plain ancestral sampling
            logp = log_softmax32(logits)
            tok_id = int(torch.multinomial(logp.exp(), 1, generator=gen).item())
            llr, h = 0.0, float(entropy_nats(logp))
        else:
            tok_id, llr, h = scheme.step(logits, ctx, gen)
            logp = log_softmax32(logits)

        if step % beta_grid_every == 0:
            hs, kls = [], []
            for b in BETAS:
                hb, kb = tempered_entropy_kl(logits, b)
                hs.append(float(hb))
                kls.append(float(kb))
            curve_H.append(hs)
            curve_KL.append(kls)
        if scheme is not None and step % drift_every == 0:
            if hasattr(scheme, "qbar_stats"):
                kl, hq = scheme.qbar_stats(logits, ctx, n_keys=drift_keys, rng_seed=1234 + step)
                drift.append(kl)
                qbar_H.append(hq)
            else:
                drift.append(scheme.drift(logits, ctx, n_keys=drift_keys, rng_seed=1234 + step))

        if scheme is not None:
            from .watermark import context_seed
            s = context_seed(scheme.key, ctx, scheme.context_width)
            collisions += int(s in seeds_seen)
            seeds_seen[s] = 1

        toks.append(tok_id)
        H.append(h)
        LLR.append(llr)
        SURP.append(float(-logp[tok_id]))
        # Var_p(-log p) at this step: needed to turn "inj_realised vs F_A" into a z-statistic
        # rather than a coin flip, since for a distortion-free race the two are the same
        # population quantity and their difference is pure Monte-Carlo noise.
        pq = logp.exp()
        VAR.append(float((pq * (logp + h) ** 2).sum()))  # centred: E_p[(-log p - H)^2]
        ctx.append(tok_id)
        if tok_id in stops:
            break

        step_out = model(input_ids=torch.tensor([[tok_id]], device=device),
                         past_key_values=past, use_cache=True)
        past = step_out.past_key_values
        logits = step_out.logits[0, -1, :]
        if vsz is not None and logits.shape[-1] > vsz:
            logits = logits[:vsz]

    return {
        "tokens": toks,
        "H": H,
        "LLR": LLR,
        "SURP": SURP,
        "VAR": VAR,
        "curve_H": curve_H,
        "curve_KL": curve_KL,
        "drift": drift,
        "qbar_H": qbar_H,
        "collisions": collisions,
        "n_bad_rows": n_bad_rows,
        "n": len(toks),
    }


@torch.no_grad()
def teacher_H(model, prompt_ids, token_ids) -> list:
    """Per-position base-model entropy of ``token_ids`` continued from ``prompt_ids``.

    ``generate`` records H(p_t | Y^(h-1), x_op), whose sum is F_A -- the entropy of the text *as a
    rewrite*.  The next hop needs the MARGINAL profile H(Y^(h) | X) -- the entropy of the same text
    *as a document* -- because that is what M_A = I(Y;Y') is a share of.  For a near-identity
    operation the two differ by two orders of magnitude (a copy has almost no conditional entropy but
    carries almost all of the document's marginal entropy), and using the former at hop 2 makes the
    recorded data appear to violate the retention cap.  One non-incremental forward pass per row.
    """
    if not len(token_ids):
        return []
    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids) + list(token_ids)], device=device)
    lg = model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1, :]
    return [float(entropy_nats(log_softmax32(lg[t]))) for t in range(lg.shape[0])]


def summarise(rec: dict) -> dict:
    n = max(1, rec["n"])
    cH = np.array(rec["curve_H"]) if rec["curve_H"] else np.zeros((1, len(BETAS)))
    cK = np.array(rec["curve_KL"]) if rec["curve_KL"] else np.zeros((1, len(BETAS)))
    return {
        "n_tokens": rec["n"],
        "H_mean": float(np.mean(rec["H"])) if rec["H"] else 0.0,
        "H_total": float(np.sum(rec["H"])),
        "llr_mean": float(np.mean(rec["LLR"])) if rec["LLR"] else 0.0,
        "llr_total": float(np.sum(rec["LLR"])),
        "surp_mean": float(np.mean(rec["SURP"])) if rec["SURP"] else 0.0,
        "drift_mean": float(np.mean(rec["drift"])) if rec["drift"] else 0.0,
        "curve_H_mean": cH.mean(0).tolist(),
        "curve_KL_mean": cK.mean(0).tolist(),
        "collision_rate": rec["collisions"] / n,
    }


def model_vocab(model) -> int:
    """Token ids valid BOTH as an lm_head column and as an input-embedding row.

    Some checkpoints expose an output projection wider than the input embedding table -- Gemma-3's
    multimodal wrapper does, and so does any model with a padded lm_head.  Sampling an id from the
    wider range then feeds the NEXT step an id the embedding cannot look up, which surfaces as a CUDA
    device-side assert one step later, far from its cause.  Taking the minimum makes the sampling
    support exactly the set of ids that can be fed back in.
    """
    out = int(model.get_output_embeddings().weight.shape[0])
    try:
        inp = int(model.get_input_embeddings().weight.shape[0])
    except (AttributeError, TypeError):
        inp = out
    return min(out, inp)


def build_schemes(spec: str, vocab: int, key: int, ctxw: int):
    out = {}
    for name in spec.split(","):
        name = name.strip()
        if not name:
            continue
        if name == "base":
            out["base"] = None
        elif name.startswith("kgw"):
            d = float(name.split("_d")[1]) if "_d" in name else 2.0
            g = float(name.split("_g")[1].split("_")[0]) if "_g" in name else 0.25
            out[name] = KGW(vocab_size=vocab, key=key, gamma=g, delta_wm=d, context_width=ctxw)
        elif name.startswith("gumbel"):
            b = float(name.split("_b")[1]) if "_b" in name else 1.0
            out[name] = Gumbel(vocab_size=vocab, key=key, beta=b, context_width=ctxw)
        else:
            raise ValueError(f"unknown scheme {name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASK_ORDER))
    ap.add_argument("--schemes", default="base,kgw_d2.0,kgw_d1.0,gumbel_b1.0,gumbel_b0.7")
    ap.add_argument("--per-task", type=int, default=25)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--key", type=int, default=15485863)
    ap.add_argument("--context-width", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--wrong-keys", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="cap total generations (smoke test)")
    args = ap.parse_args()

    tok, model = load_model(args.model, args.dtype)
    vocab = model_vocab(model)
    stops = stop_ids(tok)
    tasks = [t for t in args.tasks.split(",") if t]
    sources = load_sources(args.sources, n=max(200, args.per_task * 4))
    examples = build_examples(sources, tasks=tasks, per_task=args.per_task)
    schemes = build_schemes(args.schemes, vocab, args.key, args.context_width)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fh = open(args.out, "w")
    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    done, t0 = 0, time.time()

    for ex in examples:
        text = chat_prompt(tok, ex.prompt)
        prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
        for sname, scheme in schemes.items():
            if args.limit and done >= args.limit:
                break
            # zlib.crc32 (not Python's hash()) so that seeds are stable across processes
            gen.manual_seed(args.seed + 1000003 * ex.idx
                            + zlib.crc32((ex.task + "|" + sname).encode()) % 100003)
            rec = generate(tok, model, prompt_ids, scheme, args.max_new_tokens, gen, stops)
            out_text = tok.decode(rec["tokens"], skip_special_tokens=True)
            row = {
                "model": args.model_name, "task": ex.task, "idx": ex.idx, "scheme": sname,
                "text": out_text[:4000],
                **summarise(rec),
                "fidelity": verify(ex, out_text),
            }
            # detectors: true key and wrong keys (empirical null)
            det = {}
            kgw_probe = KGW(vocab_size=vocab, key=args.key, gamma=0.25, delta_wm=2.0,
                            context_width=args.context_width)
            gum_probe = Gumbel(vocab_size=vocab, key=args.key, beta=1.0,
                               context_width=args.context_width)
            det["kgw_true"] = detect_kgw(rec["tokens"], prompt_ids, kgw_probe)
            det["gumbel_true"] = detect_gumbel(rec["tokens"], prompt_ids, gum_probe)
            det["kgw_wrong"] = [detect_kgw(rec["tokens"], prompt_ids, kgw_probe,
                                           key=args.key + 7919 * (j + 1))
                                for j in range(args.wrong_keys)]
            det["gumbel_wrong"] = [detect_gumbel(rec["tokens"], prompt_ids, gum_probe,
                                                 key=args.key + 7919 * (j + 1))
                                   for j in range(args.wrong_keys)]
            row["detect"] = det
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done += 1
            if done % 20 == 0:
                print(f"[{done}] {time.time()-t0:.0f}s  {ex.task}/{sname}", flush=True)
        if args.limit and done >= args.limit:
            break
    fh.close()
    print(f"done: {done} generations in {time.time()-t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
