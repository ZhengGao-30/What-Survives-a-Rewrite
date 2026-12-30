"""Watermarking schemes and their detectors, plus per-step evidence accounting.

Schemes implemented
-------------------
* ``KGW``    - Kirchenbauer et al. green-list logit boost (constant boost ``delta_wm``).
* ``Gumbel`` - Aaronson-style exponential race / Gumbel-max sampling.  ``beta = 1`` is the
  standard distortion-free scheme; ``beta < 1`` runs the race on the tempered distribution
  ``q_beta propto p ** beta``, which Proposition L06 says is optimal among token-local schemes.

Evidence accounting (all in nats, per emitted token)
----------------------------------------------------
    llr_t   = log q_t(y_t) - log p_t(y_t)     realised evidence for a key-holding detector
    drift_t = KL( qbar_t || p_t )             key-independent (public) part
    H_t     = H(p_t)                          base-model capacity budget at that step

E_K D(Q_K||P) = I(Y;K) + D(Qbar||P)  (Lemma L01), so the *secret* part is estimated as
mean(llr) - mean(drift).  For a scheme that is deterministic given the key (Gumbel), q_t is a
point mass, so llr_t = -log p_t(y_t) and its expectation is exactly H(p_t): the scheme
saturates the token-local capacity.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from .capacity import entropy_nats, log_softmax32, tempered_logprobs

__all__ = ["KGW", "Gumbel", "detect_kgw", "detect_gumbel", "context_seed",
           "normal_log10_sf", "gamma_log10_sf"]

NEG_FLOOR = -1e30  # finite stand-in for -inf logits, so that beta * logit never yields nan


def context_seed(key: int, context, width: int) -> int:
    """Deterministic 63-bit seed from the key and the last ``width`` context tokens."""
    ctx = list(context)[-width:] if width > 0 else []
    payload = b"|".join([str(int(key)).encode()] + [str(int(t)).encode() for t in ctx])
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") >> 1


def _sanitize(logits: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(logits.float(), nan=NEG_FLOOR, neginf=NEG_FLOOR, posinf=0.0)


@dataclass
class KGW:
    """Green-list watermark: add ``delta_wm`` to the logits of a pseudorandom gamma-fraction."""

    vocab_size: int
    key: int = 15485863
    gamma: float = 0.25
    delta_wm: float = 2.0
    context_width: int = 4

    def green_mask(self, context, key: int | None = None) -> torch.Tensor:
        seed = context_seed(self.key if key is None else key, context, self.context_width)
        rng = np.random.default_rng(seed)
        n_green = int(self.gamma * self.vocab_size)
        green = rng.permutation(self.vocab_size)[:n_green]
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[torch.from_numpy(green.astype(np.int64))] = True
        return mask

    def watermarked_logprobs(self, logits: torch.Tensor, context, key=None) -> torch.Tensor:
        mask = self.green_mask(context, key).to(logits.device)
        return torch.log_softmax(_sanitize(logits) + self.delta_wm * mask.float(), dim=-1)

    def step(self, logits: torch.Tensor, context, generator: torch.Generator | None = None):
        """Sample one token.  Returns (token, llr_nats, base_entropy_nats)."""
        logp = log_softmax32(_sanitize(logits))
        logq = self.watermarked_logprobs(logits, context)
        tok = int(torch.multinomial(logq.exp(), 1, generator=generator).item())
        return tok, float(logq[tok] - logp[tok]), float(entropy_nats(logp))

    def qbar_stats(self, logits: torch.Tensor, context, n_keys: int = 32, rng_seed: int = 0):
        """Return (KL(qbar||p), H(qbar)) for the key-averaged output law, jackknife-debiased.

        H(qbar) is the operation's true fresh entropy H(Y'|Y) when the stage-2 scheme is this one:
        for a scheme that SAMPLES rather than being deterministic given the key, sum_t H(p_t) is the
        entropy of the wrong distribution and using it would misstate the L1 injection cap.

        Both functionals are curved in qbar (the Hessian of each is diag(1/q)), so the plug-in
        estimate from a finite key sample is biased -- KL upward, H downward -- and the bias is NOT
        a small correction: measured against a 20000-key ground truth it is about 0.57/n_keys nats
        per token, i.e. 43x the true value at n_keys=8.  We therefore apply the Richardson/jackknife
        correction  2*F(all) - mean(F(half1), F(half2)),  which removes the leading 1/n term and was
        verified to bring the n=16 KL estimate from 0.037 to 0.006 against a truth of 0.0017.
        """
        logp = log_softmax32(_sanitize(logits))
        rs = np.random.default_rng(rng_seed)
        probs = []
        for _ in range(n_keys):
            k = int(rs.integers(1, 2**62))
            probs.append(self.watermarked_logprobs(logits, context, key=k).exp())

        def stats(chunk):
            qbar = torch.stack(chunk).mean(0)
            qbar = qbar / qbar.sum()
            good = qbar > 0
            return (float((qbar[good] * (qbar[good].log() - logp[good])).sum()),
                    float(-(qbar[good] * qbar[good].log()).sum()))

        kl_all, h_all = stats(probs)
        half = max(1, n_keys // 2)
        kl_a, h_a = stats(probs[:half])
        kl_b, h_b = stats(probs[half:]) if n_keys > 1 else (kl_a, h_a)
        kl = 2.0 * kl_all - 0.5 * (kl_a + kl_b)
        h = 2.0 * h_all - 0.5 * (h_a + h_b)
        return max(0.0, kl), h

    def drift(self, logits: torch.Tensor, context, n_keys: int = 16, rng_seed: int = 0) -> float:
        """Monte-Carlo estimate of KL(qbar || p), the public (key-independent) evidence.

        qbar = E_key[ softmax(logits + delta * 1_green(key)) ].  Estimated with ``n_keys``
        independent green lists; the estimator is biased upward by O(1/n_keys) because KL is
        convex in its first argument, so it is a conservative (over-)estimate of the drift and
        therefore an *under*-estimate of the secret part.  Reported with the bias direction.
        """
        logp = log_softmax32(_sanitize(logits))
        acc = torch.zeros_like(logp)
        rs = np.random.default_rng(rng_seed)
        for _ in range(n_keys):
            k = int(rs.integers(1, 2**62))
            acc += self.watermarked_logprobs(logits, context, key=k).exp()
        qbar = acc / n_keys
        qbar = qbar / qbar.sum()
        good = qbar > 0
        return float((qbar[good] * (qbar[good].log() - logp[good])).sum())


@dataclass
class Gumbel:
    """Exponential-race (Aaronson) sampling on q_beta propto p ** beta."""

    vocab_size: int
    key: int = 15485863
    beta: float = 1.0
    context_width: int = 4

    def uniforms(self, context, key: int | None = None) -> np.ndarray:
        """Key-derived i.i.d. Uniform(0,1) scores, one per vocabulary item.

        Kept in float64 deliberately.  ``default_rng().random()`` returns values in [0, 1), but
        casting to float32 rounds everything within 3e-8 of 1 up to exactly 1.0 -- which happens
        for roughly one in 2e7 draws, i.e. about once every 130 steps at a 150k vocabulary, and
        then -log(-log u) is -inf in generation and log1p(-u) raises in detection.  float64 keeps
        u strictly below 1 with 2^-53 resolution, so no clamping is needed anywhere.
        """
        seed = context_seed(self.key if key is None else key, context, self.context_width)
        return np.random.default_rng(seed).random(self.vocab_size)

    def step(self, logits: torch.Tensor, context, generator: torch.Generator | None = None):
        """Sample one token by the exponential race.  Returns (token, llr_nats, entropy_nats)."""
        logits = _sanitize(logits)
        logp = log_softmax32(logits)
        logq = logp if self.beta == 1.0 else tempered_logprobs(logits, self.beta)
        # argmax_v u_v ** (1/q_v)  ==  argmax_v  log q_v - log(-log u_v).
        # The Gumbel variate is formed in float64 (u is strictly inside (0,1) there) and only then
        # cast, so no clamping is needed and no -inf can appear.
        gumbel = torch.from_numpy(-np.log(-np.log(self.uniforms(context))))
        tok = int(torch.argmax(logq + gumbel.to(logits.device, torch.float32)).item())
        # Deterministic given the key, so the key-conditional law is a point mass and the
        # realised log-likelihood ratio against the base model is the base-model surprisal.
        return tok, float(-logp[tok]), float(entropy_nats(logp))

    def drift(self, logits: torch.Tensor, context, n_keys: int = 0, rng_seed: int = 0) -> float:
        """KL(qbar || p).  Exact: qbar is q_beta (the race reproduces its input distribution),
        so this is 0 at beta = 1 and KL(q_beta || p) otherwise."""
        if self.beta == 1.0:
            return 0.0
        logits = _sanitize(logits)
        logp = log_softmax32(logits)
        logq = tempered_logprobs(logits, self.beta)
        q = logq.exp()
        return float((q * (logq - logp)).sum())


# --------------------------------------------------------------------------------------
# Analytic tail probabilities (no scipy dependency).
# --------------------------------------------------------------------------------------

def normal_log10_sf(z: float) -> float:
    """log10 P[N(0,1) > z], accurate in the far tail via a continued-fraction-free expansion."""
    if z < 8.0:
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
        return math.log10(p) if p > 0 else -math.inf
    # asymptotic: phi(z)/z * (1 - 1/z^2 + 3/z^4 - 15/z^6)
    ln_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
    series = 1.0 - 1.0 / z**2 + 3.0 / z**4 - 15.0 / z**6
    return (ln_phi - math.log(z) + math.log(series)) / math.log(10.0)


def gamma_log10_sf(x: float, n: int) -> float:
    """log10 P[Gamma(n, 1) > x] using the exact finite sum for integer shape n:
    P = exp(-x) * sum_{j=0}^{n-1} x^j / j!   (computed in log space)."""
    if n <= 0:
        return 0.0
    if x <= 0:
        return 0.0
    # log-sum-exp over j of (j*log x - lgamma(j+1))
    terms = [j * math.log(x) - math.lgamma(j + 1) for j in range(n)]
    m = max(terms)
    s = m + math.log(sum(math.exp(t - m) for t in terms))
    return (-x + s) / math.log(10.0)


# Both detectors score each distinct (context-seed, token) pair ONCE.  This is not a refinement,
# it is required for the null to be valid: a repeated pair re-adds the identical pseudorandom draw,
# so the summands are not independent and the nominal Gamma(n,1) / Binomial(n,gamma) nulls fail
# badly on repetitive text.  Measured on a period-5 repeating sequence of 200 tokens with 400 wrong
# keys: without dedup the wrong-key score has sd 86.6 against a nominal 14.1 and P[p<1e-6] = 0.21;
# with dedup the same null gives P[p<1e-2] = 0.007.  Deduplicating by the PAIR rather than by the
# seed is the least-lossy valid rule, since distinct tokens under one seed are still independent.

def detect_kgw(tokens, prompt_tokens, scheme: KGW, key: int | None = None) -> dict:
    """Green-token count z-test over distinct (seed, token) pairs; under H0 it is Binomial(n, gamma)."""
    ctx = list(prompt_tokens)
    hits, n, seen = 0, 0, set()
    for tok in tokens:
        seed = context_seed(scheme.key if key is None else key, ctx, scheme.context_width)
        pair = (seed, int(tok))
        if pair not in seen:
            seen.add(pair)
            hits += int(bool(scheme.green_mask(ctx, key)[int(tok)]))
            n += 1
        ctx.append(int(tok))
    if n == 0:
        return {"n": 0, "score": 0.0, "z": 0.0, "log10_p": 0.0, "n_raw": len(tokens)}
    g = scheme.gamma
    z = (hits - g * n) / math.sqrt(n * g * (1 - g))
    return {"n": n, "score": float(hits), "z": float(z), "log10_p": normal_log10_sf(z),
            "n_raw": len(tokens)}


def detect_gumbel(tokens, prompt_tokens, scheme: Gumbel, key: int | None = None) -> dict:
    """Sum of -log(1-u) over distinct (seed, token) pairs; under H0 the sum is Gamma(n, 1)."""
    ctx = list(prompt_tokens)
    total, n, seen = 0.0, 0, set()
    for tok in tokens:
        seed = context_seed(scheme.key if key is None else key, ctx, scheme.context_width)
        pair = (seed, int(tok))
        if pair not in seen:
            seen.add(pair)
            # u is float64 in [0,1); log1p(-u) is finite for every value the generator can produce.
            total += -math.log1p(-float(scheme.uniforms(ctx, key)[int(tok)]))
            n += 1
        ctx.append(int(tok))
    if n == 0:
        return {"n": 0, "score": 0.0, "z": 0.0, "log10_p": 0.0, "n_raw": len(tokens)}
    return {"n": n, "score": float(total), "z": (total - n) / math.sqrt(n),
            "log10_p": gamma_log10_sf(total, n), "n_raw": len(tokens)}
