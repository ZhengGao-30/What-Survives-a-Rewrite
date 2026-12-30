"""Capacity primitives: tempered distributions, entropy, KL, and beta-solving.

All quantities are in NATS unless a function name says otherwise.

The central objects, for a base next-token distribution p = softmax(logits):

    q_beta  propto  p ** beta            (a tempered / annealed distribution)
    H(beta) = H(q_beta)                  (capacity at that tempering level)
    D(beta) = KL(q_beta || p)            (distortion spent)

Note the identity used throughout: softmax(beta * logits) == p**beta / Z, because
p = softmax(logits) means log p = logits - logsumexp(logits), so
beta * log p = beta * logits - const, and softmax is shift invariant.

Theory facts these functions must satisfy numerically (see tests/test_capacity.py):
    dD/dbeta = (beta - 1) * Var_beta(log p)      <= 0 on beta in [0, 1]
    dH/dbeta = -beta      * Var_beta(log p)      <= 0 on beta in [0, 1]
    dH/dD    = beta / (1 - beta)
"""

from __future__ import annotations

import torch

__all__ = [
    "log_softmax32",
    "entropy_nats",
    "tempered_logprobs",
    "tempered_entropy_kl",
    "var_logp",
    "solve_beta_for_kl",
    "capacity_curve",
]


NEG_FLOOR = -1e30  # finite stand-in for -inf logits so that beta * logit never yields nan
BETA_FLOOR = 1e-3  # beta is never taken to exactly 0: at beta = 0 the tempered law is uniform
                   # over the *whole* vocabulary, which is a measure-zero corner of no interest
                   # and numerically ill-conditioned when some logits are -inf.


def sanitize(logits: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(logits.float(), nan=NEG_FLOOR, neginf=NEG_FLOOR, posinf=0.0)


def log_softmax32(logits: torch.Tensor) -> torch.Tensor:
    """log-softmax in float32 regardless of the input dtype (numerics matter here)."""
    return torch.log_softmax(sanitize(logits), dim=-1)


def entropy_nats(logp: torch.Tensor) -> torch.Tensor:
    """Shannon entropy in nats from log-probabilities, summing over the last axis."""
    p = logp.exp()
    # 0 * log 0 == 0; exp(logp) is exactly 0 only when logp == -inf, and then p*logp is nan.
    return -(p * torch.where(torch.isfinite(logp), logp, torch.zeros_like(logp))).sum(-1)


def tempered_logprobs(logits: torch.Tensor, beta: float) -> torch.Tensor:
    """log of q_beta propto p**beta, i.e. sampling at temperature 1/beta."""
    return torch.log_softmax(sanitize(logits) * float(beta), dim=-1)


def tempered_entropy_kl(logits: torch.Tensor, beta: float):
    """Return (H(q_beta), KL(q_beta || p)) in nats, both with the last axis reduced."""
    logp = log_softmax32(logits)
    logq = tempered_logprobs(logits, beta)
    q = logq.exp()
    finite = torch.isfinite(logq) & torch.isfinite(logp)
    zero = torch.zeros_like(logq)
    h = -(q * torch.where(finite, logq, zero)).sum(-1)
    kl = (q * torch.where(finite, logq - logp, zero)).sum(-1)
    return h, kl


def var_logp(logits: torch.Tensor, beta: float) -> torch.Tensor:
    """Var_{q_beta}( log p ), the quantity appearing in dD/dbeta and dH/dbeta."""
    logp = log_softmax32(logits)
    logq = tempered_logprobs(logits, beta)
    q = logq.exp()
    finite = torch.isfinite(logp)
    zero = torch.zeros_like(logp)
    u = torch.where(finite, logp, zero)
    # CENTRED form.  The uncentred m2 - m1^2 loses the whole answer in float32 when the variance is
    # small: with V = 151936 near-uniform logits, log p ~ -11.93 so m2 ~ m1^2 ~ 142 and the float32
    # ULP there is 1.5e-5, against a true variance of 1.0e-6 -- the uncentred form returned 0 or
    # errors of 600x.  The centred form recovers 1.0014e-6 against a float64 truth of 1.0014e-6.
    m1 = (q * u).sum(-1, keepdim=True)
    return (q * (u - m1) ** 2).sum(-1).clamp_min(0.0)


def solve_beta_for_kl(logits: torch.Tensor, delta: float, tol: float = 1e-7,
                      max_iter: int = 200) -> torch.Tensor:
    """Per-row beta in [0,1] with KL(q_beta || p) == delta, by bisection.

    KL(q_beta||p) is nonincreasing in beta on [0,1] (it is 0 at beta=1 and maximal at
    beta=0), so bisection on the monotone function is exact up to `tol`.  Rows whose
    maximal achievable KL (at the beta floor) is below `delta` return BETA_FLOOR.
    """
    logits = sanitize(logits)
    shape = logits.shape[:-1]
    lo = torch.full(shape, BETA_FLOOR, device=logits.device, dtype=torch.float32)
    hi = torch.ones(shape, device=logits.device, dtype=torch.float32)

    def kl_at(beta: torch.Tensor) -> torch.Tensor:
        logp = log_softmax32(logits)
        logq = torch.log_softmax(logits * beta.unsqueeze(-1), dim=-1)
        q = logq.exp()
        finite = torch.isfinite(logq) & torch.isfinite(logp)
        zero = torch.zeros_like(logq)
        return (q * torch.where(finite, logq - logp, zero)).sum(-1)

    kl_max = kl_at(lo)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        k = kl_at(mid)
        # KL decreasing in beta: if KL(mid) > delta we need a larger beta.
        too_much = k > delta
        lo = torch.where(too_much, mid, lo)
        hi = torch.where(too_much, hi, mid)
        if float((hi - lo).max()) < tol:
            break
    beta = 0.5 * (lo + hi)
    # rows whose maximal achievable KL (at the beta floor) is already below delta: constraint
    # inactive, return the floor.
    return torch.where(kl_max <= delta, torch.full_like(beta, BETA_FLOOR), beta)


def capacity_curve(logits: torch.Tensor, betas) -> dict:
    """Evaluate (KL, H) at a grid of betas.  Returns dict of stacked tensors [len(betas), ...]."""
    hs, kls, vs = [], [], []
    for b in betas:
        h, kl = tempered_entropy_kl(logits, b)
        hs.append(h)
        kls.append(kl)
        vs.append(var_logp(logits, b))
    return {
        "beta": torch.as_tensor(list(betas), dtype=torch.float32),
        "H": torch.stack(hs),
        "KL": torch.stack(kls),
        "var_logp": torch.stack(vs),
    }
