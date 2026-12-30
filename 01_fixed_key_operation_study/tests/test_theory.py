"""Numerical verification of every theory claim the code depends on.

These are not smoke tests: each one checks an equation that appears in the paper.  Run with
    python -m pytest tests -q          (or)      python tests/test_theory.py
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0])

from tcwm.capacity import (capacity_curve, entropy_nats, log_softmax32, solve_beta_for_kl,
                           tempered_entropy_kl, tempered_logprobs, var_logp)
from tcwm.tasks import chrf, levenshtein_ratio
from tcwm.watermark import (KGW, Gumbel, detect_gumbel, detect_kgw, gamma_log10_sf,
                            normal_log10_sf)

RNG = np.random.default_rng(0)
LOG2 = math.log(2.0)


def _logits(v=64, scale=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(v, generator=g) * scale


# ---------------------------------------------------------------- L05: tempering identities

def test_tempered_equals_power():
    """softmax(beta*logits) == p**beta / Z, the identity the whole file rests on."""
    lo = _logits()
    p = log_softmax32(lo).exp()
    for beta in (1.0, 0.7, 0.3, 0.05):
        direct = p ** beta
        direct = direct / direct.sum()
        got = tempered_logprobs(lo, beta).exp()
        assert torch.allclose(direct, got, atol=1e-6), (beta, (direct - got).abs().max())


def test_derivatives_of_H_and_D():
    """dD/dbeta = (beta-1)Var_beta(log p) and dH/dbeta = -beta Var_beta(log p)."""
    lo = _logits(seed=1)
    h = 1e-4
    for beta in (0.9, 0.7, 0.5, 0.3, 0.15):
        Hp, Dp = tempered_entropy_kl(lo, beta + h)
        Hm, Dm = tempered_entropy_kl(lo, beta - h)
        v = float(var_logp(lo, beta))
        dD = float(Dp - Dm) / (2 * h)
        dH = float(Hp - Hm) / (2 * h)
        assert abs(dD - (beta - 1) * v) < 1e-2 * max(1.0, abs(dD)), (beta, dD, (beta - 1) * v)
        assert abs(dH - (-beta * v)) < 1e-2 * max(1.0, abs(dH)), (beta, dH, -beta * v)


def test_dC_ddelta_equals_beta_over_one_minus_beta():
    """The capacity curve's slope is beta/(1-beta)."""
    lo = _logits(seed=2)
    h = 1e-4
    for beta in (0.9, 0.6, 0.4, 0.2):
        Hp, Dp = tempered_entropy_kl(lo, beta + h)
        Hm, Dm = tempered_entropy_kl(lo, beta - h)
        slope = float(Hp - Hm) / float(Dp - Dm)
        want = beta / (1 - beta)
        assert abs(slope - want) < 1e-2 * want, (beta, slope, want)


def test_capacity_curve_monotone_and_concave():
    lo = _logits(seed=3)
    betas = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    c = capacity_curve(lo, betas)
    D = c["KL"].numpy()
    H = c["H"].numpy()
    order = np.argsort(D)
    D, H = D[order], H[order]
    assert np.all(np.diff(D) >= -1e-6), "KL must increase as beta decreases"
    assert np.all(np.diff(H) >= -1e-6), "H must increase with the distortion budget"
    slopes = np.diff(H) / np.maximum(np.diff(D), 1e-12)
    assert np.all(np.diff(slopes) <= 1e-3), f"concavity violated: {slopes}"


def test_solve_beta_roundtrip():
    lo = _logits(seed=4).unsqueeze(0).repeat(5, 1)
    for delta in (0.01, 0.1, 0.5, 1.0):
        beta = solve_beta_for_kl(lo, delta)
        _, kl = tempered_entropy_kl(lo, float(beta[0]))
        assert abs(float(kl[0]) - delta) < 1e-3, (delta, float(kl[0]))


def test_endpoints():
    """beta=1 gives (KL, H) = (0, H(p)); small beta approaches log|V|."""
    lo = _logits(v=32, seed=5)
    h1, k1 = tempered_entropy_kl(lo, 1.0)
    assert abs(float(k1)) < 1e-6
    assert abs(float(h1) - float(entropy_nats(log_softmax32(lo)))) < 1e-6
    h0, _ = tempered_entropy_kl(lo, 1e-4)
    assert abs(float(h0) - math.log(32)) < 1e-3


# ---------------------------------------------------------------- L01: evidence decomposition

def test_evidence_decomposition_exact():
    """E_K D(Q_K||P) == I(Y;K) + D(Qbar||P), by explicit enumeration over a small alphabet."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        V, nk = 6, 5
        P = rng.dirichlet(np.ones(V))
        Q = rng.dirichlet(np.ones(V) * 0.7, size=nk)      # Q[k] = Q_k
        mu = rng.dirichlet(np.ones(nk))
        qbar = (mu[:, None] * Q).sum(0)
        lhs = sum(mu[k] * np.sum(Q[k] * np.log(Q[k] / P)) for k in range(nk))
        # I(Y;K) for the joint mu(k) Q_k(y)
        joint = mu[:, None] * Q
        I = np.sum(joint * np.log(joint / (mu[:, None] * qbar[None, :])))
        rhs = I + np.sum(qbar * np.log(qbar / P))
        assert abs(lhs - rhs) < 1e-10, (lhs, rhs)


def test_capacity_upper_bounds_mutual_information():
    """I(Y;K) <= H(Qbar) always, with equality iff Q_k are point masses."""
    rng = np.random.default_rng(11)
    for _ in range(50):
        V, nk = 8, 4
        Q = rng.dirichlet(np.ones(V) * 0.5, size=nk)
        mu = rng.dirichlet(np.ones(nk))
        qbar = (mu[:, None] * Q).sum(0)
        joint = mu[:, None] * Q
        I = np.sum(joint * np.log(joint / (mu[:, None] * qbar[None, :])))
        H = -np.sum(qbar * np.log(qbar))
        assert I <= H + 1e-12
    # point masses attain it
    V = 5
    mu = rng.dirichlet(np.ones(V))
    Q = np.eye(V)
    qbar = mu
    joint = mu[:, None] * Q
    nz = joint > 0
    I = np.sum(joint[nz] * np.log(joint[nz] / (mu[:, None] * qbar[None, :])[nz]))
    assert abs(I - (-np.sum(mu * np.log(mu)))) < 1e-10


# ---------------------------------------------------------------- L08: conservation law

def test_conservation_law():
    """I(Y';K1) + I(Y';K2) <= I(Y';K1,K2) <= H(Y') for independent keys."""
    rng = np.random.default_rng(13)
    for _ in range(50):
        n1, n2, V = 3, 4, 6
        pk1 = rng.dirichlet(np.ones(n1))
        pk2 = rng.dirichlet(np.ones(n2))
        cond = rng.dirichlet(np.ones(V) * 0.4, size=(n1, n2))   # P(y | k1, k2)
        joint = pk1[:, None, None] * pk2[None, :, None] * cond
        py = joint.sum((0, 1))
        pk1y = joint.sum(1)
        pk2y = joint.sum(0)
        I1 = np.sum(pk1y * np.log(pk1y / (pk1[:, None] * py[None, :])))
        I2 = np.sum(pk2y * np.log(pk2y / (pk2[:, None] * py[None, :])))
        pk12 = pk1[:, None] * pk2[None, :]
        I12 = np.sum(joint * np.log(joint / (pk12[:, :, None] * py[None, None, :])))
        H = -np.sum(py * np.log(py))
        assert I1 + I2 <= I12 + 1e-10, (I1, I2, I12)
        assert I12 <= H + 1e-10


# ---------------------------------------------------------------- L07: the separation example

def test_l07_separation_numbers():
    """The two-step example: H(P) = 1.5 bits, log2(3) at KL = (1/3)log(32/27)."""
    P = np.array([0.5, 0.25, 0.25])            # aa, ba, bb
    H_P = -np.sum(P * np.log2(P))
    assert abs(H_P - 1.5) < 1e-12
    Q = np.ones(3) / 3
    assert abs(-np.sum(Q * np.log2(Q)) - math.log2(3)) < 1e-12
    kl = np.sum(Q * np.log(Q / P))
    assert abs(kl - (1 / 3) * math.log(32 / 27)) < 1e-12
    # token-local best is exactly 1.5 bits at u = 1/2
    def local(u):
        h = -(u * np.log2(u) + (1 - u) * np.log2(1 - u))
        return min(h + (1 - u) * 1.0, h + u * 1.0)
    us = np.linspace(0.01, 0.99, 9999)
    assert abs(max(local(u) for u in us) - 1.5) < 1e-3


# ---------------------------------------------------------------- schemes and detectors

def test_gumbel_race_reproduces_distribution():
    """The exponential race emits token v with probability q(v): the distortion-free property."""
    V = 12
    lo = _logits(v=V, scale=1.0, seed=17)
    q = log_softmax32(lo).exp().numpy()
    g = Gumbel(vocab_size=V, key=99, beta=1.0, context_width=1)
    counts = np.zeros(V)
    N = 40000
    for i in range(N):
        tok, _, _ = g.step(lo, [i])          # a fresh context each draw = fresh uniforms
        counts[tok] += 1
    emp = counts / N
    assert np.max(np.abs(emp - q)) < 4.0 * math.sqrt(0.25 / N) + 0.01, (emp, q)


def test_gumbel_llr_expectation_is_entropy():
    """E[llr] for the race equals H(p): the scheme saturates the token-local capacity."""
    V = 12
    lo = _logits(v=V, scale=1.0, seed=19)
    H = float(entropy_nats(log_softmax32(lo)))
    g = Gumbel(vocab_size=V, key=5, beta=1.0, context_width=1)
    vals = [g.step(lo, [i])[1] for i in range(20000)]
    assert abs(np.mean(vals) - H) < 0.03, (np.mean(vals), H)


def test_tempered_gumbel_marginal_is_tempered():
    V = 10
    lo = _logits(v=V, scale=1.5, seed=23)
    beta = 0.5
    q = tempered_logprobs(lo, beta).exp().numpy()
    g = Gumbel(vocab_size=V, key=7, beta=beta, context_width=1)
    counts = np.zeros(V)
    N = 40000
    for i in range(N):
        counts[g.step(lo, [i])[0]] += 1
    assert np.max(np.abs(counts / N - q)) < 0.02


def test_kgw_llr_matches_definition():
    V = 50
    lo = _logits(v=V, scale=2.0, seed=29)
    w = KGW(vocab_size=V, key=3, gamma=0.25, delta_wm=2.0, context_width=1)
    logp = log_softmax32(lo)
    logq = w.watermarked_logprobs(lo, [1])
    gen = torch.Generator().manual_seed(0)
    tok, llr, h = w.step(lo, [1], gen)
    assert abs(llr - float(logq[tok] - logp[tok])) < 1e-6
    assert abs(h - float(entropy_nats(logp))) < 1e-6


def test_kgw_drift_is_positive_and_small():
    """The green-list boost moves the keyless marginal: D(Qbar||P) > 0 strictly."""
    V = 200
    lo = _logits(v=V, scale=2.0, seed=31)
    w = KGW(vocab_size=V, key=3, gamma=0.25, delta_wm=2.0, context_width=1)
    d = w.drift(lo, [1], n_keys=64)
    assert d > 1e-4, d
    w0 = KGW(vocab_size=V, key=3, gamma=0.25, delta_wm=0.0, context_width=1)
    assert abs(w0.drift(lo, [1], n_keys=16)) < 1e-6


def test_detectors_null_calibration():
    """Under a wrong key the detector statistics match their analytic nulls."""
    V = 500
    rng = np.random.default_rng(37)
    toks = rng.integers(0, V, size=200).tolist()
    zs, gs = [], []
    for trial in range(200):
        k = KGW(vocab_size=V, key=1000 + trial, gamma=0.25, delta_wm=2.0, context_width=1)
        g = Gumbel(vocab_size=V, key=5000 + trial, beta=1.0, context_width=1)
        zs.append(detect_kgw(toks, [7], k)["z"])
        gs.append(detect_gumbel(toks, [7], g)["score"])
    assert abs(np.mean(zs)) < 0.25, np.mean(zs)
    assert 0.7 < np.std(zs) < 1.35, np.std(zs)
    n = len(toks)
    assert abs(np.mean(gs) - n) < 0.35 * math.sqrt(n), (np.mean(gs), n)


def test_detector_null_valid_on_repetitive_text():
    """REGRESSION: repeated (context-seed, token) pairs re-add the identical pseudorandom draw.

    Without de-duplication the wrong-key score on a periodic sequence had sd 86.6 against a nominal
    14.1, and 21% of wrong-key replicates fell below p = 1e-6 -- i.e. the detector was ~1e5 times
    more 'significant' under keys carrying zero information.  Both detectors must now score each
    distinct pair once, which restores the analytic null.
    """
    V = 500
    toks = ([1, 2, 3, 4, 5] * 40)[:200]      # period 5: every context repeats 40 times
    pg, pk = [], []
    for trial in range(300):
        g = Gumbel(vocab_size=V, key=90000 + trial, beta=1.0, context_width=4)
        k = KGW(vocab_size=V, key=70000 + trial, gamma=0.25, delta_wm=2.0, context_width=4)
        pg.append(detect_gumbel(toks, [7], g)["log10_p"])
        pk.append(detect_kgw(toks, [7], k)["log10_p"])
    for name, ps in (("gumbel", pg), ("kgw", pk)):
        frac6 = np.mean([p < -6 for p in ps])
        frac2 = np.mean([p < -2 for p in ps])
        assert frac6 <= 0.01, f"{name}: P[p<1e-6] under a wrong key = {frac6}"
        assert frac2 <= 0.08, f"{name}: P[p<1e-2] under a wrong key = {frac2}"
    # and the dedup must actually be biting on this input
    g = Gumbel(vocab_size=V, key=1, beta=1.0, context_width=4)
    r = detect_gumbel(toks, [7], g)
    assert r["n"] < 20 and r["n_raw"] == 200, r


def test_detectors_fire_on_watermarked_text():
    V = 500
    lo = torch.stack([_logits(v=V, scale=1.5, seed=100 + i) for i in range(120)])
    g = Gumbel(vocab_size=V, key=42, beta=1.0, context_width=1)
    ctx, toks = [7], []
    for i in range(120):
        t, _, _ = g.step(lo[i], ctx)
        toks.append(t)
        ctx.append(t)
    r = detect_gumbel(toks, [7], g)
    assert r["log10_p"] < -5, r


def test_tail_functions():
    assert abs(normal_log10_sf(0.0) - math.log10(0.5)) < 1e-9
    assert abs(normal_log10_sf(1.959964) - math.log10(0.025)) < 1e-4
    assert abs(normal_log10_sf(6.0) - math.log10(9.865876e-10)) < 1e-3
    # far tail must not underflow to -inf
    assert normal_log10_sf(40.0) < -300 and math.isfinite(normal_log10_sf(40.0))
    # Gamma(1,1) survival = exp(-x)
    assert abs(gamma_log10_sf(3.0, 1) - (-3.0 / math.log(10))) < 1e-9
    # Gamma(n,1) mean is n, so the survival at the mean is near 1/2 for large n
    assert -0.45 < gamma_log10_sf(50.0, 50) < -0.2


def test_string_metrics():
    assert abs(chrf("abc def", "abc def") - 1.0) < 1e-9
    assert chrf("completely different", "abc def") < 0.35
    assert abs(levenshtein_ratio("kitten", "kitten") - 1.0) < 1e-9
    assert abs(levenshtein_ratio("kitten", "sitting") - (1 - 3 / 7)) < 1e-9


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print("ALL PASS" if fails == 0 else f"{fails} FAILURES")
    sys.exit(1 if fails else 0)
