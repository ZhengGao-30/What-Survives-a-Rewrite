"""Brute-force numerical verification of the operation theorems (L1, L2, L3).

Everything here is exact enumeration over small alphabets: we build the full joint law of
(K1, Y, K2, Y') with the model's Markov structure and compute every mutual information directly.
No sampling, no estimator -- if a theorem is false these tests fail deterministically.

Run:  python3 tests/test_operation_theorems.py
"""

from __future__ import annotations

import itertools
import math
import sys

import numpy as np

RNG = np.random.default_rng(20260811)


def _mi(joint, axes_a, axes_b):
    """Mutual information I(A;B) in nats from a full joint array, A = axes_a, B = axes_b."""
    keep = tuple(sorted(axes_a + axes_b))
    drop = tuple(i for i in range(joint.ndim) if i not in keep)
    p = joint.sum(axis=drop) if drop else joint
    # after summing, the surviving axes are in increasing order; locate a and b within them
    pos = {ax: i for i, ax in enumerate(keep)}
    a_ax = tuple(pos[ax] for ax in axes_a)
    b_ax = tuple(pos[ax] for ax in axes_b)
    pa = p.sum(axis=b_ax, keepdims=True)
    pb = p.sum(axis=a_ax, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = p * (np.log(p) - np.log(pa) - np.log(pb))
    return float(np.nansum(np.where(p > 0, t, 0.0)))


def _ent(joint, axes):
    drop = tuple(i for i in range(joint.ndim) if i not in axes)
    p = joint.sum(axis=drop) if drop else joint
    with np.errstate(divide="ignore"):
        return float(-np.nansum(np.where(p > 0, p * np.log(p), 0.0)))


def _cond_ent(joint, axes_a, axes_b):
    """H(A|B) = H(A,B) - H(B)."""
    return _ent(joint, tuple(sorted(axes_a + axes_b))) - _ent(joint, axes_b)


def build_joint(nK1, nY, nK2, nYp, up, op):
    """joint[k1, y, k2, y'] = mu1(k1) up(y|k1) mu2(k2) op(y'|y,k2)."""
    mu1 = np.ones(nK1) / nK1
    mu2 = np.ones(nK2) / nK2
    j = (mu1[:, None, None, None] * up[:, :, None, None]
         * mu2[None, None, :, None] * op[None, :, :, :])
    return j / j.sum()


# axes: 0 = K1, 1 = Y, 2 = K2, 3 = Y'

def test_L1_rigid_split():
    """C_inj <= H(Y'|Y) and C_ret <= I(Y;Y'), and the two caps sum to H(Y')."""
    worst = 0.0
    for trial in range(400):
        nK1, nY, nK2, nYp = 3, 4, 3, 4
        up = RNG.dirichlet(np.ones(nY) * 0.6, size=nK1)
        op = RNG.dirichlet(np.ones(nYp) * 0.6, size=(nY, nK2))
        j = build_joint(nK1, nY, nK2, nYp, up, op)
        C_inj = _mi(j, (3,), (2,))
        C_ret = _mi(j, (3,), (0,))
        F_A = _cond_ent(j, (3,), (1,))
        M_A = _mi(j, (1,), (3,))
        assert C_inj <= F_A + 1e-9, (trial, C_inj, F_A)
        assert C_ret <= M_A + 1e-9, (trial, C_ret, M_A)
        assert abs(F_A + M_A - _ent(j, (3,))) < 1e-9
        # the rectangle is inside the simplex, and the simplex bound is implied
        assert C_inj + C_ret <= _ent(j, (3,)) + 1e-9
        worst = max(worst, C_inj + C_ret - _ent(j, (3,)))
    print(f"    worst simplex slack: {worst:.2e}")


def test_L1_rectangle_strictly_inside_simplex():
    """There are operations for which the simplex bound is loose by an arbitrary amount."""
    # a pure-copy operation: Y' = Y.  Then F_A = 0, so the simplex allows C_inj = H(Y') but the
    # rectangle allows only 0.
    nK1, nY, nK2 = 4, 4, 3
    up = np.eye(nY)[:nK1]                      # Y determined by K1
    op = np.zeros((nY, nK2, nY))
    for y in range(nY):
        op[y, :, y] = 1.0                      # copy
    j = build_joint(nK1, nY, nK2, nY, up, op)
    C_inj, C_ret = _mi(j, (3,), (2,)), _mi(j, (3,), (0,))
    F_A, M_A, H = _cond_ent(j, (3,), (1,)), _mi(j, (1,), (3,)), _ent(j, (3,))
    assert abs(C_inj) < 1e-12 and abs(F_A) < 1e-12
    assert abs(C_ret - math.log(nK1)) < 1e-12
    assert abs(M_A - H) < 1e-12
    print(f"    copy: (C_inj,C_ret)=({C_inj:.3f},{C_ret:.3f})  rectangle=[0,{F_A:.3f}]x[0,{M_A:.3f}]"
          f"  simplex bound={H:.3f}")


def cond_mi(j, A, B, C):
    """I(A;B|C) = H(A,C) + H(B,C) - H(A,B,C) - H(C)."""
    return (_ent(j, tuple(sorted(A + C))) + _ent(j, tuple(sorted(B + C)))
            - _ent(j, tuple(sorted(A + B + C))) - _ent(j, C))


def test_L2_exact_decomposition():
    """C_inj = F_A - H(Y'|Y,K2) - I(Y;K2|Y')  and  C_ret = M_A - I(Y';Y|K1), exactly."""
    w1 = w2 = 0.0
    for _ in range(500):
        nK1, nY, nK2, nYp = 3, 4, 3, 4
        up = RNG.dirichlet(np.ones(nY) * 0.6, size=nK1)
        op = RNG.dirichlet(np.ones(nYp) * 0.6, size=(nY, nK2))
        j = build_joint(nK1, nY, nK2, nYp, up, op)
        C_inj, C_ret = _mi(j, (3,), (2,)), _mi(j, (3,), (0,))
        F_A, M_A = _cond_ent(j, (3,), (1,)), _mi(j, (1,), (3,))
        rhs1 = F_A - (_ent(j, (1, 2, 3)) - _ent(j, (1, 2))) - cond_mi(j, (1,), (2,), (3,))
        rhs2 = M_A - cond_mi(j, (3,), (1,), (0,))
        w1 = max(w1, abs(C_inj - rhs1))
        w2 = max(w2, abs(C_ret - rhs2))
    assert w1 < 1e-9 and w2 < 1e-9, (w1, w2)
    print(f"    max error: injection {w1:.2e}, retention {w2:.2e}")


def test_L2_corner_NOT_attained_without_H3():
    """REGRESSION: an operation whose fresh text depends on the DISCARDED input loses injection.

    The earlier statement of the achievability theorem claimed C_inj = F_A for select-and-regenerate
    operations in general.  That is false: with K2 ranging over all functions of the whole input, the
    corner is missed by exactly I(Y;K2|Y'), here a factor of two.
    """
    # Y = (Y_S, Y_R) in {0,1}^2 determined by K1; Z = phi_{K2}(Y) with K2 over all 16 truth tables
    nK1 = nY = 4
    up = np.eye(nY)
    tables = [[(k >> i) & 1 for i in range(4)] for k in range(16)]
    nK2, nYp = 16, 4                      # Y' = (Y_S, Z) encoded as 2*Y_S + Z
    op = np.zeros((nY, nK2, nYp))
    for y in range(nY):
        yS = y >> 1
        for k2 in range(nK2):
            op[y, k2, 2 * yS + tables[k2][y]] = 1.0
    j = build_joint(nK1, nY, nK2, nYp, up, op)
    C_inj = _mi(j, (3,), (2,))
    F_A = _cond_ent(j, (3,), (1,))
    gap = cond_mi(j, (1,), (2,), (3,))
    assert abs(F_A - math.log(2)) < 1e-9, F_A
    assert abs(C_inj - F_A / 2) < 1e-9, (C_inj, F_A)
    assert abs((F_A - C_inj) - gap) < 1e-9, (F_A - C_inj, gap)
    print(f"    F_A={F_A:.4f}, C_inj={C_inj:.4f} (= F_A/2), deficit I(Y;K2|Y')={gap:.4f}")


def test_L2_corner_under_H3():
    """Under the conditional-independence hypothesis (H3) the corner IS attained."""
    # Y = (Y_S, Y_R) with Y_S determined by K1; the operation copies Y_S and regenerates the rest
    # deterministically from K2.  Alphabets: Y_S in [3], Y_R in [2], K2 in [2].
    nS, nR, nK2 = 3, 2, 2
    nK1, nY, nYp = nS, nS * nR, nS * nK2
    up = np.zeros((nK1, nY))
    for k1 in range(nK1):
        for r in range(nR):
            up[k1, k1 * nR + r] = 1.0 / nR      # Y_S = k1 deterministically, Y_R uniform
    op = np.zeros((nY, nK2, nYp))
    for y in range(nY):
        s = y // nR
        for k2 in range(nK2):
            op[y, k2, s * nK2 + k2] = 1.0       # copy s, emit k2 deterministically
    j = build_joint(nK1, nY, nK2, nYp, up, op)
    C_inj, C_ret = _mi(j, (3,), (2,)), _mi(j, (3,), (0,))
    F_A, M_A = _cond_ent(j, (3,), (1,)), _mi(j, (1,), (3,))
    assert abs(C_inj - F_A) < 1e-10, (C_inj, F_A)
    assert abs(C_ret - M_A) < 1e-10, (C_ret, M_A)
    print(f"    corner: C_inj={C_inj:.4f}=F_A, C_ret={C_ret:.4f}=M_A")


def test_L3_fidelity_floor():
    """R_ret >= I(Y;K1) - log N_eps for every operation faithful to the fidelity relation."""
    worst_slack = math.inf
    for trial in range(400):
        nK1, nY, nK2, nYp = 4, 6, 3, 6
        # fidelity relation: y' is admissible for y iff |y - y'| <= w  (a band)
        w = int(RNG.integers(0, 3))
        adm = np.array([[1.0 if abs(y - yp) <= w else 0.0 for yp in range(nYp)]
                        for y in range(nY)])
        # N_eps = max over y' of the number of y that admit it (the PRE-image)
        N_eps = int(adm.sum(axis=0).max())
        up = RNG.dirichlet(np.ones(nY) * 0.7, size=nK1)
        op = RNG.random((nY, nK2, nYp)) * adm[:, None, :]
        rows = op.sum(-1, keepdims=True)
        if (rows == 0).any():
            continue
        op = op / rows
        j = build_joint(nK1, nY, nK2, nYp, up, op)
        C_ret = _mi(j, (3,), (0,))
        I_YK1 = _mi(j, (1,), (0,))
        floor = I_YK1 - math.log(N_eps)
        assert C_ret >= floor - 1e-9, (trial, C_ret, floor, N_eps, w)
        worst_slack = min(worst_slack, C_ret - floor)
    print(f"    tightest L3 slack over 400 random faithful operations: {worst_slack:.3e}")


def test_L3_tight_at_copy():
    """N_eps = 1 (copy) makes the floor equal I(Y;K1), and it is attained."""
    nK1, nY, nK2 = 4, 4, 2
    up = RNG.dirichlet(np.ones(nY) * 0.9, size=nK1)
    op = np.zeros((nY, nK2, nY))
    for y in range(nY):
        op[y, :, y] = 1.0
    j = build_joint(nK1, nY, nK2, nY, up, op)
    assert abs(_mi(j, (3,), (0,)) - _mi(j, (1,), (0,))) < 1e-12
    print("    copy: R_ret = I(Y;K1) exactly, floor tight")


def test_L3_needs_the_preimage_not_the_forward_ball():
    """The proof needs the PRE-image count; the forward ball can be strictly smaller."""
    nY, nYp = 4, 2
    # every y admits only y'=0 except y=3 which admits both: forward balls have size 1 or 2,
    # but the pre-image of y'=0 has size 4.
    adm = np.array([[1., 0.], [1., 0.], [1., 0.], [1., 1.]])
    fwd = int(adm.sum(axis=1).max())          # 2
    pre = int(adm.sum(axis=0).max())          # 4
    assert fwd == 2 and pre == 4
    nK1, nK2 = 4, 1
    up = np.eye(nY)[:nK1]
    op = np.zeros((nY, nK2, nYp))
    for y in range(nY):
        op[y, 0, 0] = 1.0                      # everything maps to y'=0: faithful, retains nothing
    j = build_joint(nK1, nY, nK2, nYp, up, op)
    C_ret, I_YK1 = _mi(j, (3,), (0,)), _mi(j, (1,), (0,))
    assert abs(C_ret) < 1e-12
    # the pre-image bound is correct, the forward-ball bound would be FALSE here
    assert C_ret >= I_YK1 - math.log(pre) - 1e-12
    assert C_ret < I_YK1 - math.log(fwd) - 1e-9, "forward-ball version should fail here"
    print(f"    pre-image {pre} vs forward ball {fwd}: forward-ball version is false, as expected")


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
