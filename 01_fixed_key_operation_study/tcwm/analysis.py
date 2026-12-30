"""Turn the raw jsonl results into the paper's tables and figures.

    python -m tcwm.analysis --results results --outdir figs

Evidence convention.  Detectors report a log10 p-value under the exact null (Gamma(n,1) for the
exponential race).  We report evidence in nats as  E := -ln(10) * log10(p).  This is the realised
evidence of one sample and is NOT itself a mutual information; the rigorous population statement
used in the paper is the binary-KL one: for a threshold test at level alpha with true positive rate
tpr, d(tpr || alpha) <= I(Y';K) + drift, and for the exponential race the drift is 0.  Both are
computed below: `evidence_nats` (descriptive, per sample) and `dbin_tpr_alpha` (the certified
population lower bound on I(Y';K)).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

LN10 = math.log(10.0)
ALPHA = 1e-6


def load(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def binary_kl(a: float, b: float) -> float:
    a = min(max(a, 1e-12), 1 - 1e-12)
    b = min(max(b, 1e-15), 1 - 1e-15)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def sem(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.std(xs, ddof=1) / math.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def evidence_nats(det: dict) -> float:
    return -LN10 * float(det["log10_p"])


_DIGIT = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
          "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def mtag(*parts) -> str:
    """Injective, LaTeX-safe macro-name fragment: every digit spelled out, separators dropped.

    The previous convention hard-coded .replace("3.2", "ThreeTwo") for the three original models and
    dropped every other digit, so qwen3-0.6b, qwen3-1.7b, qwen3-4b and qwen3-8b all mapped to
    "qwenb".  The moment a model-scale ladder entered the appendix that became 40 colliding
    \\newcommand names.  Spell every digit and never special-case a model.
    """
    out = []
    for part in parts:
        for ch in str(part):
            if ch.isalpha():
                out.append(ch)
            elif ch in _DIGIT:
                out.append(_DIGIT[ch])
    return "".join(out)


def clopper_pearson_lower(k: int, n: int, conf: float = 0.95) -> float:
    """Exact one-sided lower confidence bound for a binomial proportion, without scipy.

    Solves for the largest p with  P[Bin(n,p) >= k] <= 1-conf  by bisection on the exact tail.
    """
    if n == 0 or k == 0:
        return 0.0
    if k >= n:
        return (1 - conf) ** (1.0 / n)

    def tail(p):  # P[Bin(n,p) >= k]
        s = 0.0
        for j in range(k, n + 1):
            s += math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                          + j * math.log(p) + (n - j) * math.log1p(-p))
        return s

    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tail(mid) < 1 - conf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def certified_evidence(dets: list, alpha: float, fpr_measured: float | None = None,
                       conf: float = 0.95) -> dict:
    """Certified lower bound on I(Y';K) in nats: d(TPR_lower || FPR_used).

    The bridge is the data-processing inequality applied to the detector, which is a deterministic
    map of (Y', K): d(TPR || FPR) <= KL(P_{Y'K} || P_{Y'} x P_K) = I(Y';K).  We use a Clopper-Pearson
    lower bound on TPR, and for FPR the MEASURED wrong-key rate when it exceeds the nominal level
    (never the nominal level alone -- that is what makes a bound certified rather than nominal).
    """
    if not dets:
        return {}
    thr = math.log10(alpha)
    k = sum(1 for d in dets if d["log10_p"] < thr)
    n = len(dets)
    tpr_lo = clopper_pearson_lower(k, n, conf=conf)
    fpr = alpha if fpr_measured is None else max(alpha, fpr_measured)
    return {"k": k, "n": n, "tpr_hat": k / n, "tpr_lower95": tpr_lo, "fpr_used": fpr,
            "certified_nats": binary_kl(tpr_lo, fpr) if tpr_lo > fpr else 0.0}


# ---------------------------------------------------------------------------- tables

def table_operations(rows) -> list[dict]:
    """One row per (model, op, stage2, hop): the operation's quantities and the two coordinates."""
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["op"], r["stage2"], r["hop"])].append(r)
    out = []
    for (m, op, tag, hop), rs in sorted(by.items()):
        out.append({
            "model": m, "op": op, "stage2": tag, "hop": hop, "n": len(rs),
            "F_A": mean([r["F_A_nats"] for r in rs]),
            "F_A_sem": sem([r["F_A_nats"] for r in rs]),
            "n_out": mean([r["n_out"] for r in rs]),
            "doc_evidence": mean([r["doc_evidence_nats"] for r in rs]),
            "retain_nats": mean([evidence_nats(r["retain"]) for r in rs]),
            "retain_sem": sem([evidence_nats(r["retain"]) for r in rs]),
            "inject_nats": mean([evidence_nats(r["inject"]) for r in rs]),
            "inject_sem": sem([evidence_nats(r["inject"]) for r in rs]),
            "retain_at_1pct": sum(1 for r in rs if r["retain"]["log10_p"] < -2) / len(rs),
            "inject_at_1pct": sum(1 for r in rs if r["inject"]["log10_p"] < -2) / len(rs),
            "F_A_qbar": mean([r.get("F_A_qbar_nats") for r in rs
                              if r.get("F_A_qbar_nats") is not None]),
            "drift": mean([r.get("drift_nats") for r in rs]),
            # For a SAMPLING scheme, C_inj = E[llr] - D(qbar||p); this is the quantity the
            # injection cap is compared against, and it is not the same as inject_nats.
            "kgw_cinj": (mean([r["inj_realised_nats"] for r in rs])
                         - mean([(r.get("drift_nats") or 0.0) for r in rs])),
            "M_A_hat": mean([r.get("M_A_hat_nats") for r in rs]),
            "retain_cap": mean([r.get("retain_cap_nats") for r in rs]),
            "survival_prev": mean([r.get("survival_vs_prev") for r in rs]),
            "null_nats": mean([evidence_nats(w) for r in rs for w in r["retain_wrong"]]),
            "survival": mean([r["survival_vs_doc0"] for r in rs]),
            "edit_m": mean([r["edit_m"] for r in rs]),
            "edit_norm": mean([r["edit_norm"] for r in rs]),
            "spent_entropy": mean([r["spent_entropy_nats"] for r in rs]),
            "chrf_to_doc0": mean([r["chrf_to_doc0"] for r in rs]),
            "chrf_to_prev": mean([r["chrf_to_prev"] for r in rs]),
            # distortion-freeness diagnostic: (realised injection - F_A) / sd.  For a race these
            # are two estimates of the same quantity, so this should be standard normal.
            "inj_minus_FA_z": mean([
                (r["inj_realised_nats"] - r["F_A_nats"]) / r["F_A_sd"]
                for r in rs if r.get("F_A_sd")]),
            # the retention half of the split, evaluated: descriptive evidence against the M_A
            # surrogate.  Excesses are expected at null level; a large one would be a violation.
            "n_retain_over_MA": sum(
                1 for r in rs
                if evidence_nats(r["retain"]) > (r.get("M_A_hat_nats") or 0.0) + 1e-9),
            "max_retain_over_MA": max(
                [evidence_nats(r["retain"]) - (r.get("M_A_hat_nats") or 0.0) for r in rs],
                default=0.0),
        })
    return out


def replay(rows, key: int, ctx_width: int = 4, prefix: int | None = None,
           vocab: int = 200000) -> list[dict]:
    """Recompute the exponential-race detector offline from the recorded token ids.

    This is why `out_tok` / `out_ctx` are stored: it lets us build a null of arbitrary size and a
    detection curve at every prefix length without touching a GPU.
    """
    from .watermark import Gumbel, detect_gumbel
    g = Gumbel(vocab_size=vocab, key=key, beta=1.0, context_width=ctx_width)
    out = []
    for r in rows:
        toks = r.get("out_tok")
        if not toks:
            continue
        t = toks if prefix is None else toks[:prefix]
        if not t:
            continue
        d = detect_gumbel(t, r.get("out_ctx", []), g)
        out.append({**{k: r[k] for k in ("model", "op", "stage2", "hop", "doc") if k in r},
                    **d})
    return out


def empirical_null_threshold(null_scores: list, alpha: float) -> float:
    """Score threshold (in log10 p under the ANALYTIC null) whose EMPIRICAL FPR is <= alpha.

    Using the analytic Gamma(n,1) tail as a false-positive rate is not safe here: repeated context
    hashes inside a sequence make the score terms dependent, which fattens the tail.  We therefore
    read the threshold off the wrong-key samples themselves.  With N null samples the smallest
    resolvable alpha is 1/N, and we report that limit rather than extrapolating past it.
    """
    if not null_scores:
        return float("-inf")
    xs = sorted(null_scores)                      # log10 p values, most negative = most significant
    k = max(0, int(math.floor(alpha * len(xs))) - 1)
    return xs[k] if k >= 0 else xs[0]


def certified_evidence_empirical(pos: list, null: list, alpha: float) -> dict:
    """d(tpr || alpha_hat) with the threshold calibrated on the empirical null."""
    if not pos or not null:
        return {}
    thr = empirical_null_threshold(null, alpha)
    tpr = float(np.mean([p < thr for p in pos]))
    fpr_hat = float(np.mean([p < thr for p in null]))
    return {"threshold_log10p": thr, "tpr": tpr, "fpr_empirical": fpr_hat,
            "alpha_floor": 1.0 / len(null), "n_null": len(null), "n_pos": len(pos),
            "certified_nats": binary_kl(tpr, max(fpr_hat, 1.0 / len(null)))}


def null_calibration(rows) -> dict:
    """Wrong-key scores must look like Gamma(n,1): report the standardised mean and sd."""
    z = []
    for r in rows:
        for w in r["retain_wrong"]:
            if w["n"] > 0:
                z.append((w["score"] - w["n"]) / math.sqrt(w["n"]))
    if not z:
        return {}
    p = [10 ** w["log10_p"] for r in rows for w in r["retain_wrong"] if w["n"] > 0]
    return {"n": len(z), "z_mean": float(np.mean(z)), "z_sd": float(np.std(z)),
            "frac_p_below_1e-6": float(np.mean([x < 1e-6 for x in p])),
            "frac_p_below_0.05": float(np.mean([x < 0.05 for x in p]))}


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    """Exact one-sided UPPER confidence bound for a binomial proportion (for the eta in L3)."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    if k == 0:
        return 1.0 - (1 - conf) ** (1.0 / n)

    def tail(p):  # P[Bin(n,p) <= k]
        s = 0.0
        for j in range(0, k + 1):
            s += math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                          + j * math.log(p) + (n - j) * math.log1p(-p))
        return s

    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tail(mid) > 1 - conf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


VOCAB = {"qwen3": 151936, "llama": 128256}


def vocab_of(model: str) -> int:
    for k, v in VOCAB.items():
        if model.lower().startswith(k):
            return v
    return 151936


def faithfulness(rows) -> dict:
    """Measured faithfulness per (model, arm), with the DOCUMENT as the independent unit.

    Pooling models and stage-2 arms would treat the same document's three model-runs and three arms
    as nine independent Bernoulli trials, inflating n ninefold and making the Clopper-Pearson bound
    on eta look far tighter than the evidence supports.  Only operations whose reference output is an
    injective function of the input get an entry.
    """
    out = {}
    for op in ("copy", "local_edit"):
        for m in sorted({r["model"] for r in rows}):
            for arm in sorted({r["stage2"] for r in rows}):
                sel = [r for r in rows
                       if r["op"] == op and r["hop"] == 1 and r["model"] == m
                       and r["stage2"] == arm]
                if not sel:
                    continue
                ok = sum(1 for r in sel
                         if float(r.get("fidelity", {}).get("exact", 0.0)) >= 1.0)
                near = sum(1 for r in sel
                           if float(r.get("fidelity", {}).get("lev_to_reference", 0.0)) > 0.98)
                n = len(sel)
                out[f"{m}|{arm}|{op}"] = {
                    "model": m, "arm": arm, "op": op, "n_docs": n,
                    "exact": ok, "exact_rate": ok / n, "near": near, "near_rate": near / n,
                    "eta_upper95_exact": clopper_pearson_upper(n - ok, n),
                    "eta_upper95_near": clopper_pearson_upper(n - near, n),
                }
    return out


def l3_floor(rows, faith: dict) -> dict:
    """The eta-form of the L3 floor, computed PER MODEL with that model's own I(Y;K1), document
    length and vocabulary.

    The floor is an instance-wise inequality; averaging I(Y;K1) across models whose per-document
    evidence differs by more than 3x is not meaningful.  log|Y| = n_tok * log|V| is enormous, which
    is why the floor is only informative at very small eta.
    """
    out = {}
    for key, f in faith.items():
        m, arm, op = f["model"], f["arm"], f["op"]
        sel = [r for r in rows if r["op"] == op and r["hop"] == 1
               and r["model"] == m and r["stage2"] == arm]
        if not sel:
            continue
        # I(Y;K1) is an IDENTITY here, not a detector reading.  Under the exponential race the
        # output is a deterministic function of the key given the prompt, so H(Y|X,K1)=0 and
        #     I(Y;K1|X) = H(Y|X) - H(Y|X,K1) = H(Y|X),
        # and distortion-freeness makes the marginal of Y over K1 exactly the model distribution,
        # so H(Y|X) is the sum of the per-step model entropies -- `doc_H_total`.  We take a 95%
        # lower confidence limit because the floor is a LOWER bound and sampling error must not be
        # spent in our favour.  `sum(LLR)` estimates the same population quantity by a different
        # route (E[KL(P_{Y|K}||P_Y)]) and is kept as an independent cross-check; the two agreeing
        # is evidence that both the identity and the implementation are right.
        Hs = [r["doc_H_total"] for r in sel]
        I_hat, I_sem = mean(Hs), sem(Hs)
        I_YK1 = I_hat - 1.96 * (I_sem if np.isfinite(I_sem) else 0.0)
        I_llr = mean([r["doc_evidence_nats"] for r in sel])
        n_tok = mean([r["doc_tokens"] for r in sel])
        log_Y = n_tok * math.log(vocab_of(m))
        for tag in ("exact", "near"):
            eta = f[f"eta_upper95_{tag}"]
            h = -(eta * math.log(eta) + (1 - eta) * math.log1p(-eta)) if 0 < eta < 1 else 0.0
            out[f"{key}|{tag}"] = {
                "model": m, "arm": arm, "op": op, "criterion": tag,
                "I_YK1": I_YK1, "I_YK1_hat": I_hat, "I_YK1_sem": I_sem,
                "I_YK1_llr_crosscheck": I_llr,
                "I_agree_pct": 100.0 * abs(I_llr - I_hat) / max(I_hat, 1e-9),
                "n_tok": n_tok, "log_Y": log_Y,
                "eta_upper95": eta,
                "floor_nats": I_YK1 - h - eta * log_Y,
                "floor_if_eta_zero": I_YK1,
                "eta_needed_for_positive": max(0.0, (I_YK1 - 1.0) / log_Y),
            }
    return out


def generational(rows) -> dict:
    """Which key survives a laundering chain: the ORIGINAL one, or the most recent one?

    `inject_prev` detects the key the operation itself used one hop earlier.  Comparing it against
    the K1 detector on the same rows asks whether a chain of rewrites preserves the first mark or
    only the latest.  Recorded since run 5 and never read until now.
    """
    out = {}
    for m in sorted({r["model"] for r in rows}):
        for op in sorted({r["op"] for r in rows}):
            sel = [r for r in rows if r["model"] == m and r["op"] == op
                   and r["stage2"] == "wm2" and r.get("inject_prev")]
            if len(sel) < 5:
                continue
            deep = [r for r in rows if r["model"] == m and r["op"] == op
                    and r["stage2"] == "wm2" and r["hop"] >= 2]
            out[f"{m}|{op}"] = {
                "model": m, "op": op, "n": len(sel),
                "prev_fire": sum(1 for r in sel if r["inject_prev"]["log10_p"] < -2),
                "prev_nats": mean([evidence_nats(r["inject_prev"]) for r in sel]),
                "orig_n": len(deep),
                "orig_fire": sum(1 for r in deep if r["retain"]["log10_p"] < -2),
                "orig_nats": mean([evidence_nats(r["retain"]) for r in deep]),
            }
    return out


def mediation_test(rows) -> dict:
    """Corollary L1' as a PAIRED comparison, per (model, operation), matched on the document.

    Three things this reports that a bare sign test would hide.  (1) The number of UNTIED pairs and
    the minimum attainable two-sided p: where the operation is a fixed point the two arms emit
    byte-identical text, every paired difference is exactly zero, and the cell carries no information
    rather than evidence of no effect.  (2) A bootstrap confidence interval on the mean paired
    difference, so the result can be stated as an equivalence claim rather than as a failure to
    reject.  (3) A Holm correction across cells, since there are ~21 of them.
    """
    out = {}
    for m in sorted({r["model"] for r in rows}):
        for op in sorted({r["op"] for r in rows}):
            a = {r["doc"]: r for r in rows
                 if r["model"] == m and r["op"] == op and r["hop"] == 1 and r["stage2"] == "wm2"}
            b = {r["doc"]: r for r in rows
                 if r["model"] == m and r["op"] == op and r["hop"] == 1 and r["stage2"] == "plain"}
            docs = sorted(set(a) & set(b))
            if len(docs) < 4:
                continue
            dret = [evidence_nats(a[d]["retain"]) - evidence_nats(b[d]["retain"]) for d in docs]
            dsur = [a[d]["survival_vs_doc0"] - b[d]["survival_vs_doc0"] for d in docs]
            npos = sum(1 for x in dret if x > 1e-12)
            nneg = sum(1 for x in dret if x < -1e-12)
            untied = npos + nneg
            ci = bootstrap_ci(dret)
            out[f"{m}|{op}"] = {
                "model": m, "op": op, "n_pairs": len(docs), "n_untied": untied,
                "retain_delta_mean": float(np.mean(dret)),
                "retain_delta_ci": ci,
                "survival_delta_mean": float(np.mean(dsur)),
                "n_positive": npos, "n_negative": nneg,
                "sign_test_p": sign_test_p(npos, nneg),
                # smallest two-sided p this cell could ever produce, given its tie structure
                "min_attainable_p": sign_test_p(untied, 0) if untied else 1.0,
                "informative": untied >= 5,      # can reach p < 0.05 in principle
            }
    # Holm correction over the cells that can produce a rejection at all
    live = [(k, v["sign_test_p"]) for k, v in out.items() if v["informative"]]
    for rank, (k, p) in enumerate(sorted(live, key=lambda kv: kv[1])):
        out[k]["holm_p"] = min(1.0, p * (len(live) - rank))
    return out


def bootstrap_ci(xs, n_boot: int = 4000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI for the mean of a paired difference."""
    if len(xs) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    arr = np.asarray(xs, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def sign_test_p(npos: int, nneg: int) -> float:
    """Two-sided exact sign test p-value."""
    n = npos + nneg
    if n == 0:
        return 1.0
    k = min(npos, nneg)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                        - n * math.log(2)) for j in range(0, k + 1))
    return min(1.0, 2 * tail)


def hop_decay(rows) -> dict:
    """Per-hop retention per (model, operation), with fixed points CARRIED FORWARD.

    retention.py stops a pipeline when a hop reproduces its input exactly, because further hops
    would emit byte-identical rows.  Averaging hop h over only the documents that were still running
    at hop h treats those fixed points as if they had vanished rather than continued unchanged, and
    manufactures a spurious decay: for `copy` it turned a flat curve into a 3.4x collapse.  We
    therefore carry each document's last emitted row forward, so every hop is averaged over the same
    document set.
    """
    out = {}
    for m in sorted({r["model"] for r in rows}):
        for op in sorted({r["op"] for r in rows}):
            sel = [r for r in rows if r["model"] == m and r["op"] == op and r["stage2"] == "wm2"]
            if not sel:
                continue
            hops = sorted({r["hop"] for r in sel})
            if len(hops) < 2:
                continue
            by_doc = defaultdict(dict)
            for r in sel:
                by_doc[r["doc"]][r["hop"]] = r
            per_hop = {}
            for h in hops:
                carried = []
                for d, hs_ in by_doc.items():
                    avail = [x for x in hs_ if x <= h]
                    if avail:
                        carried.append(hs_[max(avail)])   # last emitted row at or before hop h
                if not carried:
                    continue
                per_hop[h] = {
                    "retain": mean([evidence_nats(r["retain"]) for r in carried]),
                    "retain_sem": sem([evidence_nats(r["retain"]) for r in carried]),
                    "survival": mean([r["survival_vs_doc0"] for r in carried]),
                    "survival_prev": mean([r.get("survival_vs_prev") for r in carried]),
                    "n": len(carried),
                    "n_fresh": sum(1 for r in carried if r["hop"] == h),
                }
            if 1 in per_hop and len(per_hop) > 1:
                cum = 1.0
                for h in sorted(per_hop):
                    cum *= per_hop[h]["survival_prev"]
                    per_hop[h]["survival_predicted"] = cum
                    # -ln p has null mean exactly 1 nat, so only the EXCESS can decay
                    per_hop[h]["retain_predicted"] = 1.0 + (per_hop[1]["retain"] - 1.0) * (
                        cum / max(per_hop[1]["survival_prev"], 1e-12))
            out[f"{m}|{op}"] = per_hop
    return out


# ---------------------------------------------------------------------------- figures

def figures(rows, main_rows, outdir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "serif"})
    os.makedirs(outdir, exist_ok=True)
    models = sorted({r["model"] for r in rows})
    ORDER = ["copy", "local_edit", "constrained_rewrite", "translate", "paraphrase",
             "summarize", "story"]
    ops = [o for o in ORDER if any(r["op"] == o for r in rows)]

    # ---- Fig 1: the (injection, retention) plane
    fig, axes = plt.subplots(1, len(models), figsize=(2.6 * len(models), 2.5), squeeze=False)
    # deterministic, non-colliding label offsets: alternate above/below-left/right by rank
    OFFS = {"copy": (6, 4), "local_edit": (6, -9), "constrained_rewrite": (-7, 6),
            "translate": (-6, -11), "paraphrase": (-8, 7), "summarize": (-10, -12),
            "story": (-14, 6)}
    for ax, m in zip(axes[0], models):
        for op in ops:
            rs = [r for r in rows if r["model"] == m and r["op"] == op and r["hop"] == 1
                  and r["stage2"] == "wm2"]
            if not rs:
                continue
            c = mean([evidence_nats(r["inject"]) for r in rs])
            rr = mean([evidence_nats(r["retain"]) for r in rs])
            ax.errorbar(c, rr, xerr=sem([evidence_nats(r["inject"]) for r in rs]),
                        yerr=sem([evidence_nats(r["retain"]) for r in rs]),
                        fmt="o", ms=3.5, lw=0.7, capsize=1.5, zorder=3)
            ax.annotate(op.replace("_", " "), (c, rr), fontsize=5.0,
                        xytext=OFFS.get(op, (4, 4)), textcoords="offset points",
                        ha="left" if OFFS.get(op, (4, 4))[0] >= 0 else "right")
        doc = mean([r["doc_evidence_nats"] for r in rows if r["model"] == m])
        ax.axhline(doc, ls=":", lw=0.7, color="0.55")
        ax.annotate("document's own evidence", (0.98, doc), xycoords=("axes fraction", "data"),
                    fontsize=4.5, color="0.45", ha="right", va="bottom")
        ax.axvline(1.0, ls=":", lw=0.7, color="0.75")
        ax.axhline(1.0, ls=":", lw=0.7, color="0.75")
        # Log-log: the coordinates span three orders of magnitude, and on a linear scale every
        # operation that reads at the null piles up indistinguishably at the origin.  The dotted
        # lines at 1 nat mark the null level of the -ln p statistic.
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(m, fontsize=7)
        ax.set_xlabel("injected evidence (nats)")
    axes[0][0].set_ylabel("retained evidence (nats)")
    fig.savefig(f"{outdir}/fig1_plane.pdf")
    plt.close(fig)

    # ---- Fig 2: retention is mediated by survival (Corollary L1')
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    for tag, mk in (("wm2", "o"), ("plain", "^")):
        xs, ys = [], []
        for m in models:
            for op in ops:
                rs = [r for r in rows if r["model"] == m and r["op"] == op and r["hop"] == 1
                      and r["stage2"] == tag]
                if len(rs) >= 3:
                    xs.append(mean([r["survival_vs_doc0"] for r in rs]))
                    ys.append(mean([evidence_nats(r["retain"]) for r in rs]))
        ax.plot(xs, ys, mk, ms=4, alpha=0.8,
                label="with 2nd watermark" if tag == "wm2" else "no 2nd watermark")
    ax.set_xlabel("surviving hash positions  $|S^\\star|/n$")
    ax.set_ylabel("retained evidence (nats)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(f"{outdir}/fig2_mediation.pdf")
    plt.close(fig)

    # ---- Fig 3: multi-hop decay, predicted vs measured
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    hd = hop_decay(rows)
    m0 = models[0]
    for op in ops:
        d = hd.get(f"{m0}|{op}", {})
        hs, ms_, ps = [], [], []
        for h in sorted(d):
            if "retain_predicted" in d[h]:
                hs.append(h)
                ms_.append(d[h]["retain"])
                ps.append(d[h]["retain_predicted"])
        if len(hs) > 1:
            ax.plot(hs, ms_, "o-", ms=3, lw=0.8, label=op.replace("_", " "))
            ax.plot(hs, ps, "k--", lw=0.5, alpha=0.5)
    ax.set_yscale("log")
    ax.axhline(1.0, ls=":", lw=0.7, color="0.75")
    ax.set_title(m0, fontsize=7)
    ax.set_xlabel("pipeline hops")
    ax.set_ylabel("retained evidence (nats)")
    ax.set_xticks([1, 2, 3])
    ax.legend(frameon=False, fontsize=5.5, ncol=2)
    fig.savefig(f"{outdir}/fig3_hops.pdf")
    plt.close(fig)

    # ---- Fig 4: the task-constraint spectrum, F_A vs retention
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for m in models:
        xs, ys = [], []
        for op in ops:
            rs = [r for r in rows if r["model"] == m and r["op"] == op and r["hop"] == 1
                  and r["stage2"] == "wm2"]
            if rs:
                xs.append(mean([r["F_A_nats"] for r in rs]))
                ys.append(mean([evidence_nats(r["retain"]) for r in rs]))
        ax.plot(xs, ys, "o", ms=4, label=m)
    ax.set_xlabel("fresh entropy $F_A$ (nats)")
    ax.set_ylabel("retained evidence (nats)")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(f"{outdir}/fig4_spectrum.pdf")
    plt.close(fig)


OP_LABEL = {"copy": "copy", "local_edit": "local edit",
            "constrained_rewrite": "constrained rewrite", "translate": "translate",
            "paraphrase": "paraphrase", "summarize": "summarize", "story": "free generation"}
OP_ORDER = ["copy", "local_edit", "constrained_rewrite", "translate", "paraphrase",
            "summarize", "story"]


def write_latex_table(out: dict, outdir: str):
    """Emit the main results table, ready to \\input into the paper."""
    rows = [r for r in out["operations"] if r["hop"] == 1 and r["stage2"] == "wm2"]
    models = sorted({r["model"] for r in rows})
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Every operation's own two quantities and the two coordinates it achieves, at "
             r"hop~1 with a second watermark. $F_A$ is the fresh entropy, which \Cref{thm:split} says "
             r"caps injection; $|S^\star|/n$ is the fraction of output positions re-using the "
             r"upstream key's pseudorandomness. Evidence columns are $-\ln p$ in nats, whose null "
             r"mean is exactly $1$; the certified column is the data-processing bound "
             r"$d(\mathrm{TPR}\|\mathrm{FPR})$ at $\alpha=0.01$ with a Clopper--Pearson lower bound "
             r"on TPR. Operations are ordered by increasing freedom.}",
             r"\label{tab:ops}",
             r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"model & operation & $F_A$ & $\widehat{M_A}$ & $|S^\star|/n$ & inject & retain & certified \\",
             r"      &           & (nats) & (nats)          &               & (nats) & (nats) & (nats) \\",
             r"\midrule"]
    for m in models:
        first = True
        for op in OP_ORDER:
            r = next((x for x in rows if x["model"] == m and x["op"] == op), None)
            if r is None:
                continue
            key = f"{m}|{op}|hop1|alpha0.01"
            cert = out["certified_retention"].get(key, {}).get("certified_nats", float("nan"))
            lines.append(
                f"{m if first else ''} & {OP_LABEL[op]} & {r['F_A']:.2f} & {r['M_A_hat']:.2f} & "
                f"{r['survival']:.3f} & {r['inject_nats']:.2f} & {r['retain_nats']:.2f} & "
                f"{cert:.2f} \\\\")
            first = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "tab_ops.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nwrote {outdir}/tab_ops.tex")


def write_facts(out: dict, rows: list, outdir: str):
    """Emit every number the paper quotes as a LaTeX macro.

    The prose then references \\FactName instead of a transcribed literal, so the text cannot drift
    from the data: regenerating this file after a rerun updates the paper.
    """
    def esc(name):
        """Strip to letters, PRESERVING case, so macro names stay readable and predictable.

        Lower-casing here silently produced names like \Medsigneg that the paper could not guess,
        and a mismatch shows up only as a missing macro at build time.
        """
        return "".join(c for c in name.replace("_", "").replace("-", "").replace(".", "")
                       if c.isalpha())

    lines = ["% AUTO-GENERATED by tcwm.analysis -- do not edit by hand.",
             "% Regenerate with:  python -m tcwm.analysis --results results --outdir figs"]

    seen_macros: dict = {}

    def cmd(name, val, fmt="%.2f"):
        # A collision here means two different (model, op) cells are about to be written to the same
        # macro, which LaTeX would reject as a duplicate \newcommand -- or, worse, would silently
        # resolve to whichever came last if the emitter ever moved to \def.  Fail at the source.
        key = esc(name)
        text = fmt % val if isinstance(val, float) else val
        if key in seen_macros and seen_macros[key] != text:
            raise AssertionError(
                f"macro name collision: \\{key} would hold both {seen_macros[key]!r} and {text!r}"
                f" (from {name!r}) -- the model/op tag is not injective")
        seen_macros[key] = text
        lines.append(f"\\newcommand{{\\{key}}}{{{text}}}")

    nc = out.get("null_calibration", {})
    if nc:
        cmd("NullN", nc["n"], "%d")
        cmd("NullZMean", nc["z_mean"], "%.3f")
        cmd("NullZSd", nc["z_sd"], "%.3f")
        cmd("NullFracSix", nc["frac_p_below_1e-6"], "%.4f")
        cmd("NullFracFive", nc["frac_p_below_0.05"], "%.3f")
    cmd("NRows", len(rows), "%d")
    # the ceiling the certificate can reach at this sample size, and the best value attained
    ceil = [v.get("max_certifiable") for k, v in out.get("certified_retention", {}).items()
            if "hop1|alpha0.01" in k and v.get("max_certifiable") is not None]
    best = [v.get("certified_nats") for k, v in out.get("certified_retention", {}).items()
            if "hop1|alpha0.01" in k]
    if ceil:
        cmd("CertCeiling", float(max(ceil)), "%.1f")
        cmd("CertBest", float(max(best)), "%.1f")
    nn = [v.get("n_null") for k, v in out.get("certified_retention", {}).items()
          if "hop1|alpha0.01" in k and v.get("n_null")]
    if nn:
        cmd("CertNulls", int(max(nn)), "%d")
    cmd("NModels", len({r["model"] for r in rows}), "%d")
    cmd("NDocs", len({(r["model"], r["doc"]) for r in rows}), "%d")

    # per-(model, op) hop-1 wm2 numbers
    for r in out["operations"]:
        if r["hop"] != 1 or r["stage2"] != "wm2":
            continue
        tag = mtag(r["model"], r["op"])
        cmd(tag + "Fa", r["F_A"])
        cmd(tag + "Ret", r["retain_nats"])
        cmd(tag + "Inj", r["inject_nats"])
        cmd(tag + "Surv", r["survival"], "%.3f")

    # mediation: the sign test across all cells
    med = out.get("mediation", {})
    if med:
        live = [v for v in med.values() if v["informative"]]
        sig_neg = sum(1 for v in live
                      if v["retain_delta_mean"] < 0 and v.get("holm_p", 1) < 0.05)
        sig_pos = sum(1 for v in live
                      if v["retain_delta_mean"] > 0 and v.get("holm_p", 1) < 0.05)
        raw_neg = sum(1 for v in live
                      if v["retain_delta_mean"] < 0 and v["sign_test_p"] < 0.05)
        cmd("MedCells", len(med), "%d")
        cmd("MedLive", len(live), "%d")
        cmd("MedDead", len(med) - len(live), "%d")
        cmd("MedSigNeg", sig_neg, "%d")
        cmd("MedSigPos", sig_pos, "%d")
        cmd("MedRawNeg", raw_neg, "%d")
        # equivalence margin: the deepest REDUCTION any informative cell's CI still allows
        drops = [max(0.0, -v["retain_delta_ci"][0])
                 for v in live if np.isfinite(v["retain_delta_ci"][0])]
        if drops:
            cmd("MedCIMax", float(max(drops)), "%.2f")

    # faithfulness, per model, on the race arm
    for key, f in out.get("faithfulness", {}).items():
        if f["arm"] != "wm2":
            continue
        t = mtag(f["model"], f["op"])
        cmd("Faith" + t + "Exact", f["exact_rate"], "%.2f")
        cmd("Faith" + t + "Near", f["near_rate"], "%.2f")
        cmd("Faith" + t + "Eta", f["eta_upper95_near"], "%.3f")
        cmd("Faith" + t + "N", f["n_docs"], "%d")

    # multi-hop survival, so the paper never hard-codes a literal
    hd = out.get("hop_decay", {})
    for key, per_hop in hd.items():
        m, op = key.split("|")
        if op not in ("translate", "paraphrase", "summarize") or not per_hop:
            continue
        t = mtag(m, op)
        for h, v in sorted(per_hop.items()):
            nm = ['', 'One', 'Two', 'Three'][h] if h < 4 else str(h)
            cmd(f"{t}SurvHop{nm}", v["survival"], "%.4f")
            if "survival_predicted" in v:
                cmd(f"{t}PredHop{nm}", v["survival_predicted"], "%.4f")
            # the naive geometric model: hop-1's CUMULATIVE survival used as a per-hop factor
            s1 = per_hop[1]["survival"]
            cmd(f"{t}GeomHop{nm}", s1 ** h, "%.5f")
    # distortion-freeness diagnostic pooled over the race arm
    zs = [r["inj_minus_FA_z"] for r in out["operations"]
          if r["stage2"] == "wm2" and np.isfinite(r.get("inj_minus_FA_z", float("nan")))]
    if zs:
        cmd("DfZMean", float(np.mean(zs)), "%.3f")
        cmd("DfZSd", float(np.std(zs)), "%.3f")
    # KGW arm: realised injection against its own cap, per model.  These were hand-typed from a
    # partial run once and were wrong by 3x; they are macros now.
    for r in out["operations"]:
        if r["hop"] != 1 or r["stage2"] != "kgw":
            continue
        t = mtag(r["model"], r["op"])
        cmd("Kgw" + t + "Cinj", r.get("kgw_cinj", float("nan")))
        cmd("Kgw" + t + "Cap", r.get("F_A_qbar", float("nan")))
        cmd("Kgw" + t + "CapRatio", (r.get("F_A_qbar", float("nan")) / r["F_A"])
            if r["F_A"] > 1e-9 else float("nan"))
    # the L3 floor, per model, under the near criterion
    # the fidelity-floor ladder: one row per model, EXACT criterion, ordered by exact-copy rate.
    # This is the appendix's headline table, so it is emitted rather than typed.
    lad = sorted((v for v in out.get("l3_floor", {}).values()
                  if v["op"] == "copy" and v["criterion"] == "exact" and v["arm"] == "wm2"),
                 key=lambda v: -v["eta_upper95"])
    if lad:
        tl = [r"\begin{table}[t]", r"\centering", r"\small",
              r"\caption{The fidelity floor across models, on \op{copy} at hop~1 under the EXACT "
              r"criterion --- the only criterion whose reference map is injective, hence the only one "
              r"for which $\log N_\epsilon=0$ holds. $\hat\eta$ is the measured exact-copy failure "
              r"rate and $\eta$ its Clopper--Pearson upper bound; $\I(Y;K_1\mid X)$ is the identity "
              r"estimator at its $95\%$ lower confidence limit. The floor turns positive exactly where "
              r"a model copies essentially perfectly, and the last column shows how small $\eta$ would "
              r"have to be for each model to clear the bar.}",
              r"\label{tab:ladder}",
              r"\begin{tabular}{lrrrrrr}", r"\toprule",
              r"Model & $n$ & exact & $\eta\le$ & $\I(Y;K_1\mid X)$ & $\eta\log|\Y|$ & floor (nats) \\",
              r"\midrule"]
        for v in lad:
            f = out["faithfulness"].get(f"{v['model']}|wm2|copy", {})
            tl.append(r"%s & %d & %.2f & %.3f & %.1f & %.1f & %s%.1f%s \\" % (
                v["model"].replace("_", r"\_"), f.get("n_docs", 0), f.get("exact_rate", 0.0),
                v["eta_upper95"], v["I_YK1"], v["eta_upper95"] * v["log_Y"],
                r"\textbf{" if v["floor_nats"] > 0 else "", v["floor_nats"],
                r"}" if v["floor_nats"] > 0 else ""))
        tl += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        with open(os.path.join(outdir, "tab_ladder.tex"), "w") as fh:
            fh.write("\n".join(tl) + "\n")
        pos = [v for v in lad if v["floor_nats"] > 0]
        cmd("LadderNModels", len(lad), "%d")
        cmd("LadderNPositive", len(pos), "%d")
        if pos:
            best = max(pos, key=lambda v: v["floor_nats"])
            cmd("LadderBestFloor", best["floor_nats"], "%.1f")
            cmd("LadderBestModel", best["model"].replace("-", ""), "%s")

    # generational retention: every number Section "Down a chain" quotes, as a macro.  These were
    # hand-typed once; that is the failure mode D20 recorded, and it is not repeated here.
    for key, v in out.get("generational", {}).items():
        m, op = v["model"], v["op"]
        t = mtag(m, op)
        cmd("GenPrevK" + t, v["prev_fire"], "%d")
        cmd("GenPrevN" + t, v["n"], "%d")
        cmd("GenOrigK" + t, v["orig_fire"], "%d")
        cmd("GenOrigN" + t, v["orig_n"], "%d")
        cmd("GenPrevNats" + t, v["prev_nats"], "%.1f")
        cmd("GenOrigNats" + t, v["orig_nats"], "%.1f")

    for key, v in out.get("l3_floor", {}).items():
        # EXACT only: the near criterion's admissible set is a Levenshtein ball whose PRE-IMAGE is
        # far larger than one, so pairing its eta with log N_eps = 0 is exactly the forward-ball
        # error this paper warns about.  Reporting a floor from it would be invalid.
        if v["op"] != "copy" or v["criterion"] != "exact" or v["arm"] != "wm2":
            continue
        t = mtag(v["model"])
        cmd("FloorCopy" + t, v["floor_nats"], "%.1f")
        cmd("NdocsCopy" + t, out["faithfulness"].get(
            f"{v['model']}|wm2|copy", {}).get("n_docs", 0), "%d")
        cmd("ExactCopy" + t, out["faithfulness"].get(
            f"{v['model']}|wm2|copy", {}).get("exact", 0), "%d")
        cmd("IykCopy" + t, v["I_YK1"], "%.0f")
        cmd("IykLlrCopy" + t, v["I_YK1_llr_crosscheck"], "%.0f")
        cmd("IykAgreeCopy" + t, v["I_agree_pct"], "%.1f")
        cmd("EtaCopy" + t, v["eta_upper95"], "%.3f")
        cmd("LogYCopy" + t, v["log_Y"], "%.0f")
    with open(os.path.join(outdir, "facts.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {outdir}/facts.tex ({len(lines)-2} macros)")


def write_spectrum_table(main_rows, outdir: str):
    """Per-token fresh entropy across the task spectrum, from the supporting run.

    This is F_A per token measured directly from logits under each operation's own prompt, and it is
    what places the operations of Table 1 on a common axis.
    """
    if not main_rows:
        return
    # order by MEASURED fresh entropy on the first model, so the table is monotone by construction
    tasks = sorted({r["task"] for r in main_rows})
    m0 = sorted({r["model"] for r in main_rows})[0]

    def h_of(t):
        v = [r["H_mean"] for r in main_rows
             if r["model"] == m0 and r["task"] == t and r["scheme"] == "base"]
        return mean(v) if v else -1.0

    ORDER = sorted(tasks, key=h_of, reverse=True)
    LBL = {"story": "free generation", "openqa": "open-ended QA", "summarize": "summarize",
           "paraphrase": "paraphrase", "translate": "translate",
           "constrained_rewrite": "constrained rewrite", "local_edit": "local edit",
           "copy": "copy"}
    models = sorted({r["model"] for r in main_rows})
    lines = [r"\begin{table}[t]", r"\centering\small",
             r"\caption{Per-token fresh entropy $\Fa/n$ across the task spectrum, measured directly "
             r"from logits under each operation's own prompt (base sampling, no watermark). This is "
             r"the axis along which \Cref{tab:ops} orders its operations; it spans three orders of "
             r"magnitude between free generation and exact copying.}",
             r"\label{tab:spectrum}", r"\begin{tabular}{l" + "r" * len(models) + "}", r"\toprule",
             "task & " + " & ".join(models) + r" \\", r"\midrule"]
    for t in ORDER:
        cells = []
        for m in models:
            v = [r["H_mean"] for r in main_rows
                 if r["model"] == m and r["task"] == t and r["scheme"] == "base"]
            cells.append(f"{mean(v):.4f}" if v else "--")
        lines.append(f"{LBL.get(t, t)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "tab_spectrum.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {outdir}/tab_spectrum.tex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--outdir", default="figs")
    args = ap.parse_args()
    rows = load(os.path.join(args.results, "retention_*.jsonl"))
    # The fidelity floor needs many more documents than the main grid, so it has its own run
    # (floor_*.jsonl: copy and local_edit only, hop 1, 150 documents).  Faithfulness and the floor
    # are computed from it when present; everything else still comes from the main grid.
    floor_rows = load(os.path.join(args.results, "floor_*.jsonl"))
    main_rows = load(os.path.join(args.results, "main_*.jsonl"))
    # Offline-replayed wrong-key nulls, if present: they tighten the exact upper bound on FPR and so
    # raise the ceiling on what d(TPR||FPR) can certify.
    extra_nulls = defaultdict(list)
    for nr in load(os.path.join(args.results, "nulls*.jsonl")):
        extra_nulls[(nr["model"], nr["op"], nr["hop"])].extend(nr["null_log10_p"])
    if extra_nulls:
        print(f"loaded {sum(len(v) for v in extra_nulls.values())} replayed null scores "
              f"across {len(extra_nulls)} cells")
    print(f"loaded {len(rows)} retention rows, {len(main_rows)} main rows")
    if not rows:
        return
    os.makedirs(args.outdir, exist_ok=True)
    out = {
        "operations": table_operations(rows),
        "null_calibration": null_calibration(rows),
        "mediation": mediation_test(rows),
        "hop_decay": hop_decay(rows),
    }
    # Certified retention.  After the (seed, token) dedup the analytic Gamma(n,1) null is valid, so
    # the nominal alpha is usable -- but we still measure the wrong-key rate at every threshold and
    # certify against whichever is larger.
    cert = {}
    for a in (0.05, 0.01, 1e-3):
        thr = math.log10(a)
        for m in sorted({r["model"] for r in rows}):
            for op in sorted({r["op"] for r in rows}):
                for hop in sorted({r["hop"] for r in rows if r["op"] == op}):
                    sel = [r for r in rows if r["model"] == m and r["op"] == op
                           and r["hop"] == hop and r["stage2"] == "wm2"]
                    if not sel:
                        continue
                    pos = [r["retain"] for r in sel]
                    # This cell's OWN wrong-key replicates, with an exact UPPER confidence bound:
                    # a sample-mean FPR paired with an exact TPR bound would leave one side of
                    # d(TPR||FPR) uncertified.  Both sides are taken at 97.5% for a simultaneous 95%.
                    nm = [w["log10_p"] for r in sel for w in r.get("retain_wrong", [])]
                    # plus any offline replay nulls for this exact cell (tcwm.replay_nulls)
                    nm += extra_nulls.get((m, op, hop), [])
                    k_fp = sum(1 for x in nm if x < thr)
                    fpr_hi = (clopper_pearson_upper(k_fp, len(nm), conf=0.975)
                              if nm else None)
                    c = certified_evidence(pos, a, fpr_hi, conf=0.975)
                    if c:
                        c["fpr_point"] = (k_fp / len(nm)) if nm else None
                        c["fpr_upper975"] = fpr_hi
                        c["n_null"] = len(nm)
                        c["max_certifiable"] = binary_kl(
                            clopper_pearson_lower(len(pos), len(pos), conf=0.975),
                            max(a, fpr_hi or a))
                        cert[f"{m}|{op}|hop{hop}|alpha{a}"] = c
    out["certified_retention"] = cert
    out["generational"] = generational(rows)
    print("\n--- generational retention: most recent key vs original key (hop>=2) ---")
    for k, v in out["generational"].items():
        print(f"{k:>36s}  prev-key {v['prev_fire']:2d}/{v['n']:<2d} ({v['prev_nats']:5.2f} nats)"
              f"  |  original key {v['orig_fire']:2d}/{v['orig_n']:<2d} ({v['orig_nats']:5.2f} nats)")
    fsrc = floor_rows if floor_rows else rows
    if floor_rows:
        print(f"loaded {len(floor_rows)} rows from the dedicated fidelity-floor run")
    out["faithfulness"] = faithfulness(fsrc)
    out["l3_floor"] = l3_floor(fsrc, out["faithfulness"])
    print("\n--- faithfulness (injective-reference ops; unit = document, per model and arm) ---")
    for k, f in out["faithfulness"].items():
        if f["arm"] != "wm2":
            continue
        print(f"{k:>44s}  n={f['n_docs']:2d}  exact {f['exact_rate']:.2f}  near {f['near_rate']:.2f}"
              f"  eta<= {f['eta_upper95_near']:.3f} (near)")
    print("\n--- L3 floor, eta-form, per model (copy / EXACT criterion / wm2) ---")
    print("    the exact criterion is the only one whose reference map is injective, hence the only")
    print("    one for which log N_eps = 0 is valid; near-criterion floors are NOT reported.")
    for k, v in out["l3_floor"].items():
        if v["op"] != "copy" or v["criterion"] != "exact" or v["arm"] != "wm2":
            continue
        print(f"{v['model']:>22s}  I(Y;K1)={v['I_YK1']:7.1f} (llr {v['I_YK1_llr_crosscheck']:6.1f}, d={v['I_agree_pct']:4.1f}%)  eta<={v['eta_upper95']:.3f}  "
              f"eta*log|Y|={v['eta_upper95']*v['log_Y']:8.1f}  floor={v['floor_nats']:9.1f} nats"
              f"   (needs eta<={v['eta_needed_for_positive']:.4f} to be positive)")
    # The retention half of the split, actually evaluated: the certified lower bound on I(Y';K1)
    # must not exceed the M_A surrogate.  A violation would falsify Theorem 1's retention cap (or
    # the surrogate); we print it either way rather than leaving it in summary.json.
    print("\n--- retention cap check: certified d(TPR||FPR) vs M_A surrogate (hop 1, wm2) ---")
    viol = 0
    for r in out["operations"]:
        if r["hop"] != 1 or r["stage2"] != "wm2":
            continue
        c = out["certified_retention"].get(
            f"{r['model']}|{r['op']}|hop1|alpha0.01", {}).get("certified_nats", 0.0)
        bad = c > r["M_A_hat"] + 1e-9
        viol += bad
        print(f"{r['model']:>22s} {r['op']:>20s}  certified={c:6.2f}  M_A_hat={r['M_A_hat']:8.2f}"
              f"  {'** VIOLATION **' if bad else 'ok'}")
    print(f"violations: {viol}")
    write_latex_table(out, args.outdir)
    write_facts(out, rows, args.outdir)
    write_spectrum_table(main_rows, args.outdir)
    print("\n--- certified retention per model (hop 1, alpha=0.01; d(TPR_lo || FPR)) ---")
    for k, v in cert.items():
        if "hop1|alpha0.01" in k:
            print(f"{k:>48s}  {v['k']:>3d}/{v['n']:<3d} tpr_lo={v['tpr_lower95']:.3f} "
                  f"fpr<={v['fpr_used']:.4f}  >= {v['certified_nats']:5.2f} nats "
                  f"(ceiling {v['max_certifiable']:.2f})")
    with open(os.path.join(args.outdir, "summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\n--- null calibration ---")
    print(json.dumps(out["null_calibration"], indent=1))
    print("\n--- operations (hop 1, with 2nd watermark) ---")
    print(f"{'model':>20s} {'op':>20s} {'F_A':>8s} {'ret':>8s} {'inj':>8s} {'surv':>6s} "
          f"{'m':>6s} {'chrf0':>6s}")
    for r in out["operations"]:
        if r["hop"] == 1 and r["stage2"] == "wm2":
            print(f"{r['model']:>20s} {r['op']:>20s} {r['F_A']:8.2f} {r['retain_nats']:8.2f} "
                  f"{r['inject_nats']:8.2f} {r['survival']:6.3f} {r['edit_m']:6.1f} "
                  f"{r['chrf_to_doc0']:6.3f}")
    print("\n--- mediation, paired per document (untied pairs / CI / Holm) ---")
    for k, d in out["mediation"].items():
        star = "" if d["informative"] else "  [no attainable power]"
        print(f"{k:>36s}  n={d['n_pairs']:2d} untied={d['n_untied']:2d}  "
              f"dRetain={d['retain_delta_mean']:+7.2f} "
              f"CI[{d['retain_delta_ci'][0]:+6.2f},{d['retain_delta_ci'][1]:+6.2f}]  "
              f"p={d['sign_test_p']:.3f} holm={d.get('holm_p', float('nan')):.3f}{star}")
    figures(rows, main_rows, args.outdir)
    print("\nfigures ->", args.outdir)


if __name__ == "__main__":
    main()
