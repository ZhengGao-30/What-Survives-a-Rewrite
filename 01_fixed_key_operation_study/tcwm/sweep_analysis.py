"""Analyse the truncate-and-continue vs full-rewrite sweep.

    python -m tcwm.sweep_analysis --results results --outdir figs

WHAT IS REPORTED, AND WHY IT IS A RATE AND NOT NATS.  The paired design cannot yield a nats-valued
deficit: with m documents the deficit I(Y;K2|Y') is capped by log m, and at text-sized output
alphabets Y' identifies Y, so H(Y|Y') = 0 and the deficit is exactly zero while the divergence
statistic reads 100%.  (Regressions Q6/Q7 in tests/test_deficit_observable.py pin both facts, and Q7
exhibits an operation that diverges on every pair yet attains the corner.)  So `divergence_nats` in
the raw rows is an EDIT statistic, never a capacity, and is not reported here.

What the design does decide, per document pair and without estimating any mutual information, is the
sign of hypothesis (iii) of the corner corollary -- "the regenerated material depends on the input
only through the part the operation keeps":

  TC  satisfies it by construction: its two prompts are literally identical, so identical output is
      required.  Any TC divergence means the discarded suffix has leaked into the prompt and the whole
      comparison is void.  This is the implementation check.
  FR  violates it exactly when its output changes although only the DISCARDED suffix changed.

THE COPY CONFOUND.  If the FR arm merely transcribes the reference passage it is not a rewriter at
all, and "the output changed" would say nothing about hypothesis (iii).  `retain_A` -- the UPSTREAM
key's detector run on the operation's output -- settles this from the recorded data: because the
context seed reads only the last w tokens, a verbatim continuation reproduces the generation-time seed
chain exactly, so a copying row shows an astronomically small log10 p under K1.  We report the rate at
which that fires alongside the divergence rate, so a reader can see the two are not the same rows.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np

from .analysis import clopper_pearson_lower, mtag

LN10 = math.log(10.0)


def load(results: str, pattern: str = "sweep_*.jsonl") -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(results, pattern))):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- well behaved at k = 0 and k = n, where the normal interval is not."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def summarise(rows) -> dict:
    out = {}
    for model in sorted({r["model"] for r in rows}):
        for arm in ("TC", "FR"):
            sel = [r for r in rows if r["model"] == model and r["arm"] == arm]
            if not sel:
                continue
            n = len(sel)
            ident = sum(1 for r in sel if r["identical"])
            # integrity: TC's two prompts must be identical, FR's must differ.  If this is violated the
            # arms are not what they claim and nothing below means anything.
            bad_prompt = sum(1 for r in sel
                             if r.get("prompt_same") != (1 if arm == "TC" else 0))
            # copy certificate: did the operation simply transcribe the inherited text?
            copyish = sum(1 for r in sel if r.get("retain_A", {}).get("log10_p", 0.0) < -6)
            lo, hi = wilson_ci(n - ident, n)
            out[f"{model}|{arm}"] = {
                "model": model, "arm": arm, "n": n,
                "identical": ident,
                "diverged": n - ident,
                "diverge_rate": (n - ident) / n,
                "diverge_lo95": lo, "diverge_hi95": hi,
                "bad_prompt": bad_prompt,
                "copy_fire": copyish,
                "copy_rate": copyish / n,
                "edit_norm": float(np.mean([r["edit_norm"] for r in sel])),
                "F_A": float(np.mean([r["F_A_nats"] for r in sel])),
                "n_keys": len({r.get("key_idx", 0) for r in sel}),
                "n_pairs": len({r["pair"] for r in sel}),
            }
    return out


def per_lambda(rows) -> list[dict]:
    out = []
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["arm"], r["lam"])].append(r)
    for (m, arm, lam), sel in sorted(by.items()):
        n = len(sel)
        ident = sum(1 for r in sel if r["identical"])
        out.append({"model": m, "arm": arm, "lam": lam, "n": n,
                    "diverge_rate": (n - ident) / n,
                    "F_A": float(np.mean([r["F_A_nats"] for r in sel]))})
    return out


def write_tex(summ, plam, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    models = sorted({v["model"] for v in summ.values()})
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Does the regenerated material depend on input the operation discards?"
             r" Paired documents share a prefix and differ only in the suffix; both members are"
             r" processed under the same key and the same seed, so the only thing that differs is"
             r" whether the discarded suffix is visible in the prompt. \emph{Diverged} is the fraction"
             r" of pairs whose outputs are not byte-identical --- the fraction on which hypothesis"
             r" (iii) of \Cref{cor:corner} fails. \op{TC} must read $0$ by construction and is the"
             r" implementation check. \emph{Copying} is the fraction of rows on which the upstream"
             r" key's detector fires at $10^{-6}$, i.e.\ on which the operation transcribed its input"
             r" rather than rewriting it; it is reported so that divergence cannot be confused with"
             r" transcription. We report a rate and not a capacity: see \Cref{app:sweep}.}",
             r"\label{tab:sweep}",
             r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Model & Arm & pairs$\times$keys & diverged & $95\%$ CI & copying \\", r"\midrule"]
    for m in models:
        for arm in ("TC", "FR"):
            v = summ.get(f"{m}|{arm}")
            if not v:
                continue
            lines.append(
                r"%s & \op{%s} & %d & %.3f & $[%.3f, %.3f]$ & %.3f \\"
                % (m.replace("_", r"\_"), arm, v["n"], v["diverge_rate"],
                   v["diverge_lo95"], v["diverge_hi95"], v["copy_rate"]))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(outdir, "tab_sweep.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    macros = []
    for v in summ.values():
        t = mtag(v["model"], v["arm"])
        macros += [
            r"\newcommand{\Sweep%sN}{%d}" % (t, v["n"]),
            r"\newcommand{\Sweep%sDiv}{%.3f}" % (t, v["diverge_rate"]),
            r"\newcommand{\Sweep%sDivPct}{%.0f}" % (t, 100 * v["diverge_rate"]),
            r"\newcommand{\Sweep%sIdent}{%d}" % (t, v["identical"]),
            r"\newcommand{\Sweep%sCopy}{%.3f}" % (t, v["copy_rate"]),
            r"\newcommand{\Sweep%sBad}{%d}" % (t, v["bad_prompt"]),
            r"\newcommand{\Sweep%sPairs}{%d}" % (t, v["n_pairs"]),
            r"\newcommand{\Sweep%sKeys}{%d}" % (t, v["n_keys"]),
        ]
    with open(os.path.join(outdir, "facts_sweep.tex"), "w") as fh:
        fh.write("% AUTO-GENERATED by tcwm.sweep_analysis -- do not edit by hand.\n")
        fh.write("\n".join(macros) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--outdir", default="figs")
    args = ap.parse_args()

    rows = load(args.results)
    if not rows:
        raise SystemExit("no sweep_*.jsonl found")
    print(f"{len(rows)} sweep rows")

    summ = summarise(rows)
    plam = per_lambda(rows)
    write_tex(summ, plam, args.outdir)

    print("\n--- hypothesis (iii) of cor:corner, per model and arm ---")
    print("    'diverged' = output changed although only the DISCARDED suffix changed")
    for k in sorted(summ):
        v = summ[k]
        flag = ""
        if v["arm"] == "TC" and v["diverged"] > 0:
            flag = "   <-- TC MUST NOT DIVERGE: the prefix is leaking into the prompt"
        if v["bad_prompt"]:
            flag += f"   <-- {v['bad_prompt']} rows failed the prompt-integrity check"
        print(f"  {v['model']:>14s} {v['arm']}  n={v['n']:4d} ({v['n_pairs']} pairs x {v['n_keys']} keys)"
              f"  diverged={v['diverge_rate']:.3f} [{v['diverge_lo95']:.3f},{v['diverge_hi95']:.3f}]"
              f"  copying={v['copy_rate']:.3f}  edit_norm={v['edit_norm']:.2f}"
              f"  F_A={v['F_A']:.1f}{flag}")

    print("\n--- divergence by truncation point (FR only) ---")
    for r in plam:
        if r["arm"] != "FR":
            continue
        print(f"  {r['model']:>14s}  lam={r['lam']:.3f}  n={r['n']:3d}  "
              f"diverged={r['diverge_rate']:.3f}  F_A={r['F_A']:.1f}")

    print(f"\nwrote {args.outdir}/tab_sweep.tex and {args.outdir}/facts_sweep.tex")


if __name__ == "__main__":
    main()
