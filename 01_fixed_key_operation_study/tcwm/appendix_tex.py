"""Emit the offline appendix experiments as LaTeX tables and macros.

    python -m tcwm.appendix_tex --results results --outdir figs

Every number the appendix prose quotes goes through a generated macro, for the same reason the main
text does: a hand-typed number is a number no run has to justify, and this paper has already been
bitten once by exactly that.  The macro names are case-preserved through `esc`, matching
`tcwm.analysis.write_facts`.
"""

from __future__ import annotations

import argparse
import json
import os

MODELS = ["llama-3.2-3b-instruct", "qwen3-1.7b", "qwen3-4b"]
PRETTY = {"llama-3.2-3b-instruct": "Llama-3.2-3B", "qwen3-1.7b": "Qwen3-1.7B",
          "qwen3-4b": "Qwen3-4B"}


# One tag convention for the whole project.  This module had its own, which mapped "." to a literal
# "b" and so produced qwenThreeOnebSevenb where the main emitter produced qwenThreeOneSevenb -- two
# names for one model, in one paper.
from .analysis import mtag as esc


def load(results: str) -> dict:
    data = {}
    for m in MODELS:
        p = os.path.join(results, f"appendix_{m}.json")
        if os.path.exists(p):
            with open(p) as fh:
                data[m] = json.load(fh)
    return data


def tab_a1(data) -> str:
    """Detection-length curve: certified nats and detection rate against observed prefix length."""
    lens = sorted({d["prefix_len"] for m in data for d in data[m]["a1_detection_length"]})
    head = " & ".join(f"${L}$" for L in lens)
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Detection against the length of the observed prefix, on \op{copy} at hop~1"
             r" (the operation that retains everything). Each cell is the detection rate at"
             r" $\alpha=10^{-6}$ with, in parentheses, the certified $\dbin{\mathrm{TPR}}{\alpha}$ in"
             r" nats. Evidence accumulates smoothly with length; the certified column saturates at the"
             r" sample-size ceiling, not at the phenomenon.}",
             r"\label{tab:a1}",
             r"\begin{tabular}{l" + "c" * len(lens) + "}", r"\toprule",
             r"Model & \multicolumn{%d}{c}{observed prefix length (tokens)} \\" % len(lens),
             r"\cmidrule(lr){2-%d}" % (len(lens) + 1),
             " & " + head + r" \\", r"\midrule"]
    for m in MODELS:
        if m not in data:
            continue
        by = {d["prefix_len"]: d for d in data[m]["a1_detection_length"]}
        cells = []
        for L in lens:
            d = by.get(L)
            cells.append("---" if d is None
                         else f"{d['detect_rate_1e6']:.2f} ({d['certified_nats']:.1f})")
        lines.append(f"{PRETTY[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def tab_a2(data) -> str:
    """Detector context width, matched and mismatched against the generator's width."""
    widths = sorted({d["width"] for m in data for d in data[m]["a2_context_width"]})
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{What a context-hash detector recovers when its window width $w$ does not match"
             r" the generator's ($w=4$, starred). A mismatched detector reads at the null level of one"
             r" nat and fires on no document at all: the context hash is not a detail of the"
             r" implementation but the entire mechanism by which retention is observable. Cells are"
             r" mean realised evidence in nats, with the detection rate at $\alpha=10^{-6}$ in"
             r" parentheses.}",
             r"\label{tab:a2}",
             r"\begin{tabular}{l" + "c" * len(widths) + "}", r"\toprule",
             r"Model & \multicolumn{%d}{c}{detector context width $w$} \\" % len(widths),
             r"\cmidrule(lr){2-%d}" % (len(widths) + 1),
             " & " + " & ".join(f"${w}$" + ("$^\\star$" if w == 4 else "") for w in widths) + r" \\",
             r"\midrule"]
    for m in MODELS:
        if m not in data:
            continue
        by = {d["width"]: d for d in data[m]["a2_context_width"]}
        cells = [("---" if w not in by else
                  f"{by[w]['evidence_nats']:.1f} ({by[w]['detect_rate_1e6']:.2f})")
                 for w in widths]
        lines.append(f"{PRETTY[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def tab_a3(data) -> str:
    """Removal at a controlled edit budget, priced in the corollary's own units."""
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Random-substitution attack at a controlled edit budget, on \op{copy} at hop~1."
             r" $m$ is the mean number of positions changed; \emph{priced} is the budget"
             r" $m\log(en V_\epsilon/m)$ that \Cref{cor:removal} charges for those edits, with"
             r" $V_\epsilon=|\V|$ (an attacker bound by no task may write any token). Rows above the"
             r" rule are budgets \emph{too small to pay for the information present}: there"
             r" \Cref{cor:removal} forbids the information from having been destroyed, yet the deployed"
             r" detector has already given up a third to a half of its evidence. That difference is"
             r" the gap of \Cref{rem:honest}, measured.}",
             r"\label{tab:a3}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & edit rate & $m$ & priced (nats) & evidence (nats) & detect@$10^{-6}$ \\",
             r"\midrule"]
    for m in MODELS:
        if m not in data:
            continue
        I = data[m]["I_YK1_nats"]
        rows = data[m]["a3_removal"]
        lines.append(r"\multicolumn{6}{l}{\textit{%s} --- $\I(Y;K_1\mid X)=%.0f$ nats} \\"
                     % (PRETTY[m], I))
        prev_covered = False
        for d in rows:
            if d["budget_covers_I"] and not prev_covered:
                lines.append(r"\cmidrule(lr){2-6}")
                prev_covered = True
            lines.append(
                r"\quad & %.3f & %.1f & %.0f & %.1f & %.3f \\"
                % (d["edit_rate"], d["m_mean"], d["priced_budget_nats"],
                   d["evidence_nats"], d["detect_rate_1e6"]))
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def macros(data) -> str:
    """Every number the appendix prose quotes, as a generated macro."""
    out = []

    def cmd(name, val, fmt="%s"):
        out.append(r"\newcommand{\%s}{%s}" % (name, fmt % val))

    for m in MODELS:
        if m not in data:
            continue
        t = esc(m)
        d = data[m]
        cmd("AppNdocs" + t, d["n_docs"], "%d")
        cmd("AppIyk" + t, d["I_YK1_nats"], "%.0f")
        full = [x for x in d["a1_detection_length"] if x["prefix_len"] == 192]
        if full:
            cmd("AppFullEvidence" + t, full[0]["evidence_nats"], "%.1f")
            cmd("AppFullCertified" + t, full[0]["certified_nats"], "%.1f")
            cmd("AppFullDetect" + t, 100 * full[0]["detect_rate_1e6"], "%.0f")
        match = [x for x in d["a2_context_width"] if x["matches_generator"]]
        mism = [x for x in d["a2_context_width"] if not x["matches_generator"]]
        if match and mism:
            cmd("AppMatchedEvidence" + t, match[0]["evidence_nats"], "%.1f")
            cmd("AppMismatchMaxEvidence" + t, max(x["evidence_nats"] for x in mism), "%.1f")
            cmd("AppMismatchMaxDetect" + t, max(x["detect_rate_1e6"] for x in mism), "%.3f")
        # the largest edit budget that CANNOT pay for the information present, and what the
        # detector has already lost there: this is the gap, in one pair of numbers
        under = [x for x in d["a3_removal"] if not x["budget_covers_I"] and x["m_mean"] > 0]
        base = d["a3_removal"][0]
        if under:
            u = under[-1]
            cmd("AppGapRate" + t, 100 * u["edit_rate"], "%.1f")
            cmd("AppGapM" + t, u["m_mean"], "%.1f")
            cmd("AppGapPriced" + t, u["priced_budget_nats"], "%.0f")
            cmd("AppGapEvidence" + t, u["evidence_nats"], "%.1f")
            cmd("AppGapLossPct" + t,
                100 * (1 - u["evidence_nats"] / max(base["evidence_nats"], 1e-9)), "%.0f")
            cmd("AppGapDetect" + t, u["detect_rate_1e6"], "%.3f")
            cmd("AppBaseDetect" + t, base["detect_rate_1e6"], "%.3f")
        bs = d.get("a4_bootstrap", {}).get("doc_H_total")
        if bs:
            cmd("AppBootHLo" + t, bs["lo95"], "%.1f")
            cmd("AppBootHHi" + t, bs["hi95"], "%.1f")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--outdir", default="figs")
    args = ap.parse_args()
    data = load(args.results)
    if not data:
        raise SystemExit("no appendix_*.json found -- run tcwm.appendix_offline first")
    os.makedirs(args.outdir, exist_ok=True)
    for name, text in (("tab_a1.tex", tab_a1(data)), ("tab_a2.tex", tab_a2(data)),
                       ("tab_a3.tex", tab_a3(data)), ("facts_appendix.tex", macros(data))):
        with open(os.path.join(args.outdir, name), "w") as fh:
            fh.write(text)
        print(f"wrote {os.path.join(args.outdir, name)}")
    print(f"models: {', '.join(data)}")


if __name__ == "__main__":
    main()
