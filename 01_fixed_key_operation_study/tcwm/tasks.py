"""The task spectrum: prompts, ground truth where it exists, and deterministic metrics.

The spectrum runs from tasks that leave the model almost total freedom to tasks that pin the
output down completely:

    story > openqa > summarize > paraphrase > translate > constrained_rewrite > local_edit > copy

Every task is built from the same pool of source paragraphs so that differences across tasks
are differences in the *constraint*, not in the subject matter.  ``story`` and ``openqa`` take
only a topic/question derived from the source paragraph's first sentence, so even the open
tasks are matched in topic.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import dataclass

__all__ = ["TASK_ORDER", "build_examples", "load_sources", "chrf", "levenshtein_ratio",
           "verify", "Example"]

TASK_ORDER = ["story", "openqa", "summarize", "paraphrase", "translate",
              "constrained_rewrite", "local_edit", "copy"]

# words that are common enough to appear in most paragraphs, used for the local-edit task
EDIT_PAIRS = [("the", "th3"), ("of", "0f"), ("and", "&nd"), ("in", "1n"), ("to", "t0"),
              ("a", "@"), ("is", "1s"), ("was", "w@s"), ("for", "f0r"), ("that", "th@t")]


@dataclass
class Example:
    task: str
    idx: int
    prompt: str
    source: str
    reference: str | None = None      # programmatic ground truth, when one exists
    meta: dict | None = None


# --------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------

def _clean(t: str) -> str:
    t = unicodedata.normalize("NFC", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = t.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    return t


def load_sources(path: str, n: int = 200, min_chars: int = 400, max_chars: int = 900) -> list[str]:
    """Load source paragraphs.  ``path`` may be a .parquet (wikitext) or a .jsonl fallback."""
    texts: list[str] = []
    if path.endswith(".parquet"):
        import pandas as pd

        df = pd.read_parquet(path)
        col = "text" if "text" in df.columns else df.columns[0]
        for raw in df[col].tolist():
            t = _clean(str(raw))
            if t.startswith("=") or len(t) < min_chars:
                continue
            if len(t) > max_chars:
                t = t[:max_chars]
                t = t[: t.rfind(". ") + 1] if ". " in t else t
            if len(t) >= min_chars and t.count(" ") > 40:
                texts.append(t)
            if len(texts) >= n:
                break
    else:
        with open(path) as fh:
            for line in fh:
                t = _clean(json.loads(line)["text"])
                if len(t) >= min_chars:
                    texts.append(t)
                if len(texts) >= n:
                    break
    if len(texts) < n:
        raise RuntimeError(f"only {len(texts)} usable sources in {path}, need {n}")
    return texts[:n]


def _first_sentence(t: str) -> str:
    m = re.split(r"(?<=[.!?])\s", t)
    return m[0] if m else t[:120]


def _topic(t: str) -> str:
    s = _first_sentence(t)
    return s[:160].rstrip(" .")


def _pick_edit_word(src: str):
    """Pick a word that occurs at least twice, matched case-sensitively so that the reference
    output is an injective function of the input (see _apply_edit)."""
    padded = f" {src} "
    for w, repl in EDIT_PAIRS:
        if padded.count(f" {w} ") >= 2:
            return w, repl
    return None


def _apply_edit(src: str, word: str, repl: str) -> str:
    """Case-SENSITIVE word replacement.

    Deterministic is not injective.  With IGNORECASE, "The cat ... the mat ... THE dog" and
    "the cat ... The mat ... the dog" map to the same reference, so the pre-image of a reference
    output has size at least 2^k for k occurrences and log N_epsilon is at least k log 2 -- about 10
    nats at a typical k, not the 0 that the injectivity claim of Theorem (fidelity floor) requires.
    Case sensitivity restores injectivity on the support.
    """
    return re.sub(rf"(?<![\w]){re.escape(word)}(?![\w])", repl, src)


# --------------------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------------------

def build_examples(sources: list[str], tasks=None, per_task: int = 50) -> list[Example]:
    tasks = tasks or TASK_ORDER
    out: list[Example] = []
    for task in tasks:
        made = 0
        for i, src in enumerate(sources):
            if made >= per_task:
                break
            ex = _build_one(task, i, src)
            if ex is not None:
                out.append(ex)
                made += 1
        if made < per_task:
            raise RuntimeError(f"task {task}: only {made} examples, need {per_task}")
    return out


def _build_one(task: str, i: int, src: str) -> Example | None:
    if task == "story":
        p = (f"Write a short story of about 150 words on this theme: {_topic(src)}.\n"
             "Write only the story.")
        return Example(task, i, p, src)
    if task == "openqa":
        p = (f"Here is a statement: \"{_first_sentence(src)}\"\n"
             "Explain the background and significance of this topic in about 150 words. "
             "Write only the explanation.")
        return Example(task, i, p, src)
    if task == "summarize":
        p = ("Summarise the following passage in two or three sentences. "
             f"Write only the summary.\n\nPassage:\n{src}")
        return Example(task, i, p, src)
    if task == "paraphrase":
        p = ("Rewrite the following passage in different words, preserving its meaning and "
             f"approximate length. Write only the rewritten passage.\n\nPassage:\n{src}")
        return Example(task, i, p, src)
    if task == "translate":
        p = ("Translate the following English passage into French. "
             f"Write only the French translation.\n\nPassage:\n{src}")
        return Example(task, i, p, src)
    if task == "constrained_rewrite":
        p = ("Rewrite the following passage under three hard constraints: (1) keep exactly the "
             "same number of sentences; (2) begin each sentence with the same word it begins "
             "with now; (3) keep every proper noun, number and date exactly as it appears. "
             f"Write only the rewritten passage.\n\nPassage:\n{src}")
        return Example(task, i, p, src, meta={"n_sent": len(_sentences(src)),
                                              "firsts": [s.split(" ")[0] for s in _sentences(src)]})
    if task == "local_edit":
        pick = _pick_edit_word(src)
        if pick is None:
            return None
        w, repl = pick
        ref = _apply_edit(src, w, repl)
        p = (f"In the passage below, replace every occurrence of the word \"{w}\" with "
             f"\"{repl}\". Change nothing else at all: reproduce every other character exactly. "
             f"Write only the resulting passage.\n\nPassage:\n{src}")
        return Example(task, i, p, src, reference=ref, meta={"word": w, "repl": repl})
    if task == "copy":
        p = ("Reproduce the passage below exactly, character for character, with no commentary."
             f"\n\nPassage:\n{src}")
        return Example(task, i, p, src, reference=src)
    raise ValueError(task)


def _sentences(t: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


# --------------------------------------------------------------------------------------
# deterministic metrics
# --------------------------------------------------------------------------------------

def _ngrams(s: str, n: int):
    return [s[i:i + n] for i in range(len(s) - n + 1)]


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF), the standard reference-based string metric.

    Returns a value in [0, 1].  Precision and recall are averaged over n = 1..max_n as in the
    original definition; orders with no n-grams on either side are skipped.
    """
    hyp = re.sub(r"\s+", " ", hyp.strip())
    ref = re.sub(r"\s+", " ", ref.strip())
    if not hyp or not ref:
        return 0.0
    precs, recs = [], []
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        from collections import Counter

        ch, cr = Counter(h), Counter(r)
        overlap = sum((ch & cr).values())
        precs.append(overlap / len(h))
        recs.append(overlap / len(r))
    if not precs:
        return 0.0
    p = sum(precs) / len(precs)
    r = sum(recs) / len(recs)
    if p == 0 and r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def levenshtein_ratio(a: str, b: str) -> float:
    """1 - normalised Levenshtein distance, in [0, 1].  O(len(a) * len(b)) time, O(len(b)) space."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


FRENCH_MARKERS = (" le ", " la ", " les ", " des ", " du ", " une ", " est ", " qui ", " dans ",
                  " pour ", " que ", " et ", "é", "è", "à", "ç")


def verify(ex: Example, output: str) -> dict:
    """Task-appropriate deterministic fidelity measurements.  Never a pass/fail alone:
    we report the raw numbers and let the analysis threshold them."""
    out = {"len_chars": len(output), "chrf_to_source": chrf(output, ex.source)}
    if ex.reference is not None:
        out["chrf_to_reference"] = chrf(output, ex.reference)
        out["lev_to_reference"] = levenshtein_ratio(output.strip(), ex.reference.strip())
        out["exact"] = float(output.strip() == ex.reference.strip())
    if ex.task == "local_edit":
        w, repl = ex.meta["word"], ex.meta["repl"]
        out["edit_applied"] = float(repl in output)
        out["residual_word"] = float(
            len(re.findall(rf"(?<![\w]){re.escape(w)}(?![\w])", output, flags=re.IGNORECASE)))
    if ex.task == "constrained_rewrite":
        sents = _sentences(output)
        out["n_sent_match"] = float(len(sents) == ex.meta["n_sent"])
        firsts = [s.split(" ")[0] for s in sents]
        k = min(len(firsts), len(ex.meta["firsts"]))
        out["first_word_match"] = (
            sum(firsts[j].strip(",.;:").lower() == ex.meta["firsts"][j].strip(",.;:").lower()
                for j in range(k)) / max(1, len(ex.meta["firsts"])))
    if ex.task == "translate":
        low = f" {output.lower()} "
        out["french_markers"] = float(sum(m in low for m in FRENCH_MARKERS))
    if ex.task == "summarize":
        out["len_ratio"] = len(output) / max(1, len(ex.source))
    return out
