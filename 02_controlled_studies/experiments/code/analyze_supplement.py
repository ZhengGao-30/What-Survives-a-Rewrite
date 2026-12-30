"""Analyze completed supplementary runs at the document level.

Usage::

    python analyze_supplement.py RUN_DIR [RUN_DIR ...] --output analysis.json

Each run contains ``records.jsonl`` and a ``completion.json``.  Incomplete runs,
duplicates, incomplete pairs, and unequal multihop cohorts are rejected.  Detector
evidence (-ln p) is a descriptive score, not an information estimate.  All intervals
and tests use documents as the sampling unit; wrong keys and hops are not treated
as additional documents.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.stats import binom, binomtest


SCHEMA_VERSION = 1
SUITES = {"paired", "multihop", "structured"}
OPERATIONS = {"copy", "paraphrase", "summarize", "translate", "task_resample"}
ARMS = {"race", "plain"}
SUITE_OPS = {
    "paired": {"copy", "paraphrase", "summarize"},
    "multihop": {"paraphrase", "translate"},
    "structured": {"copy", "paraphrase", "task_resample"},
}
CONFIRMATORY_MODELS = {"Qwen3-4B", "Llama-3.2-3B-Instruct"}
CONFIRMATORY_DOCUMENTS = {"paired": 200, "multihop": 64, "structured": 64}
LN10 = math.log(10.0)


class ValidationError(ValueError):
    """A run cannot support complete-cohort supplementary analysis."""


def _integer(value: Any, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValidationError(f"{name} must be an integer >= {minimum}")


def _finite_tree(value: Any, name: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"{name} contains a non-finite numeric value")
    if isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, f"{name}.{key}")
    elif isinstance(value, list):
        for item in value:
            _finite_tree(item, name)


def _detector(detector: Any, name: str) -> None:
    if not isinstance(detector, dict):
        raise ValidationError(f"{name} must be a detector object")
    log_p = detector.get("log10_p")
    if (
        isinstance(log_p, bool)
        or not isinstance(log_p, (int, float))
        or not math.isfinite(log_p)
        or log_p > 0
    ):
        raise ValidationError(f"{name}.log10_p must be finite and <= 0")
    _integer(detector.get("n"), f"{name}.n")


def _validate_row(row: Any, index: int) -> None:
    name = f"record {index}"
    if not isinstance(row, dict):
        raise ValidationError(f"{name} must be an object")
    _finite_tree(row, name)
    if type(row.get("schema_version")) is not int or row["schema_version"] != 1:
        raise ValidationError(f"{name}: unsupported schema_version")
    if row.get("kind") not in {"upstream", "operation"}:
        raise ValidationError(f"{name}: invalid kind")
    if not isinstance(row.get("model"), str) or not row["model"].strip():
        raise ValidationError(f"{name}: model must be a nonempty string")
    if row.get("suite") not in SUITES:
        raise ValidationError(f"{name}: invalid suite")
    if "phase" in row and row["phase"] not in {"pilot", "confirmatory"}:
        raise ValidationError(f"{name}: invalid experiment phase")
    _integer(row.get("doc_id"), f"{name}.doc_id")
    _integer(row.get("key1"), f"{name}.key1")
    if not isinstance(row.get("text"), str):
        raise ValidationError(f"{name}.text must be a string")
    tokens = row.get("tokens")
    if not isinstance(tokens, list):
        raise ValidationError(f"{name}.tokens must be a list")
    for token in tokens:
        _integer(token, f"{name}.tokens entry")
    if "hit_token_limit" in row and type(row["hit_token_limit"]) is not bool:
        raise ValidationError(f"{name}.hit_token_limit must be boolean when recorded")
    if not isinstance(row.get("prompt_tail"), list):
        raise ValidationError(f"{name}.prompt_tail must be a token-id list")
    for token in row["prompt_tail"]:
        _integer(token, f"{name}.prompt_tail entry")
    _detector(row.get("retain"), f"{name}.retain")
    wrong = row.get("retain_wrong")
    if not isinstance(wrong, list) or not wrong:
        raise ValidationError(f"{name}.retain_wrong must be a nonempty list")
    for detector in wrong:
        _detector(detector, f"{name}.retain_wrong")
    if row.get("injected") is not None:
        _detector(row["injected"], f"{name}.injected")
    if ("narrative_retain" in row) != ("narrative_retain_wrong" in row):
        raise ValidationError(f"{name}: narrative detector and wrong-key controls must occur together")
    if "narrative_retain" in row:
        narrative_wrong = row["narrative_retain_wrong"]
        if row["narrative_retain"] is None:
            if narrative_wrong != []:
                raise ValidationError(f"{name}: unavailable narrative must have empty wrong-key controls")
        elif not isinstance(narrative_wrong, list) or not narrative_wrong:
            raise ValidationError(f"{name}: narrative_retain_wrong must be a nonempty list")
        else:
            _detector(row["narrative_retain"], f"{name}.narrative_retain")
            for detector in narrative_wrong:
                _detector(detector, f"{name}.narrative_retain_wrong")
    if row["suite"] == "structured":
        fidelity = row.get("task_fidelity")
        if not isinstance(fidelity, dict):
            raise ValidationError(f"{name}: missing task_fidelity")
        for flag in ("parse_ok", "task_exact"):
            if type(fidelity.get(flag)) is not bool:
                raise ValidationError(f"{name}.task_fidelity.{flag} must be boolean")
        _integer(fidelity.get("correct_fields"), f"{name}.correct_fields")
        _integer(fidelity.get("total_fields"), f"{name}.total_fields", minimum=1)
        if fidelity["correct_fields"] > fidelity["total_fields"]:
            raise ValidationError(f"{name}: correct_fields exceeds total_fields")
        expected_exact = fidelity["parse_ok"] and (
            fidelity["correct_fields"] == fidelity["total_fields"]
        )
        if fidelity["task_exact"] != expected_exact:
            raise ValidationError(f"{name}: task_exact contradicts parsed field counts")
        if "narrative_words" in fidelity:
            _integer(fidelity["narrative_words"], f"{name}.narrative_words")
        if "length_ok" in fidelity:
            if type(fidelity["length_ok"]) is not bool:
                raise ValidationError(f"{name}.length_ok must be boolean when recorded")
            if not fidelity["parse_ok"] and fidelity["length_ok"]:
                raise ValidationError(f"{name}: invalid JSON cannot satisfy narrative length")
            if fidelity["parse_ok"] and "narrative_words" in fidelity:
                if fidelity["length_ok"] != (60 <= fidelity["narrative_words"] <= 90):
                    raise ValidationError(f"{name}: length_ok contradicts narrative_words")
    if row["kind"] == "upstream":
        return
    if row.get("op") not in OPERATIONS or row.get("arm") not in ARMS:
        raise ValidationError(f"{name}: invalid operation or arm")
    _integer(row.get("hop"), f"{name}.hop", minimum=1)
    expected_hops = {1, 2, 3} if row["suite"] == "multihop" else {1}
    if row["hop"] not in expected_hops:
        raise ValidationError(f"{name}: unexpected hop {row['hop']} for {row['suite']}")
    if row.get("upstream_doc_id") != row["doc_id"]:
        raise ValidationError(f"{name}: upstream_doc_id does not match doc_id")
    if "fresh_key" not in row:
        raise ValidationError(f"{name}: missing fresh_key")
    if row["arm"] == "race":
        _integer(row["fresh_key"], f"{name}.fresh_key")
    elif row["fresh_key"] is not None:
        raise ValidationError(f"{name}: plain arm must have fresh_key=null")
    for marker in ("carried_forward", "carryforward", "carry_forward"):
        if row.get(marker, False):
            raise ValidationError(f"{name}: carryforward is not allowed")
    if "generated" in row and row["generated"] is not True:
        raise ValidationError(f"{name}: operation must be genuinely generated")
    if row["suite"] == "structured":
        if type(row.get("upstream_task_valid")) is not bool:
            raise ValidationError(f"{name}.upstream_task_valid must be boolean")


def validate_records(records: Sequence[dict]) -> list[dict]:
    """Validate schema, complete paired arms, and complete common-cohort hops.

    Completion manifests are checked separately by :func:`load_completed_runs`.
    This pure function also accepts operation-only records for in-memory analysis.
    If upstream records are supplied for a model/suite, their cohort must match.
    """
    operations: list[dict] = []
    seen: set[tuple] = set()
    phases: set[str] = set()
    upstream: dict[tuple, set[int]] = defaultdict(set)
    document_keys: dict[tuple, int] = {}
    upstream_task_valid: dict[tuple, bool] = {}
    cells: dict[tuple, set[int]] = defaultdict(set)
    narrative_cells: dict[tuple, set[bool]] = defaultdict(set)
    suite_operations: dict[tuple, set[str]] = defaultdict(set)
    suite_docs: dict[tuple, set[int]] = defaultdict(set)
    for index, row in enumerate(records, start=1):
        _validate_row(row, index)
        phases.add(row.get("phase", "unspecified"))
        model_suite = (row["model"], row["suite"])
        document = (*model_suite, row["doc_id"])
        if document in document_keys and document_keys[document] != row["key1"]:
            raise ValidationError(f"inconsistent upstream key for {document}")
        document_keys[document] = row["key1"]
        if row["kind"] == "upstream":
            identity = ("upstream", *document)
            upstream[model_suite].add(row["doc_id"])
        else:
            identity = ("operation", *document, row["op"], row["arm"], row["hop"])
            cell = (*model_suite, row["op"], row["arm"], row["hop"])
            cells[cell].add(row["doc_id"])
            narrative_cells[cell].add("narrative_retain" in row)
            if row["suite"] == "structured":
                if document in upstream_task_valid and upstream_task_valid[document] != row["upstream_task_valid"]:
                    raise ValidationError(f"inconsistent upstream_task_valid for {document}")
                upstream_task_valid[document] = row["upstream_task_valid"]
            suite_operations[model_suite].add(row["op"])
            suite_docs[model_suite].add(row["doc_id"])
            operations.append(row)
        if identity in seen:
            raise ValidationError(f"duplicate record: {identity}")
        seen.add(identity)
    if not operations:
        raise ValidationError("no operation records")
    if len(phases) != 1:
        raise ValidationError("cannot pool pilot, confirmatory, or unspecified-phase records")
    for cell, present in narrative_cells.items():
        if len(present) > 1:
            raise ValidationError(f"partial narrative endpoint coverage at {cell}")
    for (model, suite), ops in sorted(suite_operations.items()):
        cohort = suite_docs[(model, suite)]
        if (model, suite) in upstream and upstream[(model, suite)] != cohort:
            raise ValidationError(f"upstream/operation cohort mismatch: {model}/{suite}")
        hops = (1, 2, 3) if suite == "multihop" else (1,)
        for op in sorted(ops):
            for arm in sorted(ARMS):
                for hop in hops:
                    key = (model, suite, op, arm, hop)
                    missing = sorted(cohort - cells.get(key, set()))
                    if missing:
                        raise ValidationError(
                            f"missing pair/hop or unequal cohort at {key}: docs {missing[:10]}"
                        )
    return operations


def load_completed_runs(run_dirs: Iterable[str | Path]) -> list[dict]:
    """Load only manifest-declared COMPLETED runs, then validate their union."""
    all_records: list[dict] = []
    paths = list(run_dirs)
    if not paths:
        raise ValidationError("at least one run directory is required")
    for run_dir in paths:
        path = Path(run_dir)
        try:
            manifest = json.loads((path / "completion.json").read_text(encoding="utf-8"))
            lines = (path / "records.jsonl").read_text(encoding="utf-8").splitlines()
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationError(f"cannot load completed run {path}: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValidationError(f"{path}: completion manifest must be an object")
        _finite_tree(manifest, str(path))
        if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
            raise ValidationError(f"{path}: unsupported completion schema")
        if manifest.get("state") != "COMPLETED":
            raise ValidationError(f"{path}: run is not COMPLETED")
        for field in ("expected_operation_rows", "actual_operation_rows"):
            _integer(manifest.get(field), f"{path}/{field}", minimum=1)
        if not isinstance(manifest.get("model"), str) or not manifest["model"].strip():
            raise ValidationError(f"{path}: manifest has no valid model")
        if manifest.get("suite") not in SUITES:
            raise ValidationError(f"{path}: manifest has no valid suite")
        if "phase" in manifest and manifest["phase"] not in {"pilot", "confirmatory"}:
            raise ValidationError(f"{path}: invalid manifest phase")
        records = []
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{path}/records.jsonl:{line_number}: {exc}") from exc
            _validate_row(row, line_number)
            if row["model"] != manifest["model"] or row["suite"] != manifest["suite"]:
                raise ValidationError(f"{path}:{line_number}: record/manifest model or suite mismatch")
            if row.get("phase", "unspecified") != manifest.get("phase", "unspecified"):
                raise ValidationError(f"{path}:{line_number}: record/manifest phase mismatch")
            records.append(row)
        actual = sum(row["kind"] == "operation" for row in records)
        if actual != manifest["actual_operation_rows"] or actual != manifest["expected_operation_rows"]:
            raise ValidationError(f"{path}: operation count mismatch ({actual} records)")
        if {row["op"] for row in records if row["kind"] == "operation"} != SUITE_OPS[manifest["suite"]]:
            raise ValidationError(f"{path}: operation set does not match the prespecified suite")
        if "effective_config" in manifest:
            cfg = manifest["effective_config"]
            if not isinstance(cfg, dict):
                raise ValidationError(f"{path}: effective_config must be an object")
            _integer(cfg.get("doc_offset"), f"{path}/doc_offset")
            _integer(cfg.get("n_docs"), f"{path}/n_docs", minimum=1)
            expected_docs = set(range(cfg["doc_offset"], cfg["doc_offset"] + cfg["n_docs"]))
            if {row["doc_id"] for row in records if row["kind"] == "operation"} != expected_docs:
                raise ValidationError(f"{path}: cohort differs from effective_config")
        for field in ("expected_upstream_rows", "actual_upstream_rows"):
            if field in manifest:
                _integer(manifest[field], f"{path}/{field}", minimum=1)
                if sum(row["kind"] == "upstream" for row in records) != manifest[field]:
                    raise ValidationError(f"{path}: upstream count mismatch")
        # A complete run must stand alone; complementary incomplete runs cannot
        # make one another pass by being combined at analysis time.
        validate_records(records)
        all_records.extend(records)
    validate_records(all_records)
    return all_records


def evidence_nats(detector: dict) -> float:
    """Return a realized detector score, not mutual information."""
    _detector(detector, "detector")
    return -float(detector["log10_p"]) * LN10


def validate_confirmatory_cohorts(operations: Sequence[dict]) -> None:
    """Require the full prespecified cohorts before confirmatory reporting.

    A completed scheduler shard is not a completed confirmatory experiment. This
    gate also ensures that Holm always contains all six prespecified paired cells.
    Pilot and unspecified-phase synthetic fixtures are not confirmatory analyses.
    """
    if not operations or operations[0].get("phase") != "confirmatory":
        return
    for suite in sorted({row["suite"] for row in operations}):
        rows = [row for row in operations if row["suite"] == suite]
        if {row["model"] for row in rows} != CONFIRMATORY_MODELS:
            raise ValidationError(f"confirmatory {suite} requires both prespecified models")
        for model in sorted(CONFIRMATORY_MODELS):
            model_rows = [row for row in rows if row["model"] == model]
            expected_docs = set(range(CONFIRMATORY_DOCUMENTS[suite]))
            if {row["doc_id"] for row in model_rows} != expected_docs:
                raise ValidationError(f"confirmatory {suite}/{model} requires the complete {len(expected_docs)}-document cohort")
            if {row["op"] for row in model_rows} != SUITE_OPS[suite]:
                raise ValidationError(f"confirmatory {suite}/{model} requires every prespecified operation")


def bootstrap_mean_ci(
    values: Sequence[float], *, n_resamples: int = 5000, seed: int = 1729,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Seeded percentile bootstrap; one entry in values is one document."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValidationError("bootstrap values must be a nonempty finite vector")
    _integer(n_resamples, "n_resamples", minimum=1)
    _integer(seed, "seed")
    if not 0 < confidence < 1:
        raise ValidationError("confidence must lie strictly between zero and one")
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    # Bound temporary memory independently of the requested number of replicates.
    batch_size = max(1, min(256, 1_000_000 // len(array)))
    for start in range(0, n_resamples, batch_size):
        size = min(batch_size, n_resamples - start)
        indices = rng.integers(0, len(array), size=(size, len(array)))
        means[start:start + size] = array[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    return float(lo), float(hi)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p values, in original input order."""
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in p_values):
        raise ValidationError("p values must be finite and between zero and one")
    count = len(p_values)
    adjusted = [0.0] * count
    previous = 0.0
    for rank, index in enumerate(sorted(range(count), key=lambda i: (p_values[i], i))):
        previous = max(previous, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = previous
    return adjusted


def paired_sign_test(differences: Sequence[float]) -> dict:
    """Two-sided exact sign test; exact zero differences are excluded as ties."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValidationError("paired differences must be a nonempty finite vector")
    positive = int(np.count_nonzero(values > 0))
    negative = int(np.count_nonzero(values < 0))
    untied = positive + negative
    p_value = float(binomtest(positive, untied, 0.5).pvalue) if untied else 1.0
    return {
        "positive_documents": positive,
        "negative_documents": negative,
        "tied_documents": int(len(values) - untied),
        "untied_documents": untied,
        "p_value": p_value,
        "alternative": "two-sided",
    }


def sign_test_resolution(untied: int, family_size: int, family_alpha: float = 0.05) -> dict:
    """Exact two-sided sign-test power conditional on the observed untied count.

    The first Holm threshold is conservative for every member of the family.
    q is a sign probability among nonzero differences, not a mean-effect size.
    """
    _integer(untied, "untied")
    _integer(family_size, "family_size", minimum=1)
    if not 0 < family_alpha < 1:
        raise ValidationError("family_alpha must lie strictly between zero and one")
    threshold = family_alpha / family_size
    critical = next((
        count for count in range(untied // 2 + 1, untied + 1)
        if 2 * binom.sf(count - 1, untied, 0.5) <= threshold
    ), None)

    def power(q: float) -> float:
        if critical is None:
            return 0.0
        return float(min(1.0, binom.cdf(untied - critical, untied, q)
                         + binom.sf(critical - 1, untied, q)))

    q80 = None
    if critical is not None:
        low, high = 0.5, 1.0
        for _ in range(60):
            middle = (low + high) / 2
            if power(middle) >= 0.8:
                high = middle
            else:
                low = middle
        q80 = high
    return {
        "untied_documents": untied,
        "holm_family_size": family_size,
        "family_alpha": family_alpha,
        "conservative_first_holm_threshold": threshold,
        "minimum_attainable_two_sided_p": min(1.0, 2.0 ** (1 - untied)),
        "critical_sign_count_in_one_direction": critical,
        "rejection_attainable": critical is not None,
        "power_by_positive_sign_probability": {str(q): power(q) for q in (0.6, 0.7, 0.8)},
        "positive_sign_probability_for_80_percent_power": q80,
        "interpretation": (
            "Conditional on the realized untied count; q=P(race-minus-plain score > 0 "
            "given a nonzero difference). Power uses both tails of the exact sign test "
            "at the conservative first Holm threshold. Symmetric for negative signs; "
            "not a minimum detectable mean difference or post-hoc evidence for a null."
        ),
    }


def _mean_summary(values: Sequence[float], bootstrap: int, seed: int, confidence: float) -> dict:
    return {
        "mean": float(np.mean(values)),
        "document_bootstrap_ci": list(bootstrap_mean_ci(
            values, n_resamples=bootstrap, seed=seed, confidence=confidence,
        )),
    }


def _rate_summary(values: Sequence[bool], bootstrap: int, seed: int, confidence: float) -> dict:
    count = int(sum(values))
    exact = binomtest(count, len(values)).proportion_ci(confidence_level=confidence, method="exact")
    result = _mean_summary([float(value) for value in values], bootstrap, seed, confidence)
    result.update({"count": count, "documents": len(values), "exact_binomial_ci": [float(exact.low), float(exact.high)]})
    return result


def _optional_rate_summary(
    values: Sequence[bool | None], bootstrap: int, seed: int, confidence: float,
) -> dict:
    """Missing historical diagnostics are unavailable, never silently false."""
    available = [value for value in values if value is not None]
    observed = _rate_summary(available, bootstrap, seed, confidence) if available else None
    return {
        "available_documents": len(available),
        "unavailable_documents": len(values) - len(available),
        "availability": _rate_summary(
            [value is not None for value in values], bootstrap, seed, confidence,
        ),
        "observed_rate": observed,
        "all_attempt_rate": observed if len(available) == len(values) else None,
    }


def _generation_summary(rows: Sequence[dict], bootstrap: int, seed: int, confidence: float) -> dict:
    lengths = [len(row["tokens"]) for row in rows]
    return {
        "generated_tokens": {
            **_mean_summary(lengths, bootstrap, seed, confidence),
            "minimum": min(lengths), "maximum": max(lengths), "documents": len(rows),
        },
        "hit_token_limit": _optional_rate_summary(
            [row.get("hit_token_limit") for row in rows], bootstrap, seed, confidence,
        ),
    }


def _narrative_length_summary(
    rows: Sequence[dict], bootstrap: int, seed: int, confidence: float,
) -> dict:
    # Invalid JSON is a failed length requirement, but its stored zero-word
    # sentinel must never enter a descriptive narrative word-count average.
    available = [row for row in rows if row["task_fidelity"]["parse_ok"]
                 and "narrative_words" in row["task_fidelity"]]
    counts = [row["task_fidelity"]["narrative_words"] for row in available]
    success = []
    for row in rows:
        fidelity = row["task_fidelity"]
        if not fidelity["parse_ok"]:
            success.append(False)
        elif "narrative_words" in fidelity:
            success.append(60 <= fidelity["narrative_words"] <= 90)
        else:
            success.append(fidelity.get("length_ok"))
    return {
        "required_word_range": [60, 90],
        "success": _optional_rate_summary(success, bootstrap, seed, confidence),
        "word_count": {
            "population": "strictly parsed reports with a recorded narrative word count only",
            "available_documents": len(available),
            "unavailable_documents": len(rows) - len(available),
            "document_ids": [row["doc_id"] for row in available],
            "mean": float(np.mean(counts)) if counts else None,
            "minimum": min(counts) if counts else None,
            "maximum": max(counts) if counts else None,
        },
    }


def _endpoint_summary(
    rows: Sequence[dict], *, detector_field: str, wrong_field: str,
    threshold: float, bootstrap: int, seed: int, confidence: float,
) -> dict:
    detected = [row[detector_field]["log10_p"] <= threshold for row in rows]
    wrong_rates = [
        sum(det["log10_p"] <= threshold for det in row[wrong_field]) / len(row[wrong_field])
        for row in rows
    ]
    return {
        "retained_detection": _rate_summary(detected, bootstrap, seed, confidence),
        "retained_evidence_nats": _mean_summary(
            [evidence_nats(row[detector_field]) for row in rows], bootstrap, seed, confidence,
        ),
        "wrong_key_detection": _mean_summary(wrong_rates, bootstrap, seed, confidence),
        "wrong_keys_per_document": [len(row[wrong_field]) for row in rows],
    }


def _task_summary(
    rows: Sequence[dict], *, detector_field: str, threshold: float,
    bootstrap: int, seed: int, confidence: float,
) -> dict:
    fidelity = [row["task_fidelity"] for row in rows]
    exact = [item["task_exact"] for item in fidelity]
    return {
        "parse_ok": _rate_summary([item["parse_ok"] for item in fidelity], bootstrap, seed, confidence),
        "exact": _rate_summary(exact, bootstrap, seed, confidence),
        "exact_and_not_detected": _rate_summary(
            [good and row[detector_field]["log10_p"] > threshold for good, row in zip(exact, rows)],
            bootstrap, seed, confidence,
        ),
        "correct_field_fraction": _mean_summary(
            [item["correct_fields"] / item["total_fields"] for item in fidelity],
            bootstrap, seed, confidence,
        ),
        "narrative_length": _narrative_length_summary(rows, bootstrap, seed, confidence),
    }


def _narrative_summary(
    rows: Sequence[dict], *, threshold: float, bootstrap: int, seed: int, confidence: float,
) -> dict:
    available = [row for row in rows if row.get("narrative_retain") is not None]
    result = {
        "population": "available narrative spans only (diagnostic; missing scores are not zero-imputed)",
        "documents": len(available), "document_ids": [row["doc_id"] for row in available],
        "unavailable_documents": len(rows) - len(available),
        "availability": _rate_summary(
            [row.get("narrative_retain") is not None for row in rows], bootstrap, seed, confidence,
        ),
    }
    if available:
        result.update(_endpoint_summary(
            available, detector_field="narrative_retain", wrong_field="narrative_retain_wrong",
            threshold=threshold, bootstrap=bootstrap, seed=seed, confidence=confidence,
        ))
        if available[0]["suite"] == "structured":
            result["task"] = _task_summary(
                available, detector_field="narrative_retain", threshold=threshold,
                bootstrap=bootstrap, seed=seed, confidence=confidence,
            )
    return result


def _upstream_summaries(
    records: Sequence[dict], threshold: float, bootstrap: int, seed: int, confidence: float,
) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        if row["kind"] == "upstream":
            groups[(row["model"], row["suite"])].append(row)
    summaries = []
    for (model, suite), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["doc_id"])
        summary = {
            "model": model, "suite": suite,
            "population": "all archived upstream attempts",
            "documents": len(rows), "document_ids": [row["doc_id"] for row in rows],
            **_endpoint_summary(
                rows, detector_field="retain", wrong_field="retain_wrong", threshold=threshold,
                bootstrap=bootstrap, seed=seed, confidence=confidence,
            ),
            "generation": _generation_summary(rows, bootstrap, seed, confidence),
        }
        if suite == "structured":
            summary["task"] = _task_summary(
                rows, detector_field="retain", threshold=threshold,
                bootstrap=bootstrap, seed=seed, confidence=confidence,
            )
        if all("narrative_retain" in row for row in rows):
            summary["narrative_endpoint"] = _narrative_summary(
                rows, threshold=threshold, bootstrap=bootstrap, seed=seed, confidence=confidence,
            )
        summaries.append(summary)
    return summaries


def _structured_paired_contrasts(
    operations: Sequence[dict], bootstrap: int, seed: int,
) -> list[dict]:
    """Unadjusted pointwise 95% CIs for within-document alternatives minus copy.

    Each document contributes once, including every parse/task failure. Narrative
    availability never selects the population for these primary contrasts.
    """
    groups: dict[tuple, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in operations:
        if row["suite"] == "structured":
            groups[(row["model"], row["arm"])][row["op"]][row["doc_id"]] = row
    contrasts = []
    for (model, arm), cells in sorted(groups.items()):
        # Pure-analysis fixtures may contain only a subset of operations; full
        # run loading and confirmatory gates still require the prescribed set.
        if "copy" not in cells:
            continue
        reference = cells["copy"]
        for alternative in ("paraphrase", "task_resample"):
            if alternative not in cells:
                continue
            target = cells[alternative]
            if set(target) != set(reference):
                raise ValidationError(f"structured contrast cohort mismatch: {model}/{arm}/{alternative}")
            ids = sorted(reference)
            score = [evidence_nats(target[doc]["retain"]) - evidence_nats(reference[doc]["retain"])
                     for doc in ids]
            success = [int(target[doc]["task_fidelity"]["task_exact"])
                       - int(reference[doc]["task_fidelity"]["task_exact"]) for doc in ids]
            contrasts.append({
                "model": model, "suite": "structured", "arm": arm,
                "alternative_operation": alternative, "reference_operation": "copy", "hop": 1,
                "comparison": "alternative minus copy, paired by document",
                "population": "all attempted documents; no output-success or narrative-availability filtering",
                "documents": len(ids), "document_ids": ids,
                "pointwise_confidence": 0.95,
                "retained_evidence_nats_difference": _mean_summary(score, bootstrap, seed, 0.95),
                "task_success_fraction_difference": _mean_summary(success, bootstrap, seed, 0.95),
                "inference_scope": "pointwise document-bootstrap intervals, unadjusted for multiplicity; no significance claim",
            })
    return contrasts


def multihop_policy_audit(
    records: Sequence[dict], *, alpha: float = 0.01, n_resamples: int = 5000,
    seed: int = 1729, confidence: float = 0.95,
) -> list[dict]:
    """Compare actual full trajectories with offline stop-and-carryforward.

    The simulated old policy keeps the first stopping output at every later hop.
    Its outputs are selected from observations, not additional model generations.
    Each difference uses the same document; stopped documents remain in both arms
    of this comparison. No active-only or changed-cohort comparison is performed.
    """
    operations = validate_records(records)
    upstream = {
        (row["model"], row["doc_id"]): row
        for row in records if row["kind"] == "upstream" and row["suite"] == "multihop"
    }
    trajectories: dict[tuple, dict[int, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in operations:
        if row["suite"] != "multihop":
            continue
        for flag in ("old_policy_stop_now", "old_policy_would_already_stop", "exact_tokens_to_prev"):
            if type(row.get(flag)) is not bool:
                raise ValidationError(f"multihop policy audit requires boolean {flag}")
        for field in ("replay_doc0", "replay_prev"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValidationError(f"multihop policy audit requires finite {field} in [0, 1]")
        trajectories[(row["model"], row["op"], row["arm"])][row["doc_id"]][row["hop"]] = row
    results = []
    threshold = math.log10(alpha)
    for (model, op, arm), documents in sorted(trajectories.items()):
        full_by_hop: dict[int, list[dict]] = defaultdict(list)
        old_by_hop: dict[int, list[dict]] = defaultdict(list)
        carried_by_hop: dict[int, list[bool]] = defaultdict(list)
        for doc in sorted(documents):
            frozen = None
            previous = upstream.get((model, doc))
            for hop in (1, 2, 3):
                row = documents[doc][hop]
                if row["old_policy_would_already_stop"] != (frozen is not None):
                    raise ValidationError(f"multihop stop-history mismatch for {model}/{op}/{arm}/{doc}/{hop}")
                if previous is not None and row["exact_tokens_to_prev"] != (row["tokens"] == previous["tokens"]):
                    raise ValidationError(f"multihop exact-copy marker mismatch for document {doc}, hop {hop}")
                stop = row["exact_tokens_to_prev"] or len(row["text"].strip()) < 40
                if row["old_policy_stop_now"] != stop:
                    raise ValidationError(f"multihop stopping rule mismatch for document {doc}, hop {hop}")
                full_by_hop[hop].append(row)
                old_by_hop[hop].append(row if frozen is None else frozen)
                carried_by_hop[hop].append(frozen is not None)
                if frozen is None and stop:
                    frozen = row
                previous = row
        for hop in (1, 2, 3):
            full, old = full_by_hop[hop], old_by_hop[hop]
            full_score = [evidence_nats(row["retain"]) for row in full]
            old_score = [evidence_nats(row["retain"]) for row in old]
            full_detect = [row["retain"]["log10_p"] <= threshold for row in full]
            old_detect = [row["retain"]["log10_p"] <= threshold for row in old]
            summarize = lambda values: _mean_summary(values, n_resamples, seed, confidence)
            rate = lambda values: _rate_summary(values, n_resamples, seed, confidence)
            result = {
                "model": model, "suite": "multihop", "op": op, "arm": arm, "hop": hop,
                "documents": len(full), "document_ids": sorted(documents),
                "comparison": "actual full trajectory minus offline first-stop carryforward, same documents",
                "offline_carried_forward": rate(carried_by_hop[hop]),
                "full_generation": {
                    "retained_evidence_nats": summarize(full_score),
                    "retained_detection": rate(full_detect),
                    "replay_doc0": summarize([row["replay_doc0"] for row in full]),
                    "replay_prev": summarize([row["replay_prev"] for row in full]),
                    "token_length": summarize([len(row["tokens"]) for row in full]),
                    "trimmed_character_length": summarize([len(row["text"].strip()) for row in full]),
                    "exact_tokens_to_previous": rate([row["exact_tokens_to_prev"] for row in full]),
                    "short_output": rate([len(row["text"].strip()) < 40 for row in full]),
                },
                "offline_old_policy": {
                    "retained_evidence_nats": summarize(old_score),
                    "retained_detection": rate(old_detect),
                    "replay_doc0": summarize([row["replay_doc0"] for row in old]),
                    "token_length": summarize([len(row["tokens"]) for row in old]),
                    "trimmed_character_length": summarize([len(row["text"].strip()) for row in old]),
                },
                "paired_difference": {
                    "retained_evidence_nats": summarize([a - b for a, b in zip(full_score, old_score)]),
                    "detection_fraction": summarize([int(a) - int(b) for a, b in zip(full_detect, old_detect)]),
                    "replay_doc0": summarize([a["replay_doc0"] - b["replay_doc0"] for a, b in zip(full, old)]),
                    "token_length": summarize([len(a["tokens"]) - len(b["tokens"]) for a, b in zip(full, old)]),
                },
            }
            results.append(result)
    return results


def analyze_records(
    records: Sequence[dict], *, alpha: float = 0.01, n_resamples: int = 5000,
    seed: int = 1729, confidence: float = 0.95,
) -> dict:
    """Produce suite-stratified descriptive estimates and paired sign tests.

    This is a pure aggregation function: it performs no file writes and never
    drops records based on generation length, detector score, or task fidelity.
    """
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValidationError("alpha must lie strictly between zero and one")
    operations = validate_records(records)
    validate_confirmatory_cohorts(operations)
    threshold = math.log10(alpha)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    pairs: dict[tuple, dict[int, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in operations:
        groups[(row["model"], row["suite"], row["op"], row["arm"], row["hop"])].append(row)
        if row["suite"] == "paired" and row["hop"] == 1:
            pairs[(row["model"], row["suite"], row["op"])][row["doc_id"]][row["arm"]] = row
    estimates = []
    for (model, suite, op, arm, hop), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["doc_id"])
        result = {
            "model": model, "suite": suite, "op": op, "arm": arm, "hop": hop,
            "documents": len(rows), "document_ids": [row["doc_id"] for row in rows],
            **_endpoint_summary(
                rows, detector_field="retain", wrong_field="retain_wrong", threshold=threshold,
                bootstrap=n_resamples, seed=seed, confidence=confidence,
            ),
            "generation": _generation_summary(rows, n_resamples, seed, confidence),
        }
        if "narrative_retain" in rows[0]:
            result["narrative_endpoint"] = _narrative_summary(
                rows,
                threshold=threshold, bootstrap=n_resamples, seed=seed, confidence=confidence,
            )
        if suite == "structured":
            result["task"] = _task_summary(
                rows, detector_field="retain", threshold=threshold,
                bootstrap=n_resamples, seed=seed, confidence=confidence,
            )
            result["task"]["population"] = "all attempted documents (primary)"
            valid_rows = [row for row in rows if row["upstream_task_valid"]]
            sensitivity = {
                "population": "upstream-valid subset (sensitivity only; not the primary population)",
                "documents": len(valid_rows),
                "document_ids": [row["doc_id"] for row in valid_rows],
            }
            if valid_rows:
                sensitivity.update(_endpoint_summary(
                    valid_rows, detector_field="retain", wrong_field="retain_wrong", threshold=threshold,
                    bootstrap=n_resamples, seed=seed, confidence=confidence,
                ))
                sensitivity["task"] = _task_summary(
                    valid_rows, detector_field="retain", threshold=threshold,
                    bootstrap=n_resamples, seed=seed, confidence=confidence,
                )
                if "narrative_retain" in valid_rows[0]:
                    sensitivity["narrative_endpoint"] = _narrative_summary(
                        valid_rows,
                        threshold=threshold, bootstrap=n_resamples, seed=seed, confidence=confidence,
                    )
            result["upstream_valid_sensitivity"] = sensitivity
        estimates.append(result)
    comparisons = []
    for (model, suite, op), documents in sorted(pairs.items()):
        ids = sorted(documents)
        differences = [
            evidence_nats(documents[doc]["race"]["retain"])
            - evidence_nats(documents[doc]["plain"]["retain"])
            for doc in ids
        ]
        comparisons.append({
            "model": model, "suite": suite, "op": op, "hop": 1,
            "documents": len(ids), "document_ids": ids,
            "score_difference": "retained -ln(p), race minus plain",
            "difference_nats": _mean_summary(differences, n_resamples, seed, confidence),
            "sign_test": paired_sign_test(differences),
        })
    adjusted = holm_adjust([item["sign_test"]["p_value"] for item in comparisons])
    for item, p_value in zip(comparisons, adjusted):
        item["sign_test"]["holm_p_value"] = p_value
        item["sign_test"]["holm_reject"] = p_value <= 1 - confidence
        item["sign_test"]["resolution"] = sign_test_resolution(
            item["sign_test"]["untied_documents"], len(comparisons), 1 - confidence,
        )
    structured_contrasts = _structured_paired_contrasts(operations, n_resamples, seed)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "COMPLETE_COHORT_VALIDATED",
        "phase": operations[0].get("phase", "unspecified"),
        "alpha": alpha, "confidence": confidence, "bootstrap_resamples": n_resamples,
        "bootstrap_seed": seed, "operation_rows": len(operations),
        "upstream_rows": sum(row["kind"] == "upstream" for row in records),
        "sampling_unit": "document, stratified by model and suite",
        "holms_family": "all paired-suite model/operation cells in this analysis",
        "holms_family_size": len(comparisons),
        "interpretation": [
            "Detector evidence is a descriptive realized -ln(p) score, not mutual information.",
            "Failure to reject a difference does not establish equivalence.",
            "Wrong-key rates are averaged within documents before document bootstrap.",
            "Structured task exactness describes the specified fields, not free-prose semantic fidelity.",
            "The task_resample operation is not asserted to implement the exact conditional-resampling optimizer.",
            "Upstream-valid subset results are sensitivity analyses; the primary denominator includes all attempts.",
            "Intervals describe document sampling conditional on the evaluated keys and model settings.",
            "No documents are filtered by output length, score, parse success, or task exactness.",
            "Missing historical generation diagnostics are unavailable, not false; invalid-JSON word-count sentinels are not averaged.",
            "Sign-test resolution is conditional on realized untied documents and concerns sign probability, not mean-effect MDE.",
            "Structured copy contrasts use all attempted paired documents and pointwise 95% intervals without multiplicity adjustment or significance claims.",
        ],
        "upstream_summary_population": "archived upstream rows only; operation-only inputs have no upstream estimate",
        "upstream_summaries": _upstream_summaries(records, threshold, n_resamples, seed, confidence),
        "estimates": estimates, "paired_comparisons": comparisons,
        "structured_paired_contrasts": structured_contrasts,
        "structured_contrast_scope": {
            "family": "each structured-suite model/arm, paraphrase-minus-copy and task_resample-minus-copy",
            "observed_contrasts": len(structured_contrasts),
            "full_two_model_design_contrasts": 8,
            "endpoints_per_contrast": 2,
            "pointwise_confidence": 0.95,
            "multiplicity": "unadjusted pointwise intervals; 16 intervals in the full eight-contrast design; no familywise coverage or significance claim",
        },
        "multihop_policy_audit": multihop_policy_audit(
            records, alpha=alpha, n_resamples=n_resamples, seed=seed, confidence=confidence,
        ) if any(row["suite"] == "multihop" for row in operations) else [],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", "-o", type=Path)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--bootstrap", type=int, default=5000, help="Document bootstrap resamples")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)
    try:
        records = load_completed_runs(args.run_dirs)
        result = analyze_records(
            records, alpha=args.alpha, n_resamples=args.bootstrap, seed=args.seed,
            confidence=args.confidence,
        )
    except ValidationError as exc:
        parser.error(str(exc))
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(content, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
