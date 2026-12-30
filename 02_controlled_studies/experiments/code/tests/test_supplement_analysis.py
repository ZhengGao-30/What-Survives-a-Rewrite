"""Independent CPU fixtures for the supplementary document-level analysis."""

from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "analyze_supplement.py"
SPEC = importlib.util.spec_from_file_location("supplement_analysis", SOURCE)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def detector(log_p=-1.0):
    return {"log10_p": log_p, "n": 3}


def record(doc=0, arm="race", hop=1, suite="paired", op="copy", log_p=-1.0):
    row = {
        "schema_version": 1, "kind": "operation", "model": "fixture-model",
        "suite": suite, "doc_id": doc, "upstream_doc_id": doc,
        "op": op, "arm": arm, "hop": hop, "key1": 42,
        "fresh_key": 100 + doc * 3 + hop if arm == "race" else None,
        "retain": detector(log_p), "retain_wrong": [detector(-0.1), detector(-3.0)],
        "injected": detector(-3.0) if arm == "race" else None,
        "text": "short", "tokens": [1, 2, 3], "prompt_tail": [4, 5],
    }
    if suite == "structured":
        row["upstream_task_valid"] = True
        row["task_fidelity"] = {
            "parse_ok": True, "task_exact": True, "correct_fields": 2, "total_fields": 2,
        }
    if suite == "multihop":
        row.update(old_policy_stop_now=True, old_policy_would_already_stop=hop > 1,
                   exact_tokens_to_prev=True, replay_doc0=0.5, replay_prev=0.5)
    return row


def cohort(n=3, suite="paired", ops=("copy",)):
    hops = (1, 2, 3) if suite == "multihop" else (1,)
    return [record(doc, arm, hop, suite, op) for op in ops for doc in range(n) for arm in ("race", "plain") for hop in hops]


def write_run(path, rows, **changes):
    # Disk fixtures follow the full prespecified operation set; pure functions
    # above can use a smaller cell set when testing an isolated statistic.
    if {row["op"] for row in rows} == {"copy"} and rows[0]["suite"] == "paired":
        expanded = []
        for op in sorted(analysis.SUITE_OPS["paired"]):
            for row in deepcopy(rows):
                row["op"] = op
                expanded.append(row)
        rows = expanded
    path.mkdir()
    manifest = {
        "schema_version": 1, "state": "COMPLETED", "model": "fixture-model",
        "suite": rows[0]["suite"], "expected_operation_rows": len(rows), "actual_operation_rows": len(rows),
    }
    manifest.update(changes)
    (path / "completion.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_evidence_is_ln_not_log10():
    assert analysis.evidence_nats(detector(-2.0)) == pytest.approx(2 * math.log(10))


def test_sign_test_ties_and_two_sided_exact_probability():
    result = analysis.paired_sign_test([1, 2, 3, 4, 0, 0])
    assert result["untied_documents"] == 4
    assert result["tied_documents"] == 2
    assert result["p_value"] == pytest.approx(2 / 2**4)
    assert analysis.paired_sign_test([0, 0])["p_value"] == 1.0
    assert analysis.paired_sign_test([1, -1])["p_value"] == 1.0


def test_holm_preserves_original_order_and_monotonicity():
    assert analysis.holm_adjust([0.04, 0.001, 0.03]) == pytest.approx([0.06, 0.003, 0.06])
    assert analysis.holm_adjust([1.0, 0.8]) == [1.0, 1.0]
    assert analysis.holm_adjust([]) == []


def test_seeded_document_bootstrap_matches_explicit_resampling():
    values = np.array([0.0, 1.0, 5.0])
    rng = np.random.default_rng(42)
    indices = rng.integers(0, 3, size=(120, 3))
    expected = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    observed = analysis.bootstrap_mean_ci(values, seed=42, n_resamples=120)
    assert observed == pytest.approx(expected)
    assert observed == analysis.bootstrap_mean_ci(values, seed=42, n_resamples=120)


def test_wrong_keys_are_weighted_by_document_not_number_of_keys():
    rows = cohort(n=2)
    for row in rows:
        row["retain_wrong"] = [detector(-3)] if row["doc_id"] == 0 else [detector(-0.1)] * 9
    result = analysis.analyze_records(rows, n_resamples=100)
    assert result["estimates"][0]["wrong_key_detection"]["mean"] == 0.5
    assert result["estimates"][0]["documents"] == 2


def test_threshold_is_inclusive_and_exact_interval_nonzero_at_zero_successes():
    rows = cohort(n=2)
    rows[0]["retain"]["log10_p"] = -2
    result = analysis.analyze_records(rows, n_resamples=100)
    arms = {row["arm"]: row for row in result["estimates"]}
    assert arms["race"]["retained_detection"]["mean"] == 0.5
    plain = arms["plain"]["retained_detection"]
    assert plain["count"] == 0
    assert plain["exact_binomial_ci"][1] > 0
    assert plain["document_bootstrap_ci"] == [0, 0]


def test_pairing_is_document_aligned_and_holm_spans_models_and_ops():
    rows = cohort(n=4, ops=("copy", "paraphrase"))
    for row in rows:
        if row["op"] == "copy" and row["arm"] == "race":
            row["retain"] = detector(-3)
    second_model = deepcopy(rows)
    for row in second_model:
        row["model"] = "second-model"
    result = analysis.analyze_records(list(reversed(rows + second_model)), n_resamples=100)
    assert result["holms_family_size"] == 4
    copies = [item for item in result["paired_comparisons"] if item["op"] == "copy"]
    assert copies[0]["difference_nats"]["mean"] == pytest.approx(2 * math.log(10))
    assert copies[0]["sign_test"]["p_value"] == 0.125
    assert copies[0]["sign_test"]["holm_p_value"] == 0.5
    assert all(not item["sign_test"]["holm_reject"] for item in copies)


def test_suites_do_not_collide_and_multihop_is_not_pseudoreplicated():
    rows = cohort(n=2, suite="paired") + cohort(n=2, suite="multihop")
    result = analysis.analyze_records(rows, n_resamples=100)
    assert result["operation_rows"] == 16
    assert result["holms_family_size"] == 1
    assert len(result["estimates"]) == 8
    assert all(item["documents"] == 2 for item in result["estimates"])


def test_structured_failures_stay_in_denominator_and_joint_event_is_exact():
    rows = cohort(n=3, suite="structured", ops=("task_resample",))
    for row in rows:
        if row["doc_id"] == 1:
            row["retain"] = detector(-3)
        if row["doc_id"] == 2:
            row["upstream_task_valid"] = False
            row["task_fidelity"] = {"parse_ok": False, "task_exact": False, "correct_fields": 0, "total_fields": 2}
            row["text"] = ""
            row["tokens"] = []
    result = analysis.analyze_records(rows, n_resamples=100)
    task = result["estimates"][0]["task"]
    assert task["exact"]["mean"] == pytest.approx(2 / 3)
    assert task["exact_and_not_detected"]["mean"] == pytest.approx(1 / 3)
    assert result["estimates"][0]["documents"] == 3
    sensitivity = result["estimates"][0]["upstream_valid_sensitivity"]
    assert sensitivity["documents"] == 2
    assert sensitivity["task"]["exact"]["mean"] == 1.0
    assert not result["paired_comparisons"]


def test_narrative_endpoint_and_empty_upstream_valid_subset():
    rows = cohort(n=2, suite="structured", ops=("task_resample",))
    for row in rows:
        row["upstream_task_valid"] = False
        row["narrative_retain"] = detector(-3)
        row["narrative_retain_wrong"] = [detector(-0.1)]
    result = analysis.analyze_records(rows, n_resamples=30)
    cell = result["estimates"][0]
    assert cell["retained_detection"]["count"] == 0
    assert cell["narrative_endpoint"]["retained_detection"]["count"] == 2
    assert cell["narrative_endpoint"]["task"]["exact_and_not_detected"]["count"] == 0
    assert cell["upstream_valid_sensitivity"]["documents"] == 0
    assert "task" not in cell["upstream_valid_sensitivity"]


def test_rejects_partial_narrative_coverage_and_inconsistent_upstream_validity():
    rows = cohort(n=2, suite="structured")
    rows[0]["narrative_retain"] = detector(-3)
    with pytest.raises(analysis.ValidationError, match="must occur together"):
        analysis.validate_records(rows)
    rows[0]["narrative_retain_wrong"] = [detector(-1)]
    with pytest.raises(analysis.ValidationError, match="partial narrative"):
        analysis.validate_records(rows)
    rows = cohort(n=2, suite="structured")
    rows[0]["upstream_task_valid"] = False
    with pytest.raises(analysis.ValidationError, match="inconsistent upstream_task_valid"):
        analysis.validate_records(rows)


def test_unavailable_narrative_not_zero_imputed():
    rows = cohort(n=2, suite="structured")
    for row in rows:
        row["narrative_retain"] = detector(-3) if row["doc_id"] == 0 else None
        row["narrative_retain_wrong"] = [detector(-1)] if row["doc_id"] == 0 else []
    cell = analysis.analyze_records(rows, n_resamples=20)["estimates"][0]["narrative_endpoint"]
    assert cell["documents"] == 1
    assert cell["unavailable_documents"] == 1
    assert cell["availability"]["mean"] == 0.5
    assert cell["retained_detection"]["mean"] == 1.0


def test_rejects_pilot_confirmatory_pooling():
    rows = cohort(n=2)
    for row in rows:
        row["phase"] = "pilot" if row["doc_id"] == 0 else "confirmatory"
    with pytest.raises(analysis.ValidationError, match="cannot pool"):
        analysis.analyze_records(rows, n_resamples=20)


@pytest.mark.parametrize("suite", ["paired", "multihop", "structured"])
def test_actual_runner_fake_engine_schema_integration(suite):
    # This deliberately produces no run-completion artifact and cannot be cited as data.
    import sys
    code = str(SOURCE.parent)
    tests = str(Path(__file__).resolve().parent)
    for path in (code, tests):
        if path not in sys.path:
            sys.path.insert(0, path)
    import run_supplement as runner
    from test_supplement_runner import FakeEngine, TestRunner
    rows = []
    config = TestRunner().config(suite)
    runner.run_cohort(FakeEngine("invalid"), config, "fixture-model", ["a", "b"], rows.append)
    report = analysis.analyze_records(rows, n_resamples=20)
    assert report["phase"] == "pilot"
    assert report["operation_rows"] == runner.expected_count(suite, config["n_docs"])


@pytest.mark.parametrize("change", [
    lambda rows: rows.append(deepcopy(rows[0])),
    lambda rows: rows.pop(),
    lambda rows: rows[0]["retain"].update(log10_p=float("nan")),
    lambda rows: rows[0]["retain"].update(log10_p=float("inf")),
    lambda rows: rows[0]["retain"].update(log10_p=0.1),
    lambda rows: rows[0]["retain"].update(n=-1),
    lambda rows: rows[0].update(retain_wrong=[]),
    lambda rows: rows[0].update(carried_forward=True),
    lambda rows: rows[0].update(upstream_doc_id=99),
    lambda rows: rows[0].update(key1=99),
    lambda rows: rows[0].update(hop=2),
    lambda rows: rows[0].update(schema_version=True),
    lambda rows: rows[0].update(tokens=[True]),
])
def test_rejects_invalid_or_incomplete_records(change):
    rows = cohort()
    change(rows)
    with pytest.raises(analysis.ValidationError):
        analysis.analyze_records(rows, n_resamples=10)


def test_rejects_missing_multihop_and_operation_cohort():
    rows = cohort(n=2, suite="multihop")
    rows = [row for row in rows if not (row["doc_id"] == 1 and row["hop"] == 3)]
    with pytest.raises(analysis.ValidationError, match="missing pair/hop"):
        analysis.validate_records(rows)
    rows = cohort(n=3, ops=("copy", "paraphrase"))
    rows = [row for row in rows if not (row["doc_id"] == 1 and row["op"] == "paraphrase")]
    with pytest.raises(analysis.ValidationError, match="unequal cohort"):
        analysis.validate_records(rows)


def test_rejects_inconsistent_task_flags():
    rows = cohort(suite="structured")
    rows[0]["task_fidelity"]["correct_fields"] = 1
    with pytest.raises(analysis.ValidationError, match="contradicts"):
        analysis.validate_records(rows)


def test_load_completed_run_and_cli(tmp_path):
    run = write_run(tmp_path / "run", cohort())
    rows = analysis.load_completed_runs([run])
    assert len(rows) == 18
    output = tmp_path / "nested" / "analysis.json"
    assert analysis.main([str(run), "--output", str(output), "--bootstrap", "50"]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "COMPLETE_COHORT_VALIDATED"
    assert report["operation_rows"] == 18


@pytest.mark.parametrize("changes", [
    {"state": "RUNNING"}, {"actual_operation_rows": 5}, {"expected_operation_rows": 7},
    {"schema_version": 2}, {"model": "wrong-model"}, {"suite": "multihop"},
])
def test_rejects_partial_or_inconsistent_manifests(tmp_path, changes):
    run = write_run(tmp_path / "run", cohort(), **changes)
    with pytest.raises(analysis.ValidationError):
        analysis.load_completed_runs([run])


def test_duplicate_input_run_rejected(tmp_path):
    run = write_run(tmp_path / "run", cohort())
    with pytest.raises(analysis.ValidationError, match="duplicate"):
        analysis.load_completed_runs([run, run])


def test_missing_manifest_and_truncated_json_rejected(tmp_path):
    with pytest.raises(analysis.ValidationError, match="cannot load"):
        analysis.load_completed_runs([tmp_path])
    run = write_run(tmp_path / "run", cohort())
    with (run / "records.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"kind":')
    with pytest.raises(analysis.ValidationError, match="records.jsonl"):
        analysis.load_completed_runs([run])


def test_multihop_same_document_carryforward_freezes_first_stopping_output():
    rows = cohort(n=2, suite="multihop", ops=("paraphrase",))
    for row in rows:
        hop, doc = row["hop"], row["doc_id"]
        # Document 0 stops at hop 1; document 1 stops at hop 2.
        stop_hop = doc + 1
        row["text"] = "short" if hop == stop_hop else "a" * 60
        row["tokens"] = [hop, doc]
        row["exact_tokens_to_prev"] = False
        row["old_policy_stop_now"] = hop == stop_hop
        row["old_policy_would_already_stop"] = hop > stop_hop
        row["retain"] = detector(-float(hop))
        row["replay_doc0"] = 1 / hop
    audits = analysis.multihop_policy_audit(rows, n_resamples=40)
    third = next(item for item in audits if item["hop"] == 3 and item["arm"] == "race")
    assert third["documents"] == 2
    assert third["offline_carried_forward"]["mean"] == 1
    assert third["offline_old_policy"]["retained_evidence_nats"]["mean"] == pytest.approx(1.5 * math.log(10))
    assert third["paired_difference"]["retained_evidence_nats"]["mean"] == pytest.approx(1.5 * math.log(10))
    assert third["paired_difference"]["detection_fraction"]["mean"] == 0.5
    first = next(item for item in audits if item["hop"] == 1 and item["arm"] == "race")
    assert first["paired_difference"]["retained_evidence_nats"]["mean"] == 0


def test_multihop_policy_audit_rejects_contradictory_flags():
    rows = cohort(n=2, suite="multihop")
    rows[0]["old_policy_would_already_stop"] = True
    with pytest.raises(analysis.ValidationError, match="stop-history"):
        analysis.multihop_policy_audit(rows, n_resamples=10)


def test_manifest_rejects_entire_missing_prespecified_operation(tmp_path):
    rows = cohort(ops=("copy", "paraphrase"))
    run = write_run(tmp_path / "run", rows)
    with pytest.raises(analysis.ValidationError, match="operation set"):
        analysis.load_completed_runs([run])


def test_confirmatory_requires_fixed_models_full_cohort_and_all_six_cells():
    rows = []
    for model in analysis.CONFIRMATORY_MODELS:
        for row in cohort(n=200, ops=tuple(analysis.SUITE_OPS["paired"])):
            row.update(model=model, phase="confirmatory")
            rows.append(row)
    analysis.validate_confirmatory_cohorts(rows)
    with pytest.raises(analysis.ValidationError, match="both prespecified"):
        analysis.validate_confirmatory_cohorts([row for row in rows if row["model"] == "Qwen3-4B"])
    with pytest.raises(analysis.ValidationError, match="complete 200-document"):
        analysis.validate_confirmatory_cohorts([row for row in rows if row["doc_id"] < 199])
    with pytest.raises(analysis.ValidationError, match="every prespecified"):
        analysis.validate_confirmatory_cohorts([row for row in rows if row["op"] != "summarize"])
    partial = [row for row in rows if row["model"] == "Qwen3-4B" and row["doc_id"] < 3]
    with pytest.raises(analysis.ValidationError, match="both prespecified"):
        analysis.analyze_records(partial, n_resamples=10)


def test_historical_missing_quality_fields_are_unavailable_not_false():
    result = analysis.analyze_records(cohort(n=2, suite="structured"), n_resamples=20)
    cell = result["estimates"][0]
    limits = cell["generation"]["hit_token_limit"]
    assert limits["available_documents"] == 0
    assert limits["unavailable_documents"] == 2
    assert limits["observed_rate"] is None
    assert limits["all_attempt_rate"] is None
    assert cell["generation"]["generated_tokens"]["mean"] == 3
    lengths = cell["task"]["narrative_length"]
    assert lengths["success"]["all_attempt_rate"] is None
    assert lengths["word_count"]["mean"] is None
    assert lengths["word_count"]["available_documents"] == 0
    assert result["upstream_summaries"] == []


def test_length_failure_denominator_and_word_count_exclude_invalid_sentinel():
    rows = cohort(n=3, suite="structured")
    for row in rows:
        doc = row["doc_id"]
        row["hit_token_limit"] = doc == 1
        row["task_fidelity"].update(narrative_words=[75, 0, 45][doc], length_ok=doc == 0)
        if doc == 1:
            row["task_fidelity"].update(parse_ok=False, task_exact=False, correct_fields=0)
    result = analysis.analyze_records(rows, n_resamples=40)
    cell = result["estimates"][0]
    lengths = cell["task"]["narrative_length"]
    assert lengths["success"]["all_attempt_rate"]["documents"] == 3
    assert lengths["success"]["all_attempt_rate"]["mean"] == pytest.approx(1 / 3)
    assert lengths["word_count"]["mean"] == 60
    assert lengths["word_count"]["minimum"] == 45
    assert lengths["word_count"]["maximum"] == 75
    assert lengths["word_count"]["document_ids"] == [0, 2]
    assert lengths["word_count"]["unavailable_documents"] == 1
    assert cell["generation"]["hit_token_limit"]["all_attempt_rate"]["mean"] == pytest.approx(1 / 3)


def test_upstream_initial_validity_and_partial_recording_are_reported_separately():
    rows = cohort(n=2, suite="structured")
    upstream = []
    for doc in (0, 1):
        row = deepcopy(next(item for item in rows if item["doc_id"] == doc))
        row.update(kind="upstream", retain=detector(-3 if doc == 0 else -1))
        row["tokens"] = list(range(4 + doc))
        if doc == 0:
            row["hit_token_limit"] = True
            row["task_fidelity"].update(narrative_words=70, length_ok=True)
        else:
            row["task_fidelity"].update(parse_ok=False, task_exact=False, correct_fields=0,
                                        narrative_words=0, length_ok=False)
            for item in rows:
                if item["doc_id"] == doc:
                    item["upstream_task_valid"] = False
        upstream.append(row)
    result = analysis.analyze_records(rows + upstream, n_resamples=30)
    assert result["upstream_rows"] == 2
    summary = result["upstream_summaries"][0]
    assert summary["document_ids"] == [0, 1]
    assert summary["retained_detection"]["mean"] == 0.5
    assert summary["wrong_key_detection"]["mean"] == 0.5
    assert summary["task"]["parse_ok"]["mean"] == 0.5
    assert summary["task"]["exact"]["mean"] == 0.5
    assert summary["task"]["narrative_length"]["word_count"]["mean"] == 70
    assert summary["generation"]["generated_tokens"]["mean"] == 4.5
    limits = summary["generation"]["hit_token_limit"]
    assert limits["observed_rate"]["mean"] == 1
    assert limits["available_documents"] == limits["unavailable_documents"] == 1
    assert limits["all_attempt_rate"] is None


def test_sign_resolution_uses_untied_count_and_actual_holm_family():
    rows = cohort(n=4, ops=("copy", "paraphrase"))
    for row in rows:
        if row["op"] == "paraphrase" and row["arm"] == "race" and row["doc_id"] < 2:
            row["retain"] = detector(-2)
    result = analysis.analyze_records(rows, n_resamples=20)
    by_op = {item["op"]: item["sign_test"]["resolution"] for item in result["paired_comparisons"]}
    assert by_op["copy"]["untied_documents"] == 0
    assert by_op["copy"]["minimum_attainable_two_sided_p"] == 1
    assert by_op["paraphrase"]["untied_documents"] == 2
    assert by_op["paraphrase"]["holm_family_size"] == 2
    assert by_op["paraphrase"]["conservative_first_holm_threshold"] == pytest.approx(0.025)
    assert by_op["paraphrase"]["minimum_attainable_two_sided_p"] == 0.5
    for summary in by_op.values():
        assert summary["critical_sign_count_in_one_direction"] is None
        assert not summary["rejection_attainable"]
        assert summary["positive_sign_probability_for_80_percent_power"] is None
        assert list(summary["power_by_positive_sign_probability"].values()) == [0, 0, 0]


def test_sign_resolution_matches_prespecified_200_document_benchmark_and_two_tails():
    summary = analysis.sign_test_resolution(200, 6)
    assert summary["critical_sign_count_in_one_direction"] == 120
    assert summary["positive_sign_probability_for_80_percent_power"] == pytest.approx(0.6262, abs=0.0001)
    small = analysis.sign_test_resolution(10, 1)
    assert small["critical_sign_count_in_one_direction"] == 9
    for q in (0.6, 0.7, 0.8):
        expected = sum(math.comb(10, k) * q ** k * (1 - q) ** (10 - k) for k in (0, 1, 9, 10))
        assert small["power_by_positive_sign_probability"][str(q)] == pytest.approx(expected)


def test_structured_copy_contrasts_pair_documents_keep_failures_and_have_no_tests():
    rows = cohort(n=2, suite="structured", ops=("copy", "paraphrase", "task_resample"))
    for row in rows:
        doc, op = row["doc_id"], row["op"]
        offset = {"copy": 0, "paraphrase": 1, "task_resample": -0.5}[op]
        row["retain"] = detector(-([1, 9][doc] + offset))
        valid = (doc == 1 if op == "copy" else doc == 0 if op == "paraphrase" else False)
        row["task_fidelity"].update(parse_ok=valid, task_exact=valid, correct_fields=2 if valid else 0)
        row["narrative_retain"] = None
        row["narrative_retain_wrong"] = []
    second = deepcopy(rows)
    for row in second:
        row["model"] = "second-model"
    report = analysis.analyze_records(list(reversed(rows + second)), n_resamples=100)
    contrasts = report["structured_paired_contrasts"]
    assert len(contrasts) == 8
    assert report["structured_contrast_scope"]["observed_contrasts"] == 8
    assert report["structured_contrast_scope"]["full_two_model_design_contrasts"] == 8
    assert report["structured_contrast_scope"]["pointwise_confidence"] == 0.95
    for item in contrasts:
        assert item["document_ids"] == [0, 1]
        assert item["documents"] == 2
        score = item["retained_evidence_nats_difference"]
        success = item["task_success_fraction_difference"]
        if item["alternative_operation"] == "paraphrase":
            assert score["mean"] == pytest.approx(math.log(10))
            assert score["document_bootstrap_ci"] == pytest.approx([math.log(10)] * 2)
            assert success["mean"] == 0
        else:
            assert score["mean"] == pytest.approx(-0.5 * math.log(10))
            assert success["mean"] == -0.5
        assert "p_value" not in json.dumps(item)
        assert "holm" not in json.dumps(item)
    rows = [row for row in rows if not (row["op"] == "paraphrase" and row["doc_id"] == 1)]
    with pytest.raises(analysis.ValidationError, match="missing pair/hop|unequal cohort"):
        analysis.analyze_records(rows, n_resamples=20)


@pytest.mark.parametrize("change", [
    lambda row: row.update(hit_token_limit=None),
    lambda row: row["task_fidelity"].update(narrative_words=-1),
    lambda row: row["task_fidelity"].update(narrative_words=40, length_ok=True),
    lambda row: row["task_fidelity"].update(length_ok=1),
])
def test_rejects_invalid_recorded_quality_diagnostics(change):
    rows = cohort(n=2, suite="structured")
    change(rows[0])
    with pytest.raises(analysis.ValidationError):
        analysis.analyze_records(rows, n_resamples=10)
