"""Local synthetic fixtures; no archived or remote experiment is changed."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_manifest_run as guard


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def fingerprint(path, remote_path):
    return {"path": remote_path, "size": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def make_manifest(plan="quality-pilot", paired_chunk=16):
    phase = "pilot" if plan == "quality-pilot" else "confirmatory"
    run_id = "run-synthetic-" + plan
    remote = "/remote/supplements/" + run_id
    sources = [{"path": f"experiments/configs/{suite}-{phase}.json", "size": 123,
                "sha256": "a" * 64} for suite in guard.SUITE_OPS]
    manifest = {"schema_version": 1, "kind": "single-suite-pbs-shards", "run_id": run_id,
                "plan": plan, "remote_root": remote, "models": list(guard.MODELS),
                "suites": sorted(guard.SUITE_OPS), "source_files": sources, "source_bytes": 369,
                "code_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest(), "jobs": []}
    for model, model_name in guard.MODELS.items():
        for suite, total in guard.CONFIRMATORY_DOCUMENTS.items():
            start, total, chunk = (204, 4, 4) if phase == "pilot" else (
                0, total, 8 if plan == "flex-confirmatory" else (
                    paired_chunk if suite == "paired" else 16))
            for offset in range(start, start + total, chunk):
                count = min(chunk, start + total - offset)
                suffix = f"{model}/{suite}/offset-{offset:06d}"
                config = {"schema_version": 1, "suite": suite, "phase": phase, "seed": 20260923,
                          "doc_offset": offset, "n_docs": count, "wrong_keys": 2,
                          "doc_tokens": 256 if suite == "structured" else 192,
                          "max_new_tokens": 256 if suite == "structured" else 384, "context_width": 4}
                manifest["jobs"].append({"shard_id": f"{model}-{suite}-{offset:06d}",
                    "model_tag": model, "model_name": model_name, "model_path": f"/models/{model}",
                    "suite": suite, "phase": phase, "doc_offset": offset, "n_docs": count,
                    "effective_config": config, "config_path": f"experiments/configs/{suite}-{phase}.json",
                    "cwd": f"{remote}/source", "argv": ["python", "run.py", "--sources", "/data/corpus"],
                    "expected_upstream_rows": count,
                    "expected_operation_rows": count * (12 if suite == "multihop" else 6),
                    **{f"{kind}_dir": f"{remote}/{kind}/{suffix}"
                       for kind in ("results", "logs", "checkpoints")}})
    return manifest


def fixture_rows(job):
    rows = []
    for doc in range(job["doc_offset"], job["doc_offset"] + job["n_docs"]):
        cfg, suite = job["effective_config"], job["suite"]
        seed = cfg["seed"]
        base = {"schema_version": 1, "kind": "upstream", "model": job["model_name"],
                "suite": suite, "phase": job["phase"], "doc_id": doc, "upstream_doc_id": doc,
                "key1": guard.stable_seed(seed, suite, doc, "upstream-key"),
                "experiment_seed": seed, "context_width": cfg["context_width"],
                "sampling_seed": guard.stable_seed(seed, suite, doc, "upstream-rng"),
                "wrong_keys": [guard.stable_seed(seed, suite, doc, "wrong-key", index)
                               for index in range(cfg["wrong_keys"])],
                "text": "short", "tokens": [1, 2, 3], "prompt_tail": [4, 5],
                "retain": {"log10_p": -1.0, "n": 3},
                "retain_wrong": [{"log10_p": -0.1, "n": 3}] * job["effective_config"]["wrong_keys"]}
        if job["suite"] == "structured":
            base["task_fidelity"] = {"parse_ok": False, "task_exact": False, "correct_fields": 0,
                                     "total_fields": 4, "narrative_words": 0, "length_ok": False}
        rows.append(deepcopy(base))
        for op in guard.SUITE_OPS[job["suite"]]:
            for arm in guard.ARMS:
                for hop in range(1, 4 if job["suite"] == "multihop" else 2):
                    row = deepcopy(base)
                    row.update(kind="operation", op=op, arm=arm, hop=hop, upstream_doc_id=doc,
                               fresh_key=guard.stable_seed(seed, suite, doc, op, hop, "fresh-key") if arm == "race" else None,
                               sampling_seed=guard.stable_seed(seed, suite, doc, op, arm, hop, "sampling"),
                               generated=True, carried_forward=False)
                    if job["suite"] == "structured":
                        row["upstream_task_valid"] = False
                    if job["suite"] == "multihop":
                        row.update(old_policy_stop_now=True, old_policy_would_already_stop=hop > 1,
                                   exact_tokens_to_prev=True, replay_doc0=1.0, replay_prev=1.0)
                    rows.append(row)
    return rows


class Fetch:
    def __init__(self, directory, plan="quality-pilot"):
        self.root = directory / "fetched"
        self.manifest_path = directory / "supplied-manifest.json"
        self.manifest = make_manifest(plan)
        self.sync_manifest()
        for job in self.manifest["jobs"]:
            result, logs = self.paths(job)
            write_json(result / "completion.json", {
                "schema_version": 1, "state": "COMPLETED", "model": job["model_name"],
                "model_path": job["model_path"], "source_path": "/data/corpus", "suite": job["suite"],
                "phase": job["phase"], "effective_config": job["effective_config"],
                **{f"{prefix}_{kind}_rows": job[f"expected_{kind}_rows"]
                   for prefix in ("expected", "actual") for kind in ("upstream", "operation")}})
            (result / "records.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in fixture_rows(job)), encoding="utf-8")
            write_json(logs / "job-state.json", {"schema_version": 1, "state": "COMPLETED",
                "exit_code": 0, "pbs_job_id": "123.server", "run_id": self.manifest["run_id"],
                "plan": self.manifest["plan"], "code_sha256": self.manifest["code_sha256"],
                **{k: job[k] for k in ("shard_id", "model_tag", "suite", "doc_offset", "n_docs")},
                **{f"{prefix}_{kind}_rows": job[f"expected_{kind}_rows"]
                   for prefix in ("expected", "actual") for kind in ("upstream", "operation")}})
            write_json(logs / "input-environment.json", {"schema_version": 1, "shard": job,
                "code_sha256": self.manifest["code_sha256"], "effective_config": job["effective_config"],
                "pbs_job_id": "123.server", "model_snapshot": job["model_path"],
                "config": {"path": f"{self.manifest['remote_root']}/source/{job['config_path']}",
                           "size": 123, "sha256": "a" * 64},
                "corpus": {"path": "/data/corpus", "size": 456, "sha256": "b" * 64}})
            if plan == "flex-confirmatory":
                path = logs / "input-environment.json"
                environment = json.loads(path.read_text(encoding="utf-8"))
                environment.update(runtime_profile="bf16-flex-x86_64", torch_num_threads=2,
                    cpu_architecture="x86_64", cuda_device_count=1, hardware_bf16=True,
                    bf16_kernel_check="PASS", gpu_compute_capability=[8, 0],
                    gpu_total_memory_bytes=40 * 1024 ** 3, gpu="NVIDIA A100",
                    thread_environment={name: "2" for name in (
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
                write_json(path, environment)
            self.refresh_checksums(job)

    def paths(self, job=None):
        job = job or self.manifest["jobs"][0]
        suffix = Path(job["model_tag"]) / job["suite"] / f"offset-{job['doc_offset']:06d}"
        return self.root / "results" / suffix, self.root / "logs" / suffix

    def sync_manifest(self):
        write_json(self.manifest_path, self.manifest)
        write_json(self.root / "manifest.json", self.manifest)

    def refresh_checksums(self, job=None):
        job = job or self.manifest["jobs"][0]
        result, logs = self.paths(job)
        state = json.loads((logs / "job-state.json").read_text())
        state["output_checksums"] = {
            key: fingerprint(result / name, f"{job['results_dir']}/{name}")
            for key, name in (("records", "records.jsonl"), ("completion", "completion.json"))}
        write_json(logs / "job-state.json", state)

    def load(self):
        return guard.load_manifest_run(self.manifest_path, self.root)


@pytest.fixture
def fetched(tmp_path):
    return Fetch(tmp_path)


def mutate_json(path, change):
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    write_json(path, value)


def test_quality_pilot_uses_complete_six_job_manifest_and_existing_statistics(fetched):
    result = guard.analyze_manifest_run(fetched.manifest_path, fetched.root, n_resamples=2)
    assert result["phase"] == "pilot"
    assert result["upstream_rows"] + result["operation_rows"] == 216
    assert result["holms_family_size"] == 6
    assert result["manifest_binding"]["all_manifest_jobs_validated"] is True
    assert len(result["manifest_binding"]["validated_jobs"]) == 6
    assert result["structured_contrast_scope"]["observed_contrasts"] == 8


def test_complete_confirmatory_includes_all_42_shards_and_5360_rows(tmp_path):
    fetched = Fetch(tmp_path, "complete-confirmatory")
    result = guard.analyze_manifest_run(fetched.manifest_path, fetched.root, n_resamples=2)
    assert result["phase"] == "confirmatory"
    assert len(result["manifest_binding"]["validated_jobs"]) == 42
    assert result["upstream_rows"] + result["operation_rows"] == 5360
    assert result["holms_family_size"] == 6


def test_old_provisional_30_shard_matrix_is_not_the_final_formal_plan():
    manifest = make_manifest("complete-confirmatory", paired_chunk=32)
    assert len(manifest["jobs"]) == 30
    assert sum(job["expected_upstream_rows"] + job["expected_operation_rows"]
               for job in manifest["jobs"]) == 5360
    with pytest.raises(guard.ValidationError, match="full expected shard matrix"):
        guard.validate_manifest(manifest)


def test_flex_confirmatory_includes_all_82_shards_and_same_5360_rows(tmp_path):
    fetched = Fetch(tmp_path, "flex-confirmatory")
    result = guard.analyze_manifest_run(fetched.manifest_path, fetched.root, n_resamples=2)
    assert result["phase"] == "confirmatory"
    assert len(result["manifest_binding"]["validated_jobs"]) == 82
    assert result["upstream_rows"] == 656
    assert result["operation_rows"] == 4704
    assert result["holms_family_size"] == 6
    assert result["structured_contrast_scope"]["observed_contrasts"] == 8


@pytest.mark.parametrize("old,new", [("complete-confirmatory", "flex-confirmatory"),
                                     ("flex-confirmatory", "complete-confirmatory")])
def test_resource_plan_cannot_relabel_other_shard_matrix(old, new):
    manifest = make_manifest(old)
    manifest["plan"] = new
    with pytest.raises(guard.ValidationError, match="full expected shard matrix"):
        guard.validate_manifest(manifest)


def test_flex_missing_or_mixed_historical_shards_are_rejected():
    manifest = make_manifest("flex-confirmatory")
    manifest["jobs"].pop()
    with pytest.raises(guard.ValidationError, match="full expected shard matrix"):
        guard.validate_manifest(manifest)
    manifest = make_manifest("flex-confirmatory")
    manifest["jobs"][0] = make_manifest("complete-confirmatory")["jobs"][0]
    with pytest.raises(guard.ValidationError):
        guard.validate_manifest(manifest)


@pytest.mark.parametrize("field,value", [
    ("torch_num_threads", 4), ("torch_num_threads", True),
    ("cuda_device_count", 2), ("hardware_bf16", False),
    ("bf16_kernel_check", "FAIL"), ("cpu_architecture", "aarch64"),
    ("gpu_compute_capability", [7, 0]), ("gpu_compute_capability", [True, 0]),
    ("gpu_total_memory_bytes", 8 * 1024 ** 3), ("runtime_profile", "h200"),
    ("thread_environment", {}), ("gpu", ""),
])
def test_flex_runtime_must_match_compatible_two_cpu_profile(field, value):
    environment = dict(runtime_profile="bf16-flex-x86_64", torch_num_threads=2,
        cpu_architecture="x86_64", cuda_device_count=1, hardware_bf16=True,
        bf16_kernel_check="PASS", gpu_compute_capability=[8, 0],
        gpu_total_memory_bytes=40 * 1024 ** 3, gpu="NVIDIA A100",
        thread_environment={name: "2" for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
    guard._runtime_provenance(environment, "flex-confirmatory")
    environment[field] = value
    with pytest.raises(guard.ValidationError):
        guard._runtime_provenance(environment, "flex-confirmatory")


def test_current_frozen_r2_manifest_schema_is_supported():
    path = Path(__file__).resolve().parents[2] / "runs/run-20260923-quality-pilot-r2/manifest.json"
    if not path.is_file():
        pytest.skip("immutable r2 archive is not part of an isolated source bundle")
    guard.validate_manifest(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("change", [
    lambda m: m["jobs"].pop(),
    lambda m: m["jobs"].__setitem__(1, deepcopy(m["jobs"][0])),
    lambda m: m["jobs"][0].update(doc_offset=200),
    lambda m: m["jobs"][0].update(n_docs=8),
    lambda m: m["jobs"][0].update(phase="confirmatory"),
    lambda m: m["jobs"][0]["effective_config"].update(doc_offset=200),
    lambda m: m["jobs"][0].update(expected_upstream_rows=True),
    lambda m: m.update(code_sha256="0" * 64),
    lambda m: m["source_files"][0].update(sha256="0" * 64),
    lambda m: m.update(suites=["paired", "multihop"]),
])
def test_rejects_incomplete_duplicate_mixed_pilot_or_bad_digest_manifest(fetched, change):
    change(fetched.manifest)
    fetched.sync_manifest()
    with pytest.raises(guard.ValidationError):
        fetched.load()


@pytest.mark.parametrize("change", [
    lambda m: m["jobs"].pop(),
    lambda m: m.update(jobs=[j for j in m["jobs"] if j["suite"] != "structured"]),
    lambda m: m.update(jobs=[j for j in m["jobs"] if j["model_tag"] != "llama"]),
    lambda m: m.update(plan="main-confirmatory"),
])
def test_partial_formal_manifest_cannot_be_declared_complete(change):
    manifest = make_manifest("complete-confirmatory")
    change(manifest)
    with pytest.raises(guard.ValidationError):
        guard.validate_manifest(manifest)


@pytest.mark.parametrize("field,value", [
    ("results_dir", "../../outside"), ("results_dir", "C:/outside"),
    ("results_dir", "/remote/supplements/other/results/qwen/paired/offset-000204"),
    ("logs_dir", "/remote/../outside"), ("checkpoints_dir", "\\\\server\\share"),
    ("model_tag", "../qwen"), ("suite", "paired/../../outside"),
    ("config_path", "experiments/configs/../outside.json"),
])
def test_manifest_paths_cannot_select_outside_files(fetched, field, value):
    fetched.manifest["jobs"][0][field] = value
    fetched.sync_manifest()
    with pytest.raises(guard.ValidationError):
        fetched.load()


def test_fetched_manifest_must_match_supplied_bytes(fetched):
    with (fetched.root / "manifest.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(guard.ValidationError, match="manifest.*match"):
        fetched.load()


@pytest.mark.parametrize("field,value", [
    ("state", "FAILED"), ("exit_code", 1), ("exit_code", False),
    ("run_id", "run-other-pilot"), ("shard_id", "qwen-paired-000200"),
    ("code_sha256", "0" * 64), ("plan", "main-confirmatory"),
    ("actual_upstream_rows", 3), ("pbs_job_id", "different.server"),
])
def test_failed_or_mismatched_job_provenance_is_rejected(fetched, field, value):
    _, logs = fetched.paths()
    mutate_json(logs / "job-state.json", lambda state: state.update({field: value}))
    with pytest.raises(guard.ValidationError):
        fetched.load()


@pytest.mark.parametrize("change", [
    lambda e: e.update(code_sha256="0" * 64),
    lambda e: e["shard"].update(doc_offset=200),
    lambda e: e["effective_config"].update(seed=3),
    lambda e: e.update(model_snapshot="/models/other"),
    lambda e: e["config"].update(sha256="0" * 64),
    lambda e: e["corpus"].update(sha256="0" * 64),
])
def test_environment_must_bind_exact_job_config_model_corpus(fetched, change):
    _, logs = fetched.paths()
    mutate_json(logs / "input-environment.json", change)
    with pytest.raises(guard.ValidationError):
        fetched.load()


@pytest.mark.parametrize("filename", ["records.jsonl", "completion.json"])
def test_output_checksum_detects_changed_artifact(fetched, filename):
    result, _ = fetched.paths()
    with (result / filename).open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(guard.ValidationError, match="checksum"):
        fetched.load()


@pytest.mark.parametrize("change", [
    lambda c: c.pop("effective_config"),
    lambda c: c["effective_config"].update(max_new_tokens=192),
    lambda c: c.update(model="wrong"), lambda c: c.update(suite="multihop"),
    lambda c: c.update(phase="confirmatory"), lambda c: c.update(expected_upstream_rows=3),
    lambda c: c.update(state="FAILED"),
])
def test_completion_must_match_manifest_even_with_refreshed_checksums(fetched, change):
    result, _ = fetched.paths()
    mutate_json(result / "completion.json", change)
    fetched.refresh_checksums()
    with pytest.raises(guard.ValidationError):
        fetched.load()


@pytest.mark.parametrize("change", [
    lambda rows: rows.pop(0),
    lambda rows: rows.append(deepcopy(rows[0])),
    lambda rows: rows[0].update(doc_id=200),
    lambda rows: rows[0].update(model="different"),
    lambda rows: rows[0].update(phase="confirmatory"),
    lambda rows: rows[1].update(op="translate"),
    lambda rows: rows[1].pop("generated"),
    lambda rows: rows[1].update(carried_forward=True),
    lambda rows: rows[0].update(retain_wrong=[{"log10_p": -1, "n": 3}]),
    lambda rows: rows[0].update(experiment_seed=3),
    lambda rows: rows[0].update(context_width=3),
    lambda rows: rows[0].update(wrong_keys=[100, 101]),
    lambda rows: rows[0].update(sampling_seed=4),
    lambda rows: rows[1].update(sampling_seed=4),
    lambda rows: rows[1].update(fresh_key=4),
    lambda rows: [row.update(key1=1) for row in rows],
    lambda rows: rows[0].update(tokens=[1] * 193),
])
def test_exact_record_keys_and_generation_markers_are_required(fetched, change):
    result, _ = fetched.paths()
    rows = [json.loads(line) for line in (result / "records.jsonl").read_text().splitlines()]
    change(rows)
    (result / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    fetched.refresh_checksums()
    with pytest.raises(guard.ValidationError):
        fetched.load()


@pytest.mark.parametrize("relative", ["results/qwen/paired/offset-000200", "results/other/paired/offset-000204"])
def test_extra_result_shards_are_rejected_even_when_empty(fetched, relative):
    (fetched.root / relative).mkdir(parents=True)
    with pytest.raises(guard.ValidationError, match="unexpected result shard"):
        fetched.load()


def test_harmless_extra_logs_are_allowed(fetched):
    write_json(fetched.root / "logs/monitoring/status.json", {"state": "finished"})
    (fetched.root / "pbs.log").write_text("diagnostic only", encoding="utf-8")
    assert len(fetched.load()[0]) == 216


@pytest.mark.parametrize("where", ["results", "logs"])
def test_missing_shard_artifacts_rejected(fetched, where):
    result, logs = fetched.paths()
    missing = result / "records.jsonl" if where == "results" else logs / "input-environment.json"
    missing.unlink()
    with pytest.raises(guard.ValidationError):
        fetched.load()


def test_result_symlink_cannot_escape_root(fetched, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = fetched.root / "results/linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("local account cannot create symbolic links")
    with pytest.raises(guard.ValidationError, match="link"):
        fetched.load()


def test_cli_creates_only_new_output_and_rejects_overwrite(fetched, tmp_path):
    output = tmp_path / "analysis.json"
    argv = ["--manifest", str(fetched.manifest_path), "--artifact-root", str(fetched.root),
            "--output", str(output), "--bootstrap", "2"]
    assert guard.main(argv) == 0
    before = output.read_bytes()
    with pytest.raises(SystemExit) as exc:
        guard.main(argv)
    assert exc.value.code == 2
    assert output.read_bytes() == before


def test_failure_never_writes_analysis(fetched, tmp_path):
    output = tmp_path / "analysis.json"
    fetched.manifest["jobs"].pop()
    fetched.sync_manifest()
    with pytest.raises(SystemExit):
        guard.main(["--manifest", str(fetched.manifest_path), "--artifact-root", str(fetched.root),
                    "--output", str(output), "--bootstrap", "2"])
    assert not output.exists()
