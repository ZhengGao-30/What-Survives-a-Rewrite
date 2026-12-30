"""Analyze every shard of one fetched, immutable supplementary run locally.

Usage: python analyze_manifest_run.py --manifest RUN/manifest.json \
    --artifact-root FETCHED_RUN --output NEW_ANALYSIS.json

The fetched root must contain the exact manifest bytes, results/<model>/<suite>/
offset-NNNNNN/{records.jsonl,completion.json}, and matching logs containing
job-state.json and input-environment.json. No remote paths are opened. Historical
main-confirmatory plans omit the structured suite and cannot pass this full-design
gate. Statistics are delegated to analyze_supplement without changing its API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Sequence

from analyze_supplement import (
    ARMS, CONFIRMATORY_DOCUMENTS, SUITE_OPS, ValidationError, analyze_records,
    load_completed_runs, validate_records,
)
from run_supplement import stable_seed, validate_config


MODELS = {"qwen": "Qwen3-4B", "llama": "Llama-3.2-3B-Instruct"}


def _require(condition, message):
    if not condition:
        raise ValidationError(message)


def _same(left, right):
    # JSON booleans must not compare equal to integer counts or schema versions.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False)


def _integer(value, name, minimum=0):
    _require(type(value) is int and value >= minimum, f"{name}: invalid integer")


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
             "invalid SHA-256 digest")


def _json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, f"{path}: duplicate JSON key {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValidationError(f"{path}: non-finite JSON value {value}")

    try:
        result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                            parse_constant=invalid)
    except (OSError, ValueError) as exc:
        raise ValidationError(f"cannot read {path}: {exc}") from exc
    _require(isinstance(result, dict), f"{path}: expected JSON object")
    return result


def _posix(value, *, absolute):
    _require(isinstance(value, str) and bool(value) and "\\" not in value
             and ":" not in value and "\0" not in value, "unsafe manifest path")
    path = PurePosixPath(value)
    _require(path.is_absolute() == absolute and str(path) == value
             and ".." not in path.parts and path.anchor != "//",
             f"unsafe manifest path: {value}")
    return path


def _local(root, relative):
    """Resolve only constructed relative paths, rejecting links and junctions."""
    path = root
    for part in _posix(relative, absolute=False).parts:
        path = path / part
        _require(not path.is_symlink() and not getattr(path, "is_junction", lambda: False)(),
                 f"artifact path must not follow a link: {path}")
    _require(path.resolve().is_relative_to(root), f"artifact path escapes root: {path}")
    return path


def _fingerprint(value, expected_path, *, local=None):
    _require(isinstance(value, dict), "missing file fingerprint")
    _require(value.get("path") == expected_path, "fingerprint path mismatch")
    _integer(value.get("size"), "fingerprint size")
    _sha(value.get("sha256"))
    if local is not None:
        _require(local.is_file(), f"missing artifact: {local}")
        digest = hashlib.sha256()
        with local.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        _require(local.stat().st_size == value["size"] and digest.hexdigest() == value["sha256"],
                 f"artifact checksum mismatch: {local}")


def validate_manifest(manifest):
    """Check the frozen inventory and the entire prespecified job matrix."""
    _require(type(manifest.get("schema_version")) is int and manifest["schema_version"] == 1
             and manifest.get("kind") == "single-suite-pbs-shards", "unsupported manifest schema")
    run_id = manifest.get("run_id")
    _require(isinstance(run_id, str) and re.fullmatch(r"run-[a-z0-9][a-z0-9-]{0,63}", run_id),
             "unsafe run id")
    remote = _posix(manifest.get("remote_root"), absolute=True)
    _require(remote.name == run_id, "remote root/run id mismatch")
    plan = manifest.get("plan")
    _require(plan in {"quality-pilot", "complete-confirmatory", "flex-confirmatory"},
             "full-design analysis requires quality-pilot, complete-confirmatory or flex-confirmatory; "
             "main-confirmatory omits structured")
    phase = "pilot" if plan == "quality-pilot" else "confirmatory"
    expected = set()
    for model in MODELS:
        for suite, total in CONFIRMATORY_DOCUMENTS.items():
            first, total, chunk = (204, 4, 4) if phase == "pilot" else (
                0, total, 8 if plan == "flex-confirmatory" else 16)
            expected.update((model, suite, offset, min(chunk, first + total - offset))
                            for offset in range(first, first + total, chunk))
    _require(_same(sorted(manifest.get("models", [])), sorted(MODELS))
             and _same(sorted(manifest.get("suites", [])), sorted(SUITE_OPS)),
             "manifest must declare both models and all three suites")
    source_files = manifest.get("source_files")
    _require(isinstance(source_files, list) and bool(source_files), "missing source inventory")
    sources = {}
    for entry in source_files:
        _require(isinstance(entry, dict), "invalid source inventory entry")
        path = str(_posix(entry.get("path"), absolute=False))
        _require(path not in sources, "duplicate source inventory path")
        _fingerprint(entry, path)
        sources[path] = entry
    _integer(manifest.get("source_bytes"), "source_bytes")
    _require(manifest["source_bytes"] == sum(e["size"] for e in source_files),
             "source inventory byte count mismatch")
    _sha(manifest.get("code_sha256"))
    digest = hashlib.sha256(json.dumps(source_files, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()
    _require(digest == manifest["code_sha256"], "source inventory digest mismatch")
    jobs = manifest.get("jobs")
    _require(isinstance(jobs, list) and len(jobs) == len(expected),
             "manifest does not contain the full expected shard matrix")
    seen = set()
    for job in jobs:
        _require(isinstance(job, dict), "invalid manifest job")
        model, suite = job.get("model_tag"), job.get("suite")
        _require(model in MODELS and suite in SUITE_OPS, "invalid manifest model/suite")
        _integer(job.get("doc_offset"), "doc_offset")
        _integer(job.get("n_docs"), "n_docs", 1)
        offset, count = job["doc_offset"], job["n_docs"]
        identity = (model, suite, offset, count)
        _require(identity in expected and identity not in seen,
                 f"unexpected, duplicate, or mixed-pilot shard: {identity}")
        seen.add(identity)
        _require(job.get("model_name") == MODELS[model] and job.get("phase") == phase,
                 "manifest job model/phase mismatch")
        _require(job.get("shard_id") == f"{model}-{suite}-{offset:06d}", "shard id mismatch")
        suffix = f"{model}/{suite}/offset-{offset:06d}"
        for kind in ("results", "logs", "checkpoints"):
            _require(job.get(f"{kind}_dir") == f"{remote}/{kind}/{suffix}",
                     f"unsafe or mismatched {kind} path")
        _require(job.get("cwd") == f"{remote}/source", "source cwd mismatch")
        _posix(job.get("model_path"), absolute=True)
        config_path = f"experiments/configs/{suite}-{phase}.json"
        _require(job.get("config_path") == config_path and config_path in sources,
                 "config missing from frozen source inventory")
        cfg = job.get("effective_config")
        _require(isinstance(cfg, dict), "missing effective_config")
        try:
            validate_config(cfg)
        except ValueError as exc:
            raise ValidationError(f"invalid effective_config: {exc}") from exc
        for key, value in {"schema_version": 1, "suite": suite, "phase": phase,
                           "doc_offset": offset, "n_docs": count}.items():
            _require(_same(cfg.get(key), value), f"effective_config {key} mismatch")
        for key in ("seed", "doc_tokens", "max_new_tokens", "context_width", "wrong_keys"):
            _integer(cfg.get(key), f"effective_config {key}", 0 if key == "seed" else 1)
        for kind, count in (("upstream", count), ("operation", count * len(SUITE_OPS[suite])
                                                 * len(ARMS) * (3 if suite == "multihop" else 1))):
            _require(_same(job.get(f"expected_{kind}_rows"), count), "manifest row count mismatch")
    _require(seen == expected, "missing manifest shards")
    return sources


def _runtime_provenance(environment, plan):
    if plan != "flex-confirmatory":
        return
    for key, value in {
        "runtime_profile": "bf16-flex-x86_64", "torch_num_threads": 2,
        "cpu_architecture": "x86_64", "cuda_device_count": 1,
        "hardware_bf16": True, "bf16_kernel_check": "PASS",
        "thread_environment": {name: "2" for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
    }.items():
        _require(_same(environment.get(key), value), f"flex runtime {key} mismatch")
    capability = environment.get("gpu_compute_capability")
    _require(isinstance(capability, list) and len(capability) == 2
             and all(type(v) is int and v >= 0 for v in capability)
             and capability[0] >= 8, "flex GPU compute capability mismatch")
    memory = environment.get("gpu_total_memory_bytes")
    _require(type(memory) is int and memory >= 16 * 1024 ** 3,
             "flex GPU memory insufficient")
    _require(isinstance(environment.get("gpu"), str) and bool(environment["gpu"]),
             "missing actual flex GPU model")


def _row_provenance(row, cfg):
    seed, suite, doc = cfg["seed"], cfg["suite"], row["doc_id"]
    expected = {"experiment_seed": seed, "context_width": cfg["context_width"],
                "key1": stable_seed(seed, suite, doc, "upstream-key"),
                "wrong_keys": [stable_seed(seed, suite, doc, "wrong-key", index)
                               for index in range(cfg["wrong_keys"])],
                "upstream_doc_id": doc}
    if row["kind"] == "upstream":
        expected["sampling_seed"] = stable_seed(seed, suite, doc, "upstream-rng")
        budget = cfg["doc_tokens"]
    else:
        op, arm, hop = row["op"], row["arm"], row["hop"]
        expected["sampling_seed"] = stable_seed(seed, suite, doc, op, arm, hop, "sampling")
        expected["fresh_key"] = stable_seed(seed, suite, doc, op, hop, "fresh-key") if arm == "race" else None
        budget = cfg["max_new_tokens"]
    for key, value in expected.items():
        _require(_same(row.get(key), value), f"record {key} differs from manifest effective_config")
    _require(len(row["tokens"]) <= budget, "record exceeds manifest token budget")
    _require(len(row["retain_wrong"]) == cfg["wrong_keys"],
             "wrong-key count differs from effective_config")
    if row.get("narrative_retain") is not None:
        _require(len(row["narrative_retain_wrong"]) == cfg["wrong_keys"],
                 "narrative wrong-key count differs from effective_config")


def _result_inventory(root, jobs):
    expected = {f"results/{j['model_tag']}/{j['suite']}/offset-{j['doc_offset']:06d}"
                for j in jobs}
    prefixes = {str(parent) for item in expected for parent in PurePosixPath(item).parents}
    for directory, dirs, files in os.walk(_local(root, "results"), followlinks=False):
        relative = Path(directory).relative_to(root).as_posix()
        _local(root, relative)
        _require(relative in expected or relative in prefixes, f"unexpected result shard: {relative}")
        for name in dirs + files:
            _local(root, f"{relative}/{name}")
        _require(not files or relative in expected, f"unexpected result artifacts: {relative}")


def load_manifest_run(manifest_path: Path, artifact_root: Path):
    """Return validated records and provenance without writing any file."""
    manifest_path, root = Path(manifest_path), Path(artifact_root).resolve()
    _require(root.is_dir(), "artifact root must be an existing local directory")
    manifest = _json(manifest_path)
    fetched_manifest = _local(root, "manifest.json")
    _require(fetched_manifest.is_file() and fetched_manifest.read_bytes() == manifest_path.read_bytes(),
             "fetched manifest must match the supplied manifest bytes exactly")
    sources = validate_manifest(manifest)
    _result_inventory(root, manifest["jobs"])
    records, validated = [], []
    corpus_fingerprints = set()
    for job in manifest["jobs"]:
        suffix = f"{job['model_tag']}/{job['suite']}/offset-{job['doc_offset']:06d}"
        result_dir = _local(root, f"results/{suffix}")
        state = _json(_local(root, f"logs/{suffix}/job-state.json"))
        environment = _json(_local(root, f"logs/{suffix}/input-environment.json"))
        for key, value in {"schema_version": 1, "state": "COMPLETED", "exit_code": 0,
                           "run_id": manifest["run_id"], "plan": manifest["plan"],
                           "code_sha256": manifest["code_sha256"],
                           **{k: job[k] for k in ("shard_id", "model_tag", "suite", "doc_offset", "n_docs")}}.items():
            _require(_same(state.get(key), value), f"{job['shard_id']}: job-state {key} mismatch")
        _require(type(environment.get("schema_version")) is int and environment["schema_version"] == 1,
                 "unsupported input-environment schema")
        for key, value in (("code_sha256", manifest["code_sha256"]), ("shard", job),
                           ("effective_config", job["effective_config"]), ("model_snapshot", job["model_path"])):
            _require(_same(environment.get(key), value), f"input-environment {key} mismatch")
        _runtime_provenance(environment, manifest["plan"])
        _require(isinstance(state.get("pbs_job_id"), str) and bool(state["pbs_job_id"])
                 and state["pbs_job_id"] == environment.get("pbs_job_id"), "PBS job provenance mismatch")
        config = environment.get("config")
        _fingerprint(config, f"{manifest['remote_root']}/source/{job['config_path']}")
        _require(all(_same(config[k], sources[job["config_path"]][k]) for k in ("sha256", "size")),
                 "config fingerprint differs from frozen inventory")
        argv = job.get("argv")
        _require(isinstance(argv, list) and argv.count("--sources") == 1
                 and argv.index("--sources") + 1 < len(argv), "missing manifest corpus argument")
        corpus_path = str(_posix(argv[argv.index("--sources") + 1], absolute=True))
        _fingerprint(environment.get("corpus"), corpus_path)
        corpus_fingerprints.add(json.dumps(environment["corpus"], sort_keys=True))
        completion_path = _local(root, f"results/{suffix}/completion.json")
        completion = _json(completion_path)
        checksums = state.get("output_checksums")
        _require(isinstance(checksums, dict), "missing output checksums")
        for key, filename in (("records", "records.jsonl"), ("completion", "completion.json")):
            _fingerprint(checksums.get(key), f"{job['results_dir']}/{filename}",
                         local=_local(root, f"results/{suffix}/{filename}"))
        for key, value in (("effective_config", job["effective_config"]), ("model", job["model_name"]),
                           ("suite", job["suite"]), ("phase", job["phase"]),
                           ("model_path", job["model_path"]), ("source_path", corpus_path)):
            _require(_same(completion.get(key), value), f"completion {key} mismatch")
        for kind in ("upstream", "operation"):
            for prefix in ("expected", "actual"):
                field = f"{prefix}_{kind}_rows"
                for label, metadata in (("completion", completion), ("job-state", state)):
                    _require(_same(metadata.get(field), job[f"expected_{kind}_rows"]),
                             f"{label} {field} mismatch")
        rows = load_completed_runs([result_dir])
        docs = range(job["doc_offset"], job["doc_offset"] + job["n_docs"])
        expected = {(doc, "upstream") for doc in docs}
        expected.update((doc, "operation", op, arm, hop) for doc in docs
                        for op in SUITE_OPS[job["suite"]] for arm in ARMS
                        for hop in range(1, 4 if job["suite"] == "multihop" else 2))
        for row in rows:
            identity = (row["doc_id"], row["kind"])
            if row["kind"] == "operation":
                identity += (row["op"], row["arm"], row["hop"])
                _require(row.get("generated") is True and row.get("carried_forward") is False,
                         "operation lacks actual-generation markers")
            _require(identity in expected, "duplicate or unexpected record key")
            expected.remove(identity)
            _row_provenance(row, job["effective_config"])
        _require(not expected, "missing exact shard record keys")
        records.extend(rows)
        validated.append({"shard_id": job["shard_id"], "results_dir": f"results/{suffix}",
                          "output_checksums": checksums,
                          "actual_gpu": environment.get("gpu"),
                          "runtime_profile": environment.get("runtime_profile")})
    _require(len(corpus_fingerprints) == 1, "corpus fingerprint differs between shards")
    validate_records(records)
    return records, {"run_id": manifest["run_id"], "plan": manifest["plan"],
                     "code_sha256": manifest["code_sha256"],
                     "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                     "all_manifest_jobs_validated": True, "validated_jobs": validated}


def analyze_manifest_run(manifest_path, artifact_root, **options):
    records, provenance = load_manifest_run(Path(manifest_path), Path(artifact_root))
    result = analyze_records(records, **options)
    result["manifest_binding"] = provenance
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output", "-o", required=True, type=Path, help="New file only; never overwritten")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args(argv)
    try:
        _require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
        result = analyze_manifest_run(args.manifest, args.artifact_root, alpha=args.alpha,
                                      n_resamples=args.bootstrap, seed=args.seed, confidence=args.confidence)
        content = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
    except (ValidationError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
