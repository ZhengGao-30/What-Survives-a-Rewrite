"""Real-model supplements. Detector scores are not mutual-information estimates.

No network downloads, remote submission, or package installation is performed here.
Run only inside an allocated GPU job after independent code review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kb" / "exp"))

SUITE_OPS = {
    "paired": ["copy", "paraphrase", "summarize"],
    "multihop": ["paraphrase", "translate"],
    "structured": ["copy", "paraphrase", "task_resample"],
}
FIELDS = ("organizer", "city", "year", "attendees")
ARMS = ("race", "plain")


def stable_seed(seed: int, *parts: object) -> int:
    payload = json.dumps([seed, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big") >> 1


def task_facts(seed: int, doc_id: int) -> dict:
    """Task variables sampled in a domain separate from watermark keys."""
    import random
    rng = random.Random(stable_seed(seed, "task", doc_id))
    return {
        "organizer": rng.choice(["Alder Society", "Birch Institute", "Cedar Council", "Maple Trust"]),
        "city": rng.choice(["Adelaide", "Bristol", "Calgary", "Dunedin", "Leeds", "Perth"]),
        "year": rng.randrange(2001, 2026),
        "attendees": rng.randrange(31, 251),
    }


def _unique_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate JSON field")
        out[k] = v
    return out


def parse_report(text: str) -> dict | None:
    """Strict schema: no extraction from explanatory text or duplicate fields."""
    try:
        obj = json.loads(text, object_pairs_hook=_unique_object,
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or set(obj) != {"facts", "narrative"}:
        return None
    f = obj["facts"]
    if not isinstance(f, dict) or set(f) != set(FIELDS):
        return None
    if any(type(f[k]) is not str or not f[k] for k in FIELDS[:2]):
        return None
    if any(type(f[k]) is not int for k in FIELDS[2:]):
        return None
    if type(obj["narrative"]) is not str:
        return None
    return obj


def fidelity(text: str, target: dict) -> dict:
    report = parse_report(text)
    correct = 0 if report is None else sum(report["facts"][k] == target[k] for k in FIELDS)
    words = 0 if report is None else len(report["narrative"].split())
    return {"parse_ok": report is not None, "task_exact": correct == len(FIELDS),
            "correct_fields": correct, "total_fields": len(FIELDS),
            "narrative_words": words, "length_ok": 60 <= words <= 90}


REPORT_SPEC = (
    'Return one complete valid JSON object on a single line, with exactly two fields: '
    '"facts" and "narrative". '
    'The facts object must contain exactly organizer (string), city (string), year (integer), '
    'and attendees (integer). The narrative must contain 60-90 words; aim for 75 words in '
    'four complete sentences, consistent with the supplied facts. Do not invent activities, '
    'venues, outcomes, or other facts. Before ending, close the narrative string and the '
    'outer JSON object: the last character must be }. Do not stop after the narrative quote. '
    'Do not use Markdown fences or add commentary outside the JSON. '
)


def initial_prompt(suite: str, facts: dict | None, source: str | None) -> str:
    if suite == "structured":
        return REPORT_SPEC + "Facts: " + json.dumps(facts, sort_keys=True)
    from tcwm.tasks import _build_one
    return _build_one("story", 0, source).prompt


def operation_prompt(suite: str, op: str, text: str) -> str:
    if suite != "structured":
        from tcwm.tasks import _build_one
        return _build_one(op, 0, text).prompt
    if op == "copy":
        return "Reproduce the following JSON exactly. Output only the JSON.\n\n" + text
    if op == "paraphrase":
        return (REPORT_SPEC + "Preserve the input facts exactly and rewrite the narrative in "
                "different words.\n\nInput:\n" + text)
    if op == "task_resample":
        parsed = parse_report(text)
        # Never fall back to the hidden source task, original field order or free prose.
        if parsed is None:
            return "No valid input facts are available. Return exactly {} and nothing else."
        return REPORT_SPEC + "Facts: " + json.dumps(parsed["facts"], sort_keys=True)
    raise ValueError(op)


def narrative_span_tokens(tok, tokens: list[int], text: str, width: int):
    """Actual generated token span, excluding quotes and boundary contexts.

    No re-tokenization of decoded prose. Partial Unicode boundaries are conservatively
    excluded; no availability means a missing diagnostic, not a zero detector score.
    """
    if parse_report(text) is None:
        return None
    matches = list(re.finditer(r'"narrative"\s*:\s*"((?:[^"\\]|\\.)*)"', text))
    if len(matches) != 1:
        return None
    start, end = matches[0].span(1)
    prefixes = [tok.decode(tokens[:i], skip_special_tokens=True) for i in range(len(tokens) + 1)]
    eligible = [i for i in range(len(tokens))
                if text.startswith(prefixes[i]) and text.startswith(prefixes[i + 1])
                and len(prefixes[i]) >= start and len(prefixes[i + 1]) <= end
                and len(prefixes[i + 1]) > len(prefixes[i])]
    if not eligible or eligible != list(range(eligible[0], eligible[-1] + 1)):
        return None
    first, last = eligible[0] + width, eligible[-1] + 1
    if first >= last:
        return None
    return tokens[first:last], tokens[first - width:first]


def expected_count(suite: str, n_docs: int) -> int:
    return n_docs * len(SUITE_OPS[suite]) * len(ARMS) * (3 if suite == "multihop" else 1)


def detect_race_fast(tokens, prompt_tail, key: int, width: int):
    """Exact replay of the existing NumPy-PCG64 race detector without vocab arrays.

    Each float64 uniform consumes one PCG64 raw draw. Jump to the selected token
    rather than constructing up to 150k unused draws for every null-key test.
    Regression tests compare this implementation to the archived detector.
    """
    import numpy as np
    from tcwm.watermark import context_seed, gamma_log10_sf
    ctx, seen, total = list(prompt_tail), set(), 0.0
    for token in tokens:
        seed = context_seed(key, ctx, width)
        pair = (seed, int(token))
        if pair not in seen:
            seen.add(pair)
            rng = np.random.default_rng(seed)
            if type(rng.bit_generator) is not np.random.PCG64:
                raise RuntimeError("Fast replay requires default_rng PCG64; do not silently change nulls")
            rng.bit_generator.advance(int(token))
            total -= math.log1p(-float(rng.random()))
        ctx.append(int(token))
    n = len(seen)
    return {"n": n, "score": total, "z": (total - n) / math.sqrt(n) if n else 0.0,
            "log10_p": gamma_log10_sf(total, n), "n_raw": len(tokens)}


class ModelEngine:
    def __init__(self, model_path: str, dtype: str, require_gpu: bool):
        import torch
        from tcwm.runner import chat_prompt, load_model, model_vocab, stop_ids
        if require_gpu and not torch.cuda.is_available():
            raise RuntimeError("An allocated CUDA GPU is required; no CPU fallback")
        self.tok, self.model = load_model(model_path, dtype)
        self.vocab = model_vocab(self.model)
        self.stops = stop_ids(self.tok)
        self.chat_prompt = chat_prompt
        self.device = next(self.model.parameters()).device
        self.dtype = str(next(self.model.parameters()).dtype)
        self.torch_version = torch.__version__

    def generate(self, prompt: str, key: int | None, seed: int, limit: int, width: int):
        import numpy as np
        import torch
        from tcwm.watermark import Gumbel
        pids = self.tok(self.chat_prompt(self.tok, prompt), add_special_tokens=False)["input_ids"]
        max_context = getattr(self.model.config, "max_position_embeddings", 32768)
        if len(pids) + limit > max_context:
            raise RuntimeError("Prompt plus output budget exceeds model context")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        scheme = None if key is None else Gumbel(self.vocab, key=key, context_width=width)
        tokens, ctx = [], list(pids)
        with torch.inference_mode():
            out = self.model(input_ids=torch.tensor([pids], device=self.device), use_cache=True)
            for _ in range(limit):
                logits = out.logits[0, -1, :self.vocab].float()
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError("Nonfinite model logits; stopping, not sanitizing")
                if scheme is None:
                    token = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=rng).item())
                else:
                    u = scheme.uniforms(ctx)
                    # Numerical guard only at the machine-representable zero endpoint.
                    u = np.maximum(u, np.nextafter(0.0, 1.0))
                    g = torch.from_numpy(-np.log(-np.log(u))).to(self.device, torch.float32)
                    token = int(torch.argmax(torch.log_softmax(logits, -1) + g).item())
                tokens.append(token)
                ctx.append(token)
                if token in self.stops:
                    break
                out = self.model(input_ids=torch.tensor([[token]], device=self.device),
                                 past_key_values=out.past_key_values, use_cache=True)
        return {"text": self.tok.decode(tokens, skip_special_tokens=True), "tokens": tokens,
                "prompt": prompt, "sampling_seed": seed,
                "prompt_tail": pids[-width:], "n_prompt_tokens": len(pids),
                "hit_token_limit": len(tokens) == limit and tokens[-1] not in self.stops}

    def measure(self, output: dict, key: int, wrong_keys: list[int], width: int):
        def detect(tokens, ctx, k):
            ans = detect_race_fast(tokens, ctx, k, width)
            if not all(math.isfinite(float(v)) for v in ans.values()):
                raise FloatingPointError("Nonfinite detector output")
            return ans
        tokens, ctx = output["tokens"], output["prompt_tail"]
        det = detect(tokens, ctx, key)
        wrong = [detect(tokens, ctx, k) for k in wrong_keys]
        span = narrative_span_tokens(self.tok, tokens, output["text"], width)
        narrative = None if span is None else detect(*span, key)
        narrative_wrong = [] if span is None else [detect(*span, k) for k in wrong_keys]
        return det, wrong, narrative, narrative_wrong


def replay_fraction(old: dict, new: dict, key: int, width: int) -> float:
    from tcwm.watermark import context_seed
    ctx, seen = list(old["prompt_tail"]), set()
    for token in old["tokens"]:
        seen.add((context_seed(key, ctx, width), token))
        ctx.append(token)
    ctx, count = list(new["prompt_tail"]), 0
    for token in new["tokens"]:
        count += (context_seed(key, ctx, width), token) in seen
        ctx.append(token)
    return count / max(1, len(new["tokens"]))


def run_cohort(engine, cfg: dict, model_name: str, sources: list[str], emit):
    """All-attempt cohort; each multihop row is a fresh generate() call."""
    suite, seed, width = cfg["suite"], cfg["seed"], cfg["context_width"]
    count = 0
    hops = 3 if suite == "multihop" else 1
    for doc_id in range(cfg["doc_offset"], cfg["doc_offset"] + cfg["n_docs"]):
        facts = task_facts(seed, doc_id) if suite == "structured" else None
        key1 = stable_seed(seed, suite, doc_id, "upstream-key")
        wrong_keys = [stable_seed(seed, suite, doc_id, "wrong-key", j) for j in range(cfg["wrong_keys"])]
        if len(set([key1, *wrong_keys])) != 1 + len(wrong_keys):
            raise RuntimeError("Key collision")
        prompt = initial_prompt(suite, facts, None if facts else sources[doc_id])
        original = engine.generate(prompt, key1, stable_seed(seed, suite, doc_id, "upstream-rng"),
                                   cfg["doc_tokens"], width)
        det, wrong, narrative, narrative_wrong = engine.measure(original, key1, wrong_keys, width)
        base = {"schema_version": 1, "model": model_name, "suite": suite, "doc_id": doc_id,
                "upstream_doc_id": doc_id, "key1": key1, "wrong_keys": wrong_keys,
                "context_width": width, "phase": cfg["phase"], "experiment_seed": seed}
        up_fidelity = fidelity(original["text"], facts) if facts else None
        emit({**base, **original, "kind": "upstream", "retain": det, "retain_wrong": wrong,
              "narrative_retain": narrative, "narrative_retain_wrong": narrative_wrong,
              "target_facts": facts, "task_fidelity": up_fidelity})
        for op in SUITE_OPS[suite]:
            # Counterbalance arm order across documents. All randomness is arm-specific.
            arms = ARMS if doc_id % 2 == 0 else tuple(reversed(ARMS))
            for arm in arms:
                previous = original
                would_have_stopped = False
                for hop in range(1, hops + 1):
                    fresh = stable_seed(seed, suite, doc_id, op, hop, "fresh-key") if arm == "race" else None
                    if fresh in [key1, *wrong_keys]:
                        raise RuntimeError("Fresh key collided with an upstream/null key")
                    out = engine.generate(operation_prompt(suite, op, previous["text"]), fresh,
                                          stable_seed(seed, suite, doc_id, op, arm, hop, "sampling"),
                                          cfg["max_new_tokens"], width)
                    det, wrong, narrative, narrative_wrong = engine.measure(out, key1, wrong_keys, width)
                    injected = None if fresh is None else engine.measure(out, fresh, [], width)[0]
                    exact = out["tokens"] == previous["tokens"]
                    stop_now = exact or len(out["text"].strip()) < 40
                    emit({**base, **out, "kind": "operation", "op": op, "arm": arm, "hop": hop,
                          "fresh_key": fresh, "retain": det, "retain_wrong": wrong,
                          "narrative_retain": narrative, "narrative_retain_wrong": narrative_wrong,
                          "injected": injected, "generated": True, "carried_forward": False,
                          "exact_tokens_to_prev": exact, "old_policy_stop_now": stop_now,
                          "old_policy_would_already_stop": would_have_stopped,
                          "replay_doc0": replay_fraction(original, out, key1, width),
                          "replay_prev": replay_fraction(previous, out, key1, width),
                          "task_fidelity": fidelity(out["text"], facts) if facts else None,
                          "upstream_task_valid": bool(up_fidelity and up_fidelity["task_exact"])})
                    count += 1
                    would_have_stopped = would_have_stopped or stop_now
                    previous = out
        print(f"completed document {doc_id}: {count} operation outputs", flush=True)
    return count


def validate_config(cfg: dict):
    required = {"schema_version", "suite", "seed", "doc_offset", "n_docs", "doc_tokens",
                "max_new_tokens", "context_width", "wrong_keys", "phase"}
    if set(cfg) != required or cfg["schema_version"] != 1 or cfg["suite"] not in SUITE_OPS:
        raise ValueError("Invalid config schema")
    for key in required - {"suite", "phase"}:
        if type(cfg[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if cfg["phase"] not in {"pilot", "confirmatory"}:
        raise ValueError("phase must be pilot or confirmatory")
    if min(cfg["seed"], cfg["doc_offset"]) < 0 or not 1 <= cfg["n_docs"] <= 200:
        raise ValueError("Invalid seed, offset or cohort size")
    if not 32 <= cfg["doc_tokens"] <= 384 or not 32 <= cfg["max_new_tokens"] <= 384:
        raise ValueError("Token budget must lie in [32,384]")
    if not 1 <= cfg["context_width"] <= 8 or not 1 <= cfg["wrong_keys"] <= 256:
        raise ValueError("Invalid context width or null-key count")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True, help="Existing local model snapshot only")
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--sources", type=Path)
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    ap.add_argument("--results-dir", type=Path, default=os.environ.get("RESULTS_DIR"))
    ap.add_argument("--doc-offset", type=int, help="Shard start; part of saved effective config")
    ap.add_argument("--n-docs", type=int, help="Shard count; part of saved effective config")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("doc_offset", "n_docs"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    validate_config(cfg)
    if args.results_dir is None:
        raise ValueError("RESULTS_DIR or --results-dir is required")
    if not args.model.is_dir():
        raise FileNotFoundError("Model must be an existing local snapshot")
    if args.results_dir.exists() and any(args.results_dir.iterdir()):
        raise FileExistsError("Results directory must be new or empty; no overwrite or implicit resume")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    completion = {"schema_version": 1, "state": "RUNNING", "model": args.model_name,
                  "suite": cfg["suite"], "phase": cfg["phase"], "effective_config": cfg,
                  "expected_operation_rows": expected_count(cfg["suite"], cfg["n_docs"]),
                  "actual_operation_rows": 0, "expected_upstream_rows": cfg["n_docs"],
                  "actual_upstream_rows": 0, "model_path": str(args.model),
                  "source_path": str(args.sources) if args.sources else None}
    def save_status():
        # Atomic local file replacement; result directory belongs exclusively to this run.
        partial = args.results_dir / "completion.tmp"
        partial.write_text(json.dumps(completion, indent=2, allow_nan=False), encoding="utf-8")
        partial.replace(args.results_dir / "completion.json")
    save_status()
    started = time.monotonic()
    engine = None
    try:
        sources = []
        if cfg["suite"] != "structured":
            from tcwm.tasks import load_sources
            if args.sources is None or not args.sources.is_file():
                raise FileNotFoundError("An existing source corpus is required")
            sources = load_sources(str(args.sources), n=max(200, cfg["doc_offset"] + cfg["n_docs"]))
        engine = ModelEngine(str(args.model), args.dtype, require_gpu=True)
        completion.update({"torch_version": engine.torch_version, "dtype": engine.dtype,
                           "device": str(engine.device), "vocab_size": engine.vocab})
        from importlib.metadata import version
        completion["numpy_version"] = version("numpy")
        completion["transformers_version"] = version("transformers")
        with (args.results_dir / "records.jsonl").open("x", encoding="utf-8") as stream:
            def emit(row):
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                field = "actual_operation_rows" if row["kind"] == "operation" else "actual_upstream_rows"
                completion[field] += 1
            count = run_cohort(engine, cfg, args.model_name, sources, emit)
        if count != completion["expected_operation_rows"] or completion["actual_upstream_rows"] != cfg["n_docs"]:
            raise RuntimeError("Incomplete cohort")
        completion["state"] = "COMPLETED"
    except BaseException as exc:
        completion.update(state="FAILED", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        completion["elapsed_seconds"] = time.monotonic() - started
        if engine is not None:
            import torch
            if engine.device.type == "cuda":
                completion["peak_allocated_gpu_bytes"] = torch.cuda.max_memory_allocated(engine.device)
                completion["peak_reserved_gpu_bytes"] = torch.cuda.max_memory_reserved(engine.device)
        save_status()


if __name__ == "__main__":
    main()
