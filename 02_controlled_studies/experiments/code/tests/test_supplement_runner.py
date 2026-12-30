import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import run_supplement as runner


class CharacterTokenizer:
    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens)


class FakeEngine:
    """Test fixture only; never produces a real-run completion artifact."""
    def __init__(self, text="x"):
        self.text = text
        self.calls = []

    def generate(self, prompt, key, seed, limit, width):
        self.calls.append((prompt, key, seed))
        return {"text": self.text, "tokens": [ord(x) for x in self.text],
                "prompt_tail": [4, 5, 6, 7][-width:]}

    def measure(self, output, key, wrong_keys, width):
        det = {"log10_p": -0.1, "n": len(output["tokens"])}
        return det, [det.copy() for _ in wrong_keys], None, []


class TestRunner(unittest.TestCase):
    def config(self, suite):
        return {"schema_version": 1, "suite": suite, "phase": "pilot", "seed": 7,
                "doc_offset": 0, "n_docs": 2, "doc_tokens": 64, "max_new_tokens": 64,
                "context_width": 4, "wrong_keys": 2}

    def test_configs_valid_and_pilot_disjoint(self):
        configs = CODE.parent / "configs"
        for suite in runner.SUITE_OPS:
            pilot = json.loads((configs / f"{suite}-pilot.json").read_text())
            full = json.loads((configs / f"{suite}-confirmatory.json").read_text())
            runner.validate_config(pilot)
            runner.validate_config(full)
            self.assertGreaterEqual(pilot["doc_offset"], full["doc_offset"] + full["n_docs"])

    def test_strict_schema_types_and_duplicates(self):
        facts = runner.task_facts(0, 0)
        good = json.dumps({"facts": facts, "narrative": "test report"})
        self.assertTrue(runner.fidelity(good, facts)["task_exact"])
        self.assertIsNone(runner.parse_report("```json\n" + good + "\n```"))
        self.assertIsNone(runner.parse_report(good.replace('"year":', '"extra": 1, "year":')))
        self.assertIsNone(runner.parse_report(good.replace('"facts":', '"facts": {}, "facts":')))
        bad = {"facts": {**facts, "year": True}, "narrative": "test"}
        self.assertFalse(runner.fidelity(json.dumps(bad), facts)["parse_ok"])
        bad["facts"]["year"] = str(facts["year"])
        self.assertFalse(runner.fidelity(json.dumps(bad), facts)["task_exact"])

    def test_quality_amendment_preserves_strict_output_scoring(self):
        facts = runner.task_facts(0, 0)
        good = json.dumps({"facts": facts, "narrative": " ".join(["word"] * 75)})
        self.assertTrue(runner.fidelity(good, facts)["length_ok"])
        self.assertFalse(runner.fidelity(good[:-1], facts)["parse_ok"])
        self.assertFalse(runner.fidelity(good[:-1], facts)["length_ok"])
        self.assertIn("last character must be }", runner.REPORT_SPEC)
        self.assertIn("60-90 words", runner.REPORT_SPEC)
        self.assertEqual(runner.operation_prompt("structured", "task_resample", "bad JSON"),
                         "No valid input facts are available. Return exactly {} and nothing else.")
        for suite in ("paired", "multihop"):
            for phase in ("pilot", "confirmatory"):
                config = json.loads((CODE.parent / "configs" / f"{suite}-{phase}.json").read_text())
                self.assertEqual(config["doc_tokens"], 192)
                self.assertEqual(config["max_new_tokens"], 384)

    def test_task_only_sees_canonical_facts_not_style(self):
        facts = runner.task_facts(1, 2)
        a = json.dumps({"facts": facts, "narrative": "Hidden style alpha"})
        b = json.dumps({"narrative": "Hidden style beta", "facts": dict(reversed(list(facts.items())))}, indent=3)
        pa = runner.operation_prompt("structured", "task_resample", a)
        self.assertEqual(pa, runner.operation_prompt("structured", "task_resample", b))
        self.assertNotIn("Hidden", pa)
        self.assertNotIn(facts["organizer"], runner.operation_prompt("structured", "task_resample", "bad JSON"))

    def test_three_hops_generated_even_after_exact_or_empty(self):
        for text in ("x", ""):
            rows, engine = [], FakeEngine(text)
            cfg = self.config("multihop")
            count = runner.run_cohort(engine, cfg, "fixture", ["one source", "two source"], rows.append)
            self.assertEqual(count, 24)
            self.assertEqual(len(engine.calls), 26)
            operations = [r for r in rows if r["kind"] == "operation"]
            self.assertTrue(all(r["generated"] and not r["carried_forward"] for r in operations))
            self.assertTrue(all(r["old_policy_would_already_stop"] for r in operations if r["hop"] > 1))
            keys = [r["fresh_key"] for r in operations if r["arm"] == "race"]
            self.assertEqual(len(keys), len(set(keys)))

    def test_pairing_and_no_invalid_upstream_filter(self):
        rows, engine = [], FakeEngine("invalid")
        count = runner.run_cohort(engine, self.config("structured"), "fixture", [], rows.append)
        self.assertEqual(count, 12)
        operations = [r for r in rows if r["kind"] == "operation"]
        self.assertTrue(all(not r["upstream_task_valid"] for r in operations))
        for doc in (0, 1):
            subset = [r for r in operations if r["doc_id"] == doc]
            self.assertEqual(len({r["key1"] for r in subset}), 1)
            self.assertEqual({r["arm"] for r in subset}, {"plain", "race"})

    def test_narrative_uses_interior_generated_tokens(self):
        facts = runner.task_facts(1, 1)
        text = json.dumps({"facts": facts, "narrative": 'This is an escaped "word" and a long sentence.'})
        tokens = [ord(c) for c in text]
        span = runner.narrative_span_tokens(CharacterTokenizer(), tokens, text, 4)
        self.assertIsNotNone(span)
        decoded = CharacterTokenizer().decode(span[0])
        self.assertTrue(decoded.startswith(" is an escaped"))
        self.assertNotIn("facts", decoded)
        self.assertEqual(CharacterTokenizer().decode(span[1]), "This")

    def test_seed_domains(self):
        vals = [runner.stable_seed(7, *parts) for parts in [("task", 0), ("upstream-key", 0),
                                                         ("fresh-key", 0), ("fresh-key", 1)]]
        self.assertEqual(len(set(vals)), 4)
        self.assertEqual(vals[0], runner.stable_seed(7, "task", 0))

    def test_fast_detector_exactly_matches_original(self):
        from tcwm.watermark import Gumbel, detect_gumbel
        for width in (1, 4, 8):
            for key in (1, 123456789, 2**62 + 1):
                for tokens in ([], [0], [0, 149999, 7, 150], [1, 2] * 12):
                    wm = Gumbel(150000, key=key, context_width=width)
                    slow = detect_gumbel(tokens, [4, 7, 3, 6], wm)
                    fast = runner.detect_race_fast(tokens, [4, 7, 3, 6], key, width)
                    self.assertEqual(slow, fast)

    def tiny_engine(self, invalid=False):
        import torch
        class ToyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.config = SimpleNamespace(max_position_embeddings=128)
            def forward(self, input_ids, **kwargs):
                # The last, enormous column is deliberately outside valid vocab.
                vals = [float("nan") if invalid else 0.0, 2.0, -100.0, 10000.0]
                return SimpleNamespace(logits=torch.tensor([[vals]]), past_key_values=None)
        class ToyTokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": [0, 1]}
            def decode(self, tokens, **kwargs):
                return " ".join(map(str, tokens))
        engine = runner.ModelEngine.__new__(runner.ModelEngine)
        engine.model, engine.tok = ToyModel(), ToyTokenizer()
        engine.device, engine.vocab, engine.stops = torch.device("cpu"), 3, {2}
        engine.chat_prompt = lambda tok, text: text
        return engine

    def test_generation_plain_and_race_share_valid_vocab(self):
        engine = self.tiny_engine()
        for key in (None, 123):
            a = engine.generate("test", key, 17, 5, 4)
            b = engine.generate("test", key, 17, 5, 4)
            self.assertEqual(a, b)
            self.assertEqual(len(a["tokens"]), 5)
            self.assertTrue(all(t < 3 for t in a["tokens"]))
            self.assertEqual(a["sampling_seed"], 17)

    def test_generation_rejects_nonfinite_logits(self):
        with self.assertRaises(FloatingPointError):
            self.tiny_engine(invalid=True).generate("test", None, 0, 5, 4)

    def test_generation_rejects_context_overflow(self):
        with self.assertRaisesRegex(RuntimeError, "context"):
            self.tiny_engine().generate("test", None, 0, 128, 4)


if __name__ == "__main__":
    unittest.main()
