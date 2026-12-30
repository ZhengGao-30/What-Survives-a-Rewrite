# Real-model supplement protocol (pre-results)

Date: 2026-09-23. Revision 2: quality amendment after the first disjoint pilot,
before any confirmatory generation. The first protocol remains in its immutable
run-20260923-pilot-r1 archive. Live execution state is recorded in STATUS.md.
Pilot results are implementation/quality evidence, not paper-used scientific results.

## Common design

Use the previously available Qwen3-4B and Llama-3.2-3B-Instruct snapshots, after
checking their actual paths on Katana. Sample units are documents, not tokens,
wrong keys, or repeated hops. All upstream attempts remain in the cohort; no
retry-until-valid generation or outcome-based replacement. Document-specific
keys and random seeds are reproducibly domain-separated; race/plain arms share
one upstream document. Full prompts, actual emitted tokens, text, seeds and
per-generation diagnostics are saved. Random-key results are pseudorandom-key
detector experiments, not empirical mutual information or information certificates.

128 wrong keys per output provide null diagnostics. These repeated keys are
clustered within documents. Full-output detector scores and detection at alpha
0.01 are distinct endpoints; null reference checks accompany true-key results.
All plain and race generations use the same valid vocabulary, base temperature
1 and untruncated ancestral/race sampling. Invalid logits stop a job instead of
silently sanitizing it. No input/output text truncation is applied to archives.
Upstream paired/multihop outputs have a 192-token generation budget. Downstream
outputs have a 384-token budget after the quality amendment below; EOS still stops
generation normally. Token-limit frequency and actual lengths are always reported.

## A. Paired race/plain comparison

Two models, 200 documents each, operations copy/paraphrase/summarize, one hop,
both arms: 2,800 model generations including upstream documents. Copy is an
explicit control. Report document-level race-minus-plain differences in retained
detector score, bootstrap mean-difference intervals, exact sign tests and
monotone Holm-adjusted p-values across the six prespecified model/operation cells.
All-tie cells remain in the family with p=1; no filtering by observed significance
or an 'informative' label. A nonsignificant difference is not equivalence.

With 200 untied pairs, the conservative first Holm threshold (0.05/6) needs 120
signs in one direction; 80% power corresponds approximately to sign probability
0.6262. Ties reduce the effective sample count. The realized untied count and
detectable effect must be reported rather than calling all null results powered.

## B. Same-cohort three-hop audit

Two models, 64 independent documents each, paraphrase and the original repeated
English-to-French prompt, both arms, exactly three actual generations for every
trajectory: 1,664 generations including upstream. No early stop for identical,
short or empty output; all downstream inputs are the actual preceding output.
Fresh race keys change at every hop. A repeated English-to-French instruction on
evolving French text is explicitly the old translation policy, not alternating
translation or a language-general robustness benchmark.

Record where the old stopping rule would first fire. Compare the fully generated
trajectory with an offline simulation of the old carry-forward policy on the same
starting documents. Bootstrap entire document trajectories. This audit isolates
the reported stopping policy; it does not identify a universal fixed-point law.
No rows from the old 20-document experiment are pooled into the new cohort.

## C. Controlled factual-record task

Two models, 64 documents each; four facts (organizer, city, year, attendees) are
generated in a key-independent task domain. An upstream watermarked LM produces
JSON with these fields plus a 60-90 word narrative. Compare copy, full-context
rewrite, and task-only regeneration, each race/plain: 896 generations including
upstream. JSON and narrative output budgets are 256 tokens.

Task-only regeneration receives only the parsed, canonically ordered fact fields,
not source narrative, field order or whitespace. Invalid source JSON produces a
fixed missing-input prompt, never a fallback to hidden target facts. It is an
implementable baseline, not exact sampling from the theoretical P(Y|T) optimizer.

Strict parsing checks exact field names/types and values. Report initial validity,
all-attempt output task success, and a labeled sensitivity subset selected only
by upstream task success. No output-success filtering. The primary task is field
preservation; neither this metric nor the narrative length check verifies all
claims made in prose. Do not call it unrestricted semantic equivalence.

Score whole outputs and an additional narrative-only diagnostic using interior
actual generated tokens (skip the first context-width tokens of the narrative).
JSON parsing/token-boundary failures make the latter unavailable, not zero; report
availability and do not silently discard failures from primary task rates.

For structured comparisons, also report alternative-minus-copy document-paired
mean-score and field-success differences for each model/arm, using all attempts.
The complete design has eight contrasts per endpoint. Their 95% document-bootstrap
intervals are pointwise descriptive intervals, not simultaneous coverage or
multiplicity-corrected significance decisions. Narrative-only available subsets
are diagnostic and do not replace these primary all-attempt comparisons.

## Pilot, limits and execution gates

Pilot: four documents per model per suite, using indices 200-203, disjoint from
all confirmatory indices. Pilot outputs are never pooled with confirmatory data.
Inspect text, parsing, null behavior, detector replay, generation speed and peak
memory; changes to protocol/code require a new frozen review. Confirmatory sample
sizes are not adaptively increased until a desired p-value is found.

The current independent-suite design is bounded by 5,360 confirmatory generations,
at most 1,842,176 generated tokens before EOS under revision 2. Each pilot round
has 216 generations; the first-round 192-token outputs remain archived separately.
No runtime promise is made before pilot measurement. Shard within the established
one-GPU/four-CPU/32-GB/sub-two-hour policy. Full-scale submission waits for measured
throughput; preserve failed and timed-out shards rather than presenting partial
cohorts as completed results.

`run_supplement.py` is intentionally a local GPU-job payload, not a remote launcher.
Current raw-data/model paths and filesystem space have been checked read-only.
The generic skill launcher is incompatible
with PBS, so no Slurm/direct fallback is allowed. A concrete launch command and
immutable source bundle require independent scientific and systems approval.

## Fixed quality amendment before confirmatory generation

The first Qwen pilot completed every intended generation, but 22 of 24 translation
outputs reached the 192-token cap, including every first translation. Ten structured
reports ended at a genuine model EOS without the final outer brace; strict JSON
scoring was correct. Only one of 28 structured outputs met the 60-90-word requirement.
The Llama pilot also commonly fell below the requested narrative length. These are
generation-quality checks, not a selection based on detector effects or p-values.

One predefined amendment increases paired/multihop downstream budgets to384 tokens
and clarifies the shared structured prompt: one complete single-line JSON object,
explicit outer-brace closure, aim75 words in four sentences, no invented activities,
venues or outcomes. Structured budget stays256; parser, task fields, strict success,
all-attempt denominators, absence of repair/retries, seeds and key domains stay fixed.
Invalid task-only input receives an unambiguous empty-object instruction, without
the otherwise contradictory request for a complete event report.

Evaluate exactly four new pilot documents per model/suite at indices204-207.
Do not pool either pilot round with confirmatory indices0-199 or0-63, or with each
other. Record both rounds' failures. Recheck actual text, length-cap rates, strict
validity, narrative length compliance, null behavior and throughput. Do not repeatedly
tune until detector significance or perfect generation quality is obtained; persistent
task/length failures remain outcomes, and any further change requires a new explicit
protocol decision. Final claims must reflect actual task fidelity and truncation.

_Sections on cluster scheduling and manuscript bookkeeping are omitted from this copy._
