# What Survives a Rewrite? Information Budgets for Inherited Watermarks

**Accepted at ICLR 2027**

Official code for the ICLR 2027 paper *What Survives a Rewrite? Information Budgets for Inherited Watermarks*.

Watermarked text often reaches a verifier after another language model has rewritten it, sometimes with a new watermark added. This repository measures what remains of the original watermark key after copying, paraphrasing, translation, summarisation and task-only regeneration, with and without a second watermark.

## Main result

On 64 factual reports per model, Qwen3-4B rewrites all four target facts correctly in 64/64 reports, while detection of the inherited key falls from 14/64 before the rewrite to 1/64 after it. Completing the task and preserving the watermark are separate outcomes.

## Repository layout

| Folder | Contents | Paper |
|---|---|---|
| `01_fixed_key_operation_study` | Watermarks, detectors, the operation study, and its tables and figures | Sections 6.2 and 6.5, Appendices B, C, D, F and G |
| `02_controlled_studies` | Paired, three-hop and factual-report studies, with the protocol and statistics | Sections 6.3 and 6.4, Appendix H, Tables 1, 2 and 11–15 |
| `03_discussion_scripts` | Key identification (E1, E1b, F1, F2, F4), equivalence tests (E2, F3) and the edit-floor table (E3) | Section 6.6, Appendices J, K and L, Tables 6 and 16–20 |

Main files:

- `01_fixed_key_operation_study/tcwm/watermark.py`: the exponential-race and green-list watermarks and their detectors
- `01_fixed_key_operation_study/tcwm/retention.py`: the operation study
- `02_controlled_studies/experiments/PROTOCOL.md`: the protocol written before the confirmatory runs
- `02_controlled_studies/experiments/code/run_supplement.py`: generation and detection for the controlled studies
- `02_controlled_studies/experiments/code/analyze_supplement.py`: document-level statistics

## Setup

```bash
pip install -r requirements.txt
```

The language-model runs need a CUDA GPU and local copies of the models. The controlled studies use Qwen3-4B and Llama-3.2-3B-Instruct. The operation study also uses Qwen3-1.7B, with Phi-4-mini as a supplement.

## Tests

The tests run on a CPU:

```bash
cd 01_fixed_key_operation_study && python -m pytest -q tests
cd ../02_controlled_studies && python -m pytest -q experiments/code/tests
```

## Running the studies

`--sources` is a Parquet file of WikiText-103 passages.

```bash
# Operation study
cd 01_fixed_key_operation_study
python -m tcwm.retention --model /path/to/Qwen3-4B --model-name qwen3-4b \
  --sources /path/to/wikitext.parquet --out results/retention_qwen3-4b.jsonl
python -m tcwm.analysis --results results --outdir figs

# Controlled studies: use paired-, multihop- or structured-confirmatory.json
cd ../02_controlled_studies/experiments/code
python run_supplement.py --config ../configs/paired-confirmatory.json \
  --model /path/to/Qwen3-4B --model-name Qwen3-4B \
  --sources /path/to/wikitext.parquet --results-dir /path/to/results
python analyze_supplement.py /path/to/results --output analysis.json
```

Replace `/path/to/scratch` in `03_discussion_scripts` with your own location.

For the edit floor in Table 6, use `03_discussion_scripts/e3_table6.py`. It uses each model's own vocabulary size, while the older `tcwm/appendix_offline.py` defaults to 151,936 for every model.

## Not included

- Code for the finite-alphabet experiments (Section 6.1) and the finite construction in Appendix D
- Scripts for cluster scheduling
- Model weights and generated text

## Citation

If you use this code, please cite:

> *What Survives a Rewrite? Information Budgets for Inherited Watermarks.* International Conference on Learning Representations (ICLR), 2027.
