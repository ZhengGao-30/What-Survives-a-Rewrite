<div align="center">
  <h1>What Survives a Rewrite?</h1>
  <p><strong>Information Budgets for Inherited Watermarks</strong></p>
  <p>
    <img alt="Accepted at ICLR 2027" src="https://img.shields.io/badge/ICLR_2027-Accepted-8B6BD6?style=for-the-badge" />
    <img alt="Python and PyTorch" src="https://img.shields.io/badge/Python-PyTorch-35B7A7?style=for-the-badge" />
    <a href="#run-it"><img alt="Run it" src="https://img.shields.io/badge/Run_it-4C8BF5?style=for-the-badge" /></a>
  </p>
  <img src="assets/overview.png" alt="Watermarked text goes into a second model, which has its own key but never sees the first one. The output carries some of the old watermark and some of the new." width="100%" />
</div>

<br />

One model writes a watermarked text. A second model rewrites it, perhaps adding a watermark of its own. Can you still find the first one?

This is the code for our ICLR 2027 paper, *What Survives a Rewrite? Information Budgets for Inherited Watermarks*.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/facts-vs-key-dark.svg" />
  <img src="assets/facts-vs-key-light.svg" alt="Reports out of 64 with all four facts correct, and with the original watermark detected. Qwen3-4B: before 38 and 14, copied 61 and 11, rewritten 64 and 1, rebuilt from facts 27 and 0. Llama-3.2-3B: before 49 and 61, copied 51 and 61, rewritten 40 and 1, rebuilt from facts 35 and 2." width="820" />
</picture>

Qwen3-4B got all four facts right in all 64 rewrites, and the original watermark was found in just one of them. Getting the facts right tells you little about whether the watermark made it through.

Adding a second watermark barely mattered. Over 1,200 copies, paraphrases and summaries, the first key was detected 438 times without it and 437 times with it.

<sub>Chart: Table 1, no second watermark, detection at the 1% level. Pooled counts: Table 19.</sub>

## Run it

```bash
git clone https://github.com/ZhengGao-30/What-Survives-a-Rewrite.git
cd What-Survives-a-Rewrite
pip install -r requirements.txt
```

The tests run on a CPU:

```bash
(cd 01_fixed_key_operation_study && python -m pytest -q tests)
(cd 02_controlled_studies && python -m pytest -q experiments/code/tests)
```

For the experiments you need a CUDA GPU, local model copies and a Parquet file of WikiText-103 passages. The chart above comes from the `structured` study:

```bash
cd 02_controlled_studies/experiments/code
python run_supplement.py --config ../configs/structured-confirmatory.json \
  --model /path/to/Qwen3-4B --model-name Qwen3-4B \
  --sources /path/to/wikitext.parquet --results-dir /path/to/results
python analyze_supplement.py /path/to/results --output analysis.json
```

Use `paired-confirmatory.json` or `multihop-confirmatory.json` for the other two. The earlier operation study has its own runner:

```bash
cd 01_fixed_key_operation_study
python -m tcwm.retention --model /path/to/Qwen3-4B --model-name qwen3-4b \
  --sources /path/to/wikitext.parquet --out results/retention_qwen3-4b.jsonl
python -m tcwm.analysis --results results --outdir figs
```

## Code map

| Folder | What's in it | Paper |
|:--|:--|:--|
| `01_fixed_key_operation_study` | The watermarks, the detectors and seven ways to transform a text | Sec. 6.2, 6.5, App. B–D, F, G |
| `02_controlled_studies` | Paired, three-hop and factual-report experiments | Sec. 6.3, 6.4, App. H |
| `03_discussion_scripts` | Identifying the key, equivalence tests, edit floor | Sec. 6.6, App. J–L |

Start with `01_fixed_key_operation_study/tcwm/watermark.py` for the watermarks, or `02_controlled_studies/experiments/PROTOCOL.md` for how the controlled studies were set up.

<details>
<summary>Good to know</summary>

- For Table 6, use `03_discussion_scripts/e3_table6.py`. The older `tcwm/appendix_offline.py` assumes the Qwen vocabulary size for every model.
- Change `/path/to/scratch` in `03_discussion_scripts` to your own folder.
- The finite-alphabet experiments (Sec. 6.1) and the finite construction in App. D aren't here, nor are model weights or generated text.

</details>

## Citation

> *What Survives a Rewrite? Information Budgets for Inherited Watermarks.* ICLR 2027.
