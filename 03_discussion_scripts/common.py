"""Shared helpers for the 2026-11-09 rebuttal experiments.

Imports the frozen paper code from a COPY of
tcwm_supplements/run-20260924-confirmatory-flex-v1/source (placed at ../source).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "source"
sys.path.insert(0, str(SRC / "experiments" / "code"))
sys.path.insert(0, str(SRC / "kb" / "exp"))

S = "/path/to/scratch"
SAVED_RUN = f"{S}/tcwm_supplements/run-20260924-confirmatory-flex-v1"
QWEN = f"{S}/evalllm/hf/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
# Original snapshot; must be re-downloaded first (not present on 2026-11-09).
LLAMA = f"{S}/hf_cache/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
BGE = f"{S}/canary/hf/hub/models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
CORPUS = f"{S}/wt.parquet"
WIDTH = 4


def load_saved(model_tag: str, suite: str, docs: set[int]):
    """Saved upstream and operation records for the given documents."""
    up, ops = {}, {}
    for path in sorted(glob.glob(f"{SAVED_RUN}/results/{model_tag}/{suite}/offset-*/records.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["doc_id"] not in docs:
                    continue
                if r["kind"] == "upstream":
                    up[r["doc_id"]] = r
                else:
                    ops.setdefault(r["doc_id"], []).append(r)
    return up, ops


class Embedder:
    """bge-base-en-v1.5: CLS pooling + L2 normalisation (model card recipe), no instruction."""

    def __init__(self, path: str = BGE):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True).to(self.device).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), 32):
                batch = self.tok(texts[i:i + 32], padding=True, truncation=True, max_length=512,
                                 return_tensors="pt").to(self.device)
                h = self.model(**batch).last_hidden_state[:, 0].float()
                out.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
        return np.concatenate(out)


def write_jsonl(path: Path, rows):
    with path.open("x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
