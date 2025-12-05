"""
Example: TolBERT-only semantic search / browse API.

This focuses on using TolBERT as a dense retriever over your corpus, without
any LLM. It exposes a simple FastAPI endpoint that returns ranked results
with scores and metadata suitable for building a UI.
"""

from typing import List, Dict, Any

import json
import os

import faiss  # type: ignore
import numpy as np
import torch
import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from tolbert_brain.brain import BrainConfig, TolbertBrain


CHECKPOINT_PATH = os.getenv(
    "TOLBERT_CHECKPOINT",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_epoch1.pt",
)
CONFIG_PATH = os.getenv(
    "TOLBERT_CONFIG",
    "/data/TOLBERT_BRAIN/configs/tolbert_brain_example.yaml",
)
INDEX_PATH = os.getenv(
    "TOLBERT_SPAN_INDEX",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_spans.faiss",
)
META_PATH = os.getenv(
    "TOLBERT_SPAN_META",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_spans_meta.jsonl",
)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 20


class SearchResult(BaseModel):
    score: float
    span_id: str | int
    paper_id: str | None = None
    title: str | None = None
    text_preview: str


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]


def load_brain() -> TolbertBrain:
    """
    Construct a `TolbertBrain` from the YAML config + checkpoint.
    """
    with open(CONFIG_PATH, "r") as f:
        cfg_yaml = yaml.safe_load(f)

    brain_cfg = BrainConfig(
        base_model_name=cfg_yaml["base_model_name"],
        level_sizes={int(k): int(v) for k, v in cfg_yaml["level_sizes"].items()},
        checkpoint_path=CHECKPOINT_PATH,
        max_length=int(cfg_yaml.get("max_length", 256)),
        device=os.getenv("TOLBERT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
        proj_dim=int(cfg_yaml.get("proj_dim", 256)),
    )
    return TolbertBrain.from_config(brain_cfg)


def load_index_and_meta():
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"Vector index not found at {INDEX_PATH}. "
            "You should build it from your spans/nodes first."
        )
    index = faiss.read_index(INDEX_PATH)

    meta: List[Dict[str, Any]] = []
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            for line in f:
                meta.append(json.loads(line))
    else:
        raise FileNotFoundError(
            f"Metadata file not found at {META_PATH}. "
            "Each line should be a JSON object for the corresponding vector row."
        )
    return index, meta


app = FastAPI(title="TolBERT Semantic Search API")

brain: TolbertBrain | None = None
index = None
meta_rows: List[Dict[str, Any]] = []


@app.on_event("startup")
def _startup():
    global brain, index, meta_rows
    brain = load_brain()
    index, meta_rows = load_index_and_meta()


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    assert brain is not None
    assert index is not None

    # Encode query with TolbertBrain
    out = brain.embed_and_predict(req.query, return_level_logits=False)
    emb = out["embedding"]
    if not isinstance(emb, np.ndarray):
        emb = emb.detach().cpu().numpy()
    query_vec = np.asarray(emb, dtype="float32")[None, :]
    query_vec = np.asarray(query_vec, dtype="float32")[None, :]

    top_k = max(1, min(req.top_k, 100))
    scores, indices = index.search(query_vec, top_k)

    results: List[SearchResult] = []
    for score, idx in zip(scores[0], indices[0]):
        row = meta_rows[idx]
        text = row.get("text", "")
        preview = text[:400] + ("..." if len(text) > 400 else "")
        results.append(
            SearchResult(
                score=float(score),
                span_id=row.get("span_id", idx),
                paper_id=row.get("paper_id"),
                title=row.get("title"),
                text_preview=preview,
            )
        )

    return SearchResponse(query=req.query, results=results)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8002)


