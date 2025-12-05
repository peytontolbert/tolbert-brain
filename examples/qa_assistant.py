"""
Example: Minimal scientific QA assistant using TolBERT + an LLM.

This script sketches a FastAPI app that:
- Uses TolBERT as an encoder / retriever over your spans or nodes.
- Uses an external LLM to synthesize an answer given retrieved context.

You will need to:
- Point `CHECKPOINT_PATH` and `CONFIG_PATH` at your trained TolBERT brain.
- Replace `call_llm` with your LLM provider (OpenAI, local, etc.).
- Pre-build a vector index over your corpus spans/nodes.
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


class QARequest(BaseModel):
    query: str
    top_k: int = 8


class QAResponse(BaseModel):
    answer: str
    contexts: List[Dict[str, Any]]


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


def call_llm(prompt: str) -> str:
    """
    Placeholder for your LLM integration.

    Replace this with a real call, e.g. OpenAI / local model.
    """
    # For now we just echo the prompt so the example is runnable.
    return f"[LLM OUTPUT WOULD GO HERE]\n\nPROMPT:\n{prompt}"


PROMPT_TEMPLATE = """You are a scientific assistant.
User question: {question}

Here are relevant spans from papers (with IDs and scores):

{contexts}

Write:
1) A concise direct answer.
2) A deeper explanation using the spans, citing them as [span_id].
"""


app = FastAPI(title="TolBERT + LLM QA Assistant")

brain: TolbertBrain | None = None
index = None
meta_rows: List[Dict[str, Any]] = []


@app.on_event("startup")
def _startup():
    global brain, index, meta_rows
    brain = load_brain()
    index, meta_rows = load_index_and_meta()


@app.post("/qa", response_model=QAResponse)
def qa(req: QARequest) -> QAResponse:
    assert brain is not None
    assert index is not None

    # Encode query with TolbertBrain
    out = brain.embed_and_predict(req.query, return_level_logits=False)
    emb = out["embedding"]
    if not isinstance(emb, np.ndarray):
        emb = emb.detach().cpu().numpy()
    query_vec = np.asarray(emb, dtype="float32")[None, :]

    # Retrieve top-k
    top_k = max(1, min(req.top_k, 32))
    scores, indices = index.search(query_vec, top_k)

    contexts: List[Dict[str, Any]] = []
    context_strs = []
    for score, idx in zip(scores[0], indices[0]):
        row = meta_rows[idx]
        ctx = {
            "score": float(score),
            "span_id": row.get("span_id", idx),
            "paper_id": row.get("paper_id"),
            "title": row.get("title"),
            "text": row.get("text"),
        }
        contexts.append(ctx)
        context_strs.append(
            f"[span_id={ctx['span_id']}] (score={ctx['score']:.3f}) "
            f"Title: {ctx['title']}\n{ctx['text']}\n"
        )

    prompt = PROMPT_TEMPLATE.format(
        question=req.query,
        contexts="\n".join(context_strs),
    )
    answer = call_llm(prompt)

    return QAResponse(answer=answer, contexts=contexts)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)


