"""
Example: Labeling / weak-supervision assistant using TolBERT embeddings.

This file sketches:
- A small classifier head on top of frozen TolBERT embeddings.
- A simple FastAPI endpoint that scores spans with topic labels.

You can use this for:
- Pre-labeling large corpora.
- Surfacing low-confidence / hard examples for human review.
"""

from typing import List, Dict, Any

import os

import torch
import torch.nn as nn
import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from tolbert_brain.brain import BrainConfig, TolbertBrain


CHECKPOINT_PATH = os.getenv(
    "TOLBERT_CHECKPOINT",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_epoch3.pt",
)
CONFIG_PATH = os.getenv(
    "TOLBERT_CONFIG",
    "/data/TOLBERT_BRAIN/configs/tolbert_brain_example.yaml",
)
TOPIC_HEAD_PATH = os.getenv(
    "TOLBERT_TOPIC_HEAD",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/topic_head.pt",
)

# Example labels; adjust for your real taxonomy.
TOPIC_LABELS: List[str] = [
    "methods",
    "datasets",
    "results",
    "background",
    "limitations",
]


class LabelSpansRequest(BaseModel):
    spans: List[str]
    top_k: int = 3


class SpanLabel(BaseModel):
    label: str
    prob: float


class SpanScores(BaseModel):
    text: str
    labels: List[SpanLabel]


class LabelSpansResponse(BaseModel):
    results: List[SpanScores]


class TopicHead(nn.Module):
    def __init__(self, emb_dim: int, num_labels: int):
        super().__init__()
        self.classifier = nn.Linear(emb_dim, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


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


def load_brain_and_head():
    brain = load_brain()
    emb_dim = brain.cfg.proj_dim

    head = TopicHead(emb_dim=emb_dim, num_labels=len(TOPIC_LABELS))
    if os.path.exists(TOPIC_HEAD_PATH):
        state = torch.load(TOPIC_HEAD_PATH, map_location="cpu")
        head.load_state_dict(state)
    else:
        # Random-initialized head, useful only as a structural example.
        # You should train this head with your labeled data.
        pass

    head.eval()
    return brain, head


app = FastAPI(title="TolBERT Labeling / Weak-Supervision Assistant")

brain: TolbertBrain | None = None
topic_head: TopicHead | None = None


@app.on_event("startup")
def _startup():
    global brain, topic_head
    brain, topic_head = load_brain_and_head()


@app.post("/label_spans", response_model=LabelSpansResponse)
def label_spans(req: LabelSpansRequest) -> LabelSpansResponse:
    assert brain is not None
    assert topic_head is not None

    with torch.no_grad():
        # Encode each span with TolbertBrain → embedding tensor [proj_dim]
        embs: List[torch.Tensor] = []
        for span in req.spans:
            out = brain.embed_and_predict(span, return_level_logits=False)
            emb = out["embedding"]
            if not isinstance(emb, torch.Tensor):
                emb = torch.tensor(emb, dtype=torch.float32)
            embs.append(emb)

        embeddings = torch.stack(embs, dim=0)  # [B, D]

        logits = topic_head(embeddings)  # [B, num_labels]
        probs = torch.softmax(logits, dim=-1)  # [B, num_labels]

    results: List[SpanScores] = []
    max_k = max(1, min(req.top_k, len(TOPIC_LABELS)))

    for span, row in zip(req.spans, probs):
        row_probs = row.tolist()
        label_probs: List[Dict[str, Any]] = [
            {"label": TOPIC_LABELS[i], "prob": float(p)} for i, p in enumerate(row_probs)
        ]
        label_probs.sort(key=lambda x: x["prob"], reverse=True)
        top_labels = [
            SpanLabel(label=lp["label"], prob=lp["prob"])
            for lp in label_probs[:max_k]
        ]
        results.append(SpanScores(text=span, labels=top_labels))

    return LabelSpansResponse(results=results)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8003)


