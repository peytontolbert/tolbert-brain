"""
High-level TOLBERT Brain API.

This module provides a small wrapper around the core `tolbert` encoder so that
product surfaces (IDE extensions, web backends, agents) can:

- embed spans (code or text) into the SoftwareEngineeringAI latent space,
- predict ontology paths (pillars/themes/corpora/...) for spans,
- plug into higher-level concept / skill retrieval.

It intentionally **does not** implement training; it expects a trained TOLBERT
checkpoint and its matching `TOLBERTConfig`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoTokenizer

from tolbert.modeling import TOLBERT, TOLBERTConfig


@dataclass
class BrainConfig:
    """
    Configuration for `TolbertBrain`.

    This wraps the underlying TOLBERT model config with some UX-oriented
    defaults (e.g., max_length, device) and leaves room for future options
    like retrieval index locations.
    """

    base_model_name: str
    level_sizes: Dict[int, int]
    checkpoint_path: str
    max_length: int = 256
    device: str = "cuda"
    proj_dim: int = 256


class TolbertBrain:
    """
    Thin wrapper around a trained TOLBERT encoder.

    Typical usage:

        cfg = BrainConfig(
            base_model_name="bert-base-uncased",
            level_sizes={1: 6, 2: 32, 3: 512},
            checkpoint_path="checkpoints/tolbert_seai.pt",
        )
        brain = TolbertBrain.from_config(cfg)

        emb, path_logits = brain.embed_and_predict("def foo(x): return x + 1")
    """

    def __init__(self, cfg: BrainConfig, model: TOLBERT, tokenizer: AutoTokenizer) -> None:
        self.cfg = cfg
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(cfg.device)

    @classmethod
    def from_config(cls, cfg: BrainConfig) -> "TolbertBrain":
        """
        Load a trained TOLBERT model + tokenizer from a checkpoint.
        """
        device = torch.device(cfg.device)

        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_name)

        model_cfg = TOLBERTConfig(
            base_model_name=cfg.base_model_name,
            level_sizes=cfg.level_sizes,
            proj_dim=cfg.proj_dim,
        )
        model = TOLBERT(model_cfg)
        state = torch.load(cfg.checkpoint_path, map_location="cpu")
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        return cls(cfg=cfg, model=model, tokenizer=tokenizer)

    @torch.no_grad()
    def embed_and_predict(
        self,
        text: str,
        *,
        return_level_logits: bool = True,
    ) -> Dict[str, Any]:
        """
        Encode a single span (code or text) and optionally return level-wise
        logits for ontology nodes.

        Returns a dict with:
          - "embedding": (proj_dim,) tensor
          - "level_logits": optional dict[level_str] -> (num_nodes,) tensor
        """
        tokens = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=self.cfg.max_length,
        )
        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)

        out = self.model(input_ids=input_ids, attention_mask=attention_mask)

        emb = out["proj"].squeeze(0).cpu()
        result: Dict[str, Any] = {"embedding": emb}

        if return_level_logits:
            level_logits = {
                int(level): logits.squeeze(0).cpu()
                for level, logits in out["level_logits"].items()
            }
            result["level_logits"] = level_logits

        return result


