"""
Compare MLM (and auxiliary) losses for multiple TOLBERT checkpoints
on the same dataset split.

Example usage:

  python -m scripts.compare_mlm_loss \
      --config configs/tolbert_brain_example.yaml \
      --checkpoints \
          checkpoints/tolbert_brain/tolbert_epoch1.pt \
          checkpoints/tolbert_brain/tolbert_epoch5.pt \
      --max-steps 1000
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from tolbert.config import load_tolbert_config
from tolbert.data import collate_tree_of_life_batch
from tolbert.modeling import TOLBERT, TOLBERTConfig
from scripts.train_tolbert import _build_dataset


def build_model(cfg: Dict[str, Any], checkpoint: str, device: torch.device) -> TOLBERT:
    """
    Instantiate a TOLBERT model and load weights from a checkpoint.
    """
    model_cfg = TOLBERTConfig(
        base_model_name=cfg["base_model_name"],
        level_sizes=cfg["level_sizes"],
        proj_dim=cfg.get("proj_dim", 256),
        lambda_hier=cfg.get("lambda_hier", 1.0),
        lambda_path=cfg.get("lambda_path", 0.0),
        lambda_contrast=0.0,
    )
    model = TOLBERT(model_cfg)
    state = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compare MLM loss for multiple TOLBERT checkpoints on the same dataset."
    )
    ap.add_argument(
        "--config",
        type=str,
        required=True,
        help="Training config used for the model.",
    )
    ap.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="One or more model .pt checkpoints to compare.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size (default: config.batch_size or 64).",
    )
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on number of evaluation steps (batches).",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_tolbert_config(args.config)
    device = torch.device(args.device)

    # Tokenizer and dataset (reuse training pipeline so it's apples-to-apples).
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["base_model_name"],
        cache_dir="/data/checkpoints/",  # noqa: E501
    )
    dataset = _build_dataset(cfg, tokenizer)

    batch_size = args.batch_size or cfg.get("batch_size", 64)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.get("num_workers", 0),
        collate_fn=collate_tree_of_life_batch,
    )

    print("=== Comparing checkpoints on MLM / hierarchical losses ===")
    print(f"Config: {args.config}")
    print(f"Checkpoints: {', '.join(args.checkpoints)}")
    if args.max_steps is not None:
        print(f"Max evaluation steps: {args.max_steps}")

    for ckpt in args.checkpoints:
        ckpt_path = Path(ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        model = build_model(cfg, ckpt, device=device)

        sum_mlm = 0.0
        sum_hier = 0.0
        sum_path = 0.0
        n_mlm = 0
        n_hier = 0
        n_path = 0

        steps_done = 0

        with torch.no_grad():
            for batch in dataloader:
                if args.max_steps is not None and steps_done >= args.max_steps:
                    break
                steps_done += 1

                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels_mlm = batch["labels_mlm"].to(device)

                # We need level_targets for hierarchical / path losses.
                level_targets = {
                    level: targets.to(device) for level, targets in batch["level_targets"].items()
                }

                # Pass labels_mlm so that the model actually computes MLM loss.
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels_mlm=labels_mlm,
                    level_targets=level_targets,
                    paths=batch.get("paths"),
                )

                comps: Dict[str, torch.Tensor] = out["loss_components"]

                mlm = comps.get("mlm")
                if mlm is not None:
                    sum_mlm += float(mlm.item())
                    n_mlm += 1

                hier = comps.get("hier")
                if hier is not None:
                    sum_hier += float(hier.item())
                    n_hier += 1

                path_loss = comps.get("path")
                if path_loss is not None:
                    sum_path += float(path_loss.item())
                    n_path += 1

        avg_mlm = sum_mlm / n_mlm if n_mlm > 0 else float("nan")
        avg_hier = sum_hier / n_hier if n_hier > 0 else float("nan")
        avg_path = sum_path / n_path if n_path > 0 else float("nan")

        print(f"\nCheckpoint: {ckpt}")
        print(f"  steps_evaluated: {steps_done}")
        print(f"  avg_mlm_loss:   {avg_mlm:.4f}")
        print(f"  avg_hier_loss:  {avg_hier:.4f}")
        print(f"  avg_path_loss:  {avg_path:.4f}")


if __name__ == "__main__":
    main()



