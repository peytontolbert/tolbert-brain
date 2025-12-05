"""
Simple retrieval sandbox for TOLBERT.

This script:
  - loads a trained TOLBERT checkpoint and tokenizer,
  - encodes spans from a `spans_file`,
  - builds an in-memory index of embeddings,
  - lets you run ad-hoc queries over that index from the command line.

It is intended for small-scale experimentation and debugging, not production.
"""

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
import os
import time

from tolbert.config import load_tolbert_config
from tolbert.data import TreeOfLifeDataset
from tolbert.modeling import TOLBERT, TOLBERTConfig


def build_model(cfg: Dict[str, Any], checkpoint: str, device: torch.device) -> TOLBERT:
    model_cfg = TOLBERTConfig(
        base_model_name=cfg["base_model_name"],
        level_sizes=cfg["level_sizes"],
        proj_dim=cfg.get("proj_dim", 256),
    )
    model = TOLBERT(model_cfg)
    # Load weights onto the requested device (e.g., CUDA when --device cuda).
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def encode_all_spans(
    model: TOLBERT,
    tokenizer,
    spans_file: str,
    max_length: int,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """
    Encode all spans in `spans_file` into a single tensor of embeddings,
    plus a parallel list of raw records.

    This implementation batches spans to make much better use of the GPU.
    """
    dataset = TreeOfLifeDataset(
        spans_file=spans_file,
        tokenizer=tokenizer,
        max_length=max_length,
    )

    embs: List[torch.Tensor] = []
    metas: List[Dict[str, Any]] = []

    records = list(dataset._records)  # type: ignore[attr-defined]
    n = len(records)
    if n == 0:
        return torch.empty(0), []

    batch_size = max(1, int(batch_size))

    print(f"Encoding {n} spans in batches of {batch_size}...")
    start_time = time.perf_counter()

    for start in range(0, n, batch_size):
        batch_recs = records[start : start + batch_size]
        texts = [rec.text for rec in batch_recs]

        tokens = tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        input_ids = tokens["input_ids"].to(device)
        attention_mask = tokens["attention_mask"].to(device)

        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        # out["proj"]: [B, D] on `device`
        batch_embs = out["proj"].detach()

        embs.extend(batch_embs)  # type: ignore[arg-type]
        metas.extend([rec.raw for rec in batch_recs])

        # Simple progress logging every ~100 batches and at the end.
        done = start + len(batch_recs)
        if done == n or (start // batch_size) % 100 == 0:
            pct = 100.0 * done / n
            print(f"  -> encoded {done}/{n} spans ({pct:.1f}%)", flush=True)

    total_time = time.perf_counter() - start_time
    if total_time > 0:
        spans_per_sec = n / total_time
        print(f"Finished encoding {n} spans in {total_time:.2f}s ({spans_per_sec:.1f} spans/s)")
    else:
        print(f"Finished encoding {n} spans (time too small to measure reliably).")

    emb_mat = torch.stack(embs, dim=0)
    return emb_mat, metas


def retrieve(
    query_emb: torch.Tensor,
    index_embs: torch.Tensor,
    k: int = 5,
) -> List[int]:
    """
    Return indices of top-k most similar embeddings using cosine similarity.
    """
    if index_embs.numel() == 0:
        return []
    sims = F.cosine_similarity(query_emb.unsqueeze(0), index_embs, dim=1)
    topk = torch.topk(sims, k=min(k, sims.numel()))
    return topk.indices.tolist()


def interactive_loop(
    model: TOLBERT,
    tokenizer,
    index_embs: torch.Tensor,
    metas: List[Dict[str, Any]],
    max_length: int,
    device: torch.device,
) -> None:
    print("Entering interactive retrieval loop. Type 'exit' to quit.")
    while True:
        text = input("Query> ")
        if not text or text.strip().lower() in {"exit", "quit"}:
            break

        t0 = time.perf_counter()
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        with torch.no_grad():
            out = model(
                input_ids=tokens["input_ids"].to(device),
                attention_mask=tokens["attention_mask"].to(device),
            )
        # Keep query embedding on the same device as the index for fast retrieval.
        q_emb = out["proj"].squeeze(0)

        t1 = time.perf_counter()
        idxs = retrieve(q_emb, index_embs, k=5)
        t2 = time.perf_counter()

        for i in idxs:
            meta = metas[i]
            snippet = meta.get("text", "")[:200].replace("\n", " ")
            print(f"- span_id={meta.get('span_id')} text={snippet!r}")

        total_ms = (t2 - t0) * 1000.0
        encode_ms = (t1 - t0) * 1000.0
        retrieve_ms = (t2 - t1) * 1000.0
        print(
            f"[timing] total={total_ms:.1f} ms (encode={encode_ms:.1f} ms, retrieve={retrieve_ms:.1f} ms)",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="TOLBERT retrieval sandbox.")
    ap.add_argument("--config", type=str, required=True, help="Path to training config.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to model .pt file.")
    ap.add_argument(
        "--spans_file",
        type=str,
        required=True,
        help="Spans JSONL file to index (e.g., code spans or paper spans).",
    )
    ap.add_argument(
        "--cache_dir",
        type=str,
        default="checkpoints/tolbert_brain/retrieval_cache",
        help=(
            "Directory to store/load cached span embeddings. "
            "Cache key is based on spans_file + checkpoint; "
            "cache is invalidated if their modification times change."
        ),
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

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["base_model_name"],
        cache_dir="/data/checkpoints/",  # noqa: E501
    )

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # ------------------------------------------------------------------
    # Load or build index with simple on-disk caching.
    # Cache file is keyed by spans_file + checkpoint and invalidated if
    # either file's mtime changes.
    # ------------------------------------------------------------------
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{Path(args.spans_file).stem}__{checkpoint_path.stem}.pt"

    spans_mtime = os.path.getmtime(args.spans_file)
    ckpt_mtime = os.path.getmtime(checkpoint_path)

    index_embs: torch.Tensor
    metas: List[Dict[str, Any]]

    if cache_path.exists():
        # Load cached tensors onto the requested device (CPU or CUDA).
        cache = torch.load(cache_path, map_location=device)
        if (
            cache.get("spans_mtime") == spans_mtime
            and cache.get("ckpt_mtime") == ckpt_mtime
        ):
            print(f"Loading cached index from {cache_path}...")
            index_embs = cache["embs"]
            metas = cache["metas"]
            # We still need a model for interactive queries, even when using a cached index.
            model = build_model(cfg, str(checkpoint_path), device=device)
        else:
            print("Cache is stale (spans/checkpoint changed); rebuilding index...")
            model = build_model(cfg, str(checkpoint_path), device=device)
            print("Encoding index spans...")
            index_embs, metas = encode_all_spans(
                model=model,
                tokenizer=tokenizer,
                spans_file=args.spans_file,
                max_length=cfg.get("max_length", 256),
                device=device,
                batch_size=cfg.get("batch_size", 64),
            )
            torch.save(
                {
                    "embs": index_embs,
                    "metas": metas,
                    "spans_mtime": spans_mtime,
                    "ckpt_mtime": ckpt_mtime,
                },
                cache_path,
            )
    else:
        model = build_model(cfg, str(checkpoint_path), device=device)
        print("Encoding index spans (no cache found)...")
        index_embs, metas = encode_all_spans(
            model=model,
            tokenizer=tokenizer,
            spans_file=args.spans_file,
            max_length=cfg.get("max_length", 256),
            device=device,
            batch_size=cfg.get("batch_size", 64),
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "embs": index_embs,
                "metas": metas,
                "spans_mtime": spans_mtime,
                "ckpt_mtime": ckpt_mtime,
            },
            cache_path,
        )

    print(f"Indexed {index_embs.size(0)} spans.")

    interactive_loop(
        model=model,
        tokenizer=tokenizer,
        index_embs=index_embs,
        metas=metas,
        max_length=cfg.get("max_length", 256),
        device=device,
    )


if __name__ == "__main__":
    main()


