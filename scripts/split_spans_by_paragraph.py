"""
Utility: split existing spans into smaller paragraph-level spans.

Motivation
---------
The original `tolbert_brain.data_builder.build_nodes_and_spans_from_graphs`
emits (by design) **one span per artifact** (e.g., per paper / file). That is
great for training but too coarse for retrieval: search results often show
whole-page or whole-paper chunks.

This script is a **post-processing step** that:
- reads an existing `spans.jsonl`-style file (e.g. paper spans),
- splits each span's `text` into paragraphs (by blank lines),
- emits a new JSONL where each paragraph becomes its own span, while:
  - preserving `node_path` (so spans still live "under" the same artifact/paper),
  - preserving `meta` (with a couple of extra fields to track the parent span).

Usage
-----
Example:

    python scripts/split_spans_by_paragraph.py \
        --input data/joint/paper_spans_joint_mapped.jsonl \
        --output data/joint/paper_spans_paragraphs.jsonl \
        --min_chars 80

You can then point the retrieval sandbox or FAISS index builder at the
paragraph-level spans file instead of the original one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List


def _split_into_paragraphs(text: str, min_chars: int) -> List[str]:
    """
    Very simple paragraph splitter:
    - splits on double newlines,
    - trims whitespace,
    - drops extremely short chunks (title lines, noise) below `min_chars`.
    """
    raw_parts = text.replace("\r\n", "\n").split("\n\n")
    paras: List[str] = []
    for part in raw_parts:
        cleaned = part.strip()
        if len(cleaned) >= min_chars:
            paras.append(cleaned)
    return paras


def split_spans_file(
    input_path: Path,
    output_path: Path,
    *,
    min_chars: int = 80,
) -> None:
    """
    Read an existing spans JSONL file and write a new one with paragraph-level
    spans for each original span.
    """
    num_in = 0
    num_out = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            num_in += 1
            rec: Dict = json.loads(line)

            text = rec.get("text", "")
            parent_span_id = rec.get("span_id")
            node_path = rec.get("node_path")
            meta = dict(rec.get("meta", {}))

            paragraphs = _split_into_paragraphs(text, min_chars=min_chars)
            if not paragraphs:
                # Fall back to emitting the original span if it has non-empty text.
                if text.strip():
                    out = dict(rec)
                    out["meta"] = meta
                    out.setdefault("meta", {})["parent_span_id"] = parent_span_id
                    out["meta"]["paragraph_index"] = 0
                    fout.write(json.dumps(out) + "\n")
                    num_out += 1
                continue

            for idx, para in enumerate(paragraphs):
                span_id = f"{parent_span_id}#p{idx}"
                out = {
                    "span_id": span_id,
                    "text": para,
                    "source_id": rec.get("source_id", parent_span_id),
                    "node_path": node_path,
                    "meta": {
                        **meta,
                        "parent_span_id": parent_span_id,
                        "paragraph_index": idx,
                    },
                }
                # Preserve optional node_paths if present.
                if "node_paths" in rec:
                    out["node_paths"] = rec["node_paths"]
                fout.write(json.dumps(out) + "\n")
                num_out += 1

    print(
        f"Split {num_in} input spans into {num_out} paragraph-level spans "
        f"(min_chars={min_chars})."
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Split existing spans JSONL into paragraph-level spans."
    )
    ap.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input spans JSONL (e.g., paper_spans_joint_mapped.jsonl).",
    )
    ap.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output paragraph-level spans JSONL.",
    )
    ap.add_argument(
        "--min_chars",
        type=int,
        default=80,
        help="Minimum characters for a paragraph to be kept (default: 80).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input spans file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    split_spans_file(input_path, output_path, min_chars=args.min_chars)


if __name__ == "__main__":
    main()


