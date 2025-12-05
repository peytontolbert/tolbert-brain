from __future__ import annotations

"""
Enrich paper spans (built from PDFs) with metadata from
`arxiv-metadata-oai-snapshot.json`.

Assumptions
===========
- You have already run `build_paper_pdfs_spans.py`, producing spans like:

    {
      "span_id": "2018:subdir/1234.5678v1.pdf",
      "text": "...",
      "source_id": "/arxiv/pdfs/2018/subdir/1234.5678v1.pdf",
      "node_path": [...],
      "meta": {
        "corpus": "2018",
        "kind": "paper",
        "pdf_path": "/arxiv/pdfs/2018/subdir/1234.5678v1.pdf"
      }
    }

- PDF filenames are derived from arXiv IDs, e.g.:
    /arxiv/pdfs/2018/.../1234.5678v1.pdf  →  arxiv_id = "1234.5678v1"

- You have the standard `arxiv-metadata-oai-snapshot.json` file, where each
  line is a JSON object with (at least):
    - "id": "1234.5678v1"
    - "title": "..."
    - "abstract": "..."
    - "categories": "cs.LG cs.AI ..."
    - optionally "versions", "update_date", etc.

What this script does
=====================
- Streams the arXiv snapshot once and builds a dict:
    arxiv_id -> {
       "title": ...,
       "abstract": ...,
       "categories": ...,
       ... (selected fields)
    }

- Streams the input spans JSONL and, for each span:
    - infers arxiv_id from basename of meta["pdf_path"] or source_id
      by stripping ".pdf".
    - if we have metadata for that id, merges:

        span["meta"].update({
          "arxiv_id": ...,
          "title": ...,
          "abstract": ...,
          "categories": ...,
          "primary_category": ...,
        })

- Writes enriched spans to a new JSONL file.

This keeps everything streaming and avoids loading all spans into memory at once.
The metadata dict can be large, but arxiv IDs are relatively compact; if needed
we could shard or filter by prefix.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any


def _load_arxiv_metadata(snapshot_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load arxiv metadata into a dict keyed by arxiv_id.

    We keep a small subset of fields that are most useful for downstream use.
    """
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    with snapshot_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            arxiv_id = str(obj.get("id") or "").strip()
            if not arxiv_id:
                continue

            title = obj.get("title") or ""
            abstract = obj.get("abstract") or ""
            categories = obj.get("categories") or ""
            primary_cat = ""
            if isinstance(categories, str) and categories:
                primary_cat = categories.split()[0]

            # Minimal subset; we can always reload the full record later if needed.
            meta_by_id[arxiv_id] = {
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "categories": categories,
                "primary_category": primary_cat,
            }
    return meta_by_id


def _infer_arxiv_id_from_span(span: Dict[str, Any]) -> str:
    """
    Try to infer the arxiv_id from span["meta"]["pdf_path"] or source_id.

    We assume filenames are like ".../<arxiv_id>.pdf".
    """
    pdf_path = ""
    meta = span.get("meta") or {}
    if isinstance(meta, dict):
        pdf_path = str(meta.get("pdf_path") or "")
    if not pdf_path:
        pdf_path = str(span.get("source_id") or "")

    if not pdf_path:
        return ""

    try:
        from pathlib import Path as _P

        stem = _P(pdf_path).stem  # "1234.5678v1" from ".../1234.5678v1.pdf"
    except Exception:
        # crude fallback: trim trailing ".pdf" if present
        stem = pdf_path.rsplit("/", 1)[-1]
        if stem.lower().endswith(".pdf"):
            stem = stem[:-4]

    return stem.strip()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Enrich paper spans (from PDFs) with arXiv metadata."
    )
    ap.add_argument(
        "--arxiv_snapshot",
        type=str,
        required=True,
        help="Path to arxiv-metadata-oai-snapshot.json",
    )
    ap.add_argument(
        "--spans_in",
        type=str,
        required=True,
        help="Input spans JSONL (built from PDFs).",
    )
    ap.add_argument(
        "--spans_out",
        type=str,
        required=True,
        help="Output spans JSONL with enriched meta.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    snapshot_path = Path(args.arxiv_snapshot)
    spans_in_path = Path(args.spans_in)
    spans_out_path = Path(args.spans_out)

    if not snapshot_path.is_file():
        raise FileNotFoundError(
            f"arxiv_snapshot does not exist or is not a file: {snapshot_path}"
        )
    if not spans_in_path.is_file():
        raise FileNotFoundError(f"spans_in does not exist or is not a file: {spans_in_path}")

    meta_by_id = _load_arxiv_metadata(snapshot_path)

    spans_out_path.parent.mkdir(parents=True, exist_ok=True)
    with spans_in_path.open("r", encoding="utf-8") as fin, spans_out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                span = json.loads(line)
            except Exception:
                continue

            arxiv_id = _infer_arxiv_id_from_span(span)
            if arxiv_id and arxiv_id in meta_by_id:
                span_meta = span.get("meta") or {}
                if not isinstance(span_meta, dict):
                    span_meta = {}
                # Merge arxiv fields in; do not overwrite existing keys except arxiv_id.
                for k, v in meta_by_id[arxiv_id].items():
                    if k == "arxiv_id" or k not in span_meta:
                        span_meta[k] = v
                span["meta"] = span_meta

            fout.write(json.dumps(span) + "\n")


if __name__ == "__main__":
    main()


