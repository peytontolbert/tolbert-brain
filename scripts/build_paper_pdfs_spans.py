from __future__ import annotations

"""
Build SoftwareEngineeringAI-style spans + ontology nodes directly from PDFs,
**without any pre-existing metadata file**, in a streaming / OOM-safe way.

Intended setup (matches your config comments):

    /arxiv/pdfs/
      2018/
        paper1.pdf
        paper2.pdf
      2019/
        ...

This script:
  - Treats each first-level subdirectory under --pdf_root as a paper corpus
    (e.g. year = "2018" → corpus "PaperCorpus:2018").
  - Extracts text from each PDF using `scripts.pdf_utils.extract_pdf_text`.
  - Emits:
      - nodes.jsonl   (ontology nodes: universe, pillar, theme, paper corpora, papers)
      - spans.jsonl   (one span per PDF, with text + node_path)
      - level_sizes.json (optional helper for TOLBERTConfig.level_sizes)

Design for scalability:
  - We stream over PDFs and write spans/nodes line-by-line.
  - We DO NOT keep all spans or all paper texts in memory.

Defaults:
  - Pillar: MachineLearningTheory
  - Theme:  ResearchPapers
You can override these with --pillar / --theme.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from scripts.pdf_utils import extract_pdf_text
from tolbert_brain.data_builder import build_base_ontology
from tolbert_brain.ontology import OntologyConfig, Node, Level, NodeType


def _iter_corpora(pdf_root: Path) -> Iterable[Tuple[str, Path]]:
    """
    Yield (corpus_name, corpus_dir) pairs.

    If pdf_root has subdirectories, we treat each immediate subdir as a corpus.
    If it has PDFs directly, we also treat the root itself as one corpus.
    """
    has_pdfs_in_root = any(p.suffix.lower() == ".pdf" for p in pdf_root.iterdir() if p.is_file())
    yielded_any = False

    for entry in sorted(pdf_root.iterdir()):
        if entry.is_dir():
            # Only consider subdirs that actually contain PDFs somewhere.
            if any(p.suffix.lower() == ".pdf" for p in entry.rglob("*.pdf")):
                yield entry.name, entry
                yielded_any = True

    if has_pdfs_in_root or not yielded_any:
        # Fallback / additional corpus: all PDFs directly under the root.
        yield pdf_root.name, pdf_root


def _iter_pdfs(corpus_dir: Path) -> Iterable[Path]:
    """
    Yield all PDFs under a corpus directory.
    """
    for p in corpus_dir.rglob("*.pdf"):
        if p.is_file():
            yield p


def _write_level_sizes_from_nodes(nodes_path: Path, out_path: Path) -> None:
    """
    Compute simple level_sizes dict from a nodes.jsonl file and write JSON.

    We exclude the root level (0), since TOLBERT heads start at level 1.
    """
    level_counts: Dict[int, int] = {}
    with nodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            level = int(obj.get("level", 0))
            if level <= 0:
                continue
            level_counts[level] = level_counts.get(level, 0) + 1

    level_sizes = {lvl: cnt for (lvl, cnt) in sorted(level_counts.items())}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({"level_sizes": level_sizes}, f, indent=2)


def _ensure_pillar_and_theme(
    nodes: List[Node],
    *,
    pillar_name: str,
    theme_name: str,
    next_id: int,
) -> Tuple[int, int, int]:
    """
    Ensure that a pillar + theme node exist in `nodes`.

    Returns:
        (pillar_id, theme_id, next_id)
    """
    pillar_id = None
    theme_id = None
    for n in nodes:
        if n.level == Level.PILLAR and n.name == pillar_name:
            pillar_id = n.node_id
        if n.level == Level.THEME and n.name == theme_name:
            theme_id = n.node_id

    if pillar_id is None:
        pillar_id = next_id
        next_id += 1
        nodes.append(
            Node(
                node_id=pillar_id,
                level=Level.PILLAR,
                type=NodeType.PILLAR.value,
                parent_id=0,
                name=pillar_name,
                attributes={},
            )
        )

    if theme_id is None:
        theme_id = next_id
        next_id += 1
        nodes.append(
            Node(
                node_id=theme_id,
                level=Level.THEME,
                type=NodeType.THEME.value,
                parent_id=pillar_id,
                name=theme_name,
                attributes={"pillar": pillar_name},
            )
        )

    return pillar_id, theme_id, next_id


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build spans + ontology nodes from PDFs (no metadata file, streaming)."
    )
    ap.add_argument(
        "--pdf_root",
        type=str,
        required=True,
        help="Root directory containing PDFs, optionally organized into subdirectories (e.g., years).",
    )
    ap.add_argument(
        "--spans_out",
        type=str,
        required=True,
        help="Output path for spans.jsonl (one span per PDF).",
    )
    ap.add_argument(
        "--nodes_out",
        type=str,
        required=True,
        help="Output path for nodes.jsonl (ontology nodes).",
    )
    ap.add_argument(
        "--level_sizes_out",
        type=str,
        default="",
        help="Optional output path for level_sizes JSON helper.",
    )
    ap.add_argument(
        "--pillar",
        type=str,
        default="MachineLearningTheory",
        help="Ontology pillar name to attach paper corpora under.",
    )
    ap.add_argument(
        "--theme",
        type=str,
        default="ResearchPapers",
        help="Ontology theme name to attach paper corpora under.",
    )
    ap.add_argument(
        "--max_chars",
        type=int,
        default=20000,
        help="Maximum number of characters to keep per PDF.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    pdf_root = Path(args.pdf_root)
    if not pdf_root.is_dir():
        raise FileNotFoundError(f"pdf_root does not exist or is not a directory: {pdf_root}")

    nodes_out = Path(args.nodes_out)
    spans_out = Path(args.spans_out)
    nodes_out.parent.mkdir(parents=True, exist_ok=True)
    spans_out.parent.mkdir(parents=True, exist_ok=True)

    # Seed ontology with L0–L2 using the shared OntologyConfig.
    cfg = OntologyConfig()
    base_nodes: List[Node] = build_base_ontology(cfg)

    # Ensure our chosen pillar + theme exist.
    next_id = 0
    if base_nodes:
        next_id = max(n.node_id for n in base_nodes) + 1
    pillar_id, theme_id, next_id = _ensure_pillar_and_theme(
        base_nodes,
        pillar_name=args.pillar,
        theme_name=args.theme,
        next_id=next_id,
    )

    # Universe root is always node_id=0 by construction in build_base_ontology.
    universe_id = 0

    # Open outputs and stream nodes/spans as we go.
    with nodes_out.open("w", encoding="utf-8") as nf, spans_out.open("w", encoding="utf-8") as sf:
        # Write base + (possibly new) pillar/theme nodes first.
        for n in base_nodes:
            nf.write(json.dumps(n.to_json()) + "\n")

        corpus_count = 0
        for corpus_name, corpus_dir in _iter_corpora(pdf_root):
            corpus_count += 1

            # L3: paper corpus node (e.g., year).
            corpus_id = next_id
            next_id += 1
            corpus_node = Node(
                node_id=corpus_id,
                level=Level.CORPUS,
                type=NodeType.PAPER_CORPUS.value,
                parent_id=theme_id,
                name=f"PaperCorpus:{corpus_name}",
                attributes={
                    "kind": "paper",
                    "pdf_root": str(corpus_dir),
                },
            )
            nf.write(json.dumps(corpus_node.to_json()) + "\n")

            # L4: artifact nodes (one per PDF) + spans.
            for pdf_path in _iter_pdfs(corpus_dir):
                rel_path = pdf_path.relative_to(corpus_dir).as_posix()
                try:
                    text = extract_pdf_text(str(pdf_path), max_chars=args.max_chars)
                except Exception:
                    text = ""
                if not text.strip():
                    continue

                artifact_id = next_id
                next_id += 1

                file_node = Node(
                    node_id=artifact_id,
                    level=Level.ARTIFACT,
                    type=NodeType.SECTION.value,
                    parent_id=corpus_id,
                    name=rel_path,
                    attributes={
                        "pdf_path": str(pdf_path),
                        "corpus": corpus_name,
                        "kind": "paper",
                    },
                )
                nf.write(json.dumps(file_node.to_json()) + "\n")

                span = {
                    "span_id": f"{corpus_name}:{rel_path}",
                    "text": text,
                    "source_id": str(pdf_path),
                    # [universe, theme, corpus, artifact]
                    "node_path": [universe_id, theme_id, corpus_id, artifact_id],
                    "meta": {
                        "corpus": corpus_name,
                        "kind": "paper",
                        "pdf_path": str(pdf_path),
                    },
                }
                sf.write(json.dumps(span) + "\n")

        if corpus_count == 0:
            raise RuntimeError(f"No PDFs found under {pdf_root}")

    if args.level_sizes_out:
        _write_level_sizes_from_nodes(nodes_out, Path(args.level_sizes_out))


if __name__ == "__main__":
    main()


