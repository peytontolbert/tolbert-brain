from __future__ import annotations

"""
Build SoftwareEngineeringAI-style spans + ontology nodes directly from a
directory of repositories, **without any metadata file**.

Starting point:
  - You already have many repositories checked out under a single root, e.g.:

        /data/repositories/
          repo1/
          repo2/
          ...

This script:
  - Walks each repo under --repos_root
  - Wraps it in a `RepoGraph`
  - Plugs those graphs into `tolbert_brain.data_builder.build_nodes_and_spans_from_graphs`
  - Emits:
      - nodes.jsonl   (ontology nodes L0–L4: universe, pillar, theme, corpus, file)
      - spans.jsonl   (one span per file, with text + node_path)
      - level_sizes.json (optional helper for TOLBERTConfig.level_sizes)

By default we attach all repositories under a single pillar/theme:
  - pillar: ToolingAndDeveloperExperience
  - theme:  CodeRepositories

You can override these with --pillar / --theme if you want a different branch
of the ontology.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Set

from tolbert_brain.data_builder import build_base_ontology
from tolbert_brain.ontology import OntologyConfig, Node, Level, NodeType


_DEFAULT_SOURCE_EXTS: Set[str] = {
    ".py",
    ".ipynb",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hpp",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".kts",
    ".js",
    ".jsx",
    ".mjs",
    ".ts",
    ".tsx",
    ".rb",
    ".php",
    ".cs",
    ".swift",
}

_SKIP_DIR_NAMES: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "venv",
    ".venv",
    "env",
}


def _iter_repositories(repos_root: Path) -> Iterable[Path]:
    for entry in sorted(repos_root.iterdir()):
        if entry.is_dir():
            yield entry


def _iter_source_files(repo_root: Path, *, exts: Set[str]) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(repo_root):
        # Prune noisy / irrelevant directories in-place.
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIR_NAMES]
        for fname in filenames:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in exts:
                continue
            yield Path(dirpath) / fname


def _read_file_text(path: Path, *, max_bytes: int = 20000) -> str:
    """
    Best-effort text read with a hard cap on bytes to avoid pathological files.
    """
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return f.read(max_bytes)
    except Exception:
        return ""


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
) -> (int, int, int):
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
        description="Build spans + ontology nodes from a directory of repositories (no metadata file, streaming)."
    )
    ap.add_argument(
        "--repos_root",
        type=str,
        required=True,
        help="Directory containing many repos (each subdirectory is treated as one repo).",
    )
    ap.add_argument(
        "--spans_out",
        type=str,
        required=True,
        help="Output path for spans.jsonl (one span per file).",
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
        default="ToolingAndDeveloperExperience",
        help="Ontology pillar name to attach repositories under.",
    )
    ap.add_argument(
        "--theme",
        type=str,
        default="CodeRepositories",
        help="Ontology theme name to attach repositories under.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    repos_root = Path(args.repos_root)
    if not repos_root.is_dir():
        raise FileNotFoundError(f"repos_root does not exist or is not a directory: {repos_root}")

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

        # Process each repository one at a time.
        repo_count = 0
        for repo_dir in _iter_repositories(repos_root):
            repo_name = repo_dir.name
            repo_count += 1

            # L3: corpus node for this repo.
            corpus_id = next_id
            next_id += 1
            corpus_node = Node(
                node_id=corpus_id,
                level=Level.CORPUS,
                type=NodeType.REPOSITORY.value,
                parent_id=theme_id,
                name=f"Repository:{repo_name}",
                attributes={
                    "kind": "code",
                    "repo_root": str(repo_dir),
                },
            )
            nf.write(json.dumps(corpus_node.to_json()) + "\n")

            # L4: artifact/file nodes + spans, streamed.
            for abs_fp in _iter_source_files(repo_dir, exts=_DEFAULT_SOURCE_EXTS):
                rel_path = abs_fp.relative_to(repo_dir).as_posix()
                text = _read_file_text(abs_fp)
                if not text:
                    continue

                artifact_id = next_id
                next_id += 1

                file_uri = f"program://{repo_name}/artifact/{rel_path}"
                file_node = Node(
                    node_id=artifact_id,
                    level=Level.ARTIFACT,
                    type=NodeType.FILE.value,
                    parent_id=corpus_id,
                    name=rel_path,
                    attributes={
                        "uri": file_uri,
                        "corpus": repo_name,
                        "kind": "code",
                    },
                )
                nf.write(json.dumps(file_node.to_json()) + "\n")

                span = {
                    "span_id": f"{repo_name}:{rel_path}",
                    "text": text,
                    "source_id": rel_path,
                    # Match tolbert_brain.data_builder convention:
                    # [universe, theme, corpus, artifact]
                    "node_path": [universe_id, theme_id, corpus_id, artifact_id],
                    "meta": {
                        "corpus": repo_name,
                        "kind": "code",
                        "uri": file_uri,
                    },
                }
                sf.write(json.dumps(span) + "\n")

        if repo_count == 0:
            raise RuntimeError(f"No repositories found under {repos_root}")

    if args.level_sizes_out:
        _write_level_sizes_from_nodes(nodes_out, Path(args.level_sizes_out))


if __name__ == "__main__":
    main()



