"""
Data builders for the SoftwareEngineeringAI Tree-of-Life.

This module is responsible for turning upstream graphs into:

- `nodes.jsonl`: ontology nodes (L0–L5) for the SoftwareEngineeringAI ToL.
- `spans.jsonl`: text / code spans with `node_path` (and optional `node_paths`)
  suitable for consumption by the core `tolbert` training pipeline.

v1 goal:

- Provide **simple, pluggable hooks**:
  - `build_nodes_from_graphs(code_graph, paper_graph, ...)`
  - `build_spans_from_graphs(code_graph, paper_graph, ...)`
  that you can fill in with your actual repo/paper graph logic.

Actual graph construction (AST, CFG, citation graphs, etc.) is left to
callers; here we only deal with mapping those graphs into the ontology
defined in `tolbert_brain.ontology`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ontology import Level, Node, NodeType, OntologyConfig, write_nodes_jsonl

try:  # Optional imports – only needed when you actually pass real graphs.
    from modules.program_graph import (  # type: ignore[import]
        Artifact as ProgramArtifact,
        ProgramGraph,
        ResolvedAnchor,
    )
    from scripts.repo_graph import RepoGraph  # type: ignore[import]
except Exception:  # pragma: no cover - keep soft dependency for library import
    ProgramGraph = object  # type: ignore[assignment]
    ProgramArtifact = object  # type: ignore[assignment]
    ResolvedAnchor = object  # type: ignore[assignment]
    RepoGraph = object  # type: ignore[assignment]


@dataclass
class SpanRecord:
    """
    Minimal span representation for `spans.jsonl`.

    This mirrors the format expected by `tolbert.data.TreeOfLifeDataset`:

        {
          "span_id": str,
          "text": str,
          "source_id": str,
          "node_path": [int, ...],
          "node_paths": [[int, ...], ...]  # optional, for DAGs / multi-parent
          "meta": {...}
        }
    """

    span_id: str
    text: str
    source_id: str
    node_path: Sequence[int]
    meta: Dict[str, Any]
    node_paths: Sequence[Sequence[int]] | None = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "span_id": self.span_id,
            "text": self.text,
            "source_id": self.source_id,
            "node_path": list(self.node_path),
            "meta": self.meta,
        }
        if self.node_paths is not None:
            out["node_paths"] = [list(p) for p in self.node_paths]
        return out


def write_spans_jsonl(spans: Iterable[SpanRecord], path: str) -> None:
    """
    Serialize span records to `spans.jsonl`.
    """
    import json

    with open(path, "w", encoding="utf-8") as f:
        for s in spans:
            f.write(json.dumps(s.to_json()) + "\n")


def build_base_ontology(config: OntologyConfig | None = None) -> List[Node]:
    """
    Build a minimal ontology containing:
      - L0 universe node
      - L1 pillar nodes
      - L2 theme nodes (if provided in config.default_themes)

    This is intended as a starting point; corpus / artifact / leaf nodes are
    typically added later when you ingest concrete repos/papers.
    """
    cfg = config or OntologyConfig()
    nodes: List[Node] = []

    next_id = 0

    def alloc_id() -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        return nid

    # L0: Universe
    root_id = alloc_id()
    nodes.append(
        Node(
            node_id=root_id,
            level=Level.UNIVERSE,
            type=NodeType.UNIVERSE.value,
            parent_id=None,
            name=cfg.universe_name,
            attributes={},
        )
    )

    # L1: Pillars
    pillar_ids: Dict[str, int] = {}
    for pillar in cfg.pillars:
        pid = alloc_id()
        pillar_ids[pillar] = pid
        nodes.append(
            Node(
                node_id=pid,
                level=Level.PILLAR,
                type=NodeType.PILLAR.value,
                parent_id=root_id,
                name=pillar,
                attributes={},
            )
        )

    # L2: Themes (optional defaults)
    for pillar, themes in cfg.default_themes.items():
        parent_id = pillar_ids.get(pillar)
        if parent_id is None:
            continue
        for theme in themes:
            tid = alloc_id()
            nodes.append(
                Node(
                    node_id=tid,
                    level=Level.THEME,
                    type=NodeType.THEME.value,
                    parent_id=parent_id,
                    name=theme,
                    attributes={"pillar": pillar},
                )
            )

    return nodes


@dataclass
class GraphCorpusSpec:
    """
    Lightweight description of a corpus backed by a program / paper graph.

    This is the main hook for wiring **real graphs** (code + papers) into the
    SoftwareEngineeringAI Tree-of-Life. Each spec says:

    - which upstream graph to use (`graph`),
    - whether it is `"code"` or `"paper"` (`kind`),
    - how to anchor it into the ontology via `pillar` and `theme`,
    - and any extra metadata to copy into corpus-level nodes.

    The expectation is that `graph` implements the minimal `ProgramGraph`
    interface from `tolbert.modules.program_graph` (or an equivalent API):

        - `artifacts(kind: str) -> Iterable[Artifact]`
        - `resolve(uri: str) -> ResolvedAnchor`

    For code we recommend using `scripts.repo_graph.RepoGraph`.
    """

    name: str
    kind: str  # "code" or "paper"
    graph: ProgramGraph  # type: ignore[valid-type]
    pillar: str
    theme: str
    meta: Dict[str, Any] = field(default_factory=dict)
    # Optional root used for on-disk text resolution when the graph does not
    # expose a richer API. For `RepoGraph` this should be its `repo_root`.
    text_root: Optional[str] = None


def _ensure_theme_node(
    *,
    nodes: List[Node],
    cfg: OntologyConfig,
    pillar_name: str,
    theme_name: str,
    next_id: int,
) -> Tuple[int, int]:
    """
    Ensure that both a pillar and a theme node exist in `nodes`.

    Returns:
        (pillar_node_id, theme_node_id, next_id)
    """
    # Pre-index existing nodes by name/level on the fly.
    pillar_id: Optional[int] = None
    theme_id: Optional[int] = None
    for n in nodes:
        if n.level == Level.PILLAR and n.name == pillar_name:
            pillar_id = n.node_id
        if n.level == Level.THEME and n.name == theme_name:
            theme_id = n.node_id

    if pillar_id is None:
        # Attach new pillar under the universe root (assumed node_id=0).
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


def build_nodes_and_spans_from_graphs(
    corpora: Sequence[GraphCorpusSpec],
    *,
    config: OntologyConfig | None = None,
    max_spans_per_artifact: int | None = None,
) -> Tuple[List[Node], List[SpanRecord]]:
    """
    Collapse upstream **code + paper graphs** into:

    - SoftwareEngineeringAI ontology nodes (L0–L3/4), and
    - span records (code or text) with `node_path` aligned to that ontology.

    This is deliberately **opinionated but simple**:

    - L0: single universe node from `OntologyConfig.universe_name`.
    - L1: pillars from `OntologyConfig.pillars` (plus any ad‑hoc pillars you
      mention in `GraphCorpusSpec`).
    - L2: themes from `OntologyConfig.default_themes` (plus any ad‑hoc themes
      you pass in specs).
    - L3: corpus nodes for each `GraphCorpusSpec` (`Repository:<name>` or
      `PaperCorpus:<name>`).
    - L4: artifact/file nodes derived from `graph.artifacts(kind="source")`.

    Spans:
      - For now we emit **one span per artifact**, using its entire text
        (subspan chunking can be layered on later).
      - Each span path looks like:

            [universe_id, pillar_id, theme_id, corpus_id, artifact_id]

    Args:
        corpora: sequence of `GraphCorpusSpec` entries for code and/or papers.
        config: optional `OntologyConfig` override.
        max_spans_per_artifact: reserved for future use; currently unused.
    """
    cfg = config or OntologyConfig()

    # 1) Start from the base ontology (L0–L2).
    nodes: List[Node] = build_base_ontology(cfg)

    # Track the next available integer node_id.
    next_id = 0
    if nodes:
        next_id = max(n.node_id for n in nodes) + 1

    # Helper indices we will maintain as we go.
    corpus_node_ids: Dict[str, int] = {}
    artifact_node_ids: Dict[Tuple[str, str], int] = {}

    # 2) Add corpus (L3) and artifact (L4) nodes by walking each graph.
    spans: List[SpanRecord] = []

    universe_id = 0  # by construction in build_base_ontology

    for corpus in corpora:
        if corpus.kind not in {"code", "paper"}:
            raise ValueError(f"Unsupported corpus kind {corpus.kind!r}; expected 'code' or 'paper'.")

        # Ensure pillar/theme exist and obtain their node ids.
        _, theme_node_id, next_id = _ensure_theme_node(
            nodes=nodes,
            cfg=cfg,
            pillar_name=corpus.pillar,
            theme_name=corpus.theme,
            next_id=next_id,
        )

        # L3: corpus node.
        corpus_key = corpus.name
        if corpus_key in corpus_node_ids:
            corpus_id = corpus_node_ids[corpus_key]
        else:
            corpus_id = next_id
            next_id += 1

            if corpus.kind == "code":
                ntype = NodeType.REPOSITORY.value
                name = f"Repository:{corpus.name}"
            else:
                ntype = NodeType.PAPER_CORPUS.value
                name = f"PaperCorpus:{corpus.name}"

            corpus_attrs = dict(corpus.meta)
            corpus_attrs.setdefault("kind", corpus.kind)

            nodes.append(
                Node(
                    node_id=corpus_id,
                    level=Level.CORPUS,
                    type=ntype,
                    parent_id=theme_node_id,
                    name=name,
                    attributes=corpus_attrs,
                )
            )
            corpus_node_ids[corpus_key] = corpus_id

        # 3) Walk artifacts in the graph and create artifact nodes + spans.
        graph = corpus.graph
        try:
            artifacts_iter: Iterable[ProgramArtifact] = graph.artifacts("source")  # type: ignore[call-arg]
        except Exception as exc:  # pragma: no cover - defensive
            raise RuntimeError(
                f"Graph for corpus {corpus.name!r} does not support artifacts('source'): {exc}"
            ) from exc

        for art in artifacts_iter:
            uri = getattr(art, "uri", None)
            if not uri:
                continue

            artifact_key = (corpus_key, uri)
            artifact_id = artifact_node_ids.get(artifact_key)
            if artifact_id is None:
                artifact_id = next_id
                next_id += 1

                # Best-effort human-readable name: repo-relative path or URI.
                rel_name = uri
                # For RepoGraph we can usually turn URIs back into relative paths.
                if isinstance(graph, RepoGraph):
                    # URI form: program://{program_id}/artifact/{rel_path}[#L..-L..]
                    try:
                        from scripts.repo_graph import parse_program_uri  # type: ignore[import]

                        _, kind, resource, _span = parse_program_uri(uri)
                        if kind == "artifact":
                            rel_name = resource
                    except Exception:
                        rel_name = uri

                nodes.append(
                    Node(
                        node_id=artifact_id,
                        level=Level.ARTIFACT,
                        type=NodeType.FILE.value,
                        parent_id=corpus_id,
                        name=rel_name,
                        attributes={
                            "uri": uri,
                            "corpus": corpus.name,
                            "kind": corpus.kind,
                        },
                    )
                )
                artifact_node_ids[artifact_key] = artifact_id

            # Build a single span per artifact using full-file text.
            # If callers want more sophisticated chunking they can post-process
            # this output or extend this helper.
            try:
                text = _read_artifact_text(art, graph, corpus)
            except Exception:
                # Skip artifacts we cannot read.
                continue

            span_id = f"{corpus.name}:{uri}"

            node_path: Sequence[int] = (universe_id, theme_node_id, corpus_id, artifact_id)
            meta: Dict[str, Any] = {
                "corpus": corpus.name,
                "kind": corpus.kind,
                "uri": uri,
            }
            meta.update(corpus.meta)

            spans.append(
                SpanRecord(
                    span_id=span_id,
                    text=text,
                    source_id=uri,
                    node_path=node_path,
                    meta=meta,
                )
            )

    return nodes, spans


def _read_artifact_text(
    art: ProgramArtifact,  # type: ignore[valid-type]
    graph: ProgramGraph,  # type: ignore[valid-type]
    corpus: GraphCorpusSpec,
) -> str:
    """
    Best-effort helper to materialize raw text for a `ProgramArtifact`.

    Strategy:
      - If the artifact span resolves cleanly via `graph.resolve`, use that.
      - Otherwise, fall back to reading the on-disk file under `corpus.text_root`
        when available.
    """
    # First attempt: use the graph's own resolution API.
    try:
        anchor: ResolvedAnchor = graph.resolve(art.uri)  # type: ignore[call-arg]
    except Exception:
        anchor = None  # type: ignore[assignment]

    if anchor is not None and getattr(anchor, "span", None) is not None:
        # We expect RepoGraph-style anchors where `artifact_uri` encodes a
        # repo-relative path; we still need to open the underlying file.
        if isinstance(graph, RepoGraph):
            try:
                from scripts.repo_graph import parse_program_uri  # type: ignore[import]

                _, kind, resource, span = parse_program_uri(anchor.artifact_uri)
                if kind == "artifact":
                    repo_root = getattr(graph, "repo_root", None)
                    if repo_root:
                        import os

                        abs_fp = os.path.join(repo_root, resource)
                        return _read_file_span(abs_fp, span)
            except Exception:
                pass

    # Fallback: try to read from a text_root, if provided.
    if corpus.text_root is not None:
        import os

        # Treat artifact URI as repo-relative path when possible.
        rel = getattr(art, "uri", "")
        # For RepoGraph URIs we strip the `program://.../artifact/` prefix.
        if rel.startswith("program://"):
            try:
                from scripts.repo_graph import parse_program_uri  # type: ignore[import]

                _, kind, resource, _ = parse_program_uri(rel)
                if kind == "artifact":
                    rel = resource
            except Exception:
                pass
        abs_fp = os.path.join(corpus.text_root, rel)
        return _read_file_span(abs_fp, None)

    raise RuntimeError(f"Unable to resolve text for artifact {getattr(art, 'uri', '<unknown>')!r}")


def _read_file_span(path: str, span: Optional[Tuple[int, int]] | None) -> str:
    """
    Read either the whole file or a 1-based inclusive line span.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            if span is None:
                return f.read()
            start, end = span
            if start <= 1 and end <= 0:
                return f.read()
            lines = f.readlines()
            # Clamp for safety.
            start_idx = max(1, int(start))
            end_idx = min(len(lines), int(end))
            return "".join(lines[start_idx - 1 : end_idx])
    except OSError as exc:
        raise RuntimeError(f"Failed to read span from {path!r}: {exc}") from exc


def build_placeholder_spans_for_corpus(
    *,
    corpus_id: str,
    theme_node_id: int,
    examples: Sequence[Tuple[str, str]],
) -> List[SpanRecord]:
    """
    Simple helper that creates leaf-level spans under a given theme.

    This is mainly for prototyping / smoke tests. In a real system, you'd
    derive corpus/artifact/leaf nodes from code/paper graphs.

    Args:
        corpus_id: logical identifier, e.g. "Repository:networkx" or
                   "PaperCorpus:NeurIPS-Optimization".
        theme_node_id: ontology node id at Level.THEME that this corpus
                       should attach under.
        examples: sequence of (span_id_suffix, text) pairs; span ids will be
                  constructed as f"{corpus_id}:{suffix}".
    """
    spans: List[SpanRecord] = []
    # For now we construct a simple path [root, theme, leaf]; in a richer
    # implementation you'd add dedicated corpus / artifact nodes.
    for suffix, text in examples:
        span_id = f"{corpus_id}:{suffix}"
        # Placeholder path: [universe_root, theme_node_id, leaf_id_placeholder]
        # The leaf id (last element) is typically learned / implicit; here we
        # just reuse theme_node_id to keep the schema consistent for training.
        node_path = [0, theme_node_id, theme_node_id]
        spans.append(
            SpanRecord(
                span_id=span_id,
                text=text,
                source_id=span_id,
                node_path=node_path,
                meta={"corpus_id": corpus_id},
            )
        )
    return spans


