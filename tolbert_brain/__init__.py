"""
tolbert_brain
==============

High-level "brain" layer built on top of the core `tolbert` package.

This package provides:

- A **SoftwareEngineeringAI Tree-of-Life ontology** that unifies code + papers.
- Builders that turn upstream graphs (code repos, paper corpora) into:
  - `nodes.jsonl` (ontology nodes)
  - `spans.jsonl` (text/code spans with ontology paths)
- A `TolbertBrain` API that wraps a TOLBERT encoder and exposes:
  - span embedding
  - hierarchical path prediction
  - concept / skill retrieval hooks.

The heavy lifting for modeling and training lives in the sibling `tolbert`
package; `tolbert_brain` focuses on ontology + product semantics.
"""

from . import ontology  # noqa: F401
from .brain import TolbertBrain  # noqa: F401


