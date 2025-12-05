"""
Ontology definition for the SoftwareEngineeringAI Tree-of-Life.

This module encodes the high-level schema described in your design doc:

  L0 – Universe: SoftwareEngineeringAI
  L1 – Pillars
  L2 – Themes (per pillar)
  L3 – Corpora (Repository:<name>, PaperCorpus:<name>)
  L4 – Artifacts (File/Class/Function/... or Section/Equation/...)
  L5 – Leaves (spans / symbols)

It does **not** hard-code any particular repos or papers. Instead it provides:

- Lightweight enums / constants for levels and node types.
- A `Node` dataclass and helpers to serialize/deserialize to `nodes.jsonl`.
- A minimal `OntologyConfig` that other modules can import when building data.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any, Dict, Iterable, List, Optional


class Level(IntEnum):
    UNIVERSE = 0
    PILLAR = 1
    THEME = 2
    CORPUS = 3
    ARTIFACT = 4
    LEAF = 5


class NodeType(str, Enum):
    # L0
    UNIVERSE = "universe"
    # L1
    PILLAR = "pillar"
    # L2
    THEME = "theme"
    # L3
    REPOSITORY = "repository"
    PAPER_CORPUS = "paper_corpus"
    # L4
    FILE = "file"
    CLASS = "class"
    FUNCTION = "function"
    TESTCASE = "testcase"
    CONFIG = "config"
    DOCSTRING = "docstring"
    SECTION = "section"
    EQUATION = "equation"
    FIGURE = "figure"
    ALGORITHM_BLOCK = "algorithm_block"
    # L5
    SPAN = "span"
    SYMBOL = "symbol"


@dataclass
class Node:
    """
    One node in the SoftwareEngineeringAI Tree-of-Life.

    This is the in-memory representation of rows in `nodes.jsonl`:

        {
          "node_id": int,
          "level": int,
          "type": str,
          "parent_id": Optional[int],
          "name": str,
          "attributes": {... arbitrary JSON ...}
        }
    """

    node_id: int
    level: int
    type: str
    parent_id: Optional[int]
    name: str
    attributes: Dict[str, Any]

    def to_json(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level,
            "type": self.type,
            "parent_id": self.parent_id,
            "name": self.name,
            "attributes": self.attributes,
        }

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "Node":
        return cls(
            node_id=int(obj["node_id"]),
            level=int(obj.get("level", 0)),
            type=str(obj.get("type", "")),
            parent_id=(int(obj["parent_id"]) if obj.get("parent_id") is not None else None),
            name=str(obj.get("name", "")),
            attributes=obj.get("attributes") or {},
        )


@dataclass
class OntologyConfig:
    """
    Configuration / naming helper for the SoftwareEngineeringAI ontology.

    This gives other modules a single place to look up:
      - the root universe node name,
      - the canonical pillar names,
      - the default mapping from pillar -> allowed themes.
    """

    universe_name: str = "SoftwareEngineeringAI"
    pillars: List[str] = (
        "AlgorithmsAndDataStructures",
        "SystemsAndDistributed",
        "ProgrammingLanguagesAndCompilers",
        "MachineLearningTheory",
        "MLSystemsAndMLOps",
        "ToolingAndDeveloperExperience",
    )

    # Default themes per pillar; this can be extended/overridden at runtime.
    default_themes: Dict[str, List[str]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.default_themes is None:
            self.default_themes = {
                "AlgorithmsAndDataStructures": [
                    "GraphAlgorithms",
                    "DynamicProgramming",
                    "ProbabilisticMethods",
                    "Optimization",
                ],
                "SystemsAndDistributed": [
                    "Concurrency",
                    "DistributedConsensus",
                    "FaultTolerance",
                    "StorageSystems",
                ],
                "MLSystemsAndMLOps": [
                    "TrainingInfrastructure",
                    "Serving",
                    "Scheduling",
                    "Monitoring",
                    "Experimentation",
                ],
            }


def iter_nodes_from_jsonl(path: str) -> Iterable[Node]:
    """
    Convenience helper to stream nodes from a `nodes.jsonl` file.
    """
    import json

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield Node.from_json(json.loads(line))


def write_nodes_jsonl(nodes: Iterable[Node], path: str) -> None:
    """
    Serialize nodes to a `nodes.jsonl` file.
    """
    import json

    with open(path, "w", encoding="utf-8") as f:
        for n in nodes:
            f.write(json.dumps(n.to_json()) + "\n")


