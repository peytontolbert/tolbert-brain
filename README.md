# TOLBERT Brain: SoftwareEngineeringAI Tree-of-Life

This repository is the **product-layer implementation** that sits on top of the
core `tolbert` package. It defines:

- A **SoftwareEngineeringAI Tree-of-Life** ontology that unifies:
  - 500+ code repositories
  - 200k+ AI/ML papers
  - under shared **pillars** and **themes**.
- A **brain** API that wraps a TOLBERT encoder and exposes:
  - span embedding
  - hierarchical path prediction (L1–L5)
  - concept / skill retrieval.
- Builders for `nodes.jsonl` and `spans.jsonl` that follow the ontology schema
  and feed TOLBERT pretraining / fine-tuning.

High-level ontology (v1):

- **L0 – Universe**: `SoftwareEngineeringAI`
- **L1 – Pillars**:
  - `AlgorithmsAndDataStructures`
  - `SystemsAndDistributed`
  - `ProgrammingLanguagesAndCompilers`
  - `MachineLearningTheory`
  - `MLSystemsAndMLOps`
  - `ToolingAndDeveloperExperience`
- **L2 – Themes** (per pillar, e.g.):
  - Under `AlgorithmsAndDataStructures`: `GraphAlgorithms`, `DynamicProgramming`, `ProbabilisticMethods`, `Optimization`
  - Under `SystemsAndDistributed`: `Concurrency`, `DistributedConsensus`, `FaultTolerance`, `StorageSystems`
  - Under `MLSystemsAndMLOps`: `TrainingInfrastructure`, `Serving`, `Scheduling`, `Monitoring`, `Experimentation`
- **L3 – Corpora**:
  - `Repository:<name>`
  - `PaperCorpus:<venue/topic>` (e.g. `NeurIPS-Optimization`, `arXiv-2301-Transformers`)
- **L4 – Artifacts**:
  - For repos: `File`, `Class`, `Function`, `TestCase`, `Config`, `Docstring`
  - For papers: `Section`, `Equation`, `Figure`, `AlgorithmBlock`
- **L5 – Leaves**:
  - Spans of code/text, AST nodes, equations, signatures.

The goal of this repo is to **wire that ontology into a working system**:

- `tolbert_brain.ontology` defines the node/edge schema and default ontology.
- `tolbert_brain.data_builder` will map code/paper graphs into `nodes.jsonl` and `spans.jsonl`.
- `tolbert_brain.brain` will host the high-level API used by IDE/web clients and product surfaces.

The actual **model implementation, losses, and training loop** live in the
adjacent `tolbert` package; `tolbert-brain` treats that as the engine and adds
knowledge, product semantics, and APIs on top.

## Environment & Dependencies

- Python `>=3.9`
- Core dependency: **`tolbert`** (currently `0.1.0`), installed from the local source at `/data/tolbert`.
- Recommended conda environment: **`ai`** (e.g., created via `conda create -n ai python=3.11`).

In a fresh shell:

```bash
conda activate ai
pip install -e /data/tolbert
pip install -e /data/TOLBERT_BRAIN
```

This ensures `tolbert-brain` can import `tolbert.modeling.TOLBERT` and related training utilities while keeping
the model package and product-layer brain code cleanly separated.


