"""
Example: Tool-using LLM agent that calls TolBERT search tools.

This sketches:
- A FastAPI backend exposing TolBERT-powered tools such as `search_spans`.
- An agent loop that calls an external LLM with tool definitions (OpenAI-style),
  lets it decide when to call tools, and then produces a final answer.

This is intentionally high-level; you'll need to:
- Wire in your real LLM client in `llm_chat_with_tools`.
- Potentially add more tools such as `search_nodes`, `get_similar`, etc.
"""

from typing import List, Dict, Any, Literal, Optional

import json
import os

import faiss  # type: ignore
import numpy as np
import torch
import yaml
from fastapi import FastAPI
from pydantic import BaseModel

from tolbert_brain.brain import BrainConfig, TolbertBrain


CHECKPOINT_PATH = os.getenv(
    "TOLBERT_CHECKPOINT",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_epoch1.pt",
)
CONFIG_PATH = os.getenv(
    "TOLBERT_CONFIG",
    "/data/TOLBERT_BRAIN/configs/tolbert_brain_example.yaml",
)
INDEX_PATH = os.getenv(
    "TOLBERT_SPAN_INDEX",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_spans.faiss",
)
META_PATH = os.getenv(
    "TOLBERT_SPAN_META",
    "/data/TOLBERT_BRAIN/checkpoints/tolbert_brain/tolbert_spans_meta.jsonl",
)


class SearchSpansArgs(BaseModel):
    query: str
    top_k: int = 8


class ToolCall(BaseModel):
    tool_name: Literal["search_spans"]
    arguments: Dict[str, Any]


class AgentRequest(BaseModel):
    query: str


class AgentResponse(BaseModel):
    answer: str
    tool_calls: List[ToolCall]
    tool_results: Dict[str, Any]


def load_brain_and_index():
    """
    Construct a `TolbertBrain` from YAML + checkpoint and load the span index.
    """
    with open(CONFIG_PATH, "r") as f:
        cfg_yaml = yaml.safe_load(f)

    brain_cfg = BrainConfig(
        base_model_name=cfg_yaml["base_model_name"],
        level_sizes={int(k): int(v) for k, v in cfg_yaml["level_sizes"].items()},
        checkpoint_path=CHECKPOINT_PATH,
        max_length=int(cfg_yaml.get("max_length", 256)),
        device=os.getenv("TOLBERT_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"),
        proj_dim=int(cfg_yaml.get("proj_dim", 256)),
    )
    brain = TolbertBrain.from_config(brain_cfg)

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(
            f"Vector index not found at {INDEX_PATH}. Build it from spans/nodes first."
        )
    index = faiss.read_index(INDEX_PATH)

    meta: List[Dict[str, Any]] = []
    if os.path.exists(META_PATH):
        with open(META_PATH, "r") as f:
            for line in f:
                meta.append(json.loads(line))
    else:
        raise FileNotFoundError(
            f"Metadata file not found at {META_PATH}. "
            "Each line should be a JSON object for the corresponding vector row."
        )

    return brain, index, meta


def tool_search_spans(
    brain: Any,
    index: Any,
    meta_rows: List[Dict[str, Any]],
    query: str,
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """Search spans using TolBERT (via TolbertBrain) embeddings."""
    out = brain.embed_and_predict(query, return_level_logits=False)
    emb = out["embedding"]
    if not isinstance(emb, np.ndarray):
        emb = emb.detach().cpu().numpy()
    query_vec = np.asarray(emb, dtype="float32")[None, :]

    top_k = max(1, min(top_k, 32))
    scores, indices = index.search(query_vec, top_k)

    results: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        row = meta_rows[idx]
        results.append(
            {
                "score": float(score),
                "span_id": row.get("span_id", idx),
                "paper_id": row.get("paper_id"),
                "title": row.get("title"),
                "text": row.get("text"),
            }
        )
    return results


def get_tool_spec() -> List[Dict[str, Any]]:
    """
    Return an OpenAI-style tool spec list describing available tools.

    Pass this to your LLM client as `tools=[...]` so it can choose when to
    call `search_spans`.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": "search_spans",
                "description": (
                    "Search scientific spans using TolBERT embeddings over "
                    "a corpus of papers and spans."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {
                            "type": "integer",
                            "default": 8,
                            "minimum": 1,
                            "maximum": 32,
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    ]


def llm_chat_with_tools(
    user_query: str,
    tools: List[Dict[str, Any]],
    tool_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Placeholder for an LLM that supports tool calls.

    In a real system you would:
    - Make an initial LLM call with `messages=[...]` and `tools=tools`.
    - If the model decides to call a tool, parse `tool_calls`.
    - Execute the tools, then make a follow-up call that includes tool outputs.

    For this example, we simulate a single `search_spans` tool call followed by
    a simple textual answer.
    """
    if tool_results is None:
        # First "step": request a tool call.
        return {
            "tool_calls": [
                {
                    "tool_name": "search_spans",
                    "arguments": {"query": user_query, "top_k": 8},
                }
            ],
            "final_answer": None,
        }

    # Second "step": we have tool_results and produce a final answer.
    spans = tool_results.get("search_spans", [])
    if not spans:
        final_answer = (
            "I could not find any spans relevant to your query in the corpus."
        )
    else:
        # Very naive summarization; replace with a real LLM call in practice.
        preview_texts = [
            f"- [span_id={s['span_id']}] {s.get('title')}: {s['text'][:200]}..."
            for s in spans[:5]
        ]
        final_answer = (
            "Here are some relevant spans I found using TolBERT:\n\n"
            + "\n".join(preview_texts)
        )

    return {"tool_calls": [], "final_answer": final_answer}


app = FastAPI(title="TolBERT Tool-Using LLM Agent Example")

brain: TolbertBrain | None = None
index = None
meta_rows: List[Dict[str, Any]] = []


@app.on_event("startup")
def _startup():
    global brain, index, meta_rows
    brain, index, meta_rows = load_brain_and_index()


@app.post("/agent", response_model=AgentResponse)
def agent_endpoint(req: AgentRequest) -> AgentResponse:
    """
    Simple 2-step agent loop:
    1) Ask the (simulated) LLM what tools to call.
    2) Execute `search_spans` and then ask the LLM for a final answer.
    """
    tools = get_tool_spec()

    # Step 1: ask LLM what tools to call
    first = llm_chat_with_tools(req.query, tools=tools)
    raw_tool_calls = first.get("tool_calls", [])

    tool_calls: List[ToolCall] = []
    tool_results: Dict[str, Any] = {}

    for call in raw_tool_calls:
        name = call["tool_name"]
        args = call["arguments"]
        if name == "search_spans":
            parsed = SearchSpansArgs(**args)
            results = tool_search_spans(
                brain=brain,
                index=index,
                meta_rows=meta_rows,
                query=parsed.query,
                top_k=parsed.top_k,
            )
            tool_calls.append(
                ToolCall(tool_name="search_spans", arguments=parsed.dict())
            )
            tool_results["search_spans"] = results

    # Step 2: ask LLM for final answer given tool results
    second = llm_chat_with_tools(
        req.query,
        tools=tools,
        tool_results=tool_results,
    )
    answer = second.get("final_answer", "")

    return AgentResponse(
        answer=answer,
        tool_calls=tool_calls,
        tool_results=tool_results,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8004)


