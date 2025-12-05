from __future__ import annotations

"""
Remap joint span node_paths to **per-level contiguous class indices**.

Why?
=====
`tolbert.data.TreeOfLifeDataset` currently uses the integers in `node_path`
directly as classification targets. `TOLBERTConfig.level_sizes[level]` gives
the number of classes at that level, so targets must lie in `[0, C_level - 1]`.

Our joint ontology builder (`scripts.build_joint_code_paper_tol`) produces
global `node_id` values shared across all levels, which are not guaranteed to
be in `[0, level_sizes[level])` for a given level index in `node_path`.

This script fixes that by:
  - scanning the joint span files,
  - for each **position** ℓ in `node_path` (ℓ >= 1), collecting all node_ids
    that ever appear at that position,
  - assigning them consecutive indices `0..(num_ids_at_position-1)`,
  - rewriting `node_path` so that entry ℓ stores this per-position index
    instead of the original global node_id.

The resulting span files are compatible with:
  - `level_sizes[level] >= num_unique_ids_seen_at_position[level]`,
  - `TreeOfLifeDataset` + `TOLBERT` classification heads, since all labels
    are now guaranteed to lie in `[0, C_level)` for the levels we actually use.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List


def _build_per_position_id_maps(spans_paths: List[Path]) -> Dict[int, Dict[int, int]]:
    """
    Build mapping:
        level_index (position in node_path) -> {old_node_id -> new_local_index}

    We infer the mapping purely from what appears in the span files, so it
    matches exactly the labels TreeOfLifeDataset will see.
    """
    ids_by_pos: Dict[int, set[int]] = {}
    for path in spans_paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                node_path = obj.get("node_path")
                if not isinstance(node_path, list):
                    continue
                for level_idx, node_id in enumerate(node_path):
                    if level_idx == 0:
                        # Skip root
                        continue
                    try:
                        nid = int(node_id)
                    except Exception:
                        continue
                    ids_by_pos.setdefault(level_idx, set()).add(nid)

    level_maps: Dict[int, Dict[int, int]] = {}
    for level_idx, ids in ids_by_pos.items():
        sorted_ids = sorted(ids)
        level_maps[level_idx] = {old_id: idx for idx, old_id in enumerate(sorted_ids)}
    return level_maps


def _remap_spans(
    spans_in: Path,
    spans_out: Path,
    level_maps: Dict[int, Dict[int, int]],
) -> None:
    """
    Rewrite node_path entries so that at position `level` (1-based) we use the
    per-level remapped id.
    """
    spans_out.parent.mkdir(parents=True, exist_ok=True)
    with spans_in.open("r", encoding="utf-8") as fin, spans_out.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue

            path = obj.get("node_path")
            if not isinstance(path, list) or not path:
                fout.write(json.dumps(obj) + "\n")
                continue

            new_path: List[int] = []
            for level_idx, node_id in enumerate(path):
                try:
                    node_id_int = int(node_id)
                except Exception:
                    new_path.append(node_id)
                    # Root: keep as-is (usually 0).
                    continue

                if level_idx == 0:
                    # Root: keep as-is (usually 0).
                    new_path.append(node_id_int)
                    continue
                # Dataset treats path position as the level index.
                level_map = level_maps.get(level_idx)
                if level_map is None:
                    # No mapping for this level; keep original.
                    new_path.append(node_id_int)
                    continue
                new_id = level_map.get(node_id_int)
                if new_id is None:
                    # Unknown id at this level; keep original for now.
                    new_path.append(node_id_int)
                else:
                    new_path.append(new_id)

            obj["node_path"] = new_path
            fout.write(json.dumps(obj) + "\n")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Remap joint span node_paths to per-level contiguous class indices "
            "compatible with TOLBERT level_sizes."
        )
    )
    ap.add_argument(
        "--nodes",
        type=str,
        required=True,
        help="Joint nodes.jsonl produced by build_joint_code_paper_tol.",
    )
    ap.add_argument(
        "--code_spans_in",
        type=str,
        required=True,
        help="Input code spans JSONL (joint, before remapping).",
    )
    ap.add_argument(
        "--paper_spans_in",
        type=str,
        required=True,
        help="Input paper spans JSONL (joint, before remapping).",
    )
    ap.add_argument(
        "--code_spans_out",
        type=str,
        required=True,
        help="Output code spans JSONL (joint, remapped).",
    )
    ap.add_argument(
        "--paper_spans_out",
        type=str,
        required=True,
        help="Output paper spans JSONL (joint, remapped).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    code_in = Path(args.code_spans_in)
    paper_in = Path(args.paper_spans_in)
    code_out = Path(args.code_spans_out)
    paper_out = Path(args.paper_spans_out)

    if not code_in.is_file():
        raise FileNotFoundError(f"code_spans_in does not exist or is not a file: {code_in}")
    if not paper_in.is_file():
        raise FileNotFoundError(f"paper_spans_in does not exist or is not a file: {paper_in}")

    level_maps = _build_per_position_id_maps([code_in, paper_in])

    _remap_spans(code_in, code_out, level_maps)
    _remap_spans(paper_in, paper_out, level_maps)


if __name__ == "__main__":
    main()


