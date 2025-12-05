from __future__ import annotations

"""
Utility script to introspect the installed `tolbert` package (and its sibling
`scripts` package from the tolbert repo) and write out a manifest of modules.

This is meant to answer:

    "What already exists in tolbert so I don't re‑implement it in tolbert-brain?"

Outputs
=======

By default we emit a simple JSON manifest with:

    {
      "tolbert_modules": ["tolbert.data", "tolbert.modeling", ...],
      "scripts_modules": ["scripts.build_codehierarchy_spans", ...]
    }

You can choose the output path and format via CLI flags.
"""

import argparse
import importlib
import inspect
import json
import pkgutil
from pathlib import Path
from typing import Any, Dict, List


def _walk_package_modules(pkg_name: str) -> List[str]:
    """
    Discover all submodules under a given top-level package.

    Returns fully-qualified module names like:
      - "tolbert.data"
      - "tolbert.modeling"
      - "scripts.build_codehierarchy_spans"
    """
    try:
        pkg = importlib.import_module(pkg_name)
    except Exception:
        return []

    modules: List[str] = []
    for _finder, name, _ispkg in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        modules.append(name)
    return sorted(set(modules))


def _describe_modules(module_names: List[str]) -> List[Dict[str, Any]]:
    """
    Best-effort, **lightweight** metadata for each discovered module.

    We intentionally keep this small so the manifest stays human-browsable.
    For each module we record:

      - ``name``: fully-qualified module name
      - ``file``: best-effort source file path (when available)
      - ``doc``: first line of the module docstring (when available)
      - ``import_error``: stringified error if the module could not be imported
    """
    details: List[Dict[str, Any]] = []
    for mod_name in module_names:
        info: Dict[str, Any] = {"name": mod_name}
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # pragma: no cover - defensive / environment specific
            info["import_error"] = repr(exc)
            details.append(info)
            continue

        # Where does this module live on disk?
        try:
            src = inspect.getsourcefile(mod) or inspect.getfile(mod)  # type: ignore[arg-type]
        except Exception:  # pragma: no cover - very defensive
            src = None
        if src is not None:
            info["file"] = src

        # First line of the docstring, if any.
        try:
            doc = inspect.getdoc(mod) or ""
        except Exception:  # pragma: no cover - extremely defensive
            doc = ""
        if doc:
            first_line = doc.strip().splitlines()[0].strip()
            info["doc"] = first_line

        details.append(info)

    return details


def capture_modules() -> Dict[str, Any]:
    """
    Capture module lists for `tolbert` and the optional `scripts` helper package.
    """
    out: Dict[str, List[str]] = {}

    tolbert_modules = _walk_package_modules("tolbert")
    out["tolbert_modules"] = tolbert_modules
    # Richer metadata for convenience / exploration.
    out["tolbert_module_details"] = _describe_modules(tolbert_modules)

    # The `scripts` package is exported by the tolbert repo (see its pyproject).
    scripts_modules = _walk_package_modules("scripts")
    if scripts_modules:
        out["scripts_modules"] = scripts_modules
        out["scripts_module_details"] = _describe_modules(scripts_modules)

    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Capture the set of installed tolbert (and scripts) modules to a manifest file.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="tolbert_modules_manifest.json",
        help="Output file path (JSON). Default: tolbert_modules_manifest.json in CWD.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    manifest = capture_modules()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    print(f"Wrote tolbert module manifest to {out_path}")


if __name__ == "__main__":
    main()



