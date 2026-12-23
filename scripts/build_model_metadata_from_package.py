#!/usr/bin/env python3
"""CLI: print one-line ``ModelMetadata`` JSON from a training ``package.json``.

Run from project root (after ``cd`` there) so ``sdm`` is importable:

  uv run python scripts/build_model_metadata_from_package.py path/to/package.json

When ``thresholds.json`` and/or ``validation_scores.parquet`` sit next to
``package.json`` (or in the parent run folder), ``training_metrics_json``
includes held-out ``presence_capture`` and ``background_suitable``. This
script prints adapter metadata for a new upload. It is not a safe catalog
refresh payload: ``PUT`` replaces the whole metadata object. Use
``scripts/refresh_catalog_threshold_metrics.py`` to merge the new keys into
live catalog rows.

Batch a whole run (one JSON object per line: ``model_id`` + ``metadata``):

  uv run python scripts/build_model_metadata_from_package.py --models-dir path/to/run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sdm.utils.hsm_metadata import model_metadata_from_package


def _metadata_for_package_json(package_json: Path) -> dict:
    pkg = json.loads(package_json.read_text(encoding="utf-8"))
    return model_metadata_from_package(pkg, package_dir=package_json.parent)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "package_json",
        type=Path,
        nargs="?",
        help="Path to package.json next to model.pkl",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        help=(
            "Training run folder containing {model_id}/package.json; "
            "print one {model_id, metadata} JSON object per line"
        ),
    )
    args = parser.parse_args()
    if args.models_dir is not None and args.package_json is not None:
        parser.error("pass either package.json or --models-dir, not both")
    if args.models_dir is None and args.package_json is None:
        parser.error("pass a package.json path or --models-dir")

    if args.models_dir is not None:
        package_paths = sorted(args.models_dir.glob("*/package.json"))
        if not package_paths:
            raise SystemExit(f"No */package.json files under {args.models_dir}")
        for package_json in package_paths:
            pkg = json.loads(package_json.read_text(encoding="utf-8"))
            row = {
                "model_id": pkg.get("model_id") or package_json.parent.name,
                "metadata": model_metadata_from_package(
                    pkg, package_dir=package_json.parent
                ),
            }
            json.dump(row, sys.stdout, separators=(",", ":"))
            sys.stdout.write("\n")
        return

    json.dump(
        _metadata_for_package_json(args.package_json),
        sys.stdout,
        separators=(",", ":"),
    )
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
