#!/usr/bin/env python3
"""Build merged catalog metadata payloads for held-out cut-off stats.

Prints nothing to the live catalog. Reads a saved ``GET /api/models`` JSON
dump and the training run that produced those published packages, then writes
one full ``metadata`` object per model. ``PUT`` those objects later if a
refresh is intended.

  uv run python scripts/refresh_catalog_threshold_metrics.py \\
    --catalog-json temp/hsm_metadata_refresh/catalog.json \\
    --models-dir path/to/published-run \\
    --output-dir temp/hsm_metadata_refresh/payloads
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sdm.utils.hsm_metadata import (
    catalog_row_for_training_model_id,
    merge_held_out_metrics_into_catalog_metadata,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog-json",
        type=Path,
        required=True,
        help="Saved JSON array from GET /api/models",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        required=True,
        help="Training run folder that produced the published packages",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for merged metadata JSON files (one per training_model_id)",
    )
    args = parser.parse_args()

    catalog = json.loads(args.catalog_json.read_text(encoding="utf-8"))
    if not isinstance(catalog, list):
        raise SystemExit("--catalog-json must be a JSON array of catalog rows")

    package_dirs = sorted(
        path.parent for path in args.models_dir.glob("*/package.json")
    )
    if not package_dirs:
        raise SystemExit(f"No */package.json files under {args.models_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for package_dir in package_dirs:
        pkg = json.loads((package_dir / "package.json").read_text(encoding="utf-8"))
        model_id = str(pkg.get("model_id") or package_dir.name)
        row = catalog_row_for_training_model_id(catalog, model_id)
        metadata = merge_held_out_metrics_into_catalog_metadata(row, package_dir)
        out_path = args.output_dir / f"{model_id}.metadata.json"
        out_path.write_text(
            json.dumps(metadata, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        written += 1
        catalog_id = row.get("id")
        print(f"{model_id}\t{catalog_id}\t{out_path}", file=sys.stderr)

    print(f"wrote {written} merged metadata payloads", file=sys.stderr)


if __name__ == "__main__":
    main()
