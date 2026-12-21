"""Helpers for HSM Visualiser API payloads from local training packages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from sdm.models.core.threshold import (
    RUN_THRESHOLDS_JSON,
    VALIDATION_SCORES_FILENAME,
    evaluate_threshold,
)


def _finite_unit_interval(value: Any) -> Optional[float]:
    """Return ``value`` as a float in ``[0, 1]``, or ``None`` if unusable."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if not 0.0 <= number <= 1.0:
        return None
    return number


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        return None
    return payload


def _published_cutoff_record(
    package_dir: Path,
    model_id: str,
) -> Optional[Dict[str, Any]]:
    """Load the per-package or run-level ``thresholds.json`` row for this model."""
    per_package = _read_json(package_dir / RUN_THRESHOLDS_JSON)
    if per_package is not None:
        return per_package

    run_payload = _read_json(package_dir.parent / RUN_THRESHOLDS_JSON)
    if run_payload is None:
        return None

    wanted = model_id.lower()
    for row in run_payload.get("models") or []:
        if isinstance(row, dict) and str(row.get("model_id", "")).lower() == wanted:
            return row

    thresholds = run_payload.get("thresholds") or {}
    if not isinstance(thresholds, Mapping):
        return None
    for key, value in thresholds.items():
        if str(key).lower() == wanted:
            return {"model_id": key, "threshold": value}
    return None


def held_out_threshold_metrics(
    package_dir: Path,
    *,
    model_id: Optional[str] = None,
    model_limited: bool = False,
) -> Dict[str, float]:
    """Held-out sensitivity and background share at the published cut-off.

    Uses the published cut-off from ``thresholds.json`` and scores from
    ``validation_scores.parquet`` via ``evaluate_threshold`` when both exist.
    ``thresholds.json`` ``heldout_caught`` fills ``presence_capture`` when
    scores are missing. Returns an empty dict when no published cut-off is
    available (including model-limited packages).
    """
    package_dir = Path(package_dir)
    resolved_id = model_id or package_dir.name
    if model_limited:
        return {}

    record = _published_cutoff_record(package_dir, resolved_id)
    if record is None:
        return {}
    if record.get("model_limited") or record.get("threshold") is None:
        return {}

    try:
        cutoff = float(record["threshold"])
    except (TypeError, ValueError, KeyError):
        return {}

    scores_path = package_dir / VALIDATION_SCORES_FILENAME
    if scores_path.is_file():
        frame = pd.read_parquet(scores_path)
        if {"class", "held_out_score"} <= set(frame.columns):
            presence = frame.loc[frame["class"] == 1, "held_out_score"].to_numpy(
                dtype=float
            )
            background = frame.loc[frame["class"] == 0, "held_out_score"].to_numpy(
                dtype=float
            )
            evaluated = evaluate_threshold(cutoff, presence, background)
            metrics: Dict[str, float] = {}
            presence_capture = _finite_unit_interval(evaluated["presence_capture"])
            background_suitable = _finite_unit_interval(
                evaluated["background_suitable"]
            )
            if presence_capture is not None:
                metrics["presence_capture"] = presence_capture
            if background_suitable is not None:
                metrics["background_suitable"] = background_suitable
            return metrics

    heldout_caught = _finite_unit_interval(record.get("heldout_caught"))
    if heldout_caught is None:
        return {}
    return {"presence_capture": heldout_caught}


def training_metrics_for_package(
    pkg: Mapping[str, Any],
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Copy ``package.json`` metrics and add held-out threshold stats when present."""
    metrics = dict(pkg.get("metrics") or {})
    if package_dir is None:
        return metrics
    extra = held_out_threshold_metrics(
        Path(package_dir),
        model_id=str(pkg.get("model_id") or Path(package_dir).name),
        model_limited=bool(pkg.get("model_limited", False)),
    )
    metrics.update(extra)
    return metrics


def model_metadata_from_package(
    pkg: Dict[str, Any],
    package_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Map training ``package.json`` (parsed dict) to API ``ModelMetadata``.

    When ``package_dir`` is given, ``training_metrics_json`` also includes
    held-out ``presence_capture`` and ``background_suitable`` if threshold
    artefacts next to the package can supply them. Existing metric keys are
    left unchanged when those artefacts are absent.
    """
    latin = pkg.get("latin_name", "")
    activity = pkg.get("activity_type", "")
    metrics = training_metrics_for_package(pkg, package_dir=package_dir)
    mean_auc = metrics.get("mean_cv_auc")

    return {
        "analysis": {
            "feature_band_names": list(pkg.get("feature_names") or []),
        },
        "card": {
            "title": f"{latin} — {activity}".strip(" —"),
            "summary": "MaxEnt (Sheffield Bats training package)",
            "version": str(pkg.get("schema_version", 1)),
            "primary_metric_type": "mean_cv_auc",
            "primary_metric_value": "" if mean_auc is None else str(mean_auc),
        },
        "extras": {
            "training_model_id": str(pkg.get("model_id", "")),
            "training_metrics_json": json.dumps(metrics, separators=(",", ":")),
            "training_maxent_config_json": json.dumps(
                pkg.get("maxent_config") or {}, separators=(",", ":")
            ),
            "training_package_json": json.dumps(pkg, separators=(",", ":")),
        },
    }
