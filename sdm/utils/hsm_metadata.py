"""Helpers for HSM Visualiser API payloads from local training packages."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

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


def catalog_published_cutoff(catalog_row: Mapping[str, Any]) -> Optional[float]:
    """Map cut-off stored on a live catalog row, if present."""
    metadata = catalog_row.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        return None
    aggregation = metadata.get("aggregation") or {}
    if not isinstance(aggregation, Mapping):
        return None
    threshold = aggregation.get("threshold") or {}
    if not isinstance(threshold, Mapping):
        return None
    value = threshold.get("value")
    if value is None:
        return None
    try:
        cutoff = float(value)
    except (TypeError, ValueError):
        return None
    if cutoff != cutoff:
        return None
    return cutoff


def held_out_threshold_metrics(
    package_dir: Path,
    *,
    model_id: Optional[str] = None,
    model_limited: bool = False,
    cutoff: Optional[float] = None,
) -> Dict[str, float]:
    """Held-out sensitivity and background share at the published cut-off.

    Uses the published cut-off from ``thresholds.json`` and scores from
    ``validation_scores.parquet`` via ``evaluate_threshold`` when both exist.
    ``thresholds.json`` ``heldout_caught`` fills ``presence_capture`` when
    scores are missing. Pass ``cutoff`` to score at a catalog map cut-off
    instead of ``thresholds.json``. Returns an empty dict when no published
    cut-off is available (including model-limited packages).
    """
    package_dir = Path(package_dir)
    resolved_id = model_id or package_dir.name
    if model_limited:
        return {}

    record = _published_cutoff_record(package_dir, resolved_id)
    heldout_caught = None
    if cutoff is None:
        if record is None:
            return {}
        if record.get("model_limited") or record.get("threshold") is None:
            return {}
        try:
            cutoff = float(record["threshold"])
        except (TypeError, ValueError, KeyError):
            return {}
        heldout_caught = record.get("heldout_caught")
    elif record is not None:
        heldout_caught = record.get("heldout_caught")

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

    if record is not None and heldout_caught is None:
        heldout_caught = record.get("heldout_caught")
    heldout_caught = _finite_unit_interval(heldout_caught)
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


def _catalog_extras(catalog_row: Mapping[str, Any]) -> Dict[str, Any]:
    metadata = catalog_row.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        return {}
    extras = metadata.get("extras") or {}
    if not isinstance(extras, Mapping):
        return {}
    return dict(extras)


def catalog_row_for_training_model_id(
    catalog: Sequence[Mapping[str, Any]],
    training_model_id: str,
) -> Mapping[str, Any]:
    """Return the unique catalog row whose extras.training_model_id matches."""
    wanted = str(training_model_id)
    matches = [
        row
        for row in catalog
        if str(_catalog_extras(row).get("training_model_id") or "") == wanted
    ]
    if not matches:
        raise KeyError(f"no catalog row with training_model_id {wanted!r}")
    if len(matches) > 1:
        raise ValueError(f"multiple catalog rows with training_model_id {wanted!r}")
    return matches[0]


def _load_package_json(package_dir: Path) -> Dict[str, Any]:
    payload = _read_json(Path(package_dir) / "package.json")
    if payload is None:
        raise FileNotFoundError(f"missing package.json in {package_dir}")
    return payload


def assert_run_matches_published_package(
    catalog_row: Mapping[str, Any],
    package_dir: Path,
) -> Dict[str, Any]:
    """Refuse a run folder that is not the package already cited on the catalog row."""
    package_dir = Path(package_dir)
    extras = _catalog_extras(catalog_row)
    training_model_id = str(extras.get("training_model_id") or "")
    if not training_model_id:
        raise ValueError("catalog row is missing extras.training_model_id")

    pkg = _load_package_json(package_dir)
    package_model_id = str(pkg.get("model_id") or package_dir.name)
    if package_model_id != training_model_id:
        raise ValueError(
            f"package model_id {package_model_id!r} does not match catalog "
            f"training_model_id {training_model_id!r}"
        )

    published_raw = extras.get("training_package_json")
    if not published_raw:
        raise ValueError("catalog row is missing extras.training_package_json")
    published = json.loads(published_raw)
    if not isinstance(published, dict):
        raise ValueError("catalog training_package_json is not an object")

    for key in ("model_id", "latin_name", "activity_type", "feature_names"):
        if published.get(key) != pkg.get(key):
            raise ValueError(
                f"run package {key} does not match the published catalog package"
            )

    published_metrics = published.get("metrics") or {}
    run_metrics = pkg.get("metrics") or {}
    for key in ("n_presence", "n_background", "n_cv_folds_total", "mean_cv_auc"):
        if key not in published_metrics:
            continue
        left = published_metrics.get(key)
        right = run_metrics.get(key)
        if isinstance(left, float) or isinstance(right, float):
            if left is None or right is None or abs(float(left) - float(right)) > 1e-12:
                raise ValueError(
                    f"run package metrics.{key} does not match the published catalog package"
                )
        elif left != right:
            raise ValueError(
                f"run package metrics.{key} does not match the published catalog package"
            )
    return pkg


def merge_held_out_metrics_into_catalog_metadata(
    catalog_row: Mapping[str, Any],
    package_dir: Path,
) -> Dict[str, Any]:
    """Copy live catalog metadata and add only the held-out cut-off metric keys.

    ``PUT /api/models/{id}`` replaces the whole ``metadata`` object. The returned
    payload keeps ``aggregation``, ``ecology``, ``taxon``, and
    ``analysis.serialized_model_path``. Existing ``training_metrics_json`` keys
    stay as published; only ``presence_capture`` and ``background_suitable`` are
    written when the same published run can supply them.
    """
    package_dir = Path(package_dir)
    pkg = assert_run_matches_published_package(catalog_row, package_dir)
    metadata = catalog_row.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError("catalog row is missing metadata")

    scores_path = package_dir / VALIDATION_SCORES_FILENAME
    if not scores_path.is_file():
        raise FileNotFoundError(
            f"{package_dir} has no {VALIDATION_SCORES_FILENAME}; "
            "refresh needs held-out scores from the published run"
        )

    cutoff = catalog_published_cutoff(catalog_row)
    scored = held_out_threshold_metrics(
        package_dir,
        model_id=str(pkg.get("model_id") or package_dir.name),
        model_limited=bool(pkg.get("model_limited", False)),
        cutoff=cutoff,
    )
    if not scored:
        raise ValueError(
            f"no held-out cut-off stats for {pkg.get('model_id')}; "
            "need a published cut-off and validation_scores.parquet from the same run"
        )

    merged = copy.deepcopy(dict(metadata))
    extras = dict(merged.get("extras") or {})
    metrics_raw = extras.get("training_metrics_json") or "{}"
    if isinstance(metrics_raw, str):
        metrics = json.loads(metrics_raw)
    else:
        metrics = dict(metrics_raw)
    if not isinstance(metrics, dict):
        raise ValueError("catalog extras.training_metrics_json is not an object")
    for key in ("presence_capture", "background_suitable"):
        if key in scored:
            metrics[key] = scored[key]
    extras["training_metrics_json"] = json.dumps(metrics, separators=(",", ":"))
    merged["extras"] = extras
    return merged
