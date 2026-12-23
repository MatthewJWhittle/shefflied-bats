"""Held-out threshold stats on BatScape ``training_metrics_json`` export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sdm.models.core.threshold import evaluate_threshold, write_run_thresholds
from sdm.utils.hsm_metadata import (
    catalog_row_for_training_model_id,
    merge_held_out_metrics_into_catalog_metadata,
    model_metadata_from_package,
)

EXISTING_METRIC_KEYS = (
    "mean_cv_auc",
    "std_cv_auc",
    "n_cv_folds_valid",
    "n_cv_folds_total",
    "n_presence",
    "n_background",
    "training_success",
)


def _package(
    *,
    model_id: str = "demo_species_roost",
    model_limited: bool = False,
) -> dict:
    return {
        "schema_version": 1,
        "identifier": "Demo species_Roost",
        "model_id": model_id,
        "latin_name": "Demo species",
        "activity_type": "Roost",
        "model_limited": model_limited,
        "feature_names": ["terrain_dtm"],
        "metrics": {
            "mean_cv_auc": 0.82,
            "std_cv_auc": 0.04,
            "n_cv_folds_valid": 5,
            "n_cv_folds_total": 5,
            "n_presence": 5,
            "n_background": 4,
            "training_success": True,
        },
        "artifacts": {"model_pickle": "model.pkl"},
    }


def _scores_frame() -> pd.DataFrame:
    rows = []
    presence = [0.2, 0.4, 0.6, 0.8, 1.0]
    background = [0.1, 0.3, 0.5, 0.7]
    idx = 0
    for i, score in enumerate(presence):
        rows.append(
            {
                "point_index": idx,
                "class": 1,
                "fold": i % 3,
                "held_out_score": score,
            }
        )
        idx += 1
    for i, score in enumerate(background):
        rows.append(
            {
                "point_index": idx,
                "class": 0,
                "fold": i % 3,
                "held_out_score": score,
            }
        )
        idx += 1
    return pd.DataFrame(rows)


def _metrics_json(meta: dict) -> dict:
    return json.loads(meta["extras"]["training_metrics_json"])


def _write_package_dir(
    tmp_path: Path,
    *,
    with_scores: bool,
    with_thresholds: bool,
    cutoff: float | None = 0.5,
    heldout_caught: float | None = 0.6,
    model_limited: bool = False,
) -> tuple[Path, dict]:
    pkg_dir = tmp_path / "demo_species_roost"
    pkg_dir.mkdir()
    pkg = _package(model_limited=model_limited)
    (pkg_dir / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
    if with_scores:
        _scores_frame().to_parquet(pkg_dir / "validation_scores.parquet", index=False)
    if with_thresholds:
        payload = {
            "rule": "pooled_oof_percentile",
            "model_id": "demo_species_roost",
            "threshold": cutoff,
            "heldout_caught": heldout_caught,
            "model_limited": model_limited,
        }
        (pkg_dir / "thresholds.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    return pkg_dir, pkg


class TestTrainingMetricsWithoutThresholdArtefacts:
    def test_dict_only_export_keeps_existing_keys(self) -> None:
        pkg = _package()
        metrics = _metrics_json(model_metadata_from_package(pkg))
        for key in EXISTING_METRIC_KEYS:
            assert key in metrics
            assert metrics[key] == pkg["metrics"][key]
        assert "presence_capture" not in metrics
        assert "background_suitable" not in metrics

    def test_package_dir_without_artefacts_is_backward_compatible(
        self, tmp_path: Path
    ) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=False, with_thresholds=False
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]
        assert "presence_capture" not in metrics
        assert "background_suitable" not in metrics


class TestTrainingMetricsWithThresholdArtefacts:
    def test_scores_and_cutoff_add_held_out_shares(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=True, with_thresholds=True
        )
        expected = evaluate_threshold(
            0.5,
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [0.1, 0.3, 0.5, 0.7],
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]
        assert metrics["presence_capture"] == pytest.approx(
            expected["presence_capture"]
        )
        assert metrics["background_suitable"] == pytest.approx(
            expected["background_suitable"]
        )
        assert metrics["presence_capture"] == pytest.approx(0.6)
        assert metrics["background_suitable"] == pytest.approx(0.5)

    def test_thresholds_json_only_fills_presence_capture(
        self, tmp_path: Path
    ) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path,
            with_scores=False,
            with_thresholds=True,
            cutoff=0.5,
            heldout_caught=0.6,
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        assert metrics["presence_capture"] == pytest.approx(0.6)
        assert "background_suitable" not in metrics
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]

    def test_run_level_thresholds_json_is_enough_with_scores(
        self, tmp_path: Path
    ) -> None:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        pkg_dir = run_dir / "demo_species_roost"
        pkg_dir.mkdir()
        pkg = _package()
        (pkg_dir / "package.json").write_text(json.dumps(pkg), encoding="utf-8")
        _scores_frame().to_parquet(
            pkg_dir / "validation_scores.parquet", index=False
        )
        write_run_thresholds(run_dir)
        (pkg_dir / "thresholds.json").unlink()

        run_payload = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
        cutoff = run_payload["thresholds"]["demo_species_roost"]
        expected = evaluate_threshold(
            cutoff,
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [0.1, 0.3, 0.5, 0.7],
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        assert metrics["presence_capture"] == pytest.approx(expected["presence_capture"])
        assert metrics["background_suitable"] == pytest.approx(
            expected["background_suitable"]
        )

    def test_scores_without_cutoff_keep_existing_keys(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=True, with_thresholds=False
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]
        assert "presence_capture" not in metrics
        assert "background_suitable" not in metrics

    def test_model_limited_omits_threshold_stats(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path,
            with_scores=True,
            with_thresholds=True,
            cutoff=None,
            heldout_caught=None,
            model_limited=True,
        )
        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        assert "presence_capture" not in metrics
        assert "background_suitable" not in metrics
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]


def _live_catalog_row(pkg: dict, *, cutoff: float = 0.5) -> dict:
    return {
        "id": "846ba14a-1481-4efc-ab1b-c7726927774c",
        "species": pkg["latin_name"],
        "activity": "Roosting",
        "metadata": {
            "aggregation": {
                "threshold": {
                    "value": cutoff,
                    "rule": "pooled_oof_percentile",
                }
            },
            "analysis": {
                "feature_band_names": list(pkg["feature_names"]),
                "serialized_model_path": "serialized_model.pkl",
            },
            "card": {"title": f"{pkg['latin_name']} — Roosting"},
            "ecology": {"activity": "Roosting"},
            "extras": {
                "training_model_id": pkg["model_id"],
                "training_metrics_json": json.dumps(
                    pkg["metrics"], separators=(",", ":")
                ),
                "training_package_json": json.dumps(pkg, separators=(",", ":")),
            },
            "taxon": {"latin_name": pkg["latin_name"]},
        },
    }


class TestCatalogMetadataMerge:
    def test_match_uses_training_model_id_not_activity_label(self) -> None:
        pkg = _package()
        row = _live_catalog_row(pkg)
        matched = catalog_row_for_training_model_id([row], pkg["model_id"])
        assert matched["id"] == row["id"]
        assert matched["activity"] == "Roosting"
        assert pkg["activity_type"] == "Roost"

    def test_merge_writes_only_new_metric_keys(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=True, with_thresholds=False
        )
        row = _live_catalog_row(pkg, cutoff=0.5)
        original = json.loads(json.dumps(row["metadata"]))
        merged = merge_held_out_metrics_into_catalog_metadata(row, pkg_dir)

        assert merged["aggregation"] == original["aggregation"]
        assert merged["ecology"] == original["ecology"]
        assert merged["taxon"] == original["taxon"]
        assert merged["analysis"]["serialized_model_path"] == "serialized_model.pkl"
        assert merged["analysis"] == original["analysis"]
        assert merged["card"] == original["card"]

        metrics = json.loads(merged["extras"]["training_metrics_json"])
        expected = evaluate_threshold(
            0.5,
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [0.1, 0.3, 0.5, 0.7],
        )
        for key in EXISTING_METRIC_KEYS:
            assert metrics[key] == pkg["metrics"][key]
        assert metrics["presence_capture"] == pytest.approx(expected["presence_capture"])
        assert metrics["background_suitable"] == pytest.approx(
            expected["background_suitable"]
        )
        assert set(metrics) == set(EXISTING_METRIC_KEYS) | {
            "presence_capture",
            "background_suitable",
        }
        assert merged["extras"]["training_model_id"] == pkg["model_id"]
        assert merged["extras"]["training_package_json"] == original["extras"][
            "training_package_json"
        ]

    def test_merge_refuses_a_different_run(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=True, with_thresholds=False
        )
        later = dict(pkg)
        later["metrics"] = dict(pkg["metrics"])
        later["metrics"]["mean_cv_auc"] = 0.91
        (pkg_dir / "package.json").write_text(json.dumps(later), encoding="utf-8")
        row = _live_catalog_row(pkg)
        with pytest.raises(ValueError, match="does not match the published catalog package"):
            merge_held_out_metrics_into_catalog_metadata(row, pkg_dir)

    def test_merge_requires_scores_from_the_published_run(self, tmp_path: Path) -> None:
        pkg_dir, pkg = _write_package_dir(
            tmp_path, with_scores=False, with_thresholds=True
        )
        row = _live_catalog_row(pkg)
        with pytest.raises(FileNotFoundError, match="validation_scores.parquet"):
            merge_held_out_metrics_into_catalog_metadata(row, pkg_dir)
