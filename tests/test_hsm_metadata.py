"""Held-out threshold stats on BatScape ``training_metrics_json`` export."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sdm.models.core.threshold import evaluate_threshold, write_run_thresholds
from sdm.utils.hsm_metadata import model_metadata_from_package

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

        metrics = _metrics_json(
            model_metadata_from_package(pkg, package_dir=pkg_dir)
        )
        assert "presence_capture" in metrics
        assert "background_suitable" in metrics
        assert 0.0 <= metrics["presence_capture"] <= 1.0
        assert 0.0 <= metrics["background_suitable"] <= 1.0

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
