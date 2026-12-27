"""Correctness and isolation checks on tiny fixtures, not research results."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prepare_provider_data import FEATURES, digest, write_csv
from provider_baselines import (
    checked_rows, choose_threshold, fit_medians, impute, load_config,
    load_inputs, metrics, run_baselines,
)
import test_provider_preparation as preparation_fixtures


class ProviderBaselineChecks(unittest.TestCase):
    def fixture(self, root):
        project = root / "project"
        project.mkdir()
        helper = preparation_fixtures.ProviderPreparationChecks()
        preparation_protocol, _ = helper.fixture(project)
        prepared = project / "prepared"
        helper.prepare_fixture(preparation_protocol, prepared)
        config = json.loads((Path(__file__).parent / "protocols/provider_own_features_baselines_v1.json").read_text())
        config.update(prepared_data="prepared", prepared_manifest_sha256=digest(prepared / "manifest.json"),
                      data_protocol_sha256=digest(preparation_protocol))
        config_path = project / "fixture_baseline_protocol.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        return project, prepared, config_path

    def test_threshold_ties_keep_higher_cutoff_and_equal_scores_stay_together(self):
        self.assertEqual(choose_threshold([1, 0, 0, 1], [.9, .8, .7, .6]), .9)
        self.assertEqual(choose_threshold([1, 0], [.5, .5]), .5)
        self.assertGreater(choose_threshold([0, 0], [.8, .7]), .8)
        with self.assertRaises(ValueError):
            choose_threshold([1, 0], [.8, float("inf")])

    def test_known_ap_confusion_and_provider_budget_ties(self):
        result = metrics([1, 0, 0, 1], [.9, .8, .7, .6], ["A", "B", "C", "D"], .5)
        self.assertAlmostEqual(result["ap"], .75)
        self.assertAlmostEqual(result["roc_auc"], .5)
        self.assertEqual(result["confusion"], {"tp": 1, "fp": 0, "tn": 2, "fn": 1})
        self.assertEqual(result["top_budget"]["providers"], 2)
        tie = metrics([1, 0], [.5, .5], ["Z", "A"], .5)
        self.assertEqual(tie["top_budget"]["positives_found"], 0)

    def test_train_only_medians_and_all_missing_zero_preserve_feature_count(self):
        import numpy as np
        train = np.zeros((3, len(FEATURES)))
        train[:, 0] = [1, 3, np.nan]
        train[:, 1] = np.nan
        medians, empty = fit_medians(train)
        held_out = np.full((1, len(FEATURES)), 1e9)
        held_out[0, :2] = np.nan
        self.assertEqual(medians[0], 2)
        self.assertEqual(medians[1], 0)
        self.assertEqual(empty, [FEATURES[1]])
        transformed = impute(held_out, medians)
        self.assertEqual(transformed.shape, (1, 18))
        self.assertEqual(transformed[0, 0], 2)
        self.assertEqual(transformed[0, 1], 0)

    def test_forbidden_csv_is_rejected_before_opening(self):
        for name in ("test/labels.csv", "relations.csv", "../labels.csv"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "禁止"):
                checked_rows(Path("does-not-exist"), name, {}, {})

    def test_changed_feature_file_is_rejected_before_fitting(self):
        with tempfile.TemporaryDirectory() as directory:
            project, data, config_path = self.fixture(Path(directory))
            path = data / "features.csv"
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "指纹"):
                load_inputs(data, json.loads(config_path.read_text()))

    def test_unapproved_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, config_path = self.fixture(Path(directory))
            with self.assertRaisesRegex(ValueError, "冻结"):
                load_config(config_path)

    def test_tiny_pipeline_saves_predictions_before_validation_and_never_reads_test_or_graph(self):
        import joblib
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            project, data, config_path = self.fixture(Path(directory))
            output = project / "run"
            real_open = Path.open
            validation_opens = []

            def guarded_open(path, *args, **kwargs):
                if path in (data / "test/labels.csv", data / "relations.csv"):
                    raise AssertionError("基线错误地打开测试标签或图关系")
                if path == data / "validation/labels.csv":
                    self.assertTrue(all((output / name / "validation_scores.csv").is_file()
                                        for name in ("lr", "rf", "xgb")))
                    validation_opens.append(str(path))
                return real_open(path, *args, **kwargs)

            with patch.object(Path, "open", guarded_open):
                evaluation = run_baselines(config_path, project, output,
                                          expected_config_sha=digest(config_path), progress=lambda _: None)
            self.assertTrue(validation_opens)
            self.assertEqual(set(evaluation["models"]), {"lr", "rf", "xgb"})
            self.assertIsNone(evaluation["test_evaluation"])
            status = json.loads((output / "run_status.json").read_text())
            self.assertEqual(status["status"], "completed")
            self.assertFalse(status["test_labels_read"])
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertNotIn("test/labels.csv", manifest["input_sha256"])
            self.assertNotIn("relations.csv", manifest["input_sha256"])
            for name, expected in manifest["output_sha256"].items():
                self.assertEqual(digest(output / name), expected)
            config = json.loads(config_path.read_text())
            inputs = load_inputs(data, config)
            expected_medians, _ = fit_medians(inputs["matrix"][inputs["train_ids"]])
            val = impute(inputs["matrix"][inputs["validation_ids"]], expected_medians)
            for name in ("lr", "rf", "xgb"):
                bundle = joblib.load(output / name / "model.joblib")
                self.assertEqual(bundle["feature_order"], list(FEATURES))
                np.testing.assert_allclose(bundle["medians"], expected_medians)
                with (output / name / "validation_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                    scores = [float(row["score"]) for row in csv.DictReader(stream)]
                matrix = bundle["scaler"].transform(val) if bundle["scaler"] is not None else val
                replay = bundle["classifier"].predict_proba(matrix)[:, 1]
                np.testing.assert_allclose(replay, scores)
            with self.assertRaises(FileExistsError):
                run_baselines(config_path, project, output, expected_config_sha=digest(config_path))


if __name__ == "__main__":
    unittest.main()
