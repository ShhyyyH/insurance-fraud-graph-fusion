"""Handmade size and graph fixtures, with held-out target access blocked."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import diagnose_provider_size as size
from prepare_provider_data import FEATURES, digest, write_csv, write_json


class ProviderSizeChecks(unittest.TestCase):
    def fixture(self, project):
        data = project / "prepared"
        data.mkdir()
        fields = ["source_index", "target_index", "relation", "shared_entity_count", "adjacency_value"]
        edges = [(0, 1, "shared_patient", 2), (0, 2, "shared_patient", 5),
                 (0, 6, "shared_patient", 3), (6, 7, "shared_patient", 1),
                 (1, 5, "shared_physician", 4)]
        write_csv(data / "nodes.csv", ["node_index", "Provider"],
                  [{"node_index": i, "Provider": f"P{i:02d}"} for i in range(9)])
        write_csv(data / "splits.csv", ["node_index", "split"],
                  [{"node_index": i, "split": "train" if i < 5 else "validation" if i < 7 else "test"} for i in range(9)])
        (data / "train").mkdir()
        write_csv(data / "train/labels.csv", ["node_index", "target"],
                  [{"node_index": i, "target": int(i < 2)} for i in range(5)])
        write_csv(data / "relations.csv", fields, [dict(zip(fields, [a, b, r, n, "1"])) for a, b, r, n in edges])
        rows = []
        for i in range(9):
            # Non-training size values must not participate or even be parsed.
            row = {"node_index": i, **{f: "unused" if i >= 5 else 0 for f in FEATURES}}
            if i < 5:
                row.update(claim_count=[1, 1, 1, 5, 9][i], unique_patient_count=i + 1,
                           unique_physician_count="" if i == 4 else i)
            rows.append(row)
        write_csv(data / "features.csv", ["node_index", *FEATURES], rows)
        manifest = {"nodes": 9, "protocol_sha256": "fixture",
                    "split_counts": {"train": {"providers": 5, "positive": 2},
                                     "validation": {"providers": 2}, "test": {"providers": 2}},
                    "output_sha256": {name: digest(data / name) for name in
                                      ("nodes.csv", "splits.csv", "train/labels.csv", "relations.csv", "features.csv")}}
        write_json(data / "manifest.json", manifest)
        write_json(data / "run_status.json", {"status": "completed", "manifest_sha256": digest(data / "manifest.json")})
        source = Path(__file__).parent / "protocols/provider_train_size_diagnostics_v1.json"
        config = json.loads(source.read_text())
        base_target = project / config["base_protocol"]
        base_target.parent.mkdir(parents=True)
        base_target.write_bytes((Path(__file__).parent / "protocols/provider_train_relation_diagnostics_v1.json").read_bytes())
        path = project / "size.json"
        write_json(path, config)
        base = {"prepared_data": "prepared", "prepared_manifest_sha256": digest(data / "manifest.json"),
                "data_protocol_sha256": "fixture"}
        return path, base, data

    def test_tied_ranks_missing_and_constant_vectors(self):
        self.assertEqual(size.average_ranks([4, 1, 1, 2]), [4, 1.5, 1.5, 3])
        self.assertAlmostEqual(size.spearman([1, 1, 2, 3], [1, 2, 2, 4])["rho"], 5 / 6)
        self.assertAlmostEqual(size.spearman([1, 2, 3], [3, 2, 1])["rho"], -1)
        r = size.spearman([None, 2, 3], [1, 4, 5])
        self.assertEqual((r["n"], r["excluded_pairs"], r["rho"]), (2, 1, 1))
        self.assertEqual(size.spearman([1, 1], [0, 3])["undefined_reason"], "constant_size")
        self.assertEqual(size.spearman([1, 2], [0, 0])["undefined_reason"], "constant_graph_statistic")
        self.assertIsNone(size.spearman([], [])["rho"])
        with self.assertRaises(ValueError):
            size.spearman([1], [])

    def test_quintiles_keep_ties_empty_bands_and_exact_boundary_rule(self):
        cuts = size.quantile_cuts([1, 1, 1, 5, 9])
        self.assertEqual(cuts, [1, 1, 2.6, 5.8])
        self.assertEqual([size.size_band(v, cuts) for v in [1, 1, 1, 5, 9]], [1, 1, 1, 4, 5])
        self.assertEqual(size.size_band(2.6, cuts), 3)
        self.assertEqual(size.quantile_cuts([8]), [8, 8, 8, 8])

    def test_full_and_training_context_separate_and_isolates_retained(self):
        stats = size.graph_statistics(range(5), {"shared_patient": [(0, 1, 2), (0, 2, 5), (0, 6, 3)],
                                                "shared_physician": [(1, 5, 4)]})
        full = stats["shared_patient"]["full_static_context"]
        train = stats["shared_patient"]["train_induced"]
        self.assertEqual((full["neighbor_count"][0], full["shared_entity_pair_sum"][0]), (3, 10))
        self.assertEqual((train["neighbor_count"][0], train["shared_entity_pair_sum"][0]), (2, 7))
        self.assertEqual(full["neighbor_count"][4], 0)
        self.assertEqual(stats["shared_physician"]["train_induced"]["neighbor_count"][1], 0)
        with self.assertRaises(ValueError):
            size.graph_statistics([0, 1], {"shared_patient": [(0, 1, 1), (0, 1, 1)], "shared_physician": []})

    def test_edgeless_summary_accounts_for_missing_sizes_and_empty_strata(self):
        labels = {0: 0, 1: 1, 2: 0}
        sizes = {i: dict(zip(size.SIZE_FIELDS, [8, None if i == 0 else 2, 1])) for i in labels}
        report, points = size.describe(labels, sizes, {r: [] for r in size.RELATIONS})
        self.assertEqual(report["claim_count_band_counts"], {"1": 3, "2": 0, "3": 0, "4": 0, "5": 0})
        self.assertEqual(report["size_missing_counts"]["unique_patient_count"], 1)
        self.assertEqual(len(points), 12)
        all_group = report["stratified_summaries"][0]
        self.assertEqual((all_group["providers"], all_group["isolates"], all_group["coverage"]), (3, 3, 0))
        empty = next(x for x in report["stratified_summaries"] if x["claim_count_band"] == 2)
        self.assertIsNone(empty["coverage"])
        self.assertIsNone(empty["neighbor_count"]["mean"])
        for value in [-1, math.inf, math.nan, 1.5, None, 0]:
            bad = {**sizes, 0: {**sizes[0], "claim_count": value}}
            with self.subTest(value=value), self.assertRaises(ValueError):
                size.describe(labels, bad, {r: [] for r in size.RELATIONS})

    def test_pipeline_blocks_heldout_labels_and_hashes_all_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            path, base, data = self.fixture(project)
            output = project / "out"
            real_open = Path.open
            def guarded_open(p, *args, **kwargs):
                if "labels.csv" in p.name and p.parent.name != "train":
                    raise AssertionError("留出标签不允许打开")
                return real_open(p, *args, **kwargs)
            with patch.object(size, "load_relation_protocol", return_value=base), patch.object(Path, "open", guarded_open):
                report = size.run_diagnostics(path, project, output, expected_sha=digest(path))
            self.assertEqual(report["training_providers"], 5)
            self.assertEqual(report["positive_labels"], 2)
            self.assertEqual(report["size_missing_counts"]["unique_physician_count"], 1)
            self.assertEqual(len(report["correlations"]), 24)
            manifest = json.loads((output / "run_manifest.json").read_text())
            self.assertEqual(set(manifest["input_sha256"]), {"manifest.json", "run_status.json", "nodes.csv", "splits.csv", "train/labels.csv", "relations.csv", "features.csv"})
            for name, sha in manifest["output_sha256"].items():
                self.assertEqual(digest(output / name), sha)
            self.assertEqual(json.loads((output / "run_status.json").read_text())["status"], "completed")
            for key in ["test_labels_read", "validation_labels_read", "models_fitted"]:
                self.assertFalse(manifest[key])
            with self.assertRaises(FileExistsError):
                size.run_diagnostics(path, project, output, expected_sha=digest(path))

    def test_modified_features_rejected_before_output_and_check_only_makes_no_output(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            path, base, data = self.fixture(project)
            output = project / "out"
            with patch.object(size, "load_relation_protocol", return_value=base):
                result = size.run_diagnostics(path, project, output, expected_sha=digest(path), check_only=True)
                self.assertEqual(result["training_providers"], 5)
                self.assertFalse(output.exists())
                with (data / "features.csv").open("a") as stream:
                    stream.write("\n")
                with self.assertRaisesRegex(ValueError, "指纹"):
                    size.run_diagnostics(path, project, output, expected_sha=digest(path))
                self.assertFalse(output.exists())

    def test_protocol_tampering_and_incomplete_dependency_list_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path, _, _ = self.fixture(Path(folder))
            with self.assertRaisesRegex(ValueError, "冻结"):
                size.load_config(path, "incorrect")
            config = json.loads(path.read_text())
            config["code_dependencies_sha256"] = {}
            write_json(path, config)
            with self.assertRaisesRegex(ValueError, "依赖"):
                size.load_config(path, digest(path))


if __name__ == "__main__":
    unittest.main()
