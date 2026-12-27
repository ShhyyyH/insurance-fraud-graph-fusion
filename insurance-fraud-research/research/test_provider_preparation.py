"""Hand-built correctness fixtures only; never a model-performance experiment."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from prepare_provider_data import (
    BENEFICIARY_FILE, CLAIM_FILES, DOCTOR_FIELDS, FEATURES, LABEL_FILE,
    digest, prepare, split_providers, write_csv,
)


class ProviderPreparationChecks(unittest.TestCase):
    def fixture(self, root):
        data = root / "raw"
        data.mkdir()
        providers = [f"PR{i:03}" for i in range(20)]
        write_csv(data / LABEL_FILE, ["Provider", "PotentialFraud"], [
            {"Provider": p, "PotentialFraud": "Yes" if i % 2 else "No"}
            for i, p in enumerate(providers)
        ])
        write_csv(data / BENEFICIARY_FILE, ["BeneID"],
                  [{"BeneID": f"B{i}"} for i in range(40)])
        header = ["Provider", "BeneID", "ClaimID", "InscClaimAmtReimbursed",
                  "DeductibleAmtPaid", "ClaimStartDt", "ClaimEndDt", *DOCTOR_FIELDS]
        for k, (name, _) in enumerate(CLAIM_FILES):
            claims = []
            for i, p in enumerate(providers):
                doctor = "PHY7" if i < 2 else f"PHY{100 + i}"
                if i == 19:
                    doctor = "NA"
                claims.append({
                    "Provider": p, "BeneID": "B0" if i == 1 and k == 0 else f"B{2*i+k}",
                    "ClaimID": f"CL{i}_{k}",
                    "InscClaimAmtReimbursed": "NA" if i == 2 else (10 if k == 0 else 30),
                    "DeductibleAmtPaid": "N/A" if k == 0 or i == 2 else 0,
                    "ClaimStartDt": "2009-01-01", "ClaimEndDt": "2009-01-01" if k == 0 else "2009-01-03",
                    "AttendingPhysician": doctor,
                    "OperatingPhysician": "NA" if k == 0 else doctor,
                    "OtherPhysician": "null",
                })
            write_csv(data / name, header, claims)
        original = Path(__file__).parent / "protocols/provider_classification_v1.json"
        protocol = json.loads(original.read_text(encoding="utf-8"))
        protocol["data"]["source_sha256"] = {
            str(path): digest(path) for path in sorted(data.glob("*.csv"))
        }
        protocol_path = root / "fixture_protocol.json"
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
        return protocol_path, data

    def prepare_fixture(self, protocol, output):
        # Only this in-process test API uses the known fixture fingerprint.
        # Production CLI has no protocol-fingerprint override.
        return prepare(protocol, output, expected_protocol_sha=digest(protocol), progress=lambda _: None)

    def read_csv(self, path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def refresh_fixture_hash(self, protocol, path):
        value = json.loads(protocol.read_text(encoding="utf-8"))
        value["data"]["source_sha256"][str(path)] = digest(path)
        protocol.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def test_complete_pipeline_known_moments_missing_zero_relations_and_label_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, data = self.fixture(root)
            source_before = {p.name: digest(p) for p in data.glob("*.csv")}
            output = root / "prepared"
            manifest = self.prepare_fixture(protocol, output)
            features = self.read_csv(output / "features.csv")
            self.assertEqual(set(features[0]), {"node_index", *FEATURES})
            first = features[0]
            for name, expected in {
                "claim_count": 2, "inpatient_fraction": .5,
                "unique_patient_count": 2, "unique_physician_count": 1,
                "reimbursement_sum": 40, "reimbursement_mean": 20,
                "reimbursement_std": 10, "reimbursement_max": 30,
                "deductible_sum": 0, "deductible_mean": 0, "deductible_missing_fraction": .5,
                "claim_duration_mean": 1, "claim_duration_std": 1, "claim_duration_max": 2,
                "claim_duration_missing_fraction": 0, "attending_missing_fraction": 0,
                "operating_missing_fraction": .5, "other_physician_missing_fraction": 1,
            }.items():
                self.assertAlmostEqual(float(first[name]), expected, msg=name)
            self.assertEqual(features[2]["reimbursement_sum"], "")
            self.assertEqual(features[2]["deductible_sum"], "")
            self.assertEqual(features[19]["unique_physician_count"], "0")
            edges = self.read_csv(output / "relations.csv")
            self.assertEqual(len(edges), 2)
            self.assertEqual({e["relation"] for e in edges}, {"shared_patient", "shared_physician"})
            self.assertTrue(all((e["source_index"], e["target_index"], e["shared_entity_count"]) == ("0", "1", "1") for e in edges))
            self.assertEqual(json.loads((output / "quality_checks.json").read_text())["graph"]["isolated_nodes"], 18)
            self.assertIsNone(manifest["evaluation_results"])
            self.assertFalse(manifest["preprocessing_fitted"])
            self.assertFalse((output / "labels.csv").exists())
            splits = [self.read_csv(output / name / "labels.csv") for name in ("train", "validation", "test")]
            self.assertEqual(sum(map(len, splits)), 20)
            self.assertEqual(len({row["node_index"] for rows in splits for row in rows}), 20)
            for name, expected in manifest["output_sha256"].items():
                self.assertEqual(digest(output / name), expected)
            self.assertEqual(source_before, {p.name: digest(p) for p in data.glob("*.csv")})
            with self.assertRaises(FileExistsError):
                self.prepare_fixture(protocol, output)

    def test_labels_cannot_change_features_or_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, data = self.fixture(root)
            a, b = root / "first", root / "flipped"
            self.prepare_fixture(protocol, a)
            path = data / LABEL_FILE
            labels = self.read_csv(path)
            for row in labels:
                row["PotentialFraud"] = "Yes" if row["PotentialFraud"] == "No" else "No"
            write_csv(path, ["Provider", "PotentialFraud"], reversed(labels))
            self.refresh_fixture_hash(protocol, path)
            self.prepare_fixture(protocol, b)
            for name in ("features.csv", "relations.csv", "nodes.csv"):
                self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())

    def test_split_reproducibility_exclusivity_and_expected_large_pool_counts(self):
        labels = {f"NO{i:04}": 0 for i in range(4904)}
        labels.update({f"YES{i:04}": 1 for i in range(506)})
        result = split_providers(labels)
        self.assertEqual(result, split_providers(dict(reversed(list(labels.items())))))
        self.assertEqual([len(result[p]) for p in ("train", "validation", "test")], [3787, 811, 812])
        self.assertEqual([sum(result[p].values()) for p in ("train", "validation", "test")], [354, 76, 76])
        self.assertEqual(len(set().union(*result.values())), len(labels))

    def test_source_changes_are_rejected_and_failed_run_is_visible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, data = self.fixture(root)
            path = data / CLAIM_FILES[0][0]
            path.write_bytes(path.read_bytes() + b"\n")
            output = root / "failed"
            with self.assertRaisesRegex(ValueError, "指纹"):
                self.prepare_fixture(protocol, output)
            self.assertEqual(json.loads((output / "run_status.json").read_text())["status"], "failed")
            self.assertFalse((output / "manifest.json").exists())

    def test_invalid_amount_dates_and_duplicate_claims_stop_preparation(self):
        for field, value in (("InscClaimAmtReimbursed", "inf"),
                             ("ClaimEndDt", "2008-12-31"),
                             ("ClaimEndDt", "2009-99-99"),
                             ("ClaimID", "CL1_0"),
                             ("Provider", "UNKNOWN")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                protocol, data = self.fixture(root)
                path = data / CLAIM_FILES[0][0]
                claims = self.read_csv(path)
                claims[0][field] = value
                write_csv(path, list(claims[0]), claims)
                self.refresh_fixture_hash(protocol, path)
                with self.assertRaises(ValueError):
                    self.prepare_fixture(protocol, root / "bad")

    def test_production_api_rejects_unapproved_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, _ = self.fixture(root)
            with self.assertRaisesRegex(ValueError, "冻结"):
                prepare(protocol, root / "bad", progress=lambda _: None)


if __name__ == "__main__":
    unittest.main()
