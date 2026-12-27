"""Prepare static provider classification data; standard library, no modelling.

The CLI accepts the frozen v1 protocol only. Raw claims are read-only. Missing
features stay blank: training-only imputation belongs to the later model step.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from zoneinfo import ZoneInfo


APPROVED_PROTOCOL_SHA = "a72d4f9e330a4631e2a7f836529a7cf6f853ac5ca04d72265fa7adfa19d2685a"
LABEL_FILE = "Train-1542865627584.csv"
BENEFICIARY_FILE = "Train_Beneficiarydata-1542865627584.csv"
CLAIM_FILES = (("Train_Inpatientdata-1542865627584.csv", True),
               ("Train_Outpatientdata-1542865627584.csv", False))
DOCTOR_FIELDS = ("AttendingPhysician", "OperatingPhysician", "OtherPhysician")
FEATURES = (
    "claim_count", "inpatient_fraction", "unique_patient_count", "unique_physician_count",
    "reimbursement_sum", "reimbursement_mean", "reimbursement_std", "reimbursement_max",
    "deductible_sum", "deductible_mean", "deductible_missing_fraction",
    "claim_duration_mean", "claim_duration_std", "claim_duration_max",
    "claim_duration_missing_fraction", "attending_missing_fraction",
    "operating_missing_fraction", "other_physician_missing_fraction",
)
MISSING = {"", "na", "n/a", "nan", "none", "null"}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(required).issubset(header):
            raise ValueError(f"{path.name}: 列名重复或缺少必需列 {required}")
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name}:{line}: CSV列数与表头不一致")
            yield line, {field: row[field].strip() for field in required}


def missing(value):
    return value.casefold() in MISSING


def number(value, context):
    if missing(value):
        return None
    try:
        result = float(value)
    except ValueError as error:
        raise ValueError(f"{context}: 非空金额不是数值") from error
    if not math.isfinite(result):
        raise ValueError(f"{context}: 金额不是有限值")
    return result


def parse_date(value, context):
    if missing(value):
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"{context}: 日期应为YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{context}: 无效日期") from error


class Moments:
    """Online population moments, retaining missing versus genuine zero."""

    def __init__(self):
        self.n = 0
        self.total = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.maximum = None

    def add(self, value):
        if value is None:
            return
        self.n += 1
        self.total += value
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)
        self.maximum = value if self.maximum is None else max(value, self.maximum)

    def values(self):
        if not self.n:
            return (None, None, None, None)
        return self.total, self.mean, math.sqrt(max(0.0, self.m2 / self.n)), self.maximum


class ProviderClaims:
    def __init__(self):
        self.count = self.inpatient = 0
        self.patients = set()
        self.doctors = set()
        self.doctor_missing = [0, 0, 0]
        self.reimbursement = Moments()
        self.deductible = Moments()
        self.duration = Moments()

    def features(self):
        if not self.count:
            raise ValueError("有机构没有理赔；不得默默丢弃，需修订数据规则")
        rsum, rmean, rstd, rmax = self.reimbursement.values()
        dsum, dmean, _, _ = self.deductible.values()
        _, tmean, tstd, tmax = self.duration.values()
        values = (
            self.count, self.inpatient / self.count, len(self.patients), len(self.doctors),
            rsum, rmean, rstd, rmax, dsum, dmean, 1 - self.deductible.n / self.count,
            tmean, tstd, tmax, 1 - self.duration.n / self.count,
            *(n / self.count for n in self.doctor_missing),
        )
        if any(value is not None and not math.isfinite(value) for value in values):
            raise ValueError("聚合特征溢出或出现非有限值")
        return dict(zip(FEATURES, values))


def aggregate_claims(source, provider_ids, progress=print):
    """No label values enter feature aggregation or relationship construction."""
    patients = set()
    for line, row in rows(source[BENEFICIARY_FILE], ("BeneID",)):
        key = row["BeneID"]
        if missing(key) or key in patients:
            raise ValueError(f"{BENEFICIARY_FILE}:{line}: 患者ID空缺或重复")
        patients.add(key)
    aggregate = {provider: ProviderClaims() for provider in sorted(provider_ids)}
    patient_links, doctor_links = defaultdict(set), defaultdict(set)
    claim_ids = set()
    counts = {}
    missing_values = Counter()
    required = ("Provider", "BeneID", "ClaimID", "InscClaimAmtReimbursed",
                "DeductibleAmtPaid", "ClaimStartDt", "ClaimEndDt", *DOCTOR_FIELDS)
    for filename, inpatient in CLAIM_FILES:
        count = 0
        for line, row in rows(source[filename], required):
            context = f"{filename}:{line}"
            provider, patient, claim = (row[key] for key in ("Provider", "BeneID", "ClaimID"))
            if provider not in aggregate or patient not in patients:
                raise ValueError(f"{context}: 机构或患者连接键未匹配")
            if missing(claim) or claim in claim_ids:
                raise ValueError(f"{context}: 理赔ID空缺或重复（含跨文件）")
            claim_ids.add(claim)
            item = aggregate[provider]
            item.count += 1
            item.inpatient += int(inpatient)
            item.patients.add(patient)
            patient_links[patient].add(provider)
            for field, accumulator in (("InscClaimAmtReimbursed", item.reimbursement),
                                       ("DeductibleAmtPaid", item.deductible)):
                value = number(row[field], f"{context}/{field}")
                missing_values[field] += int(value is None)
                accumulator.add(value)
            start = parse_date(row["ClaimStartDt"], f"{context}/ClaimStartDt")
            end = parse_date(row["ClaimEndDt"], f"{context}/ClaimEndDt")
            if start is not None and end is not None:
                if end < start:
                    raise ValueError(f"{context}: 理赔结束日期早于开始日期")
                item.duration.add((end - start).days)
            else:
                missing_values["claim_duration"] += 1
            for role, field in enumerate(DOCTOR_FIELDS):
                doctor = row[field]
                if missing(doctor):
                    item.doctor_missing[role] += 1
                    missing_values[field] += 1
                else:
                    if not re.fullmatch(r"PHY\d+", doctor):
                        raise ValueError(f"{context}/{field}: 非空医生ID格式异常")
                    item.doctors.add(doctor)
                    doctor_links[doctor].add(provider)
            count += 1
            if count % 100000 == 0:
                progress(f"  {filename}：已处理 {count:,} 条理赔。")
        counts[filename] = count
        progress(f"  {filename}：完成，共 {count:,} 条。")
    features = {provider: item.features() for provider, item in aggregate.items()}
    return features, patient_links, doctor_links, {
        "beneficiary_rows": len(patients), "claim_rows": counts,
        "unique_claim_ids": len(claim_ids), "missing_values": dict(missing_values),
        "unmatched_keys": 0, "duplicate_claim_ids": 0,
    }


def project_relations(entity_links, indices):
    result = Counter()
    for providers in entity_links.values():
        for pair in combinations(sorted(indices[provider] for provider in providers), 2):
            result[pair] += 1
    return result


def stratified_holdout(labels, held_size, seed):
    """Largest-remainder class allocation then seeded, per-class shuffling.

    This is our stdlib algorithm, not sklearn.train_test_split. Tie allocation
    uses ascending class label; input IDs are sorted before every shuffle.
    """
    groups = defaultdict(list)
    for provider in sorted(labels):
        groups[labels[provider]].append(provider)
    n = len(labels)
    if len(groups) != 2 or not 0 < held_size < n:
        raise ValueError("分层划分需要两类标签及非空的两侧分区")
    floors = {label: len(ids) * held_size // n for label, ids in groups.items()}
    remainder_order = sorted(groups, key=lambda label: (
        -(len(groups[label]) * held_size % n), label))
    for label in remainder_order[:held_size - sum(floors.values())]:
        floors[label] += 1
    if any(not 0 < floors[label] < len(groups[label]) for label in groups):
        raise ValueError("样本太少，无法在两侧都保留各类标签")
    rng = random.Random(seed)
    held = set()
    for label in sorted(groups):
        ids = groups[label]
        rng.shuffle(ids)
        held.update(ids[:floors[label]])
    return ({p: labels[p] for p in sorted(labels) if p not in held},
            {p: labels[p] for p in sorted(held)})


def split_providers(labels, seed=42):
    train, temporary = stratified_holdout(labels, math.ceil(len(labels) * 3 / 10), seed)
    validation, test = stratified_holdout(temporary, math.ceil(len(temporary) / 2), seed)
    return {"train": train, "validation": validation, "test": test}


def prepare(protocol_path, output, data_dir=None, *,
            expected_protocol_sha=APPROVED_PROTOCOL_SHA, progress=print):
    protocol_path, output = Path(protocol_path), Path(output)
    if output.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output}")
    protocol_bytes = protocol_path.read_bytes()
    protocol_sha = hashlib.sha256(protocol_bytes).hexdigest()
    if protocol_sha != expected_protocol_sha:
        raise ValueError("规则文件与冻结的v1版本不一致；请先审核规则版本，不能静默运行")
    protocol = json.loads(protocol_bytes)
    if (protocol["protocol_version"] != "provider_classification_v1"
            or tuple(item["name"] for item in protocol["feature_whitelist"]["features"]) != FEATURES
            or protocol["split"]["seed"] != 42
            or protocol["split"]["ratios"] != {"train": .7, "validation": .15, "test": .15}):
        raise ValueError("准备程序只支持已审核的v1特征和划分规则")
    source = {}
    expected = {}
    for recorded_path, sha in protocol["data"]["source_sha256"].items():
        name = Path(recorded_path).name
        if name in source:
            raise ValueError("规则中的源文件名重复")
        source[name] = Path(data_dir) / name if data_dir is not None else Path(recorded_path)
        expected[name] = sha
    if set(source) != {LABEL_FILE, BENEFICIARY_FILE, *(name for name, _ in CLAIM_FILES)}:
        raise ValueError("源文件清单与v1规则不一致")
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "task": "provider_data_preparation_only",
              "python": sys.executable, "python_version": sys.version,
              "protocol_sha256": protocol_sha, "no_model_training": True}
    status_path = output / "run_status.json"
    write_json(status_path, status)
    try:
        progress("第1步：核对4个原始文件指纹及机构标签。")
        for name, path in source.items():
            if digest(path) != expected[name]:
                raise ValueError(f"{name}: 原始文件指纹已改变，中止准备")
        labels = {}
        for line, row in rows(source[LABEL_FILE], ("Provider", "PotentialFraud")):
            provider, target = row["Provider"], row["PotentialFraud"]
            if missing(provider) or provider in labels or target not in {"Yes", "No"}:
                raise ValueError(f"{LABEL_FILE}:{line}: 机构ID重复/空缺或标签异常")
            labels[provider] = int(target == "Yes")
        indices = {provider: i for i, provider in enumerate(sorted(labels))}
        progress("第2步：只按本机构理赔聚合18项特征，并提取无标签实体关系。")
        features, patient_links, doctor_links, quality = aggregate_claims(source, labels.keys(), progress)
        progress("第3步：构建两类机构关系，保留无邻居机构。")
        patient_edges = project_relations(patient_links, indices)
        doctor_edges = project_relations(doctor_links, indices)
        edge_union = patient_edges.keys() | doctor_edges.keys()
        connected = {node for pair in edge_union for node in pair}
        partitions = split_providers(labels)
        assignment = {p: split for split, members in partitions.items() for p in members}
        assert set(assignment) == set(labels)
        assert sum(map(len, partitions.values())) == len(labels)
        progress("第4步：保存机构划分、独立标签、特征和关系表。")
        write_csv(output / "nodes.csv", ["node_index", "Provider"],
                  ({"node_index": i, "Provider": p} for p, i in indices.items()))
        write_csv(output / "features.csv", ["node_index", *FEATURES],
                  ({"node_index": indices[p], **features[p]} for p in indices))
        write_csv(output / "splits.csv", ["node_index", "split"],
                  ({"node_index": indices[p], "split": assignment[p]} for p in indices))
        relation_fields = ["source_index", "target_index", "relation", "shared_entity_count", "adjacency_value"]
        write_csv(output / "relations.csv", relation_fields, (
            {"source_index": a, "target_index": b, "relation": name,
             "shared_entity_count": count, "adjacency_value": 1}
            for name, edges in (("shared_patient", patient_edges), ("shared_physician", doctor_edges))
            for (a, b), count in sorted(edges.items())
        ))
        for split, members in partitions.items():
            (output / split).mkdir()
            write_csv(output / split / "labels.csv", ["node_index", "target"],
                      ({"node_index": indices[p], "target": members[p]} for p in sorted(members)))
        (output / "protocol.json").write_bytes(protocol_bytes)
        write_json(output / "feature_schema.json", {
            "features": protocol["feature_whitelist"]["features"],
            "join_key_only": "node_index；Provider只在nodes.csv中用于回查，不能作为输入",
            "missing_representation": "空白单元格；原始聚合未填补或缩放",
            "preprocessing_next": "后续仅用训练区拟合填补/缩放参数",
            "label_mapping": {"No": 0, "Yes": 1},
            "graph_weight": "首轮采用adjacency_value=1；shared_entity_count只供核查或另行冻结的加权研究",
            "edge_storage": "无向边每种关系只存一次，source_index<target_index；无自环；同一节点对可有两种关系",
        })
        reverse = {i: p for p, i in indices.items()}
        quality["graph"] = {
            "nodes": len(indices), "shared_patient_edges": len(patient_edges),
            "shared_physician_edges": len(doctor_edges), "union_pairs": len(edge_union),
            "both_relation_pairs": len(patient_edges.keys() & doctor_edges.keys()),
            "isolated_nodes": len(indices) - len(connected),
            "cross_split_union_pairs": sum(assignment[reverse[a]] != assignment[reverse[b]]
                                           for a, b in edge_union),
            "cross_split_edges_retained": True,
        }
        quality["feature_missing_counts"] = {
            name: sum(item[name] is None for item in features.values()) for name in FEATURES
        }
        write_json(output / "quality_checks.json", quality)
        # Check again after parsing so a changing source cannot yield a completed run.
        for name, path in source.items():
            if digest(path) != expected[name]:
                raise ValueError(f"{name}: 准备过程中原始文件发生改变")
        output_hashes = {str(path.relative_to(output)): digest(path)
                         for path in sorted(output.rglob("*"))
                         if path.is_file() and path != status_path}
        manifest = {
            "task": "provider_classification_preparation", "protocol_sha256": protocol_sha,
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "python": sys.version, "dependency": "Python standard library only",
            "code_sha256": digest(Path(__file__)),
            "source_sha256": {str(source[name]): sha for name, sha in expected.items()},
            "feature_count": len(FEATURES), "nodes": len(labels),
            "split_algorithm": "stdlib_largest_remainder_two_stage_v1; sorted IDs/classes; random.Random(42) reinitialized per stage; temporary=ceil(0.3*N), test=ceil(0.5*temporary); allocation ties by class ascending",
            "split_counts": {split: {"providers": len(members),
                                    "positive": sum(members.values()),
                                    "negative": len(members) - sum(members.values())}
                             for split, members in partitions.items()},
            "graph_visibility": protocol["visibility"]["setting"],
            "provenance": protocol["data"]["provenance"],
            "evaluation_results": None, "preprocessing_fitted": False,
            "output_sha256": output_hashes,
        }
        write_json(output / "manifest.json", manifest)
        status["status"] = "completed"
        status["manifest_sha256"] = digest(output / "manifest.json")
        return manifest
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="机构级数据准备：不训练、不评价模型")
    parser.add_argument("--protocol", type=Path,
                        default=project / "research/protocols/provider_classification_v1.json")
    parser.add_argument("--data-dir", type=Path, help="只用于原始文件移动后的定位；仍严格核对内容指纹")
    parser.add_argument("--output", type=Path, help="必须为尚不存在的目录")
    args = parser.parse_args()
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    output = args.output or project / "outputs/provider_data_runs" / f"{timestamp}_v1_{uuid.uuid4().hex[:8]}"
    print(f"本次机构数据输出目录：{output}", flush=True)
    try:
        result = prepare(args.protocol, output, args.data_dir,
                         progress=lambda message: print(message, flush=True))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"准备未完成：{error}", file=sys.stderr)
        return 1
    print(f"\n完成：{result['nodes']} 家机构，{result['feature_count']} 项自身特征。", flush=True)
    for name, counts in result["split_counts"].items():
        print(f"{name}：{counts['providers']} 家（潜在欺诈 {counts['positive']}，其他 {counts['negative']}）", flush=True)
    print("只完成数据准备；没有训练、预测或测试性能。标签按区单独保存。", flush=True)
    print(f"完整记录：{output / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
