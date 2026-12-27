"""Train-label-only descriptive graph diagnosis; no models or held-out labels.

Mixing uses the training induced graph. Full static graph edges are used only
for training-node degree/coverage. No unknown endpoint is assigned label zero.
Newman categorical assortativity is computed with exact rational arithmetic.
"""

import argparse
import csv
import json
import math
import statistics
import sys
import uuid
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_provider_data import digest, write_csv, write_json


APPROVED_DIAGNOSTIC_SHA = "8c3560c7437d83c67efe3aa19137d540642dad10face4ae429472e1bc3828d42"
ALLOWED_CSV = {"nodes.csv", "splits.csv", "train/labels.csv", "relations.csv"}
RELATIONS = ("shared_patient", "shared_physician")
STRENGTH_BINS = (("all", 1, None), ("one", 1, 1), ("two_to_four", 2, 4), ("five_plus", 5, None))


def load_protocol(path, expected_sha=APPROVED_DIAGNOSTIC_SHA):
    if digest(path) != expected_sha:
        raise ValueError("训练关系诊断规则不匹配冻结版本")
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config["version"] != "provider_train_relation_diagnostics_v1"
            or config["relations"] != list(RELATIONS)
            or set(config["input_csv_whitelist"]) != ALLOWED_CSV
            or [(b["id"], b["min"], b["max"]) for b in config["strength_bins"]] != list(STRENGTH_BINS)):
        raise ValueError("诊断规则版本、输入白名单或强度分档异常")
    if digest(Path(__file__).with_name("prepare_provider_data.py")) != config["helper_sha256"]:
        raise ValueError("共享读写辅助程序已改变，需先审核版本")
    return config


def checked_csv(data, name, manifest, accessed):
    if name not in ALLOWED_CSV:
        raise ValueError(f"诊断入口禁止读取：{name}")
    path = data / name
    expected = manifest["output_sha256"][name]
    if digest(path) != expected:
        raise ValueError(f"{name}指纹不匹配准备记录")
    accessed[name] = expected
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(set(header)) != len(header):
            raise ValueError(f"{name}列名重复")
        result = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in result):
        raise ValueError(f"{name}存在列数不一致的行")
    return header, result


def indexed_csv(data, name, expected_fields, manifest, accessed):
    header, rows = checked_csv(data, name, manifest, accessed)
    if set(header) != set(expected_fields):
        raise ValueError(f"{name}列名异常")
    result = {}
    for row in rows:
        index = int(row["node_index"])
        if index < 0 or index in result:
            raise ValueError(f"{name}节点索引重复或为负")
        result[index] = row
    return result


def load_inputs(project, config):
    data = Path(project) / config["prepared_data"]
    if digest(data / "manifest.json") != config["prepared_manifest_sha256"]:
        raise ValueError("指定数据准备记录指纹不一致")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((data / "run_status.json").read_text(encoding="utf-8"))
    if (status["status"] != "completed"
            or status["manifest_sha256"] != config["prepared_manifest_sha256"]
            or manifest["protocol_sha256"] != config["data_protocol_sha256"]):
        raise ValueError("数据准备未完成或规则版本不一致")
    accessed = {"manifest.json": digest(data / "manifest.json"), "run_status.json": digest(data / "run_status.json")}
    nodes = indexed_csv(data, "nodes.csv", ["node_index", "Provider"], manifest, accessed)
    splits = indexed_csv(data, "splits.csv", ["node_index", "split"], manifest, accessed)
    if (set(nodes) != set(range(manifest["nodes"])) or set(splits) != set(nodes)
            or len({row["Provider"] for row in nodes.values()}) != len(nodes)
            or set(row["split"] for row in splits.values()) != {"train", "validation", "test"}):
        raise ValueError("节点或分区未完整对齐")
    for split, counts in manifest["split_counts"].items():
        if sum(row["split"] == split for row in splits.values()) != counts["providers"]:
            raise ValueError("分区人数与准备记录不一致")
    train_nodes = {i for i, row in splits.items() if row["split"] == "train"}
    labels = indexed_csv(data, "train/labels.csv", ["node_index", "target"], manifest, accessed)
    if set(labels) != train_nodes or any(row["target"] not in {"0", "1"} for row in labels.values()):
        raise ValueError("训练标签的节点范围或取值异常")
    labels = {i: int(row["target"]) for i, row in labels.items()}
    if set(labels.values()) != {0, 1} or sum(labels.values()) != manifest["split_counts"]["train"]["positive"]:
        raise ValueError("训练标签类别或计数异常")
    fields = ["source_index", "target_index", "relation", "shared_entity_count", "adjacency_value"]
    header, rows = checked_csv(data, "relations.csv", manifest, accessed)
    if header != fields:
        raise ValueError("关系表表头异常")
    edges = {relation: [] for relation in RELATIONS}
    seen = {relation: set() for relation in RELATIONS}
    for row in rows:
        a, b, shared = int(row["source_index"]), int(row["target_index"]), int(row["shared_entity_count"])
        relation = row["relation"]
        if (not 0 <= a < b < len(nodes) or relation not in edges or shared < 1
                or row["adjacency_value"] != "1"):
            raise ValueError("关系端点、共享计数或二元邻接异常")
        if (a, b) in seen[relation]:
            raise ValueError("同一关系中存在重复节点对")
        seen[relation].add((a, b))
        edges[relation].append((a, b, shared))
    return data, labels, edges, accessed


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    position = .9 * (len(values) - 1)
    left, right = math.floor(position), math.ceil(position)
    p90 = values[left] + (values[right] - values[left]) * (position - left)
    return {"n": len(values), "mean": statistics.fmean(values),
            "median": statistics.median(values), "p90": p90, "max": values[-1]}


def coverage_profiles(labels, degrees):
    profiles = {}
    for group in ("all", "0", "1"):
        ids = [i for i in sorted(labels) if group == "all" or labels[i] == int(group)]
        degree = [degrees[i] for i in ids]
        covered = sum(d > 0 for d in degree)
        profiles[group] = {"providers": len(ids), "with_neighbors": covered,
                           "isolated": len(ids) - covered,
                           "coverage": covered / len(ids) if ids else None,
                           "degree": distribution(degree)}
    return profiles


def mixing_metrics(labels, edges):
    """Descriptive undirected mixing; all edge endpoints must be labelled."""
    n = len(labels)
    if n < 2 or any(label not in {0, 1} for label in labels.values()):
        raise ValueError("混合统计需要至少两个具有二元标签的训练节点")
    n1, n0 = sum(labels.values()), n - sum(labels.values())
    counts = {"11": 0, "01": 0, "00": 0}
    degree, positive_neighbors = Counter(), Counter()
    seen = set()
    for a, b, _ in edges:
        if a not in labels or b not in labels or a >= b or (a, b) in seen:
            raise ValueError("标签混合统计只接受去重的训练内无向边")
        seen.add((a, b))
        key = "11" if labels[a] == labels[b] == 1 else "00" if labels[a] == labels[b] == 0 else "01"
        counts[key] += 1
        degree[a] += 1
        degree[b] += 1
        positive_neighbors[a] += labels[b]
        positive_neighbors[b] += labels[a]
    m = len(seen)
    uniform = {"11": Fraction(n1 * (n1 - 1), n * (n - 1)),
               "01": Fraction(2 * n1 * n0, n * (n - 1)),
               "00": Fraction(n0 * (n0 - 1), n * (n - 1))}
    expected_h = uniform["11"] + uniform["00"]
    h = Fraction(counts["11"] + counts["00"], m) if m else None
    adjusted_uniform = (h - expected_h) / (1 - expected_h) if h is not None and expected_h != 1 else None
    stubs1, stubs0 = 2 * counts["11"] + counts["01"], 2 * counts["00"] + counts["01"]
    a1 = Fraction(stubs1, 2 * m) if m else None
    endpoint_h = a1 ** 2 + (1 - a1) ** 2 if a1 is not None else None
    r = (h - endpoint_h) / (1 - endpoint_h) if endpoint_h is not None and endpoint_h != 1 else None
    node_means = {}
    for label in (0, 1):
        values = [positive_neighbors[i] / degree[i] for i in labels if labels[i] == label and degree[i] > 0]
        node_means[str(label)] = {"nonisolated_providers": len(values),
                                  "node_equal_mean_positive_neighbor_fraction": statistics.fmean(values) if values else None,
                                  "undefined_reason": None if values else "no_nonisolated_train_nodes_of_this_label"}
    as_float = lambda value: float(value) if value is not None else None
    return {
        "train_nodes": n, "positive_nodes": n1, "positive_prevalence": n1 / n,
        "edges": m, "pair_counts": counts,
        "uniform_label_chance_expected_counts": {key: float(value * m) for key, value in uniform.items()},
        "same_label_fraction": as_float(h), "uniform_label_chance_same_label_fraction": float(expected_h),
        "uniform_chance_adjusted_agreement": as_float(adjusted_uniform),
        "positive_positive_lift_vs_uniform": float(Fraction(counts["11"], 1) / (uniform["11"] * m)) if uniform["11"] * m else None,
        "positive_endpoint_fraction": as_float(a1),
        "endpoint_chance_same_label_fraction": as_float(endpoint_h), "newman_attribute_r": as_float(r),
        "positive_neighbor_fraction_given_positive_endpoint": 2 * counts["11"] / stubs1 if stubs1 else None,
        "positive_neighbor_fraction_given_negative_endpoint": counts["01"] / stubs0 if stubs0 else None,
        "node_equal_neighbor_fractions": node_means,
        "covered_nodes": {"all": len(degree), "1": sum(labels[i] == 1 for i in degree), "0": sum(labels[i] == 0 for i in degree)},
        "undefined_reasons": {"same_label_fraction": "no_edges" if not m else None,
                              "newman_attribute_r": "no_edges" if not m else "only_one_label_has_edge_endpoints" if endpoint_h == 1 else None,
                              "uniform_chance_adjusted_agreement": "no_edges" if not m else "only_one_label_in_train" if expected_h == 1 else None,
                              "positive_neighbor_fraction_given_positive_endpoint": None if stubs1 else "no_positive_label_edge_endpoints",
                              "positive_neighbor_fraction_given_negative_endpoint": None if stubs0 else "no_negative_label_edge_endpoints",
                              "positive_positive_lift_vs_uniform": "no_edges" if not m else "fewer_than_two_positive_train_nodes" if n1 < 2 else None},
    }


def diagnose(labels, edges):
    if set(edges) != set(RELATIONS):
        raise ValueError("需要两种独立关系清单")
    report = {}
    for relation in RELATIONS:
        full_degree, inner_degree = Counter(), Counter()
        train_edges = []
        cross = other = 0
        for a, b, shared in edges[relation]:
            if a in labels:
                full_degree[a] += 1
            if b in labels:
                full_degree[b] += 1
            if a in labels and b in labels:
                train_edges.append((a, b, shared))
                inner_degree[a] += 1
                inner_degree[b] += 1
            elif a in labels or b in labels:
                cross += 1
            else:
                other += 1
        bins = {}
        for name, minimum, maximum in STRENGTH_BINS:
            selected = [(a, b, count) for a, b, count in train_edges if count >= minimum and (maximum is None or count <= maximum)]
            bins[name] = mixing_metrics(labels, selected)
        report[relation] = {"full_graph_edges": len(edges[relation]), "train_train_edges": len(train_edges),
                            "train_to_unlabelled_context_edges": cross, "context_only_edges": other,
                            "full_context_train_target_coverage": coverage_profiles(labels, full_degree),
                            "train_induced_coverage": coverage_profiles(labels, inner_degree), "strength_bins": bins}
    return report


def run_diagnostics(protocol_path, project, output, *, expected_sha=APPROVED_DIAGNOSTIC_SHA):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config = load_protocol(protocol_path, expected_sha)
    data, labels, edges, accessed = load_inputs(project, config)
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run_status.json"
    status = {"status": "running", "train_labels_only": True, "validation_labels_read": False,
              "test_labels_read": False, "models_fitted": 0}
    write_json(status_path, status)
    try:
        report = {"task": "descriptive_training_relation_diagnosis", "training_providers": len(labels),
                  "positive_labels": sum(labels.values()), "positive_prevalence": sum(labels.values()) / len(labels),
                  "relations": diagnose(labels, edges), "interpretation": config["interpretation"],
                  "mixing_definitions": config["mixing_definitions"], "sources": config["sources"]}
        (output / "protocol.json").write_bytes(Path(protocol_path).read_bytes())
        write_json(output / "diagnosis.json", report)
        rows = []
        for relation, result in report["relations"].items():
            for strength, values in result["strength_bins"].items():
                rows.append({"relation": relation, "strength": strength, "train_edges": values["edges"],
                             **{f"pairs_{key}": value for key, value in values["pair_counts"].items()},
                             "same_label_fraction": values["same_label_fraction"],
                             "uniform_chance_same_label_fraction": values["uniform_label_chance_same_label_fraction"],
                             "endpoint_chance_same_label_fraction": values["endpoint_chance_same_label_fraction"],
                             "newman_attribute_r": values["newman_attribute_r"],
                             "positive_positive_lift_vs_uniform": values["positive_positive_lift_vs_uniform"],
                             "positive_nodes_with_neighbors_in_bin": values["covered_nodes"]["1"]})
        write_csv(output / "mixing_summary.csv", list(rows[0]), rows)
        for name, sha in accessed.items():
            if digest(data / name) != sha:
                raise ValueError(f"{name}在诊断过程中改变")
        if digest(protocol_path) != expected_sha:
            raise ValueError("诊断规则在运行过程中改变")
        hashes = {str(path.relative_to(output)): digest(path) for path in sorted(output.iterdir())
                  if path.is_file() and path != status_path}
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "protocol_sha256": digest(protocol_path), "prepared_data": str(data), "input_sha256": accessed,
            "code_sha256": {Path(__file__).name: digest(Path(__file__)), "prepare_provider_data.py": config["helper_sha256"]},
            "output_sha256": hashes, "validation_labels_read": False, "test_labels_read": False, "models_fitted": 0,
        })
        status["status"] = "completed"
        return report
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="训练区关系诊断：不训练、不读取验证或测试标签")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_train_relation_diagnostics_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="只核对输入，不计算标签混合诊断")
    args = parser.parse_args()
    try:
        if args.check_only:
            config = load_protocol(args.protocol)
            _, labels, edges, _ = load_inputs(project, config)
            print(f"就绪：训练区{len(labels)}家机构，关系表两类；未计算混合诊断，未读验证/测试标签。")
            return 0
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        output = args.output or project / "outputs/provider_relation_diagnostics" / f"{stamp}_train_v1_{uuid.uuid4().hex[:8]}"
        print(f"本次训练关系诊断目录：{output}", flush=True)
        report = run_diagnostics(args.protocol, project, output)
        print(f"训练机构：{report['training_providers']}；潜在欺诈标注：{report['positive_labels']}（{report['positive_prevalence']:.2%}）。")
        for relation, result in report["relations"].items():
            full = result["full_context_train_target_coverage"]
            inner = result["train_induced_coverage"]
            print(f"\n{relation}：全图上下文覆盖训练机构 {full['all']['with_neighbors']}/{full['all']['providers']}；训练内覆盖 {inner['all']['with_neighbors']}/{inner['all']['providers']}。")
            for label in ("1", "0"):
                print(f"  标签{label}：全图覆盖 {full[label]['with_neighbors']}/{full[label]['providers']}，训练内覆盖 {inner[label]['with_neighbors']}/{inner[label]['providers']}。")
            print("强度档 训练内边数 11/01/00 同类边比例 类别机会基准 边端机会基准 r")
            fmt = lambda value: "不可计算" if value is None else f"{value:.4f}"
            for strength, values in result["strength_bins"].items():
                pair = values["pair_counts"]
                print(f"{strength} {values['edges']} {pair['11']}/{pair['01']}/{pair['00']} " + " ".join(fmt(values[key]) for key in ("same_label_fraction", "uniform_label_chance_same_label_fraction", "endpoint_chance_same_label_fraction", "newman_attribute_r")))
        print("\n11=两端潜在欺诈标注，01=异类，00=两端其他标注；混合统计只用两端都在训练区的边。")
        print("r扣除边端类别边际比例的机会项；描述性结果不代表显著性或模型性能。未拟合模型，未读验证/测试标签。")
        print(f"完整记录：{output / 'diagnosis.json'}")
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"训练关系诊断未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
