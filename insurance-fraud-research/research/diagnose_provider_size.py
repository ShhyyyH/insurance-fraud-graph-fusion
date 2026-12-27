"""Descriptive size/relationship checks on training providers; stdlib only.

No model, hypothesis test, selected threshold, or held-out target is used.
Full context is the established static transductive graph, not future data.
"""

import argparse
import bisect
import csv
import json
import math
import statistics
import sys
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from diagnose_provider_relations import (
    APPROVED_DIAGNOSTIC_SHA, RELATIONS, distribution,
    load_inputs, load_protocol as load_relation_protocol,
)
from prepare_provider_data import FEATURES, digest, write_csv, write_json


APPROVED_SIZE_SHA = "93ae719874824d84591f4e5885a8cb5a95ae22f9f3a8c8ac072bfd90787f5c55"
SIZE_FIELDS = ("claim_count", "unique_patient_count", "unique_physician_count")
CONTEXTS = ("full_static_context", "train_induced")
GRAPH_FIELDS = ("neighbor_count", "shared_entity_pair_sum")


def average_ranks(values):
    """One-based average ranks, including exact ties."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for j in order[start:end]:
            ranks[j] = rank
        start = end
    return ranks


def spearman(x, y):
    if len(x) != len(y):
        raise ValueError("相关统计的样本未对齐")
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    result = {"n": n, "excluded_pairs": len(x) - n, "rho": None, "undefined_reason": None}
    if n < 2:
        result["undefined_reason"] = "fewer_than_two_complete_pairs"
        return result
    a, b = (average_ranks(list(v)) for v in zip(*pairs))
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va, vb = sum((v - ma) ** 2 for v in a), sum((v - mb) ** 2 for v in b)
    if not va or not vb:
        result["undefined_reason"] = "constant_size" if not va else "constant_graph_statistic"
        return result
    result["rho"] = max(-1.0, min(1.0, sum((v - ma) * (w - mb) for v, w in zip(a, b)) / math.sqrt(va * vb)))
    return result


def quantile_cuts(values):
    """Linear interpolation at p=.2,.4,.6,.8; repeated cutoffs retained."""
    values = sorted(values)
    if not values:
        raise ValueError("机构规模分层需要训练样本")
    cuts = []
    for numerator in range(1, 5):
        left, remainder = divmod((len(values) - 1) * numerator, 5)
        right = min(left + 1, len(values) - 1)
        cuts.append(values[left] + (values[right] - values[left]) * remainder / 5)
    return cuts


def size_band(value, cuts):
    # A value equal to a boundary goes to the lower band. Ties never split.
    return bisect.bisect_left(cuts, value) + 1


def graph_statistics(train_ids, edges):
    ids = set(train_ids)
    result = {}
    for relation in RELATIONS:
        counters = {context: {field: Counter() for field in GRAPH_FIELDS} for context in CONTEXTS}
        seen = set()
        for a, b, shared in edges[relation]:
            if a >= b or (a, b) in seen or not isinstance(shared, int) or shared < 1:
                raise ValueError("关系统计需要不重复的规范边与正整数共享计数")
            seen.add((a, b))
            for node, other in ((a, b), (b, a)):
                if node not in ids:
                    continue
                for context in CONTEXTS:
                    if context == "train_induced" and other not in ids:
                        continue
                    counters[context]["neighbor_count"][node] += 1
                    counters[context]["shared_entity_pair_sum"][node] += shared
        result[relation] = counters
    return result


def numeric_distribution(values):
    present = [v for v in values if v is not None]
    return {**distribution(present), "missing": len(values) - len(present)}


def describe(labels, sizes, edges):
    if not labels or set(labels) != set(sizes) or any(v not in (0, 1) for v in labels.values()):
        raise ValueError("训练规模表与二元训练标签必须完整对齐")
    ids = sorted(labels)
    for row in sizes.values():
        if set(row) != set(SIZE_FIELDS):
            raise ValueError("规模字段异常")
        for name, value in row.items():
            if value is not None and (not math.isfinite(value) or value < 0 or int(value) != value):
                raise ValueError("规模字段必须为非负整数或缺失值")
        if row["claim_count"] is None or row["claim_count"] < 1:
            raise ValueError("训练机构理赔量缺失或不足1，无法分层")
    cuts = quantile_cuts([sizes[i]["claim_count"] for i in ids])
    bands = {i: size_band(sizes[i]["claim_count"], cuts) for i in ids}
    stats = graph_statistics(ids, edges)
    correlations, summaries, scatter_rows = [], [], []
    for relation in RELATIONS:
        for context in CONTEXTS:
            graph = stats[relation][context]
            for name in SIZE_FIELDS:
                for measure in GRAPH_FIELDS:
                    values = spearman([sizes[i][name] for i in ids], [graph[measure][i] for i in ids])
                    correlations.append({"relation": relation, "context": context, "size_field": name,
                                         "graph_field": measure, **values})
            # Zero-degree nodes remain in every denominator, including strata.
            for band in range(0, 6):
                members = [i for i in ids if not band or bands[i] == band]
                for label in ("all", "0", "1"):
                    selected = [i for i in members if label == "all" or labels[i] == int(label)]
                    degree = [graph["neighbor_count"][i] for i in selected]
                    covered = sum(v > 0 for v in degree)
                    summaries.append({
                        "relation": relation, "context": context, "claim_count_band": band,
                        "label_group": label, "providers": len(selected),
                        "positive_labels": sum(labels[i] for i in selected),
                        "covered_providers": covered, "isolates": len(selected) - covered,
                        "coverage": covered / len(selected) if selected else None,
                        "own_sizes": {name: numeric_distribution([sizes[i][name] for i in selected]) for name in SIZE_FIELDS},
                        **{name: distribution([graph[name][i] for i in selected]) for name in GRAPH_FIELDS},
                        "claim_count_degree_spearman": spearman(
                            [sizes[i]["claim_count"] for i in selected], degree),
                    })
            for i in ids:
                scatter_rows.append({"node_index": i, "train_target": labels[i],
                                     "claim_count_band": bands[i], **sizes[i], "relation": relation,
                                     "context": context, **{name: graph[name][i] for name in GRAPH_FIELDS}})
    return {"training_providers": len(ids), "positive_labels": sum(labels.values()),
            "size_missing_counts": {name: sum(sizes[i][name] is None for i in ids) for name in SIZE_FIELDS},
            "claim_count_quintile_boundaries": cuts,
            "claim_count_band_counts": {str(b): sum(bands[i] == b for i in ids) for b in range(1, 6)},
            "correlations": correlations, "stratified_summaries": summaries}, scatter_rows


def load_config(path, expected_sha=APPROVED_SIZE_SHA):
    if digest(path) != expected_sha:
        raise ValueError("机构规模诊断规则不匹配冻结版本")
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config["version"] != "provider_train_size_diagnostics_v1"
            or config["size_fields"] != list(SIZE_FIELDS)
            or config["contexts"] != list(CONTEXTS)
            or config["graph_fields"] != list(GRAPH_FIELDS)
            or config["base_protocol_sha256"] != APPROVED_DIAGNOSTIC_SHA):
        raise ValueError("机构规模诊断字段或基础规则异常")
    if set(config["code_dependencies_sha256"]) != {"diagnose_provider_relations.py", "prepare_provider_data.py"}:
        raise ValueError("共享程序依赖清单异常")
    for name, sha in config["code_dependencies_sha256"].items():
        if name not in {"diagnose_provider_relations.py", "prepare_provider_data.py"} or digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("共享程序版本改变，需核对后运行")
    return config


def load_sizes(data, manifest, train_ids, accessed):
    # Only this additional CSV is allowed; the base reader excludes held-out labels.
    path = data / "features.csv"
    if digest(path) != manifest["output_sha256"]["features.csv"]:
        raise ValueError("机构特征表指纹不匹配")
    accessed["features.csv"] = digest(path)
    sizes, seen = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["node_index", *FEATURES]:
            raise ValueError("机构特征表表头异常")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("机构特征表列数不一致")
            i = int(row["node_index"])
            if i in seen:
                raise ValueError("机构特征表节点重复")
            seen.add(i)
            if i in train_ids:
                sizes[i] = {name: float(row[name]) if row[name].strip() else None for name in SIZE_FIELDS}
    if seen != set(range(manifest["nodes"])) or set(sizes) != set(train_ids):
        raise ValueError("机构特征节点未完整对齐")
    return sizes


def run_diagnostics(protocol_path, project, output, *, expected_sha=APPROVED_SIZE_SHA, check_only=False):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config = load_config(protocol_path, expected_sha)
    base_path = project / config["base_protocol"]
    base = load_relation_protocol(base_path, config["base_protocol_sha256"])
    data, labels, edges, accessed = load_inputs(project, base)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    sizes = load_sizes(data, manifest, set(labels), accessed)
    if check_only:
        return {"training_providers": len(labels), "check_only": True}
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "models_fitted": 0, "validation_labels_read": False, "test_labels_read": False}
    write_json(output / "run_status.json", status)
    try:
        report, rows = describe(labels, sizes, edges)
        report.update(interpretation=config["interpretation"], definitions=config["definitions"],
                      models_fitted=0, validation_labels_read=False, test_labels_read=False)
        write_json(output / "diagnosis.json", report)
        write_csv(output / "correlations.csv", list(report["correlations"][0]), report["correlations"])
        write_csv(output / "scatter_data_train_only.csv", list(rows[0]), rows)
        flat = []
        for entry in report["stratified_summaries"]:
            flat.append({key: entry[key] for key in ("relation", "context", "claim_count_band", "label_group", "providers", "positive_labels", "covered_providers", "isolates", "coverage")}
                        | {"claim_count_mean": entry["own_sizes"]["claim_count"]["mean"],
                           "neighbor_count_mean": entry["neighbor_count"]["mean"],
                           "shared_entity_pair_sum_mean": entry["shared_entity_pair_sum"]["mean"],
                           "within_band_rho": entry["claim_count_degree_spearman"]["rho"],
                           "rho_undefined_reason": entry["claim_count_degree_spearman"]["undefined_reason"]})
        write_csv(output / "strata_summary.csv", list(flat[0]), flat)
        (output / "protocol.json").write_bytes(Path(protocol_path).read_bytes())
        for name, sha in accessed.items():
            if digest(data / name) != sha:
                raise ValueError("诊断期间输入发生改变")
        if digest(protocol_path) != expected_sha or digest(base_path) != config["base_protocol_sha256"]:
            raise ValueError("诊断期间规则发生改变")
        for name, sha in config["code_dependencies_sha256"].items():
            if digest(Path(__file__).with_name(name)) != sha:
                raise ValueError("诊断期间共享程序发生改变")
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "prepared_data": str(data), "input_sha256": accessed, "protocol_sha256": expected_sha,
            "code_sha256": {Path(__file__).name: digest(Path(__file__)), **config["code_dependencies_sha256"]},
            "output_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.name != "run_status.json"},
            "models_fitted": 0, "validation_labels_read": False, "test_labels_read": False,
        })
        status["status"] = "completed"
        return report
    except KeyboardInterrupt:
        status["status"] = "interrupted"
        raise
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        write_json(output / "run_status.json", status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="训练区机构规模诊断，不训练、不读取验证或测试标签")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_train_size_diagnostics_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    output = args.output or project / "outputs/provider_size_diagnostics" / f"{stamp}_size_v1_{uuid.uuid4().hex[:8]}"
    try:
        if not args.check_only:
            print(f"本次训练区规模诊断目录：{output}", flush=True)
        result = run_diagnostics(args.protocol, project, output, check_only=args.check_only)
        if args.check_only:
            print(f"输入核对通过：{result['training_providers']}家训练机构；未计算诊断，未读取留出标签。")
            return 0
        print(f"训练机构：{result['training_providers']}；潜在欺诈标注：{result['positive_labels']}。")
        print("训练区理赔量五分位边界：", result["claim_count_quintile_boundaries"])
        print("各档实际机构数：", result["claim_count_band_counts"])
        print("规模字段缺失数：", result["size_missing_counts"])
        print("\nSpearman秩相关（包含零邻居机构；不可计算时不填0）：")
        print("关系 / 上下文 / 规模字段 / 不同邻居数rho / 共享实体对计数和rho / 完整样本数")
        fmt = lambda value: "不可计算" if value is None else f"{value:.4f}"
        correlations = result["correlations"]
        for relation in RELATIONS:
            for context in CONTEXTS:
                for name in SIZE_FIELDS:
                    selected = [v for v in correlations if (v["relation"], v["context"], v["size_field"]) == (relation, context, name)]
                    print(f"{relation} / {context} / {name} / {fmt(selected[0]['rho'])} / {fmt(selected[1]['rho'])} / {selected[0]['n']}")
        print("\n全图上下文各理赔量档：关系 / 档位 / 机构数 / 正标注数 / 覆盖率 / 平均邻居数")
        for row in result["stratified_summaries"]:
            if row["context"] == "full_static_context" and row["label_group"] == "all" and row["claim_count_band"]:
                print(f"{row['relation']} / {row['claim_count_band']} / {row['providers']} / {row['positive_labels']} / {fmt(row['coverage'])} / {fmt(row['neighbor_count']['mean'])}")
        print("\nfull_static_context=训练机构在原静态全图中的关系；train_induced=仅连接训练机构。")
        print("共享实体对计数和会把同一实体连接不同邻居分别累加，不等于去重患者/医生人数或理赔次数。")
        print("相关与分层结果只作描述，不能证明因果、图无效或已经控制所有规模差异。")
        print("未训练模型，未读取验证/测试标签。散点数据和完整分层表已保存。")
        print(f"完整记录：{output / 'diagnosis.json'}")
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"训练区规模诊断未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
