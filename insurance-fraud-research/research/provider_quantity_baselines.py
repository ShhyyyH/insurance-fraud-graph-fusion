"""Student-run relation-quantity controls (18 own vs 22 total); no test labels.

Old baseline helpers and protocols remain unchanged. Formal research fitting
is launched by the student; automated checks use hand-built fixtures only.
"""

import argparse
import csv
import json
import sys
import time
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_provider_data import FEATURES, digest, write_csv, write_json
from provider_baselines import check_packages, fit_medians, impute, load_config, load_inputs, make_model, metrics, read_labels


APPROVED_QUANTITY_SHA = "b3b006bbb982527f60096e3670d63d484e8040a70a7e39dd0962c81b40be1a44"
RELATIONS = ("shared_patient", "shared_physician")
VARIANTS = (("quantity", RELATIONS),)


def load_context(protocol_path, project, expected_sha=APPROVED_QUANTITY_SHA):
    protocol_path, project = Path(protocol_path), Path(project)
    if digest(protocol_path) != expected_sha:
        raise ValueError("关系数量规则不匹配冻结v1，请先审核新版本")
    config = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (config["version"] != "provider_relation_quantities_v1"
            or [(v["id"], tuple(v["relations"])) for v in config["variants"]] != list(VARIANTS)
            or [v["feature_count"] for v in config["variants"]] != [22]):
        raise ValueError("关系数量版本或关系设置异常")
    if set(config["base_helpers_sha256"]) != {"provider_baselines.py", "prepare_provider_data.py"}:
        raise ValueError("自身基线辅助程序清单异常")
    for name, sha in config["base_helpers_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(f"{name}与已核对自身基线版本不一致")
    base_path = project / config["base_protocol"]
    base = load_config(base_path, config["base_protocol_sha256"])
    for key in ("prepared_data", "prepared_manifest_sha256", "data_protocol_sha256"):
        if base[key] != config[key]:
            raise ValueError("数量对照与自身基线的数据设置不同")
    versions = check_packages(base)
    reference = project / config["own_reference_run"]
    manifest_path = reference / "run_manifest.json"
    if digest(manifest_path) != config["own_reference_manifest_sha256"]:
        raise ValueError("自身基线结果记录与指定参照不一致")
    reference_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reference_status = json.loads((reference / "run_status.json").read_text(encoding="utf-8"))
    if (reference_status["status"] != "completed" or reference_manifest["test_labels_read"]
            or reference_manifest["graph_read"]
            or reference_manifest["baseline_protocol_sha256"] != config["base_protocol_sha256"]
            or reference_manifest["input_sha256"]["manifest.json"] != config["prepared_manifest_sha256"]
            or reference_manifest["package_versions"] != base["package_versions"]):
        raise ValueError("自身基线未完成或不是同一实验设置")
    return config, base, versions, reference, reference_manifest


def parse_edge_rows(rows, node_count):
    """Undirected unique pairs with their shared-entity count preserved."""
    edges = {name: {} for name in RELATIONS}
    fields = {"source_index", "target_index", "relation", "shared_entity_count", "adjacency_value"}
    for row in rows:
        if set(row) != fields or any(value is None for value in row.values()):
            raise ValueError("关系表列结构异常")
        a, b = int(row["source_index"]), int(row["target_index"])
        relation = row["relation"]
        if not 0 <= a < b < node_count or relation not in edges:
            raise ValueError("关系端点、自环、方向或类型异常")
        if int(row["shared_entity_count"]) < 1 or row["adjacency_value"] != "1":
            raise ValueError("关系共享计数或二元邻接异常")
        if (a, b) in edges[relation]:
            raise ValueError("同一关系内存在重复节点对")
        edges[relation][(a, b)] = int(row["shared_entity_count"])
    return {name: [(a, b, count) for (a, b), count in sorted(pairs.items())] for name, pairs in edges.items()}


def load_edges(data, inputs):
    path = Path(data) / "relations.csv"
    expected = inputs["manifest"]["output_sha256"]["relations.csv"]
    if digest(path) != expected:
        raise ValueError("关系表指纹不匹配准备记录")
    inputs["accessed"]["relations.csv"] = expected
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["source_index", "target_index", "relation", "shared_entity_count", "adjacency_value"]:
            raise ValueError("关系表表头异常")
        return parse_edge_rows(reader, len(inputs["matrix"]))


def build_variants(own_matrix, edges):
    """Append counts only; no neighbor attributes, scores, labels or propagation."""
    import numpy as np
    own = np.asarray(own_matrix, dtype=np.float64)
    if own.ndim != 2 or own.shape[1] != len(FEATURES) or not np.isfinite(own).all():
        raise ValueError("需要已用训练中位数填补的18列自身特征")
    if set(edges) != set(RELATIONS):
        raise ValueError("需要两类关系清单，允许为空")
    names, blocks, stats = list(FEATURES), [], {}
    for relation in RELATIONS:
        degree = np.zeros(len(own), dtype=np.int64)
        shared_sum = np.zeros(len(own), dtype=np.int64)
        seen = set()
        for a, b, shared in edges[relation]:
            if (not 0 <= a < b < len(own) or (a, b) in seen
                    or not isinstance(shared, int) or shared < 1):
                raise ValueError("关系端点、重复边或共享实体数异常")
            seen.add((a, b))
            for i in (a, b):
                degree[i] += 1
                shared_sum[i] += shared
        blocks.extend([degree, shared_sum])
        names.extend([f"{relation}_degree", f"{relation}_shared_entity_pair_sum"])
        stats[relation] = {"undirected_edges": len(seen), "isolated_nodes": int(sum(degree == 0)),
                           "degree_sum": int(degree.sum()), "shared_entity_pair_sum_over_nodes": int(shared_sum.sum())}
    matrix = np.column_stack((own, *blocks))
    if matrix.shape != (len(own), 22) or not np.isfinite(matrix).all():
        raise ValueError("数量特征的维度或有限值检查失败")
    return {"quantity": {"matrix": matrix, "feature_names": names, "relations": list(RELATIONS)}}, stats


def prepare_inputs(project, config, base):
    data = Path(project) / config["prepared_data"]
    inputs = load_inputs(data, base)  # Only training labels.
    edges = load_edges(data, inputs)
    medians, empty = fit_medians(inputs["matrix"][inputs["train_ids"]])
    own = impute(inputs["matrix"], medians)
    variants, stats = build_variants(own, edges)
    return data, inputs, medians, empty, variants, stats


def comparison_table(own_results, new_results):
    if (set(own_results) != {"lr", "rf", "xgb"} or set(new_results) != {"quantity"}
            or set(new_results["quantity"]) != {"lr", "rf", "xgb"}):
        raise ValueError("自身基线模型结果不全")
    best_own_ap = max(result["ap"] for result in own_results.values())
    rows = []
    for model, result in own_results.items():
        rows.append({"variant": "own", "model": model, "feature_count": 18,
                     "ap": result["ap"], "delta_same_model_ap": 0.0,
                     "delta_best_own_ap": result["ap"] - best_own_ap,
                     "roc_auc": result["roc_auc"], "f1": result["f1"],
                     "top_k_precision": result["top_budget"]["precision"],
                     "top_k_recall": result["top_budget"]["recall"]})
    for variant, feature_count in (("quantity", 22),):
        for model, result in new_results[variant].items():
            rows.append({"variant": variant, "model": model, "feature_count": feature_count,
                         "ap": result["ap"], "delta_same_model_ap": result["ap"] - own_results[model]["ap"],
                         "delta_best_own_ap": result["ap"] - best_own_ap,
                         "roc_auc": result["roc_auc"], "f1": result["f1"],
                         "top_k_precision": result["top_budget"]["precision"],
                         "top_k_recall": result["top_budget"]["recall"]})
    selected = sorted(rows, key=lambda row: (-row["ap"], row["feature_count"], row["model"], row["variant"]))[0]
    return rows, selected


def run_quantities(protocol_path, project, output, *, expected_sha=APPROVED_QUANTITY_SHA, progress=print):
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config, base, versions, reference, reference_manifest = load_context(protocol_path, project, expected_sha)
    data, inputs, medians, empty, variants, graph_stats = prepare_inputs(project, config, base)
    train_ids, val_ids, ytrain = inputs["train_ids"], inputs["validation_ids"], inputs["ytrain"]
    output.mkdir(parents=True, exist_ok=False)
    status = {"status": "running", "stage": "feature_preparation", "test_labels_read": False,
              "validation_labels_read": False, "python": sys.executable}
    status_path = output / "run_status.json"
    write_json(status_path, status)
    try:
        (output / "quantity_protocol.json").write_bytes(Path(protocol_path).read_bytes())
        (output / "base_protocol.json").write_bytes((project / config["base_protocol"]).read_bytes())
        write_json(output / "preprocessing.json", {
            "own_feature_order": list(FEATURES), "own_medians": dict(zip(FEATURES, medians.tolist())),
            "all_missing_train_columns_filled_zero": empty, "fit_partition": "train",
            "relation_quantities": config["quantity_definitions"], "visibility": config["visibility"],
        })
        write_json(output / "graph_checks.json", graph_stats)
        schemas, scores_by_variant, records = {}, {}, {}
        for variant, prepared in variants.items():
            matrix, names = prepared["matrix"], prepared["feature_names"]
            variant_dir = output / variant
            variant_dir.mkdir()
            schemas[variant] = {"features": names, "count": len(names), "relations": prepared["relations"]}
            write_csv(variant_dir / "features.csv", ["node_index", *names], (
                {"node_index": i, **dict(zip(names, row.tolist()))} for i, row in enumerate(matrix)))
            scores_by_variant[variant], records[variant] = {}, {}
            for specification in base["models"]:
                model_id = specification["id"]
                progress(f"{variant}（{len(names)}项特征） / {specification['name']}：只用训练区标签。")
                status["stage"] = f"fit_{variant}_{model_id}"
                write_json(status_path, status)
                model_dir = variant_dir / model_id
                model_dir.mkdir()
                model, effective = make_model(specification, ytrain)
                scaler = StandardScaler().fit(matrix[train_ids]) if model_id == "lr" else None
                train = scaler.transform(matrix[train_ids]) if scaler is not None else matrix[train_ids]
                val = scaler.transform(matrix[val_ids]) if scaler is not None else matrix[val_ids]
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=base["cpu_threads"]):
                    warnings.simplefilter("always")
                    model.fit(train, ytrain)
                    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                        raise ValueError(f"{variant}/{model_id}未收敛；本次记录不能作为完成结果")
                    scores = model.predict_proba(val)[:, list(model.classes_).index(1)]
                if scores.shape != (len(val_ids),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                    raise ValueError("验证评分形状或数值异常")
                record = {"effective_parameters": effective, "fit_predict_seconds": time.perf_counter() - start,
                          "feature_count": len(names),
                          "rf_candidate_features_per_split": sorted({int(t.max_features_) for t in model.estimators_}) if model_id == "rf" else None,
                          "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught]}
                records[variant][model_id] = record
                write_json(model_dir / "fit_record.json", record)
                joblib.dump({"classifier": model, "scaler": scaler, "own_medians": medians,
                             "own_feature_order": list(FEATURES), "feature_order": names,
                             "relations": prepared["relations"], "requires_full_static_graph": True, "neighbor_attributes_used": False,
                             "positive_class": 1}, model_dir / "model.joblib")
                write_csv(model_dir / "validation_scores.csv", ["node_index", "Provider", "score"], (
                    {"node_index": index, "Provider": inputs["providers"][index], "score": float(score)}
                    for index, score in zip(val_ids, scores)))
                scores_by_variant[variant][model_id] = scores.tolist()
                if scaler is not None:
                    write_json(model_dir / "scaler.json", {"fit_partition": "train", "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})
        write_json(output / "feature_schemas.json", schemas)
        progress("3个数量特征模型及验证评分已保存，现在读取验证标签并比较原基线；测试标签不读取。")
        status.update(stage="validation_evaluation", validation_labels_read=True)
        write_json(status_path, status)
        yval = read_labels(data, "validation", val_ids, inputs["manifest"], inputs["accessed"])
        provider_order = [inputs["providers"][i] for i in val_ids]
        results = {}
        for variant, models in scores_by_variant.items():
            results[variant] = {}
            for model_id, scores in models.items():
                result = metrics(yval, scores, provider_order, base["review_budget"]["fraction"])
                results[variant][model_id] = result
                write_json(output / variant / model_id / "validation_metrics.json", result)
        reference_evaluation_path = reference / "evaluation.json"
        reference_eval_sha = reference_manifest["output_sha256"]["evaluation.json"]
        if digest(reference_evaluation_path) != reference_eval_sha:
            raise ValueError("原自身基线评价文件指纹改变")
        own = json.loads(reference_evaluation_path.read_text(encoding="utf-8"))
        if own["partition"] != "validation" or own["providers"] != len(yval) or own["positives"] != sum(yval):
            raise ValueError("原自身基线评价人群不一致")
        (output / "own_reference_evaluation.json").write_bytes(reference_evaluation_path.read_bytes())
        rows, selected = comparison_table(own["models"], results)
        write_csv(output / "comparison.csv", list(rows[0]), rows)
        evaluation = {"partition": "validation", "providers": len(yval), "positives": sum(yval),
                      "own_reference_models": own["models"], "quantity_models": results,
                      "comparisons": rows, "selected_across_6": selected,
                      "test_evaluation": None, "interpretation": config["interpretation"]}
        write_json(output / "evaluation.json", evaluation)
        for name, expected in inputs["accessed"].items():
            if digest(data / name) != expected:
                raise ValueError(f"{name}在本次运行期间改变")
        if (digest(protocol_path) != expected_sha
                or digest(reference / "run_manifest.json") != config["own_reference_manifest_sha256"]
                or digest(reference_evaluation_path) != reference_eval_sha
                or digest(project / config["base_protocol"]) != config["base_protocol_sha256"]):
            raise ValueError("规则或参照记录在本次运行期间改变")
        for name, expected in config["base_helpers_sha256"].items():
            if digest(Path(__file__).with_name(name)) != expected:
                raise ValueError("共享程序在运行中改变")
        hashes = {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*"))
                  if path.is_file() and path != status_path}
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "package_versions": versions, "quantity_protocol_sha256": digest(protocol_path),
            "prepared_data": str(data), "input_sha256": inputs["accessed"],
            "reference_manifest_sha256": config["own_reference_manifest_sha256"],
            "reference_evaluation_sha256": reference_eval_sha,
            "code_sha256": {Path(__file__).name: digest(Path(__file__)), **config["base_helpers_sha256"]},
            "output_sha256": hashes, "model_fit_records": records,
            "new_model_fits": 3, "own_models_refitted": False, "test_labels_read": False,
            "graph_visibility": config["visibility"], "training_providers": len(train_ids),
            "validation_providers": len(val_ids), "feature_counts": {key: len(v["feature_names"]) for key, v in variants.items()},
        })
        status.update(status="completed", stage="completed", selected=selected)
        return evaluation
    except KeyboardInterrupt:
        status.update(status="interrupted", stage="interrupted")
        raise
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="关系数量对照：18项自身对照22项数量特征，三个模型，只训练＋验证")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_relation_quantities_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="只核对输入和构造特征，不拟合分类器或读取验证/测试标签")
    args = parser.parse_args()
    try:
        if args.check_only:
            config, base, _, _, _ = load_context(args.protocol, project)
            _, inputs, _, _, variants, _ = prepare_inputs(project, config, base)
            print(f"就绪：{len(inputs['matrix'])}家机构，关系扩展维度" + "/".join(str(len(v['feature_names'])) for v in variants.values()))
            print("未拟合分类器，未读取验证/测试标签，未生成性能结果。")
            return 0
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        output = args.output or project / "outputs/provider_quantity_runs" / f"{stamp}_quantity_v1_{uuid.uuid4().hex[:8]}"
        print(f"本次关系数量输出目录：{output}", flush=True)
        result = run_quantities(args.protocol, project, output, progress=lambda message: print(message, flush=True))
        print("\n设置  模型  验证AP  比同模型自身基线  比最佳自身基线  F1", flush=True)
        for row in result["comparisons"]:
            print(f"{row['variant']}  {row['model']}  {row['ap']:.4f}  {row['delta_same_model_ap']:+.4f}  {row['delta_best_own_ap']:+.4f}  {row['f1']:.4f}", flush=True)
        selected = result["selected_across_6"]
        print(f"6组验证AP最高设置：{selected['variant']}/{selected['model']}", flush=True)
        print("own=原18项自身特征；quantity=自身18项加两类关系各2项数量，共22项。", flush=True)
        print("本次没有使用测试标签，验证差异不能直接当作稳定增益或创新结论。", flush=True)
        print(f"完整记录：{output / 'evaluation.json'}", flush=True)
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as error:
        print(f"关系数量对照未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
