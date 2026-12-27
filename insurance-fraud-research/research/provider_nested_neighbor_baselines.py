"""Student-run nested neighbor-attribute controls (22 vs 58 features); no test labels.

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
from provider_baselines import fit_medians, impute, load_inputs, make_model as base_make_model, metrics, read_labels
import provider_quantity_baselines as quantity


APPROVED_NESTED_SHA = "ee1f5159ed16fc712835a79840decc277b460ecdf21453be15cf113ebd79a479"
RELATIONS = ("shared_patient", "shared_physician")
VARIANTS = (("neighbor_attributes", RELATIONS),)


def load_context(protocol_path, project, expected_sha=APPROVED_NESTED_SHA):
    protocol_path, project = Path(protocol_path), Path(project)
    if digest(protocol_path) != expected_sha:
        raise ValueError("邻居属性对照规则不匹配冻结版本")
    config = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (config["version"] != "provider_nested_neighbor_attributes_v1"
            or config["variants"] != [{"id": "neighbor_attributes", "relations": list(RELATIONS), "feature_count": 58}]
            or config["rf_max_features"] != 4):
        raise ValueError("邻居属性设置或RF候选列数异常")
    helpers = config["base_helpers_sha256"]
    if set(helpers) != {"provider_quantity_baselines.py", "provider_baselines.py", "prepare_provider_data.py"}:
        raise ValueError("共享程序清单异常")
    for name, sha in helpers.items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("共享程序版本不一致：" + name)
    qconfig, base, versions, _, _ = quantity.load_context(
        project / config["quantity_protocol"], project, config["quantity_protocol_sha256"])
    for key in ("prepared_data", "prepared_manifest_sha256", "data_protocol_sha256"):
        if qconfig[key] != config[key]:
            raise ValueError("邻居属性对照与22项数据设置不同")
    reference = project / config["quantity_reference_run"]
    if digest(reference / "run_manifest.json") != config["quantity_reference_manifest_sha256"]:
        raise ValueError("22项参照记录指纹不一致")
    manifest = json.loads((reference / "run_manifest.json").read_text(encoding="utf-8"))
    status = json.loads((reference / "run_status.json").read_text(encoding="utf-8"))
    if (status["status"] != "completed" or manifest["test_labels_read"]
            or manifest["own_models_refitted"] or manifest["new_model_fits"] != 3
            or manifest["feature_counts"] != {"quantity": 22}
            or manifest["quantity_protocol_sha256"] != config["quantity_protocol_sha256"]
            or manifest["reference_manifest_sha256"] != qconfig["own_reference_manifest_sha256"]
            or manifest["input_sha256"]["manifest.json"] != config["prepared_manifest_sha256"]
            or manifest["package_versions"] != base["package_versions"]):
        raise ValueError("22项参照未完成或不是同一设置")
    record_path = reference / "quantity/rf/fit_record.json"
    checked_reference_file(reference, manifest, "quantity/rf/fit_record.json")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record["rf_candidate_features_per_split"] != [4] or record["feature_count"] != 22
            or record["effective_parameters"] != next(m["params"] for m in base["models"] if m["id"] == "rf")):
        raise ValueError("22项RF实际设置与固定4列对照不匹配")
    return config, base, versions, reference, manifest


def checked_reference_file(reference, manifest, name):
    path = reference / name
    if digest(path) != manifest["output_sha256"][name]:
        raise ValueError("22项参照文件指纹改变：" + name)
    return path


def make_model(specification, ytrain):
    # The 22-column reference has floor(sqrt(22))=4 candidate columns per split.
    spec = {**specification, "params": dict(specification["params"])}
    if spec["id"] == "rf":
        spec["params"]["max_features"] = 4
    return base_make_model(spec, ytrain)


def load_edges(data, inputs):
    return quantity.load_edges(data, inputs)


def build_variants(own_matrix, edges):
    """Retain the exact 22-column prefix and append two unweighted means."""
    import numpy as np
    variants22, stats = quantity.build_variants(own_matrix, edges)
    prefix = variants22["quantity"]
    own = np.asarray(own_matrix, dtype=np.float64)
    names, blocks = list(prefix["feature_names"]), []
    for relation in RELATIONS:
        sums = np.zeros_like(own)
        degrees = np.zeros(len(own), dtype=np.int64)
        for a, b, _ in edges[relation]:
            sums[a] += own[b]
            sums[b] += own[a]
            degrees[a] += 1
            degrees[b] += 1
        means = np.divide(sums, degrees[:, None], out=np.zeros_like(sums), where=degrees[:, None] > 0)
        blocks.append(means)
        names.extend(f"{relation}_mean__{name}" for name in FEATURES)
    matrix = np.column_stack((prefix["matrix"], *blocks))
    if matrix.shape != (len(own), 58) or not np.isfinite(matrix).all():
        raise ValueError("邻居属性矩阵维度或有限值检查失败")
    return {"neighbor_attributes": {"matrix": matrix, "feature_names": names, "relations": list(RELATIONS)}}, stats


def prepare_inputs(project, config, base):
    data = Path(project) / config["prepared_data"]
    inputs = load_inputs(data, base)  # Only training labels.
    edges = load_edges(data, inputs)
    medians, empty = fit_medians(inputs["matrix"][inputs["train_ids"]])
    own = impute(inputs["matrix"], medians)
    variants, stats = build_variants(own, edges)
    # Verify the actual saved 22-column feature table, not only its schema.
    import numpy as np
    reference = Path(project) / config["quantity_reference_run"]
    manifest_path = reference / "run_manifest.json"
    if digest(manifest_path) != config["quantity_reference_manifest_sha256"]:
        raise ValueError("22项参照记录在输入准备期间改变")
    ref_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reference_path = checked_reference_file(reference, ref_manifest, "quantity/features.csv")
    prefix = variants["neighbor_attributes"]["matrix"][:, :22]
    names = variants["neighbor_attributes"]["feature_names"][:22]
    count = 0
    with reference_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["node_index", *names]:
            raise ValueError("22项参照特征顺序不匹配")
        for i, row in enumerate(reader):
            if (i >= len(prefix) or None in row or any(v is None for v in row.values())
                    or int(row["node_index"]) != i
                    or not np.array_equal(np.asarray([float(row[name]) for name in names]), prefix[i])):
                raise ValueError("58项的前22列与参照不一致")
            count += 1
    if count != len(prefix):
        raise ValueError("22项参照特征节点不完整")
    stats["prefix_22_check"] = {"all_values_match": True, "nodes": count,
                                "reference_sha256": digest(reference_path)}
    return data, inputs, medians, empty, variants, stats


def comparison_table(reference_evaluation, new_results):
    own = reference_evaluation["own_reference_models"]
    reference22 = reference_evaluation["quantity_models"]["quantity"]
    if (set(own) != {"lr", "rf", "xgb"} or set(reference22) != set(own)
            or set(new_results) != {"neighbor_attributes"}
            or set(new_results["neighbor_attributes"]) != set(own)):
        raise ValueError("22项或58项模型结果不完整")
    best22 = max(r["ap"] for r in reference22.values())
    best18 = max(r["ap"] for r in own.values())
    rows = []
    for variant, feature_count, models in [("quantity", 22, reference22),
                                          ("neighbor_attributes", 58, new_results["neighbor_attributes"])]:
        for model, result in models.items():
            rows.append({"variant": variant, "model": model, "feature_count": feature_count,
                         "ap": result["ap"], "delta_same_model_22_ap": result["ap"] - reference22[model]["ap"],
                         "delta_best_22_ap": result["ap"] - best22, "delta_best_18_ap": result["ap"] - best18,
                         "roc_auc": result["roc_auc"], "f1": result["f1"],
                         "top_k_precision": result["top_budget"]["precision"],
                         "top_k_recall": result["top_budget"]["recall"]})
    selected = sorted(rows, key=lambda r: (-r["ap"], r["feature_count"], r["model"], r["variant"]))[0]
    return rows, selected


def run_nested_neighbors(protocol_path, project, output, *, expected_sha=APPROVED_NESTED_SHA, progress=print):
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
        (output / "nested_protocol.json").write_bytes(Path(protocol_path).read_bytes())
        (output / "reference_quantity_protocol.json").write_bytes((project / config["quantity_protocol"]).read_bytes())
        write_json(output / "preprocessing.json", {
            "own_feature_order": list(FEATURES), "own_medians": dict(zip(FEATURES, medians.tolist())),
            "all_missing_train_columns_filled_zero": empty, "fit_partition": "train",
            "neighbor_statistics": config["neighbor_statistics"], "visibility": config["visibility"],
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
                if model_id == "rf" and record["rf_candidate_features_per_split"] != [4]:
                    raise ValueError("58项RF实际候选列数不是4")
                records[variant][model_id] = record
                write_json(model_dir / "fit_record.json", record)
                joblib.dump({"classifier": model, "scaler": scaler, "own_medians": medians,
                             "own_feature_order": list(FEATURES), "feature_order": names,
                             "relations": prepared["relations"], "requires_full_static_graph": True, "neighbor_attributes_used": True,
                             "positive_class": 1}, model_dir / "model.joblib")
                write_csv(model_dir / "validation_scores.csv", ["node_index", "Provider", "score"], (
                    {"node_index": index, "Provider": inputs["providers"][index], "score": float(score)}
                    for index, score in zip(val_ids, scores)))
                scores_by_variant[variant][model_id] = scores.tolist()
                if scaler is not None:
                    write_json(model_dir / "scaler.json", {"fit_partition": "train", "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()})
        write_json(output / "feature_schemas.json", schemas)
        progress("3个58项特征模型及验证评分已保存，现在读取验证标签并比较原22项参照；测试标签不读取。")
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
            raise ValueError("原22项评价文件指纹改变")
        own = json.loads(reference_evaluation_path.read_text(encoding="utf-8"))
        if own["partition"] != "validation" or own["providers"] != len(yval) or own["positives"] != sum(yval):
            raise ValueError("原22项评价人群不一致")
        (output / "quantity_reference_evaluation.json").write_bytes(reference_evaluation_path.read_bytes())
        rows, selected = comparison_table(own, results)
        write_csv(output / "comparison.csv", list(rows[0]), rows)
        evaluation = {"partition": "validation", "providers": len(yval), "positives": sum(yval),
                      "own_reference_models": own["own_reference_models"],
                      "quantity_reference_models": own["quantity_models"]["quantity"], "neighbor_attribute_models": results,
                      "comparisons": rows, "selected_across_6": selected,
                      "test_evaluation": None, "interpretation": config["interpretation"]}
        write_json(output / "evaluation.json", evaluation)
        for name, expected in inputs["accessed"].items():
            if digest(data / name) != expected:
                raise ValueError(f"{name}在本次运行期间改变")
        if (digest(protocol_path) != expected_sha
                or digest(reference / "run_manifest.json") != config["quantity_reference_manifest_sha256"]
                or digest(reference_evaluation_path) != reference_eval_sha
                or digest(project / config["quantity_protocol"]) != config["quantity_protocol_sha256"]):
            raise ValueError("规则或参照记录在本次运行期间改变")
        for name, expected in config["base_helpers_sha256"].items():
            if digest(Path(__file__).with_name(name)) != expected:
                raise ValueError("共享程序在运行中改变")
        for name in ("quantity/features.csv", "quantity/rf/fit_record.json"):
            checked_reference_file(reference, reference_manifest, name)
        hashes = {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*"))
                  if path.is_file() and path != status_path}
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "package_versions": versions, "nested_protocol_sha256": digest(protocol_path),
            "prepared_data": str(data), "input_sha256": inputs["accessed"],
            "reference_manifest_sha256": config["quantity_reference_manifest_sha256"],
            "reference_evaluation_sha256": reference_eval_sha,
            "reference_feature_table_sha256": graph_stats["prefix_22_check"]["reference_sha256"],
            "code_sha256": {Path(__file__).name: digest(Path(__file__)), **config["base_helpers_sha256"]},
            "output_sha256": hashes, "model_fit_records": records,
            "new_model_fits": 3, "reference_models_refitted": False, "test_labels_read": False,
            "graph_visibility": config["visibility"], "training_providers": len(train_ids),
            "validation_providers": len(val_ids), "feature_counts": {key: len(v["feature_names"]) for key, v in variants.items()},
            "rf_max_features": 4,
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
    parser = argparse.ArgumentParser(description="22项对照58项邻居属性，三个固定模型，只训练＋验证")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_nested_neighbor_attributes_v1.json")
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
        output = args.output or project / "outputs/provider_nested_neighbor_runs" / f"{stamp}_nested_v1_{uuid.uuid4().hex[:8]}"
        print(f"本次邻居属性输出目录：{output}", flush=True)
        result = run_nested_neighbors(args.protocol, project, output, progress=lambda message: print(message, flush=True))
        print("\n设置  模型  验证AP  比同模型22项  比最佳22项  比最佳18项  F1", flush=True)
        for row in result["comparisons"]:
            print(f"{row['variant']}  {row['model']}  {row['ap']:.4f}  {row['delta_same_model_22_ap']:+.4f}  {row['delta_best_22_ap']:+.4f}  {row['delta_best_18_ap']:+.4f}  {row['f1']:.4f}", flush=True)
        selected = result["selected_across_6"]
        print(f"6组验证AP最高设置：{selected['variant']}/{selected['model']}", flush=True)
        print("quantity=原22项；neighbor_attributes=相同22项加两类邻居各18项均值，共58项。RF固定每次分裂4个候选特征。", flush=True)
        print("本次没有使用测试标签，验证差异不能直接当作稳定增益或创新结论。", flush=True)
        print(f"完整记录：{output / 'evaluation.json'}", flush=True)
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as error:
        print(f"邻居属性对照未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
