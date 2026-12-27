"""Student-run fixed fivefold development check, never opening test targets.

Development labels are needed for stratification. A fold trainer receives only
its training labels; evaluation starts after all 45 prediction files exist.
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
import uuid
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_provider_data import FEATURES, digest, write_csv, write_json
import provider_baselines as baseline
import provider_quantity_baselines as quantity
import provider_nested_neighbor_baselines as nested


APPROVED_CV_SHA = "9207b94794da9e67b3c876df3af5d2842a8742c52429a53d573052ae27bdd259"
VARIANTS = (("own", 18), ("quantity", 22), ("neighbor_attributes", 58))
MODELS = ("lr", "rf", "xgb")
HELPERS = {"provider_baselines.py", "prepare_provider_data.py", "provider_quantity_baselines.py", "provider_nested_neighbor_baselines.py"}


def load_context(path, project, expected_sha=APPROVED_CV_SHA):
    path, project = Path(path), Path(project)
    if digest(path) != expected_sha:
        raise ValueError("开发区5折规则不匹配冻结版本")
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["version"] != "provider_development_fivefold_v1" or config["folds"] != 5
            or config["split_seed"] != 42 or config["model_seed"] != 42 or config["rf_max_features"] != 4
            or [(v["id"], v["feature_count"]) for v in config["variants"]] != list(VARIANTS)
            or set(config["helpers_sha256"]) != HELPERS):
        raise ValueError("5折、特征、种子、RF或辅助程序设置异常")
    for name, sha in config["helpers_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError("辅助程序版本改变：" + name)
    base_path = project / config["base_protocol"]
    base = baseline.load_config(base_path, config["base_protocol_sha256"])
    for key in ("prepared_data", "prepared_manifest_sha256", "data_protocol_sha256"):
        if base[key] != config[key]:
            raise ValueError("5折输入与原基线数据不一致")
    if base["seed"] != 42 or any(s["params"]["random_state"] != 42 for s in base["models"]):
        raise ValueError("模型初始化种子改变")
    versions = baseline.check_packages(base)
    return config, base, versions


def load_development(project, config, base):
    data = Path(project) / config["prepared_data"]
    inputs = baseline.load_inputs(data, base)
    # This former validation partition is now explicitly part of the development pool.
    y_original_val = baseline.read_labels(data, "validation", inputs["validation_ids"], inputs["manifest"], inputs["accessed"])
    labels = dict(zip(inputs["train_ids"], map(int, inputs["ytrain"])))
    labels.update(zip(inputs["validation_ids"], y_original_val))
    development_ids = sorted(labels)
    sealed_ids = sorted(set(range(len(inputs["matrix"]))) - set(development_ids))
    if (len(development_ids) != config["development_providers"]
            or sum(labels.values()) != config["development_positives"]
            or len(sealed_ids) != config["sealed_test_providers"]):
        raise ValueError("开发池或原封存测试机构数量不符合规则")
    edges = quantity.load_edges(data, inputs)
    return data, inputs, labels, development_ids, sealed_ids, edges


def make_plan(development_ids, labels, sealed_ids, *, folds=5, seed=42):
    from sklearn.model_selection import StratifiedKFold
    ids = sorted(development_ids)
    if (len(set(ids)) != len(ids) or len(set(sealed_ids)) != len(sealed_ids)
            or set(ids) != set(labels) or set(ids) & set(sealed_ids)
            or any(i < 0 for i in [*ids, *sealed_ids])
            or any(v not in (0, 1) for v in labels.values()) or set(labels.values()) != {0, 1}):
        raise ValueError("开发池、二元标签或测试封存范围异常")
    if min(Counter(labels.values()).values()) < folds:
        raise ValueError("每类开发机构数必须至少等于折数")
    y = [labels[i] for i in ids]
    result = []
    for number, (train, validation) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(ids, y), 1):
        ti, vi = [ids[int(j)] for j in train], [ids[int(j)] for j in validation]
        if set(ti) & set(vi) or set(ti) | set(vi) != set(ids):
            raise ValueError("折内训练与验证范围异常")
        result.append({"fold": number, "train_ids": ti, "validation_ids": vi,
                       "training_providers": len(ti), "validation_providers": len(vi),
                       "training_positives": sum(labels[i] for i in ti), "validation_positives": sum(labels[i] for i in vi)})
    if Counter(i for f in result for i in f["validation_ids"]) != Counter(ids):
        raise ValueError("每家开发机构必须恰好验证一次")
    return {"development_ids": ids, "sealed_original_test_ids": sorted(sealed_ids), "folds": result,
            "development_labels_used_for_stratification": True, "test_labels_read": False}


def fold_features(raw, edges, train_ids):
    import numpy as np
    medians, empty = baseline.fit_medians(raw[train_ids])
    own = baseline.impute(raw, medians)
    q, graph = quantity.build_variants(own, edges)
    n, _ = nested.build_variants(own, edges)
    variants = {"own": {"matrix": own, "feature_names": list(FEATURES)},
                "quantity": q["quantity"], "neighbor_attributes": n["neighbor_attributes"]}
    if (not np.array_equal(variants["quantity"]["matrix"][:, :18], own)
            or not np.array_equal(variants["neighbor_attributes"]["matrix"][:, :22], variants["quantity"]["matrix"])):
        raise ValueError("折内18/22/58项前缀不一致")
    return variants, medians, empty, graph


def fit_fold(raw, edges, train_ids, ytrain, val_ids, providers, base, output, *, progress=print, on_saved=lambda: None):
    """No validation targets accepted by this fitting API."""
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    ytrain = np.asarray(ytrain, dtype=int)
    if (len(ytrain) != len(train_ids) or set(ytrain.tolist()) != {0, 1}
            or set(train_ids) & set(val_ids) or len(set(train_ids)) != len(train_ids)
            or len(set(val_ids)) != len(val_ids)):
        raise ValueError("当前折训练监督或机构范围异常")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    variants, medians, empty, graph = fold_features(raw, edges, train_ids)
    write_json(output / "preprocessing.json", {"fit_node_indices": train_ids, "own_medians": medians.tolist(),
                                               "all_missing_train_columns_filled_zero": empty,
                                               "nested_prefix_verified": True, "graph": graph})
    write_json(output / "feature_schemas.json", {k: v["feature_names"] for k, v in variants.items()})
    for variant, count in VARIANTS:
        matrix, names = variants[variant]["matrix"], variants[variant]["feature_names"]
        if matrix.shape[1] != count:
            raise ValueError("折内特征维度异常")
        for spec in base["models"]:
            model_id = spec["id"]
            progress(f"{variant}/{model_id}（{count}项）：仅当折训练监督。")
            directory = output / variant / model_id
            directory.mkdir(parents=True)
            model, effective = nested.make_model(spec, ytrain)
            scaler = StandardScaler().fit(matrix[train_ids]) if model_id == "lr" else None
            train = scaler.transform(matrix[train_ids]) if scaler is not None else matrix[train_ids]
            validation = scaler.transform(matrix[val_ids]) if scaler is not None else matrix[val_ids]
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=base["cpu_threads"]):
                warnings.simplefilter("always")
                model.fit(train, ytrain)
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    raise ValueError("当前折模型未收敛，不能跳过该折")
                scores = model.predict_proba(validation)[:, list(model.classes_).index(1)]
            if scores.shape != (len(val_ids),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError("折验证评分异常")
            rf_candidates = sorted({int(t.max_features_) for t in model.estimators_}) if model_id == "rf" else None
            if model_id == "rf" and rf_candidates != [4]:
                raise ValueError("RF每次分裂候选列数必须为4")
            write_json(directory / "fit_record.json", {"effective_parameters": effective, "feature_count": count,
                       "fit_predict_seconds": time.perf_counter() - start, "rf_candidate_features_per_split": rf_candidates,
                       "fold_validation_targets_used_for_fit": False,
                       "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught]})
            joblib.dump({"classifier": model, "scaler": scaler, "own_medians": medians,
                         "feature_order": names, "positive_class": 1}, directory / "model.joblib")
            write_csv(directory / "validation_scores.csv", ["node_index", "Provider", "score"],
                      ({"node_index": i, "Provider": providers[i], "score": float(s)} for i, s in zip(val_ids, scores)))
            on_saved()


def evaluate_saved(output, plan, labels, providers, base):
    paths = [Path(output) / f"fold_{f['fold']}" / variant / model / "validation_scores.csv"
             for f in plan["folds"] for variant, _ in VARIANTS for model in MODELS]
    if len(paths) != 45 or not all(p.is_file() for p in paths):
        raise ValueError("全部45份折验证评分保存后才能评价")
    result = []
    for fold in plan["folds"]:
        ids = fold["validation_ids"]
        yval, provider_order = [labels[i] for i in ids], [providers[i] for i in ids]
        for variant, _ in VARIANTS:
            for model in MODELS:
                directory = Path(output) / f"fold_{fold['fold']}" / variant / model
                with (directory / "validation_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    if reader.fieldnames != ["node_index", "Provider", "score"]:
                        raise ValueError("折验证评分表头异常")
                    rows = list(reader)
                if ([int(row["node_index"]) for row in rows] != ids
                        or [row["Provider"] for row in rows] != provider_order):
                    raise ValueError("折验证评分顺序或机构不匹配")
                scores = [float(row["score"]) for row in rows]
                metrics = baseline.metrics(yval, scores, provider_order, base["review_budget"]["fraction"])
                write_json(directory / "development_metrics.json", metrics)
                result.append({"fold": fold["fold"], "variant": variant, "model": model, "metrics": metrics})
    return result


def summarize(results, folds=5):
    keyed = {(r["fold"], r["variant"], r["model"]): r["metrics"] for r in results}
    expected = {(f, v, m) for f in range(1, folds + 1) for v, _ in VARIANTS for m in MODELS}
    if len(keyed) != len(results) or set(keyed) != expected:
        raise ValueError("汇总必须包含全部折与全部固定设置，不可遗漏或重复")
    def stats(values):
        return {"n": len(values), "mean": statistics.fmean(values), "sd": statistics.stdev(values)}
    configurations = [{"variant": v, "feature_count": n, "model": m,
                       "ap": stats([keyed[f, v, m]["ap"] for f in range(1, folds + 1)])}
                      for v, n in VARIANTS for m in MODELS]
    paired = []
    for a, b in [("quantity", "own"), ("neighbor_attributes", "quantity"), ("neighbor_attributes", "own")]:
        for model in MODELS:
            values = [keyed[f, a, model]["ap"] - keyed[f, b, model]["ap"] for f in range(1, folds + 1)]
            paired.append({"comparison": a + "-" + b, "model": model, "per_fold_delta": values, **stats(values),
                           "positive_folds": sum(v > 0 for v in values), "tied_folds": sum(v == 0 for v in values),
                           "negative_folds": sum(v < 0 for v in values)})
    return {"folds": folds, "configurations": configurations, "paired_ap_differences": paired,
            "sd_is_confidence_interval": False, "folds_are_independent_samples": False,
            "f1_thresholds_selected_on_fold_validation": True, "test_evaluation": None}


def run_cv(protocol_path, project, output, *, expected_sha=APPROVED_CV_SHA, progress=print, check_only=False):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config, base, versions = load_context(protocol_path, project, expected_sha)
    data, inputs, labels, dev_ids, sealed_ids, edges = load_development(project, config, base)
    plan = make_plan(dev_ids, labels, sealed_ids, folds=config["folds"], seed=config["split_seed"])
    if check_only:
        return {"development_providers": len(dev_ids), "development_positives": sum(labels.values()),
                "sealed_test_providers": len(sealed_ids), "fold_sizes": [(f["training_providers"], f["validation_providers"]) for f in plan["folds"]]}
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run_status.json"
    status = {"status": "running", "stage": "fold_training", "saved_prediction_sets": 0,
              "development_labels_used_for_stratification": True, "fold_validation_targets_used_for_fit": False,
              "evaluation_started": False, "test_labels_read": False}
    write_json(status_path, status)
    try:
        (output / "cv_protocol.json").write_bytes(Path(protocol_path).read_bytes())
        (output / "base_protocol.json").write_bytes((project / config["base_protocol"]).read_bytes())
        write_json(output / "fold_plan.json", plan)
        def saved():
            status["saved_prediction_sets"] += 1
            write_json(status_path, status)
        for fold in plan["folds"]:
            number = fold["fold"]
            status["current_fold"] = number
            write_json(status_path, status)
            progress(f"\n第{number}/5折：训练{fold['training_providers']}家，验证{fold['validation_providers']}家。")
            fit_fold(inputs["matrix"], edges, fold["train_ids"], [labels[i] for i in fold["train_ids"]],
                     fold["validation_ids"], inputs["providers"], base, output / f"fold_{number}",
                     progress=progress, on_saved=saved)
        if status["saved_prediction_sets"] != 45:
            raise ValueError("未完成全部45次拟合与评分，禁止评价")
        status.update(stage="development_evaluation", evaluation_started=True)
        write_json(status_path, status)
        progress("\n45份验证预测已保存，现在统一评价全部5折；测试标签未读取。")
        results = evaluate_saved(output, plan, labels, inputs["providers"], base)
        write_json(output / "fold_evaluation.json", results)
        summary = summarize(results)
        summary.update(development_providers=len(dev_ids), development_positives=sum(labels.values()),
                       sealed_test_providers=len(sealed_ids), interpretation=config["limitations"])
        write_json(output / "summary.json", summary)
        write_csv(output / "fold_metrics.csv", ["fold", "variant", "model", "ap", "roc_auc", "f1"],
                  ({k: r[k] for k in ["fold", "variant", "model"]} | {k: r["metrics"][k] for k in ["ap", "roc_auc", "f1"]} for r in results))
        write_csv(output / "paired_ap_differences.csv", ["comparison", "model", "n", "mean", "sd", "positive_folds", "tied_folds", "negative_folds"],
                  ({k: v for k, v in row.items() if k != "per_fold_delta"} for row in summary["paired_ap_differences"]))
        for name, sha in inputs["accessed"].items():
            if digest(data / name) != sha:
                raise ValueError("运行期间数据发生变化：" + name)
        if digest(protocol_path) != expected_sha or digest(project / config["base_protocol"]) != config["base_protocol_sha256"]:
            raise ValueError("运行期间规则发生改变")
        for name, sha in config["helpers_sha256"].items():
            if digest(Path(__file__).with_name(name)) != sha:
                raise ValueError("运行期间辅助程序发生改变")
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "package_versions": versions, "cv_protocol_sha256": digest(protocol_path), "prepared_data": str(data),
            "input_sha256": inputs["accessed"], "code_sha256": {Path(__file__).name: digest(Path(__file__)), **config["helpers_sha256"]},
            "output_sha256": {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file() and p != status_path},
            "new_model_fits": 45, "test_labels_read": False, "test_provider_predictions_written": False,
            "development_labels_used_for_stratification": True, "fold_validation_targets_used_for_fit": False,
            "sealed_original_test_ids": sealed_ids, "graph_visibility": config["visibility"],
        })
        status.update(status="completed", stage="completed")
        return summary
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
    parser = argparse.ArgumentParser(description="固定18/22/58项开发区5折检查，封存原测试机构")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_development_fivefold_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    output = args.output or project / "outputs/provider_development_cv_runs" / f"{stamp}_fivefold_v1_{uuid.uuid4().hex[:8]}"
    try:
        if not args.check_only:
            print(f"本次开发区5折输出目录：{output}", flush=True)
        result = run_cv(args.protocol, project, output, check_only=args.check_only, progress=lambda s: print(s, flush=True))
        if args.check_only:
            print(f"输入核对通过：开发{result['development_providers']}家，正标注{result['development_positives']}家；原测试{result['sealed_test_providers']}家封存。")
            print("5折训练/验证人数：", result["fold_sizes"])
            print("已用原训练和验证标签分层；未训练或计算性能，测试标签未读取。")
            return 0
        print("\n设置 / 模型 / 五折平均AP / 样本标准差")
        for row in result["configurations"]:
            print(f"{row['variant']} / {row['model']} / {row['ap']['mean']:.4f} / {row['ap']['sd']:.4f}")
        print("\n同模型配对AP差值：对照 / 模型 / 平均差 / 标准差 / 正、零、负折数")
        for row in result["paired_ap_differences"]:
            print(f"{row['comparison']} / {row['model']} / {row['mean']:+.4f} / {row['sd']:.4f} / {row['positive_folds']},{row['tied_folds']},{row['negative_folds']}")
        print("\nown=18项，quantity=22项，neighbor_attributes=58项；RF全部固定4个候选列。")
        print("这是已探索开发数据的稳定性检查；折间不独立，标准差不是置信区间。F1阈值按折验证标签选得，仅为开发参考。")
        print("原测试机构未参与监督或评价；测试标签未读取。全图已知无标签上下文仍可见。")
        print(f"完整记录：{output / 'summary.json'}")
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as error:
        print(f"开发区5折检查未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
