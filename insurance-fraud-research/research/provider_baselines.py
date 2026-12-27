"""Student-run, fixed-configuration provider baselines; validation only.

Model fitting has no validation labels. All three validation prediction files
are saved before validation labels are read. Test labels and graph edges are
never opened by this entry point. Tests use hand-built fixtures only.
"""

import argparse
import csv
import importlib.metadata
import json
import math
import statistics
import sys
import time
import uuid
import warnings
from collections import Counter
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_provider_data import FEATURES, digest, write_csv, write_json


APPROVED_BASELINE_SHA = "5f1de51446d95965f8303a1be1ef2064e2d2eac999fc4f0cbdb14617e11677f1"
ALLOWED_CSV = {"features.csv", "nodes.csv", "splits.csv", "train/labels.csv", "validation/labels.csv"}


def load_config(path, expected_sha=APPROVED_BASELINE_SHA):
    if digest(path) != expected_sha:
        raise ValueError("基线规则不匹配冻结版本；请先审核新版本")
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if (config["version"] != "provider_own_features_baselines_v1"
            or [model["id"] for model in config["models"]] != ["lr", "rf", "xgb"]):
        raise ValueError("基线规则版本或模型清单异常")
    return config


def check_packages(config):
    versions = {}
    for name, expected in config["package_versions"].items():
        try:
            found = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError(f"当前环境缺少{name}；请选择项目research/.venv/bin/python，并使用requirements_provider.txt") from error
        if found != expected:
            raise ValueError(f"{name}版本为{found}，冻结版本为{expected}；请先核对环境")
        versions[name] = found
    # Detect native-library problems before creating a partially trained run.
    import numpy
    import sklearn
    import xgboost
    return versions


def checked_rows(data, name, manifest, accessed):
    if name not in ALLOWED_CSV:
        raise ValueError(f"基线入口禁止读取：{name}")
    path = data / name
    if digest(path) != manifest["output_sha256"][name]:
        raise ValueError(f"{name}指纹不匹配准备记录")
    accessed[name] = manifest["output_sha256"][name]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{name}有重复列名")
        result = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in result):
            raise ValueError(f"{name}的CSV列数不一致")
    return fields, result


def keyed_rows(data, name, fields, manifest, accessed):
    header, rows = checked_rows(data, name, manifest, accessed)
    if set(header) != set(fields):
        raise ValueError(f"{name}列名不符合白名单")
    keyed = {}
    for row in rows:
        index = int(row["node_index"])
        if index < 0 or index in keyed:
            raise ValueError(f"{name}有重复或负数节点索引")
        keyed[index] = row
    return keyed


def read_labels(data, split, ids, manifest, accessed):
    labels = keyed_rows(data, f"{split}/labels.csv", ["node_index", "target"], manifest, accessed)
    if set(labels) != set(ids) or any(row["target"] not in {"0", "1"} for row in labels.values()):
        raise ValueError(f"{split}标签节点或二元取值异常")
    result = [int(labels[index]["target"]) for index in ids]
    if set(result) != {0, 1}:
        raise ValueError(f"{split}必须同时含两类标签")
    counts = manifest["split_counts"][split]
    if len(result) != counts["providers"] or sum(result) != counts["positive"]:
        raise ValueError(f"{split}标签计数与准备记录不一致")
    return result


def load_inputs(data, config):
    """Read own features, assignments and TRAIN labels only."""
    import numpy as np

    data = Path(data)
    manifest_path = data / "manifest.json"
    if digest(manifest_path) != config["prepared_manifest_sha256"]:
        raise ValueError("数据准备记录与本次固定输入不一致")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = json.loads((data / "run_status.json").read_text(encoding="utf-8"))
    if (status["status"] != "completed"
            or status["manifest_sha256"] != config["prepared_manifest_sha256"]
            or manifest["protocol_sha256"] != config["data_protocol_sha256"]):
        raise ValueError("数据准备未完成或数据规则版本异常")
    accessed = {"manifest.json": digest(manifest_path), "run_status.json": digest(data / "run_status.json")}
    nodes = keyed_rows(data, "nodes.csv", ["node_index", "Provider"], manifest, accessed)
    features = keyed_rows(data, "features.csv", ["node_index", *FEATURES], manifest, accessed)
    splits = keyed_rows(data, "splits.csv", ["node_index", "split"], manifest, accessed)
    indices = sorted(nodes)
    if (indices != list(range(manifest["nodes"])) or set(features) != set(nodes)
            or set(splits) != set(nodes) or len({row["Provider"] for row in nodes.values()}) != len(nodes)):
        raise ValueError("节点、特征或分区未一一对齐")
    assignment = {i: splits[i]["split"] for i in indices}
    if set(assignment.values()) != {"train", "validation", "test"}:
        raise ValueError("分区名称异常")
    for split, counts in manifest["split_counts"].items():
        if sum(name == split for name in assignment.values()) != counts["providers"]:
            raise ValueError("分区人数与记录不一致")
    matrix = np.array([[float(features[i][name]) if features[i][name] != "" else np.nan
                        for name in FEATURES] for i in indices], dtype=np.float64)
    if np.isinf(matrix).any():
        raise ValueError("自身特征包含无限值")
    train_ids = [i for i in indices if assignment[i] == "train"]
    val_ids = [i for i in indices if assignment[i] == "validation"]
    ytrain = np.array(read_labels(data, "train", train_ids, manifest, accessed), dtype=int)
    return {"manifest": manifest, "accessed": accessed, "matrix": matrix,
            "train_ids": train_ids, "validation_ids": val_ids, "ytrain": ytrain,
            "providers": {i: nodes[i]["Provider"] for i in indices}}


def fit_medians(train_matrix):
    import numpy as np
    medians, empty = [], []
    for j, name in enumerate(FEATURES):
        valid = train_matrix[:, j][~np.isnan(train_matrix[:, j])]
        if not len(valid):
            medians.append(0.0)
            empty.append(name)
        else:
            medians.append(float(statistics.median(valid)))
    return np.asarray(medians), empty


def impute(matrix, medians):
    import numpy as np
    result = np.where(np.isnan(matrix), medians, matrix)
    if not np.isfinite(result).all():
        raise ValueError("填补后的特征不是有限值")
    return result


def confusion(labels, scores, threshold):
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        if score >= threshold:
            tp += int(label == 1)
            fp += int(label == 0)
        else:
            tn += int(label == 0)
            fn += int(label == 1)
    return tp, fp, tn, fn


def choose_threshold(labels, scores):
    if len(labels) != len(scores) or not len(labels):
        raise ValueError("阈值选择需要非空且等长的标签与评分")
    if any(label not in {0, 1} for label in labels) or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("标签或概率评分无效")
    # Iterate high to low; update only on strictly better F1, retaining higher ties.
    candidates = [math.nextafter(float(max(scores)), math.inf), *sorted(set(map(float, scores)), reverse=True)]
    best_f1, best_threshold = Fraction(-1), candidates[0]
    for threshold in candidates:
        tp, fp, _, fn = confusion(labels, scores, threshold)
        denominator = 2 * tp + fp + fn
        value = Fraction(2 * tp, denominator) if denominator else Fraction(0)
        if value > best_f1:
            best_f1, best_threshold = value, threshold
    return best_threshold


def metrics(labels, scores, providers, budget_fraction=.05):
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(labels)) != 2 or len(labels) != len(providers) or len(set(providers)) != len(providers):
        raise ValueError("评价需要两类标签及一一对应的机构")
    threshold = choose_threshold(labels, scores)
    tp, fp, tn, fn = confusion(labels, scores, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    k = math.ceil(budget_fraction * len(labels))
    ranking = sorted(range(len(labels)), key=lambda i: (-float(scores[i]), providers[i]))
    found = sum(int(labels[i]) for i in ranking[:k])
    return {"ap": float(average_precision_score(labels, scores)),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "threshold": threshold, "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "mcc": (tp * tn - fp * fn) / math.sqrt(denominator) if denominator else 0.0,
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "top_budget": {"fraction": budget_fraction, "providers": k,
                           "positives_found": found, "precision": found / k,
                           "recall": found / sum(labels)}}


def make_model(specification, ytrain):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    params = dict(specification["params"])
    if specification["id"] == "lr":
        model = LogisticRegression(**params)
    elif specification["id"] == "rf":
        model = RandomForestClassifier(**params)
    elif specification["id"] == "xgb":
        params["scale_pos_weight"] = float(sum(ytrain == 0) / sum(ytrain == 1))
        model = XGBClassifier(**params)
    else:
        raise ValueError("未批准的模型类型")
    return model, params


def run_baselines(config_path, project, output, *, expected_config_sha=APPROVED_BASELINE_SHA, progress=print):
    import joblib
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config = load_config(config_path, expected_config_sha)
    versions = check_packages(config)
    data = project / config["prepared_data"]
    inputs = load_inputs(data, config)
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run_status.json"
    status = {"status": "running", "stage": "train_only_preprocessing",
              "python": sys.executable, "test_labels_read": False,
              "validation_labels_read": False}
    write_json(status_path, status)
    try:
        (output / "baseline_protocol.json").write_bytes(Path(config_path).read_bytes())
        train_ids, val_ids = inputs["train_ids"], inputs["validation_ids"]
        medians, empty = fit_medians(inputs["matrix"][train_ids])
        train = impute(inputs["matrix"][train_ids], medians)
        val = impute(inputs["matrix"][val_ids], medians)
        ytrain = inputs["ytrain"]
        preprocessing = {"feature_order": list(FEATURES), "fit_partition": "train",
                         "medians": dict(zip(FEATURES, medians.tolist())),
                         "all_missing_train_columns_filled_zero": empty}
        scores_by_model, model_logs = {}, {}
        for specification in config["models"]:
            model_id = specification["id"]
            progress(f"训练 {specification['name']}：只用训练区标签。")
            status["stage"] = f"fitting_{model_id}"
            write_json(status_path, status)
            model_dir = output / model_id
            model_dir.mkdir()
            model, effective_params = make_model(specification, ytrain)
            scaler = StandardScaler().fit(train) if model_id == "lr" else None
            xtrain = scaler.transform(train) if scaler is not None else train
            xval = scaler.transform(val) if scaler is not None else val
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=config["cpu_threads"]):
                warnings.simplefilter("always")
                model.fit(xtrain, ytrain)
                convergence = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
                if convergence:
                    raise ValueError(f"{model_id}未收敛；保留失败记录，不输出为完成的基线")
                class_index = list(model.classes_).index(1)
                scores = model.predict_proba(xval)[:, class_index]
            elapsed = time.perf_counter() - start
            if scores.shape != (len(val_ids),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError(f"{model_id}的概率输出异常")
            scores_by_model[model_id] = scores.tolist()
            bundle = {"classifier": model, "scaler": scaler, "medians": medians,
                      "feature_order": list(FEATURES), "positive_class": 1}
            joblib.dump(bundle, model_dir / "model.joblib")
            write_csv(model_dir / "validation_scores.csv", ["node_index", "Provider", "score"], (
                {"node_index": index, "Provider": inputs["providers"][index], "score": float(score)}
                for index, score in zip(val_ids, scores)))
            model_logs[model_id] = {"effective_parameters": effective_params,
                                    "fit_predict_seconds": elapsed,
                                    "warnings": [{"category": w.category.__name__, "message": str(w.message)} for w in caught]}
            write_json(model_dir / "fit_record.json", model_logs[model_id])
            if scaler is not None:
                preprocessing["lr_scaler"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
        write_json(output / "preprocessing.json", preprocessing)
        progress("三个模型及验证评分已保存，现在独立读取验证标签评价；不读取测试标签。")
        status.update(stage="validation_evaluation", validation_labels_read=True)
        write_json(status_path, status)
        yval = read_labels(data, "validation", val_ids, inputs["manifest"], inputs["accessed"])
        provider_order = [inputs["providers"][i] for i in val_ids]
        results = {}
        for model_id, scores in scores_by_model.items():
            result = metrics(yval, scores, provider_order, config["review_budget"]["fraction"])
            results[model_id] = result
            write_json(output / model_id / "validation_metrics.json", result)
        selected = sorted(results, key=lambda model_id: (-results[model_id]["ap"], model_id))[0]
        evaluation = {"partition": "validation", "providers": len(yval), "positives": sum(yval),
                      "constant_score_ap_reference": sum(yval) / len(yval),
                      "models": results, "selected_by_validation_ap": selected,
                      "thresholds_frozen": {name: r["threshold"] for name, r in results.items()},
                      "test_evaluation": None, "interpretation": config["interpretation"]}
        write_json(output / "evaluation.json", evaluation)
        summary_fields = ["model", "validation_ap", "roc_auc", "f1", "precision", "recall", "mcc", "threshold", "top_k_providers", "top_k_precision", "top_k_recall"]
        write_csv(output / "summary.csv", summary_fields, (
            {"model": name, "validation_ap": result["ap"],
             **{key: result[key] for key in ("roc_auc", "f1", "precision", "recall", "mcc", "threshold")},
             "top_k_providers": result["top_budget"]["providers"],
             "top_k_precision": result["top_budget"]["precision"], "top_k_recall": result["top_budget"]["recall"]}
            for name, result in results.items()))
        # Ensure the selected inputs were not changed during this run.
        for name, expected in inputs["accessed"].items():
            if digest(data / name) != expected:
                raise ValueError(f"{name}在训练过程中发生改变")
        hashes = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*"))
                  if p.is_file() and p != status_path}
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "python": sys.version, "package_versions": versions,
            "baseline_protocol_sha256": digest(config_path), "prepared_data": str(data),
            "input_sha256": inputs["accessed"],
            "code_sha256": {Path(__file__).name: digest(Path(__file__)),
                            "prepare_provider_data.py": digest(Path(__file__).with_name("prepare_provider_data.py"))},
            "output_sha256": hashes, "test_labels_read": False, "graph_read": False,
            "training_providers": len(train_ids), "validation_providers": len(val_ids),
            "feature_count": len(FEATURES), "model_fit_records": model_logs,
            "note": "首轮固定参数验证结果；未做独立测试或参数搜索。",
        })
        status.update(status="completed", stage="completed", selected_model=selected)
        return evaluation
    except Exception as error:
        status.update(status="failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="三个机构自身特征基线：训练＋验证，不打开测试标签")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_own_features_baselines_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="只检查依赖和输入，不拟合模型或读取验证/测试标签")
    args = parser.parse_args()
    try:
        config = load_config(args.protocol)
        check_packages(config)
        if args.check_only:
            inputs = load_inputs(project / config["prepared_data"], config)
            print(f"就绪：训练区{len(inputs['train_ids'])}家，验证区{len(inputs['validation_ids'])}家，18项自身特征。")
            print("没有训练、预测，未读取验证或测试标签。")
            return 0
        timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        output = args.output or project / "outputs/provider_baseline_runs" / f"{timestamp}_own_v1_{uuid.uuid4().hex[:8]}"
        print(f"本次基线输出目录：{output}", flush=True)
        result = run_baselines(args.protocol, project, output, progress=lambda message: print(message, flush=True))
        print("\n模型  验证AP  ROC-AUC  F1  Precision  Recall  MCC", flush=True)
        for name, scores in result["models"].items():
            print(name + "  " + "  ".join(f"{scores[key]:.4f}" for key in ("ap", "roc_auc", "f1", "precision", "recall", "mcc")), flush=True)
        print(f"按验证AP选出的首轮模型：{result['selected_by_validation_ap']}", flush=True)
        print("F1等使用验证标签选得的阈值，属于开发结果。测试区未使用。", flush=True)
        print(f"完整记录：{output / 'evaluation.json'}", flush=True)
    except (OSError, ValueError, KeyError, ImportError, csv.Error) as error:
        print(f"基线运行未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
