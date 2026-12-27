"""Four fixed CPU neural controls, student-launched; validation after fitting.

Two root/mean message-passing layers, separately parameterized by relation.
This is a GraphSAGE-style implementation, not a reproduction of all settings
in the original paper. No PyG extension, sampling, attention or label input.
"""

import argparse
import importlib.metadata
import json
import random
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
from torch import nn

from prepare_provider_data import FEATURES, digest, write_csv, write_json
from provider_baselines import fit_medians, impute, load_config as load_base_config, load_inputs, metrics, read_labels
from provider_neighbor_baselines import load_edges


APPROVED_NEURAL_SHA = "36c9973446b91e037e61e432b616f1c4be9a7ae54b57db3ad8df8ba3d7845812"
VARIANTS = (("mlp", ()), ("sage_patient", ("shared_patient",)),
            ("sage_physician", ("shared_physician",)),
            ("sage_both", ("shared_patient", "shared_physician")))
ORDER = ("own_lr", "own_rf", "own_xgb", *(name for name, _ in VARIANTS))


def load_context(path, project, expected_sha=APPROVED_NEURAL_SHA):
    path, project = Path(path), Path(project)
    if digest(path) != expected_sha:
        raise ValueError("神经网络规则不匹配冻结v1")
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["version"] != "provider_neural_baselines_v1"
            or [(v["id"], tuple(v["relations"])) for v in config["variants"]] != list(VARIANTS)
            or config["architecture"]["input_features"] != 18
            or config["architecture"]["hidden_layers"] != 2
            or config["training"]["device"] != "cpu"
            or config["training"]["dtype"] != "float32"
            or config["training"]["optimizer"] != "AdamW"
            or config["training"]["epochs"] < 1):
        raise ValueError("网络结构、训练设置或变体清单异常")
    if digest(Path(__file__).with_name("provider_neighbor_baselines.py")) != config["neighbor_helper_sha256"]:
        raise ValueError("公共图读入程序已改变，需审核版本")
    # Metadata verification intentionally does not import XGBoost. Importing its
    # native OpenMP runtime into a PyTorch training process can cause deadlocks.
    if "xgboost" in sys.modules:
        raise RuntimeError("当前进程已载入XGBoost；请从run.py菜单9独立启动网络入口")
    neighbor_path = project / config["neighbor_protocol"]
    if digest(neighbor_path) != config["neighbor_protocol_sha256"]:
        raise ValueError("公共邻居规则的指纹不一致")
    neighbor = json.loads(neighbor_path.read_text(encoding="utf-8"))
    for name, sha in neighbor["base_helpers_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(f"{name}公共辅助程序指纹已改变")
    base = load_base_config(project / neighbor["base_protocol"], neighbor["base_protocol_sha256"])
    for key in ("prepared_data", "prepared_manifest_sha256", "data_protocol_sha256"):
        if base[key] != neighbor[key]:
            raise ValueError("公共规则的数据设置不同")
    reference = project / neighbor["own_reference_run"]
    if digest(reference / "run_manifest.json") != neighbor["own_reference_manifest_sha256"]:
        raise ValueError("原自身基线记录指纹不同")
    reference_manifest = json.loads((reference / "run_manifest.json").read_text(encoding="utf-8"))
    reference_status = json.loads((reference / "run_status.json").read_text(encoding="utf-8"))
    if (reference_status["status"] != "completed" or reference_manifest["test_labels_read"]
            or reference_manifest["graph_read"]
            or reference_manifest["baseline_protocol_sha256"] != neighbor["base_protocol_sha256"]
            or reference_manifest["input_sha256"]["manifest.json"] != neighbor["prepared_manifest_sha256"]
            or reference_manifest["package_versions"] != base["package_versions"]):
        raise ValueError("原自身基线不是已完成的相同设置")
    if config["prepared_manifest_sha256"] != neighbor["prepared_manifest_sha256"]:
        raise ValueError("神经网络与原基线的数据准备版本不同")
    versions = {}
    for name, expected in {**base["package_versions"], **config["additional_package_versions"]}.items():
        found = importlib.metadata.version(name)
        if found != expected:
            raise ValueError(f"{name}版本为{found}，预定版本为{expected}")
        versions[name] = found
    return config, neighbor, base, versions, reference, reference_manifest


def mean_adjacency(pairs, node_count):
    """A_ij=1/degree(i) for j in neighbors(i); absent rows are zero."""
    if node_count < 1 or len(pairs) != len(set(pairs)) or any(not 0 <= a < b < node_count for a, b in pairs):
        raise ValueError("稀疏邻接端点、重复边或节点数异常")
    degree = Counter(node for pair in pairs for node in pair)
    rows, columns, values = [], [], []
    for a, b in pairs:
        rows.extend((a, b))
        columns.extend((b, a))
        values.extend((1.0 / degree[a], 1.0 / degree[b]))
    indices = torch.tensor([rows, columns], dtype=torch.int64)
    weights = torch.tensor(values, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, weights, (node_count, node_count), device="cpu", check_invariants=True).coalesce()


class RootMeanNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, relations=(), dropout=.3):
        super().__init__()
        self.relations = tuple(relations)
        # Shared components are initialized before any relation-specific weights.
        self.roots = nn.ModuleList([nn.Linear(input_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim)])
        self.readout = nn.Linear(hidden_dim, 1)
        self.neighbors = nn.ModuleList([
            nn.ModuleDict({r: nn.Linear(width, hidden_dim, bias=False) for r in self.relations})
            for width in (input_dim, hidden_dim)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, adjacency):
        h = x
        for root, neighbors in zip(self.roots, self.neighbors):
            updated = root(h)
            for relation in self.relations:
                updated = updated + neighbors[relation](torch.sparse.mm(adjacency[relation], h))
            h = self.dropout(torch.relu(updated))
        return self.readout(h).squeeze(-1)


def training_loss(logits, train_ids, ytrain, positive_weight):
    if (train_ids.ndim != 1 or ytrain.ndim != 1 or len(train_ids) != len(ytrain)
            or len(train_ids) == 0 or len(torch.unique(train_ids)) != len(train_ids)
            or torch.any(train_ids < 0) or torch.any(train_ids >= len(logits))):
        raise ValueError("训练索引或标签未一一对齐")
    # There is deliberately no full-graph target tensor.
    return nn.functional.binary_cross_entropy_with_logits(
        logits[train_ids], ytrain, pos_weight=positive_weight, reduction="mean")


def prepare_inputs(project, neighbor, base):
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    data = Path(project) / neighbor["prepared_data"]
    inputs = load_inputs(data, base)  # Reads training targets only.
    edges = load_edges(data, inputs)
    medians, empty = fit_medians(inputs["matrix"][inputs["train_ids"]])
    own = impute(inputs["matrix"], medians)
    scaler = StandardScaler().fit(own[inputs["train_ids"]])
    scaled = scaler.transform(own).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("神经网络标准化输入出现非有限值")
    x = torch.tensor(scaled.tolist(), dtype=torch.float32, device="cpu")
    adjacency = {relation: mean_adjacency(pairs, len(x)) for relation, pairs in edges.items()}
    preprocessing = {"fit_partition": "train", "feature_order": list(FEATURES),
                     "medians": dict(zip(FEATURES, medians.tolist())),
                     "all_missing_train_columns_filled_zero": empty,
                     "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                     "model_dtype": "float32"}
    return data, inputs, x, adjacency, preprocessing


def fit_network(x, adjacency, train_ids, ytrain, relations, architecture, training, progress=lambda _: None):
    import numpy as np

    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(training["threads"])
    torch.use_deterministic_algorithms(training["deterministic_algorithms"])
    model = RootMeanNetwork(x.shape[1], architecture["hidden_dim"], relations, architecture["dropout"])
    torch.manual_seed(seed)  # Align stochastic training streams after initialization.
    ids = torch.tensor(train_ids, dtype=torch.int64)
    target = torch.tensor(list(map(float, ytrain)), dtype=torch.float32)
    if set(target.tolist()) != {0., 1.}:
        raise ValueError("训练标签必须含0与1")
    weight = torch.tensor([float(sum(target == 0) / sum(target == 1))], dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    history = []
    start = time.perf_counter()
    for epoch in range(1, training["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, adjacency)
        loss = training_loss(logits, ids, target, weight)
        if not bool(torch.isfinite(loss)):
            raise ValueError("训练损失不是有限值")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        history.append({"epoch": epoch, "pre_update_train_loss": float(loss.detach()), "pre_clip_grad_norm": float(norm)})
        if epoch == 1 or epoch % training["log_every"] == 0 or epoch == training["epochs"]:
            progress(f"  第{epoch}/{training['epochs']}轮，训练损失 {history[-1]['pre_update_train_loss']:.4f}")
    model.eval()
    record = {"epochs": training["epochs"], "checkpoint_epoch": training["epochs"],
              "checkpoint_selection": "fixed_final_epoch_no_validation_access",
              "seed": seed, "positive_weight": float(weight[0]),
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "fit_seconds": time.perf_counter() - start, "device": "cpu", "dtype": "float32",
              "validation_labels_used_for_training": False}
    return model, history, record


def comparison_rows(own, neural):
    best_own = max(result["ap"] for result in own.values())
    mlp_ap = neural["mlp"]["ap"]
    rows = []
    for model, result in own.items():
        rows.append({"model": f"own_{model}", "parameters": None, "epochs": None, "ap": result["ap"],
                     "delta_mlp_ap": result["ap"] - mlp_ap, "delta_best_own_ap": result["ap"] - best_own,
                     "roc_auc": result["roc_auc"], "f1": result["f1"],
                     "top_k_precision": result["top_budget"]["precision"], "top_k_recall": result["top_budget"]["recall"]})
    for name, _ in VARIANTS:
        result = neural[name]
        rows.append({"model": name, "parameters": result["parameter_count"], "epochs": result["epochs"],
                     "ap": result["ap"], "delta_mlp_ap": result["ap"] - mlp_ap,
                     "delta_best_own_ap": result["ap"] - best_own, "roc_auc": result["roc_auc"], "f1": result["f1"],
                     "top_k_precision": result["top_budget"]["precision"], "top_k_recall": result["top_budget"]["recall"]})
    selected = sorted(rows, key=lambda row: (-row["ap"], ORDER.index(row["model"])))[0]
    return rows, selected


def run_neural(protocol_path, project, output, *, expected_sha=APPROVED_NEURAL_SHA, progress=print):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config, neighbor, base, versions, reference, reference_manifest = load_context(protocol_path, project, expected_sha)
    data, inputs, x, adjacency, preprocessing = prepare_inputs(project, neighbor, base)
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run_status.json"
    status = {"status": "running", "stage": "setup", "validation_labels_read": False, "test_labels_read": False,
              "python": sys.executable, "seed": config["training"]["seed"]}
    write_json(status_path, status)
    try:
        (output / "neural_protocol.json").write_bytes(Path(protocol_path).read_bytes())
        (output / "neighbor_protocol.json").write_bytes((project / config["neighbor_protocol"]).read_bytes())
        write_json(output / "preprocessing.json", preprocessing)
        write_json(output / "graph_checks.json", {r: {"nodes": len(x), "directed_entries": a._nnz(),
                                                        "shape": list(a.shape), "format": "COO, row mean, no self loops"}
                                                    for r, a in adjacency.items()})
        records, scores_by_variant = {}, {}
        for specification in config["variants"]:
            name, relations = specification["id"], specification["relations"]
            progress(f"\n{name}：固定{config['training']['epochs']}轮，仅训练区监督。")
            status["stage"] = f"fit_{name}"
            write_json(status_path, status)
            model_dir = output / name
            model_dir.mkdir()
            model, history, record = fit_network(x, adjacency, inputs["train_ids"], inputs["ytrain"], relations,
                                                  config["architecture"], config["training"], progress)
            with torch.no_grad():
                probabilities = torch.sigmoid(model(x, adjacency)[inputs["validation_ids"]])
            if probabilities.shape != (len(inputs["validation_ids"]),) or not bool(torch.isfinite(probabilities).all()):
                raise ValueError("神经网络验证评分数值或形状异常")
            scores = probabilities.tolist()
            torch.save(model.state_dict(), model_dir / "model_state.pt")
            write_json(model_dir / "architecture.json", {"architecture": config["architecture"], "relations": relations,
                                                           "checkpoint_epoch": record["checkpoint_epoch"], "requires_full_static_graph": True})
            write_json(model_dir / "fit_record.json", record)
            write_csv(model_dir / "training_loss.csv", list(history[0]), history)
            write_csv(model_dir / "validation_scores.csv", ["node_index", "Provider", "score"], (
                {"node_index": index, "Provider": inputs["providers"][index], "score": score}
                for index, score in zip(inputs["validation_ids"], scores)))
            records[name], scores_by_variant[name] = record, scores
        progress("\n4个最终模型及验证评分已保存，现在读取验证标签评价；不读取测试标签。")
        status.update(stage="validation_evaluation", validation_labels_read=True)
        write_json(status_path, status)
        val_ids = inputs["validation_ids"]
        yval = read_labels(data, "validation", val_ids, inputs["manifest"], inputs["accessed"])
        providers = [inputs["providers"][i] for i in val_ids]
        results = {}
        for name, scores in scores_by_variant.items():
            result = metrics(yval, scores, providers, base["review_budget"]["fraction"])
            result.update(parameter_count=records[name]["parameter_count"], epochs=records[name]["epochs"])
            results[name] = result
            write_json(output / name / "validation_metrics.json", result)
        reference_eval = reference / "evaluation.json"
        expected_reference_eval = reference_manifest["output_sha256"]["evaluation.json"]
        if digest(reference_eval) != expected_reference_eval:
            raise ValueError("原自身基线评价文件指纹改变")
        own = json.loads(reference_eval.read_text(encoding="utf-8"))
        if own["providers"] != len(yval) or own["positives"] != sum(yval) or own["partition"] != "validation":
            raise ValueError("自身参照评价人群不一致")
        (output / "own_reference_evaluation.json").write_bytes(reference_eval.read_bytes())
        rows, selected = comparison_rows(own["models"], results)
        write_csv(output / "comparison.csv", list(rows[0]), rows)
        evaluation = {"partition": "validation", "providers": len(yval), "positive_labels": sum(yval),
                      "neural_models": results, "own_reference_models": own["models"], "comparisons": rows,
                      "selected_across_seven": selected, "test_evaluation": None, "limitations": config["limitations"]}
        write_json(output / "evaluation.json", evaluation)
        for name, expected in inputs["accessed"].items():
            if digest(data / name) != expected:
                raise ValueError(f"{name}在运行期间改变")
        if digest(protocol_path) != expected_sha:
            raise ValueError("神经网络规则在运行期间改变")
        hashes = {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*"))
                  if path.is_file() and path != status_path}
        helper_files = ["prepare_provider_data.py", "provider_baselines.py", "provider_neighbor_baselines.py"]
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "package_versions": versions, "neural_protocol_sha256": digest(protocol_path), "prepared_data": str(data),
            "input_sha256": inputs["accessed"], "reference_manifest_sha256": neighbor["own_reference_manifest_sha256"],
            "reference_evaluation_sha256": expected_reference_eval,
            "code_sha256": {Path(__file__).name: digest(Path(__file__)),
                            **{name: digest(Path(__file__).with_name(name)) for name in helper_files}},
            "output_sha256": hashes, "training": config["training"], "model_fit_records": records,
            "training_providers": len(inputs["train_ids"]), "validation_providers": len(val_ids),
            "feature_count": 18, "test_labels_read": False, "validation_used_for_epoch_selection": False,
            "visibility": config["visibility"], "torch_build": torch.__config__.show(),
        })
        status.update(status="completed", stage="completed", selected=selected)
        return evaluation
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="MLP与基础GNN固定配置对照：CPU，仅训练＋验证")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_neural_baselines_v1.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="仅核对输入和稀疏图，不拟合网络或读取验证/测试标签")
    args = parser.parse_args()
    try:
        if args.check_only:
            config, neighbor, base, _, _, _ = load_context(args.protocol, project)
            _, inputs, x, adjacency, _ = prepare_inputs(project, neighbor, base)
            print(f"就绪：{len(x)}家机构，18项输入，训练{len(inputs['train_ids'])}家；" +
                  "，".join(f"{name}稀疏条目{a._nnz()}" for name, a in adjacency.items()))
            print("未拟合网络，未读取验证/测试标签，未产生模型性能结果。")
            return 0
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        output = args.output or project / "outputs/provider_neural_runs" / f"{stamp}_neural_v1_{uuid.uuid4().hex[:8]}"
        print(f"本次神经网络对照目录：{output}", flush=True)
        result = run_neural(args.protocol, project, output, progress=lambda message: print(message, flush=True))
        print("\n模型  验证AP  比MLP  比最佳自身基线  F1  参数量", flush=True)
        for row in result["comparisons"]:
            parameters = "参照" if row["parameters"] is None else str(row["parameters"])
            print(f"{row['model']}  {row['ap']:.4f}  {row['delta_mlp_ap']:+.4f}  {row['delta_best_own_ap']:+.4f}  {row['f1']:.4f}  {parameters}", flush=True)
        print(f"七组验证AP最高：{result['selected_across_seven']['model']}", flush=True)
        print("固定最后一轮结果；测试标签未使用，单次验证不等于稳定优势或创新结论。", flush=True)
        print(f"完整记录：{output / 'evaluation.json'}", flush=True)
    except KeyboardInterrupt:
        print("已中断，本次记录保留为interrupted。", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print(f"神经网络对照未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
