"""Predeclared checkpoint selection and paired initialization checks.

Validation is explicitly used for checkpoint selection, never gradients or
adaptive stopping. The original v1 fixed-final-epoch code remains immutable.
"""

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch

from prepare_provider_data import digest, write_csv, write_json
from provider_baselines import metrics, read_labels
from provider_neural_baselines import RootMeanNetwork, VARIANTS, load_context as load_v1_context, prepare_inputs, training_loss


APPROVED_SELECTION_SHA = "4f4e9e4dba3f263bfa475e04779506cbec7d4aa1638531eb5f7e8155c79109c2"


def load_context(path, project, expected_sha=APPROVED_SELECTION_SHA):
    path, project = Path(path), Path(project)
    if digest(path) != expected_sha:
        raise ValueError("轮次选择规则不匹配冻结v2")
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config["version"] != "provider_neural_checkpoint_selection_v2"
            or config["seeds"] != [42, 43, 44]
            or not config["evaluation_epochs"]
            or config["evaluation_epochs"] != sorted(set(config["evaluation_epochs"]))
            or config["evaluation_epochs"][0] < 1
            or config["evaluation_epochs"][-1] != config["max_epochs"]):
        raise ValueError("种子、候选轮次或规则版本异常")
    if digest(Path(__file__).with_name("provider_neural_baselines.py")) != config["v1_helper_sha256"]:
        raise ValueError("v1网络公共代码已改变，需先审核版本")
    v1, neighbor, base, versions, reference, reference_manifest = load_v1_context(
        project / config["v1_protocol"], project, config["v1_protocol_sha256"])
    if v1["training"]["epochs"] != config["max_epochs"]:
        raise ValueError("v2训练预算与v1不同")
    prior = project / config["prior_v1_run"]
    if digest(prior / "run_manifest.json") != config["prior_v1_manifest_sha256"]:
        raise ValueError("原v1末轮记录指纹改变")
    prior_manifest = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
    prior_status = json.loads((prior / "run_status.json").read_text(encoding="utf-8"))
    if (prior_status["status"] != "completed" or prior_manifest["test_labels_read"]
            or prior_manifest["validation_used_for_epoch_selection"]
            or prior_manifest["neural_protocol_sha256"] != config["v1_protocol_sha256"]
            or prior_manifest["input_sha256"]["manifest.json"] != v1["prepared_manifest_sha256"]
            or prior_manifest["training"] != v1["training"]):
        raise ValueError("原v1末轮实验设置不一致")
    return config, {"v1": v1, "neighbor": neighbor, "base": base, "versions": versions,
                    "reference": reference, "reference_manifest": reference_manifest,
                    "prior": prior, "prior_manifest": prior_manifest}


def frozen_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def better_checkpoint(ap, epoch, best_ap, best_epoch):
    if not math.isfinite(ap) or not 0 <= ap <= 1:
        raise ValueError("候选验证AP不是有效数值")
    return best_epoch is None or ap > best_ap or (ap == best_ap and epoch < best_epoch)


@torch.no_grad()
def evaluate_checkpoint(model, x, adjacency, train_ids, ytrain, val_ids, yval, weight):
    from sklearn.metrics import average_precision_score
    previous_mode = model.training
    model.eval()
    try:
        logits = model(x, adjacency)
        scores = torch.sigmoid(logits[val_ids]).tolist()
        train_eval_loss = training_loss(logits, train_ids, ytrain, weight)
        validation_eval_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[val_ids], yval, pos_weight=weight, reduction="mean")
        values = {"validation_ap": float(average_precision_score(yval.tolist(), scores)),
                  "train_eval_weighted_bce": float(train_eval_loss),
                  "validation_eval_weighted_bce": float(validation_eval_loss)}
        if any(not math.isfinite(v) for v in values.values()):
            raise ValueError("轮次检查出现非有限值")
        return values, scores
    finally:
        model.train(previous_mode)


def fit_selected(x, adjacency, train_ids, ytrain, val_ids, yval, relations, architecture,
                 training, evaluation_epochs, progress=lambda _: None, evaluator=evaluate_checkpoint):
    import numpy as np
    random.seed(training["seed"])
    np.random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    torch.set_num_threads(training["threads"])
    torch.use_deterministic_algorithms(training["deterministic_algorithms"])
    model = RootMeanNetwork(x.shape[1], architecture["hidden_dim"], relations, architecture["dropout"])
    torch.manual_seed(training["seed"])
    ids = torch.tensor(train_ids, dtype=torch.int64)
    target = torch.tensor(list(map(float, ytrain)), dtype=torch.float32)
    vids = torch.tensor(val_ids, dtype=torch.int64)
    vtarget = torch.tensor(list(map(float, yval)), dtype=torch.float32)
    if (set(target.tolist()) != {0., 1.} or set(vtarget.tolist()) != {0., 1.}
            or len(vids) != len(vtarget) or set(train_ids) & set(val_ids)):
        raise ValueError("训练/验证标签、索引或两区隔离异常")
    if not evaluation_epochs or sorted(set(evaluation_epochs)) != list(evaluation_epochs) or evaluation_epochs[-1] != training["epochs"]:
        raise ValueError("候选轮次需升序、去重且包含末轮")
    weight = torch.tensor([float(sum(target == 0) / sum(target == 1))], dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["lr"], weight_decay=training["weight_decay"])
    trace, curves, scores_by_epoch = [], [], {}
    best_ap, best_epoch, best_state, best_scores = -1., None, None, None
    started = time.perf_counter()
    for epoch in range(1, training["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, adjacency)
        loss = training_loss(logits, ids, target, weight)
        if not bool(torch.isfinite(loss)):
            raise ValueError("训练损失不是有限值")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        trace.append({"epoch": epoch, "pre_update_train_loss": float(loss.detach()), "pre_clip_grad_norm": float(norm)})
        if epoch in evaluation_epochs:
            rng_before = torch.get_rng_state().clone()
            values, scores = evaluator(model, x, adjacency, ids, target, vids, vtarget, weight)
            if not torch.equal(rng_before, torch.get_rng_state()):
                raise ValueError("验证评估消耗了训练随机流，不能与v1轨迹直接比较")
            row = {"epoch": epoch, **values}
            curves.append(row)
            scores_by_epoch[epoch] = list(scores)
            if better_checkpoint(values["validation_ap"], epoch, best_ap, best_epoch):
                best_ap, best_epoch = values["validation_ap"], epoch
                best_state, best_scores = frozen_state(model), list(scores)
            progress(f"  第{epoch}/{training['epochs']}轮：验证AP {values['validation_ap']:.4f}；当前最佳第{best_epoch}轮 {best_ap:.4f}")
    final_state = frozen_state(model)
    record = {"seed": training["seed"], "epochs": training["epochs"], "best_epoch": best_epoch,
              "best_validation_ap": best_ap, "final_validation_ap": curves[-1]["validation_ap"],
              "candidate_epochs": list(evaluation_epochs), "validation_evaluations": len(curves),
              "parameter_count": sum(p.numel() for p in model.parameters()), "fit_seconds": time.perf_counter() - started,
              "positive_weight": float(weight[0]), "validation_for_gradient_updates": False,
              "validation_for_checkpoint_selection": True, "adaptive_stopping": False,
              "checkpoint_ties": "earliest_epoch", "evaluation_preserves_rng": True}
    return {"best_state": best_state, "final_state": final_state, "best_scores": best_scores,
            "final_scores": scores_by_epoch[training["epochs"]], "scores_by_epoch": scores_by_epoch,
            "trace": trace, "curves": curves, "record": record}


def mean_sd(values):
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else None, "n": len(values)}


def summarize(results, seeds, best_own_ap):
    expected = {(seed, name) for seed in seeds for name, _ in VARIANTS}
    if len(results) != len(expected) or {(row["seed"], row["model"]) for row in results} != expected:
        raise ValueError("必须保留每个预定种子、网络的全部结果")
    lookup = {(row["seed"], row["model"]): row for row in results}
    summary = {}
    for name, _ in VARIANTS:
        own_rows = [lookup[(seed, name)] for seed in seeds]
        paired = [row["best_ap"] - lookup[(row["seed"], "mlp")]["best_ap"] for row in own_rows]
        summary[name] = {"best_ap": mean_sd([row["best_ap"] for row in own_rows]),
                         "final_ap": mean_sd([row["final_ap"] for row in own_rows]),
                         "delta_best_minus_final": mean_sd([row["best_ap"] - row["final_ap"] for row in own_rows]),
                         "paired_delta_vs_mlp": mean_sd(paired),
                         "delta_vs_best_own": mean_sd([row["best_ap"] - best_own_ap for row in own_rows]),
                         "wins_vs_mlp": sum(delta > 0 for delta in paired),
                         "wins_vs_best_own": sum(row["best_ap"] > best_own_ap for row in own_rows),
                         "best_epochs": [row["best_epoch"] for row in own_rows]}
    return summary


def prior_final_drift(prior, prior_manifest, name, ids, scores):
    relative = f"{name}/validation_scores.csv"
    path = prior / relative
    expected = prior_manifest["output_sha256"][relative]
    if digest(path) != expected:
        raise ValueError("原v1评分指纹改变")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    old = {int(row["node_index"]): float(row["score"]) for row in rows}
    if len(old) != len(rows) or set(old) != set(ids):
        raise ValueError("v1参照评分的节点未对齐")
    drift = max(abs(old[index] - score) for index, score in zip(ids, scores))
    if drift > 1e-6:
        raise ValueError(f"seed42/{name}末轮评分与v1漂移{drift}，需检查轨迹一致性")
    return {"sha256": expected, "max_absolute_score_drift": drift, "tolerance": 1e-6}


def run_selection(protocol_path, project, output, *, expected_sha=APPROVED_SELECTION_SHA, progress=print):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有输出：{output}")
    config, context = load_context(protocol_path, project, expected_sha)
    data, inputs, x, adjacency, preprocessing = prepare_inputs(project, context["neighbor"], context["base"])
    # This new protocol explicitly allows validation targets for selection.
    val_ids = inputs["validation_ids"]
    yval = read_labels(data, "validation", val_ids, inputs["manifest"], inputs["accessed"])
    providers = [inputs["providers"][i] for i in val_ids]
    output.mkdir(parents=True, exist_ok=False)
    status_path = output / "run_status.json"
    status = {"status": "running", "stage": "setup", "validation_labels_read": True,
              "validation_for_checkpoint_selection": True, "validation_for_gradient_updates": False,
              "test_labels_read": False, "completed_fits": 0}
    write_json(status_path, status)
    try:
        (output / "selection_protocol.json").write_bytes(Path(protocol_path).read_bytes())
        (output / "v1_protocol.json").write_bytes((project / config["v1_protocol"]).read_bytes())
        write_json(output / "preprocessing.json", preprocessing)
        results, model_records, drift_records = [], {}, {}
        for seed in config["seeds"]:
            for name, relations in VARIANTS:
                progress(f"\nseed={seed} / {name}：完整训练{config['max_epochs']}轮，按预定轮次选择。")
                status["stage"] = f"fit_{seed}_{name}"
                write_json(status_path, status)
                folder = output / f"seed_{seed}" / name
                folder.mkdir(parents=True)
                training = {**context["v1"]["training"], "seed": seed}
                fitted = fit_selected(x, adjacency, inputs["train_ids"], inputs["ytrain"], val_ids, yval,
                                      relations, context["v1"]["architecture"], training, config["evaluation_epochs"], progress)
                torch.save(fitted["best_state"], folder / "best_state.pt")
                torch.save(fitted["final_state"], folder / "final_state.pt")
                write_json(folder / "fit_record.json", fitted["record"])
                write_csv(folder / "training_loss.csv", list(fitted["trace"][0]), fitted["trace"])
                write_csv(folder / "validation_curve.csv", list(fitted["curves"][0]), fitted["curves"])
                for label, scores in (("best", fitted["best_scores"]), ("final", fitted["final_scores"])):
                    write_csv(folder / f"{label}_validation_scores.csv", ["node_index", "Provider", "score"], (
                        {"node_index": index, "Provider": provider, "score": score}
                        for index, provider, score in zip(val_ids, providers, scores)))
                write_csv(folder / "validation_scores_by_epoch.csv", ["epoch", "node_index", "score"], (
                    {"epoch": epoch, "node_index": index, "score": score}
                    for epoch, scores in fitted["scores_by_epoch"].items() for index, score in zip(val_ids, scores)))
                best_metrics = metrics(yval, fitted["best_scores"], providers, context["base"]["review_budget"]["fraction"])
                if abs(best_metrics["ap"] - fitted["record"]["best_validation_ap"]) > 1e-12:
                    raise ValueError("最佳模型评分与轮次选择AP不一致")
                write_json(folder / "best_validation_metrics.json", best_metrics)
                if seed == 42:
                    drift_records[name] = prior_final_drift(context["prior"], context["prior_manifest"], name, val_ids, fitted["final_scores"])
                results.append({"seed": seed, "model": name, "best_epoch": fitted["record"]["best_epoch"],
                                "best_ap": best_metrics["ap"], "final_ap": fitted["record"]["final_validation_ap"],
                                "best_f1": best_metrics["f1"], "parameters": fitted["record"]["parameter_count"]})
                model_records[f"{seed}/{name}"] = fitted["record"]
                status["completed_fits"] += 1
                write_json(status_path, status)
        reference_eval = context["reference"] / "evaluation.json"
        expected_ref = context["reference_manifest"]["output_sha256"]["evaluation.json"]
        if digest(reference_eval) != expected_ref:
            raise ValueError("原自身基线评价指纹改变")
        own = json.loads(reference_eval.read_text(encoding="utf-8"))
        best_own = max(v["ap"] for v in own["models"].values())
        summary = summarize(results, config["seeds"], best_own)
        lookup = {(row["seed"], row["model"]): row for row in results}
        detailed = [{**row, "delta_best_minus_final": row["best_ap"] - row["final_ap"],
                     "paired_delta_vs_mlp": row["best_ap"] - lookup[(row["seed"], "mlp")]["best_ap"],
                     "delta_vs_best_own": row["best_ap"] - best_own} for row in results]
        write_csv(output / "runs.csv", list(detailed[0]), detailed)
        summary_rows = [{"model": name, **{f"{metric}_{stat}": values[metric][stat]
                         for metric in ("best_ap", "final_ap", "delta_best_minus_final", "paired_delta_vs_mlp", "delta_vs_best_own")
                         for stat in ("mean", "sd")}, "wins_vs_mlp": values["wins_vs_mlp"],
                         "wins_vs_best_own": values["wins_vs_best_own"]} for name, values in summary.items()]
        write_csv(output / "summary.csv", list(summary_rows[0]), summary_rows)
        write_json(output / "prior_v1_consistency.json", drift_records)
        chosen = sorted(summary, key=lambda name: (-summary[name]["best_ap"]["mean"], [v for v, _ in VARIANTS].index(name)))[0]
        evaluation = {"partition": "validation", "seeds": config["seeds"], "providers": len(yval),
                      "positive_labels": sum(yval), "runs": detailed, "summary": summary, "best_own_reference_ap": best_own,
                      "highest_neural_mean_ap_model": chosen,
                      "highest_neural_mean_beats_own": summary[chosen]["best_ap"]["mean"] > best_own,
                      "test_evaluation": None, "interpretation": config["interpretation"], "followup_limit": config["followup_limit"]}
        write_json(output / "evaluation.json", evaluation)
        for name, expected in inputs["accessed"].items():
            if digest(data / name) != expected:
                raise ValueError(f"{name}在本轮运行中改变")
        if digest(protocol_path) != expected_sha or digest(context["prior"] / "run_manifest.json") != config["prior_v1_manifest_sha256"]:
            raise ValueError("规则或v1参照记录在运行中改变")
        hashes = {str(path.relative_to(output)): digest(path) for path in sorted(output.rglob("*"))
                  if path.is_file() and path != status_path}
        helper_files = ["prepare_provider_data.py", "provider_baselines.py", "provider_neighbor_baselines.py", "provider_neural_baselines.py"]
        write_json(output / "run_manifest.json", {
            "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "python": sys.version,
            "package_versions": context["versions"], "selection_protocol_sha256": digest(protocol_path),
            "input_sha256": inputs["accessed"], "prepared_data": str(data), "model_fit_records": model_records,
            "prior_v1_manifest_sha256": config["prior_v1_manifest_sha256"], "reference_evaluation_sha256": expected_ref,
            "code_sha256": {Path(__file__).name: digest(Path(__file__)),
                            **{name: digest(Path(__file__).with_name(name)) for name in helper_files}},
            "output_sha256": hashes, "validation_for_gradient_updates": False,
            "validation_for_checkpoint_selection": True, "test_labels_read": False,
            "fits": len(results), "candidate_evaluations": sum(v["validation_evaluations"] for v in model_records.values()),
            "seed42_prior_consistency": drift_records, "statistical_scope": "initialization variation on one fixed data split only"})
        status.update(status="completed", stage="completed")
        return evaluation
    except BaseException as error:
        status.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        write_json(status_path, status)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="三种子、固定轮次检查：验证选checkpoint，测试标签不读取")
    parser.add_argument("--protocol", type=Path, default=project / "research/protocols/provider_neural_checkpoint_selection_v2.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="只核对输入，不读取验证标签、不训练模型")
    args = parser.parse_args()
    try:
        if args.check_only:
            config, context = load_context(args.protocol, project)
            _, inputs, _, _, _ = prepare_inputs(project, context["neighbor"], context["base"])
            print(f"就绪：训练{len(inputs['train_ids'])}家、验证{len(inputs['validation_ids'])}家；预定12次训练。")
            print("未训练，未读取验证/测试标签。正式运行将使用验证标签选轮次。")
            return 0
        stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
        output = args.output or project / "outputs/provider_neural_selection_runs" / f"{stamp}_selection_v2_{uuid.uuid4().hex[:8]}"
        print(f"本轮输出目录：{output}", flush=True)
        result = run_selection(args.protocol, project, output, progress=lambda message: print(message, flush=True))
        print("\n种子 模型 最佳轮次 最佳验证AP 末轮AP 比同种子MLP 比最佳自身基线", flush=True)
        for row in result["runs"]:
            print(f"{row['seed']} {row['model']} {row['best_epoch']} {row['best_ap']:.4f} {row['final_ap']:.4f} {row['paired_delta_vs_mlp']:+.4f} {row['delta_vs_best_own']:+.4f}", flush=True)
        print("\n模型 最佳AP均值±SD 末轮AP均值±SD 配对MLP差均值±SD", flush=True)
        for name, values in result["summary"].items():
            print(name + " " + " ".join(f"{values[k]['mean']:.4f}±{values[k]['sd']:.4f}" for k in ("best_ap", "final_ap", "paired_delta_vs_mlp")), flush=True)
        print(f"原最佳自身基线AP：{result['best_own_reference_ap']:.4f}；seed42末轮一致性核对通过。", flush=True)
        print("同一划分的初始化检查，不是独立数据复现；验证最佳AP有选择乐观性，测试标签未使用。", flush=True)
        print(f"完整记录：{output / 'evaluation.json'}", flush=True)
    except KeyboardInterrupt:
        print("本轮已中断，记录保留为interrupted。", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print(f"轮次检查未完成：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
