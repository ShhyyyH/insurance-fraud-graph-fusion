"""Plot the saved reference metrics and locally rebuilt size data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_size(folder, destination):
    rows = [row for row in read_csv(folder / "scatter_data_train_only.csv")
            if row["relation"] == "shared_patient" and row["context"] == "train_induced"]
    assert len({row["node_index"] for row in rows}) == len(rows) == 3787
    correlations = {row["size_field"]: float(row["rho"]) for row in read_csv(folder / "correlations.csv")
                    if row["context"] == "train_induced" and row["relation"] == "shared_patient"
                    and row["graph_field"] == "neighbor_count"}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")
    ticks = np.array([0, 3, 10, 30, 100, 300, 1000, 3000])
    neighbors = np.array([int(r["neighbor_count"]) for r in rows])
    for ax, field, title in zip(axes, ["claim_count", "unique_patient_count"], ["机构理赔量", "机构独立患者数"]):
        values = np.array([float(r[field]) for r in rows])
        ax.scatter(np.log1p(values), np.log1p(neighbors), s=6, color="#185c73",
                   alpha=.20, edgecolors="none", rasterized=True)
        for axis, counts in [(ax.xaxis, values), (ax.yaxis, neighbors)]:
            visible = ticks[ticks <= max(counts)]
            axis.set_ticks(np.log1p(visible), labels=visible)
        ax.set_xlabel(title)
        ax.set_title(f"Spearman ρ = {correlations[field]:.4f}", fontsize=10)
    axes[0].set_ylabel("共享患者邻居数")
    fig.savefig(destination / "provider-size.pdf", dpi=280)
    plt.close(fig)


def plot_contrasts(outputs, holdout_path, destination):
    run = outputs / "provider_fusion_attribution_runs/20261125_214328_fusion_v1_b60e3b54"
    if not (run / "summary.json").exists():
        run = Path(__file__).resolve().parent / "reference/fusion"
    dev = json.loads((run / "summary.json").read_text())
    holdout = json.loads(holdout_path.read_text())
    folds = {row["comparison"]: row["per_fold"] for row in dev["paired_ap_differences"]}
    fig, ax = plt.subplots(figsize=(7, 2.85), layout="constrained")
    positions = np.array([1, 2, 3, 4, 5, 6.5])
    ax.axvspan(5.8, 7.1, color="#edf2f4")
    ax.axhline(0, ls="--", lw=1, color="#444444")
    for key, offset, color, marker in [("C-B", -.09, "#185c73", "o"), ("C-D", .09, "#b45c28", "D")]:
        scores = folds[key] + [holdout["paired_ap_differences"][key]["mean"]]
        ax.scatter(positions + offset, scores, color=color, marker=marker, s=42, label=key)
    ax.set_xticks(positions, ["第1折", "第2折", "第3折", "第4折", "第5折", "留出集"])
    ax.set_ylabel("配对 AP 差值")
    ax.set_xlim(.5, 7.1)
    ax.margins(y=.25)
    ax.legend(ncols=2, frameon=False, loc="lower left")
    fig.savefig(destination / "paired-ap.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, nargs="?", default=Path("outputs"))
    parser.add_argument("--size-run", type=Path, required=True, help="规模诊断的输出目录")
    parser.add_argument("--holdout", type=Path, default=Path("reference/holdout_evaluation.json"))
    parser.add_argument("--destination", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    font = next((f for f in ["Heiti TC", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
                 if f in font_manager.get_font_names()), None)
    if not font:
        raise SystemExit("请先安装中文字体 Noto Sans CJK SC。")
    plt.rcParams.update({"font.family": font, "pdf.fonttype": 42, "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False})
    args.destination.mkdir(parents=True, exist_ok=True)
    plot_size(args.size_run, args.destination)
    plot_contrasts(args.outputs, args.holdout, args.destination)
