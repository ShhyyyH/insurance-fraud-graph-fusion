# 共享患者关系对医保机构潜在欺诈识别的增量价值研究

本目录对应论文的机构级潜在欺诈风险排序实验。A 为 XGBoost，B、C、D 分别是同一 XGBoost 分数与 MLP48、共享患者 GraphSAGE32、MLP32 的融合。开发集包含 4,598 家机构，留出集包含 812 家机构。评价使用平均精确率（AP）。

## 快速核对论文结果

从仓库根目录进入 [代码目录](insurance-fraud-research/)，运行以下命令。此步骤仅需 Python 标准库。

```sh
cd insurance-fraud-research
python3 verify_results.py
```

下文的命令和相对路径均以 `insurance-fraud-research/` 为起点。

脚本读取仓库内的汇总记录，重算表 2 至表 6 的统计量，核对训练轮次和融合权重的选择规则。这里的输入是保存的各折、各随机种子的 AP，没有重新拟合模型或读取原始理赔数据。若要从原始数据重建结果，请继续按下方步骤操作。

| 组别 | 模型 | 输入信息 |
| --- | --- | --- |
| A | XGBoost | 18 项机构自身特征 |
| B | XGBoost + MLP48 | 与 C 组的神经分支参数量接近 |
| C | XGBoost + GraphSAGE32 | 机构自身特征和共享患者邻居特征 |
| D | XGBoost + MLP32 | 与 C 组的隐藏层宽度相同 |

同一折内的 B、C、D 共用 A 的分数。C−B 和 C−D 按图融合减无图融合计算。负值表示无图融合的平均 AP 更高。图模型采用静态全图，可使用无标签机构特征与连边。任务是机构级风险排序，标签不能据以认定真实欺诈行为或团伙成员。

### 随机种子与模型选择

- 样本分层划分、开发集外层五折及表格模型用 42，内层分层划分用 20261125。神经分支用 42、43、44，共用相同的五折成员。实验使用类别权重，没有重采样。
- 每个神经分支训练 200 轮。每 10 轮记录一次验证 AP，最大值并列取较早轮次。融合系数从 0 到 1 以 0.05 为步长选择，并列时取较小系数。
- 表 2 的基线用整个外层训练部分。表 3 的 A 组用留出内层验证集后的拟合部分。表 2 与表 3 中的 XGBoost 拟合样本不同。
- 内层 AP 用于模型选择。开发集内层均值来自 5 折 × 3 个种子，最终拟合的内层均值来自同一批 920 家机构上的 3 个种子，留出均值来自 812 家机构。脚本按种子计算 AP 后取平均。

### 论文结果与本地输出
- 表 2 的逐折指标见 [fold_metrics.csv](insurance-fraud-research/reference/baselines/fold_metrics.csv)，选择 `variant=own`。
- [selection_records.json](insurance-fraud-research/reference/selection_records.json) 合并了开发集 45 组和最终拟合 9 组选择记录。例：第 1 折种子 42 的图分支见 `development` 下的 `fold_1/seed_42/G32`，最终拟合对应 `final` 下的 `seed_42/G32`。
- 每组保留 `inner_checkpoints`、`fit_record` 和 `fusion_selection`，分别对应 20 个候选轮次、所选轮次及 21 个候选融合权重的记录。开发集图分支的 15 个所选权重对应第 4.4 节。表 6 的内层 AP 来自 `fusion_selection.inner_ap`，测试 AP 来自 [holdout_evaluation.json](insurance-fraud-research/reference/holdout_evaluation.json)。

## 环境

原实验使用 Python 3.14.7、macOS 和 CPU。复现脚本使用 POSIX 文件锁，适用于 macOS 或 Linux，Linux 尚待实测。macOS 上如 XGBoost 提示缺少 OpenMP 动态库，可用 Homebrew 安装 libomp。

在代码目录中运行以下命令。

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 获取数据并检查输入

从 [Kaggle 数据页](https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis) 下载原始数据。已安装并配置 Kaggle CLI 时，可执行 `python download_data.py`。手动下载的 ZIP 可用 `python download_data.py --archive /path/to/dataset.zip` 解压并校验。也可手动将下列四个文件原样放入 `data/raw/`。本项目的留出集由带标签的 Train 数据按机构分层划出。

| 文件 |
| --- |
| `Train-1542865627584.csv` |
| `Train_Beneficiarydata-1542865627584.csv` |
| `Train_Inpatientdata-1542865627584.csv` |
| `Train_Outpatientdata-1542865627584.csv` |

```sh
python prepare_inputs.py data/raw
python rebuild_splits.py
python check_inputs.py
```

在准备输入后须运行上述第二条命令。它将两份设计文件从 `reference/design/` 恢复到实验协议指定的本地位置。仓库省略机构划分索引。`rebuild_splits.py` 从本地输入和 `reference/cv_manifest_template.json` 还原两份仅供本地使用的划分文件，核对原始版本的指纹后再写入。请保留 .gitignore 和 .gitattributes。

准备脚本核对发布源文件的 SHA-256，重建 18 项机构自身特征、关系和三区划分，并逐文件核对是否与原实验输入快照一致。各区标签分别存放。配置与可核对的文件摘要位于 [数据准备协议](insurance-fraud-research/research/protocols/provider_classification_v1.json) 和 [输入清单](insurance-fraud-research/reference/prepared_manifest.json)。仓库包含代码、协议与汇总指标。原始 CSV、重建的数据文件、逐机构预测和模型权重均应留在本地。数据的使用条件以分发页面为准。

## 复现实验与绘图

以下命令从同一份校验通过的机构输入开始。表 2 读取五折汇总中的 `own` 特征设置。表 3–4 使用 A–D 融合实验结果。表 5 同时使用融合和留出两批记录。留出预测与评价分两步，启动评价前预测文件须已完整锁定。

```sh
python research/diagnose_provider_size.py --output runs/size
python research/provider_development_cv.py --output runs/baselines
python research/provider_fusion_attribution.py --output runs/fusion
python research/provider_holdout.py predict
python research/provider_holdout.py evaluate
```

前三项的目标目录须为新目录。留出记录写入 `outputs/provider_holdout_v1/`，重复评价命令会提示已有结果。检查代码和结果时，可直接使用下列参考输出。

| 论文内容 | 复现输出 | 随包参考 |
| --- | --- | --- |
| 第 2 章数据规模、缺失与特征 | 准备目录的 `quality_checks.json`、`feature_schema.json` | [质量统计](insurance-fraud-research/reference/quality_checks.json)、[特征定义](insurance-fraud-research/reference/feature_schema.json) |
| 2.4 节和图 1 | `runs/size/correlations.csv`、`scatter_data_train_only.csv` | [相关系数](insurance-fraud-research/reference/size/correlations.csv) |
| 表 2 经典基线 | `runs/baselines/summary.json` | [开发集五折汇总](insurance-fraud-research/reference/baselines/summary.json) |
| 表 3–4、表 5 开发列和图 2 五折 | `runs/fusion/summary.json`、`fold_evaluation.json` | [融合汇总](insurance-fraud-research/reference/fusion/summary.json)、[逐折逐种子 AP](insurance-fraud-research/reference/fusion/fold_evaluation.json) |
| 表 5 留出列与图 2 留出点 | `outputs/provider_holdout_v1/evaluation.json` | [正式留出结果](insurance-fraud-research/reference/holdout_evaluation.json)、[轮次及权重](insurance-fraud-research/reference/holdout_fit_records.json) |

运行规模诊断后，可以用两份已保存的论文评价结果生成图 1 和图 2。绘图环境需要一套中文字体，例如 Noto Sans CJK SC。

```sh
python -m pip install -r requirements-figures.txt
python plot_results.py --size-run runs/size
```

两张 PDF 图写入 `runs/figures/`。各次正式运行的超参数位于 `research/protocols/`。开源版本将数据来源的本机路径改为文件名，并更新相应配置指纹，原始配置指纹见 [original_digests.json](insurance-fraud-research/reference/original_digests.json)。

## 自动化测试

以下测试使用构造样例，可在没有 Kaggle 数据时单独执行。

```sh
for test in research/test_provider_*.py; do
  python -m unittest discover -s research -p "${test##*/}" || exit 1
done
```

已核对输入重建、五折划分、留出预测前的分区检查和 29 项构造样例测试。验收使用 macOS 下由原实验依赖建立的隔离环境。新环境中从包索引重新安装依赖、通过 Kaggle CLI 在线下载及正式模型重训仍待独立验证。

五个测试文件分别覆盖输入聚合与标签隔离、规模统计、基线预处理、融合规则、留出预测锁定。每个文件在独立进程中运行，测试数据由程序构造。

仓库根目录的 [GitHub Actions 配置](.github/workflows/check.yml) 执行汇总复核和 6 项数据准备测试。完整 29 项测试请使用上方固定环境运行。请勿提交原始理赔、机构索引、个人凭据、预测明细或权重。第三方数据及依赖遵循各自的使用条件。
