# 基于多阶段排序的中药处方 Top-5 推荐

本仓库整理课程项目的主排序模型、图分支、处方家族泛化与目标域校正。主排序的课程平台 F1@5 为 0.1924856022；最终共识提交的项目记录为 0.1924875458。报告着重解释模型改进，末端共识只作为小幅校正。两项线上分数来自课程平台记录，不能由本地运行自动重新测得。

## 目录与来源

| 路径 | 用途 |
| --- | --- |
| `ranking_model/` | 从保存的早期课程源码中选出的可运行主模型：双塔基线、三路召回、粗排、特征交叉精排、图分支和验证代码。保留原算法文件名，未放入历史上大量旁支实验。 |
| `consensus_model/` | 家族稳健分支、测试症状分布加权、验证与末端共识。 |
| `anchor/cache/`、`anchor/reference/split.json` | 从本项目保存的主排序结果提取的八组冻结分数缓存及划分，供共识分支重训使用。 |
| `replay_inputs/` | 主排序锚点和两路已训练分支的 Top-5 预测。仅含公开测试用户编号和模型预测，没有隐藏测试答案。 |
| `reproduce_consensus.py` | 使用三份冻结预测逐字节复算最终提交。 |
| `consensus_model/consensus_metrics.json` | 本地验证增量和最终提交校验值。 |

课程原始数据与 BGE 向量来自课程提供的数据包。原始训练数据未并入公开仓库；从头训练时需要课程数据。冻结分数和预测是本项目先前训练的产物，用来使链接下载者可复算提交表。缓存来源、输出哈希和训练入口均在本页记录，避免把冻结产物误写成从零重训结果。

## 直接复算最终提交

下载仓库 ZIP 或克隆仓库后，在根目录运行：

```bash
python reproduce_consensus.py
```

无需安装第三方库。脚本生成 `submission_reproduced.csv`，共 6753 行预测、661 个相对主排序发生变化的 Top-5 集合。完整 SHA-256 应为：

```text
ed729d482506dcce1ee9966596eed449430d5b7c95f9e3f57a7f2c97907a6568
```

脚本先核对主排序锚点 SHA-256 `f9cd9bc4665c424d0a822682adab23a900139382c486ee5760ad5ab3323e4022`，再按相同用户顺序组合三路预测。两路校正分支的前五药物集合一致时采用家族分支顺序，否则保留主排序结果。输出哈希不符会报错。

## 从课程数据训练主排序

建议使用 Python 3.12，运行 `python -m pip install -r requirements-training.txt` 安装训练依赖；课程基线环境中使用过 PyTorch 2.5.1 与 NumPy 1.26.4。将课程数据包解压到仓库根目录，使下列文件存在：

```text
Herb_Recommendation_2026/data/user_features.csv
Herb_Recommendation_2026/data/train_interactions.csv
Herb_Recommendation_2026/data/test.csv
Herb_Recommendation_2026/data/items.csv
Herb_Recommendation_2026/data/symptoms.csv
Herb_Recommendation_2026/features/herb_bge.npz
Herb_Recommendation_2026/features/symptom_bge.npz
```

按顺序训练独立主排序和图分支：

```bash
python ranking_model/multistage.py --data-dir Herb_Recommendation_2026/data --features-dir Herb_Recommendation_2026/features --output-dir runs/multistage
python ranking_model/f1_graph.py --data-dir Herb_Recommendation_2026/data --features-dir Herb_Recommendation_2026/features --output-dir runs/graph
```

`multistage.py` 按完整处方隔离验证组，三路检索召回 80 味，浅层粗排至 36 味，再以交叉特征精排与 MMR 选出 5 味；运行后各自保存 `submission.csv`、模型权重和验证 `metrics.json`。`f1_graph.py` 独立训练图模型并导出同格式文件。`ranking_model/main_rank_cache.py` 是对已保存模型与分数做验证复核的辅助入口，需额外传入它要求的缓存路径。每次训练请使用新输出目录。

这两条训练命令能独立运行并产生新的提交候选，但不承诺重新训练得到逐字节相同的 0.1924856022 锚点。原线上主排序还采用多分支排序融合、稀疏症状和来源残差校正；其已选分数随本仓库冻结，完整历史上游训练需当时的其他中间资产。精确复算最终提交请使用上一节命令。

## 重训家族与目标域分支

仓库已附主排序缓存及验证划分。课程数据放在上述目录后，按照此顺序运行：

```bash
python consensus_model/train_branches.py --keys test
python consensus_model/robust.py --keys test
python consensus_model/bag.py --keys test
python consensus_model/propensity.py --keys test
python consensus_model/consensus.py --output submission_consensus.csv
```

重新训练的分支可能随数值库版本、随机过程而变化。报告中的固定验证划分可使用 `consensus_model/splits.py`、`validation_similarity.py` 和 `evaluate.py --include-family-holdouts` 复核；对应训练命令需去掉 `--keys test`。缓存只由课程训练集与公开测试症状生成，不含平台隐藏标签。

本项目是课程推荐实验，输出不用于临床用药。
