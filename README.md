# 中药处方 Top-5 推荐

这里整理了课程项目的处方家族泛化、目标域加权和末端共识实现。课程平台最终 F1@5 为 0.1924875458（项目记录），历史排序锚点为 0.1924856022。`v21_work/consensus_metrics.json` 记录本地复核口径和提交哈希。

## 目录

- `v21_work/` 集中存放最终模型。`robust.py`、`bag.py`、`propensity.py` 实现处方家族和目标域校正，`graph_branch.py`、`topic_branch.py` 提供图与主题分数，`consensus.py` 实现最终融合。
- `v21_work/common.py` 读取课程数据并构建验证划分，`anchor.py` 读取冻结的 Top-36 锚点并恢复跨划分去重口径。`evaluate.py` 按最终配置评估稳健分支、目标域分支和共识输出。
- `reproduce_consensus.py` 从保存的锚点与两个已选分支预测重建共识提交，仅依赖 Python 标准库。

仓库收录源码和聚合验证指标。课程数据、BGE 特征、锚点缓存、逐例拆分名单和提交 CSV 由有权限的使用者从原渠道准备。图、主题和数据处理模块沿用原项目实现，按其在最终方案中的职责归档。

## 复算最终提交

随作业的 `V21_提交复现包.zip` 已包含源码和最小冻结输入。解压后在该目录运行 `python reproduce_consensus.py`，生成 `submission_v21_reproduced.csv`。Python 3.12 标准库即可运行。

从 GitHub 克隆后也可以直接使用原压缩包，不必手工挑选锚点 CSV：

```text
python reproduce_consensus.py --anchor-zip V16_full.zip --branches-zip v21_family_generalization_implementation.zip --output submission_v21_reproduced.csv
```

正确锚点位于 `V16_exact/branches/result_global10/pilot/submission.csv`，SHA-256 以 `f9cd9bc4` 开头。V16 的顶层参考提交属于另一条实验路线。原 V21 分支已应用未保护单症状门控，脚本在两路预测分歧时保留锚点。最终输出须与原提交逐字节一致，SHA-256 以 `ed729d48` 开头。

## 重新训练和验证

建议沿用 Python 3.12、NumPy 2.3.5、SciPy 1.17.0 和 scikit-learn 1.8.0。解压课程包，使数据与向量位于 `Herb_Recommendation_2026/data/` 和 `Herb_Recommendation_2026/features/`。运行 `python prepare_anchor.py V16_full.zip` 提取锚点缓存与划分。也可以通过 `HERB_DATA_ROOT` 和 `HERB_ANCHOR_ROOT` 指向已有目录。

```text
python v21_work/train_branches.py --keys test
python v21_work/robust.py --keys test
python v21_work/bag.py --keys test
python v21_work/propensity.py --keys test
python v21_work/consensus.py --output submission_v21_consensus.csv
```

最终配置固定为稳健分支权重 0.70、目标域分支权重 0.50。仅对未保护的单症状记录比较两路 Top-5 集合。若要重算报告中固定分支的验证结果，从项目根运行 `python v21_work/splits.py`，再去掉上述四条训练命令中的 `--keys test` 重训。随后运行 `python v21_work/validation_similarity.py` 和 `python v21_work/evaluate.py --include-family-holdouts`。家族压力划分比较独立分支与经验贝叶斯代理，其结果没有采用历史锚点融合。

这些命令重训 V21 分支并复用冻结锚点。历史主排序从原始数据完整重训仍依赖其上游资产，重训分数可能受数值库版本影响。逐字节复算提交请使用前述 `reproduce_consensus.py`。模型以课程数据做排序评估，不提供临床用药建议。

## 报告主模型代码索引

0.1924856022 主排序的原始实现可在 `V16_full.zip` 的 `V16_exact/source/` 查阅。`multistage.py` 和 `main_rank_cache.py` 实现多路召回、粗排与精排，`f1_graph.py` 提供图打分，`all_papers_fusion.py` 和 `routed_swap_gain.py` 实现排序融合，`novel_symptom_pool.py`、`source_experts_v4.py`、`global10_protect.py` 和 `export_global10.py` 实现统计校正。公开仓库保留对这些原始文件的索引及经核验的锚点读取接口。
