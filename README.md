# 中药处方 Top-5 推荐

这里整理了课程项目的处方家族泛化、目标域加权和末端共识实现。课程平台最终 F1@5 为 0.1924875458（项目记录），历史排序锚点为 0.1924856022。`v21_work/consensus_metrics.json` 记录本地复核口径和提交哈希。

## 目录

- `v21_work/` 是最终方法和验证入口。`splits.py` 构建家族压力测试，`robust.py`、`bag.py`、`propensity.py` 拟合统计分支，`evaluate.py`、`evaluate_prop.py` 选择完整候选方案，`consensus.py` 实现最终融合。
- `v17_work/`、`v19_work/`、`v20_work/` 是压缩包提供的历史兼容模块，保留文件来源及原逻辑。
- `reproduce_consensus.py` 从保存的锚点与两个已选分支预测重建共识提交，仅依赖 Python 标准库。

仓库收录源码和非逐例的聚合验证指标。课程数据、BGE 特征、历史分数缓存、逐例拆分名单和提交 CSV 由有权限的使用者从原渠道准备。历史兼容模块及课程资产的权利归原权利人，原资料未附可供本仓库统一授予的再许可文本。`v21_work/README.md` 保存开发当时的说明，其中 V21 线上状态早于最终平台回传。

## 复算最终提交

```text
python reproduce_consensus.py --anchor path/to/v10/submission.csv --branches-zip path/to/v21_family_generalization_implementation.zip --output reproduced.csv
```

锚点使用 0.1924856022 对应的 CSV。压缩包包含两份已选分支的 CSV，脚本只比较两路 Top-5 集合。原分支文件已应用未保护单症状门控，脚本在分支分歧时保留锚点。输出以原包最终文件的 SHA-256 交叉校验。

## 重新训练和验证

建议沿用开发环境 Python 3.12、NumPy 2.3.5、SciPy 1.17.0 和 scikit-learn 1.8.0，图分支另需 PyTorch。目录名和训练顺序见 `v21_work/README.md`。需要课程数据目录 `Herb_Recommendation_2026/`，其中包含 `data/` 与 `features/`，还需要独立取得 `V16_exact/` 的历史资产。可参考以下执行顺序：

```text
python v17_work/experiment.py
python v20_work/train.py --epochs 36
python v20_work/topics.py
python v21_work/splits.py
python v21_work/compare.py
python v21_work/robust.py
python v21_work/bag.py
python v21_work/stress_old.py
python v21_work/evaluate.py
python v21_work/propensity.py
python v21_work/evaluate_prop.py
python v21_work/consensus.py
```

完整训练依赖历史缓存及检查点，参考包未携带所有上游资产。新增家族隔离划分是合成压力测试，不能直接替代平台评测。模型以课程数据做排序评估，不提供临床用药建议。
