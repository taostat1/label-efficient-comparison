# 用少量标签比较共享 logistic 训练规则

[English](README.md) · [三种算法及其适用场景](docs/ALGORITHM_ZH.md)

同一批图像、同一组待预测属性，两种冻结编码器各自配一个分类器。要知道哪条训练规则的验证损失足够低，通常得先为每个划分收齐训练和验证标签。LEC 直接估计两条规则的损失差。它按权重预抽标签乘积，用已买到的训练答案更新工作系数，优先购买最有助于决策的缺失标签。区间计入还未揭晓的乘积。累计区间一旦支持选择，就为选中的规则完成最终训练。

## 看 LEC 如何选择要买的标签

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/label-replay/label-purchases.zh-CN.png">
  <img src="docs/label-replay/label-purchases.zh-CN.gif" width="960" alt="三次抽样分别新购两个、一个和零个标签，随后按累计区间选择规则。">
</picture>

跟踪 ADE20K 图 1301 的“行人”标签。动画先按抽签顺序回放已完成的乘积，展示缓存如何复用答案。最后两次检查按实际购买顺序展示，说明部分符号仍未知时为什么已经可以停止。

<details>
<summary>逐步查看这条路径</summary>

| 抽样次数 | 标签对 | 新购数 |
|---:|---|---:|
| 933 | 图 1301 的“行人”、图 3622 的“建筑” | 2 |
| 1,283 | 图 39 的“行人”、图 1301 的“行人” | 1 |
| 2,824 | 图 1301 的“行人”、图 2713 的“汽车” | 0 |

预抽的 8,192 个乘积中还有 76 个符号未知时，A 减 B 的损失差置信区间为 [−0.00238, 0.00271]。区间下端高于 −0.0025，足以认证 B 满足容忍度。比较时购买 11,733 个标签，最终训练再买 392 个，共 12,125 个。 [回放数据](docs/label-replay/path.json) · [实验记录](reproduction/records/two_rule_intervals.csv)

</details>

## 三种算法

| 你要回答的问题 | 对应算法 | 实现 |
|---|---|---|
| 给定交叉验证划分，A 和 B 选哪个？ | 算法 1 用精确二项区间估计损失差，查询预算用尽后可补齐精确交叉验证。 | [Python 接口](src/whichlabels/api.py) |
| 换一批训练对象再拟合，哪个规则的期望测试损失更低？ | 算法 2 用投注区间比较总体风险，各块中未揭晓的乘积也计入区间。 | [批内区间实现](src/whichlabels/_batch_buy.py) · [实验入口](reproduction/studies/run.py) |
| 有三个或更多候选，只要选出一个合格的规则怎么办？ | 算法 3 让各对比较共用标签，把后续查询集中在仍妨碍认证的对手上。固定交叉验证和总体风险都适用。 | [查询调度](reproduction/multiple/experiments/shared_resource/pair_scheduling/policies.py) |

## 跑一次固定交叉验证

在仓库根目录使用 Python 3.10 或以上版本运行：

```bash
python -m pip install -e ".[reproduce]"
python -m whichlabels.demo --relative-drop 0.005 --output demo_output
```

`--relative-drop 0.005` 表示允许模型给真实标签的概率几何平均值相对下降 0.5%。在 `demo_output/summary.csv` 中查看选中的规则和计入最终训练后的标签总数，在 `demo_output/results.json` 中查看区间端点。同一对象的同一属性只计一次。接入自己的标注服务时，提供两组特征、固定划分和按需返回二元标签的函数即可。[接口示例](README.md#try-a-comparison)

## 核对论文结果

```bash
python reproduction/audit.py --output build/audit
python reproduction/tables.py --output build/tables
python reproduction/verify_simulation.py --rerun
```

三个命令依次核对逐路径区间和决策、从实验记录重建表格与图 3、从随机种子重跑四候选模拟。固定交叉验证有精确损失差可供核对，总体风险使用独立重拟合得到的审计估计。两种口径在[结果说明](docs/RESULTS.md)中分别报告。真实数据的来源、特征文件和实验入口见[复现指南](reproduction/README.md)。

完整复现从生成特征投影、对象池和划分开始。各方法共享同一设计，独立审计使用单独的抽样序列。[复现入口](reproduction/studies/run.py) · [配套划分文件](reproduction/records/designs.zip)

## 论文引用

*Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees*，2026 年 12 月 1 日稿。
