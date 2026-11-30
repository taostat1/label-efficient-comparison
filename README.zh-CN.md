# 用少量标签比较共享 logistic 训练规则

[English](README.md) · [三种算法及其适用场景](docs/ALGORITHM_ZH.md)

同一批图像、同一组待预测属性，两种冻结编码器各自配一个分类器。要知道哪条训练规则的验证损失足够低，通常得先为每个划分收齐训练和验证标签。LEC 直接估计两条规则的损失差。它按权重抽取标签乘积，只购买缺少的标签。累计区间一旦支持选择，就为选中的规则完成最终训练。

## 看 LEC 如何选择要买的标签

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/label-replay/label-purchases.zh-CN.png">
  <img src="docs/label-replay/label-purchases.zh-CN.gif" width="960" alt="在 ADE20K 的一次运行中，LEC 按权重抽取标签对。三次抽样分别新购两个、一个和零个标签。累计 4,096 次后，损失差区间上端为 0.00226，支持选择规则 A。">
</picture>

跟着图 1326 的“行人”标签看三个真实抽样片段。琥珀色表示本次新购，深青绿色边框表示本次直接复用缓存里的答案。

<details>
<summary>展开逐步说明</summary>

| 抽样次数 | 抽中了什么 | 本次新购 |
|---:|---|---:|
| 702 | 按权重抽中图 1326 和图 3703 的“行人”标签。两个答案都需要购买。 | 2 |
| 735 | 再次抽中图 1326 的“行人”，与图 2653 的“树木”配对。只需买后一个答案。 | 1 |
| 789–792 | 连续四次抽样产生四个乘积。第 791 次买到图 1781 的“汽车”和图 3215 的“行人”标签。 | 每次 2 个 |
| 1,672 | 图 1326 的“行人”与图 1781 的“汽车”配对。“汽车”已在第 791 次抽样时买过，直接用两个已知答案计算乘积。 | 0 |

回放按时间顺序展示选取的片段。程序按批购买标签，回放将每笔购买计入该批首次请求它的抽样。累计 2,048 次时，损失差区间上端为 0.00607，仍高于容忍度 0.005。累计 4,096 次时，上端降至 0.00226，足以选择 A。这条路径在比较阶段购买 6,949 个标签，最终训练再买 575 个，共计 7,524 个。[回放数据](docs/label-replay/path.json) · [实验记录](reproduction/records/two_rule_intervals.csv)

</details>

## 三种算法

| 你要回答的问题 | 对应算法 | 实现 |
|---|---|---|
| 给定交叉验证划分，A 和 B 选哪个？ | 算法 1 用精确二项区间估计损失差，查询预算用尽后可补齐精确交叉验证。 | [Python 接口](src/whichlabels/api.py) |
| 换一批训练对象再拟合，哪个规则的期望测试损失更低？ | 算法 2 在独立数据块上积累证据，用投注区间比较总体风险。 | [区间实现](reproduction/population/intervals.py) |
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

## 论文引用

*Label-Efficient Comparison of Shared Logistic Models with Finite-Sample Guarantees*，2026 年 11 月 30 日稿。
