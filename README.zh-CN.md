# 用少量标签比较共享 logistic 训练规则

[English](README.md) · [三种算法及其适用场景](docs/ALGORITHM_ZH.md)

同一批图像、同一组待预测属性，两种冻结编码器各自配一个分类器。要知道哪条训练规则的验证损失足够低，通常得先为每个划分收齐训练和验证标签。LEC 直接估计两条规则的损失差。它按权重抽取标签乘积，只购买缺少的标签。累计区间一旦支持选择，就为选中的规则完成最终训练。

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
