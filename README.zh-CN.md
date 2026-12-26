# Label-Efficient Model Selection with Finite-Sample Guarantees

[English](README.md) · [算法与理论](docs/LES.md) · [复现说明](reproduction/les/README.md) · [配对实验](reproduction/les/results/README.md) · [早期 LEC 版本](LEGACY.zh-CN.md)

机器人抓取失败后，专家可能需要回看多个机位的录像，才能判断夹爪姿态是否出错。一次诊断可以同时给 **33 个模型**评分。如果纠正某条记录的预测标签后，两个模型的损失变化相同，这次复核就不会改变它们之间的差距。

**标签高效选择（LES）** 优先核查可能改变选择的记录。只要有一个模型通过与所有对手的比较，就可以停止，无须给其余模型排出名次。

[![机器人实验的一次实际购买过程。验证容忍度先收紧再放宽，128 个训练标签和 535 次核查合计 663 个标签。](docs/robot/les-replay.gif)](docs/robot/trace.json)

<details>
<summary>逐批阅读论文图 2 对应的这次选择</summary>

测试集上的达标标准始终是 0.005。每个黄色方格表示一次已经完成的验证核查。每批开始时，LES 只提名一个候选，并估计需要比较到什么精度。

| 已核查验证标签 | 当前提名 | 验证容忍度 |
|---:|---|---:|
| 0 | 右腕相机，正则系数 0.01 | 0.00500 |
| 128 | 右腕相机，正则系数 0.003 | 0.00336 |
| 256 | 右腕相机，正则系数 0.003 | 0.00572 |
| 384 | 右腕相机，正则系数 0.003 | 0.00875 |
| 512 | 右腕相机，正则系数 0.003 | 0.02261 |

再核查 23 条记录后，最后一项比较通过。本次共用 **663 个标签**，完整开发集有 4,095 个标签。[核查顺序和逐批记录](docs/robot/trace.json) · [动画生成程序](docs/robot/render.py)

</details>

## 本地运行

推荐使用 Python 3.11 或 3.12。在仓库根目录执行

```bash
python -m pip install -e .
python -m whichlabels.les
python reproduction/les/results/check.py
```

示例用模拟数据拟合 33 个候选，在同一张验证表上运行两个算法。最后一条命令只依赖 Python 标准库，可以独立从匿名逐次结果重算应用部分的 78 行表格数据。

## 两个算法

- [算法 1](src/whichlabels/les/algorithm1.py) 固定验证容忍度。对每个候选，估计通过最难那项比较还需多少标签，提名预计所需标签最少的候选。每次购买同时更新它与尚未通过的对手的比较。
- [算法 2](src/whichlabels/les/algorithm2.py) 固定新样本的达标标准。每批最多核查 128 条记录，随后用开发集信息生成 1,024 个配对情景，判断验证容忍度应当收紧还是放宽。[置信曲线](src/whichlabels/les/curves.py)保留此前积累的证据。

给定完整验证表，两个算法都把验证超额损失超过停止时所报容忍度的概率控制在 $\delta$ 以内。样本外相对达标率是另一项目标，取决于数据划分方式及模拟对新样本表现的刻画。详见[统计推导](docs/LES.md)和[任务分布偏移分析](reproduction/les/section4/README.md)。

## 机器人故障诊断结果

[ViFailback](https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot) 实验比较三种相机配置与十一档正则系数。候选模型和辅助预测器共用 128 个训练标签。总标签数包括训练用量和实际核查的验证标签，同一条记录只计一次。测试标签在选择结束后才用于评分，不计入购买成本。

下表为 2,000 次配对随机划分的平均总标签数，$\delta=.05$。最后一列是所选模型在独立测试集上的平均对数损失距 33 个模型最小值不超过 0.005 的划分占比。

| 方法 | g = .001 | g = .005 | g = .010 | .005 档测试达标率 |
|---|---:|---:|---:|---:|
| 全量验证 | 4,095.2 | 4,095.2 | 4,095.2 | 82.35% |
| Active CV [Zrnic 与 Candès，2024](https://proceedings.mlr.press/v235/zrnic24a.html) | 2,878.5 | 2,288.5 | 1,824.1 | 81.65% |
| AT [Kossen 等，2021](https://proceedings.mlr.press/v139/kossen21a.html) | 2,826.6 | 2,120.9 | 1,537.0 | 81.75% |
| AMS [Hara 等，2024](https://doi.org/10.1007/s10994-024-06603-1) | 2,728.6 | 2,022.8 | 1,457.8 | 82.00% |
| LES，固定精度 | 2,084.1 | 1,556.2 | 1,164.9 | 80.80% |
| LES，自适应精度 | **1,254.3** | **1,150.7** | **964.8** | 81.90% |

在 $g=.005$ 时，自适应 LES 比全量验证少用 **71.9%** 的标签，比 AMS 对照少用 **43.1%**。后一比较同时改变了购买策略和验证精度。采用相同的自适应精度与证据计算方式，只将 AMS 顺序换成 LES 顺序，标签数从 1,302.8 降至 1,150.7，节省 **11.7%**。

自适应 LES 和全量验证分别在 1,638 和 1,647 次划分中达标，两者达标率之比为 **99.45%**，同时 95% 置信下限为 97.21%。改为整组任务留出时，只有中间一档的下限超过 95%。[查看三档精度下的成本、标准差及配对结果](reproduction/les/results/published.csv)

## 引用

Anonymous Authors. *Label-Efficient Model Selection with Finite-Sample Guarantees*. Research manuscript, version 12.26. [代码与复现实验材料](https://github.com/taostat1/label-efficient-comparison).
