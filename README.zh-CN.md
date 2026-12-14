# 具有有限样本保证的标签高效模型选择与正则化

[English](README.md) · [算法说明](docs/ALGORITHM_ZH.md) · [实验结果](docs/RESULTS.md) · [复现指南](docs/REPRODUCING.md)

一个标签回答一个对象的一个属性问题。一张图像中可能同时出现道路、汽车和行人。确认道路是否存在后，另外两个属性仍可暂时留空。

LEC 利用已购标签预测缺失的答案。它先提出一个编码器与岭惩罚系数的组合，再把这个组合与网格中的**所有其他组合**逐一比较。每次只买一个答案，所有用到它的比较都随之更新。一旦证据足以支持一个选择，算法就停止购买。

[![固定交叉验证中的一次选择。22 个组合共享一份标签记录。](docs/joint-replay/audit.zh-CN.gif)](docs/joint-replay/path.json)

<details>
<summary>逐步查看动画中的选择过程</summary>

这次模拟包含两个编码器、十一个惩罚系数和四个属性。试点为两个编码器推荐的惩罚系数都是 .01。根据预测损失，LEC 提名编码器 A 与 .001 的组合。全部 22 个组合都参与正式比较。

| 阶段 | 发生了什么 |
|---|---|
| 拟合 | 五个划分的训练集共用 320 个标签，已包含试点的 40 个标签和最终训练所需的全部标签。 |
| 开始核查 | 对于 21 个对手中的 4 个，缺失标签无论取什么值，提名组合的损失都在容忍度内。 |
| 第 14 次 | 第 1,791 个对象的第一个属性得到确认，又有 13 项比较同时通过。 |
| 第 19 次 | 模型预测第 812 个对象具有第三个属性的概率为 .65。实际答案是“否”，核查采用真实答案。 |
| 第 22 次 | 最后一项比较通过。最终训练复用已购标签。 |

总计购买 342 个标签，完整标签表有 8,192 个。事后用完整表算出的损失比最优组合高 .00238，低于容忍度 .05。[抽样记录](docs/joint-replay/path.json) · [静态图](docs/joint-replay/audit.zh-CN.png)

</details>

## 运行示例

在仓库根目录使用 Python 3.10 或以上版本。

```sh
python -m pip install -e .
python -m whichlabels.joint_demo --trace build/fixed.json
python -m whichlabels.joint_demo --k 3 --g .001 --review
```

第二个示例收紧了容忍度，并安排两次复核。更换提名时保留已购标签，重新累积统计证据。

```sh
python -m pip install -e ".[intervals]"
python -m whichlabels.joint_demo --population
```

总体风险示例比较四个组合，用区间运算向外舍入，给训练标签预测错误造成的损失变化取上界。[总体风险说明](docs/POPULATION.md) 列出了图像和文本实验所需的数据与设置。

## 两个目标共用一套核查规则

| 目标 | 先购买的标签 | 一次预测错误对选择的影响 |
|---|---|---|
| 固定交叉验证 | 各划分训练集的并集 | 用已拟合的模型精确计算验证损失差的变化。 |
| 总体风险 | 测试面板和部分训练标签 | 用训练方程给出损失差变化的上界，再对未来训练样本取平均。 |

设 $a$ 表示编码器与惩罚系数的组合，$L_a$ 是目标损失，$g$ 是允许的超额损失，$\delta$ 是错误概率上限。算法控制的是作出选择且所选组合的损失超过全网格最小值 $g$ 以上的概率。

$$
\Pr\left\{\text{a choice is issued and } L_{\widehat a}>\min_a L_a+g\right\}\leq\delta .
$$

试点给出的惩罚系数可用于衡量额外的调参成本。最终选择可以落在网格中的任何位置。固定交叉验证可以补齐标签后直接评分。总体风险在独立复核后仍可能未决。[适用范围](docs/SCOPE.md) · [数值核验](docs/PROOF_AUDIT.md)

[标签成本指南](docs/PLANNING.md)介绍如何在开始核查前计算成本。预测全对时可以算出错误数核查所需的最少平均标签数，也可以按可能的错误数画出核查成本上界。需要保证每次都能选出一个组合时，还可以事先为后续选择预留标签。

## 复现实验表格

```sh
python study/verify.py
python study/tables.py study/records build/tables
python study/simulation/run.py smoke
```

前两条命令仅依赖 Python 标准库。第三条命令会重新生成小规模模拟数据，核对选择结果和购买总数。公开记录按次汇总。[复现指南](docs/REPRODUCING.md) 区分了可以直接运行的检查和需要原始数据与编码器输出的实验。

## 论文引用

Anonymous Authors. *Label-Efficient Joint Model Selection and Regularization with Finite-Sample Guarantees*. Research manuscript. [软件和实验记录](https://github.com/taostat1/label-efficient-comparison).
