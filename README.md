# sMTJ Annealing：可配置涨落与混合随机计算

本项目研究器件电历史如何调节电流涨落，并将测得信号用于概率比特、随机算术和混合 Ising 优化。仓库汇集原始测量、可复算的分析、冻结回放结果，以及实时闭环和多器件系统的研究计划。

**主线结果：相同 −1 V 读出下，正负预处理产生低、高活动分支；两分支在不同 Ising 编码能量尺度下出现性能优劣反转。** 因此，可以围绕任务所需的扰动幅度、概率分布和时间结构选择器件配置。

## 当前发现

| 研究内容 | 主要结果 | 数据与图 |
|---|---|---|
| 预处理调节 | ±1.5 V 约18 s预处理后，−1 V读出的涨落σ中位数为7.79 / 257.26 µA，负/正比33.04 | [预处理行为](results/device_figures_20261113/01_preparation_behavior.png) |
| 统计动力学 | 活跃分支有更强增量尾部；活动度、自相关和漂移随历史变化 | [分布与时间结构](results/device_figures_20261113/02_distribution_dynamics.png) |
| 概率比特 | 过去512点因果阈值标定，使五档概率的平均误差从21.14降至3.90个百分点 | [概率读出](results/device_figures_20261113/04_probability_bits.png) |
| 随机算术 | 两条记录产生的比特流完成25组AND乘法回放，平均误差4.26个百分点 | [随机乘法](results/device_figures_20261113/05_stochastic_multiplication.png) |
| 预处理与任务匹配 | 同−1 V读出、两分支按尺度选源：最优解命中率21.91% → 30.23% | [Ising应用](results/device_figures_20261113/06_ising_evidence.png) |
| 波形建模 | 三档活动度AR＋跳变混合模型，测试NLL为3.6392，高斯AR为4.0974 | [模型比较](docs/models.md) |
| 熵源读出 | 独立新器件27段数据支持差分多级读出研究，并识别出约52.49 Hz共同谱峰 | [熵源研究](docs/entropy.md) |

物理图采用实测电流；应用表为这些轨迹的软件回放。每项结果的窗口、采样、数据划分和对照集中说明于[方法与复现](docs/reproducibility.md)。

![相同读出下的预处理响应](results/device_figures_20261113/01_preparation_behavior.png)

## 数据与器件

收录 **25个原始Excel工作簿**，按来源保留原始字节并提供SHA256。R4C4与R4C5为同一主器件的不同位置标签；Light及NIST新器件独立归档。

| 集合 | 工作簿数 | 内容 |
|---|---:|---|
| 主实验与Light | 12 | 主器件76条I–t、24条I–V；Light另一器件4条I–t |
| 历史参考 | 3 | 早期随机输出、退火相关记录 |
| NIST历史输入 | 2 | baseline与custom数据 |
| NIST新器件 | 8 | Run14–40，共27段、110592点 |

[数据目录](data/raw/) · [完整来源清单](data/catalog.json) · [SHA256](data/SHA256SUMS) · [实验说明](docs/experiments.md)

## 随机计算应用

当前实现采用“器件提供标量扰动，电脑完成问题编码、状态更新和结果评价”的混合架构。

- **可配置扰动：** 用预处理与读出历史选择活动分支，用软件增益适配问题尺度。
- **概率节点：** 从过去观测估计分位数阈值，生成指定占比的比特流。
- **随机算术：** 用比特逻辑实现近似计算，同时测量概率漂移与跨路相关。
- **Ising优化：** 将电流残差映射为翻转接受阈值，结合停滞重启与多副本搜索。

![Ising配置收益及对照](results/device_figures_20261113/06_ising_evidence.png)

在同一512提议主比较中，四模式选源为32.01%，固定源加软件尺度增益为37.37%，软件停滞重启为39.32%。这些对照指向下一阶段重点：在线状态估计、分布与时序利用，以及计入预处理成本的闭环调度。[应用结果](docs/applications.md)

## 阅读与复现

- [实验协议与器件身份](docs/experiments.md)
- [器件发现与经验描述](docs/findings.md)
- [模型选择](docs/models.md)
- [随机计算与优化应用](docs/applications.md)
- [熵源、NIST与多级读出](docs/entropy.md)
- [外围读出与闭环架构](docs/hardware.md)
- [未来研究计划与可能应用](docs/roadmap.md)
- [数据处理、结果定义及复现命令](docs/reproducibility.md)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_repository.py
python scripts/reproduce_core.py
```

六组中文图提供PNG与SVG。Linux绘图可安装Noto CJK字体。完整逐次回放、问题实例和分析程序保存在[data/derived](data/derived/)的四个研究归档中；主要CSV与配置文件可直接浏览[results](results/)目录。

```text
data/raw/       原始测量工作簿，按器件与批次组织
data/derived/   完整数值研究归档与问题实例
results/        可浏览的统计表、冻结配置和图
docs/           发现、应用、方法与未来计划
scripts/        完整性校验与核心复算入口
```

数据覆盖截至2026年10月29日的已收录测量，分析汇总至2026年11月。本仓库公开的是可复核研究材料；未来私密熵采集与应用密钥采用独立数据流程。
