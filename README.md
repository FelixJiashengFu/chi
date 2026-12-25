# χ₀ (Chi)：用经验定律指导大规模原子建模 / Empirical Laws Guide Atomistic Modeling at Scale

[![arXiv](https://img.shields.io/badge/arXiv-2612.35451-b31b1b.svg)](https://arxiv.org/abs/2612.35451)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Figures: CC BY 4.0](https://img.shields.io/badge/Paper%20Figures-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-nvidia%2Falchemi-yellow.svg)](https://huggingface.co/collections/nvidia/alchemi)
[![CI](https://github.com/FelixJiashengFu/chi/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/chi/actions/workflows/ci.yml)

> [!TIP]
> **📘 深度架构与源码解析文档 / Full Architecture & Code Deep Dive**：
> 👉 **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 包含「一页读懂论文、论文 ↔ 双仓库代码对照（`ASK-Berkeley/chi` + `nvalchemi-models@chi-model`）、单步迭代端到端张量追踪、论文损失 vs 代码实际损失、逐组件拆解、10 项精读发现与勘误，以及 `chi-rs` Rust 加速剖析」。
>
> **EN:** Read **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the full one-page summary, paper ↔ two-repo code map (`ASK-Berkeley/chi` + `nvalchemi-models@chi-model`), tensor-by-tensor step walkthrough, paper-vs-code loss audit, 10 careful-read findings & errata, and `chi-rs` Rust acceleration details.

> [!NOTE]
> 本分支为 [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) 的中英双语精读解析与可选 Rust CPU 加速分支：完整保留上游全部代码、配置、安装与用法，新增双语公式讲解（逐条核对论文、`chi` 与上游 `nvalchemi-models` 源码并标注勘误）、署名 CC BY 4.0 论文原图，以及带自动回退与逐位一致验证的 [`chi-rs/`](chi-rs/) 扩展。
>
> **EN:** This fork extends [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) with a bilingual Chinese/English technical guide (every formula verified against `arXiv:2612.35451`, `chi`, and pinned `nvalchemi-models@chi-model`, with paper errata explicitly flagged), attributed CC BY 4.0 figures, and an optional bit-exact Rust CPU hotspot accelerator ([`chi-rs/`](chi-rs/)) with automatic Python/Numba fallback.

> [!WARNING]
> 上游提示 / Upstream notice: Early release for visibility. We are happy to work with the community to address any bugs or feature requests.

- **论文 / Paper**: [χ₀: Empirical Laws Guide Atomistic Modeling at Scale](https://arxiv.org/abs/2612.35451) (Qu et al., UC Berkeley ASK Lab & NVIDIA, Dec 2026)
- **项目主页 / Project page**: <https://ask-berkeley.github.io/chi>
- **上游模型代码与 CuTe 内核 / Model code & kernels**: [nvalchemi-models](https://github.com/NVIDIA/nvalchemi-models) (`nvalchemi_models.models.chi`; `uv.lock` 当前锁定 / currently pinned to [`EricZQu/nvalchemi-models@chi-model`](https://github.com/EricZQu/nvalchemi-models/tree/chi-model) `1a9cd4d`)
- **架构精读文档 / Architecture deep dive**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## 目录 / Table of Contents

- [1. 一览 χ₀ 框架 / Framework Overview](#1-一览-χ-框架--framework-overview)
- [2. 数学原理与源码核验 / Mathematics Verified Against Code](#2-数学原理与源码核验--mathematics-verified-against-code)
- [3. 跨领域实验结果 / Cross-Domain Results](#3-跨领域实验结果--cross-domain-results)
- [4. 精读勘误与论文↔代码差异 / Errata & Paper-vs-Code Discrepancies](#4-精读勘误与论文代码差异--errata--paper-vs-code-discrepancies)
- [5. Rust CPU 热点加速 (`chi-rs`) / Rust Acceleration](#5-rust-cpu-热点加速-chi-rs--rust-acceleration)
- [6. 安装 / Install](#6-安装--install)
- [7. 开源模型 / Models](#7-开源模型--models)
- [8. 快速上手与 ASE 接口 / Quick Start & ASE](#8-快速上手与-ase-接口--quick-start--ase)
- [9. 预设泛函 / Presets](#9-预设泛函--presets)
- [10. 精度模式 / Precision](#10-精度模式--precision)
- [11. 示例 / Examples](#11-示例--examples)
- [12. 训练、微调与蒸馏 / Training](#12-训练微调与蒸馏--training)
- [13. 即将推出、测试、引用与许可 / Coming Soon, Tests, Citation & License](#13-即将推出测试引用与许可--coming-soon-tests-citation--license)

---

## 1. 一览 χ₀ 框架 / Framework Overview

### 中文

χ₀（Chi）是一个**无图（graph-free）Transformer 通用原子间势**，用**同一套主干权重**同时覆盖有机分子、电解质、催化固液界面与体相无机材料。与依赖固定邻域截断图、显式边特征和手工等变张量积的传统 MLIP 不同，χ₀ 将**数据配比（化学难度定律）**、**算力分配（IsoFLOP 缩放定律）**、**可学习的原子局域性注意力**与**硬件原生 Tensor Core 内核**作为统一整体来设计：

- **无显式边特征**：直接在原子 token 上执行稠密注意力，通过可微包络从数据里为每一层自动学出 $`3\text{–}30\,\text{\AA}`$ 的感受野。
- **速度–精度新帕累托前沿**：1.62B Teacher 在 OMol25 上以与 UMA 相当的速度取得约 **2× 更低**的能量 MAE；蒸馏出的 74M Small 学生在多项基准上比 UMA-1.2 **快近 10 倍且更准**。
- **高硬件利用率与十亿原子规模**：在 32× B300 上训练达 **35% MFU**（最高达 UMA 的 **50×**），并通过自定义 `bf16x6`/`bf16x3` CuTe 内核与多卡空间域分解完成 **10 亿原子水滴**动力学模拟。

### EN

χ₀ (Chi) is a **graph-free Transformer universal interatomic potential** that models molecules, electrolytes, catalytic solid–liquid interfaces, and bulk inorganic materials with a **single set of backbone weights**. Rather than hand-engineering fixed neighbor graphs, edge states, and specialized equivariant tensor products, χ₀ co-designs **difficulty-guided data sampling**, **IsoFLOP compute scaling**, **learned atomic locality**, and **Tensor-Core-native numerical kernels**:

- **No stored edge features:** Dense Transformer attention acts directly on atomic tokens, with differentiable cutoffs learning per-layer receptive fields spanning $`3\text{–}30\,\text{\AA}`$ from data.
- **New speed–accuracy Pareto frontier:** The 1.62B Teacher achieves **~2× lower** energy MAE than UMA on OMol25 at matched simulation speed, while the distilled 74M Small student runs **nearly 10× faster** than UMA-1.2 with higher accuracy across multiple benchmarks.
- **Hardware-native scale:** Sustains **35% MFU** on 32× NVIDIA B300 GPUs (up to **50×** UMA's MFU) and scales via custom `bf16x6`/`bf16x3` CuTe kernels and domain decomposition to **1 billion atoms of liquid water**.

![Figure 1: chi0 framework overview and speed-accuracy Pareto frontier](docs/figures/fig01_overview.png)
*图 1 / Figure 1：χ₀ 整体框架（算力缩放定律、化学难度采样、无图可学习局域性架构）与 OMol25 / X23b / 液体密度 / 催化基准的速度–精度帕累托前沿。 / Overview of the χ₀ framework (compute scaling laws, difficulty-guided sampling, graph-free learned locality) and the resulting speed–accuracy Pareto frontier across OMol25, X23b, liquid densities, and catalysis. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 1, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

```mermaid
flowchart LR
    D["CommonChem (543M structs / 37B atoms)"] --> P["Niggli + SO(3) + Static FFD Pack [P, 350]"]
    P --> E["DispBasis Moments (6A & 30A) + Z / D_t / Q,S"]
    E --> T["20x Transformer (12 Short-Range List + 12 Long-Range Dense)"]
    T --> H["Multi-LoT SwiGLU Heads -> fp64 E (+ Autograd F, S)"]
    H --> S["Distillation (L/M/S) & 1h LoRA (r2SCAN) & 1B-Atom DD"]
```

---

## 2. 数学原理与源码核验 / Mathematics Verified Against Code

> 本节所有公式均已逐条核对 `arXiv:2612.35451`、`ASK-Berkeley/chi` 与上游 `nvalchemi_models.models.chi`（`chi-model` 分支）。完整张量形状与行号索引见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。
>
> **EN:** Every equation below has been cross-checked against `arXiv:2612.35451`, `ASK-Berkeley/chi`, and upstream `nvalchemi_models.models.chi` (`chi-model`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full file/line provenance.

### 2.1 无图几何矩与化学嵌入 / Graph-Free Geometric & Chemical Embedding

```math
n_{im} = \sum_{j, L} \varepsilon\!\left(\frac{d_{ijL}}{r_c}\right)\phi_m(d_{ijL}), \qquad \mathbf{m}_{im} = \sum_{j, L} \varepsilon\!\left(\frac{d_{ijL}}{r_c}\right)\phi_m(d_{ijL})\,\mathbf{r}_{ijL}
```

```math
\mathbf{s}_i = W_s \log(1 + \mathbf{n}_i) \in \mathbb{R}^{512}, \qquad V_i = W_v \mathbf{M}_i \in \mathbb{R}^{512 \times 3}
```

```math
\mathbf{h}_i^{(0)} = \mathrm{N}\!\left(\sigma\!\left(W_n\big[\mathrm{N}(E_{Z_i});\,\mathrm{N}(\mathbf{g}_i)\big]\right)\right) + D_t + \mathbf{c}, \qquad \mathbf{c} = \mathrm{N}\!\left(\sigma\!\left(W_c\big[\mathrm{N}(\mathbf{w}_q Q + \mathbf{b}_q);\,\mathrm{N}(\mathbf{w}_s S + \mathbf{b}_s)\big]\right)\right)
```

#### 中文
在第一层注意力之前，每个原子 $`i`$ 将局部邻域位移 $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$（$`d_{ijL} = \lVert \mathbf{r}_{ijL} \rVert_2`$）直接收缩为零阶密度矩 $`n_{im}`$ 和一阶向量矩 $`\mathbf{m}_{im} \in \mathbb{R}^3`$，**全程不存储边状态**（论文 Eq. 12–17，`disp_basis.py` & `_network.py`）。代码对 $`r_{\max} = 6\,\text{\AA}`$ 与 $`30\,\text{\AA}`$ 两组（每组 $`M = 128`$ 个等距高斯径向基，周期体系将 30 Å 组置零）分别收缩为 $`\mathbf{s}_i \in \mathbb{R}^{512}`$ 与 $`V_i \in \mathbb{R}^{512 \times 3}`$，拼接后经两层 SiLU MLP 得到 $`\mathbf{g}_i \in \mathbb{R}^d`$，再与元素查表 $`E_{Z_i}`$、数据集嵌入 $`D_t`$ 及全局电荷–自旋嵌入 $`\mathbf{c}`$ 融合（$`\mathrm{N}`$ 表示 RMSNorm，$`\sigma`$ 表示 SiLU）。

> **源码核验细节**：`_fairchem_charge_spin.py` L67 将未标注自旋（`spin == 0`）替换为哨兵值 **`-100.0`** 以区分闭壳单重态；此外底层 `ChiModel._tensor_batch` 接受 `spin = 2S`（`0` 为单重态），而高层 `ChiToolkitModel`/`ChiCalculator` 接受自旋多重度 `2S + 1`（`1` 为单重态）。

#### EN
Before the first attention block, each atom $`i`$ contracts neighbor displacements $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$ ($`d_{ijL} = \lVert \mathbf{r}_{ijL} \rVert_2`$) directly into zeroth density moments $`n_{im}`$ and first vector moments $`\mathbf{m}_{im} \in \mathbb{R}^3`$ with **no edge tensors stored** (Paper Eqs. 12–17, `disp_basis.py` & `_network.py`). Across two cutoff groups ($`r_{\max} = 6\,\text{\AA}`$ and $`30\,\text{\AA}`$, $`M = 128`$ evenly spaced Gaussians each; 30 Å group zeroed on periodic inputs), moments contract into $`\mathbf{s}_i \in \mathbb{R}^{512}`$ and $`V_i \in \mathbb{R}^{512 \times 3}`$, pass through a 2-layer SiLU MLP to yield $`\mathbf{g}_i \in \mathbb{R}^d`$, and fuse with element lookup $`E_{Z_i}`$, dataset vector $`D_t`$, and global charge–spin embedding $`\mathbf{c}`$ ($`\mathrm{N}`$ = RMSNorm, $`\sigma`$ = SiLU).

> **Code detail:** `_fairchem_charge_spin.py` L67 maps unspecified spin (`spin == 0`) to sentinel **`-100.0`** to separate unlabeled periodic systems from closed-shell singlets. Note also the API split: low-level `ChiModel._tensor_batch` expects `spin = 2S` (`0` = singlet), whereas `ChiToolkitModel`/`ChiCalculator` expect spin multiplicity `2S + 1` (`1` = singlet).

---

### 2.2 可学习局域性注意力与方向值 / Learned-Locality Attention & Directional Values

```math
\varepsilon(x) = (1 - x^{\alpha})^{\beta}\;\mathbf{1}_{x < 1}, \qquad t(d; r_c, \delta) = 1 - (3u^2 - 2u^3), \qquad u = \operatorname{clip}\!\left(\frac{d - (r_c - \delta)}{\delta},\; 0,\; 1\right),\quad \delta = 0.5\,\text{\AA}
```

```math
C_{ijL} = \sum_{\rho=1}^{4} \sum_{\alpha=1}^{16} u_i^{\rho\alpha} w_j^{\rho\alpha}\,\phi_\rho(d_{ijL})\,Y_\alpha\!\left(\frac{\mathbf{r}_{ijL}}{d_{ijL}}\right), \qquad \mathbf{d}_i = \sum_j a_{ij}\,\bar{\mathbf{p}}(\mathbf{r}_{ij})
```

```math
w_{ijL} = \exp\!\Big(m\big(1 - \varepsilon(d_{ijL}/r_c)\big) + t(d_{ijL})\operatorname{cap}_{9,1}(C_{ijL})\Big), \qquad b_{ij} = \max\!\left(\log \sum_{L:\,\varepsilon > 0} w_{ijL},\; m\right), \qquad m = -23
```

```math
z_{ij} = \begin{cases} t\!\left(\min_{L:\,\varepsilon > 0} d_{ijL}\right)\operatorname{cap}_{8,2}(x_{ij}) + b_{ij}, & \exists\, L:\, d_{ijL} < r_c \\ -10^4, & \text{otherwise} \end{cases}
```

#### 中文
每层 Transformer 将 $`H`$ 个头（`head_dim = 128`）均分为**短程 list 头**（$`r_c \le 6\,\text{\AA}`$，所有体系启用）和**长程 dense 头**（$`r_c \le 30\,\text{\AA}`$，仅非周期分子启用）。论文 Eq. (1)–(4) 给出核心框架，而实际代码（`_layers/attention/cutoff.py`, `features.py`, `gate_clamp.py`）包含如下精确实现：

- **径向–角向门控（仅短程头）**：4 个高斯壳（中心 `[0.75, 2.25, 3.75, 5.25]` Å，$`\sigma = 0.75\,\text{\AA}`$）× 16 个未归一化实立体谐波（$`\ell \le 3`$）= 64 维基函数，由投影 $`u_i, w_j`$（其中仅 $`W_u`$ / `rad_q` 零初始化，`rad_k` 保持正态初始化）加权。
- **非对称 $`C^1`$ 软钳位 + 硬掩码**：内容打分 $`x_{ij} = \frac{\mathrm{N}(q_i)\cdot\mathrm{N}(k_j)}{\sqrt{d_h}}`$ 用**拐点 8、宽 2** 钳位 $`\operatorname{cap}_{8,2}`$ 至 $`\pm 10`$；门控 $`C_{ijL}`$ 用**拐点 9、宽 1** 钳位 $`\operatorname{cap}_{9,1}`$ 至 $`\pm 10`$；超出 $`r_c`$ 赋予硬掩码 `-1e4`，确保权重精确归零，支持大体系精确 $`\mathcal{O}(N)`$ 分块稀疏推理。
- **19 维方向值（仅短程头，Eq. 20）**：将注意力权重 $`a_{ij}`$ 作用在跨周期像加权平均后的 1–3 阶笛卡尔单项式 $`\bar{\mathbf{p}}(\mathbf{r}_{ij}) \in \mathbb{R}^{19}`$ 上（**10 个三次项乘 `1/36`**，GPU 内核按 `DIR_VALUE_PAD = 8` 零填充至 **24 通道**对齐），经零初始化线性投影 `dir_value_proj_weight` 加回注意力输出投影 `o_proj` 后的结果。
- **双归一化残差块与包络热启（Eq. 18–19）**：$`\mathbf{h}' = \mathbf{h} + \mathrm{N}(\mathrm{Attn}(\mathrm{N}(\mathbf{h})))`$，$`\mathbf{h}'' = \mathbf{h}' + \mathrm{N}(\mathrm{SwiGLU}(\mathrm{N}(\mathbf{h}')))`$（MLP 隐宽 $`4d`$）。**源码核验**：$`\alpha, \beta`$ 通过 `softplus` 参数化并钳位在 `[3.0, 9.0]`；正式预训练配置 `commonchem.yaml` 从 100k 步先导实验导出的 `envelope_100k.json` 热启（而非纯 5 Å），守恒阶段以 `peak_lr: 1e-12` 冻结包络。

#### EN
Each layer splits its $`H`$ heads (`head_dim = 128`) equally into **short-range list heads** ($`r_c \le 6\,\text{\AA}`$, all systems) and **long-range dense heads** ($`r_c \le 30\,\text{\AA}`$, molecules only). Beyond Paper Eqs. (1)–(4), `cutoff.py`, `features.py`, and `gate_clamp.py` implement:

- **Radial–angular gate (short-range heads only):** 4 Gaussian shells centered at `[0.75, 2.25, 3.75, 5.25]` Å ($`\sigma = 0.75\,\text{\AA}`$) crossed with 16 unnormalized real solid harmonics ($`\ell \le 3`$) = 64 basis functions, weighted by projections $`u_i, w_j`$ (only $`W_u`$ / `rad_q` is zero-initialized; `rad_k` keeps normal init).
- **Asymmetric $`C^1`$ soft clamps & hard mask:** Content score $`x_{ij} = \mathrm{N}(q_i)\cdot\mathrm{N}(k_j)/\sqrt{d_h}`$ uses **knee 8, width 2** ($`\operatorname{cap}_{8,2}`$), while gate $`C_{ijL}`$ uses **knee 9, width 1** ($`\operatorname{cap}_{9,1}`$), both asymptotic to $`\pm 10`$. Periodic images are combined via LogSumExp bias $`b_{ij}`$ with floor $`m = -23`$; pairs outside $`r_c`$ receive hard mask `-1e4`, guaranteeing exact $`\mathcal{O}(N)`$ sparse tiled inference.
- **19-monomial directional values (short-range heads, Eq. 20):** Attention-weighted moments of the 19 degree 1–3 Cartesian monomials (image-averaged with $`w_{ijL}`$), with the **10 cubic monomials scaled by `1/36`** and aligned to **24 channels** (`DIR_VALUE_PAD = 8`) in GPU kernels; zero-initialized `dir_value_proj_weight` adds the projected moments to the **post-`o_proj` attention output**.
- **Pre/Post-RMSNorm residual block & envelope init (Eqs. 18–19):** $`\mathbf{h}' = \mathbf{h} + \mathrm{N}(\mathrm{Attn}(\mathrm{N}(\mathbf{h})))`$, $`\mathbf{h}'' = \mathbf{h}' + \mathrm{N}(\mathrm{SwiGLU}(\mathrm{N}(\mathbf{h}')))`$ with $`4d`$ MLP width. `softplus`-parameterized $`\alpha, \beta`$ are clamped to `[3.0, 9.0]`; `commonchem.yaml` warm-starts cutoffs from the 100k-step pilot `envelope_100k.json` (rather than flat 5 Å) and freezes them in conservative fine-tuning via `peak_lr: 1e-12`.

![Figure 8: chi0 learned locality across layers](docs/figures/fig08_learned_locality.png)
*图 8 / Figure 8：χ₀ 各层自动学习到的截断半径分布（a，短程与长程头在不同层自发分化为 <4 Å 到 30 Å）及不同层在分子上的注意力连接强度可视化（b）。 / Layerwise learned cutoffs (a, diversifying from <4 Å to 30 Å across layers) and attention strength visualizations on a molecule (b). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 8, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

### 2.3 经验定律：化学难度采样与 IsoFLOP 算力缩放 / Empirical Laws: Difficulty Sampling & IsoFLOP Scaling

#### 中文
1. **化学难度采样定律（CommonChem，5.43 亿结构 / 370 亿原子）**：先在各子集等原子数配比下训 100k 步，对各子集误差曲线拟合幂律并预测达到“现有最优基线一半误差”所需步数（例如 OMol25 大多数分子子集约需 OMat24 晶体的 **10×** 步数），再结合轨迹冗余度折扣给出整数重复权重 $`w`$（Table 7）。结果将 ωB97M-V / PBE / RPBE 的原子占比从原始的 **20% / 31% / 49%** 调整为采样后的 **61% / 15% / 24%**。
2. **IsoFLOP 算力缩放定律**：在总算力 $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs 上扫描 72M–3.3B 模型，验证损失沿 $`\log N`$ 呈抛物线，极小值外推到 $`\mathcal{O}(10^{22})`$ FLOPs 得出最优参数量约 **1.6B**（分子偏好 1.5B，周期体系偏好 2.3B），从而确定 **1.62B Teacher**。同时，**未被写入损失的物理性质**——旋转输入下的力余弦相似度（学习到的等变性）以及直接力场 Jacobian 反对称/对称比（学习到的守恒性）——均随算力呈可预测的幂律改善。

#### EN
1. **Chemistry Difficulty Sampling (CommonChem: 543M structures, 37B atoms):** A 100k-step atom-balanced pilot run fits per-subset error power laws and extrapolates steps to reach half the best baseline's error (molecular OMol25 subsets require ~10× more steps than OMat24 crystals). Discounting high-redundancy relaxation trajectories gives integer weights $`w`$ (Table 7), shifting ωB97M-V / PBE / RPBE atom shares from **20% / 31% / 49%** raw to **61% / 15% / 24%** sampled.
2. **IsoFLOP Compute Scaling:** Sweeping 72M–3.3B models over $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs traces parabolic IsoFLOP curves whose minima extrapolate to **~1.6B** optimal parameters at $`\mathcal{O}(10^{22})`$ FLOPs (**1.5B** molecular vs **2.3B** periodic), setting the **1.62B Teacher**. Even physical properties not explicitly penalized—rotational force cosine similarity and direct-force Jacobian non-conservativeness—improve predictably with scale.

![Figure 9: Empirical difficulty-guided data sampling](docs/figures/fig09_difficulty_sampling.png)
*图 9 / Figure 9：用 100k 步先导实验的幂律外推量化各化学子集学习难度，进而指导 CommonChem 采样配比。 / Extrapolated steps-to-target power laws from the 100k-step pilot run guiding CommonChem sampling rates. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 9, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 10: IsoFLOP compute scaling laws and emergent physical properties](docs/figures/fig10_scaling_laws.png)
*图 10 / Figure 10：(a) 固定算力 IsoFLOP 抛物线；(b) 最优参数量幂律外推（总体 1.6B，周期 2.3B，分子 1.5B）；(c)(d) 随训练算力涌现的旋转等变性与直接力场守恒性改善趋势。 / (a) Parabolic IsoFLOP curves; (b) Compute-optimal parameter power laws (1.6B overall, 2.3B periodic, 1.5B molecular); (c)(d) Emergent improvements in rotational equivariance and direct-force conservativeness with scale. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 10, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

### 2.4 多泛函损失、特征蒸馏与三阶段训练 / Multi-Functional Loss, Distillation & 3-Stage Training

```math
E = \sum_{i=1}^{N}\Big[e_d^{\text{ref}}(z_i) + \mu_d + \sigma_d \sinh\!\big(\operatorname{clamp}(\epsilon_i, -6, 6)\big)\Big], \qquad \tilde{E}_s = \operatorname{arcsinh}\!\left(\frac{E_s / N_s - \bar{e}_d^{\text{ref}} - \mu_d}{\sigma_d}\right)
```

```math
\mathcal{L}_E = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{s \in \mathcal{B}} \frac{N_s}{\max(N_s^{\text{heavy}}, 1)} \lvert \tilde{E}_s - \tilde{E}_s^{\text{DFT}} \rvert, \qquad \mathbf{m}(\mathbf{s}) = \left(s_{xx},\, s_{yy},\, s_{zz},\, \sqrt{2}\,s_{yz},\, \sqrt{2}\,s_{xz},\, \sqrt{2}\,s_{xy}\right)^\top
```

```math
\mathcal{L}_{\text{distill}} = \mathcal{L}_{\text{sup}} + \lambda_{\text{phase}} \cdot \frac{\frac{1}{N_{\text{tot}} d_T} \sum_i \lVert W \mathbf{h}_i^S - \mathbf{h}_i^T \rVert_2^2}{\operatorname{sg}\!\left(\frac{1}{N_{\text{tot}} d_T} \sum_i \lVert \mathbf{h}_i^T - \bar{\mathbf{h}}^T \rVert_2^2\right) + 10^{-6}}
```

#### 中文
- **能量与重尾压缩（Eq. 5–10, 21，`stacked_loss.py`, `_heads/stacked.py`）**：每原子输出 $`\epsilon_i`$ 先硬钳位到 $`[-6, 6]`$，在 **fp64** 下按原子求和以保持尺寸广延性（输出头下投影带 μP 风格缩放 `head_down_mult = 0.1`），能量损失按 $`N_s / \max(N_s^{\text{heavy}}, 1)`$ 加权以防富氢分子权重过小。
- **力与应力损失（直接预训练 vs 守恒微调）**：直接预训练（`phase1.yaml`）对力做旋转等变范数压缩 $`T(\mathbf{f}_i) = \frac{\mathbf{f}_i}{\lVert \mathbf{f}_i \rVert_2}\operatorname{arcsinh}\!\left(\frac{\lVert \mathbf{f}_i \rVert_2}{\sigma_d^F}\right)`$（在 $`\le 10^{-8}`$ 平滑回退线性）并对 Voigt-6 应力做逐分量 `arcsinh`；守恒微调（`grad.yaml`、`stacked_loss.py` L188–213）移除 `arcsinh`，直接惩罚物理单位（eV/Å）的力欧氏误差，并将 Voigt-6 应力通过 `voigt6_to_mandel` 转为 **Mandel 坐标** $`\mathbf{m}(\mathbf{s})`$ 再取 L2 范数（严格等于旋转不变 Frobenius 范数 $`\lVert \mathbf{S} \rVert_F`$，论文未写此步）。
- **最终层特征蒸馏（Eq. 11，`src/chi/distill/distill.py`）**：学生对齐冻结教师的最终 Post-RMSNorm 原子隐状态 $`\mathbf{h}_i^T`$（分母方差经 `detach()` 并加 `1e-6` 下界，训练后丢弃线性投影 $`W`$）。**论文 vs 配置差异**：论文 App. C.4 声称两阶段均为 $`\lambda = 10`$，但仓库实际配置中 **Phase 1（直接蒸馏）为 `coef: 100`（$`\lambda = 100`$）**，仅 **Phase 2（守恒蒸馏）为 `coef: 10`（$`\lambda = 10`$）**。
- **实际三阶段训练**：除论文 Table 8 的 Stage 1（`commonchem.yaml`，2M 步直接力 bf16）与 Stage 2a（`commonchem_gradft.yaml`，1M 步守恒力 bf16）外，代码还包含 **Stage 2b（`commonchem_gradft_high_precision.yaml`）**：20,000 步高精度守恒精调（`six_term` + `bf16w`，`compiled_force_vjp: false`，线性 LR `1e-6 -> 0`）。

#### EN
- **Extensive fp64 energy & heavy-atom weighting (Eqs. 5–10, 21):** Per-atom outputs $`\epsilon_i`$ are clamped to $`[-6, 6]`$, mapped via $`\sigma_d\sinh(\epsilon_i)+\mu_d`$, and summed in **fp64** (with `head_down_mult = 0.1` on the head down-projection). The compressed energy error is weighted by $`N_s / \max(N_s^{\text{heavy}}, 1)`$ so hydrogen-rich molecules are not underweighted.
- **Direct vs conservative forces & Mandel stress:** Direct pre-training (`phase1.yaml`) uses rotation-equivariant `arcsinh_norm` on forces (with `eps = 1e-8` linear fallback at zero) and component-wise `arcsinh` on Voigt-6 stress; conservative fine-tuning (`grad.yaml`, `stacked_loss.py` L188–213) drops `arcsinh`, penalizes raw eV/Å force norms, and converts Voigt-6 stress via `voigt6_to_mandel` into **Mandel coordinates** $`\mathbf{m}(\mathbf{s})`$ so $`\lVert \mathbf{m}(\mathbf{s}) \rVert_2 = \lVert \mathbf{S} \rVert_F`$ is strictly rotation-invariant (undocumented in the paper).
- **Distillation (Eq. 11) & actual 3-stage recipe:** Students align final post-RMSNorm atomic embeddings $`\mathbf{h}_i^T`$ through a discarded linear adapter $`W`$ (mean variance detached with `1e-6` floor in `distill.py`). *Config discrepancy:* YAML configs use **$`\lambda = 100`$** (`coef: 100`) in Phase 1 direct distillation and **$`\lambda = 10`$** (`coef: 10`) only in Phase 2 conservative distillation (paper App. C.4 states $`\lambda = 10`$ in both). Beyond Stage 1 (`commonchem.yaml`, 2M direct bf16) and Stage 2a (`commonchem_gradft.yaml`, 1M conservative bf16), configs include **Stage 2b** (`commonchem_gradft_high_precision.yaml`, 20k steps in `six_term` + `bf16w`, `compiled_force_vjp: false`, linear LR `1e-6 -> 0`).

---

### 2.5 硬件原生 `bf16x6` / `bf16x3` 内核与十亿原子模拟 / Hardware-Native `bf16x6` / `bf16x3` Kernels & Billion-Atom MD

```math
a_0 = \operatorname{bf16}(a), \qquad a_1 = \operatorname{bf16}(a - a_0), \qquad a_2 = \operatorname{bf16}(a - a_0 - a_1), \qquad a = a_0 + a_1 + a_2
```

```math
a \cdot b \approx (a_2 b_0 + a_1 b_1 + a_0 b_2) + (a_1 b_0 + a_0 b_1) + a_0 b_0
```

#### 中文
为在高速 bf16 Tensor Core 上恢复 fp32 级守恒力与 $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE 能量守恒，上游 `nvalchemi_models/_kernels/fastf32/bf16x6/` 将任意 fp32 激活 $`a`$ 经三次 RNE 残差取整无损拆分为 3 个 bf16 分量（覆盖全部 24 位尾数）：
- **注意力内核（`bf16x6` / `six_term`，`bf16x6/mma.py` L29–82）**：在 $`3 \times 3 = 9`$ 个乘积中**保留最大的 6 项、舍弃最小的 3 项**（$`a_2 b_1,\, a_1 b_2,\, a_2 b_2`$），并按从小到大顺序累加进 fp32 累加器。
- **线性层内核（`bf16x3` / `bf16w`）**：权重保留单 bf16（$`w_0`$），仅激活分 3 段，每次线性投影仅需 **3 次 bf16 Tensor Core GEMM**（输出头和嵌入读取仍使用 `six_term`）。

> [!CAUTION]
> **确认论文勘误 / Confirmed Paper Erratum (Fig. 11d caption)**：论文图 11d 图注误写为 *"drop 6 of the 9 operations (keeping only high-high, and high-low computations)"*（写成丢 6 留 3）；实际正文 Sec. III.5（*"the six largest of the nine pairwise products"*）与真实 CuTe 内核源码 `bf16x6/mma.py` L29–82 均为 **保留 6 项、丢弃 3 项**。 / Paper Fig. 11d caption erroneously writes *"drop 6 of the 9 operations"*; Sec. III.5 and `bf16x6/mma.py` L29–82 confirm **keeping 6 and dropping 3**.

#### EN
To recover fp32-accurate conservative forces and $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE energy drift on bf16 Tensor Cores, `_kernels/fastf32/bf16x6/` splits each fp32 activation into 3 RNE bf16 limbs covering all 24 significand bits ($`a = a_0 + a_1 + a_2`$):
- **Attention (`bf16x6` / `six_term`, `bf16x6/mma.py` L29–82):** Retains the **6 largest** of 9 products accumulated smallest-to-largest and drops the **3 smallest** ($`a_2 b_1,\, a_1 b_2,\, a_2 b_2`$).
- **Decoder linear layers (`bf16x3` / `bf16w`):** Weights stay single-bf16 ($`w_0`$) while activations use all 3 limbs (**3 bf16 Tensor Core GEMMs** per linear layer; output heads and embedding readouts still use `six_term`).

![Figure 11: Hardware MFU, MD throughput, and 3-limb bf16x6/bf16x3 Tensor Core decomposition](docs/figures/fig11_hardware_kernels.png)
*图 11 / Figure 11：(a) 训练/推理 MFU（最高达 UMA 的 50×）；(b) 水滴 MD 模拟速度（ns/day）与单卡显存上限（比 UMA / MACE-POLAR-L 多装 100× 以上原子）；(c)–(e) 3-limb fp32 拆分与 Tensor Core 乘加策略（注意 d 图注“drop 6”系印错，实为留 6 丢 3）。 / (a) Training/inference MFU (up to 50× UMA); (b) Water-droplet MD throughput (ns/day) and single-GPU memory limits (>100× more atoms than UMA/MACE-POLAR-L); (c)–(e) 3-limb fp32 decomposition and Tensor Core MMA strategy (erratum: Fig. 11d caption says "drop 6", actual kernel keeps 6 and drops 3). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 11, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 5: Billion-atom water simulation on GB300 NVL72](docs/figures/fig05_billion_water.png)
*图 5 / Figure 5：利用精确局域稀疏注意力与多 GPU 空间域分解，在单机架 72× NVIDIA GB300 NVL72（约 1,400 万原子/卡）上模拟 10 亿原子水滴（~267 nm），径向分布函数 $`g_{\text{OO}}(r)`$ 与实验吻合。 / One-billion-atom liquid water droplet (~267 nm) simulated on one 72-GPU GB300 NVL72 rack (~14M atoms/GPU) via exact local sparse attention and domain decomposition, with $`g_{\text{OO}}(r)`$ matching experiment. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 5, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

## 3. 跨领域实验结果 / Cross-Domain Results

### 3.1 分子、液体与分子晶体 / Molecules, Liquids & Molecular Crystals

#### 中文
- **OMol25 榜单（Table 1）**：χ₀ T 以平均排名 **1.7** 登顶（UMA-M-1.1 为 5.3，UMA-S-1.2 为 6.3），在电离能/电子亲和势（103 meV）、自旋能隙（138 meV）、长程距离标度（13.4 meV）与配体–口袋作用（15.9 meV）上优势尤为显著；且作者复算 DFT 证实弛豫任务 >70% 表面误差来自找到了比参考 DFT 能量更低的局部极小值。
- **95 项耦合簇 / QMC / 实验基准**：整体误差低于 UMA 与专攻分子且显式建模极化/电荷自旋的 MACE-POLAR-L。
- **1 ns NPT 液体与电解质密度（Fig. 3）**：尽管 OMol25 训练数据不含应力标签，通过晶胞应变求导得到的守恒应力在 62 种有机液体和 16 种电解质上均与实验高度吻合；且 74M χ₀ S 以 10× 于 UMA-1.2 的速度达到最低平均误差，D4 替换 VV10 色散后可显著消除系统密度偏差。
- **X23b 分子晶体（Fig. 4, Table 2）**：OMC 头（有应力监督）晶胞体积误差更低（4.00%–4.46%，其中 χ₀ T 为 4.00%），OMol+D4rev 头晶格能 MAE 低至 **0.95–1.02 kcal/mol**。

#### EN
- **OMol25 Leaderboard (Table 1):** χ₀ T achieves **1.7** average rank (vs 5.3 for UMA-M-1.1 and 6.3 for UMA-S-1.2), excelling on IE/EA (103 meV), spin gaps (138 meV), long-range distance scaling (13.4 meV), and ligand–pocket interactions (15.9 meV). Re-running DFT shows >70% of apparent relaxation errors occur because χ₀ locates deeper local minima than the reference.
- **95 Coupled-Cluster / QMC / Experimental Benchmarks:** Beats UMA and molecule-only MACE-POLAR-L (which explicitly models polarization, charge, and spin) on average across coupled-cluster and experimental evaluations.
- **1 ns NPT Liquid & Electrolyte Densities (Fig. 3):** Accurately predicts 1 ns NPT densities across 62 organic liquids and 16 electrolytes via strain-differentiated stress despite zero molecular stress labels during training; 74M χ₀ S achieves the lowest average error while running 10× faster than UMA-1.2, and replacing VV10 with D4 dispersion reduces systematic density bias.
- **X23b Molecular Crystals (Fig. 4, Table 2):** The stress-supervised OMC head achieves lower relaxed cell-volume error (4.00%–4.46%, with χ₀ T at 4.00%), while the OMol+D4rev head reaches **0.95–1.02 kcal/mol** lattice-energy MAE.

![Figure 2: OMol25 leaderboard and coupled-cluster evaluations](docs/figures/fig02_omol_ccsd.png)
*图 2 / Figure 2：OMol25 榜单（高自旋、带电、长程相互作用）及代表性耦合簇 / 实验分子评估对比。 / OMol25 leaderboard performance (high spin, charge, long-range interactions) and representative coupled-cluster & experimental benchmarks. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 3: Organic liquid and electrolyte densities from 1 ns NPT MD](docs/figures/fig03_liquid_density.png)
*图 3 / Figure 3：1 ns NPT（298 K, 1 atm）预测的有机液体（a: ωB97M-V；b: D4 修正降低系统偏差）与电解质（c）密度对比实验值。 / Organic liquid (a: ωB97M-V; b: D4-corrected reducing bias) and electrolyte (c) densities from 1 ns NPT MD (298 K, 1 atm) compared to experiment. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 4: X23b molecular crystal lattice energies and cell volumes](docs/figures/fig04_omc_x23b.png)
*图 4 / Figure 4：X23b 分子晶体晶格能与弛豫体积相对实验值的误差对比（OMC 头 vs OMol 头）。 / X23b molecular crystal lattice-energy and relaxed cell-volume errors against experiment (OMC vs OMol heads). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 4, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

### 3.2 催化、固液界面与体相材料 / Catalysis, Interfaces & Bulk Materials

#### 中文
- **催化（OC25，Fig. 6 & Fig. 12, Table 3）**：伪溶剂化能 MAE **51 meV**（UMA-S-1.2.1 为 104 meV，误差减半）；24 个显式水相表面断键 CI-NEB 反应能垒 MAE **34.1 meV** vs UMA-S-1.2.1 **57.6 meV**（降低 **40.7%**，$`p = 0.0065`$）；100 ps 固液界面 NVT 准确复现 AIMD 轴向水密度分层，8 ns Cu(100) 界面元动力学复现 Cs 阳离子促进 CO 二聚化的自由能垒降低。
- **体相材料（MatCalc，Fig. 7, Table 4）**：仅用 **1 小时（5k 步）秩-16 LoRA + 新输出头**适配 r2SCAN（完全保留通用基座权重，无需像 UMA 那样全参数微调），在 MatCalc r2SCAN 平均误差中排名第一（例如全家族 T/L/M/S 形成能 MAE **22.4–29.3 meV/atom**，vs UMA-S-1.2.1 FT 的 105 meV/atom）；同时诚实指出所有模型在实验材料性质上仍受限于数据多样性。

#### EN
- **Catalysis (OC25, Figs. 6 & 12, Table 3):** Cuts pseudo-solvation MAE in half (**51 meV** vs 104 meV for UMA-S-1.2.1) and reduces 24 solvated surface CI-NEB reaction barrier MAE by **40.7%** (**34.1 meV** vs 57.6 meV, $`p = 0.0065`$), while reproducing AIMD interfacial water layering (100 ps NVT) and Cs-promoted CO dimerization free-energy profiles on Cu(100) (8 ns metadynamics).
- **Bulk Materials (MatCalc, Fig. 7, Table 4):** Adapts to r2SCAN in **under 1 hour (5k steps)** via rank-16 LoRA + a new output head without touching base weights, achieving the lowest average r2SCAN error on MatCalc (e.g., **22.4–29.3 meV/atom** formation energy MAE across χ₀ T/L/M/S vs 105 meV/atom for UMA-S-1.2.1 FT), while honestly noting data-limited errors vs experiment across all models.

![Figure 6: Catalysis pseudo-solvation energies and NEB reaction barriers](docs/figures/fig06_catalysis.png)
*图 6 / Figure 6：OC25 伪溶剂化能误差（a）与 24 个显式水相表面断键 NEB 反应能垒预测（b，χ₀ MAE 34.1 meV vs UMA-S-1.2.1 57.6 meV）。 / OC25 pseudo-solvation energy errors (a) and 24 solvated surface bond-cleavage NEB activation barriers (b, χ₀ MAE 34.1 meV vs UMA-S-1.2.1 57.6 meV). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 6, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 12: Solid-liquid interface NVT water profiles and Cu(100) CO dimerization metadynamics](docs/figures/fig12_catalysis_md.png)
*图 12 / Figure 12：(a) 固液界面 100 ps NVT 氧/氢轴向摩尔密度分布对比 AIMD；(b) 溶剂化 Cu(100) 上 CO 二聚化自由能曲线（0 或 2 个 Cs 阳离子）。 / (a) Axial O/H molar density profiles from 100 ps NVT MD at metal–water interfaces vs AIMD; (b) Free-energy profiles for CO dimerization on solvated Cu(100) with 0 or 2 Cs cations. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 12, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 7: MatCalc r2SCAN and experimental bulk materials evaluations](docs/figures/fig07_materials_matcalc.png)
*图 7 / Figure 7：MatCalc r2SCAN 与实验体相材料基准评估（χ₀ 仅经 1 小时 5k 步 LoRA 适配 r2SCAN）。 / MatCalc r2SCAN and experimental bulk materials benchmarks (χ₀ adapted to r2SCAN via 1-hour 5k-step LoRA without altering base weights). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 7, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

## 4. 精读勘误与论文↔代码差异 / Errata & Paper-vs-Code Discrepancies

下表汇总我们对照 `arXiv:2612.35451`、`ASK-Berkeley/chi` 与 `nvalchemi-models@chi-model` 核实的关键发现（完整 10 项含行号证据见 [`docs/ARCHITECTURE.md#7`](docs/ARCHITECTURE.md#7-精读发现与勘误--careful-read-findings--errata)）：

**EN:** Key verified discrepancies and paper errata found by reading the paper alongside both repositories (full 10-item audit with exact line numbers in [`docs/ARCHITECTURE.md#7`](docs/ARCHITECTURE.md#7-精读发现与勘误--careful-read-findings--errata)):

| 发现 / Finding | 论文说法 / Paper | 代码与配置实情 / Actual Code & Configs |
| :--- | :--- | :--- |
| **Fig. 11d 图注印错**<br>Paper Erratum | 写为 *"drop 6 of the 9 operations"*（丢 6 留 3）<br>Caption says *"drop 6 of the 9"* | Sec. III.5 正文与 `bf16x6/mma.py` 均为 **保留 6 项、丢弃 3 项**<br>Sec. III.5 & `bf16x6/mma.py` confirm **keep 6, drop 3** |
| **蒸馏权重 $`\lambda`$**<br>Distillation $`\lambda`$ | App. C.4 称两阶段均为 $`\lambda = 10`$ <br>App. C.4 states $`\lambda = 10`$ in both phases | YAML 配置中 **Phase 1（直接蒸馏）为 `coef: 100`**，仅 Phase 2 为 `coef: 10`<br>Phase 1 configs use `coef: 100`; only Phase 2 uses `coef: 10` |
| **隐藏第三训练阶段**<br>3rd Training Stage | Table 8 仅列 2M 直接 + 1M 守恒<br>Table 8 lists only 2M direct + 1M conservative | 配置多出 **Stage 2b** (`commonchem_gradft_high_precision.yaml`)：20k 步 `six_term`+`bf16w` 精调（`compiled_force_vjp: false`）<br>Adds 20k-step Stage 2b in `six_term` + `bf16w` (eager autograd) |
| **Mandel 应力损失**<br>Mandel Stress Loss | App. C.3 仅称 Voigt-6 欧氏范数<br>App. C.3 describes Voigt-6 Euclidean norm | 守恒阶段通过 `voigt6_to_mandel`（非对角乘 $`\sqrt{2}`$）实现**严格旋转不变 Frobenius 范数**<br>Conservative stage applies `voigt6_to_mandel` for exact rotation-invariant $`\lVert \mathbf{S} \rVert_F`$ |
| **包络热启与冻结**<br>Envelope Init & Freeze | 称 5 Å 初始化、守恒阶段冻结<br>Says 5 Å init and frozen in conservative FT | `commonchem.yaml` 载入 `envelope_100k.json` 热启（3.97–29.0 Å）；守恒阶段用 `peak_lr: 1e-12` 冻结<br>Warm-starts from `envelope_100k.json` (3.97–29.0 Å); freezes via `peak_lr: 1e-12` |
| **QK-Norm WD 与宽注意力**<br>QK-Norm WD & Wide Attn | 称仅权重矩阵有 0.01 WD<br>Says 0.01 WD on weight matrices only | `wd_policy` 对 **QK-RMSNorm 同样做 0.01 WD**；Teacher 注意力总宽 **3072 > 隐宽 2048**<br>`wd_policy` also decays 1D QK-RMSNorm scales; Teacher attn width is **3072 > 2048** |

---

## 5. Rust CPU 热点加速 (`chi-rs`) / Rust Acceleration

### 中文

我们首先对 `ASK-Berkeley/chi` 的 CPU 数据管线做剖析，定位了 4 个真实 CPU 热点：Krivy–Gruber **Niggli 晶胞约化**（`reader_common.py`）、**FFD 装箱与稠密布局构建**（`packing.py`）、**8192 桶 SplitMix64 分布式 epoch 索引洗牌与贪心偏移压缩**（`index_kernels.py`，原 Numba 冷启动 >1.1 s）以及 **内联批采样贪心循环**（`batch_sampler.py`）。

我们在 [`chi-rs/`](chi-rs/) 中使用 PyO3 0.24 + Rayon 实现原生扩展 `_chi_rs`，通过 [`src/chi/_rust.py`](src/chi/_rust.py) 自动挂载：
- **零风险自动回退**：未编译扩展、遇到不支持的输入或设置 `CHI_RS=0` 时，自动无缝回退至原始 Python / 延迟加载 Numba 实现。
- **逐位一致验证**：[`tests/test_chi_rs.py`](tests/test_chi_rs.py) 包含 56 项等价性/边界/回退测试（加 8 项许可头测试共 64 项全部通过），打包、洗牌、偏移与批采样全部 **100% 逐位一致（bit-exact）**，1,500 个随机剪切晶胞 Niggli 约化 **1,500/1,500 逐位一致**。

### EN

Profiling `ASK-Berkeley/chi`'s CPU data pipeline revealed four genuine hotspots: Krivy–Gruber **Niggli cell reduction** (`reader_common.py`), **FFD packing & dense layout materialization** (`packing.py`), **8192-bucket SplitMix64 epoch shuffle + greedy CSR offsets** (`index_kernels.py`, >1.1 s Numba cold JIT), and **inline batch preparation** (`batch_sampler.py`).

[`chi-rs/`](chi-rs/) provides a PyO3 0.24 + Rayon native extension (`_chi_rs`) wired through [`src/chi/_rust.py`](src/chi/_rust.py):
- **Zero-risk fallback:** Automatically falls back to pure Python / lazily imported Numba if `_chi_rs` is not installed, encounters an unsupported input, or `CHI_RS=0` is set.
- **Bit-exact verification:** [`tests/test_chi_rs.py`](tests/test_chi_rs.py) runs 56 parity/edge/fallback tests (64 total including 8 license-header tests, all passing), confirming **100% bit-for-bit equality** for packing, shuffling, offsets, and batch preparation, and **1,500/1,500 bitwise equality** on random sheared Niggli cells.

#### 构建与基准复现 / Build & Benchmark

```bash
# 编译并安装可选 Rust 扩展 / Build and install optional Rust extension (requires Rust + maturin)
cd chi-rs && maturin develop --release && cd ..

# 运行纯 CPU 等价性测试与可复现 A/B 基准 / Run CPU-only parity tests & A/B benchmark (CHI_RS=0 disables Rust)
pytest -v tests/test_chi_rs.py tests/test_license_header.py
python chi-rs/bench.py
```

实测结果 / Measured results (Windows AMD64, 32 CPU threads, Python 3.13.18, NumPy 2.5.5, PyTorch 2.16.0+cpu):

| 内核 / Kernel | 工作负载 / Workload | Python / Numba (ms) | Rust `_chi_rs` (ms) | 加速比 / Speedup | 一致性 / Parity |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `niggli_reduce_cell` (loop) | 1,000 sheared cells | 133.50 | 2.46 | **54.19×** | 1,500/1,500 bit-exact / metric $`\le 10^{-8}`$ |
| `niggli_reduce_cells_batch` (Rayon) | 1,000 sheared cells | 133.50 | 0.20 | **680.76×** | bit-exact vs single Rust |
| `pack_batch` (FFD + dense pack) | 20,215 atoms / 322 samples | 14.17 | 1.57 | **9.04×** | **bit-exact** |
| Cold epoch index (incl. JIT) | $`N = 2{,}000{,}000`$ | 1,145.32 | 14.54 | **78.79×** | **bit-exact** |
| `_shuffle_index_and_payload` (warm) | $`N = 2{,}000{,}000`$, `int32` | 17.14 | 8.81 | **1.94×** | **bit-exact** |
| `_greedy_offsets` (warm, compact) | $`N = 2{,}000{,}000`$, `min_atoms>0` | 6.26 | 2.25 | **2.78×** | **bit-exact** |
| `ToolkitBatchSampler._prepare_batches` | $`N = 500{,}000`$ inline | 66.26 | 43.32 | **1.53×** | **bit-exact** |

> **端到端收益诚实说明 / Honest End-to-End Scope**：
> 1.62B Teacher 稳态训练以 GPU 稠密 Transformer 计算为主导（~300 ms/step），DataLoader 异步重叠了大部分 CPU 预处理，因此 `chi-rs` **不会**让 GPU 满载训练的端到端吞吐翻倍；它真正优化的是宿主机 DataLoader CPU 压力、`canonical_cell: true` 与高速小模型（Small/Medium）的喂料尾延迟，以及 epoch 索引冷启动时 ~1.1s+ 的 Numba/LLVM JIT 停顿，且完全不改动任何模型数值计算。
>
> **EN:** Steady-state 1.62B Teacher training (~300 ms/step on 32× B300) is GPU-bound with asynchronous DataLoader overlap, so `chi-rs` will not double GPU-bound step/s. Its practical gains are lower host CPU load, reduced collation/Niggli tail latency (especially for `canonical_cell: true` periodic runs and fast distilled Small/Medium students), and eliminating ~1.1s+ cold Numba/LLVM JIT stalls—without altering a single floating-point model kernel.

---

## 6. 安装 / Install

### 中文
需要 Python 3.13、[uv](https://docs.astral.sh/uv/)、NVIDIA GPU 与 CUDA 13 驱动。

```bash
uv sync --extra cu13
```

可选：编译本分支附带的 Rust CPU 热点加速扩展（无需 GPU 即可在 CPU 端构建与测试）：

```bash
cd chi-rs && maturin develop --release && cd ..
```

Megatron-Core 大规模分布式训练器（可选）：见 [docs/mcore.md](docs/mcore.md)。

### EN
Requires Python 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU and a CUDA 13 driver.

```bash
uv sync --extra cu13
```

Optional: build the `chi-rs` Rust CPU hotspot extension (builds and tests on CPU without a GPU): `cd chi-rs && maturin develop --release`. Megatron-Core trainer (optional): [docs/mcore.md](docs/mcore.md).

---

## 7. 开源模型 / Models

Hugging Face 模型集合 / Hugging Face collection: [nvidia/alchemi](https://huggingface.co/collections/nvidia/alchemi).

| 模型 / Model | Hugging Face 名称 / HF Name | 活跃参数（分子 / 周期）/ Active Params | 力预测方式 / Forces |
| :--- | :--- | ---: | :--- |
| **Chi-0 (Teacher)** | `chi-0-1.5b-cons` | 1,622.74M / 1,368.85M | 能量梯度（守恒）/ energy gradient (conservative) |
| **Chi-0-L** | `chi-0-500m-cons` | 398.92M / 333.78M | 能量梯度（守恒）/ energy gradient (conservative) |
| **Chi-0-M** | `chi-0-150m-cons` | 153.09M / 134.09M | 能量梯度（守恒）/ energy gradient (conservative) |
| **Chi-0-S** | `chi-0-50m-cons` | 74.13M / 62.46M | 能量梯度（守恒）/ energy gradient (conservative) |
| **Chi-0 direct** | `chi-0-1.5b-direct` | ~1,622.7M / ~1,368.9M (same backbone) | 直接输出 / direct output |

---

## 8. 快速上手与 ASE 接口 / Quick Start & ASE

### 中文：使用 [nvalchemi-toolkit](https://github.com/NVIDIA/nvalchemi-toolkit)（推荐，最快）

### EN: With [nvalchemi-toolkit](https://github.com/NVIDIA/nvalchemi-toolkit) (recommended, fastest)

```python
from ase.build import bulk
from nvalchemi.data import AtomicData, Batch

from chi.inference.potential import ChiPotential
from chi.inference.toolkit import ChiToolkitModel

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe")
model = ChiToolkitModel(potential)

atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))  # any ASE Atoms
batch = Batch.from_data_list([AtomicData.from_atoms(atoms)], device=potential.device)

out = model(batch)
print(out["energy"], out["forces"], out["stress"])  # eV, eV/Å, eV/Å³
```

结构弛豫与分子动力学 / Relaxation and MD:

```python
from nvalchemi.dynamics import FIRE, NVTLangevin

FIRE(model, dt=0.1).run(batch, n_steps=100)  # 弛豫；紧 fmax 收敛请用 high_precision=True / relax; load with high_precision=True for a tight fmax

nvt = NVTLangevin(model, dt=1.0, temperature=300.0, friction=0.01)  # fs, K, 1/fs
nvt.run(batch, n_steps=2000)
```

- **支持的动力学与优化器 / Supported**: `FIRE`, `FIRE2`, `LBFGS`, `NVE`, `NVTLangevin`, `NPT`。`NVE` 与 `NPT` 需提供初始速度（见 `examples/md_nve.py`）。 / NVE and NPT need initial velocities (`examples/md_nve.py`).
- **电荷与自旋多重度 / Charge & spin multiplicity**: Charge `atoms.info["charge"]`; spin multiplicity `data.spin = torch.tensor([[2.0]])`.
- **非有限值检查 / Non-finite guard**: `ChiToolkitModel(potential, check_finite=True)` 会在遇到非有限坐标时抛错。 / raises on non-finite positions.
- **纯 PyTorch 路径 / Torch fallback**: `optimized=False` 使用纯 PyTorch 实现而非 CuTe 内核。 / runs the torch implementation instead of the CuTe kernels.
- **动态切换泛函预设 / Switch preset**: `potential.select_preset(name)` switches the preset.

### ASE 接口 / ASE

比 toolkit 慢 / Slower than the toolkit:

```python
from ase.build import bulk

from chi.inference.ase_calculator import ChiCalculator
from chi.inference.potential import ChiPotential

potential = ChiPotential.from_checkpoint("model.safetensors", preset="omat-pbe", high_precision=True)
atoms = bulk("Si", "diamond", a=5.43, cubic=True).repeat((3, 3, 3))
atoms.calc = ChiCalculator(potential)
print(atoms.get_potential_energy(), atoms.get_forces()[0])
```

电荷与自旋多重度 / Charge and spin multiplicity: `atoms.info["charge"]`, `atoms.info["spin"]`.

---

## 9. 预设泛函 / Presets

| 预设名 / Preset | 理论级别 / Level of theory | 训练数据 / Trained on | 适用体系 / Systems |
| :--- | :--- | :--- | :--- |
| `omat-pbe`, `omat-pbe-u` | PBE, PBE+U (VASP；原始总能，无 MP2020 校正 / raw totals, no MP2020 corrections) | OMat24 | 周期 / periodic |
| `salex-pbe`, `salex-pbe-u` | PBE, PBE+U (VASP；原始总能，无 MP2020 校正 / raw totals, no MP2020 corrections) | sAlex | 周期 / periodic |
| `r2scan-matpes` | r2SCAN (VASP) | MatPES | 周期 / periodic |
| `r2scan-mad` | r2SCAN (FHI-aims) | MAD-1.6 | 周期 / periodic |
| `oc20`, `oc25` | RPBE (VASP) | OC20, OC25 | 周期 / periodic |
| `oc22` | PBE (VASP) | OC22 | 周期 / periodic |
| `odac` | PBE (VASP) | ODAC25 | 周期 / periodic |
| `omc` | PBE (VASP) | OMC25 | 周期 / periodic |
| `omol` | ωB97M-V/def2-TZVPD | OMol25 | 分子 / molecules |
| `omol_nodisp` | 去除 D4rev 项的 ωB97M-D4rev / ωB97M-D4rev without its D4rev term（能量与 `omol` 不可直接比较 / energies not comparable with `omol`） | OMol25 | 分子 / molecules |
| `opoly` | ωB97M-V/def2-TZVPD | OPoly26 | 分子 / molecules |

- `Chi-0 direct` 包含 / has: `oc20`, `oc22`, `oc25`, `odac`, `omat-pbe`, `omc`, `opoly`, `salex-pbe`.
- `omol`、`omol_nodisp`、`opoly` 与 `r2scan-mad` 返回总电子能；其余预设使用各自数据集的参考能。 / `omol`, `omol_nodisp`, `opoly` and `r2scan-mad` return total electronic energies; the others use their dataset's reference energies.
- `oc25`、`odac`、`omc`（D3）与 `omol_nodisp`（D4rev）不包含解析色散项。 / `oc25`, `odac`, `omc` (D3) and `omol_nodisp` (D4rev) exclude the dispersion term.

---

## 10. 精度模式 / Precision

详见 / See [docs/precision.md](docs/precision.md).

| 维度 / Aspect | 默认模式 / default (`high_precision=False`) | 高精度模式 / `high_precision=True` |
| :--- | :--- | :--- |
| **适用场景 / Use for** | 单点计算、高通量筛选、NVT / NPT 分子动力学<br>single points, screening, NVT / NPT molecular dynamics | 紧 `fmax` 结构弛豫、能量守恒 NVE 动力学、有限差分<br>relaxation to a tight `fmax`, energy-conserving (NVE) MD, finite differences |
| **数值格式 / Numerics** | `bf16` | `fp32`（Tensor Core 上通过 `bf16x6` / `bf16x3` 仿真 / emulated on Tensor Cores via `bf16x6` & `bf16x3`） |

开源模型默认以 `high_precision=False` 加载。 / The released models load in the default class.

---

## 11. 示例 / Examples

详见 / See [docs/examples.md](docs/examples.md).

```bash
python examples/relax.py --checkpoint model.safetensors --driver toolkit   # 含空位的 Si 晶体，toolkit FIRE 弛豫 / Si crystal with a vacancy, toolkit FIRE
python examples/md_nve.py --checkpoint model.safetensors                   # Si64 NVE（toolkit）能量漂移测试 / Si64 NVE (toolkit), energy drift
torchrun --standalone --nproc-per-node=4 examples/dd.py --checkpoint model.safetensors   # 单体系 4 卡空间域分解 / one system on 4 GPUs
```

---

## 12. 训练、微调与蒸馏 / Training

| 任务 / Task | 配置文件 / Config (`configs/chi/`) | 指南 / Guide |
| :--- | :--- | :--- |
| 开源模型的 LoRA 微调 / LoRA fine-tuning of a released model | 由 `scripts/cut_release_slot.py` 生成 / written by `scripts/cut_release_slot.py` | [docs/training.md](docs/training.md#lora-fine-tuning-of-a-released-model) |
| 在已完成模型上新增理论级别 / A new level of theory on a finished model | `training.finetune.new_slot` | [docs/training.md](docs/training.md#a-new-level-of-theory) |
| 预训练（直接力）/ Pre-training (direct forces) | `commonchem.yaml` | [docs/training.md](docs/training.md#pre-training) |
| 梯度微调（守恒力）/ Gradient fine-tuning (conservative forces) | `commonchem_gradft.yaml`, `commonchem_gradft_high_precision.yaml` | [docs/training.md](docs/training.md#gradient-fine-tuning) |
| 蒸馏至更小学生模型 / Distillation into smaller students | `commonchem_distill_*.yaml` | [docs/training.md](docs/training.md#distillation) |
| 使用 Megatron-Core 预训练 / Pre-training with Megatron-Core | `mcore` extra | [docs/mcore.md](docs/mcore.md) |

在 `configs/chi/cluster/<name>.yaml`（复制自 `example.yaml`）中设置数据集根目录与输出目录并传入 `cluster=<name>`，或直接命令行覆盖：

**EN:** Set the dataset root and run directory in `configs/chi/cluster/<name>.yaml` (copy `example.yaml`) and pass `cluster=<name>`, or pass them directly:

```bash
python -m chi.trainers.toolkit.main -c configs/chi/commonchem.yaml cluster.data_path_full=/path/to/zarr/datasets cluster.run_dir=/path/to/runs
```

将训练产物导出为发布权重文件：`scripts/export_checkpoint.py`（见 [docs/checkpoints.md](docs/checkpoints.md)）。 / Export a run to a model file: `scripts/export_checkpoint.py` ([docs/checkpoints.md](docs/checkpoints.md)).

---

## 13. 即将推出、测试、引用与许可 / Coming Soon, Tests, Citation & License

### 即将推出 / Coming Soon

- 开源模型的全参数微调（主干可训练）。 / Full fine-tuning of a released model with the backbone trainable.
- 解析色散加回（见 [预设泛函](#9-预设泛函--presets)）。 / The dispersion add-back (see [Presets](#9-预设泛函--presets)).

### 测试 / Test

```bash
python -m pytest tests                                     # 完整测试（需 GPU 的用例在无卡时自动跳过）/ tests that need a GPU skip without one
python -m pytest tests/test_chi_rs.py tests/test_license_header.py   # 纯 CPU Rust 逐位一致与许可头检查 / CPU-only Rust parity & SPDX checks
```

面向编程代理 / Coding agents: [AGENTS.md](AGENTS.md) · 开发指南 / Development: [docs/development.md](docs/development.md).

### 引用 / Citation

```bibtex
@misc{qu2026chi0,
  title={$\chi_0$: Empirical Laws Guide Atomistic Modeling at Scale},
  author={Eric Qu and Tobias Kreiman and Kelvin Lee and Atul Thakur and Yutong Bai and Aditi S. Krishnapriyan},
  year={2026},
  eprint={2612.35451},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.35451}
}
```

### 许可与图源署名 / License & Figure Attribution

- **代码 / Code**: Apache-2.0（见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE) / see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)）。
- **论文插图 / Paper Figures (`docs/figures/*.png`)**: 提取自 / Adapted from Qu et al. (2026), [*χ₀: Empirical Laws Guide Atomistic Modeling at Scale*](https://arxiv.org/abs/2612.35451), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)（按 CC BY 4.0 许可协议保留完整署名）。
