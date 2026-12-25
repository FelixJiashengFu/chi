# χ₀ (Chi)：用经验定律指导大规模原子建模 / Empirical Laws Guide Atomistic Modeling at Scale

[![arXiv](https://img.shields.io/badge/arXiv-2612.35451-b31b1b.svg)](https://arxiv.org/abs/2612.35451)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0-blue.svg)](LICENSE)
[![Figures: CC BY 4.0](https://img.shields.io/badge/Paper%20Figures-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-nvidia%2Falchemi-yellow.svg)](https://huggingface.co/collections/nvidia/alchemi)
[![CI](https://github.com/FelixJiashengFu/chi/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/chi/actions/workflows/ci.yml)

> [!TIP]
> **📘 深度架构、数学证明与内核解析文档 / Full Architecture, Proofs & Kernel Deep Dive**：
> 👉 **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** — 包含「一页读懂论文、论文 ↔ 双仓库代码对照（`ASK-Berkeley/chi` + `nvalchemi-models@chi-model`）、单步迭代端到端张量追踪、论文损失 vs 代码实际损失、**$`C^2`$ 截断守恒证明与 `bf16x6` 误差界推导**、**`CompiledForceVjp` / 21-bit 希尔伯特重排 / 静态 Tile CSR / `StaticHaloExchange` 内核拆解**、12 项精读发现与勘误，以及 `chi-rs` Rust 加速剖析」。
>
> **EN:** Read **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** for the full one-page summary, paper ↔ two-repo code map, tensor-by-tensor step walkthrough, paper-vs-code loss audit, **$C^2$ cutoff conservation & `bf16x6` error-bound proofs**, **`CompiledForceVjp` / 21-bit Hilbert sort / static Tile CSR / `StaticHaloExchange` kernel breakdowns**, 12 verified findings & errata, and `chi-rs` Rust acceleration details.

> [!NOTE]
> 本分支为 [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) 的中英双语精读解析与可选 Rust CPU 加速分支：完整保留上游全部代码、配置、安装与用法，新增双语公式讲解（逐条核对论文、`chi` 与上游 `nvalchemi-models` 源码并标注勘误）、署名 CC BY 4.0 论文原图，以及带自动回退与逐位一致验证的 [`chi-rs/`](chi-rs/) 扩展。
>
> **EN:** This fork extends [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) with a bilingual Chinese/English technical guide (every formula verified against `arXiv:2612.35451`, `chi`, and pinned `nvalchemi-models@chi-model`, with paper errata explicitly flagged), attributed CC BY 4.0 figures, and an optional bit-exact Rust CPU hotspot accelerator ([`chi-rs/`](chi-rs/)) with automatic Python/Numba fallback.

> [!WARNING]
> 上游提示 / Upstream notice: Early release for visibility. We are happy to work with the community to address any bugs or feature requests.

- **论文 / Paper**: [χ₀: Empirical Laws Guide Atomistic Modeling at Scale](https://arxiv.org/abs/2612.35451) (Qu et al., UC Berkeley ASK Lab & NVIDIA, Dec 2026)
- **项目主页 / Project page**: <https://ask-berkeley.github.io/chi>
- **上游模型代码与 CuTe 内核 / Model code & kernels**: [nvalchemi-models](https://github.com/NVIDIA/nvalchemi-models) (`nvalchemi_models.models.chi`; `uv.lock` 当前锁定 / currently pinned to [`EricZQu/nvalchemi-models@chi-model`](https://github.com/EricZQu/nvalchemi-models/tree/chi-model) `1a9cd4d`)
- **架构与内核精读文档 / Architecture & kernel deep dive**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

## 目录 / Table of Contents

- [1. 一览 χ₀ 框架 / Framework Overview](#1-一览-χ-框架--framework-overview)
- [2. 数学原理、守恒证明与内核核验 / Mathematics, Proofs & Kernels](#2-数学原理守恒证明与内核核验--mathematics-proofs--kernels)
- [3. 跨领域定量实验结果 / Cross-Domain Quantitative Results](#3-跨领域定量实验结果--cross-domain-quantitative-results)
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

- **无显式边特征**：直接在原子 token 上执行稠密注意力，通过可微包络从数据里为每一层自动学出 3–30 Å 的感受野。
- **速度–精度新帕累托前沿**：1.62B Teacher 在 OMol25 上以与 UMA 相当的速度取得约 **2× 更低**的能量 MAE；蒸馏出的 74M Small 学生在多项基准上比 UMA-1.2 **快近 10 倍且更准**。
- **高硬件利用率与十亿原子规模**：在 32× B300 上训练达 **35% MFU**（最高达 UMA 的 **50×**），并通过自定义 `bf16x6`/`bf16x3` CuTe 内核、21-bit 3D 希尔伯特重排、静态 Tile CSR 与多卡 `StaticHaloExchange` 完成 **10 亿原子水滴**动力学模拟。

### EN

χ₀ (Chi) is a **graph-free Transformer universal interatomic potential** that models molecules, electrolytes, catalytic solid–liquid interfaces, and bulk inorganic materials with a **single set of backbone weights**. Rather than hand-engineering fixed neighbor graphs, edge states, and specialized equivariant tensor products, χ₀ co-designs **difficulty-guided data sampling**, **IsoFLOP compute scaling**, **learned atomic locality**, and **Tensor-Core-native numerical kernels**:

- **No stored edge features:** Dense Transformer attention acts directly on atomic tokens, with differentiable cutoffs learning per-layer receptive fields spanning 3–30 Å from data.
- **New speed–accuracy Pareto frontier:** The 1.62B Teacher achieves **~2× lower** energy MAE than UMA on OMol25 at matched simulation speed, while the distilled 74M Small student runs **nearly 10× faster** than UMA-1.2 with higher accuracy across multiple benchmarks.
- **Hardware-native scale:** Sustains **35% MFU** on 32× NVIDIA B300 GPUs (up to **50×** UMA's MFU) and scales via custom `bf16x6`/`bf16x3` CuTe kernels, 21-bit 3D Hilbert sorting, static Tile CSR, and `StaticHaloExchange` to **1 billion atoms of liquid water**.

![Figure 1: chi0 framework overview and speed-accuracy Pareto frontier](docs/figures/fig01_overview.png)
*图 1 / Figure 1：χ₀ 整体框架（算力缩放定律、化学难度采样、无图可学习局域性架构）与 OMol25 / X23b / 液体密度 / 催化基准的速度–精度帕累托前沿。 / Overview of the χ₀ framework (compute scaling laws, difficulty-guided sampling, graph-free learned locality) and the resulting speed–accuracy Pareto frontier across OMol25, X23b, liquid densities, and catalysis. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 1, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

```mermaid
flowchart LR
    D["CommonChem (543M structs / 37B atoms)"] --> P["Niggli + SO(3) + Static FFD Pack [P=58, 350]"]
    P --> E["DispBasis Moments (6A and 30A) + Z / D_t / Q,S"]
    E --> T["20x Transformer (12 Short-Range List + 12 Long-Range Dense)"]
    T --> H["Multi-LoT SwiGLU Heads → fp64 E (+ CompiledForceVjp / Autograd F, S)"]
    H --> S["Distillation (L/M/S) + 1h LoRA (r2SCAN) + 1B-Atom DD"]
```

---

## 2. 数学原理、守恒证明与内核核验 / Mathematics, Proofs & Kernels

> 本节所有公式均已逐条核对 `arXiv:2612.35451`、`ASK-Berkeley/chi` 与上游 `nvalchemi_models.models.chi`（`chi-model` 分支）。完整导数证明、误差界与逐行代码索引见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。
>
> **EN:** Every equation below has been cross-checked against `arXiv:2612.35451`, `ASK-Berkeley/chi`, and upstream `nvalchemi_models.models.chi` (`chi-model`). See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for full derivations, proofs, and line-level provenance.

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
在第一层注意力之前，每个原子 $`i`$ 将局部邻域位移 $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$（$`d_{ijL} = \lVert \mathbf{r}_{ijL} \rVert_2`$）直接收缩为零阶密度矩 $`n_{im}`$ 和一阶向量矩 $`\mathbf{m}_{im} \in \mathbb{R}^3`$，**全程不存储边状态**（论文 Eq. 12–17，`disp_basis.py` & `_network.py`）。代码对 $`r_{\max} = 6\,\text{Å}`$ 与 $`30\,\text{Å}`$ 两组（每组 $`M = 128`$ 个等距高斯径向基，周期体系将 30 Å 组置零）分别收缩为 $`\mathbf{s}_i \in \mathbb{R}^{512}`$ 与 $`V_i \in \mathbb{R}^{512 \times 3}`$，拼接后经两层 SiLU MLP 得到 $`\mathbf{g}_i \in \mathbb{R}^d`$，再与元素查表 $`E_{Z_i}`$、数据集嵌入 $`D_t`$ 及全局电荷–自旋嵌入 $`\mathbf{c}`$ 融合（$`\mathrm{N}`$ 表示 RMSNorm，$`\sigma`$ 表示 SiLU）。

> **源码核验细节**：(1) `_geometry/lattice_geom.py:wrap_positions` 在进入几何计算前先在 **fp64** 下闭式折叠周期坐标（避免远距离原子在 fp32 相减产生高达 `1.7e-3 eV/Å` 的舍入漂移）；(2) `_fairchem_charge_spin.py` L67 将未标注自旋（`spin == 0`）替换为哨兵值 **`-100.0`** 以区分闭壳单重态；(3) 底层 `ChiModel._tensor_batch` 接受 `spin = 2S`（`0` = 单重态），高层 `ChiToolkitModel`/`ChiCalculator` 接受多重度 `2S + 1`（`1` = 单重态）。

#### EN
Before the first attention block, each atom $`i`$ contracts neighbor displacements $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$ ($`d_{ijL} = \lVert \mathbf{r}_{ijL} \rVert_2`$) directly into zeroth density moments $`n_{im}`$ and first vector moments $`\mathbf{m}_{im} \in \mathbb{R}^3`$ with **no edge tensors stored** (Paper Eqs. 12–17, `disp_basis.py` & `_network.py`). Across two cutoff groups ($`r_{\max} = 6\,\text{Å}`$ and $`30\,\text{Å}`$, $`M = 128`$ evenly spaced Gaussians each; 30 Å group zeroed on periodic inputs), moments contract into $`\mathbf{s}_i \in \mathbb{R}^{512}`$ and $`V_i \in \mathbb{R}^{512 \times 3}`$, pass through a 2-layer SiLU MLP to yield $`\mathbf{g}_i \in \mathbb{R}^d`$, and fuse with element lookup $`E_{Z_i}`$, dataset vector $`D_t`$, and global charge–spin embedding $`\mathbf{c}`$ ($`\mathrm{N}`$ = RMSNorm, $`\sigma`$ = SiLU).

> **Code details:** (1) `lattice_geom.py:wrap_positions` wraps periodic coordinates in **fp64** before fp32 geometry kernels (preventing `1.2e-4`–`1.7e-3 eV/Å` cancellation error); (2) `_fairchem_charge_spin.py` L67 maps unspecified spin (`spin == 0`) to sentinel **`-100.0`**; (3) low-level `ChiModel._tensor_batch` expects `spin = 2S` (`0` = singlet), whereas `ChiToolkitModel`/`ChiCalculator` expect spin multiplicity `2S + 1` (`1` = singlet).

---

### 2.2 可学习局域性注意力、$`C^2`$ 光滑性与单层数据流 / Learned-Locality Attention & $`C^2`$ Smoothness

```math
\varepsilon(x) = (1 - x^{\alpha})^{\beta}\;\mathbf{1}_{x \lt 1}, \qquad t(d; r_c, \delta) = 1 - (3u^2 - 2u^3), \qquad u = \operatorname{clip}\!\left(\frac{d - (r_c - \delta)}{\delta},\; 0,\; 1\right),\quad \delta = 0.5\,\text{Å}
```

```math
C_{ijL} = \sum_{\rho=1}^{4} \sum_{\alpha=1}^{16} u_i^{\rho\alpha} w_j^{\rho\alpha}\,\phi_\rho(d_{ijL})\,Y_\alpha\!\left(\frac{\mathbf{r}_{ijL}}{d_{ijL}}\right), \qquad \mathbf{d}_i = \sum_j a_{ij}\,\bar{\mathbf{p}}(\mathbf{r}_{ij})
```

```math
w_{ijL} = \exp\!\Big(m\big(1 - \varepsilon(d_{ijL}/r_c)\big) + t(d_{ijL})\operatorname{cap}_{9,1}(C_{ijL})\Big), \qquad b_{ij} = \max\!\left(\log \sum_{L:\,\varepsilon \gt 0} w_{ijL},\; m\right), \qquad m = -23
```

```math
z_{ij} = \begin{cases} t\!\left(\min_{L:\,\varepsilon \gt 0} d_{ijL}\right)\operatorname{cap}_{8,2}(x_{ij}) + b_{ij}, & \exists\, L:\, d_{ijL} \lt r_c \\ -10^4, & \text{otherwise} \end{cases}
```

```mermaid
flowchart LR
    H["h (d=2048)"] --> N1["Pre-RMSNorm → QKV (3072) + QK-RMSNorm"]
    N1 --> SR["12 Short-Range List Heads (≤6A): Gate C_ijL + b_ij + 19→24 Dir-Values"]
    N1 --> LR["12 Long-Range Dense Heads (≤30A, mol only): Taper + Envelope"]
    SR --> OP["o_proj (3072→2048) + dir_value_proj_weight → Post-RMSNorm + Res"]
    LR --> OP
    OP --> MLP["Pre-RMSNorm → SwiGLU (4d=8192) → Post-RMSNorm + Res"]
```

#### 中文
每层 Transformer 将 $`H`$ 个头（`head_dim = 128`）均分为**短程 list 头**（$`r_c \le 6\,\text{Å}`$，所有体系启用）和**长程 dense 头**（$`r_c \le 30\,\text{Å}`$，仅非周期分子启用）。源码（`cutoff.py`, `features.py`, `gate_clamp.py`, `_fairchem_envelope.py`）对 NVE 能量守恒与 GPU 性能的深层保证体现在四点：

- **为何 $`\alpha, \beta \in [3.0, 9.0]`$ 保证 $`C^2`$ 光滑**：对 $`\varepsilon(x) = (1 - x^\alpha)^\beta`$ 求二阶导可见因子 $`(1 - x^\alpha)^{\beta - 2}`$，因此 $`\beta \ge 3`$ 严格保证 $`\varepsilon(1^-) = \varepsilon'(1^-) = \varepsilon''(1^-) = 0`$——原子进出截断球时**不仅力连续，连 Hessian / 声子动力学矩阵也连续**（完整导数推导见 [`docs/ARCHITECTURE.md#6`](docs/ARCHITECTURE.md#6-第一性原理数学推导与数值误差证明--first-principles-proofs--error-analysis)）。
- **为何 $`m = -23`$ 无缝衔接 `-1e4` 硬掩码**：当 $`d_{ijL} \to r_c^-`$ 时 $`t'(r_c) = 0`$ 且 $`w_{ijL} \to e^{-23} \approx 1.03 \times 10^{-10}`$，越过截断球切换到硬掩码 `-1e4` 造成的权重跳变低于 fp32 精度三个数量级，从而支撑精确 $`\mathcal{O}(N)`$ 稀疏分块推理。
- **非对称 $`C^1`$ 软钳位与单侧零初始化**：内容打分 $`x_{ij} = \mathrm{N}(q_i)\cdot\mathrm{N}(k_j)/\sqrt{d_h}`$ 用**拐点 8、宽 2** 钳位 $`\operatorname{cap}_{8,2}`$，径向–角向门控 $`C_{ijL}`$（4 高斯壳 `[0.75, 2.25, 3.75, 5.25]` Å × 16 未归一化实立体谐波 = 64 基函数）用**拐点 9、宽 1** 钳位 $`\operatorname{cap}_{9,1}`$（拐点斜率均为 $`\operatorname{sech}^2(0) = 1`$），仅 $`W_u`$（`rad_q`）零初始化（`rad_k` 正态初始化以保证首步梯度非零）。
- **19→24 对齐方向值与包络热启**：19 维 1–3 阶单项式中 **10 个三次项乘 `1/36`**；内核按 `DIR_VALUE_PAD = 8` 补零至 **24 通道**（`lattice_geom.py` L75–78 注明此举专门避开 `C = 19` 触发 CUTLASS `align1` 与反向 MAGMA `sgemm` 回退），经零初始化 `dir_value_proj_weight` 加在 **`o_proj` 输出之后**。正式预训练 `commonchem.yaml` 从 100k 先导 `envelope_100k.json` 热启，守恒阶段以 `peak_lr: 1e-12` 冻结。

#### EN
Each layer splits its $`H`$ heads (`head_dim = 128`) equally into **short-range list heads** ($`r_c \le 6\,\text{Å}`$, all systems) and **long-range dense heads** ($`r_c \le 30\,\text{Å}`$, molecules only). Four key mechanisms in `cutoff.py`, `features.py`, `gate_clamp.py`, and `_fairchem_envelope.py` guarantee both NVE conservation and Tensor Core efficiency:

- **$C^2$ smoothness from $`\alpha, \beta \in [3.0, 9.0]`$:** Because $`\varepsilon''(x) \propto (1 - x^\alpha)^{\beta - 2}`$, $`\beta \ge 3`$ ensures $`\varepsilon(1^-) = \varepsilon'(1^-) = \varepsilon''(1^-) = 0`$—giving continuous forces **and** continuous Hessians / phonons at $`r_c`$ (full proof in [`docs/ARCHITECTURE.md#6`](docs/ARCHITECTURE.md#6-第一性原理数学推导与数值误差证明--first-principles-proofs--error-analysis)).
- **Seamless $`m = -23`$ to `-1e4` transition:** As $`d_{ijL} \to r_c^-`$, $`t'(r_c) = 0`$ and $`w_{ijL} \to e^{-23} \approx 1.03 \times 10^{-10}`$ (3 orders of magnitude below fp32 epsilon), enabling exact $`\mathcal{O}(N)`$ block-sparse attention with zero observable NVE jump.
- **Asymmetric $`C^1`$ soft clamps & one-sided zero-init:** Content score $`x_{ij}`$ uses **knee 8, width 2** ($`\operatorname{cap}_{8,2}`$), while gate $`C_{ijL}`$ (4 Gaussian shells `[0.75, 2.25, 3.75, 5.25]` Å × 16 unnormalized real solid harmonics = 64 basis functions) uses **knee 9, width 1** ($`\operatorname{cap}_{9,1}`$), both with $`\operatorname{sech}^2(0) = 1`$ slope continuity; only `rad_q` ($`W_u`$) is zero-initialized.
- **19→24 aligned directional values & envelope init:** The 10 cubic monomials in $`\mathbf{d}_i`$ are scaled by **`1/36`**; kernels zero-pad 19 channels to **24** (`DIR_VALUE_PAD = 8`) specifically to avoid `align1` CUTLASS and MAGMA `sgemm` backward fallback (`lattice_geom.py` L75–78), adding zero-initialized `dir_value_proj_weight` **after `o_proj`**. `commonchem.yaml` warm-starts from `envelope_100k.json` and freezes cutoffs in conservative FT via `peak_lr: 1e-12`.

![Figure 8: chi0 learned locality across layers](docs/figures/fig08_learned_locality.png)
*图 8 / Figure 8：χ₀ 各层自动学习到的截断半径分布（a，短程与长程头在不同层自发分化为 <4 Å 到 30 Å）及不同层在分子上的注意力连接强度可视化（b）。 / Layerwise learned cutoffs (a, diversifying from <4 Å to 30 Å across layers) and attention strength visualizations on a molecule (b). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 8, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

### 2.3 经验定律：化学难度采样与 IsoFLOP 算力缩放 / Empirical Laws: Difficulty Sampling & IsoFLOP Scaling

#### 中文
1. **化学难度采样定律（CommonChem，5.43 亿结构 / 370 亿原子）**：先在各子集等原子数配比下训 100k 步，对各子集误差曲线拟合幂律并预测达到“现有最优基线一半误差”所需步数（例如 OMol25 大多数分子子集约需 OMat24 晶体的 **10×** 步数），再结合轨迹冗余度折扣给出整数重复权重 $`w`$（Table 7）。结果将 ωB97M-V / PBE / RPBE 的原子占比从原始的 **20% / 31% / 49%** 调整为采样后的 **61% / 15% / 24%**。
2. **IsoFLOP 算力缩放定律与涌现物理性质**：在总算力 $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs（守恒微调因二阶反传为 $`12ND`$）上扫描 72M–3.3B 模型，验证损失沿 $`\log N`$ 呈抛物线，极小值外推到 $`\mathcal{O}(10^{22})`$ FLOPs 得出最优参数量约 **1.6B**（分子偏好 **1.5B**，周期体系偏好 **2.3B**——因无边主干需更宽隐状态分辨多周期像叠加且晶体数据冗余度更高），从而确定 **1.62B Teacher**。未被显式优化的旋转等变性与力场 Jacobian 反对称/对称比 $`\lVert J - J^\top \rVert_F / \lVert J + J^\top \rVert_F`$ 也随算力呈幂律改善。

#### EN
1. **Chemistry Difficulty Sampling (CommonChem: 543M structures, 37B atoms):** A 100k-step atom-balanced pilot run fits per-subset error power laws and extrapolates steps to reach half the best baseline's error (molecular OMol25 subsets require ~10× more steps than OMat24 crystals). Discounting high-redundancy relaxation trajectories gives integer weights $`w`$ (Table 7), shifting ωB97M-V / PBE / RPBE atom shares from **20% / 31% / 49%** raw to **61% / 15% / 24%** sampled.
2. **IsoFLOP Compute Scaling & Emergent Physics:** Sweeping 72M–3.3B models over $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs ($`12ND`$ for conservative double-backward) traces parabolic IsoFLOP curves extrapolating to **~1.6B** optimal parameters at $`\mathcal{O}(10^{22})`$ FLOPs (**1.5B** molecular vs **2.3B** periodic, reflecting wider edge-free hidden capacity needed for periodic images and crystal redundancy), setting the **1.62B Teacher**. Emergent rotational cosine similarity and force-Jacobian non-conservativeness $`\lVert J - J^\top \rVert_F / \lVert J + J^\top \rVert_F`$ likewise improve as power laws with compute.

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
\mathcal{L}_E = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{k} c_k^E \sum_{s \in \mathcal{B}_k} \frac{N_s}{\max(N_s^{\text{heavy}}, 1)} \lvert \tilde{E}_s - \tilde{E}_s^{\text{DFT}} \rvert, \qquad \mathbf{m}(\mathbf{s}) = \left(s_{xx},\, s_{yy},\, s_{zz},\, \sqrt{2}\,s_{yz},\, \sqrt{2}\,s_{xz},\, \sqrt{2}\,s_{xy}\right)^\top
```

```math
\mathcal{L}_{\text{distill}} = \mathcal{L}_{\text{sup}} + \lambda_{\text{phase}} \cdot \frac{\frac{1}{N_{\text{tot}} d_T} \sum_i \lVert W \mathbf{h}_i^S - \mathbf{h}_i^T \rVert_2^2}{\operatorname{sg}\!\left(\frac{1}{N_{\text{tot}} d_T} \sum_i \lVert \mathbf{h}_i^T - \bar{\mathbf{h}}^T \rVert_2^2\right) + 10^{-6}}
```

#### 中文
- **能量与重尾压缩（Eq. 5–10, 21，`stacked_loss.py`, `_heads/stacked.py`）**：每原子输出 $`\epsilon_i`$ 先硬钳位到 $`[-6, 6]`$，在 **fp64** 下按原子求和以保持尺寸广延性（输出头下投影带 μP 风格缩放 `head_down_mult = 0.1`），能量损失按 $`N_s / \max(N_s^{\text{heavy}}, 1)`$ 加权并除以全局样本数 $`\lvert \mathcal{B} \rvert`$（元素参考能在损失侧由 `BatchedTransform.normalize_targets` 实时扣除）。
- **力、Mandel 应力与 `CompiledForceVjp`**：直接预训练（`phase1.yaml`）对力做旋转等变 `arcsinh_norm`（在 $`\le 10^{-8}`$ 平滑回退线性）并对 Voigt-6 应力做逐分量 `arcsinh`；守恒微调（`grad.yaml`、`stacked_loss.py` L188–213）移除 `arcsinh`，直接惩罚物理单位（eV/Å）力误差，并将 Voigt-6 应力通过 `voigt6_to_mandel` 转为 **Mandel 坐标** $`\mathbf{m}(\mathbf{s})`$ 再取 L2 范数（严格等于旋转不变 Frobenius 范数 $`\lVert \mathbf{S} \rVert_F`$，论文未写此步）。在 Stage 2a 中，`_training/force_vjp.py:CompiledForceVjp` 用 `torch.func.vjp` 在 $`\mathbf{h}^{(20)}`$ 处切分链式法则，使守恒力的双重反向传播得以整图 `torch.compile`。
- **最终层特征蒸馏与联合蒸馏（Eq. 11，`distill.py`, `multi_student.py`）**：学生对齐冻结教师的最终 Post-RMSNorm 原子隐状态 $`\mathbf{h}_i^T`$（分母方差经 `detach()` 并加 `1e-6` 下界，训练后丢弃线性投影 $`W`$），Medium 与 Small 通过 `ToolkitMultiStudent` 共享单次教师前向与 CUDA-graph 池。**论文 vs 配置差异**：论文 App. C.4 声称两阶段均为 $`\lambda = 10`$，实际配置中 **Phase 1（直接蒸馏）为 `coef: 100`**，仅 **Phase 2（守恒蒸馏）为 `coef: 10`**。
- **实际三阶段训练**：除 Table 8 的 Stage 1（`commonchem.yaml`，2M 直接 bf16）与 Stage 2a（`commonchem_gradft.yaml`，1M 守恒 bf16）外，代码还包含 **Stage 2b（`commonchem_gradft_high_precision.yaml`）**：20,000 步高精度守恒精调（`six_term` + `bf16w`，显式关闭 `compiled_force_vjp: false` 以保 eager `bf16w` 数值，线性 LR `1e-6 -> 0`）。

#### EN
- **Extensive fp64 energy & heavy-atom weighting (Eqs. 5–10, 21):** Per-atom outputs $`\epsilon_i`$ are clamped to $`[-6, 6]`$, mapped via $`\sigma_d\sinh(\epsilon_i)+\mu_d`$, and summed in **fp64** (with `head_down_mult = 0.1` on down-proj; element refs subtracted loss-side via `BatchedTransform.normalize_targets`). Errors are weighted by $`N_s / \max(N_s^{\text{heavy}}, 1)`$ over global batch size $`\lvert \mathcal{B} \rvert`$.
- **Forces, Mandel stress & `CompiledForceVjp`:** Direct pre-training uses `arcsinh_norm` (`eps = 1e-8` fallback) on forces and component-wise `arcsinh` on Voigt-6 stress; conservative fine-tuning drops `arcsinh`, penalizes raw eV/Å force norms, and applies `voigt6_to_mandel` (`stacked_loss.py` L188–213) so $`\lVert \mathbf{m}(\mathbf{s}) \rVert_2 = \lVert \mathbf{S} \rVert_F`$ is strictly rotation-invariant (undocumented in paper). Stage 2a compiles conservative double-backward via `CompiledForceVjp` (`torch.func.vjp` cut at $`\mathbf{h}^{(20)}`$).
- **Distillation (Eq. 11) & actual 3-stage recipe:** Students align final post-RMSNorm $`\mathbf{h}_i^T`$ through a discarded linear adapter $`W`$ (`var.detach() + 1e-6`), with Medium + Small sharing one Teacher pass via `ToolkitMultiStudent`. *Config discrepancy:* Phase 1 YAML uses **$`\lambda = 100`$** (`coef: 100`) and only Phase 2 uses **$`\lambda = 10`$** (`coef: 10`; paper App. C.4 says 10 in both). Beyond Stage 1 (2M direct) and Stage 2a (1M conservative), configs include **Stage 2b** (`commonchem_gradft_high_precision.yaml`, 20k steps in `six_term` + `bf16w`, `compiled_force_vjp: false`, linear LR `1e-6 -> 0`).

---

### 2.5 硬件原生 `bf16x6` / `bf16x3` 内核误差界与十亿原子域分解 / `bf16x6` / `bf16x3` Kernels & Billion-Atom DD

```math
a_0 = \operatorname{bf16}_{\text{RNE}}(a), \qquad a_1 = \operatorname{bf16}_{\text{RNE}}(a - a_0), \qquad a_2 = \operatorname{bf16}_{\text{RNE}}(a - a_0 - a_1), \qquad a = a_0 + a_1 + a_2
```

```math
a \cdot b \approx \underbrace{(a_2 b_0 + a_1 b_1 + a_0 b_2)}_{O(2^{-16})} + \underbrace{(a_1 b_0 + a_0 b_1)}_{O(2^{-8})} + \underbrace{a_0 b_0}_{O(1)}, \qquad \lvert a_2 b_1 + a_1 b_2 + a_2 b_2 \rvert \le (2^{-23} + 2^{-32})\lvert a_0 b_0 \rvert \approx \epsilon_{\text{fp32}}\lvert a b \rvert
```

#### 中文
为在高速 bf16 Tensor Core 上恢复 fp32 级守恒力与 $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE 能量守恒，上游 `nvalchemi_models/_kernels/fastf32/bf16x6/` 将任意 fp32 激活 $`a`$ 经三次 RNE 残差取整无损拆分为 3 个 bf16 分量（$`8 + 8 + 8 = 24`$ 位精确覆尽 fp32 尾数）：
- **注意力 `bf16x6`（`bf16x6/mma.py` L29–82）**：保留 9 个乘积中最大的 **6 项**、丢弃最小的 **3 项**（$`a_2 b_1,\, a_1 b_2,\, a_2 b_2`$，其截断上界 $`\approx 1.19 \times 10^{-7}\lvert ab \rvert`$ 恰好等于 fp32 机器精度），并严格按 **从小到大**（$`O(2^{-16}) \to O(2^{-8}) \to O(1)`$）顺序累加防止 fp32 累加器吞噬低位。
- **线性层 `bf16x3`（`bf16w`）**：权重保留单 bf16（$`w_0`$），仅激活分 3 段，每次线性投影仅需 **3 次 bf16 Tensor Core GEMM**（输出头和嵌入读取保持 `six_term`）。
- **10 亿原子水滴的三级系统加速**：(1) **21-bit 3D 希尔伯特空间重排**（`spatial_sort.py` 实测比随机原子序快 **12.7×@20k**、**124×@200k**）；(2) 零 `nonzero` 静态 CUDA-graph **Tile CSR** 与 3D 空间哈希（`tiles/csr.py`）；(3) 128 对齐 **`StaticHaloExchange`**（`halo_exchange.py`，`STATIC_CAPACITY_MARGIN = 1.15`），在单机架 72× GB300 NVL72 上以 ~1,400 万原子/卡实现 10 亿原子动力学模拟。

> [!CAUTION]
> **确认论文勘误 / Confirmed Paper Erratum (Fig. 11d caption)**：论文图 11d 图注误写为 *"drop 6 of the 9 operations (keeping only high-high, and high-low computations)"*（写成丢 6 留 3）；实际正文 Sec. III.5（*"the six largest of the nine pairwise products"*）与真实 CuTe 内核源码 `bf16x6/mma.py` L29–82 均为 **保留 6 项、丢弃 3 项**。 / Paper Fig. 11d caption erroneously writes *"drop 6 of the 9 operations"*; Sec. III.5 and `bf16x6/mma.py` L29–82 confirm **keeping 6 and dropping 3**.

#### EN
To recover fp32-accurate conservative forces and $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE drift on bf16 Tensor Cores, `_kernels/fastf32/bf16x6/` splits each fp32 activation into 3 RNE bf16 limbs covering all 24 significand bits ($`a = a_0 + a_1 + a_2`$):
- **Attention (`bf16x6`, `bf16x6/mma.py` L29–82):** Keeps the **6 largest** of 9 products accumulated strictly **smallest-to-largest** ($`O(2^{-16}) \to O(2^{-8}) \to O(1)`$) to prevent accumulator swamping; the 3 dropped terms sum to $`\le (2^{-23} + 2^{-32})\lvert a_0 b_0 \rvert \approx \epsilon_{\text{fp32}}\lvert ab \rvert`$.
- **Decoder linear layers (`bf16x3` / `bf16w`):** Single-bf16 weights ($`w_0`$) × 3-limb activations (**3 Tensor Core GEMMs** per layer; heads and embedding readouts stay `six_term`).
- **Billion-atom water MD pipeline:** Combines **21-bit 3D Hilbert sorting** (`spatial_sort.py`: **12.7×** faster than random order at 20k atoms, **124×** at 200k), zero-`nonzero` CUDA-graph **Tile CSR** / 3D spatial hash (`tiles/csr.py`), and 128-aligned **`StaticHaloExchange`** (`halo_exchange.py`) to run **1B atoms** (~14M/GPU) on one 72-GPU GB300 NVL72 rack.

![Figure 11: Hardware MFU, MD throughput, and 3-limb bf16x6/bf16x3 Tensor Core decomposition](docs/figures/fig11_hardware_kernels.png)
*图 11 / Figure 11：(a) 训练/推理 MFU（最高达 UMA 的 50×）；(b) 水滴 MD 模拟速度（ns/day）与单卡显存上限（比 UMA / MACE-POLAR-L 多装 100× 以上原子）；(c)–(e) 3-limb fp32 拆分与 Tensor Core 乘加策略（注意 d 图注“drop 6”系印错，实为留 6 丢 3）。 / (a) Training/inference MFU (up to 50× UMA); (b) Water-droplet MD throughput (ns/day) and single-GPU memory limits (>100× more atoms than UMA/MACE-POLAR-L); (c)–(e) 3-limb fp32 decomposition and Tensor Core MMA strategy (erratum: Fig. 11d caption says "drop 6", actual kernel keeps 6 and drops 3). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 11, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 5: Billion-atom water simulation on GB300 NVL72](docs/figures/fig05_billion_water.png)
*图 5 / Figure 5：利用精确局域稀疏注意力与多 GPU 空间域分解，在单机架 72× NVIDIA GB300 NVL72（约 1,400 万原子/卡）上模拟 10 亿原子水滴（~267 nm），径向分布函数 $`g_{\text{OO}}(r)`$ 与实验吻合。 / One-billion-atom liquid water droplet (~267 nm) simulated on one 72-GPU GB300 NVL72 rack (~14M atoms/GPU) via exact local sparse attention and domain decomposition, with $`g_{\text{OO}}(r)`$ matching experiment. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 5, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

## 3. 跨领域定量实验结果 / Cross-Domain Quantitative Results

### 3.1 分子、液体与分子晶体 / Molecules, Liquids & Molecular Crystals

#### 核心定量对比（论文 Table 1 & Table 2） / Key Quantitative Highlights (Tables 1 & 2)

| 模型 / Model | OMol25 平均排名<br>Avg. Rank ↓ | IE/EA<br>[meV] ↓ | Spin gap<br>[meV] ↓ | Dist. scaling<br>[meV] ↓ | Lig. pocket<br>[meV] ↓ | X23b OMol+D4rev $`E_{\text{latt}}`$ <br>[kcal/mol] ↓ | X23b OMC $`V`$ <br>[%] ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **χ₀ T (1.62B)** | **1.7** | **103** | **138** | 13.4 | **15.9** | 0.98 | 4.00 |
| **χ₀ L (399M)** | 3.7 | 116 | 156 | 17.4 | 22.4 | **0.95** | 4.08 |
| **χ₀ M (153M)** | 5.7 | 147 | 192 | 21.8 | 40.5 | 0.99 | 4.33 |
| **χ₀ S (74M)** | 8.1 | 182 | 242 | 29.1 | 82.3 | 1.02 | 4.46 |
| UMA-M-1.1 | 5.3 | 136 | 335 | 138 | 76.8 | — | 5.12 |
| UMA-S-1.2 / 1.2.1 | 6.3 | 177 | 247 | 32.2 | 66.6 | 1.05 | **2.05** |
| MACE-POLAR-1-L *(mol-only)* | 9.6 | 319 | 447 | 17.9 | 164 | — | — |

#### 中文
- **OMol25 榜单（Table 1）**：χ₀ T 以平均排名 **1.7** 登顶，在带电体系（IE/EA 103 meV）、高自旋能隙（138 meV）、长程距离标度（13.4 meV）与配体–口袋作用（15.9 meV）上优势尤为显著；作者复算 DFT 证实弛豫任务 >70% 表面误差来自找到了比参考 DFT 能量更低的局部极小值。
- **95 项耦合簇 / QMC / 实验基准**：整体误差低于 UMA 与专攻分子且显式建模极化/电荷自旋的 MACE-POLAR-L。
- **1 ns NPT 液体与电解质密度（Fig. 3）**：尽管 OMol25 训练数据不含应力标签，通过晶胞应变求导得到的守恒应力在 62 种有机液体和 16 种电解质上均与实验高度吻合；74M χ₀ S 以 10× 于 UMA-1.2 的速度达到最低平均误差，D4 替换 VV10 色散后可显著消除系统密度偏差。
- **X23b 分子晶体（Fig. 4, Table 2）**：OMC 头（有应力监督）晶胞体积误差更低（4.00%–4.46%），OMol+D4rev 头晶格能 MAE 低至 **0.95–1.02 kcal/mol**。

#### EN
- **OMol25 Leaderboard (Table 1):** χ₀ T tops the leaderboard (**1.7** average rank), excelling on IE/EA (103 meV), spin gaps (138 meV), long-range distance scaling (13.4 meV), and ligand–pocket interactions (15.9 meV). Re-running DFT shows >70% of apparent relaxation errors occur because χ₀ locates deeper local minima than the reference.
- **95 Coupled-Cluster / QMC / Experimental Benchmarks:** Beats UMA and molecule-only MACE-POLAR-L (which explicitly models polarization, charge, and spin) on average across coupled-cluster and experimental evaluations.
- **1 ns NPT Liquid & Electrolyte Densities (Fig. 3):** Accurately predicts 1 ns NPT densities across 62 organic liquids and 16 electrolytes via strain-differentiated stress despite zero molecular stress labels during training; 74M χ₀ S achieves the lowest average error while running 10× faster than UMA-1.2, and replacing VV10 with D4 dispersion reduces systematic density bias.
- **X23b Molecular Crystals (Fig. 4, Table 2):** The stress-supervised OMC head achieves lower relaxed cell-volume error (4.00%–4.46%), while the OMol+D4rev head reaches **0.95–1.02 kcal/mol** lattice-energy MAE.

![Figure 2: OMol25 leaderboard and coupled-cluster evaluations](docs/figures/fig02_omol_ccsd.png)
*图 2 / Figure 2：OMol25 榜单（高自旋、带电、长程相互作用）及代表性耦合簇 / 实验分子评估对比。 / OMol25 leaderboard performance (high spin, charge, long-range interactions) and representative coupled-cluster & experimental benchmarks. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 2, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 3: Organic liquid and electrolyte densities from 1 ns NPT MD](docs/figures/fig03_liquid_density.png)
*图 3 / Figure 3：1 ns NPT（298 K, 1 atm）预测的有机液体（a: ωB97M-V；b: D4 修正降低系统偏差）与电解质（c）密度对比实验值。 / Organic liquid (a: ωB97M-V; b: D4-corrected reducing bias) and electrolyte (c) densities from 1 ns NPT MD (298 K, 1 atm) compared to experiment. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 4: X23b molecular crystal lattice energies and cell volumes](docs/figures/fig04_omc_x23b.png)
*图 4 / Figure 4：X23b 分子晶体晶格能与弛豫体积相对实验值的误差对比（OMC 头 vs OMol 头）。 / X23b molecular crystal lattice-energy and relaxed cell-volume errors against experiment (OMC vs OMol heads). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 4, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

### 3.2 催化、固液界面与体相材料 / Catalysis, Interfaces & Bulk Materials

#### 核心定量对比（论文 Table 3 & Table 4） / Key Quantitative Highlights (Tables 3 & 4)

| 模型 / Model | OC25 溶剂吸附<br>Solvent [meV] ↓ | OC25 伪溶剂化能<br>Pseudo-solv. [meV] ↓ | 24 NEB 反应能垒<br>Barrier [meV] ↓ | MatCalc r2SCAN $`E_f`$ <br>[meV/at.] ↓ | MatCalc r2SCAN $`E_{\text{ads}}`$ <br>[eV] ↓ | MatCalc Expt. $`\Delta H_f`$ <br>[meV/at.] ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **χ₀ T (1.62B)** | **51** | **51** | **34.1** | 26.2 | **0.0780** | 62.0 |
| **χ₀ L (399M)** | 63 | 59 | 45.1 | **22.4** | 0.107 | 61.1 |
| **χ₀ M (153M)** | 87 | 70 | 43.2 | 26.2 | 0.108 | **60.4** |
| **χ₀ S (74M)** | 106 | 89 | 66.7 | 29.3 | 0.113 | 62.8 |
| UMA-S-1.2.1 (FT r2SCAN) | 56 | 104 | 57.6 | 105 | 0.350 | 86.2 |
| MACE-MatPES-r2SCAN | — | — | — | 47.9 | 0.350 | 67.0 |

#### 中文
- **催化（OC25，Fig. 6 & Fig. 12, Table 3）**：伪溶剂化能 MAE **51 meV**（UMA-S-1.2.1 为 104 meV，误差减半）；24 个显式水相表面断键 CI-NEB 反应能垒 MAE **34.1 meV** vs UMA-S-1.2.1 **57.6 meV**（降低 **40.7%**，$`p = 0.0065`$）；100 ps 固液界面 NVT 准确复现 AIMD 轴向水密度分层，8 ns Cu(100) 界面元动力学复现 Cs 阳离子促进 CO 二聚化的自由能垒降低。
- **体相材料（MatCalc，Fig. 7, Table 4）**：仅用 **1 小时（5k 步）秩-16 LoRA + 新输出头**适配 r2SCAN（完全保留通用基座权重，无需像 UMA 那样全参数微调），在 MatCalc r2SCAN 平均误差中排名第一（全家族 T/L/M/S 形成能 MAE **22.4–29.3 meV/atom**，vs UMA-S-1.2.1 FT 的 105 meV/atom）；同时诚实指出所有模型在实验材料性质上仍受限于数据多样性。

#### EN
- **Catalysis (OC25, Figs. 6 & 12, Table 3):** Cuts pseudo-solvation MAE in half (**51 meV** vs 104 meV for UMA-S-1.2.1) and reduces 24 solvated surface CI-NEB reaction barrier MAE by **40.7%** (**34.1 meV** vs 57.6 meV, $`p = 0.0065`$), while reproducing AIMD interfacial water layering (100 ps NVT) and Cs-promoted CO dimerization free-energy profiles on Cu(100) (8 ns metadynamics).
- **Bulk Materials (MatCalc, Fig. 7, Table 4):** Adapts to r2SCAN in **under 1 hour (5k steps)** via rank-16 LoRA + a new output head without touching base weights, achieving the lowest average r2SCAN error on MatCalc (**22.4–29.3 meV/atom** formation energy MAE across χ₀ T/L/M/S vs 105 meV/atom for UMA-S-1.2.1 FT), while honestly noting data-limited errors vs experiment across all models.

![Figure 6: Catalysis pseudo-solvation energies and NEB reaction barriers](docs/figures/fig06_catalysis.png)
*图 6 / Figure 6：OC25 伪溶剂化能误差（a）与 24 个显式水相表面断键 NEB 反应能垒预测（b，χ₀ MAE 34.1 meV vs UMA-S-1.2.1 57.6 meV）。 / OC25 pseudo-solvation energy errors (a) and 24 solvated surface bond-cleavage NEB activation barriers (b, χ₀ MAE 34.1 meV vs UMA-S-1.2.1 57.6 meV). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 6, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 12: Solid-liquid interface NVT water profiles and Cu(100) CO dimerization metadynamics](docs/figures/fig12_catalysis_md.png)
*图 12 / Figure 12：(a) 固液界面 100 ps NVT 氧/氢轴向摩尔密度分布对比 AIMD；(b) 溶剂化 Cu(100) 上 CO 二聚化自由能曲线（0 或 2 个 Cs 阳离子）。 / (a) Axial O/H molar density profiles from 100 ps NVT MD at metal–water interfaces vs AIMD; (b) Free-energy profiles for CO dimerization on solvated Cu(100) with 0 or 2 Cs cations. 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 12, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

![Figure 7: MatCalc r2SCAN and experimental bulk materials evaluations](docs/figures/fig07_materials_matcalc.png)
*图 7 / Figure 7：MatCalc r2SCAN 与实验体相材料基准评估（χ₀ 仅经 1 小时 5k 步 LoRA 适配 r2SCAN）。 / MatCalc r2SCAN and experimental bulk materials benchmarks (χ₀ adapted to r2SCAN via 1-hour 5k-step LoRA without altering base weights). 来源 / Source: Qu et al. (2026), [arXiv:2612.35451](https://arxiv.org/abs/2612.35451), Fig. 7, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

---

## 4. 精读勘误与论文↔代码差异 / Errata & Paper-vs-Code Discrepancies

下表汇总我们对照 `arXiv:2612.35451`、`ASK-Berkeley/chi` 与 `nvalchemi-models@chi-model` 核实的关键发现（完整 12 项含行号证据见 [`docs/ARCHITECTURE.md#8`](docs/ARCHITECTURE.md#8-精读发现与勘误12-项源码实证--careful-read-findings--errata)）：

**EN:** Key verified discrepancies and paper errata found by reading the paper alongside both repositories (full 12-item audit with exact line numbers in [`docs/ARCHITECTURE.md#8`](docs/ARCHITECTURE.md#8-精读发现与勘误12-项源码实证--careful-read-findings--errata)):

| 发现 / Finding | 论文说法 / Paper | 代码与配置实情 / Actual Code & Configs |
| :--- | :--- | :--- |
| **Fig. 11d 图注印错**<br>Paper Erratum | 写为 *"drop 6 of the 9 operations"*（丢 6 留 3）<br>Caption says *"drop 6 of the 9"* | Sec. III.5 正文与 `bf16x6/mma.py` 均为 **保留 6 项、丢弃 3 项**<br>Sec. III.5 & `bf16x6/mma.py` confirm **keep 6, drop 3** |
| **蒸馏权重 $`\lambda`$**<br>Distillation $`\lambda`$ | App. C.4 称两阶段均为 $`\lambda = 10`$ <br>App. C.4 states $`\lambda = 10`$ in both phases | YAML 配置中 **Phase 1（直接蒸馏）为 `coef: 100`**，仅 Phase 2 为 `coef: 10`<br>Phase 1 configs use `coef: 100`; only Phase 2 uses `coef: 10` |
| **隐藏第三训练阶段**<br>3rd Training Stage | Table 8 仅列 2M 直接 + 1M 守恒<br>Table 8 lists only 2M direct + 1M conservative | 配置多出 **Stage 2b** (`commonchem_gradft_high_precision.yaml`)：20k 步 `six_term`+`bf16w` 精调（`compiled_force_vjp: false`）<br>Adds 20k-step Stage 2b in `six_term` + `bf16w` (eager autograd) |
| **Mandel 应力损失**<br>Mandel Stress Loss | App. C.3 仅称 Voigt-6 欧氏范数<br>App. C.3 describes Voigt-6 Euclidean norm | 守恒阶段通过 `voigt6_to_mandel`（非对角乘 $`\sqrt{2}`$）实现**严格旋转不变 Frobenius 范数**<br>Conservative stage applies `voigt6_to_mandel` for exact rotation-invariant $`\lVert \mathbf{S} \rVert_F`$ |
| **19→24 对齐与余量包 58**<br>24-Ch Pad & Pack 58 | 未提及补零；App. C.2 写 1,856 序列<br>Unmentioned pad; App. C.2 cites 1,856 seqs | `DIR_VALUE_PAD = 8` 补零至 24 避开 MAGMA `sgemm` 回退；`runconfig.py` 自动 `+1` 留余量包得 `58 × 32 = 1,856`<br>Pads 19→24 to avoid MAGMA `sgemm`; `runconfig.py` adds 1 headroom pack (`58 × 32 = 1,856`) |
| **包络热启、QK-Norm WD**<br>Envelope & QK-Norm WD | 称 5 Å 初始化、仅权重矩阵有 0.01 WD<br>Says 5 Å init and 0.01 WD on weights only | `commonchem.yaml` 载入 `envelope_100k.json` 热启、`peak_lr: 1e-12` 冻结；`wd_policy` 对 **QK-RMSNorm 同样做 0.01 WD**<br>Warm-starts from `envelope_100k.json`, freezes at `1e-12`; `wd_policy` also decays QK-RMSNorm scales |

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
> 1.62B Teacher 稳态训练以 GPU 稠密 Transformer 计算为主导（~300 ms/step），DataLoader 异步重叠了大部分 CPU 预处理，因此 `chi-rs` **不会**让 GPU 满载训练的端到端吞吐翻倍；它真正优化的是宿主机 DataLoader CPU 压力、`canonical_cell: true` 与高速小模型（Small/Medium）的喂料尾延迟，以及 epoch 索引冷启动时 ~1.1 s+ 的 Numba/LLVM JIT 停顿，且完全不改动任何模型数值计算。
>
> **EN:** Steady-state 1.62B Teacher training (~300 ms/step on 32× B300) is GPU-bound with asynchronous DataLoader overlap, so `chi-rs` will not double GPU-bound step/s. Its practical gains are lower host CPU load, reduced collation/Niggli tail latency (especially for `canonical_cell: true` periodic runs and fast distilled Small/Medium students), and eliminating >1.1 s cold Numba/LLVM JIT stalls—without altering a single floating-point model kernel.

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
