# χ₀ (Chi) 架构与内核深度解析 / Architecture & Kernel Deep Dive

> [← 返回主页 / Back to README](../README.md) · 论文 / Paper: [arXiv:2612.35451](https://arxiv.org/abs/2612.35451) (CC BY 4.0) · 上游训练仓库 / Training Repo: [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) · 上游模型与内核 / Model & Kernels: [`nvalchemi-models`](https://github.com/EricZQu/nvalchemi-models/tree/chi-model) (`chi-model`, `uv.lock` pinned `1a9cd4d`)

本文档面向希望彻底理解 χ₀ 第一性原理数学推导、双仓库代码实现、CuTe 数值内核、双重反向传播编译、多卡域分解以及 CPU 热点 Rust 加速的开发者与研究者。每节均采用**先中文、后英文**结构。

**EN:** This document provides a graduate- and systems-level deep dive into χ₀'s first-principles mathematics, two-repository implementation (`ASK-Berkeley/chi` + `nvalchemi_models.models.chi`), CuTe `bf16x6`/`bf16x3` kernels, `CompiledForceVjp` double-backward compilation, billion-atom domain decomposition, paper-vs-code discrepancies, and `chi-rs` Rust CPU hotspot acceleration. Every section is presented in Chinese first, followed by English.

## 目录 / Table of Contents

- [1. 一页读懂论文 / One-Page Paper Summary](#1-一页读懂论文--one-page-paper-summary)
- [2. 论文 ↔ 代码对照 / Paper ↔ Code Cross-Reference](#2-论文--代码对照--paper--code-cross-reference)
- [3. 目录结构 / Repository Structure](#3-目录结构--repository-structure)
- [4. 一次迭代从头走到尾 / One Iteration End-to-End](#4-一次迭代从头走到尾--one-iteration-end-to-end)
- [5. 论文写的损失 vs 代码实际优化的损失 / Paper Loss vs Actual Code Loss](#5-论文写的损失-vs-代码实际优化的损失--paper-loss-vs-actual-code-loss)
- [6. 第一性原理数学推导与数值误差证明 / First-Principles Proofs & Error Analysis](#6-第一性原理数学推导与数值误差证明--first-principles-proofs--error-analysis)
- [7. 逐个组件与系统内核深度拆解 / Deep Component & Systems Kernel Breakdown](#7-逐个组件与系统内核深度拆解--deep-component--systems-kernel-breakdown)
- [8. 精读发现与勘误（12 项源码实证） / Careful-Read Findings & Errata](#8-精读发现与勘误12-项源码实证--careful-read-findings--errata)
- [9. 性能剖析与 Rust 加速 (`chi-rs`) / Profiling & Rust Acceleration](#9-性能剖析与-rust-加速-chi-rs--profiling--rust-acceleration)

---

## 1. 一页读懂论文 / One-Page Paper Summary

### 中文

**核心问题**：传统机器学习原子间势（MLIP，如 NequIP、MACE、Equiformer、eSEN、UMA）依赖手工设计的邻域截断图、显式边特征和严格群等变张量积。这导致两个瓶颈：(1) 面对新化学体系或长程静电/自旋任务时往往需要重写架构；(2) 稀疏图 gather–scatter 与不规则邻居索引在现代 GPU Tensor Core 上算力利用率极低。

**χ₀ 的四大支柱**：

1. **无图（Graph-Free）+ 从数据中学习局域性**：主干是标准稠密 Transformer，**不存储显式边特征，也不预设固定邻居图**。每一层的注意力头平分为短程组（$`r_c \le 6\,\text{Å}`$，含径向–角向门控与 19 维方向矩值向量，适用于所有体系）和长程组（$`r_c \le 30\,\text{Å}`$，仅作用于非周期分子），通过可微的多项式包络 $`\varepsilon(d/r_c) = (1 - (d/r_c)^\alpha)^\beta`$ 让梯度反向传播到 $`(r_c, \alpha, \beta)`$，自动为不同层学出不同的感受野。
2. **用经验定律（Empirical Laws）指导数据与算力分配**：
   - **化学难度采样定律**：先在各子集等原子数配比下跑 100k 步，对每个子集的误差曲线拟合幂律并外推达到目标精度（现有最佳模型误差的一半）所需的步数，据此构建 **CommonChem**（5.43 亿结构、370 亿原子；ωB97M-V / PBE / RPBE 原始原子占比 20% / 31% / 49%，经难度加权后采样占比调整为 **61% / 15% / 24%**）。
   - **IsoFLOP 算力缩放定律**：在 $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs 上扫描 72M–3.3B 模型，抛物线极小值外推到 $`\mathcal{O}(10^{22})`$ FLOPs 预算得出最优点约 **1.6B**（分子偏好 1.5B，周期体系偏好 2.3B），从而确定 **1.62B Teacher** 规模；同时验证未显式写入损失的物理性质（旋转等变性余弦相似度、直接预测力场的守恒性）也随算力呈幂律提升。
3. **特征蒸馏与最快 1 小时轻量迁移**：从 1.62B Teacher 蒸馏出 Large（399M）、Medium（153M）、Small（74M）三个学生，在监督损失之外主要通过对齐最终层原子隐状态大幅拓展速度–精度帕累托前沿；并支持最快 1 小时（如 MatPES r2SCAN 为 5k 步；MAD-1.6 与无色散 ωB97M 为 100k 步）冻结主干 + 秩-16 LoRA / 独立输出头接入新泛函（r2SCAN、PBE+U、无色散 ωB97M）。
4. **硬件原生数值内核与十亿原子模拟**：全部计算以静态打包的稠密矩阵乘为主，训练在 32 张 NVIDIA B300 上达到 **35% MFU**（最高达 UMA 的 **50 倍**）；为在 bf16 Tensor Core 上恢复 fp32 级梯度力精度并实现 $`\sim 10^{-6}\text{ eV/atom/ps}`$ 的 NVE 能量守恒，设计了 3 分量 bf16 分解（线性层 `bf16x3`、注意力 `bf16x6`）的 CuTe 内核；配合 21-bit 3D 希尔伯特重排、静态 Tile CSR 与多卡 `StaticHaloExchange` 在单机架 72× GB300 NVL72 上完成 **10 亿原子液态水**模拟。

**核心成绩单（2026-12-16）**：
- **OMol25 榜单**：χ₀ T 平均排名 **1.7**（UMA-M-1.1 为 5.3，UMA-S-1.2 为 6.3），在同等模拟速度下能量 MAE 约为 UMA 的一半；χ₀ S 快近 10 倍且多任务更准。
- **催化与固液界面（OC25）**：伪溶剂化能误差相对 UMA 减半（51 vs 104 meV）；24 个显式水相表面断键 NEB 反应能垒 MAE **34.1 meV** vs UMA-S-1.2.1 **57.6 meV**（降低 40.7%，$`p = 0.0065`$）。
- **实验验证**：62 种有机液体与 16 种电解质 1 ns NPT 密度、X23b 分子晶体晶格能（OMol+D4rev 达 **0.95–1.02 kcal/mol**）与 MatCalc r2SCAN 材料基准均领先；论文同时坦诚指出：体相无机材料受限于数据多样性，所有模型离实验值仍有较大差距，且 Matbench Discovery 与 OMol25 弛豫榜单已接近参考 DFT 噪声上限。

### EN

**Problem:** Traditional machine-learned interatomic potentials (MLIPs—NequIP, MACE, Equiformer, eSEN, UMA) encode physics via hand-crafted neighbor graphs, explicit edge representations, and equivariant tensor products. This creates two bottlenecks: (1) adapting to new chemistries or long-range/spin/charge physics often requires architectural redesign, and (2) irregular sparse gather–scatter neighbor ops severely underutilize dense GPU Tensor Cores.

**Four Pillars of χ₀:**

1. **Graph-Free Architecture with Learned Locality:** The backbone is a dense Transformer with **no stored edge features and no fixed neighbor graph**. Each layer splits its attention heads evenly into short-range heads ($`r_c \le 6\,\text{Å}`$, with a radial–angular gate and 19-monomial directional values, active on all systems) and long-range heads ($`r_c \le 30\,\text{Å}`$, molecules only). Differentiable polynomial cutoffs $`\varepsilon(d/r_c) = (1 - (d/r_c)^\alpha)^\beta`$ propagate gradients into $`(r_c, \alpha, \beta)`$, letting each layer learn its own spatial receptive field from data.
2. **Empirical Laws for Data & Compute Allocation:**
   - *Chemistry Difficulty Sampling:* A 100k-step atom-balanced pilot run fits per-subset error power laws and extrapolates steps-to-target (half the error of the best baseline). This guides **CommonChem** (543M structures, 37B atoms): raw atom shares of 20% / 31% / 49% for ωB97M-V / PBE / RPBE become **61% / 15% / 24%** sampled atom shares.
   - *IsoFLOP Compute Scaling:* Sweeping 72M–3.3B models across $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs yields parabolic IsoFLOP curves whose minima extrapolate to **~1.6B** optimal parameters at $`\mathcal{O}(10^{22})`$ FLOPs (1.5B for molecules, 2.3B for periodic systems), setting the **1.62B Teacher**. Emergent rotational equivariance and force conservativeness also improve smoothly with scale despite not being directly optimized.
3. **Embedding Distillation & Lightweight Adaptation:** Distilling the 1.62B Teacher into Large (399M), Medium (153M), and Small (74M) students primarily by aligning final-layer atomic embeddings alongside supervised labels shifts the speed–accuracy Pareto frontier dramatically. Adding new levels of theory (r2SCAN via rank-16 LoRA, PBE+U, dispersion-free ωB97M) takes as little as 1 hour (5k steps for MatPES r2SCAN; 100k steps for MAD-1.6 / dispersion-free ωB97M) without touching base weights.
4. **Hardware-Native Kernels & Billion-Atom Scale:** Static-shape dense packing sustains **35% MFU** on 32 NVIDIA B300 GPUs (up to **50×** UMA's MFU). Custom CuTe kernels split fp32 activations into 3 bf16 limbs (`bf16x3` for linear layers, `bf16x6` for attention) to achieve fp32-grade conservative forces and $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE energy drift on bf16 Tensor Cores. Combined with 21-bit 3D Hilbert sorting, static Tile CSR, and `StaticHaloExchange`, domain decomposition scales χ₀ to **1 billion atoms of water** on a single 72-GPU GB300 NVL72 rack.

**Headline Results (as of 2026-12-16):**
- **OMol25 leaderboard:** χ₀ T achieves **1.7** average rank (vs 5.3 for UMA-M-1.1 and 6.3 for UMA-S-1.2), halving energy MAE at equal speed; χ₀ S runs ~10× faster than UMA-1.2 while staying more accurate across benchmarks.
- **Catalysis (OC25):** Halves pseudo-solvation error vs UMA (51 vs 104 meV); cuts 24 solvated surface bond-cleavage NEB barrier MAE from **57.6 meV** (UMA-S-1.2.1) to **34.1 meV** (−40.7%, $`p = 0.0065`$).
- **Experimental benchmarks:** Strong agreement on 62 organic liquid densities, 16 electrolyte densities, X23b molecular crystal lattice energies (0.95–1.02 kcal/mol with OMol+D4rev), and MatCalc r2SCAN. The paper also emphasizes that bulk inorganic materials remain data-limited and relaxation benchmarks (Matbench Discovery and OMol25) are nearing reference-DFT noise floors.

---

## 2. 论文 ↔ 代码对照 / Paper ↔ Code Cross-Reference

### 中文

理解 χ₀ 代码的**第一关键点**：官方实现拆分在**两个仓库**中：
- **`ASK-Berkeley/chi`**（本仓库）：负责 Zarr 数据流、Niggli 约化、难度加权混合、分布式原子预算采样与静态打包、三阶段训练配方与损失函数、蒸馏/微调/导出脚本、以及推理封装（Toolkit / ASE / 色散加回）。
- **`EricZQu/nvalchemi-models`（`chi-model` 分支）**（`uv.lock` 锁定在 `1a9cd4d`，本文核验至 `7bc8e92`）：负责**全部核心模型数学与 GPU 内核**（`nvalchemi_models.models.chi` 与 `nvalchemi_models._kernels.fastf32`），包括几何矩嵌入、可学习包络注意力、方向值、堆叠多头输出、`CompiledForceVjp`、`bf16x6`/`bf16x3` CuTe 内核、希尔伯特重排与多 GPU 域分解。

### EN

The **first key insight** when reading χ₀'s code is its **two-repository split**:
- **`ASK-Berkeley/chi`** (this repo): Zarr readers, Niggli reduction, CommonChem mixture & sampling, distributed atom-budget index & static packing, 3-stage training configs & losses, distillation/finetuning/export scripts, and inference wrappers (`ChiPotential`, `ChiToolkitModel`, `ChiCalculator`).
- **`EricZQu/nvalchemi-models` (`chi-model` branch)** (pinned at `1a9cd4d` in `uv.lock`; verified at `7bc8e92`): **all core model math and GPU kernels** (`nvalchemi_models.models.chi` and `nvalchemi_models._kernels.fastf32`), including displacement-moment embeddings, learned-cutoff attention, directional values, stacked heads, `CompiledForceVjp`, `bf16x6`/`bf16x3` CuTe kernels, Hilbert spatial sorting, and multi-GPU domain decomposition.

| 论文位置 / Paper Ref | 数学对象或机制 / Concept | `chi` 仓库位置 / `ASK-Berkeley/chi` | 上游 `nvalchemi-models` 位置 / `nvalchemi_models` |
| :--- | :--- | :--- | :--- |
| Sec. III.1, Eq. (1)–(4), App. B.2 | 注意力得分、多项式包络 $`\varepsilon(x)`$、平滑截断 $`t(d)`$、软钳位<br>Attention logits, polynomial envelope, cubic taper, soft clamps | `configs/chi/model/1.5B_list_gated.yaml`, `configs/chi/envelope_init/envelope_100k.json` | `models/chi/_layers/attention/cutoff.py`, `features.py`, `gate_clamp.py`, `list_attention.py` |
| App. B.1, Eq. (12)–(16) | 几何零阶/一阶矩嵌入（$`M=128`$, 6 Å & 30 Å）与元素嵌入<br>Zeroth/first displacement moments & element embedding | `configs/chi/model/1.5B_list_gated.yaml` | `models/chi/_geometry/disp_basis.py`, `moments.py`, `preprocess.py`, `models/chi/_network.py` (`ChiEmbedding`) |
| App. B.1, Eq. (17) | 全局电荷 $`Q`$ 与自旋 $`S`$ 嵌入（缺省自旋映射 `-100.0`）<br>Global charge & spin embedding (`0 -> -100.0` sentinel) | `src/chi/inference/potential.py`, `toolkit.py`, `ase_calculator.py` | `models/chi/_layers/_fairchem_charge_spin.py` (`charge_spin_embedding`), `models/chi/model.py` |
| App. B.2, Eq. (18)–(20) | Pre/Post RMSNorm、QK-RMSNorm、SwiGLU、19→24 对齐方向矩值 $`\mathbf{d}_i`$ <br>Pre/Post RMSNorm, QK-RMSNorm, SwiGLU, 19→24 directional values | `configs/chi/model/1.5B_list_gated.yaml` | `models/chi/_network.py` (`ChiDecoderLayer`), `_layers/attention/features.py` (`dir_value_features`), `_geometry/lattice_geom.py` (`DIR_VALUE_PAD`) |
| Sec. III.2, Eq. (5)–(10), App. B.3, C.3 | `arcsinh` 压缩、fp64 求和、重原子加权 Eq. (21)、Mandel 应力、对称应变叶<br>Compression, fp64 sum, heavy-atom weight, Mandel stress, strain leaf | `src/chi/trainers/toolkit/stacked_loss.py`, `losses.py`, `configs/chi/supervision/*.yaml`, `data/stats/commonchemfull_f50_nod3.yaml` | `models/chi/_heads/stacked.py` (`BatchedHeadStack`, `extensive_energy_sum`, `magnitude_asinh_compress`), `_geometry/_fairchem_cell_displacement.py` |
| Sec. III.2, Table 7, App. C.1 | CommonChem 难度混合 $`w`$、$`f_{\max}`$ 过滤、SO(3) 旋转、Niggli 与 fp64 折叠<br>Difficulty weights, `fmax` filter, SO(3) rotation, Niggli & fp64 wrapping | `configs/chi/data/mixture/{phase1,gradft}.yaml`, `src/chi/data/{multi_dataset,transforms,reader_common,packing,index_kernels,batch_sampler}.py` | `models/chi/_geometry/lattice_geom.py` (`wrap_shift`, `wrap_positions`), `_geometry/preprocess.py` (`lattice_pair_images`) |
| Sec. III.4, Eq. (11), App. C.4 | 最终层特征蒸馏（投影 $`W`$ + 归一化方差）与多学生联合蒸馏<br>Final-layer embedding distillation & multi-student joint training | `src/chi/distill/{distill,multi_student}.py`, `configs/chi/commonchem_distill_*.yaml` | `models/chi/_network.py` (`out["node_reps"]`), `models/chi/_training/build.py` (`node_representations`) |
| Sec. III.5, Fig. 11c–e | 3-limb fp32 拆分、`bf16x6` 注意力 / `bf16x3` (`bf16w`) 线性层 CuTe 内核<br>3-limb fp32 split, `bf16x6` attention & `bf16x3` linear CuTe kernels | `docs/precision.md`, `configs/chi/commonchem_gradft_high_precision.yaml` | `_kernels/fastf32/bf16x6/{decomposition,mma}.py`, `models/chi/_backends/cute/{attention/list_attention,gemm/six_term}.py` |
| Sec. III.5, Fig. 5 | 21-bit 希尔伯特重排、静态 Tile CSR、多卡 `StaticHaloExchange`（10 亿原子）<br>Hilbert sort, static Tile CSR, multi-GPU `StaticHaloExchange` (1B atoms) | `examples/dd.py` | `models/chi/_backends/cute/spatial_sort.py`, `_geometry/tiles/csr.py`, `_backends/cute/domain_decomposition/halo_exchange.py` |
| App. C.2, C.5, Table 8 | 三阶段训练、EMA、设备端尖峰跳过、QK-norm WD、`CompiledForceVjp`、LoRA<br>3-stage training, EMA, device spike skipper, QK-norm WD, VJP compile, LoRA | `configs/chi/commonchem*.yaml`, `src/chi/trainers/shared/{wd_policy,ema,features,envelope_init}.py`, `src/chi/finetune/*.py` | `models/chi/_layers/lora.py`, `_training/force_vjp.py` (`CompiledForceVjp`) |

---

## 3. 目录结构 / Repository Structure

### 中文 / EN

```text
chi/                                         # 本仓库 / This fork (ASK-Berkeley/chi)
├── README.md                                # 中英双语深度讲解主页 / Bilingual explainer README
├── docs/
│   ├── ARCHITECTURE.md                      # 本文档 / This architecture & kernel deep dive
│   ├── figures/                             # 12 张 CC BY 4.0 论文原图 / 12 CC BY 4.0 paper figures
│   └── {checkpoints,development,examples,mcore,precision,training}.md
├── chi-rs/                                  # [新增/NEW] Rust CPU 热点加速扩展 / Rust CPU hotspot extension (_chi_rs)
│   ├── Cargo.toml                           # PyO3 0.24 + numpy 0.24 + rayon 1.10
│   ├── pyproject.toml                       # Maturin 构建配置 / Maturin build config
│   ├── bench.py                             # 可复现 A/B CPU 基准脚本 / Reproducible A/B CPU benchmark
│   └── src/
│       ├── lib.rs                           # PyO3 绑定入口 / PyO3 bindings entry
│       ├── niggli.rs                        # Krivy-Gruber Niggli 约化 / Niggli reduction (single + Rayon batch)
│       ├── packing.rs                       # 逐位一致 FFD 装箱与稠密布局 / Bit-exact FFD & pack layout
│       └── index_kernels.rs                 # 逐位一致 SplitMix64 8192 桶洗牌与贪心偏移 / SplitMix64 shuffle & greedy offsets
├── configs/chi/
│   ├── model/1.5B_list_gated.yaml           # 1.62B Teacher 架构超参 / Teacher architecture config
│   ├── commonchem.yaml                      # Stage 1: 直接力预训练 / Direct pre-training (bf16)
│   ├── commonchem_gradft.yaml               # Stage 2a: 守恒梯度力微调 / Conservative fine-tuning (bf16)
│   ├── commonchem_gradft_high_precision.yaml# Stage 2b: 20k 步高精度精调 / 20k-step high-precision FT (six_term + bf16w)
│   ├── commonchem_distill_{base,large,large_grad,small_mid,small_mid_grad}.yaml
│   ├── commonchem_water_distill.yaml        # 水体系离线教师标签蒸馏 / Offline stored-teacher-label water distillation
│   ├── data/{catalog,element_refs,embedding_groups,mixture,stats}/
│   ├── envelope_init/envelope_100k.json     # 100k 步先导实验包络热启 / Envelope warm-start from 100k pilot
│   ├── supervision/commonchemfull_efs_{phase1,grad}.yaml
│   └── training/{default,gradft}.yaml       # 学习率、包络调度、EMA、尖峰跳过 / LR, envelope schedule, EMA, spike skip
├── src/chi/
│   ├── _rust.py                             # [新增/NEW] _chi_rs 桥接层 / Bridge with CHI_RS=0 & auto-fallback
│   ├── config/                              # runconfig (fixed_num_packs = per_rank // per_pack + 1), head_kinds, precision
│   ├── data/                                # ZarrReader, reader_common, multi_dataset, transforms (SO(3)),
│   │                                        # index_kernels, batch_sampler, packing
│   ├── distill/                             # distill.py (embedding distill), multi_student.py (ToolkitMultiStudent)
│   ├── finetune/                            # finetune.py, init.py, new_slot.py (LoRA / new LoT head)
│   ├── export/                              # safetensors export, release_slot cut, serving_metadata
│   ├── inference/                           # ChiPotential, ChiToolkitModel, ChiCalculator, dispersion/
│   └── trainers/
│       ├── shared/                          # wd_policy, ema, features (GradientSpikeSkipper, DeviceGradSpikeSkipper)
│       ├── toolkit/                         # ALCHEMI Toolkit trainer (main, model, stacked_loss, step_graph)
│       └── mcore/                           # Megatron-Core distributed trainer
├── examples/                                # relax.py, md_nve.py, dd.py (multi-GPU domain decomposition)
├── scripts/                                 # export_checkpoint.py, cut_release_slot.py, tools/check_license_header.py
├── tests/
│   ├── test_chi_rs.py                       # [新增/NEW] 56 项 Rust 逐位一致/边界/回退测试 / 56 Rust parity tests
│   └── ...                                  # 上游测试套件与许可检查 / Upstream test suite + license header check
└── .github/workflows/ci.yml                 # [新增/NEW] Cargo + Maturin + Pytest + SPDX CI

# 外部锁定模型包 / External Pinned Model Package (EricZQu/nvalchemi-models @ chi-model)
nvalchemi_models/
├── _kernels/fastf32/bf16x6/                 # split_fp32 / split_fp32_pair (3-limb RNE) & 6-term Tensor Core MMA
└── models/chi/
    ├── _network.py                          # ChiForAtomisticsBase, ChiBackbone, ChiEmbedding, ChiDecoderLayer
    ├── _geometry/                           # disp_basis.py, lattice_geom.py, _fairchem_cell_displacement.py,
    │                                        # preprocess.py, moments.py, tiles/{boxes,csr,spatial_hash}.py
    ├── _layers/                             # _fairchem_charge_spin.py, lora.py, rmsnorm.py
    │   └── attention/                       # cutoff.py, features.py, gate_clamp.py, list_attention.py
    ├── _heads/stacked.py                    # BatchedHeadStack, extensive_energy_sum, magnitude_asinh_compress
    ├── _backends/cute/                      # spatial_sort.py, list_attention, six_term GEMM,
    │                                        # domain_decomposition/{halo_exchange,partition,step}.py
    └── _training/force_vjp.py               # CompiledForceVjp (double-backward chain-rule cut)
```

---

## 4. 一次迭代从头走到尾 / One Iteration End-to-End

### 数据流全景图 / Full Step Pipeline

```mermaid
flowchart TD
    A["Zarr Store (CommonChem 543M structures)"] --> B["ZarrReader + Niggli canonicalize_cell (chi-rs)"]
    B --> C["MultiToolkitDataset (integer repeat w) + Random SO(3) Rotation"]
    C --> D["index_kernels / ToolkitBatchSampler (SplitMix64 + Greedy Budget, chi-rs)"]
    D --> E["pack_batch (fmax + nonfinite drop → FFD → Dense [P=58, 350], chi-rs)"]
    E --> F["data_preprocess (fp64 wrap_shift + strain leaf + lattice_pair_images)"]
    F --> G["DispBasisEmbedding (6A and 30A moments) + ChiEmbedding (Z, D_t, Q, S)"]
    G --> H["20x ChiDecoderLayer (12 Short-Range List + 12 Long-Range Dense + SwiGLU)"]
    H --> I["BatchedHeadStack (clamp[-6,6] → sigma*sinh + mu → fp64 sum)"]
    I --> J1["Stage 1: Direct E/F/S Heads"]
    I --> J2["Stage 2a: CompiledForceVjp / Stage 2b: Eager Autograd F, S"]
    J1 --> K["GroupLoss / BatchedLoss (+ distill_hidden_loss if student)"]
    J2 --> K
    K --> L["AdamW (wd_policy: 2D + QK-norm) → Grad Clip 1.0 → DeviceGradSpikeSkipper → EMA 0.999"]
```

### 中文：以 1.62B Teacher 单个训练步为例（逐张量形状追踪）

以 `commonchem_gradft.yaml` 为例（32× B300 GPU，每张卡每个微批次 `max_atoms_per_rank = 19,950`，打包上限 `max_atoms_per_pack = 350`；虽然配置文件第 64 行注释写了 `# 57 packs of 350 atoms per rank`，但 `runconfig.py` L130–131 在运行期按 `19950 // 350 + 1 = 58` 自动额外留 1 个余量包，因此实际固定形状为 `fixed_num_packs = 58`，全局每步有效原子约 $`32 \times 19{,}950 \approx 638{,}400`$）：

1. **磁盘读取与晶胞规范化**（`src/chi/data/zarr_reader.py`, `reader_common.py`）：
   - 直接从分片 Zarr 读取原子坐标 `positions [n, 3]`、原子序数 `atomic_numbers [n]`、`cell [1, 3, 3]`、`pbc [1, 3]`、`charge`、`spin`、`energy`、`forces`、`stress`、`fixed`。
   - **fp64 能量偷渡**：因为上游 toolkit 会把浮点列强转为 fp32，总能量（可达数万 eV）在读取时被 bitcast 塞进 `int64` 的 `energy_bits`，到 `packing.py:_physical_energy` 再 `view(torch.float64)` 无损还原。
   - 当 `canonical_cell: true` 且 `pbc.all()` 时，调用 `niggli_reduce_cell`（Krivy–Gruber 1976 算法）将任意剪切/置换的晶胞约化为右手 Niggli 规范晶胞，防止模型把同一晶格的不同基矢误当成不同输入（分子和 slab 不动，非周期轴填充 300 Å 虚拟晶胞）。
2. **难度重采样与 SO(3) 增强**（`multi_dataset.py`, `transforms.py`）：
   - `MultiToolkitDataset` 按 Table 7 的整数权重 $`w`$ 虚拟重复各子集（零内存拷贝的虚拟索引映射），随后对每个样本施加均匀随机 $`R \in \mathrm{SO}(3)`$ 旋转，同步变换位置、晶胞、力与 3×3 应力张量。
3. **分布式原子预算采样**（`index_kernels.py`, `batch_sampler.py`）：
   - 预计算阶段用 **8192 桶 SplitMix64 并行洗牌**（`payload` 随桶顺序写出避免 70 亿级随机访存）+ 两遍贪心原子预算切分，输出紧凑 CSR `(flat_index, offsets)` 并 `mmap` 到 `/dev/shm` 供本节点全部 rank 共享；小规模或回退路径走 `ToolkitBatchSampler._prepare_batches`。
4. **静态形状 FFD 打包**（`packing.py:pack_batch`）：
   - 先剔除含 `NaN`/`Inf` 或超过 `fmax_filter`（OMat24: 50 eV/Å，OMC25/ODAC25: 20 eV/Å）的样本；
   - 再对保留样本执行 **首次适应递减**（First-Fit Decreasing, FFD）装箱到固定形状 `[P=58, M=350]` 的稠密张量 `ChiBatch`（同时生成 `sample_id`、`atom_mask`、`packed_to_flat_index`、`flat_to_packed_index` 及按泛函路由的 `targets`）。静态形状确保每步算子图完全一致，可整图捕获 CUDA Graph。
5. **周期几何预处理与应变叶挂载**（`_geometry/lattice_geom.py`, `_fairchem_cell_displacement.py`, `preprocess.py`）：
   - `wrap_shift` 用闭式伴随矩阵逆在 **fp64** 下将周期原子折叠进基本晶胞（避免 fp32 远距离相减漂移，且无 LAPACK 同步）；
   - 若回归应力，为每个样本创建对称零应变叶张量 `displacement (S, 3, 3)` 并将位置与晶胞写成应变函数；
   - `lattice_pair_images` 为短程截断 $`r_{\max} = 6\,\text{Å}`$ 枚举全部周期像位移 $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$，并将列表宽度对齐至 64 的倍数以控制 Dynamo 静态编译特化数量。
6. **输入嵌入**（`_geometry/disp_basis.py`, `_network.py:ChiEmbedding`）：
   - 计算 6 Å 与 30 Å 两组 0 阶/1 阶位移矩（$`M=128`$ 径向基），经两层 MLP 得到几何向量 $`\mathbf{g}_i \in \mathbb{R}^{2048}`$；
   - 与元素查表 $`E_{Z_i}`$ 拼接投影并归一化后，加上数据集嵌入 $`D_t`$ 和全局电荷–自旋嵌入 $`\mathbf{c}`$，输出 $`\mathbf{h}^{(0)} \in \mathbb{R}^{58 \times 350 \times 2048}`$。
7. **20 层 Transformer 主干**（`_network.py:ChiDecoderLayer`）：
   - 每层 24 个头（每头 `head_dim = 128`，**注意力总宽 3072 > 隐层宽度 2048**）：前 12 头为短程 list 头（$`r_c \le 6\,\text{Å}`$，带径向–角向门控 $`C_{ijL}`$ 与 19→24 对齐方向矩值 $`\mathbf{d}_i`$），后 12 头为长程 dense 头（$`r_c \le 30\,\text{Å}`$，仅非周期分子生效）；
   - Pre-RMSNorm + Post-RMSNorm 包裹注意力与 `4d = 8192` 的 SwiGLU MLP；末端再做一次全局 RMSNorm，输出最终原子表征 $`\mathbf{h}^{(20)}`$（即 `out["node_reps"]`，蒸馏时学生对齐的正是这个张量）。
8. **堆叠多头与守恒力反传**（`_heads/stacked.py`, `_training/force_vjp.py`）：
   - 按 `dataset_id` 将原子路由至对应的泛函头（ωB97M-V / PBE / RPBE 等，隐层宽度 `2d = 4096`），下投影乘以 μP 风格缩放 `head_down_mult = 0.1`；
   - 每原子输出 $`\epsilon_i`$ 经硬钳位 $`[-6, 6]`$ 变换为 $`\sigma_d \sinh(\epsilon_i) + \mu_d`$ 后在 **fp64** 中按样本累加为扣除参考能后的物理能量 $`E_s`$（训练损失侧由 `BatchedTransform.normalize_targets` 实时扣除目标中的元素参考能，推理时再加回）；
   - Stage 1 直接头同时回归 $`(E, \mathbf{F}, \mathbf{S})`$；Stage 2a 通过 `CompiledForceVjp`（`model.routes.compiled_force_vjp: true`）用 `torch.func.vjp` 在 $`\mathbf{h}^{(20)}`$ 处切分链式法则求守恒力 $`\mathbf{F}_i = -\partial E / \partial \mathbf{r}_i`$ 与应力 $`\mathbf{S} = \frac{1}{V} \partial E / \partial \epsilon`$；而 Stage 2b（`commonchem_gradft_high_precision.yaml` L37–39）显式关闭 `compiled_force_vjp: false`，使用 eager autograd 以精确复现 `bf16w` 数值行为。
9. **损失、优化与零同步尖峰保护**（`stacked_loss.py`, `wd_policy.py`, `features.py`, `ema.py`）：
   - 计算能量、力、应力加权损失（详见第 5 节）；
   - `AdamW` 对 2D 权重矩阵**及 QK-RMSNorm 增益**施加 `0.01` 权重衰减；包络参数 $`(r_c, \alpha, \beta)`$ 使用独立 LR 调度（Stage 1 峰值 `1e-3`，Stage 2a 设为 `1e-12` 冻结）；
   - 全局梯度范数裁剪 `1.0`；`DeviceGradSpikeSkipper` 在 GPU 设备端直接维护梯度范数与损失环形缓冲并输出 `(1,)` 标志位门控 `FusedAdam`（零 host 同步）；最后以衰减率 `0.999` 更新 EMA 权重。

### EN: Tracing One 1.62B Teacher Step Tensor-by-Tensor

Using `commonchem_gradft.yaml` (32× B300 GPUs, `max_atoms_per_rank = 19,950`, `max_atoms_per_pack = 350`; while L64's comment says `# 57 packs`, `runconfig.py` L130–131 adds one headroom pack so `fixed_num_packs = 19950 // 350 + 1 = 58`, global batch $`\approx 638{,}400`$ atoms):

1. **Disk Read & Cell Canonicalization (`zarr_reader.py`, `reader_common.py`)**: Reads sharded Zarr fields (`positions [n, 3]`, `atomic_numbers [n]`, `cell [1, 3, 3]`, `pbc [1, 3]`, `charge`, `spin`, targets, `fixed`). Because the toolkit casts float columns to fp32, total energies are smuggled as bitcast `int64` `energy_bits` and restored via `view(torch.float64)` in `packing.py:_physical_energy`. When `canonical_cell: true` and `pbc.all()`, Krivy–Gruber (1976) `niggli_reduce_cell` maps sheared/permuted crystal cells to a right-handed Niggli basis (molecules/slabs untouched; non-periodic axes padded to 300 Å).
2. **Difficulty Mixture & SO(3) Rotation (`multi_dataset.py`, `transforms.py`)**: Virtual integer repetition $`w`$ (zero-copy index mapping) followed by a uniform random $`R \in \mathrm{SO}(3)`$ applied jointly to positions, cells, forces, and 3×3 stresses.
3. **Distributed Atom-Budget Sampling (`index_kernels.py`, `batch_sampler.py`)**: 8192-bucket SplitMix64 parallel shuffle (carrying `natoms` sequentially to avoid multi-billion random gathers) + two-pass greedy CSR packing, `mmap`'d into `/dev/shm` once per node (or inline via `ToolkitBatchSampler._prepare_batches`).
4. **Static-Shape FFD Packing (`packing.py:pack_batch`)**: Drops non-finite and `fmax_filter`-exceeding frames (OMat24: 50 eV/Å; OMC25/ODAC25: 20 eV/Å), runs First-Fit Decreasing bin-packing into dense `[P=58, M=350]` `ChiBatch` tensors (`sample_id`, `atom_mask`, `packed_to_flat_index`, `flat_to_packed_index`, routed `targets`), enabling static CUDA Graph capture.
5. **Periodic Geometry Prep & Strain Leaf (`lattice_geom.py`, `_fairchem_cell_displacement.py`, `preprocess.py`)**: `wrap_shift` wraps periodic atoms in **fp64** using closed-form cofactor inversion (no host sync); when regressing stress, per-sample symmetric zero-strain leaves `displacement (S, 3, 3)` are attached to `pos` and `cell`; `lattice_pair_images` enumerates all images inside 6 Å (rounded up to multiples of 64 for static Dynamo compilation).
6. **Input Embedding (`_geometry/disp_basis.py`, `_network.py:ChiEmbedding`)**: Computes 6 Å and 30 Å zeroth/first neighbor-density moments ($`M=128`$ Gaussians), projects through a 2-layer MLP into $`\mathbf{g}_i \in \mathbb{R}^{2048}`$, fuses with element table $`E_{Z_i}`$, and adds dataset embedding $`D_t`$ plus global charge–spin embedding $`\mathbf{c}`$ to form $`\mathbf{h}^{(0)} \in \mathbb{R}^{58 \times 350 \times 2048}`$.
7. **20× Transformer Layers (`_network.py:ChiDecoderLayer`)**: 24 heads × `head_dim = 128` (**attention width 3072 > hidden size 2048**): 12 short-range list heads ($`r_c \le 6\,\text{Å}`$, with radial–angular gate $`C_{ijL}`$ and 19→24 aligned directional values $`\mathbf{d}_i`$) and 12 long-range dense heads ($`r_c \le 30\,\text{Å}`$, molecules only), wrapped with Pre/Post RMSNorm and a `4d = 8192` SwiGLU MLP, followed by a final RMSNorm producing $`\mathbf{h}^{(20)}`$ (`out["node_reps"]`, the exact distillation target).
8. **Stacked Output Heads & Conservative Gradients (`_heads/stacked.py`, `_training/force_vjp.py`)**: Per-functional SwiGLU head (`2d = 4096`, `head_down_mult = 0.1`), clamping per-atom $`\epsilon_i \in [-6, 6]`$, applying $`\sigma_d \sinh(\epsilon_i) + \mu_d`$, and summing in **fp64** (element refs are subtracted loss-side via `BatchedTransform.normalize_targets` and added back at inference). Stage 1 regresses direct E/F/S; Stage 2a computes conservative $`\mathbf{F} = -\nabla_{\mathbf{r}} E`$ and stress $`\mathbf{S} = \frac{1}{V} \nabla_{\epsilon} E`$ via `CompiledForceVjp` (`compiled_force_vjp: true`), whereas Stage 2b disables it (`compiled_force_vjp: false`, eager autograd) to preserve `bf16w` numerics.
9. **Loss, Optimizer, Device Spike Skip & EMA (`stacked_loss.py`, `wd_policy.py`, `features.py`, `ema.py`)**: Weighted E/F/S loss (Section 5), `AdamW` with weight decay `0.01` on 2D weights **and QK-norm scales**, separate envelope LR schedule (`1e-3` in Stage 1, `1e-12` frozen in Stage 2a), grad clip `1.0`, zero-sync `DeviceGradSpikeSkipper` gating TE `FusedAdam`, and `0.999` EMA.

---

## 5. 论文写的损失 vs 代码实际优化的损失 / Paper Loss vs Actual Code Loss

### 中文

精读 `src/chi/trainers/toolkit/stacked_loss.py`、`src/chi/distill/distill.py`、`configs/chi/supervision/*.yaml` 与 `nvalchemi_models/models/chi/_heads/stacked.py` 后，我们逐项对比论文公式与代码实际优化目标，发现多处**论文未展开或与正文不一致的关键细节**：

### EN

Auditing `stacked_loss.py`, `distill.py`, `configs/chi/supervision/*.yaml`, and `_heads/stacked.py` side-by-side against Paper Eqs. (5)–(11), (21), and Appendix C.3–C.4 reveals several **crucial details that are either omitted or differ from the paper text**:

| 损失项 / Term | 论文写法 / Paper Formula | 代码实际优化 / Actual Code Optimization | 差异影响 / Impact |
| :--- | :--- | :--- | :--- |
| **能量预测**<br>Energy pred. | Eq. (5): $`E = \sum_{i=1}^N [e_d^{\text{ref}}(z_i) + \mu_d + \sigma_d \sinh(\epsilon_i)]`$；App. C.3 注记钳位 $`[-6, 6]`$ 与 fp64 累加<br>Eq. (5) + App. C.3 `[-6, 6]` clamp & fp64 sum | `_heads/stacked.py`: 先 $`\epsilon_i' = \operatorname{clamp}(\epsilon_i, -6, 6)`$ 再 fp64 求和；输出头下投影带缩放 `head_down_mult = 0.1`（$`s = 0.1 \times 4096 / I`$）；元素参考能在损失侧由 `BatchedTransform.normalize_targets` 实时扣除<br>Adds `head_down_mult = 0.1` ($`0.1 \times 4096 / I`$) on down-proj; subtracts element refs loss-side | 防止 $`\sinh(\epsilon_i)`$ 溢出（$`\sinh(6) \approx 201.7`$），μP 风格缩放稳定不同宽度模型<br>Prevents early `sinh` overflow and stabilizes scaling across widths |
| **能量损失**<br>Energy loss | Eq. (8) 简写平均 $`\lvert \tilde{E}_s - \tilde{E}_s^{\text{DFT}} \rvert`$；App. C.3 Eq. (21) 补充重原子比权重 $`\frac{N_s}{\max(N_s^{\text{heavy}}, 1)}`$ <br>Eq. (8) simplified; Eq. (21) adds heavy-atom ratio | `stacked_loss.py` (`arcsinh_atom` + `natoms_heavy`): $`\tilde{E}_{\text{norm}} = N_s \operatorname{arcsinh}\!\left(\frac{E/N_s - \bar{e}_d^{\text{ref}} - \mu_d}{\sigma_d}\right)`$，误差除以 $`\max(N_s^{\text{heavy}}, 1)`$，跨槽按全局批样本数 $`\lvert \mathcal{B} \rvert`$ 归一并乘以槽权重 $`c_k`$ <br>Algebraically identical weighting; normalized by global batch size $`\lvert \mathcal{B} \rvert`$ with per-slot weight $`c_k`$ | **与 Eq. (21) 代数等价**，且共享批分母使各泛函梯度占比正比于其批内样本比例<br>Exact match to Eq. (21); shared denominator weights gradients by batch share |
| **力损失**<br>Force loss | Eq. (7),(9) & App. C.3: 直接预训练用旋转等变范数压缩 $`T(\mathbf{f}_i) = \frac{\mathbf{f}_i}{\lVert \mathbf{f}_i \rVert_2}\operatorname{arcsinh}\!\left(\frac{\lVert \mathbf{f}_i \rVert_2}{\sigma_d^F}\right)`$（注：Eq. 7 印作 $`\sigma_d`$，App. C.3 澄清为独立力尺度 $`\sigma_d^F`$）；守恒微调去掉 `arcsinh`<br>Eq. (7) prints $`\sigma_d`$ (App. C.3 clarifies $`\sigma_d^F`$); conservative drops `arcsinh` | `supervision/commonchemfull_efs_phase1.yaml` + `_heads/stacked.py` L1071–1081 (`magnitude_asinh_compress`): 当 $`\lVert \mathbf{f}_i \rVert_2 \le 10^{-8}`$ 时平滑回退到线性 $`\mathbf{f}_i / \sigma_d^F`$，仅统计 `fixed == 0` 自由原子；`efs_grad.yaml` 直接物理单位 eV/Å 欧氏范数<br>Uses `eps = 1e-8` smooth linear fallback at zero force; free atoms (`fixed == 0`) only | **与论文一致**，`eps = 1e-8` 消除零力奇异点<br>Consistent with paper; `eps = 1e-8` prevents zero-force division |
| **应力损失**<br>Stress loss | Sec. III.2 & App. C.3: “对 6 个独立 Voigt 分量取欧氏范数（直接阶段先做 `arcsinh`，守恒阶段直接物理单位）”<br>Paper describes Voigt-6 Euclidean norm in both stages | **重大差异**：直接阶段（`phase1.yaml`）对 Voigt-6 逐分量 `arcsinh` 后取 L2 范数（不旋转不变）；守恒阶段（`stacked_loss.py` L188–213, L343）通过 `voigt6_to_mandel` 转成 **Mandel 6 维坐标** $`(xx, yy, zz, \sqrt{2}yz, \sqrt{2}xz, \sqrt{2}xy)`$ 再取 L2 范数，并除以全局 `batch_size` $`\lvert \mathcal{B} \rvert`$ <br>**Major diff:** Direct uses component-wise `arcsinh` Voigt-6; conservative uses `voigt6_to_mandel` (off-diagonals × $`\sqrt{2}`$) divided by global $`\lvert \mathcal{B} \rvert`$ | 守恒阶段应力损失严格等于**旋转不变 Frobenius 范数** $`\lVert \mathbf{S} \rVert_F`$，论文完全未提及<br>Conservative stress loss is exact rotation-invariant Frobenius norm (undocumented in paper) |
| **蒸馏特征损失**<br>Distillation loss | Eq. (11) & App. C.4: $`\lambda\,\frac{\sum_i \lVert W\mathbf{h}_i^S - \mathbf{h}_i^T \rVert_2^2}{\sum_i \lVert \mathbf{h}_i^T - \bar{\mathbf{h}}^T \rVert_2^2}`$，声称**两阶段均取 $`\lambda = 10`$** <br>Paper Sec. C.4 states $`\lambda = 10`$ in both phases | **重大数值差异**：`commonchem_distill_base.yaml` L167、`large.yaml` L26、`small_mid.yaml` **L25** 中 **Phase 1（直接蒸馏）实际为 `coef: 100`（$`\lambda = 100`$）**；仅 Phase 2（`*_grad.yaml`）为 `coef: 10`（$`\lambda = 10`$）。且 `distill.py` L437–441 对分母均值方差做 `detach()` 并加 `1e-6` 下界<br>**Major diff:** Phase 1 configs use `coef: 100`; only Phase 2 uses `coef: 10`; denominator variance is detached with `+ 1e-6` | 直接蒸馏特征权重高出 **10 倍**；`detach` + $`10^{-6}`$ 防止极小方差批梯度爆炸<br>10× stronger feature weight in Phase 1; detached floor prevents blow-up |
| **权重衰减范围**<br>Weight decay | App. C.2: “对权重矩阵施加 0.01 权重衰减”<br>Paper states 0.01 WD on weight matrices | `commonchem.yaml` (`wd_policy.py`): `norms: qk, embeddings: false, biases: false` — **同时对 QK-RMSNorm 的 1D 缩放向量做 0.01 权重衰减**<br>Also applies 0.01 WD to 1D QK-RMSNorm gain parameters | 约束 QK 增益漂移，避免注意力 logit 持续顶向软钳位饱和区<br>Prevents QK scale drift into the soft-clamp saturation regime |

#### 实际优化的完整数学形式 / Exact Implemented Formulas

**1. 能量损失（`stacked_loss.py`, `GroupLoss._energy`, `arcsinh_atom`） / Energy Loss:**

```math
\mathcal{L}_E = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{k} c_k^{E} \sum_{s \in \mathcal{B}_k} \frac{N_s}{\max(N_s^{\text{heavy}}, 1)} \left\lvert \operatorname{arcsinh}\!\left(\frac{E_s / N_s - \mu_{d(s)}}{\sigma_{d(s)}}\right) - \operatorname{arcsinh}\!\left(\frac{E_s^{\text{DFT}} / N_s - \bar{e}_{d(s)}^{\text{ref}} - \mu_{d(s)}}{\sigma_{d(s)}}\right) \right\rvert
```

其中 $`\lvert \mathcal{B} \rvert`$ 为当前微批全部真实样本数（`sample_mask.sum()`），$`c_k^{E}`$ 为各泛函槽权重（ωB97M-V: 2.0，PBE: 0.5，RPBE: 1.0），$`N_s^{\text{heavy}} = \#\{i \in s : Z_i \gt 1\}`$；头部预测的 $`E_s`$ 本身是扣除参考能后的物理能量，而目标 $`E_s^{\text{DFT}}`$ 的元素参考能 $`\bar{e}_{d(s)}^{\text{ref}}`$ 在损失侧由 `BatchedTransform.normalize_targets` 扣除。

**EN:** Here $`\lvert \mathcal{B} \rvert`$ is the global real sample count (`sample_mask.sum()`), $`c_k^{E}`$ is the per-slot weight (ωB97M-V: 2.0, PBE: 0.5, RPBE: 1.0), and $`N_s^{\text{heavy}} = \#\{i \in s : Z_i \gt 1\}`$. The head directly predicts ref-subtracted energy $`E_s`$, while $`\bar{e}_{d(s)}^{\text{ref}}`$ is subtracted from $`E_s^{\text{DFT}}`$ loss-side in `BatchedTransform.normalize_targets`.

**2. 守恒阶段旋转不变 Mandel 应力损失（`stacked_loss.py:voigt6_to_mandel`） / Conservative Rotation-Invariant Mandel Stress Loss:**

```math
\mathbf{m}(\mathbf{s}) = \left(s_{xx},\; s_{yy},\; s_{zz},\; \sqrt{2}\,s_{yz},\; \sqrt{2}\,s_{xz},\; \sqrt{2}\,s_{xy}\right)^\top, \qquad \lVert \mathbf{m}(\mathbf{s}) \rVert_2 = \lVert \mathbf{S} \rVert_F
```

```math
\mathcal{L}_S^{\text{cons}} = \frac{1}{\lvert \mathcal{B} \rvert} \sum_{k} c_k^{S} \sum_{s \in \mathcal{B}_k^{S}} \left\lVert \mathbf{m}(\mathbf{s}_s) - \mathbf{m}(\mathbf{s}_s^{\text{DFT}}) \right\rVert_2
```

分母同样是全局样本数 $`\lvert \mathcal{B} \rvert`$（包括无应力标签的分子样本），$`c_k^{S} = 0.01`$（MatPES r2SCAN 微调时为 `1.0`）。

**EN:** Again normalized by global batch size $`\lvert \mathcal{B} \rvert`$ (including non-periodic molecules without stress labels), with $`c_k^{S} = 0.01`$ (`1.0` for MatPES r2SCAN fine-tuning).

**3. 蒸馏隐状态对齐损失（`src/chi/distill/distill.py:distill_hidden_loss`） / Hidden-State Distillation Loss:**

```math
\mathcal{L}_{\text{distill}} = \mathcal{L}_{\text{sup}} + \lambda_{\text{phase}} \cdot \frac{\frac{1}{N_{\text{tot}} d_T} \sum_{i} \lVert W \mathbf{h}_i^S - \mathbf{h}_i^T \rVert_2^2}{\operatorname{sg}\!\left(\frac{1}{N_{\text{tot}} d_T} \sum_{i} \lVert \mathbf{h}_i^T - \bar{\mathbf{h}}^T \rVert_2^2\right) + 10^{-6}}, \qquad \lambda_{\text{phase}} = \begin{cases} 100 & \text{Phase 1 (direct)} \\ 10 & \text{Phase 2 (conservative)} \end{cases}
```

其中 $`\operatorname{sg}(\cdot)`$ 表示 stop-gradient（`detach()`），$`\mathbf{h}_i^T, \mathbf{h}_i^S`$ 均取自最终层 Post-RMSNorm 之后的输出（`out["node_reps"]`）。

**EN:** Here $`\operatorname{sg}(\cdot)`$ denotes stop-gradient (`detach()`), and both $`\mathbf{h}_i^T`$ and $`\mathbf{h}_i^S`$ are the final post-RMSNorm atomic representations (`out["node_reps"]`).

---

## 6. 第一性原理数学推导与数值误差证明 / First-Principles Proofs & Error Analysis

### 6.1 截断边界 $`C^2`$ 光滑性与 NVE 能量守恒证明 / $`C^2`$ Cutoff Smoothness & NVE Conservation Proof

```math
\varepsilon(x) = \begin{cases} (1 - x^{\alpha})^{\beta}, & 0 \le x \lt 1 \\ 0, & x \ge 1 \end{cases}, \qquad \varepsilon'(x) = -\alpha\beta\,x^{\alpha - 1}(1 - x^{\alpha})^{\beta - 1}
```

```math
\varepsilon''(x) = \alpha\beta\,x^{\alpha - 2}(1 - x^{\alpha})^{\beta - 2}\Big[(\alpha\beta - 1)x^{\alpha} - (\alpha - 1)\Big]
```

```math
t(d; r_c, \delta) = 1 - (3u^2 - 2u^3), \qquad u = \operatorname{clip}\!\left(\frac{d - (r_c - \delta)}{\delta},\; 0,\; 1\right), \qquad \frac{\partial t}{\partial d} = -\frac{6}{\delta}\,u(1 - u)
```

```math
\operatorname{cap}_{k, w}(x) = \begin{cases} x, & \lvert x \rvert \le k \\ \operatorname{sign}(x)\!\left(k + w\tanh\!\left(\frac{\lvert x \rvert - k}{w}\right)\right), & \lvert x \rvert \gt k \end{cases}, \qquad \operatorname{cap}'_{k,w}(k^+) = \operatorname{sech}^2(0) = 1 = \operatorname{cap}'_{k,w}(k^-)
```

#### 中文
为什么 χ₀ 能在长程 NVE 分子动力学中将能量漂移控制在 $`\sim 10^{-6}\text{ eV/atom/ps}`$，同时又能把 $`r_c`$ 外的原子对硬掩码为 `-1e4` 实现精确稀疏加速？上述四组导数给出了完整证明：

1. **为什么代码将 $`\alpha, \beta`$ 强行钳位到 `[3.0, 9.0]`**（`_fairchem_envelope.py` L41–42）：
   - 当 $`\beta \ge 3`$ 时，$`(1 - x^\alpha)^{\beta - 2}`$ 在 $`x \to 1^-`$ 处仍严格为零，因此不仅值与一阶导连续（$`\varepsilon(1^-) = \varepsilon'(1^-) = 0`$，保证力 $`-\nabla E`$ 连续），**连二阶导 $`\varepsilon''(1^-) = 0`$ 也严格为零**——这意味着势能面在截断球面上至少是 **$`C^2`$ 光滑的**，保障了 Hessian / 声子动力学矩阵与二阶优化（LBFGS）在原子进出截断球时无跳变。
   - 同时 $`\alpha \ge 3`$ 保证 $`x^{\alpha - 2} \to 0`$ 在短距 $`x \to 0`$ 处平滑退化，避免原点奇异；上界 `9.0` 则防止包络退化为阶跃函数引起梯度消失/爆炸。
2. **三次 Hermite 渐变窗 $`t(d)`$ 的双端零导数**：在 $`u = 0`$（$`d = r_c - 0.5\,\text{Å}`$）和 $`u = 1`$（$`d = r_c`$）两端均有 $`\partial t / \partial d = 0`$，因此乘以 $`t(d)`$ 后，内容打分 $`\operatorname{cap}_{8,2}(x_{ij})`$ 与径向–角向门控 $`\operatorname{cap}_{9,1}(C_{ijL})`$ 在进入过渡带和离开截断球时**一阶导数均连续无折点**。
3. **非对称软钳位的 $`C^1`$ 拼接**：无论 $`(k, w) = (8, 2)`$ 还是 $`(9, 1)`$，拐点处的单侧导数满足 $`\operatorname{sech}^2(0) = 1`$，与线性段斜率严格相等，且渐近值均为 $`k + w = 10`$，从根源上杜绝了 `clamp(-10, 10)` 硬截断带来的力突变。
4. **为什么 $`m = -23`$ 能无缝对接 `-1e4` 硬掩码**：当某周期像距离 $`d_{ijL} \to r_c^-`$ 时，$`t(d_{ijL}) \to 0`$ 且 $`\varepsilon(d_{ijL}/r_c) \to 0`$，故 $`w_{ijL} \to \exp(-23) \approx 1.03 \times 10^{-10}`$。即使原子越过 $`r_c`$ 被移出邻域列表并赋予 `-1e4` 硬掩码，其 softmax 权重跳变量仅为 $`\sim 10^{-10}`$，**低于 fp32 机器精度（$`1.19 \times 10^{-7}`$）三个数量级**，在 NVE 数值积分中不可观测！

#### EN
Why does χ₀ achieve $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE energy conservation while hard-masking pairs beyond $`r_c`$ to `-1e4` for exact sparse scaling? The derivatives above provide the complete proof:

1. **Why `_fairchem_envelope.py` clamps $`\alpha, \beta \in [3.0, 9.0]`$:** With $`\beta \ge 3`$, $`(1 - x^\alpha)^{\beta - 2} \to 0`$ as $`x \to 1^-`$, ensuring $`\varepsilon(1^-) = \varepsilon'(1^-) = \varepsilon''(1^-) = 0`$. Thus the envelope is **$C^2$-continuous at $`r_c`$**, guaranteeing continuous forces **and** continuous Hessians / phonon dynamical matrices as atoms cross the cutoff. Meanwhile $`\alpha \ge 3`$ prevents origin singularities, and the upper cap `9.0` avoids step-function stiffness.
2. **Zero boundary slope of cubic Hermite taper $`t(d)`$:** $`\partial t / \partial d = -(6/\delta)\,u(1 - u)`$ vanishes at both $`d = r_c - 0.5\,\text{Å}`$ ($`u = 0`$) and $`d = r_c`$ ($`u = 1`$), ensuring $`C^1`$ continuity wherever content logits and radial–angular gates fade out.
3. **$C^1$ soft clamps:** For both $`(k, w) = (8, 2)`$ and $`(9, 1)`$, $`\operatorname{cap}'_{k,w}(k^+) = \operatorname{sech}^2(0) = 1 = \operatorname{cap}'_{k,w}(k^-)`$ with asymptote $`k + w = 10`$, avoiding gradient kinks of hard clipping.
4. **Seamless match between $`m = -23`$ and `-1e4` hard mask:** As $`d_{ijL} \to r_c^-`$, $`w_{ijL} \to \exp(-23) \approx 1.03 \times 10^{-10}`$. Crossing $`r_c`$ into the `-1e4` hard mask induces a softmax weight jump of $`\sim 10^{-10}`$—**three orders of magnitude below fp32 machine epsilon** ($`1.19 \times 10^{-7}`$)—making exact block-sparse cutoff pruning indistinguishable in NVE dynamics.

---

### 6.2 周期几何 fp64 坐标折叠、Niggli 约化与对称晶胞应变推导 / Periodic fp64 Wrapping, Niggli & Strain Stress

```math
\mathbf{x}_i^{(w)} = \mathbf{x}_i - \operatorname{sg}\!\left(\left\lfloor \mathbf{x}_i C^{-1} \right\rfloor\right) C, \qquad \frac{\partial \mathbf{x}_i^{(w)}}{\partial \mathbf{x}_i} = \mathbf{I}_3
```

```math
\tilde{\epsilon}_s = \frac{1}{2}\left(\epsilon_s + \epsilon_s^\top\right), \qquad \mathbf{r}'_i = \mathbf{r}_i\left(\mathbf{I}_3 + \tilde{\epsilon}_{s(i)}\right), \qquad C'_s = C_s\left(\mathbf{I}_3 + \tilde{\epsilon}_s\right), \qquad \mathbf{S}_s = \frac{1}{V_s}\left.\frac{\partial E_s}{\partial \epsilon_s}\right|_{\epsilon_s = 0}
```

#### 中文
1. **为什么周期坐标必须在 fp64 下折叠**（`_geometry/lattice_geom.py` L131–150）：在长时间 MD 中，原子会扩散到距原点几十个晶胞外（$`\lvert \mathbf{x}_i \rvert \gg L`$）。如果直接用 fp32 算周期位移 $`\mathbf{r}_j - \mathbf{r}_i + \mathbf{n} C`$，大数相减的舍入误差会随 $`\lvert \mathbf{x} \rvert`$ 线性增长——代码实测注释指出：**偏离 1 个晶胞就会引入 `1.2e-4 eV/Å` 力误差，偏离 50 个晶胞恶化至 `1.7e-3 eV/Å`**。`wrap_shift` 使用闭式 3×3 伴随矩阵逆（无 cuSOLVER / LAPACK 主机同步，可被 CUDA Graph 捕获）在 fp64 中精确减去整晶格平移，且整数向量 $`\mathbf{n}`$ 不带梯度，保证 $`\partial \mathbf{x}_w / \partial \mathbf{x} = \mathbf{I}_3`$，已在基本晶胞内的原子（$`\mathbf{n} = 0`$）逐位不变。
2. **无跨样本污染的打包批应力求导**（`_geometry/_fairchem_cell_displacement.py` L53–68）：由于一个 `[P, 350]` pack 内混装了多个不同体系，`get_displacement_and_cell` 为每个样本 $`s`$ 单独建一个零初始化对称应变叶 $`\epsilon_s \in \mathbb{R}^{3 \times 3}`$，按 `sample_id` 索引广播到每个原子，从而一次反向传播同时得到每个样本独立的 Cauchy 应力 $`\mathbf{S}_s = \frac{1}{V_s} \partial E_s / \partial \epsilon_s`$，绝不跨样本串扰。
3. **Niggli 规范晶胞的幺模不变性**（`reader_common.py` / `chi-rs/src/niggli.rs`）：对任意周期晶胞 $`C`$，Krivy–Gruber 算法施加整数幺模变换 $`C_{\text{red}} = U C`$（$`U \in \mathrm{GL}_3(\mathbb{Z}),\; \lvert \det U \rvert = 1,\; \det C_{\text{red}} \gt 0`$），张成完全相同的布拉伐晶格，因此笛卡尔坐标、力和应力均无需修改，却消除了人为剪切/置换晶胞基矢导致的输入歧义。

#### EN
1. **Why periodic wrapping runs in fp64 (`_geometry/lattice_geom.py` L131–150):** During diffusive MD, atoms drift tens of unit cells away ($`\lvert \mathbf{x}_i \rvert \gg L`$). Computing $`\mathbf{r}_j - \mathbf{r}_i + \mathbf{n} C`$ directly in fp32 incurs catastrophic cancellation growing linearly with $`\lvert \mathbf{x} \rvert`$—code comments record **`1.2e-4 eV/Å`** force error just 1 cell away and **`1.7e-3 eV/Å`** at 50 cells. `wrap_shift` applies closed-form 3×3 cofactor inversion in fp64 (no LAPACK host sync, CUDA-graph safe) with detached integer $`\mathbf{n}`$, preserving $`\partial \mathbf{x}_w / \partial \mathbf{x} = \mathbf{I}_3`$ and leaving in-cell atoms bit-identical.
2. **Per-sample stress differentiation inside multi-sample packs (`_fairchem_cell_displacement.py` L53–68):** Because each `[P, 350]` pack mixes multiple structures, one zero-initialized symmetric strain leaf $`\epsilon_s \in \mathbb{R}^{3\times 3}`$ is created per sample $`s`$ and gathered per atom via `sample_id`, yielding exact per-sample Cauchy stress $`\mathbf{S}_s = \frac{1}{V_s}\partial E_s / \partial \epsilon_s`$ with zero cross-sample virial leakage.
3. **Unimodular Niggli canonicalization (`reader_common.py` / `chi-rs/src/niggli.rs`):** Applies $`C_{\text{red}} = U C`$ with $`U \in \mathrm{GL}_3(\mathbb{Z}),\, \lvert \det U \rvert = 1,\, \det C_{\text{red}} \gt 0`$, preserving the exact lattice and Cartesian positions/forces/stresses while removing basis-choice ambiguity.

---

### 6.3 `bf16x6` / `bf16x3` FP32 仿真误差界证明 / Error-Bound Proof for `bf16x6` & `bf16x3`

```math
a_0 = \operatorname{bf16}_{\text{RNE}}(a), \qquad a_1 = \operatorname{bf16}_{\text{RNE}}(a - a_0), \qquad a_2 = \operatorname{bf16}_{\text{RNE}}(a - a_0 - a_1), \qquad a = a_0 + a_1 + a_2
```

```math
\lvert a_1 \rvert \le 2^{-8}\lvert a_0 \rvert, \qquad \lvert a_2 \rvert \le 2^{-16}\lvert a_0 \rvert \implies \lvert a_2 b_1 + a_1 b_2 + a_2 b_2 \rvert \le \left(2^{-24} + 2^{-24} + 2^{-32}\right)\lvert a_0 b_0 \rvert \approx 1.19 \times 10^{-7}\lvert a b \rvert \approx \epsilon_{\text{fp32}}\lvert a b \rvert
```

```math
a \cdot b \approx \underbrace{(a_2 b_0 + a_1 b_1 + a_0 b_2)}_{\text{order } 2^{-16}\text{ (accumulated 1st)}} + \underbrace{(a_1 b_0 + a_0 b_1)}_{\text{order } 2^{-8}\text{ (accumulated 2nd)}} + \underbrace{a_0 b_0}_{\text{order } 1\text{ (accumulated last)}}
```

#### 中文
1. **为什么纯 bf16 激活会让守恒力崩坏 3 个数量级**：bf16 只有 7 位显式尾数（机器精度 $`\epsilon_{\text{bf16}} = 2^{-7} \approx 7.8 \times 10^{-3}`$），比 fp32（$`\epsilon_{\text{fp32}} = 2^{-23} \approx 1.19 \times 10^{-7}`$）粗 65,536 倍。当总能量 $`E \sim 10^2\text{–}10^4\text{ eV}`$ 经 20 层网络求空间梯度 $`-\partial E / \partial \mathbf{r}`$ 时，激活舍入台阶使梯度力噪声放大约 $`10^3\times`$，在 NVE 动力学中导致不可接受的能量漂移。
2. **3-limb 无损拆分与硬件级 `split_fp32_pair` 技巧**（`bf16x6/decomposition.py` L32–72）：每次 RNE（round-to-nearest-even）取整将残差缩小到 $`\le \frac{1}{2} \cdot 2^{-7} = 2^{-8}`$ 倍，因此 3 个 bf16 分量按 $`8 + 8 + 8 = 24`$ 位精确覆盖 fp32 全部 24 位有效尾数。源码中 `split_fp32_pair` 甚至利用打包 `BF16x2` RNE 指令（显式关闭 `sat=None`，避免 `satfinite` 在溢出边界与标量 RNE 行为不一致），并用单条位移/掩码 `(word << 16)` / `(word & 0xFFFF0000)` 直接把 bf16 还原为 fp32 算残差！
3. **3×3 乘积矩阵：为何留 6 丢 3 恰好达到 fp32 精度**（`bf16x6/mma.py` L29–82）：

| 乘积项 / Term | $`b_0`$ (`big`, $`O(1)`$) | $`b_1`$ (`small`, $`O(2^{-8})`$) | $`b_2`$ (`tiny`, $`O(2^{-16})`$) |
| :--- | :--- | :--- | :--- |
| **$`a_0`$** (`big`, $`O(1)`$) | ✅ 第 6 步累加 (`O(1)`) | ✅ 第 5 步累加 (`O(2^{-8})`) | ✅ 第 3 步累加 (`O(2^{-16})`) |
| **$`a_1`$** (`small`, $`O(2^{-8})`$) | ✅ 第 4 步累加 (`O(2^{-8})`) | ✅ 第 2 步累加 (`O(2^{-16})`) | ❌ 丢弃 (`O(2^{-24})`) |
| **$`a_2`$** (`tiny`, $`O(2^{-16})`$) | ✅ 第 1 步累加 (`O(2^{-16})`) | ❌ 丢弃 (`O(2^{-24})`) | ❌ 丢弃 (`O(2^{-32})`) |

- **丢弃项误差界**：丢弃的 3 项之和上界为 $`(2^{-24} + 2^{-24} + 2^{-32})\lvert a_0 b_0 \rvert \approx 1.19 \times 10^{-7}\lvert ab \rvert`$，**恰好等于单精度 fp32 的机器精度**，再多算那 3 项也不会提升 fp32 输出！
- **为何严格从小到大累加**：如果先算 `a_0 * b_0`（$`O(1)`$），fp32 累加器指数已经抬升，后续加上 $`O(2^{-16})`$ 的小项会损失低位尾数（floating-point swamping）；先累加 3 个 $`O(2^{-16})`$ 项、再加 2 个 $`O(2^{-8})`$ 项、最后加 `a_0 * b_0` 才能完整保留全部修正精度。
- **线性层 `bf16x3`（`bf16w`）**：模型权重本身量化到单 bf16（$`w_0`$）对精度几乎无损，仅激活分 3 段，因此每层线性投影只需 **3 次 bf16 Tensor Core GEMM**（$`a_2 w_0 + a_1 w_0 + a_0 w_0`$），而输出头与嵌入读取保持 6 项 `six_term`。

#### EN
1. **Why plain bf16 inflates force error by ~1,000×:** bf16 has only 7 explicit mantissa bits ($`\epsilon_{\text{bf16}} = 2^{-7} \approx 7.8 \times 10^{-3}`$ vs $`\epsilon_{\text{fp32}} = 2^{-23} \approx 1.19 \times 10^{-7}`$). Differentiating total energies $`E \sim 10^2\text{–}10^4\text{ eV}`$ across 20 layers amplifies quantization noise by $`\sim 10^3\times`$, causing NVE energy drift.
2. **Exact 3-limb RNE split & packed `split_fp32_pair` (`bf16x6/decomposition.py` L32–72):** Each RNE cast shrinks the residual by at least $`2^{-8}`$, so $`a_0, a_1, a_2`$ cover all 24 fp32 significand bits exactly. `split_fp32_pair` uses packed `BF16x2` RNE with `sat=None` (avoiding `satfinite` overflow mismatch) and bit-reconstructs fp32 via `(word << 16)` / `(word & 0xFFFF0000)`.
3. **Why keeping 6 and dropping 3 hits exact fp32 epsilon (`bf16x6/mma.py` L29–82):** The 3 dropped products ($`a_2 b_1, a_1 b_2, a_2 b_2`$) sum to at most $`(2^{-23} + 2^{-32})\lvert a_0 b_0 \rvert \approx 1.19 \times 10^{-7}\lvert ab \rvert \approx \epsilon_{\text{fp32}}\lvert ab \rvert`$. Accumulating **strictly smallest-to-largest** ($`O(2^{-16}) \to O(2^{-8}) \to O(1)`$) prevents fp32 accumulator swamping. Decoder linear layers keep weights in single bf16 (`bf16w`) for **3 Tensor Core GEMMs** (`bf16x3`), while heads and embedding readouts retain `six_term` (`bf16x6`).

---

### 6.4 经验定律数学机理 / Mechanism of the Empirical Laws

```math
C_{\text{direct}} \approx 6 N D, \qquad C_{\text{grad}} \approx 12 N D, \qquad \mathcal{R}_{\text{non-cons}} = \frac{\lVert J - J^\top \rVert_F}{\lVert J + J^\top \rVert_F}, \qquad J_{i\alpha, j\beta} = \frac{\partial F_{i\alpha}}{\partial r_{j\beta}}
```

#### 中文
- **为何直接预训练只需 $`6ND`$ 而守恒微调要 $`12ND`$**（Table 8）：直接力预测仅需一次前向 + 一次一阶反向（$`2ND + 4ND = 6ND`$）；守恒力需先对位置求一阶导（额外一次网络反向），再对力损失做二阶反向传播回参数，总 FLOPs 翻倍至 $`12ND`$。因此先用 2M 步直接力把算力集中在表征学习，再用 1M 步守恒微调赋予严格保守性，是算力最优的两阶段策略。
- **为何周期体系的最优参数量（2.3B）显著大于分子（1.5B）**：(1) OMol25 化学空间多样性远高于体相晶体，固定 FLOPs 下小模型看到更多不同分子结构更划算，而高冗余晶体更受益于大模型的样本效率；(2) **无显式边特征架构**必须在原子隐状态宽度 $`d`$ 内隐式分辨多个周期像的叠加相互作用，因此周期体系对宽隐层有更高的容量需求。
- **涌现守恒性的物理含义**：保守力场满足 $`\mathbf{F} = -\nabla E \iff J = -\nabla^2 E`$ 是对称矩阵（无旋场，$`J - J^\top = 0`$）。直接预训练虽然不约束 $`J = J^\top`$，但随着训练算力增加，力场 Jacobian 反对称部分与对称部分的 Frobenius 范数比 $`\mathcal{R}_{\text{non-cons}}`$ 呈幂律下降——模型在数据驱动下自发逼近保守矢量场！

#### EN
- **Why direct pre-training costs $`6ND`$ vs $`12ND`$ for conservative fine-tuning (Table 8):** Direct prediction needs one forward + first-order backward ($`6ND`$); conservative training requires differentiating energy w.r.t. coordinates and backpropagating force loss through that graph (double backward, $`12ND`$). Spending 2M steps in direct mode maximizes representation learning per FLOP before 1M conservative steps enforce exact energy conservation.
- **Why periodic systems prefer 2.3B vs 1.5B for molecules:** Higher chemical diversity in OMol25 favors smaller models seeing more unique structures at fixed FLOPs, whereas redundant periodic crystals benefit from larger-model sample efficiency and wider edge-free hidden states to resolve multi-image interactions.
- **Emergent conservativeness:** A conservative force field has a symmetric Jacobian ($`J = -\nabla^2 E \implies J - J^\top = 0`$). Even without enforcing this constraint during direct pre-training, the antisymmetric-to-symmetric Jacobian ratio $`\mathcal{R}_{\text{non-cons}}`$ shrinks as a power law with compute.

---

## 7. 逐个组件与系统内核深度拆解 / Deep Component & Systems Kernel Breakdown

### 7.1 无图几何矩与化学嵌入 / Graph-Free Geometric & Chemical Embedding

#### 中文
在进入第一层 Transformer 前，`_network.py:ChiEmbedding` 与 `_geometry/disp_basis.py` 将每个原子 $`i`$ 的局部三维环境直接收缩为节点向量（**无任何边状态张量**）：
- **零阶与一阶位移矩**（Eq. 13–16）：对两组独立截断（短程 $`r_{\max} = 6\,\text{Å}`$，长程 $`r_{\max} = 30\,\text{Å}`$；每组 $`M = 128`$ 个等距高斯基函数，中心均匀分布在 $`[0,\, 0.8\,r_{\max}]`$，宽度等于网格步长）分别计算带可学习包络加权的邻居密度 $`n_{im}`$ 和加权位移向量 $`\mathbf{m}_{im} \in \mathbb{R}^3`$：标量分支 $`\mathbf{s}_i = W_s \log(1 + \mathbf{n}_i) \in \mathbb{R}^{512}`$，向量分支 $`V_i = W_v \mathbf{M}_i \in \mathbb{R}^{512 \times 3}`$（拉平为 1,536 维），两组拼接为 4,096 维（周期体系将 30 Å 组置零），经两层 SiLU MLP 映射至 $`d`$ 维 $`\mathbf{g}_i`$。
- **元素、数据集与电荷–自旋嵌入**（Eq. 12, 17）：元素查表 $`E \in \mathbb{R}^{110 \times d}`$ 与 $`\mathbf{g}_i`$ 分别 RMSNorm 后拼接，经 $`W_n \in \mathbb{R}^{d \times 2d}`$ + SiLU + RMSNorm 融合；加上按相同 DFT 设置共享的数据集嵌入 $`D_t`$（区分 VASP / ORCA / FHI-aims 等软件与网格设置）；全局电荷 $`Q`$ 与自旋 $`S`$ 经 `_fairchem_charge_spin.py:charge_spin_embedding` 投影广播至所有原子。**隐藏细节**：第 67 行将未指定自旋 `0` 替换为哨兵 **`-100.0`** 区分闭壳单重态；底层 `ChiModel._tensor_batch` 接受 `spin = 2S`（`0` = 单重态），高层 `ChiToolkitModel`/`ChiCalculator` 接受多重度 `2S + 1`（`1` = 单重态）。

#### EN
Before layer 0, `ChiEmbedding` and `DispBasisEmbedding` contract pairwise displacements directly into per-atom vectors with **zero stored edge tensors**:
- **Zeroth & first displacement moments** (Eqs. 13–16): Across two cutoff groups ($`r_{\max} = 6\,\text{Å}`$ and $`30\,\text{Å}`$, $`M = 128`$ Gaussians on $`[0,\, 0.8\,r_{\max}]`$ with width equal to grid spacing), density $`n_{im}`$ and moment $`\mathbf{m}_{im} \in \mathbb{R}^3`$ contract to $`\mathbf{s}_i \in \mathbb{R}^{512}`$ and $`V_i \in \mathbb{R}^{512 \times 3}`$ (1,536 dims), concatenate to 4,096 dims (30 Å group zeroed on periodic systems), and pass through a 2-layer SiLU MLP to $`\mathbf{g}_i \in \mathbb{R}^d`$.
- **Element, dataset & charge–spin embeddings** (Eqs. 12, 17): RMSNorm'd $`E_{Z_i}`$ and $`\mathbf{g}_i`$ fuse via $`W_n`$, SiLU, and RMSNorm, plus dataset vector $`D_t`$ (VASP / ORCA / FHI-aims settings) and `charge_spin_embedding` (`_fairchem_charge_spin.py` L67 maps missing spin `0` to sentinel **`-100.0`**; note `ChiModel` expects `2S` while `ChiToolkitModel`/`ChiCalculator` expect multiplicity `2S + 1`).

---

### 7.2 单层 Transformer 内部数据流与可学习局域性 / Transformer Block Internals & Learned Locality

```mermaid
flowchart TD
    H["Input h (P, N, d=2048)"] --> N1["Pre-RMSNorm"]
    N1 --> QKV["Q, K, V Projections → 24 Heads x 128 = 3072 (wide) + Per-Head QK-RMSNorm"]
    QKV --> SR["Heads 0..11: Short-Range List (r_c ≤ 6A, all systems)"]
    QKV --> LR["Heads 12..23: Long-Range Dense (r_c ≤ 30A, molecules only)"]
    SR --> GATE["Radial-Angular Gate C_ijL (4 Gaussians x 16 Real SH = 64, rad_q zero-init, cap_9_1)"]
    GATE --> BIAS["LogSumExp Bias b_ij (m=-23, hard mask -1e4) + Taper t(d) * cap_8_2(q.k)"]
    BIAS --> ATTN1["Softmax Weights a_ij → Value Sum + 19→24 Padded Dir-Values d_i (cubic * 1/36)"]
    LR --> ATTN2["Taper t(d) * cap_8_2(q.k) + m*(1-env) → Value Sum (no gate, no dir-values)"]
    ATTN1 --> OPROJ["Concat 24 Heads (3072) → o_proj (2048)"]
    ATTN2 --> OPROJ
    ATTN1 --> DVPROJ["dir_value_proj_weight (zero-init): h0*19 → 2048"]
    OPROJ --> ADD1["+ Post-o_proj Fusion"]
    DVPROJ --> ADD1
    ADD1 --> N2["Post-RMSNorm + Residual h'"]
    H --> N2
    N2 --> MLP["Pre-RMSNorm → SwiGLU (4d=8192) → Post-RMSNorm + Residual h''"]
```

#### 精确短程注意力偏置与方向值公式 / Exact Short-Range Bias & Directional Value Formulas

```math
w_{ijL} = \exp\!\Big(m\big(1 - \varepsilon(d_{ijL}/r_c)\big) + t(d_{ijL})\operatorname{cap}_{9,1}(C_{ijL})\Big), \qquad b_{ij} = \max\!\left(\log \sum_{L:\,\varepsilon \gt 0} w_{ijL},\; m\right), \qquad m = -23
```

```math
z_{ij} = \begin{cases} t\!\left(\min_{L:\,\varepsilon \gt 0} d_{ijL}\right)\operatorname{cap}_{8,2}(x_{ij}) + b_{ij}, & \exists\, L:\, d_{ijL} \lt r_c \\ -10^4, & \text{otherwise} \end{cases}, \qquad \mathbf{d}_i = \sum_j a_{ij}\,\bar{\mathbf{p}}(\mathbf{r}_{ij})
```

#### 中文
- **短程 list 头（前半头）**：径向–角向门控 $`C_{ijL}`$ 交叉 4 个高斯壳（中心 `[0.75, 2.25, 3.75, 5.25]` Å，$`\sigma = 0.75\,\text{Å}`$）与 16 个未归一化实立体谐波（$`\ell \le 3`$）= 64 维基函数，仅 `rad_q`（$`W_u`$）零初始化（`rad_k` 保持正态初始化，保证首步梯度非零）；19 维 1–3 阶方向单项式（3+6+10，跨周期像用 $`w_{ijL}`$ 加权平均）中 **10 个三次项乘以 `1/36`**（`0.027777777777777776`）。
- **为何 19 维方向值在内核中补零到 24 通道**（`lattice_geom.py` L75–78）：作者实测当通道数 $`C = 19`$ 时，注意力加权收缩会退化到 `align1` CUTLASS GEMM，其反向传播甚至跌落到极慢的 MAGMA `sgemm`；按 `DIR_VALUE_PAD = 8` 向上补齐到 **24 通道**（`ceil(19/8)*8 = 24`）后，所有操作数严格 16 字节对齐，满速走 Tensor Core！零初始化矩阵 `dir_value_proj_weight` 将全部短程头拼接后的 `(P, N, h0 * 19)` 投影到 `hidden_size` 并加在 **`o_proj` 输出之后**。
- **长程 dense 头（后半头）**：无 $`C_{ijL}`$、无方向值，在 $`d_{ij} \lt r_c`$ 时 $`z_{ij} = t(d_{ij})\operatorname{cap}_{8,2}(x_{ij}) + m(1 - \varepsilon(d_{ij}/r_c))`$，否则 `-1e4`；对周期体系直接屏蔽（除非推理显式设 `dense_periodic: image_sum`）。

#### EN
- **Short-range list heads (first half):** Radial–angular gate $`C_{ijL}`$ crosses 4 Gaussian shells (`[0.75, 2.25, 3.75, 5.25]` Å, $`\sigma = 0.75\,\text{Å}`$) with 16 unnormalized real solid harmonics ($`\ell \le 3`$) = 64 basis functions, with only `rad_q` ($`W_u`$) zero-initialized (`rad_k` keeps normal init). The 19 degree 1–3 Cartesian monomials (image-averaged with $`w_{ijL}`$) scale the **10 cubic terms by `1/36`**.
- **Why 19 directional channels pad to 24 (`lattice_geom.py` L75–78):** With $`C = 19`$, forward contraction fell back to an `align1` CUTLASS GEMM and backward fell all the way to MAGMA `sgemm`. Padding to a multiple of `DIR_VALUE_PAD = 8` (`24` channels) restores 16-byte alignment across every operand. Zero-initialized `dir_value_proj_weight` maps concatenated `(P, N, h0 * 19)` into `hidden_size` and adds it **after `o_proj`**.
- **Long-range dense heads (second half):** No gate and no directional values; $`z_{ij} = t(d_{ij})\operatorname{cap}_{8,2}(x_{ij}) + m(1 - \varepsilon(d_{ij}/r_c))`$ for $`d_{ij} \lt r_c`$, else `-1e4`; masked on periodic systems unless `dense_periodic: image_sum`.

---

### 7.3 `CompiledForceVjp`：如何让守恒力双重反向传播跑进 `torch.compile` / Compiling Conservative Double Backward

```math
\mathbf{F} = -\frac{\partial E}{\partial \mathbf{r}} = -\underbrace{\left(\frac{\partial E}{\partial \mathbf{h}^{(L)}}\right)}_{\text{eager head}} \cdot \underbrace{\left(\frac{\partial \mathbf{h}^{(L)}}{\partial \mathbf{p}}\right)}_{\text{compiled }\texttt{torch.func.vjp}} \cdot \underbrace{\left(\frac{\partial \mathbf{p}}{\partial \mathbf{r}}\right)}_{\text{eager closing }\texttt{autograd.grad}}
```

#### 中文
这是 `nvalchemi_models/models/chi/_training/force_vjp.py` 中最精妙的编译器工程设计：
- **核心难题**：守恒力训练先用 `autograd.grad(E, pos, create_graph=True)` 算力，再把力损失反向传播穿过这个计算图（**双重反向传播 / double backward**），而 PyTorch 的 AOTAutograd 无法穿过 `torch.compile` 编过的前向图做二阶反向！
- **链式法则切分（`CompiledForceVjp`）**：在解码器最终隐状态 $`\mathbf{h}^{(L)}`$ 处切开，把 20 层解码器栈的 $`\partial \mathbf{h}^{(L)} / \partial \mathbf{p}`$ 改写成 `torch.func.vjp`——因为 `vjp_fn` 本身是一个**一阶可微前向函数**，整段解码器栈就能放进单个 `torch.compile(fullgraph=True, dynamic=False)` 区域并局部开启 `triton.cudagraphs=True`（注意不能开全局 cudagraphs，否则嵌入层自定义反向会 segfault！）。
- **完备 Primal 不变量（Fail-Closed）**：切口输入 `primal_names = ("inputs_embeds", "dist_pairwise", "disp_pairwise", "nbr_dist", "nbr_disp", "lattice_pos", "lattice_cell")` 必须覆盖从位置和应变叶流入解码器的**每一条可微路径**；漏掉任何一条都会静默产出“看似合理却错误”的力，因此代码在收尾时严格检查每个 primal 的 cotangent 非空否则抛错。
- **确定性守卫与 Stage 2b 关闭原因**：双区域模式下解码器每步运行两次，若存在随机层（如 `dropout > 0` 的 LoRA）会导致报告的力不是报告能量的梯度，故触发 `StochasticDecoderRefused`；而在 Stage 2b（`commonchem_gradft_high_precision.yaml` L37–39）显式设 `compiled_force_vjp: false` 退回 eager autograd，是因为 Inductor 编译会改动 `bf16w` 精度的数值舍入顺序。

#### EN
In `_training/force_vjp.py`, `CompiledForceVjp` solves a classic PyTorch compilation roadblock:
- **The bottleneck:** Training on conservative forces (`autograd.grad(E, pos, create_graph=True)`) requires a **double backward**, which AOTAutograd cannot differentiate through a `torch.compile`d forward.
- **Chain-rule cut:** Splitting at decoder output $`\mathbf{h}^{(L)}`$ turns $`\partial \mathbf{h}^{(L)} / \partial \mathbf{p}`$ into a first-order differentiable `torch.func.vjp` call inside one `torch.compile(fullgraph=True, dynamic=False)` region with region-scoped `triton.cudagraphs=True` (process-wide cudagraphs segfault the embedding's custom autograd backward).
- **Fail-closed primal invariant & safety guards:** `primal_names` must capture every differentiable path from `pos` and `strain` (`inputs_embeds`, pairwise/neighbor distances & displacements, `lattice_pos`, `lattice_cell`); any severed cotangent raises immediately. Stochastic train-mode layers (e.g., LoRA with `dropout > 0`) raise `StochasticDecoderRefused`. Stage 2b (`commonchem_gradft_high_precision.yaml` L37–39) explicitly sets `compiled_force_vjp: false` so Inductor cannot perturb eager `bf16w` numerics.

---

### 7.4 大体系 $`\mathcal{O}(N)`$ 加速链与 10 亿原子多卡域分解 / $`\mathcal{O}(N)`$ Sparse Tiling & Billion-Atom Domain Decomposition

```mermaid
flowchart LR
    S0["Caller Atoms (Arbitrary Order)"] --> S1["21-bit 3D Hilbert Curve Sort (spatial_sort.py, 12.7x-124x faster)"]
    S1 --> S2["128-Atom Spatial Tiles + Zero-nonzero Static Tile CSR / Spatial Hash (tiles/csr.py)"]
    S2 --> S3["Rank Row Partition [row0, row0+nr) across 72x GB300 GPUs"]
    S3 --> S4["StaticHaloExchange: pad / halo_below / owned (128-aligned) / halo_above / tail"]
    S4 --> S5["Exact Adjoint Backward: ⟨forward(x), y⟩ == ⟨x, reverse(y)⟩ → Caller-Order Forces"]
```

#### 中文
χ₀ 从单机小分子一路扩展到单机架 72× GB300 NVL72 **10 亿原子水滴（~1,400 万原子/卡）**，依赖三级环环相扣的底层系统优化：

1. **21-bit 3D 希尔伯特空间填充曲线重排**（`_backends/cute/spatial_sort.py`）：
   - ASE 或文件读入的原子顺序通常是空间打散的；如果不重排，每 128 个连续原子的包围盒会横跨整个体系，导致块稀疏 Tile CSR 退化为全稠密。源码实测注释给出了惊人数据：**随机原子序在 2 万原子时比 Morton 序慢 12.7×，在 20 万原子时慢 124×，而 3D 希尔伯特曲线又比 Morton 序再快 4%–15%**！
   - `ChiModel` 在每个体系超过 `SORT_MIN_ATOMS = 128` 原子时，用 fp64 闭式逆算归一化坐标并按 21-bit 3D 希尔伯特键原位重排该体系的槽位；置换完全吸收在 `flat_to_packed_index` 中（零额外 kernel），长时扩散 MD 可配 `spatial_resort_every = N` 定期重排。
2. **零 `nonzero` 静态 CUDA-Graph Tile CSR 与空间哈希**（`_geometry/tiles/csr.py`）：
   - 对中小块数（$`T \le \text{HASH\_MIN\_TILES}`$），`build_tile_csr` 计算 `(T, T)` 包围盒间距 $`\lt r_c`$，通过 `cumsum` + 尾端 dump 槽 `scatter_` 构造紧凑 CSR，**全程不调用数据相关形状的 `torch.nonzero`**，使整个稀疏图构建过程可被 CUDA Graph 静态捕获；
   - 超过阈值时自动切换 $`\mathcal{O}(T)`$ 3D 空间哈希（如 100 万原子 4 卡耗时从 74 ms 降至 13 ms）。
3. **128 对齐 `HaloExchange` 与可捕获 CUDA Graph 的 `StaticHaloExchange`**（`domain_decomposition/halo_exchange.py`）：
   - 因为希尔伯特排序后每个 rank 拥有连续递增行段 `[row0, row0 + nr)`，按属主 rank 分组的 Halo ID 天然有序，单次 `all_to_all_single` 落入接收缓冲即完成排序、无需二次重排；
   - 高精度 list 注意力反向要求本卡 `owned` 块严格对齐到 `TILE = 128` 边界，因此构造全局布局 `[pad (dead) | halo_below | owned | halo_above | tail]`；
   - 反向传播 `reverse()` 严格满足伴随恒等式 $`\langle \text{forward}(x),\, y \rangle = \langle x,\, \text{reverse}(y) \rangle`$；`sync_extent()` 通过 `all_reduce(MAX)` 统一各卡 `MAX_MESSAGE_ELEMS = 2^{30}` 分块数避免死锁；`StaticHaloExchange` 按 `STATIC_CAPACITY_MARGIN = 1.15`（8 对齐）预留固定对端容量，实现**多 GPU 域分解整步捕获进 CUDA Graph**！

#### EN
Scaling χ₀ to **1 billion water atoms** (~14M atoms/GPU on one 72-GPU GB300 NVL72 rack) relies on three tightly integrated systems layers:

1. **21-bit 3D Hilbert space-filling curve sorting (`spatial_sort.py`):** Random atom ordering destroys 128-atom tile locality—code comments record **12.7× slowdown at 20k atoms** and **124× at 200k** vs Morton order, with **Hilbert 4%–15% faster than Morton**. For systems above `SORT_MIN_ATOMS = 128`, `ChiModel` reorders atoms in-place along a 21-bit 3D Hilbert curve and absorbs the permutation into `flat_to_packed_index` (zero extra runtime op; periodic re-sorting via `spatial_resort_every = N`).
2. **Zero-`nonzero` static Tile CSR & spatial hash (`tiles/csr.py`):** Up to `HASH_MIN_TILES`, `build_tile_csr` computes exact `(T, T)` bounding-box gaps and packs CSR via `cumsum` + dump-slot `scatter_` with **100% static shapes** (CUDA-graph capturable). Above the threshold it switches to an $`\mathcal{O}(T)`$ 3D spatial hash (13 ms vs 74 ms at 1M atoms across 4 ranks).
3. **128-aligned `HaloExchange` & CUDA-graph `StaticHaloExchange` (`halo_exchange.py`):** Contiguous ascending row ranges `[row0, row0 + nr)` mean one `all_to_all_single` lands halo rows directly in sorted order. High-precision attention backward uses layout `[pad (dead) | halo_below | owned | halo_above | tail]` with `owned` aligned to `TILE = 128`. Exact adjointness $`\langle \text{forward}(x),\, y \rangle = \langle x,\, \text{reverse}(y) \rangle`$ is unit-tested, `sync_extent()` prevents rank-chunk deadlocks, and `StaticHaloExchange` (`STATIC_CAPACITY_MARGIN = 1.15`) enables CUDA-graph-captured multi-GPU halo exchange.

---

### 7.5 多学生联合蒸馏与零同步设备端尖峰检测 / Multi-Student Joint Distillation & Device Spike Skipping

#### 中文
- **联合蒸馏架构**（`src/chi/distill/multi_student.py:ToolkitMultiStudent`）：Medium（153M）与 Small（74M）在单次训练作业中共享同一个批与同一次冻结 Teacher 前向（`out["node_reps"]`），同时通过 `begin_shared_step()` 共享 CUDA-graph 显存池，参数隔离在 `students.<name>.*` 下，大幅省去重复教师推理成本。
- **零同步设备端尖峰保护**（`src/chi/trainers/shared/features.py:DeviceGradSpikeSkipper`）：同时监控梯度范数与损失双臂滑动均值；所有环形缓冲与跳过判定全部驻留 GPU 设备张量，直接输出 `(1,)` float32 标志给 Transformer Engine `FusedAdam` 的 capturable no-op 开关，主机端延迟一步异步读取，彻底消除每步 `.item()` GPU 同步气泡。

#### EN
- **Joint multi-student distillation (`ToolkitMultiStudent`):** Medium (153M) and Small (74M) share one training job, one frozen Teacher forward pass per batch, and one CUDA-graph pool (`begin_shared_step()`), while isolating parameters under `students.<name>.*`.
- **Zero-sync device spike skipper (`DeviceGradSpikeSkipper`):** Keeps gradient-norm and loss history ring buffers entirely on GPU and passes a `(1,)` float32 flag directly into Transformer Engine's `FusedAdam` capturable no-op switch, eliminating per-step `.item()` host-device syncs.

---

### 7.6 模型家族、多泛函路由与后置 LoRA / Model Family, Head Routing & Post-Hoc LoRA

| 模型 / Model | HF 权重名 / HF Name | 活跃参数（分子 / 周期）<br>Active Params (Mol / Per) | 层数 / Depth | 隐宽 / Hidden $`d`$ | 注意力头 / Heads (短+长) | 注意力总宽 / Attn Width ($`H \times 128`$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **χ₀ Teacher** | `chi-0-1.5b-cons` (`direct` 同主干*) | 1,622.74M / 1,368.85M | 20 | 2,048 | 24 (12 + 12) | **3,072** (1.5× $`d`$) |
| **χ₀ Large** | `chi-0-500m-cons` | 398.92M / 333.78M | 12 | 1,280 | 16 (8 + 8) | **2,048** (1.6× $`d`$) |
| **χ₀ Medium** | `chi-0-150m-cons` | 153.09M / 134.09M | 8 | 1,024 | 8 (4 + 4) | 1,024 (1.0× $`d`$) |
| **χ₀ Small** | `chi-0-50m-cons` | 74.13M / 62.46M | 6 | 768 | 8 (4 + 4) | **1,024** (1.33× $`d`$) |

*注 / Note: Table 6 统计的是单输出头守恒模型；`chi-0-1.5b-direct` 共享同一主干，仅在直接头额外输出每原子 3 维力与 6 维应力（增加约 0.04M 级输出投影参数）。 / Table 6 counts single-head conservative models; `chi-0-1.5b-direct` shares the same backbone plus direct force/stress output projections.*

#### 中文
- **多泛函头共享策略**（Table 7）：预训练联合训练 3 个共享泛函头（ωB97M-V、PBE、RPBE）；色散修正（D3(0) / D3(BJ) / D4）为解析公式，训练前从目标扣除、推理时加回，使不同色散版本共享同一基泛函头。
- **4 个后置微调头**（不改主干基座权重）：`PBE+U` 与 `omol_nodisp` 仅训新输出头（冻结主干）；`r2scan-matpes`（5k 步，约 1 小时）与 `r2scan-mad`（100k 步）额外挂载秩-16 LoRA 到注意力和 MLP 投影，仅在选中对应 preset 时激活（推理可合并，零额外开销）。

#### EN
- **Multi-functional head sharing (Table 7):** Pre-training jointly trains 3 shared functional heads (ωB97M-V, PBE, RPBE). Analytic dispersion corrections (D3(0) / D3(BJ) / D4) are subtracted from labels prior to training and added back at inference, letting datasets that differ only in dispersion share one base functional head.
- **Four post-hoc heads (base weights untouched):** `PBE+U` and `omol_nodisp` train new output heads with a frozen backbone; `r2scan-matpes` (5k steps, ~1 hour) and `r2scan-mad` (100k steps) additionally attach rank-16 LoRA adapters to attention and MLP projections, active only when that preset is selected (mergeable at inference with zero overhead).

---

## 8. 精读发现与勘误（12 项源码实证） / Careful-Read Findings & Errata

以下 12 项均为直接核对论文原文（`arXiv:2612.35451`）、`ASK-Berkeley/chi` 与 `nvalchemi-models@chi-model` 一手源码后确认的事实（每条均附中英双语说明与精确文件行号）：

**EN:** All 12 findings below are verified directly against `arXiv:2612.35451`, `ASK-Berkeley/chi`, and `nvalchemi-models@chi-model` with exact file/line provenance:

| # | 类别 / Type | 论文表述 / Paper Statement | 代码与配置实情 / Ground Truth in Code & Configs |
| :-: | :--- | :--- | :--- |
| 1 | **论文印错**<br>Paper Erratum | **Fig. 11d 图注**：*"drop 6 of the 9 operations (keeping only high-high, and high-low computations)"*（误写为丢 6 留 3）<br>Fig. 11d caption claims *"drop 6 of the 9"* | **正文 Sec. III.5** 写的是 *"the six largest of the nine pairwise products"*；上游内核 `bf16x6/mma.py` L29–82 与 `list_attention.py` (`kernel_precision: six_term`) 确认是 **保留 6 项、丢弃 3 项**。<br>Sec. III.5 & `bf16x6/mma.py` L29–82 confirm **keep 6, drop 3**; Fig. 11d caption swapped the two. |
| 2 | **论文 vs 配置差异**<br>Paper vs Config | **App. C.4**：*"adding the feature-matching term of Equation 11 with weight $`\lambda = 10`$ in both phases"*<br>App. C.4 states $`\lambda = 10`$ in both phases | `configs/chi/commonchem_distill_base.yaml` L167、`large.yaml` L26、`small_mid.yaml` **L25** 中 **Phase 1（直接蒸馏）为 `coef: 100`**；仅 Phase 2（`*_grad.yaml`）为 `coef: 10`。且 `distill.py` L437–441 对分母方差做 `detach()` 并加 `1e-6`。<br>Phase 1 YAML uses `coef: 100` (10× higher); only Phase 2 uses `coef: 10`. `distill.py` L437–441 detaches variance with `+ 1e-6`. |
| 3 | **隐藏第三阶段**<br>Undocumented Stage | **App. C.2 & Table 8** 仅描述 2 个阶段：2M 直接预训练 + 1M 守恒微调<br>Table 8 lists only 2 stages (2M direct + 1M conservative) | 配置实际有 **3 个阶段**：Stage 1 (`commonchem.yaml`) → Stage 2a (`commonchem_gradft.yaml`, `compiled_force_vjp: true`) → **Stage 2b (`commonchem_gradft_high_precision.yaml`)**：20,000 步高精度精调（`six_term` + `bf16w`, `compiled_force_vjp: false`, `bf16_backbone: false`, `tf32: false`, `cublas_emulate_fp32: true`, 线性 LR `1e-6 -> 0`）。<br>Adds a 20k-step Stage 2b in `six_term` + `bf16w` with eager autograd (`compiled_force_vjp: false`) and linear LR `1e-6 -> 0`. |
| 4 | **未记录的应力度量**<br>Undocumented Metric | **App. C.3**：称应力损失为 6 个 Voigt 分量的欧氏范数<br>App. C.3 describes Euclidean norm over 6 Voigt components | `src/chi/trainers/toolkit/stacked_loss.py` L188–213, L343 在守恒阶段先执行 `voigt6_to_mandel`（非对角乘 $`\sqrt{2}`$）再求 L2 范数，严格等于旋转不变 Frobenius 范数 $`\lVert \mathbf{S} \rVert_F`$；仅直接阶段用非旋转不变 Voigt-6 `arcsinh`。<br>Conservative stage applies `voigt6_to_mandel` (exact rotation-invariant $`\lVert \mathbf{S} \rVert_F`$); direct stage uses component-wise `arcsinh` Voigt-6. |
| 5 | **包络热启与冻结**<br>Envelope Init & Freeze | **Sec. II.4, App. B.2 & App. C.2**：称截断初始化在 5 Å、守恒阶段“冻结包络”<br>Paper states 5 Å init and frozen envelopes in conservative FT | `commonchem.yaml` L87 第 0 步载入 100k 先导实验导出的 `envelope_100k.json`（长程组初值已在 `[3.97, 29.0]` Å，位移嵌入为 `3.633` / `4.285` Å）；$`\alpha, \beta`$ 钳位 `[3.0, 9.0]`；守恒阶段通过 `training/gradft.yaml` L86 设 `peak_lr: 1e-12` 实现等效冻结。<br>`commonchem.yaml` L87 warm-starts from `envelope_100k.json` (`[3.97, 29.0]` Å); $`\alpha, \beta \in [3.0, 9.0]`$; conservative freezes via `peak_lr: 1e-12`. |
| 6 | **非对称钳位与三次项缩放**<br>Clamps & Cubic Scale | **App. B.2**：笼统称内容得分与门控均软钳位到 $`[-10, 10]`$，方向值为 19 维 1–3 阶单项式<br>App. B.2 says both clamp to $`[-10, 10]`$ with 19 monomials | `gate_clamp.py` 与 `cutoff.py` 对 $`q\cdot k`$ 用 **拐点 8 / 宽 2**，对 $`C_{ijL}`$ 用 **拐点 9 / 宽 1**；`features.py` 将 10 个三次单项式乘以 **`1/36`**，投影后加在 `o_proj` 之后。<br>Asymmetric clamps: knee 8/width 2 on $`q\cdot k`$ vs knee 9/width 1 on $`C_{ijL}`$; cubic monomials scaled by `1/36` and added post-`o_proj`. |
| 7 | **19→24 对齐避开 MAGMA 回退**<br>Alignment Padding | 论文未提及方向值通道补零<br>Paper does not mention channel padding | `_geometry/lattice_geom.py` L75–78 将 19 维方向值按 `DIR_VALUE_PAD = 8` 补零至 **24 通道**，专门用于规避 `C = 19` 触发 CUTLASS `align1` 与反向 MAGMA `sgemm` 性能断崖。<br>Pads 19 channels to 24 (`DIR_VALUE_PAD = 8`) specifically to avoid `align1` CUTLASS and MAGMA `sgemm` backward fallback. |
| 8 | **余量打包数 58 vs 注释 57**<br>Pack Headroom 58 vs 57 | **App. C.2**：称 32 GPU 打包为 `1,856` 条序列（$`58 \times 32 = 1{,}856`$）<br>App. C.2 reports 1,856 sequences across 32 GPUs (`58 × 32`) | `commonchem_gradft.yaml` L64 注释写 `# 57 packs of 350 atoms per rank`，但 `src/chi/config/runconfig.py` L130–131 自动按 `per_rank // per_pack + 1 = 58` 增设 1 个余量包（正好对应论文 `1,856 / 32 = 58`！）。<br>Config comment L64 says `# 57 packs`, while `runconfig.py` L131 adds 1 headroom pack (`58 × 32 = 1,856`, matching App. C.2!). |
| 9 | **注意力宽 > 隐宽与 μP 头缩放**<br>Attn Width & Head Scale | **Table 6** 仅列隐宽与头数，未提示注意力投影扩大了通道<br>Table 6 lists hidden width & head count without noting expansion | Teacher 隐宽 2048 但 $`24 \times 128 = \mathbf{3072}`$（Large: 1280→2048，Small: 768→1024）；`_heads/stacked.py` L118–128 对输出头下投影乘以 `head_down_mult = 0.1`（$`0.1 \times 4096 / I`$）。<br>Attention width exceeds hidden size (3072 vs 2048 in Teacher); head down-proj scales by `0.1 * 4096 / I`. |
| 10 | **QK-Norm 权重衰减**<br>QK-Norm WD | **App. C.2**：称仅对权重矩阵施加 0.01 权重衰减<br>App. C.2 says 0.01 WD on weight matrices only | `commonchem.yaml` L85 + `src/chi/trainers/shared/wd_policy.py` 配置 `norms: qk`，对 **QK-RMSNorm 的 1D 缩放参数同样施加 0.01 权重衰减**。<br>`wd_policy` sets `norms: qk`, decaying 1D QK-RMSNorm scales alongside 2D matrices. |
| 11 | **自旋哨兵与 API 约定**<br>Spin Sentinel & API | **App. B.1**：提到缺省自旋使用专用占位符（App. C.1 则写默认单重态）<br>App. B.1 notes a sentinel for missing spin | `_fairchem_charge_spin.py` L67 将 `0` 映射为 **`-100.0`**；低层 `ChiModel._tensor_batch` 接受 `spin = 2S`（0=单重态），高层 `ChiToolkitModel` / `ChiCalculator` 接受多重度 `2S + 1`（1=单重态）。<br>Sentinel `0 -> -100.0`; `ChiModel` expects `2S` (0=singlet) while `ChiToolkitModel`/`ChiCalculator` expect `2S + 1` (1=singlet). |
| 12 | **代码重复定义**<br>Duplicate Definitions | — | `src/chi/trainers/toolkit/main.py` 在 L263–311 与 L314–361 连续两次功能重复定义了 `_EvalOnlyDone`、`_EvalOnlyHook`、`_EvalDiagRecorder` 和 `_compose_batch_callbacks`（后一份覆盖前一份）。<br>Four eval helper definitions are duplicated back-to-back at `main.py` L263–311 and L314–361 (second shadows first). |

---

## 9. 性能剖析与 Rust 加速 (`chi-rs`) / Profiling & Rust Acceleration

### 中文

#### 9.1 性能剖析（先测再改）

对 `ASK-Berkeley/chi` 纯 CPU 数据管线做系统剖析后，我们锁定了 4 个真实的 CPU 热点：
1. **`reader_common.niggli_reduce_cell`**：纯 NumPy 逐行 Python 循环实现 Krivy–Gruber 算法，每次调用产生大量小数组临时分配；1,000 个剪切晶胞耗时 **133.50 ms**（单晶胞约 133 µs；启用 `canonical_cell: true` 时单个 322 样本周期微批仅约化就要花 ~43 ms）。
2. **`packing.pack_batch`**：FFD 排序 + 双重 Python 切片循环（`for pack_idx ... for sample_idx ...`）逐样本构造 `torch.arange` 并写入稠密张量；单个 20k 原子 / 322 样本微批耗时 **14.17 ms**。
3. **`index_kernels.py`**：虽然原仓库已用 Numba `@njit` 优化 8192 桶 SplitMix64 洗牌与贪心偏移切分，但首次冷启动导入与 LLVM 编译耗时超过 **1.1 秒**（`1,145.32 ms` @ $`N = 2\text{M}`$），且其中 `_counts_to_offsets_jit`、`_scatter_payload_jit` 和 `min_atoms` 压缩段都是单线程串行执行。
4. **`ToolkitBatchSampler._prepare_batches`**：当无共享索引缓存时，纯 Python 贪心切分循环处理 50 万样本需 **66.26 ms**。

#### 9.2 Rust 实现与安全边界

我们在 `chi-rs/` 下实现了 PyO3 0.24 + Rayon 原生扩展 `_chi_rs`，通过 `src/chi/_rust.py` 透明接入上述四个热点：
- **严格数值与逐位一致**：
  - `ffd_binpack`、`build_pack_layout`（+ PyTorch 向量化 gather 替代双重 Python 循环）、`parallel_permutation`、`shuffle_index_and_payload`（通过分块并行直方图 + 前缀和写偏移，在多线程并行下保持与原串行 scatter **100% 逐位一致**）、`greedy_offsets` 与 `prepare_batches_greedy` 在 [`tests/test_chi_rs.py`](../tests/test_chi_rs.py) 的全部 56 项测试中与原 Python/Numba 路径 **100% 逐位一致（bit-for-bit identical）**；
  - `niggli_reduce_cell` 栈上零堆分配 `f64` 实现在 1,500 个随机剪切晶胞测试中取得 **1,500/1,500 逐位一致（max diff `0.000e+00`）**，高对称临界样本度规误差 $`\le 10^{-8}`$。
- **自动回退与运行期开关**：
  - 未安装 `_chi_rs`、遇到不支持的输入（如 `NaN` 晶胞或 `int16` payload）、或设置环境变量 `CHI_RS=0` 时，自动无缝回退至原始 Python / 延迟加载的 Numba 路径（Rust 路径下完全不导入 `numba`/`llvmlite`）。

#### 9.3 实测基准（可复现：`python chi-rs/bench.py`）

测试环境 / Host: Windows AMD64, 32 CPU threads, Python 3.13.18, NumPy 2.5.5, PyTorch 2.16.0+cpu（中位数耗时 / median ms）：

| 内核 / Kernel | 工作负载 / Workload | Python / Numba (ms) | Rust `_chi_rs` (ms) | 加速比 / Speedup | 一致性验证 / Parity |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `niggli_reduce_cell` (loop) | 1,000 sheared cells | 133.50 | 2.46 | **54.19×** | 1,500/1,500 bit-exact / metric $`\le 10^{-8}`$ |
| `niggli_reduce_cells_batch` (Rayon) | 1,000 sheared cells | 133.50 | 0.20 | **680.76×** | bit-exact vs single Rust |
| `pack_batch` (FFD + dense pack) | 20,215 atoms / 322 samples | 14.17 | 1.57 | **9.04×** | **bit-exact** |
| Cold epoch index (incl. JIT) | $`N = 2{,}000{,}000`$ | 1,145.32 | 14.54 | **78.79×** | **bit-exact** |
| `_shuffle_index_and_payload` (warm) | $`N = 2{,}000{,}000`$, `int32` | 17.14 | 8.81 | **1.94×** | **bit-exact** |
| `_greedy_offsets` (warm, compact) | $`N = 2{,}000{,}000`$, `min_atoms>0` | 6.26 | 2.25 | **2.78×** | **bit-exact** |
| `ToolkitBatchSampler._prepare_batches` | $`N = 500{,}000`$ inline | 66.26 | 43.32 | **1.53×** | **bit-exact** |

> 注：`_prepare_batches` 仅加速 1.53× 是因为剩余开销主要在 PyO3 将 `Vec<Vec<i64>>` 构造成数十万个 Python `int` 对象的 `list[list[int]]`（受限于上游接口返回类型）。

#### 9.4 端到端影响的诚实说明

**不夸大端到端收益**：在 32× B300 训练 1.62B Teacher 时，单步耗时约 300 ms，**GPU 端稠密 Transformer 前向与反传占据绝对主导**；且多进程 DataLoader 会把大部分 CPU 预处理与 GPU 计算异步重叠。因此 `chi-rs` **不会**让 GPU 满载时的端到端 step/s 翻倍。它的实际工程价值在于：(1) 显著降低宿主机 DataLoader worker 的 CPU 占用与 `pack_batch` / Niggli 约化尾延迟（避免高吞吐小模型如 Small/Medium 或 `canonical_cell: true` 下的喂料抖动）；(2) 彻底消除 epoch 索引冷启动时 ~1.1 s+ 的 Numba/LLVM 编译停顿；(3) 零改动任何模型浮点内核，保持训练轨迹与原版完全一致。

### EN

#### 9.1 Profiling First

Profiling the CPU data pipeline in `ASK-Berkeley/chi` identified four genuine CPU hotspots:
1. **`reader_common.niggli_reduce_cell`**: Pure-NumPy Python loop allocating tiny 3-vectors every iteration — **133.50 ms** per 1,000 sheared cells (~43 ms per 322-crystal batch when `canonical_cell: true`).
2. **`packing.pack_batch`**: FFD bin-packing plus a nested Python placement loop creating `torch.arange` slices per sample — **14.17 ms** per 20k-atom / 322-sample batch.
3. **`index_kernels.py`**: Upstream uses Numba `@njit`, which incurs **>1.1 s** cold import + LLVM JIT latency (`1,145.32 ms` at $`N = 2\text{M}`$) and leaves histogramming, payload scatter, and `min_atoms` compaction single-threaded.
4. **`ToolkitBatchSampler._prepare_batches`**: Pure-Python greedy loop taking **66.26 ms** for 500k inline samples.

#### 9.2 Rust Implementation, Bit-Identity & Automatic Fallback

`chi-rs/` compiles a PyO3 0.24 + Rayon native extension (`_chi_rs`) wired through `src/chi/_rust.py`:
- **Bit-for-bit parity**: `ffd_binpack`, `build_pack_layout` + vectorized tensor gather, `parallel_permutation`, `shuffle_index_and_payload` (parallel chunked histograms + prefix-sum scatter cursors preserve exact sequential bucket ordering), `greedy_offsets`, and `prepare_batches_greedy` are **100% bit-for-bit identical** to Python/Numba across all 56 tests in [`tests/test_chi_rs.py`](../tests/test_chi_rs.py). Stack-allocated `f64` `niggli_reduce_cell` achieves **1,500/1,500 bitwise equality** (`max_abs_diff = 0.0`) on random sheared triclinic lattices and metric parity $`\le 10^{-8}`$ on degenerate/high-symmetry boundaries.
- **Zero-risk fallback**: Missing `_chi_rs`, unsupported inputs (e.g., `NaN` cells, `int16` payload), or `CHI_RS=0` automatically falls back to pure Python / lazily imported Numba (zero `numba`/`llvmlite` import overhead on the Rust path).

#### 9.3 Reproducible Benchmarks (`python chi-rs/bench.py`)

See the benchmark table in Section 9.3 above (measured on Windows AMD64, 32 threads, Python 3.13.18, NumPy 2.5.5, PyTorch 2.16.0+cpu): **54.19×** single-cell Niggli (**680.76×** batched Rayon), **9.04×** `pack_batch`, **78.79×** cold epoch index build (eliminating >1.1 s Numba JIT), **1.94×** warm shuffle, **2.78×** warm greedy compaction, and **1.53×** inline `_prepare_batches` (where CPython `list[list[int]]` boxing dominates remaining time).

#### 9.4 Honest End-to-End Scope

**We do not exaggerate end-to-end speedups:** In steady-state training of the 1.62B Teacher (~300 ms/step on 32× B300), GPU Transformer compute dominates wall time and asynchronous DataLoader workers overlap most CPU preprocessing. `chi-rs` will not double GPU-bound step/s on the 1.62B model; rather, it cuts host CPU utilization and dataloader tail latency (especially for `canonical_cell: true` periodic runs and fast distilled Small/Medium students), eliminates >1.1 s cold Numba/LLVM JIT stalls during epoch index builds, and leaves every floating-point model kernel completely untouched.
