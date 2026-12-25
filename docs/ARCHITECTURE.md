# χ₀ (Chi) 架构深度解析 / Architecture Deep Dive

> [← 返回主页 / Back to README](../README.md) · 论文 / Paper: [arXiv:2612.35451](https://arxiv.org/abs/2612.35451) (CC BY 4.0) · 上游训练仓库 / Training Repo: [`ASK-Berkeley/chi`](https://github.com/ASK-Berkeley/chi) · 上游模型与内核 / Model & Kernels: [`nvalchemi-models`](https://github.com/EricZQu/nvalchemi-models/tree/chi-model) (`chi-model`, `uv.lock` pinned `1a9cd4d`)

本文档面向希望彻底理解 χ₀ 数学公式、双仓库代码实现、隐藏工程细节以及 CPU 热点 Rust 加速的开发者与研究者。每节均采用**先中文、后英文**结构。

**EN:** This document provides an end-to-end technical deep dive into χ₀'s mathematics, two-repository implementation (`ASK-Berkeley/chi` + `nvalchemi_models.models.chi`), paper-vs-code discrepancies, and our `chi-rs` Rust acceleration for CPU data-pipeline hotspots. Every section is presented in Chinese first, followed by English.

## 目录 / Table of Contents

- [1. 一页读懂论文 / One-Page Paper Summary](#1-一页读懂论文--one-page-paper-summary)
- [2. 论文 ↔ 代码对照 / Paper ↔ Code Cross-Reference](#2-论文--代码对照--paper--code-cross-reference)
- [3. 目录结构 / Repository Structure](#3-目录结构--repository-structure)
- [4. 一次迭代从头走到尾 / One Iteration End-to-End](#4-一次迭代从头走到尾--one-iteration-end-to-end)
- [5. 论文写的损失 vs 代码实际优化的损失 / Paper Loss vs Actual Code Loss](#5-论文写的损失-vs-代码实际优化的损失--paper-loss-vs-actual-code-loss)
- [6. 逐个组件拆解 / Component-by-Component Breakdown](#6-逐个组件拆解--component-by-component-breakdown)
- [7. 精读发现与勘误 / Careful-Read Findings & Errata](#7-精读发现与勘误--careful-read-findings--errata)
- [8. 性能剖析与 Rust 加速 (`chi-rs`) / Profiling & Rust Acceleration](#8-性能剖析与-rust-加速-chi-rs--profiling--rust-acceleration)

---

## 1. 一页读懂论文 / One-Page Paper Summary

### 中文

**核心问题**：传统机器学习原子间势（MLIP，如 NequIP、MACE、Equiformer、eSEN、UMA）依赖手工设计的邻域截断图、显式边特征和严格群等变张量积。这导致两个瓶颈：(1) 面对新化学体系或长程静电/自旋任务时往往需要重写架构；(2) 稀疏图 gather–scatter 与不规则邻居索引在现代 GPU Tensor Core 上算力利用率极低。

**χ₀ 的四大支柱**：

1. **无图（Graph-Free）+ 从数据中学习局域性**：主干是标准稠密 Transformer，**不存储显式边特征，也不预设固定邻居图**。每一层的注意力头平分为短程组（$`r_c \le 6\,\text{\AA}`$，含径向–角向门控与 19 维方向矩值向量，适用于所有体系）和长程组（$`r_c \le 30\,\text{\AA}`$，仅作用于非周期分子），通过可微的多项式包络 $`\varepsilon(d/r_c) = (1 - (d/r_c)^\alpha)^\beta`$ 让梯度反向传播到 $`(r_c, \alpha, \beta)`$，自动为不同层学出不同的感受野。
2. **用经验定律（Empirical Laws）指导数据与算力分配**：
   - **化学难度采样定律**：先在各子集等原子数配比下跑 100k 步，对每个子集的误差曲线拟合幂律并外推达到目标精度（现有最佳模型误差的一半）所需的步数，据此构建 **CommonChem**（5.43 亿结构、370 亿原子；ωB97M-V / PBE / RPBE 原始原子占比 20% / 31% / 49%，经难度加权后采样占比调整为 **61% / 15% / 24%**）。
   - **IsoFLOP 算力缩放定律**：在 $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs 上扫描 72M–3.3B 模型，抛物线极小值外推到 $`\mathcal{O}(10^{22})`$ FLOPs 预算得出最优点约 **1.6B**（分子偏好 1.5B，周期体系偏好 2.3B），从而确定 **1.62B Teacher** 规模；同时验证未显式写入损失的物理性质（旋转等变性余弦相似度、直接预测力场的守恒性）也随算力呈幂律提升。
3. **特征蒸馏与最快 1 小时轻量迁移**：从 1.62B Teacher 蒸馏出 Large（399M）、Medium（153M）、Small（74M）三个学生，在监督损失之外主要通过对齐最终层原子隐状态大幅拓展速度–精度帕累托前沿；并支持最快 1 小时（如 MatPES r2SCAN 为 5k 步；MAD-1.6 与无色散 ωB97M 为 100k 步）冻结主干 + 秩-16 LoRA / 独立输出头接入新泛函（r2SCAN、PBE+U、无色散 ωB97M）。
4. **硬件原生数值内核与十亿原子模拟**：全部计算以静态打包的稠密矩阵乘为主，训练在 32 张 NVIDIA B300 上达到 **35% MFU**（最高达 UMA 的 **50 倍**）；为在 bf16 Tensor Core 上恢复 fp32 级梯度力精度并实现 $`\sim 10^{-6}\text{ eV/atom/ps}`$ 的 NVE 能量守恒，设计了 3 分量 bf16 分解（线性层 `bf16x3`、注意力 `bf16x6`）的 CuTe 内核；配合空间域分解在单机架 72× GB300 NVL72 上完成 **10 亿原子液态水**模拟。

**核心成绩单（2026-12-16）**：
- **OMol25 榜单**：χ₀ T 平均排名 **1.7**（UMA-M-1.1 为 5.3，UMA-S-1.2 为 6.3），在同等模拟速度下能量 MAE 约为 UMA 的一半；χ₀ S 快近 10 倍且多任务更准。
- **催化与固液界面（OC25）**：伪溶剂化能误差相对 UMA 减半（51 vs 104 meV）；24 个显式水相表面断键 NEB 反应能垒 MAE **34.1 meV** vs UMA-S-1.2.1 **57.6 meV**（降低 40.7%，$`p = 0.0065`$）。
- **实验验证**：62 种有机液体与 16 种电解质 1 ns NPT 密度、X23b 分子晶体晶格能（OMol+D4rev 达 **0.95–1.02 kcal/mol**）与 MatCalc r2SCAN 材料基准均领先；论文同时坦诚指出：体相无机材料受限于数据多样性，所有模型离实验值仍有较大差距，且 Matbench Discovery 与 OMol25 弛豫榜单已接近参考 DFT 噪声上限。

### EN

**Problem:** Traditional machine-learned interatomic potentials (MLIPs—NequIP, MACE, Equiformer, eSEN, UMA) encode physics via hand-crafted neighbor graphs, explicit edge representations, and equivariant tensor products. This creates two bottlenecks: (1) adapting to new chemistries or long-range/spin/charge physics often requires architectural redesign, and (2) irregular sparse gather–scatter neighbor ops severely underutilize dense GPU Tensor Cores.

**Four Pillars of χ₀:**

1. **Graph-Free Architecture with Learned Locality:** The backbone is a dense Transformer with **no stored edge features and no fixed neighbor graph**. Each layer splits its attention heads evenly into short-range heads ($`r_c \le 6\,\text{\AA}`$, with a radial–angular gate and 19-monomial directional values, active on all systems) and long-range heads ($`r_c \le 30\,\text{\AA}`$, molecules only). Differentiable polynomial cutoffs $`\varepsilon(d/r_c) = (1 - (d/r_c)^\alpha)^\beta`$ propagate gradients into $`(r_c, \alpha, \beta)`$, letting each layer learn its own spatial receptive field from data.
2. **Empirical Laws for Data & Compute Allocation:**
   - *Chemistry Difficulty Sampling:* A 100k-step atom-balanced pilot run fits per-subset error power laws and extrapolates steps-to-target (half the error of the best baseline). This guides **CommonChem** (543M structures, 37B atoms): raw atom shares of 20% / 31% / 49% for ωB97M-V / PBE / RPBE become **61% / 15% / 24%** sampled atom shares.
   - *IsoFLOP Compute Scaling:* Sweeping 72M–3.3B models across $`C = 6ND \in [3\times 10^{19},\, 3\times 10^{21}]`$ FLOPs yields parabolic IsoFLOP curves whose minima extrapolate to **~1.6B** optimal parameters at $`\mathcal{O}(10^{22})`$ FLOPs (1.5B for molecules, 2.3B for periodic systems), setting the **1.62B Teacher**. Emergent rotational equivariance and force conservativeness also improve smoothly with scale despite not being directly optimized.
3. **Embedding Distillation & Lightweight Adaptation:** Distilling the 1.62B Teacher into Large (399M), Medium (153M), and Small (74M) students primarily by aligning final-layer atomic embeddings alongside supervised labels shifts the speed–accuracy Pareto frontier dramatically. Adding new levels of theory (r2SCAN via rank-16 LoRA, PBE+U, dispersion-free ωB97M) takes as little as 1 hour (5k steps for MatPES r2SCAN; 100k steps for MAD-1.6 / dispersion-free ωB97M) without touching base weights.
4. **Hardware-Native Kernels & Billion-Atom Scale:** Static-shape dense packing sustains **35% MFU** on 32 NVIDIA B300 GPUs (up to **50×** UMA's MFU). Custom CuTe kernels split fp32 activations into 3 bf16 limbs (`bf16x3` for linear layers, `bf16x6` for attention) to achieve fp32-grade conservative forces and $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE energy drift on bf16 Tensor Cores. Domain decomposition scales χ₀ to **1 billion atoms of water** on a single 72-GPU GB300 NVL72 rack.

**Headline Results (as of 2026-12-16):**
- **OMol25 leaderboard:** χ₀ T achieves **1.7** average rank (vs 5.3 for UMA-M-1.1 and 6.3 for UMA-S-1.2), halving energy MAE at equal speed; χ₀ S runs ~10× faster than UMA-1.2 while staying more accurate across benchmarks.
- **Catalysis (OC25):** Halves pseudo-solvation error vs UMA (51 vs 104 meV); cuts 24 solvated surface bond-cleavage NEB barrier MAE from **57.6 meV** (UMA-S-1.2.1) to **34.1 meV** (−40.7%, $`p = 0.0065`$).
- **Experimental benchmarks:** Strong agreement on 62 organic liquid densities, 16 electrolyte densities, X23b molecular crystal lattice energies (0.95–1.02 kcal/mol with OMol+D4rev), and MatCalc r2SCAN. The paper also emphasizes that bulk inorganic materials remain data-limited and relaxation benchmarks (Matbench Discovery and OMol25) are nearing reference-DFT noise floors.

---

## 2. 论文 ↔ 代码对照 / Paper ↔ Code Cross-Reference

### 中文

理解 χ₀ 代码的**第一关键点**：官方实现拆分在**两个仓库**中：
- **`ASK-Berkeley/chi`**（本仓库）：负责 Zarr 数据流、Niggli 约化、难度加权混合、分布式原子预算采样与静态打包、三阶段训练配方与损失函数、蒸馏/微调/导出脚本、以及推理封装（Toolkit / ASE / 色散加回）。
- **`EricZQu/nvalchemi-models`（`chi-model` 分支）**（`uv.lock` 锁定在 `1a9cd4d`，本文核验至 `7bc8e92`）：负责**全部核心模型数学与 GPU 内核**（`nvalchemi_models.models.chi` 与 `nvalchemi_models._kernels.fastf32`），包括几何矩嵌入、可学习包络注意力、方向值、堆叠多头输出、`bf16x6`/`bf16x3` CuTe 内核与多 GPU 域分解。

### EN

The **first key insight** when reading χ₀'s code is its **two-repository split**:
- **`ASK-Berkeley/chi`** (this repo): Zarr readers, Niggli reduction, CommonChem mixture & sampling, distributed atom-budget index & static packing, 3-stage training configs & losses, distillation/finetuning/export scripts, and inference wrappers (`ChiPotential`, `ChiToolkitModel`, `ChiCalculator`).
- **`EricZQu/nvalchemi-models` (`chi-model` branch)** (pinned at `1a9cd4d` in `uv.lock`; verified at `7bc8e92`): **all core model math and GPU kernels** (`nvalchemi_models.models.chi` and `nvalchemi_models._kernels.fastf32`), including displacement-moment embeddings, learned-cutoff attention, directional values, stacked heads, `bf16x6`/`bf16x3` CuTe kernels, and multi-GPU domain decomposition.

| 论文位置 / Paper Ref | 数学对象或机制 / Concept | `chi` 仓库位置 / `ASK-Berkeley/chi` | 上游 `nvalchemi-models` 位置 / `nvalchemi_models` |
| :--- | :--- | :--- | :--- |
| Sec. III.1, Eq. (1)–(4), App. B.2 | 注意力得分、多项式包络 $`\varepsilon(x)`$、平滑截断 $`t(d)`$、软钳位<br>Attention logits, polynomial envelope, cubic taper, soft clamps | `configs/chi/model/1.5B_list_gated.yaml`, `configs/chi/envelope_init/envelope_100k.json` | `models/chi/_layers/attention/cutoff.py`, `features.py`, `gate_clamp.py`, `list_attention.py` |
| App. B.1, Eq. (12)–(16) | 几何零阶/一阶矩嵌入（$`M=128`$, 6 Å & 30 Å）与元素嵌入<br>Zeroth/first displacement moments & element embedding | `configs/chi/model/1.5B_list_gated.yaml` | `models/chi/_geometry/disp_basis.py`, `moments.py`, `preprocess.py`, `models/chi/_network.py` (`ChiEmbedding`) |
| App. B.1, Eq. (17) | 全局电荷 $`Q`$ 与自旋 $`S`$ 嵌入（缺省自旋映射 `-100.0`）<br>Global charge & spin embedding (`0 -> -100.0` sentinel) | `src/chi/inference/potential.py`, `toolkit.py`, `ase_calculator.py` | `models/chi/_layers/_fairchem_charge_spin.py` (`charge_spin_embedding`), `models/chi/model.py` |
| App. B.2, Eq. (18)–(20) | Pre/Post RMSNorm、QK-RMSNorm、SwiGLU、19 维方向矩值 $`\mathbf{d}_i`$ <br>Pre/Post RMSNorm, QK-RMSNorm, SwiGLU, 19-monomial directional values | `configs/chi/model/1.5B_list_gated.yaml` | `models/chi/_network.py` (`ChiDecoderLayer`), `_layers/attention/features.py` (`dir_value_features`), `_layers/rmsnorm.py` |
| Sec. III.2, Eq. (5)–(10), App. B.3, C.3 | `arcsinh` 能量/力/应力压缩、fp64 求和、重原子加权 Eq. (21)、Mandel 应力<br>Target compression, fp64 sum, heavy-atom weight, Mandel stress | `src/chi/trainers/toolkit/stacked_loss.py`, `losses.py`, `configs/chi/supervision/*.yaml`, `data/stats/commonchemfull_f50_nod3.yaml` | `models/chi/_heads/stacked.py` (`BatchedHeadStack`, `extensive_energy_sum`, `head_down_mult`, `magnitude_asinh_compress`) |
| Sec. III.2, Table 7, App. C.1 | CommonChem 难度混合权重 $`w`$、$`f_{\max}`$ 过滤、SO(3) 旋转、Niggli 规范化<br>Difficulty mixture weights, `fmax` filter, SO(3) rotation, Niggli reduction | `configs/chi/data/mixture/{phase1,gradft}.yaml`, `src/chi/data/{multi_dataset,transforms,reader_common,packing,index_kernels,batch_sampler}.py` | `models/chi/_geometry/lattice_geom.py` (`wrap_shift`), `models/chi/_geometry/preprocess.py` (`lattice_pair_images`) |
| Sec. III.4, Eq. (11), App. C.4 | 最终层特征蒸馏（投影 $`W`$ + 归一化方差）与多学生联合蒸馏<br>Final-layer embedding distillation & multi-student joint training | `src/chi/distill/{distill,multi_student}.py`, `configs/chi/commonchem_distill_*.yaml` | `models/chi/_network.py` (`out["node_reps"]`), `models/chi/_training/build.py` (`node_representations`) |
| Sec. III.5, Fig. 11c–e | 3-limb fp32 拆分、`bf16x6` 注意力 / `bf16x3` (`bf16w`) 线性层 CuTe 内核<br>3-limb fp32 split, `bf16x6` attention & `bf16x3` linear CuTe kernels | `docs/precision.md`, `configs/chi/commonchem_gradft_high_precision.yaml` | `_kernels/fastf32/bf16x6/{decomposition,mma}.py`, `models/chi/_backends/cute/{attention/list_attention,gemm/six_term}.py` |
| Sec. III.5, Fig. 5 | 多 GPU 空间域分解（10 亿原子水滴）<br>Multi-GPU spatial domain decomposition (1B-atom water droplet) | `examples/dd.py` | `models/chi/domain_decomposition.py`, `_backends/cute/domain_decomposition/` |
| App. C.2, C.5, Table 8 | 三阶段训练、EMA、梯度尖峰跳过、QK-norm 权重衰减、LoRA / 新头微调<br>3-stage training, EMA, spike skipper, QK-norm WD, LoRA / new-slot FT | `configs/chi/commonchem*.yaml`, `src/chi/trainers/shared/{wd_policy,ema,features,envelope_init}.py`, `src/chi/finetune/*.py` | `models/chi/_layers/lora.py`, `_training/force_vjp.py` (`CompiledForceVjp`) |

---

## 3. 目录结构 / Repository Structure

### 中文 / EN

```text
chi/                                         # 本仓库 / This fork (ASK-Berkeley/chi)
├── README.md                                # 中英双语深度讲解主页 / Bilingual explainer README
├── docs/
│   ├── ARCHITECTURE.md                      # 本文档 / This architecture deep dive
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
│   ├── config/                              # runconfig, head_kinds, precision, finetune
│   ├── data/                                # ZarrReader, reader_common, multi_dataset, transforms (SO(3)),
│   │                                        # index_kernels, batch_sampler, packing
│   ├── distill/                             # distill.py (embedding distill), multi_student.py (joint M+S)
│   ├── finetune/                            # finetune.py, init.py, new_slot.py (LoRA / new LoT head)
│   ├── export/                              # safetensors export, release_slot cut, serving_metadata
│   ├── inference/                           # ChiPotential, ChiToolkitModel, ChiCalculator, dispersion/
│   └── trainers/
│       ├── shared/                          # wd_policy, ema, features (GradientSpikeSkipper), envelope_init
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
├── _kernels/fastf32/bf16x6/                 # split_fp32 (3-limb RNE) & 6-term Tensor Core MMA
└── models/chi/
    ├── _network.py                          # ChiForAtomisticsBase, ChiBackbone, ChiEmbedding, ChiDecoderLayer
    ├── _geometry/                           # disp_basis.py, lattice_geom.py, preprocess.py, moments.py
    ├── _layers/                             # _fairchem_charge_spin.py, lora.py, rmsnorm.py
    │   └── attention/                       # cutoff.py, features.py, gate_clamp.py, list_attention.py
    ├── _heads/stacked.py                    # BatchedHeadStack, extensive_energy_sum, magnitude_asinh_compress
    ├── _backends/cute/                      # list_attention, six_term GEMM, domain_decomposition
    └── _training/force_vjp.py               # CompiledForceVjp (model.routes.compiled_force_vjp)
```

---

## 4. 一次迭代从头走到尾 / One Iteration End-to-End

### 数据流全景图 / Full Step Pipeline

```mermaid
flowchart TD
    A["Zarr Store (CommonChem 543M structures)"] --> B["ZarrReader + Niggli canonicalize_cell (chi-rs)"]
    B --> C["MultiToolkitDataset (integer repeat w) + Random SO(3) Rotation"]
    C --> D["index_kernels / ToolkitBatchSampler (SplitMix64 + Greedy Budget, chi-rs)"]
    D --> E["pack_batch (fmax & nonfinite drop -> FFD -> Dense [P=58, 350], chi-rs)"]
    E --> F["data_preprocess (wrap_shift + lattice_pair_images)"]
    F --> G["DispBasisEmbedding (6 A & 30 A moments) + ChiEmbedding (Z, D_t, Q, S)"]
    G --> H["20x ChiDecoderLayer (12 Short-Range List + 12 Long-Range Dense + SwiGLU)"]
    H --> I["BatchedHeadStack (clamp[-6,6] -> sigma*sinh + mu -> fp64 sum)"]
    I --> J1["Stage 1: Direct E/F/S Heads"]
    I --> J2["Stage 2a: CompiledForceVjp | Stage 2b: Eager Autograd F, S"]
    J1 --> K["GroupLoss / BatchedLoss (+ distill_hidden_loss if student)"]
    J2 --> K
    K --> L["AdamW (wd_policy: 2D + QK-norm) -> Grad Clip 1.0 -> GradientSpikeSkipper -> EMA 0.999"]
```

### 中文：以 1.62B Teacher 单个训练步为例（逐张量形状追踪）

以 `commonchem_gradft.yaml` 为例（32× B300 GPU，每张卡每个微批次 `max_atoms_per_rank = 19,950`，打包上限 `max_atoms_per_pack = 350`；虽然配置文件第 64 行注释写了 `# 57 packs of 350 atoms per rank`，但 `runconfig.py` L130–131 在运行期按 `19950 // 350 + 1 = 58` 自动额外留 1 个余量包，因此实际固定形状为 `fixed_num_packs = 58`，全局每步有效原子约 $`32 \times 19{,}950 \approx 638{,}400`$）：

1. **磁盘读取与晶胞规范化**（`src/chi/data/zarr_reader.py`, `reader_common.py`）：
   - 直接从分片 Zarr 读取原子坐标 `positions [n, 3]`、原子序数 `atomic_numbers [n]`、`cell [1, 3, 3]`、`pbc [1, 3]`、`charge`、`spin`、`energy`、`forces`、`stress`、`fixed`。
   - **细节**：因为上游 toolkit 会把浮点字段强转为 fp32，总能量（可达数万 eV）在读取时被 bitcast 塞进 `int64` 的 `energy_bits` 偷渡过来，到 `packing.py:_physical_energy` 再 `view(torch.float64)` 还原为 fp64。
   - 当 `canonical_cell: true` 且 `pbc.all()` 时，调用 `niggli_reduce_cell`（Krivy–Gruber 1976 算法）将任意剪切/置换的晶胞约化为右手 Niggli 规范晶胞，防止模型把同一晶格的不同基矢误当成不同输入（分子和 slab 不动，非周期轴填充 300 Å 虚拟晶胞）。
2. **难度重采样与 SO(3) 增强**（`multi_dataset.py`, `transforms.py`）：
   - `MultiToolkitDataset` 按 Table 7 的整数权重 $`w`$ 虚拟重复各子集（零内存拷贝的虚拟索引映射），随后对每个样本施加均匀随机 $`R \in \mathrm{SO}(3)`$ 旋转，同步变换位置、晶胞、力与 3×3 应力张量。
3. **分布式原子预算采样**（`index_kernels.py`, `batch_sampler.py`）：
   - 预计算阶段用 **8192 桶 SplitMix64 并行洗牌**（`payload` 随桶顺序写出避免 70 亿级随机访存）+ 两遍贪心原子预算切分，输出紧凑 CSR `(flat_index, offsets)` 并 `mmap` 到 `/dev/shm` 供本节点全部 rank 共享；小规模或回退路径走 `ToolkitBatchSampler._prepare_batches`。
4. **静态形状 FFD 打包**（`packing.py:pack_batch`）：
   - 先剔除含 `NaN`/`Inf` 或超过 `fmax_filter`（OMat24: 50 eV/Å，OMC25/ODAC25: 20 eV/Å）的样本；
   - 再对保留样本执行**首次适应递减（First-Fit Decreasing, FFD）**装箱到固定形状 `[P=58, M=350]` 的稠密张量 `ChiBatch`（同时生成 `sample_id`、`atom_mask`、`packed_to_flat_index`、`flat_to_packed_index` 及按泛函路由的 `targets`）。静态形状确保每步算子图完全一致，可整图捕获 CUDA Graph。
5. **周期几何预处理**（`nvalchemi_models/.../_geometry/lattice_geom.py`, `preprocess.py`）：
   - `wrap_shift` 将周期原子折叠到基本晶胞，`lattice_pair_images` 为短程截断 $`r_{\max} = 6\,\text{\AA}`$ 枚举所有落在球内的周期像位移 $`\mathbf{r}_{ijL} = \mathbf{x}_j + L - \mathbf{x}_i`$。
6. **输入嵌入**（`_geometry/disp_basis.py`, `_network.py:ChiEmbedding`）：
   - 计算 6 Å 与 30 Å 两组 0 阶/1 阶位移矩（$`M=128`$ 径向基），经两层 MLP 得到几何向量 $`\mathbf{g}_i \in \mathbb{R}^{2048}`$；
   - 与元素查表 $`E_{Z_i}`$ 拼接投影并归一化后，加上数据集嵌入 $`D_t`$ 和全局电荷–自旋嵌入 $`\mathbf{c}`$，输出 $`\mathbf{h}^{(0)} \in \mathbb{R}^{58 \times 350 \times 2048}`$。
7. **20 层 Transformer 主干**（`_network.py:ChiDecoderLayer`）：
   - 每层 24 个头（每头 `head_dim = 128`，**注意力总宽 3072 > 隐层宽度 2048**）：前 12 头为短程 list 头（$`r_c \le 6\,\text{\AA}`$，带径向–角向门控 $`C_{ijL}`$ 与 19 维方向矩值 $`\mathbf{d}_i`$），后 12 头为长程 dense 头（$`r_c \le 30\,\text{\AA}`$，仅非周期分子生效）；
   - Pre-RMSNorm + Post-RMSNorm 包裹注意力与 `4d = 8192` 的 SwiGLU MLP；末端再做一次全局 RMSNorm，输出最终原子表征 $`\mathbf{h}^{(20)}`$（即 `out["node_reps"]`，蒸馏时学生对齐的正是这个张量）。
8. **堆叠多头与守恒力反传**（`_heads/stacked.py`, `_training/force_vjp.py`）：
   - 按 `dataset_id` 将原子路由至对应的泛函头（ωB97M-V / PBE / RPBE 等，隐层宽度 `2d = 4096`），下投影乘以 μP 风格缩放 `head_down_mult = 0.1`；
   - 每原子输出 $`\epsilon_i`$ 经硬钳位 $`[-6, 6]`$ 变换为 $`\sigma_d \sinh(\epsilon_i) + \mu_d`$ 后在 **fp64** 中按样本累加为扣除参考能后的物理能量 $`E_s`$（训练损失侧由 `BatchedTransform.normalize_targets` 实时扣除目标中的元素参考能，推理时再加回）；
   - Stage 1 直接头同时回归 $`(E, \mathbf{F}, \mathbf{S})`$；Stage 2a 通过 `CompiledForceVjp`（`model.routes.compiled_force_vjp: true`）对位置 $`\mathbf{r}`$ 与晶胞应变 $`\boldsymbol{\varepsilon}`$ 求一阶导得守恒力 $`\mathbf{F}_i = -\partial E / \partial \mathbf{r}_i`$ 与应力 $`\mathbf{S} = \frac{1}{V} \partial E / \partial \boldsymbol{\varepsilon}`$；而 Stage 2b（`commonchem_gradft_high_precision.yaml` L37–39）显式关闭 `compiled_force_vjp: false`，使用 eager autograd 以精确复现 `bf16w` 数值行为。
9. **损失、优化与稳定机制**（`stacked_loss.py`, `wd_policy.py`, `features.py`, `ema.py`）：
   - 计算能量、力、应力加权损失（详见第 5 节）；
   - `AdamW` 对 2D 权重矩阵**及 QK-RMSNorm 增益**施加 `0.01` 权重衰减；包络参数 $`(r_c, \alpha, \beta)`$ 使用独立 LR 调度（Stage 1 峰值 `1e-3`，Stage 2a 设为 `1e-12` 冻结）；
   - 全局梯度范数裁剪 `1.0`；`GradientSpikeSkipper` 检测异常梯度/损失尖峰并跳过更新；最后以衰减率 `0.999` 更新 EMA 权重。

### EN: Tracing One 1.62B Teacher Step Tensor-by-Tensor

Using `commonchem_gradft.yaml` (32× B300 GPUs, `max_atoms_per_rank = 19,950`, `max_atoms_per_pack = 350`; while L64's comment says `# 57 packs`, `runconfig.py` L130–131 adds one headroom pack so `fixed_num_packs = 19950 // 350 + 1 = 58`, global batch $`\approx 638{,}400`$ atoms):

1. **Disk Read & Cell Canonicalization (`zarr_reader.py`, `reader_common.py`)**: Reads sharded Zarr fields (`positions [n, 3]`, `atomic_numbers [n]`, `cell [1, 3, 3]`, `pbc [1, 3]`, `charge`, `spin`, targets, `fixed`). Because the toolkit casts float columns to fp32, total energies are smuggled as bitcast `int64` `energy_bits` and restored via `view(torch.float64)` in `packing.py:_physical_energy`. When `canonical_cell: true` and `pbc.all()`, Krivy–Gruber (1976) `niggli_reduce_cell` maps sheared/permuted crystal cells to a right-handed Niggli basis (molecules/slabs untouched; non-periodic axes padded to 300 Å).
2. **Difficulty Mixture & SO(3) Rotation (`multi_dataset.py`, `transforms.py`)**: Virtual integer repetition $`w`$ (zero-copy index mapping) followed by a uniform random $`R \in \mathrm{SO}(3)`$ applied jointly to positions, cells, forces, and 3×3 stresses.
3. **Distributed Atom-Budget Sampling (`index_kernels.py`, `batch_sampler.py`)**: 8192-bucket SplitMix64 parallel shuffle (carrying `natoms` sequentially to avoid multi-billion random gathers) + two-pass greedy CSR packing, `mmap`'d into `/dev/shm` once per node (or inline via `ToolkitBatchSampler._prepare_batches`).
4. **Static-Shape FFD Packing (`packing.py:pack_batch`)**: Drops non-finite and `fmax_filter`-exceeding frames (OMat24: 50 eV/Å; OMC25/ODAC25: 20 eV/Å), runs First-Fit Decreasing bin-packing into dense `[P=58, M=350]` `ChiBatch` tensors (`sample_id`, `atom_mask`, `packed_to_flat_index`, `flat_to_packed_index`, routed `targets`), enabling static CUDA Graph capture.
5. **Periodic Geometry Prep (`_geometry/lattice_geom.py`, `preprocess.py`)**: `wrap_shift` folds periodic coordinates; `lattice_pair_images` enumerates all lattice images within the short-range cap (6 Å).
6. **Input Embedding (`_geometry/disp_basis.py`, `_network.py:ChiEmbedding`)**: Computes 6 Å and 30 Å zeroth/first neighbor-density moments ($`M=128`$ Gaussians), projects through a 2-layer MLP into $`\mathbf{g}_i \in \mathbb{R}^{2048}`$, fuses with element table $`E_{Z_i}`$, and adds dataset embedding $`D_t`$ plus global charge–spin embedding $`\mathbf{c}`$ to form $`\mathbf{h}^{(0)} \in \mathbb{R}^{58 \times 350 \times 2048}`$.
7. **20× Transformer Layers (`_network.py:ChiDecoderLayer`)**: 24 heads × `head_dim = 128` (**attention width 3072 > hidden size 2048**): 12 short-range list heads ($`r_c \le 6\,\text{\AA}`$, with radial–angular gate $`C_{ijL}`$ and 19-monomial directional values $`\mathbf{d}_i`$) and 12 long-range dense heads ($`r_c \le 30\,\text{\AA}`$, molecules only), wrapped with Pre/Post RMSNorm and a `4d = 8192` SwiGLU MLP, followed by a final RMSNorm producing $`\mathbf{h}^{(20)}`$ (`out["node_reps"]`, the exact distillation target).
8. **Stacked Output Heads & Conservative Gradients (`_heads/stacked.py`, `_training/force_vjp.py`)**: Per-functional SwiGLU head (`2d = 4096`, `head_down_mult = 0.1`), clamping per-atom $`\epsilon_i \in [-6, 6]`$, applying $`\sigma_d \sinh(\epsilon_i) + \mu_d`$, and summing in **fp64** (element refs are subtracted loss-side via `BatchedTransform.normalize_targets` and added back at inference). Stage 1 regresses direct E/F/S; Stage 2a computes conservative $`\mathbf{F} = -\nabla_{\mathbf{r}} E`$ and stress $`\mathbf{S} = \frac{1}{V} \nabla_{\boldsymbol{\varepsilon}} E`$ via `CompiledForceVjp` (`compiled_force_vjp: true`), whereas Stage 2b disables it (`compiled_force_vjp: false`, eager autograd) to preserve `bf16w` numerics.
9. **Loss, Optimizer, Spike Skip & EMA (`stacked_loss.py`, `wd_policy.py`, `features.py`, `ema.py`)**: Weighted E/F/S loss (Section 5), `AdamW` with weight decay `0.01` on 2D weights **and QK-norm scales**, separate envelope LR schedule (`1e-3` in Stage 1, `1e-12` frozen in Stage 2a), grad clip `1.0`, `GradientSpikeSkipper`, and `0.999` EMA.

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

其中 $`\lvert \mathcal{B} \rvert`$ 为当前微批全部真实样本数（`sample_mask.sum()`），$`c_k^{E}`$ 为各泛函槽权重（ωB97M-V: 2.0，PBE: 0.5，RPBE: 1.0），$`N_s^{\text{heavy}} = \#\{i \in s : Z_i > 1\}`$；头部预测的 $`E_s`$ 本身是扣除参考能后的物理能量，而目标 $`E_s^{\text{DFT}}`$ 的元素参考能 $`\bar{e}_{d(s)}^{\text{ref}}`$ 在损失侧由 `BatchedTransform.normalize_targets` 扣除。

**EN:** Here $`\lvert \mathcal{B} \rvert`$ is the global real sample count (`sample_mask.sum()`), $`c_k^{E}`$ is the per-slot weight (ωB97M-V: 2.0, PBE: 0.5, RPBE: 1.0), and $`N_s^{\text{heavy}} = \#\{i \in s : Z_i > 1\}`$. The head directly predicts ref-subtracted energy $`E_s`$, while $`\bar{e}_{d(s)}^{\text{ref}}`$ is subtracted from $`E_s^{\text{DFT}}`$ loss-side in `BatchedTransform.normalize_targets`.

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

## 6. 逐个组件拆解 / Component-by-Component Breakdown

### 6.1 无图几何矩与化学嵌入 / Graph-Free Geometric & Chemical Embedding

#### 中文
在进入第一层 Transformer 前，`_network.py:ChiEmbedding` 与 `_geometry/disp_basis.py` 将每个原子 $`i`$ 的局部三维环境直接收缩为节点向量（**无任何边状态张量**）：
- **零阶与一阶位移矩**（Eq. 13–16）：对两组独立截断（短程 $`r_{\max} = 6\,\text{\AA}`$，长程 $`r_{\max} = 30\,\text{\AA}`$；每组 $`M = 128`$ 个等距高斯基函数，中心均匀分布在 $`[0,\, 0.8\,r_{\max}]`$，宽度等于网格步长）分别计算带可学习包络加权的邻居密度 $`n_{im}`$ 和加权位移向量 $`\mathbf{m}_{im} \in \mathbb{R}^3`$：
  - 标量分支：$`\mathbf{s}_i = W_s \log(1 + \mathbf{n}_i) \in \mathbb{R}^{512}`$；
  - 向量分支：$`V_i = W_v \mathbf{M}_i \in \mathbb{R}^{512 \times 3}`$（拉平为 1536 维）；
  - 两组拼接为 $`2 \times (512 + 1536) = 4096`$ 维（周期体系将 30 Å 组置零），经两层 SiLU MLP 映射至 $`d`$ 维 $`\mathbf{g}_i`$。
- **元素、数据集与电荷–自旋嵌入**（Eq. 12, 17）：
  - 元素查表 $`E \in \mathbb{R}^{110 \times d}`$ 与 $`\mathbf{g}_i`$ 分别 RMSNorm 后拼接，经 $`W_n \in \mathbb{R}^{d \times 2d}`$ + SiLU + RMSNorm 融合；
  - 加上按相同 DFT 设置共享的数据集嵌入 $`D_t`$（区分 VASP / ORCA / FHI-aims 等软件与网格设置）；
  - 全局电荷 $`Q`$ 与自旋 $`S`$ 经 `_fairchem_charge_spin.py:charge_spin_embedding` 投影后广播至所有原子。**隐藏细节**：该模块第 67 行将“未指定自旋”（值为 `0`）替换为哨兵值 **`-100.0`** 再做线性投影，使模型严格区分“无自旋标签的周期材料”与“闭壳单重态分子”；同时要注意 API 差异：`ChiModel._tensor_batch` 接收 `spin = 2S`（`0` 表示单重态并内部加 1 转多重度），而高层 `ChiToolkitModel` 与 `ChiCalculator` 直接接收**自旋多重度** `2S + 1`（`1` 表示单重态）。

#### EN
Before layer 0, `ChiEmbedding` and `DispBasisEmbedding` contract pairwise displacements directly into per-atom vectors with **zero stored edge tensors**:
- **Zeroth & first displacement moments** (Eqs. 13–16): Across two independent cutoff groups ($`r_{\max} = 6\,\text{\AA}`$ and $`30\,\text{\AA}`$, each with $`M = 128`$ Gaussians evenly spaced on $`[0,\, 0.8\,r_{\max}]`$ with width equal to grid spacing), each atom accumulates envelope-weighted density $`n_{im}`$ and displacement moment $`\mathbf{m}_{im} \in \mathbb{R}^3`$, linearly contracted to $`\mathbf{s}_i = W_s \log(1 + \mathbf{n}_i) \in \mathbb{R}^{512}`$ and $`V_i = W_v \mathbf{M}_i \in \mathbb{R}^{512 \times 3}`$ (flattened to 1,536 dims), concatenated across both groups (4,096 dims; 30 Å group zeroed on periodic inputs), and mapped by a 2-layer SiLU MLP to $`\mathbf{g}_i \in \mathbb{R}^d`$.
- **Element, dataset, and charge–spin embeddings** (Eqs. 12, 17): RMSNorm'd element lookup $`E_{Z_i}`$ ($`110 \times d`$) and $`\mathbf{g}_i`$ are concatenated, projected via $`W_n`$, activated with SiLU, RMSNorm'd, and summed with dataset vector $`D_t`$ (distinguishing VASP / ORCA / FHI-aims codes and numerical grids) and broadcast charge–spin vector $`\mathbf{c}`$ via `_fairchem_charge_spin.py:charge_spin_embedding`. **Subtle detail:** L67 maps unspecified spin `0` to sentinel **`-100.0`** before linear projection, separating unlabeled periodic slabs/bulk from closed-shell singlets. Note the API convention split: low-level `ChiModel._tensor_batch` expects `spin = 2S` (`0` = singlet, converted internally to `2S + 1`), whereas `ChiToolkitModel` and `ChiCalculator` expect spin multiplicity (`1` = singlet).

---

### 6.2 可学习局域性注意力与方向值 / Learned-Locality Attention & Directional Values

#### 中文
这是 χ₀ 最核心的创新。代码（`_layers/attention/cutoff.py`, `features.py`, `gate_clamp.py`）比论文 Eq. (1)–(4) 精密得多，其精确前向公式如下：

1. **多项式包络与参数化**：
   ```math
   \varepsilon(x) = \begin{cases} (1 - x^{\alpha})^{\beta}, & 0 \le x < 1 \\ 0, & x \ge 1 \end{cases}, \qquad x = \frac{d_{ijL}}{r_c}
   ```
   其中 $`\alpha, \beta`$ 通过 `softplus` 参数化并钳位到 **`[3.0, 9.0]`**（保证 $`C^2`$ 以上高阶光滑），$`r_c`$ 钳位到 $`[1.0, r_{\text{cap}}]`$（短程 $`r_{\text{cap}} = 6\,\text{\AA}`$，长程 $`r_{\text{cap}} = 30\,\text{\AA}`$）。
2. **三次 Hermite 平滑渐变窗（`cutoff_taper`）**：宽度 $`\delta = 0.5\,\text{\AA}`$，在 $`[r_c - 0.5,\, r_c]`$ 上 $`C^1`$ 地从 1 降到 0：
   ```math
   t(d; r_c, \delta) = 1 - (3u^2 - 2u^3), \qquad u = \operatorname{clip}\!\left(\frac{d - (r_c - \delta)}{\delta},\; 0,\; 1\right)
   ```
3. **非对称双软钳位（`gate_clamp.py`）**：
   - 内容打分 $`x_{ij} = \frac{\mathrm{N}(q_i) \cdot \mathrm{N}(k_j)}{\sqrt{d_h}}`$ 采用 **拐点 8、宽度 2** 的 $`C^1`$ 软上限（渐近 $`\pm 10`$）：
     ```math
     \operatorname{cap}_{8,2}(x) = \begin{cases} x, & \lvert x \rvert \le 8 \\ \operatorname{sign}(x)\!\left(8 + 2\tanh\!\left(\frac{\lvert x \rvert - 8}{2}\right)\right), & \lvert x \rvert > 8 \end{cases}
     ```
   - 径向–角向门控 $`C_{ijL}`$ 采用 **拐点 9、宽度 1** 的 $`C^1`$ 软上限（同样渐近 $`\pm 10`$）：
     ```math
     \operatorname{cap}_{9,1}(s) = \begin{cases} s, & \lvert s \rvert \le 9 \\ \operatorname{sign}(s)\!\left(9 + \tanh(\lvert s \rvert - 9)\right), & \lvert s \rvert > 9 \end{cases}
     ```
4. **短程（List）头精确注意力偏置与掩码**（$`m = -23`$）：
   - 径向–角向门控 $`C_{ijL}`$ 使用 4 个等距高斯壳（中心位于 `[0.75, 2.25, 3.75, 5.25]` Å，宽度 $`\sigma = 0.75\,\text{\AA}`$）与 16 个**未归一化**实立体谐波（$`\ell = 0,1,2,3`$）的直积共 64 个基函数，仅查询投影权重 $`W_u`$（`rad_q`）**零初始化**（`rad_k` 保持正态初始化，保证第一步梯度非零）；
   - 仅对落在截断球内的周期像（$`\varepsilon(d_{ijL}/r_c) > 0`$）求和：
     ```math
     w_{ijL} = \exp\!\Big(m\big(1 - \varepsilon(d_{ijL}/r_c)\big) + t(d_{ijL})\operatorname{cap}_{9,1}(C_{ijL})\Big), \qquad b_{ij} = \max\!\left(\log \sum_{L:\,\varepsilon > 0} w_{ijL},\; m\right)
     ```
   - 最终 logit 为 $`z_{ij} = t\!\left(\min_{L:\,\varepsilon > 0} d_{ijL}\right) \operatorname{cap}_{8,2}(x_{ij}) + b_{ij}`$；若原子对 $`(i, j)`$ 无任何周期像落在 $`r_c`$ 内，直接赋予硬掩码 **`-1e4`**（`LIST_HARD_MASK`），确保注意力权重严格归零，为大体系分块稀疏 $`\mathcal{O}(N)`$ 推理提供数学等价保证。
5. **长程（Dense）头**：无径向–角向门控 $`C_{ijL}`$、无方向值，在 $`d_{ij} < r_c`$ 时 $`z_{ij} = t(d_{ij})\operatorname{cap}_{8,2}(x_{ij}) + m(1 - \varepsilon(d_{ij}/r_c))`$，否则 `-1e4`；对周期体系直接屏蔽（除非推理时显式启用 `dense_periodic: image_sum`）。
6. **19 维方向值（`dir_value_features`, Eq. 20）**：
   - 每个短程头计算注意力加权的 1–3 阶笛卡尔单项式矩 $`\mathbf{d}_i = \sum_j a_{ij} \bar{\mathbf{p}}(\mathbf{r}_{ij})`$（3 个一次项 + 6 个二次项 + 10 个三次项 = 19 维，跨周期像用 $`w_{ijL}`$ 归一化加权平均）；
   - **代码细节**：10 个三次单项式乘以固定常数 **`1/36`**（`attn_dir_value_cubic_scale: 0.027777777777777776`）以平衡不同阶数幅值；在 GPU 内核中按对齐倍数 `DIR_VALUE_PAD = 8` 零填充至 **24 通道**（`ceil(19/8)*8 = 24`）以满足 16 字节对齐；零初始化矩阵 `dir_value_proj_weight` 将全部短程头拼接后的方向矩 `(P, N, h0 * 19)` 直接投影到 `hidden_size` 并加到 **`o_proj` 输出之后**。

#### EN
The exact forward math implemented in `cutoff.py`, `features.py`, and `gate_clamp.py` is substantially richer than the simplified summary in Paper Eqs. (1)–(4):

1. **Polynomial envelope & bounds:** $`\varepsilon(x) = (1 - x^\alpha)^\beta`$ for $`x = d_{ijL}/r_c < 1`$ (0 otherwise), with `softplus`-parameterized $`\alpha, \beta`$ clamped to **`[3.0, 9.0]`** and $`r_c \in [1.0, r_{\text{cap}}]`$ ($`r_{\text{cap}} = 6\,\text{\AA}`$ short-range, $`30\,\text{\AA}`$ long-range).
2. **Cubic Hermite taper (`cutoff_taper`):** $`t(d; r_c, 0.5) = 1 - (3u^2 - 2u^3)`$ smoothly decays from 1 to 0 over $`[r_c - 0.5\,\text{\AA},\, r_c]`$.
3. **Asymmetric $`C^1`$ soft clamps (`gate_clamp.py`):** Content logit $`x_{ij} = \mathrm{N}(q_i)\cdot\mathrm{N}(k_j)/\sqrt{d_h}`$ uses **knee 8, width 2** onto $`\pm 10`$ ($`\operatorname{cap}_{8,2}`$), whereas radial–angular gate $`C_{ijL}`$ uses **knee 9, width 1** onto $`\pm 10`$ ($`\operatorname{cap}_{9,1}`$).
4. **Short-range (list) bias & hard mask ($`m = -23`$):** $`C_{ijL}`$ crosses 4 Gaussian shells centered at `[0.75, 2.25, 3.75, 5.25]` Å ($`\sigma = 0.75\,\text{\AA}`$) with 16 **unnormalized** real solid harmonics ($`\ell \le 3`$) = 64 basis functions, with only `rad_q` ($`W_u`$) zero-initialized (`rad_k` keeps normal init for nonzero initial gradients). Only in-window images ($`\varepsilon > 0`$) enter $`b_{ij} = \max(\log \sum_{L:\,\varepsilon > 0} w_{ijL},\, m)`$, yielding $`z_{ij} = t(\min_{L:\,\varepsilon > 0} d_{ijL})\operatorname{cap}_{8,2}(x_{ij}) + b_{ij}`$; pairs with no in-window image receive hard mask **`-1e4`**, making attention vanish identically outside $`r_c`$ and enabling exact $`\mathcal{O}(N)`$ sparse tiled attention.
5. **Long-range (dense) heads:** No radial–angular gate and no directional values; $`z_{ij} = t(d_{ij})\operatorname{cap}_{8,2}(x_{ij}) + m(1 - \varepsilon(d_{ij}/r_c))`$ for $`d_{ij} < r_c`$, else `-1e4`; masked out for periodic systems (unless `dense_periodic: image_sum` is enabled).
6. **Directional values (`dir_value_features`, Eq. 20):** Attention-weighted moments of the 19 degree 1–3 Cartesian monomials (averaged over periodic images with $`w_{ijL}`$), with the **10 cubic monomials scaled by `1/36`** (`0.027777777777777776`) and zero-padded to **24 channels** (`DIR_VALUE_PAD = 8` alignment multiple: `ceil(19/8)*8 = 24`) in GPU kernels for 16-byte alignment; zero-initialized `dir_value_proj_weight` projects concatenated short-range moments `(P, N, h0 * 19)` directly into `hidden_size` and adds them **after `o_proj`**.

---

### 6.3 模型规模、多头路由与后置 LoRA / Model Family, Head Routing & Post-Hoc LoRA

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

### 6.4 硬件原生 `bf16x6` / `bf16x3` 高精度内核与十亿原子域分解 / `bf16x6` / `bf16x3` Kernels & Billion-Atom DD

#### 中文
在现代 GPU（H100 / B200 / B300）上，bf16 Tensor Core 吞吐远高于 fp32 CUDA Core，但纯 bf16 激活会让守恒梯度力误差放大约 3 个数量级并引发 NVE 能量漂移。χ₀ 在 `nvalchemi_models/_kernels/fastf32/bf16x6/` 中给出了极其优雅的数值解法：

1. **三段无损残差拆分（`decomposition.py:split_fp32`）**：任意 fp32 数 $`a`$ 经三次 round-to-nearest-even（RNE）残差投影精确拆成 3 个 bf16 分量：
   ```math
   a_0 = \operatorname{bf16}(a), \qquad a_1 = \operatorname{bf16}(a - a_0), \qquad a_2 = \operatorname{bf16}(a - a_0 - a_1)
   ```
   因为每个 bf16 提供 8 位有效尾数（含隐含 1），3 个分量可覆盖全部 24 位 fp32 尾数（$`a = a_0 + a_1 + a_2`$ 精确表示）。
2. **注意力矩阵乘 `bf16x6`（`bf16x6/mma.py` L29–82）**：两个 3-limb fp32 数的完全乘积有 $`3 \times 3 = 9`$ 项。代码**保留最大的 6 项、舍弃最小的 3 项**（$`a_2 b_1,\, a_1 b_2,\, a_2 b_2`$），并**严格按从小到大顺序累加**到 fp32 累加器中以最小化舍入误差：
   ```math
   a \cdot b \approx \underbrace{(a_2 b_0 + a_1 b_1 + a_0 b_2)}_{\text{order } 2^{-16}} + \underbrace{(a_1 b_0 + a_0 b_1)}_{\text{order } 2^{-8}} + \underbrace{a_0 b_0}_{\text{order } 1}
   ```
   > **勘误提示**：论文 Fig. 11d 图注误写为 *"drop 6 of the 9 operations"*，实际正文 Sec. III.5 与 `mma.py` 均是 **保留 6 项、丢弃 3 项**（详见第 7 节）。
3. **线性层 `bf16x3`（`linear_gemm_impl: bf16w`）**：权重本身保持单个 bf16（$`W = w_0`$），仅激活做 3-limb 拆分，因此每个线性层只需 **3 次 bf16 Tensor Core GEMM**（$`a_2 w_0 + a_1 w_0 + a_0 w_0`$），而在嵌入读取与输出头关键位置仍使用 `six_term`（`bf16x6`）。该高精度模式在 NVE 模拟中实现 $`\sim 10^{-6}\text{ eV/atom/ps}`$ 能量漂移；不需要严格守恒时切换默认 bf16 模式可再提速 12%–90%。
4. **十亿原子空间域分解（`domain_decomposition.py`）**：因注意力在 $`r_c`$ 外精确为零，大体系先按空间网格做局部块稀疏 $`\mathcal{O}(N)`$ 注意力，超单卡显存后通过 ALCHEMI Toolkit 在多 GPU 间做空间分区与 Halo 通信，在 72 卡 GB300 NVL72 上以约 1,400 万原子/卡完成 **10 亿原子水滴（直径 ~267 nm）** 动力学模拟。

#### EN
On modern GPUs (H100 / B200 / B300), bf16 Tensor Cores vastly outpace fp32 cores, yet plain bf16 activations inflate conservative force noise by ~3 orders of magnitude and cause NVE energy drift. `_kernels/fastf32/bf16x6/` resolves this cleanly:

1. **Exact 3-limb RNE decomposition (`decomposition.py:split_fp32`)**: Each fp32 scalar $`a`$ splits via three round-to-nearest-even residual casts into $`a_0 = \operatorname{bf16}(a)`$, $`a_1 = \operatorname{bf16}(a - a_0)`$, $`a_2 = \operatorname{bf16}(a - a_0 - a_1)`$, covering all 24 fp32 significand bits ($`a = a_0 + a_1 + a_2`$).
2. **`bf16x6` attention (`bf16x6/mma.py` L29–82)**: Of the 9 pairwise products, the kernel **keeps the 6 largest terms and drops the 3 smallest** ($`a_2 b_1,\, a_1 b_2,\, a_2 b_2`$), accumulating strictly **smallest-to-largest** into fp32: $`(a_2 b_0 + a_1 b_1 + a_0 b_2) + (a_1 b_0 + a_0 b_1) + a_0 b_0`$. *(Erratum: Fig. 11d caption erroneously says "drop 6 of 9"; see Section 7.)*
3. **`bf16x3` (`bf16w`) decoder linear layers**: Weights stay single-bf16 ($`w_0`$) while activations use all 3 limbs, requiring only **3 bf16 Tensor Core GEMMs** per linear layer (output heads & embedding readouts still use `six_term`). This achieves fp32-grade forces and $`\sim 10^{-6}\text{ eV/atom/ps}`$ NVE drift; standard bf16 mode runs 12%–90% faster when strict NVE conservation isn't needed.
4. **Billion-atom domain decomposition (`domain_decomposition.py`)**: Because attention vanishes identically outside $`r_c`$, large systems switch to exact $`\mathcal{O}(N)`$ block-sparse attention and multi-GPU spatial partitioning with halo exchange via ALCHEMI Toolkit, reaching **1B water atoms** (~14M atoms/GPU, ~267 nm droplet) on one 72-GPU GB300 NVL72 rack.

---

## 7. 精读发现与勘误 / Careful-Read Findings & Errata

以下 10 项均为直接核对论文原文（`arXiv:2612.35451`）、`ASK-Berkeley/chi` 与 `nvalchemi-models@chi-model` 一手源码后确认的事实（每条均附中英双语说明与精确文件行号）：

**EN:** All 10 findings below are verified directly against `arXiv:2612.35451`, `ASK-Berkeley/chi`, and `nvalchemi-models@chi-model` with exact file/line provenance:

| # | 类别 / Type | 论文表述 / Paper Statement | 代码与配置实情 / Ground Truth in Code & Configs |
| :-: | :--- | :--- | :--- |
| 1 | **论文印错**<br>Paper Erratum | **Fig. 11d 图注**：*"drop 6 of the 9 operations (keeping only high-high, and high-low computations)"*（误写为丢 6 留 3）<br>Fig. 11d caption claims *"drop 6 of the 9"* | **正文 Sec. III.5** 写的是 *"the six largest of the nine pairwise products"*；上游内核 `bf16x6/mma.py` L29–82 与 `list_attention.py` (`kernel_precision: six_term`) 确认是 **保留 6 项、丢弃 3 项**。<br>Sec. III.5 & `bf16x6/mma.py` L29–82 confirm **keep 6, drop 3**; Fig. 11d caption swapped the two. |
| 2 | **论文 vs 配置差异**<br>Paper vs Config | **App. C.4**：*"adding the feature-matching term of Equation 11 with weight $`\lambda = 10`$ in both phases"*<br>App. C.4 states $`\lambda = 10`$ in both phases | `configs/chi/commonchem_distill_base.yaml` L167、`large.yaml` L26、`small_mid.yaml` **L25** 中 **Phase 1（直接蒸馏）为 `coef: 100`**；仅 Phase 2（`*_grad.yaml`）为 `coef: 10`。且 `distill.py` L437–441 对分母方差做 `detach()` 并加 `1e-6`。<br>Phase 1 YAML uses `coef: 100` (10× higher); only Phase 2 uses `coef: 10`. `distill.py` L437–441 detaches variance with `+ 1e-6`. |
| 3 | **隐藏第三阶段**<br>Undocumented Stage | **App. C.2 & Table 8** 仅描述 2 个阶段：2M 直接预训练 + 1M 守恒微调<br>Table 8 lists only 2 stages (2M direct + 1M conservative) | 配置实际有 **3 个阶段**：Stage 1 (`commonchem.yaml`) → Stage 2a (`commonchem_gradft.yaml`, `compiled_force_vjp: true`) → **Stage 2b (`commonchem_gradft_high_precision.yaml`)**：20,000 步高精度精调（`six_term` + `bf16w`, `compiled_force_vjp: false`, `bf16_backbone: false`, `tf32: false`, `cublas_emulate_fp32: true`, 线性 LR `1e-6 -> 0`）。<br>Adds a 20k-step Stage 2b in `six_term` + `bf16w` with eager autograd (`compiled_force_vjp: false`) and linear LR `1e-6 -> 0`. |
| 4 | **未记录的应力度量**<br>Undocumented Metric | **App. C.3**：称应力损失为 6 个 Voigt 分量的欧氏范数<br>App. C.3 describes Euclidean norm over 6 Voigt components | `src/chi/trainers/toolkit/stacked_loss.py` L188–213, L343 在守恒阶段先执行 `voigt6_to_mandel`（非对角乘 $`\sqrt{2}`$）再求 L2 范数，严格等于旋转不变 Frobenius 范数 $`\lVert \mathbf{S} \rVert_F`$；仅直接阶段用非旋转不变 Voigt-6 `arcsinh`。<br>Conservative stage applies `voigt6_to_mandel` (exact rotation-invariant $`\lVert \mathbf{S} \rVert_F`$); direct stage uses component-wise `arcsinh` Voigt-6. |
| 5 | **包络热启与冻结**<br>Envelope Init & Freeze | **Sec. II.4, App. B.2 & App. C.2**：称截断初始化在 5 Å、守恒阶段“冻结包络”<br>Paper states 5 Å init and frozen envelopes in conservative FT | `commonchem.yaml` L87 第 0 步载入 100k 先导实验导出的 `envelope_100k.json`（长程组初值已在 `[3.97, 29.0]` Å，位移嵌入为 `3.633` / `4.285` Å）；$`\alpha, \beta`$ 钳位 `[3.0, 9.0]`；守恒阶段通过 `training/gradft.yaml` L86 设 `peak_lr: 1e-12` 实现等效冻结。<br>`commonchem.yaml` L87 warm-starts from `envelope_100k.json` (`[3.97, 29.0]` Å); $`\alpha, \beta \in [3.0, 9.0]`; conservative freezes via `peak_lr: 1e-12`. |
| 6 | **非对称钳位与三次项缩放**<br>Clamps & Cubic Scale | **App. B.2**：笼统称内容得分与门控均软钳位到 $`[-10, 10]`$，方向值为 19 维 1–3 阶单项式<br>App. B.2 says both clamp to $`[-10, 10]`$ with 19 monomials | `gate_clamp.py` 与 `cutoff.py` 对 $`q\cdot k`$ 用 **拐点 8 / 宽 2**，对 $`C_{ijL}`$ 用 **拐点 9 / 宽 1**；`features.py` 将 10 个三次单项式乘以 **`1/36`**，并按 `DIR_VALUE_PAD = 8` 对齐至 **24 通道**，投影后加在 `o_proj` 之后。<br>Asymmetric clamps: knee 8/width 2 on $`q\cdot k`$ vs knee 9/width 1 on $`C_{ijL}`$; cubic monomials scaled by `1/36`, aligned to 24 channels, added post-`o_proj`. |
| 7 | **注意力宽 > 隐宽与 μP 头缩放**<br>Attn Width & Head Scale | **Table 6** 仅列隐宽与头数，未提示注意力投影扩大了通道<br>Table 6 lists hidden width & head count without noting expansion | Teacher 隐宽 2048 但 $`24 \times 128 = \mathbf{3072}`$（Large: 1280→2048，Small: 768→1024）；`_heads/stacked.py` L118–128 对输出头下投影乘以 `head_down_mult = 0.1`（$`0.1 \times 4096 / I`$）。<br>Attention width exceeds hidden size (3072 vs 2048 in Teacher); head down-proj scales by `0.1 * 4096 / I`. |
| 8 | **QK-Norm 权重衰减**<br>QK-Norm WD | **App. C.2**：称仅对权重矩阵施加 0.01 权重衰减<br>App. C.2 says 0.01 WD on weight matrices only | `commonchem.yaml` L85 + `src/chi/trainers/shared/wd_policy.py` 配置 `norms: qk`，对 **QK-RMSNorm 的 1D 缩放参数同样施加 0.01 权重衰减**。<br>`wd_policy` sets `norms: qk`, decaying 1D QK-RMSNorm scales alongside 2D matrices. |
| 9 | **自旋哨兵与 API 约定**<br>Spin Sentinel & API | **App. B.1**：提到缺省自旋使用专用占位符（App. C.1 则写默认单重态）<br>App. B.1 notes a sentinel for missing spin | `_fairchem_charge_spin.py` L67 将 `0` 映射为 **`-100.0`**；低层 `ChiModel._tensor_batch` 接受 `spin = 2S`（0=单重态），高层 `ChiToolkitModel` / `ChiCalculator` 接受多重度 `2S + 1`（1=单重态）。<br>Sentinel `0 -> -100.0`; `ChiModel` expects `2S` (0=singlet) while `ChiToolkitModel`/`ChiCalculator` expect `2S + 1` (1=singlet). |
| 10 | **代码重复定义**<br>Duplicate Definitions | — | `src/chi/trainers/toolkit/main.py` 在 L263–311 与 L314–361 连续两次功能重复定义了 `_EvalOnlyDone`、`_EvalOnlyHook`、`_EvalDiagRecorder` 和 `_compose_batch_callbacks`（后一份覆盖前一份）。<br>Four eval helper definitions are duplicated back-to-back at `main.py` L263–311 and L314–361 (second shadows first). |

---

## 8. 性能剖析与 Rust 加速 (`chi-rs`) / Profiling & Rust Acceleration

### 中文

#### 8.1 性能剖析（先测再改）

对 `ASK-Berkeley/chi` 纯 CPU 数据管线做系统剖析后，我们锁定了 4 个真实的 CPU 热点：
1. **`reader_common.niggli_reduce_cell`**：纯 NumPy 逐行 Python 循环实现 Krivy–Gruber 算法，每次调用产生大量小数组临时分配；1,000 个剪切晶胞耗时 **133.50 ms**（单晶胞约 133 µs；启用 `canonical_cell: true` 时单个 322 样本周期微批仅约化就要花 ~43 ms）。
2. **`packing.pack_batch`**：FFD 排序 + 双重 Python 切片循环（`for pack_idx ... for sample_idx ...`）逐样本构造 `torch.arange` 并写入稠密张量；单个 20k 原子 / 322 样本微批耗时 **14.17 ms**。
3. **`index_kernels.py`**：虽然原仓库已用 Numba `@njit` 优化 8192 桶 SplitMix64 洗牌与贪心偏移切分，但首次冷启动导入与 LLVM 编译耗时超过 **1.1 秒**（`1,145.32 ms` @ $`N = 2\text{M}`$），且其中 `_counts_to_offsets_jit`、`_scatter_payload_jit` 和 `min_atoms` 压缩段都是单线程串行执行。
4. **`ToolkitBatchSampler._prepare_batches`**：当无共享索引缓存时，纯 Python 贪心切分循环处理 50 万样本需 **66.26 ms**。

#### 8.2 Rust 实现与安全边界

我们在 `chi-rs/` 下实现了 PyO3 0.24 + Rayon 原生扩展 `_chi_rs`，通过 `src/chi/_rust.py` 透明接入上述四个热点：
- **严格数值与逐位一致**：
  - `ffd_binpack`、`build_pack_layout`（+ PyTorch 向量化 gather 替代双重 Python 循环）、`parallel_permutation`、`shuffle_index_and_payload`（通过分块并行直方图 + 前缀和写偏移，在多线程并行下保持与原串行 scatter **100% 逐位一致**）、`greedy_offsets` 与 `prepare_batches_greedy` 在 [`tests/test_chi_rs.py`](../tests/test_chi_rs.py) 的全部 56 项测试中与原 Python/Numba 路径 **100% 逐位一致（bit-for-bit identical）**；
  - `niggli_reduce_cell` 栈上零堆分配 `f64` 实现在 1,500 个随机剪切晶胞测试中取得 **1,500/1,500 逐位一致（max diff `0.000e+00`）**，高对称临界样本度规误差 $`\le 10^{-8}`$。
- **自动回退与运行期开关**：
  - 未安装 `_chi_rs`、遇到不支持的输入（如 `NaN` 晶胞或 `int16` payload）、或设置环境变量 `CHI_RS=0` 时，自动无缝回退至原始 Python / 延迟加载的 Numba 路径（Rust 路径下完全不导入 `numba`/`llvmlite`）。

#### 8.3 实测基准（可复现：`python chi-rs/bench.py`）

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

#### 8.4 端到端影响的诚实说明

**不夸大端到端收益**：在 32× B300 训练 1.62B Teacher 时，单步耗时约 300 ms，**GPU 端稠密 Transformer 前向与反传占据绝对主导**；且多进程 DataLoader 会把大部分 CPU 预处理与 GPU 计算异步重叠。因此 `chi-rs` **不会**让 GPU 满载时的端到端 step/s 翻倍。它的实际工程价值在于：(1) 显著降低宿主机 DataLoader worker 的 CPU 占用与 `pack_batch` / Niggli 约化尾延迟（避免高吞吐小模型如 Small/Medium 或 `canonical_cell: true` 下的喂料抖动）；(2) 彻底消除 epoch 索引冷启动时 ~1.1s+ 的 Numba/LLVM 编译停顿；(3) 零改动任何模型浮点内核，保持训练轨迹与原版完全一致。

### EN

#### 8.1 Profiling First

Profiling the CPU data pipeline in `ASK-Berkeley/chi` identified four genuine CPU hotspots:
1. **`reader_common.niggli_reduce_cell`**: Pure-NumPy Python loop allocating tiny 3-vectors every iteration — **133.50 ms** per 1,000 sheared cells (~43 ms per 322-crystal batch when `canonical_cell: true`).
2. **`packing.pack_batch`**: FFD bin-packing plus a nested Python placement loop creating `torch.arange` slices per sample — **14.17 ms** per 20k-atom / 322-sample batch.
3. **`index_kernels.py`**: Upstream uses Numba `@njit`, which incurs **>1.1 s** cold import + LLVM JIT latency (`1,145.32 ms` at $`N = 2\text{M}`$) and leaves histogramming, payload scatter, and `min_atoms` compaction single-threaded.
4. **`ToolkitBatchSampler._prepare_batches`**: Pure-Python greedy loop taking **66.26 ms** for 500k inline samples.

#### 8.2 Rust Implementation, Bit-Identity & Automatic Fallback

`chi-rs/` compiles a PyO3 0.24 + Rayon native extension (`_chi_rs`) wired through `src/chi/_rust.py`:
- **Bit-for-bit parity**: `ffd_binpack`, `build_pack_layout` + vectorized tensor gather, `parallel_permutation`, `shuffle_index_and_payload` (parallel chunked histograms + prefix-sum scatter cursors preserve exact sequential bucket ordering), `greedy_offsets`, and `prepare_batches_greedy` are **100% bit-for-bit identical** to Python/Numba across all 56 tests in [`tests/test_chi_rs.py`](../tests/test_chi_rs.py). Stack-allocated `f64` `niggli_reduce_cell` achieves **1,500/1,500 bitwise equality** (`max_abs_diff = 0.0`) on random sheared triclinic lattices and metric parity $`\le 10^{-8}`$ on degenerate/high-symmetry boundaries.
- **Zero-risk fallback**: Missing `_chi_rs`, unsupported inputs (e.g., `NaN` cells, `int16` payload), or `CHI_RS=0` automatically falls back to pure Python / lazily imported Numba (zero `numba`/`llvmlite` import overhead on the Rust path).

#### 8.3 Reproducible Benchmarks (`python chi-rs/bench.py`)

See the benchmark table in Section 8.3 above (measured on Windows AMD64, 32 threads, Python 3.13.18, NumPy 2.5.5, PyTorch 2.16.0+cpu): **54.19×** single-cell Niggli (**680.76×** batched Rayon), **9.04×** `pack_batch`, **78.79×** cold epoch index build (eliminating ~1.1s+ Numba JIT), **1.94×** warm shuffle, **2.78×** warm greedy compaction, and **1.53×** inline `_prepare_batches` (where CPython `list[list[int]]` boxing dominates remaining time).

#### 8.4 Honest End-to-End Scope

**We do not exaggerate end-to-end speedups:** In steady-state training of the 1.62B Teacher (~300 ms/step on 32× B300), GPU Transformer compute dominates wall time and asynchronous DataLoader workers overlap most CPU preprocessing. `chi-rs` will not double GPU-bound step/s on the 1.62B model; rather, it cuts host CPU utilization and dataloader tail latency (especially for `canonical_cell: true` periodic runs and fast distilled Small/Medium students), eliminates ~1.1s+ cold Numba/LLVM JIT stalls during epoch index builds, and leaves every floating-point model kernel completely untouched.
