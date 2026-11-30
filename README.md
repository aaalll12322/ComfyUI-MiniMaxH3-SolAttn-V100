# ComfyUI-MiniMaxH3-SolAttn-V100

**MiniMax H3 在 V100（sm_70）上的注意力稀疏加速 · ComfyUI 自定义节点 · `v1.3.0`**

[English](README_EN.md) ｜ [效果](#效果速览) ｜ [安装](#安装) ｜ [参数](#参数说明) ｜ [SLA 节点](#sla-top-k-v100-节点) ｜ [性能与验证](#性能与验证) ｜ [版本历史](#版本历史)

> **AI 辅助开发声明**：本项目由作者借助 AI 助手（DeepSeek-V4-Flash）完成开发，作者本人无计算机专业背景，代码与文档均由 AI 辅助编写。项目按 MIT 协议以现状分享；使用中如有问题，欢迎提 Issue。

---

## 效果速览

V100 上跑 MiniMax H3，两个瓶颈：attention 占每步 ~79% 时间；fp16 计算会 NaN（激活峰值 50 万）。本插件把两件事一起解决。

| 方案 | 480p/10s | 960×544/5s | 1280×736/4s | 画质 |
|---|---|---|---|---|
| 纯 FP16Safe（基线） | 71-74 s/步 | 33 s/步 | — | 正常 |
| **Sol-Attn（默认 tau=0.75, topk=32）** | **43 s/步** | **24 s/步** | **44 s/步** | 肉眼 ≈ dense |
| **SLA Top-K（+ SLA LoRA, 0.85）** | **41 s/步** | **20 s/步** | **38 s/步** | 肉眼 ≈ dense，音频正常 |

两个节点**互斥**，同一 MODEL 只挂一个：

- **Sol-Attn (V100)**：阈值路由（keep-or-drop），**无需训练、无需配套 LoRA**，直接替换原节点即用。
- **SLA Top-K (V100)**：top-K 块稀疏，需配 lightx2v **Minimax-h3-Turbo-SLA LoRA**（4 步蒸馏）。密度更低（15-19%），长序列再快 15-17%。

---

## 安装

### 1. 放插件

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100.git
```

### 2. 放 kernel（**必须**，否则节点报错）

仓库内不放二进制，从 [Releases](../../releases) 下载对应平台的一份，放到插件根目录：

| 平台 | 文件 | 大小 | MD5 |
|---|---|---|---|
| Windows · Python 3.12 | `comfy_v100_solattn_cuda.cp312-win_amd64.v1.3.0.pyd` | 908,288 B | `3c7e49ab833be408c078ec13f90681dc` |
| Linux · Python 3.12 | `comfy_v100_solattn_cuda.cpython-312-x86_64-linux-gnu.v1.3.0.so` | 918,376 B | `a0730d4da1a21435577d1738ace69a3e` |

文件名保持 `comfy_v100_solattn_cuda*` 前缀即可，加载器按平台自动匹配 `.pyd` / `.so`（版本号可以留着，不影响加载）。

**自行编译**（其他 Python 版本 / 想自己出二进制）：

```bash
# Windows（MSVC + CUDA Toolkit + Windows SDK）
cd native && python setup.py build_ext --inplace

# Linux（GCC + CUDA Toolkit 12.x + python3-dev + ninja）
cd native && CUDA_HOME=/usr/local/cuda-12.8 MAX_JOBS=8 python setup_linux.py build_ext --inplace
# 产物已自动 strip，复制到插件根目录
```

### 3. 重启 ComfyUI

依赖：ComfyUI（含 `comfy/ldm/minimax`，PR #15224）｜ NVIDIA **V100（sm_70）**，其他架构启动报错 ｜ **无额外 Python 包、无额外插件**（FP16Safe 内嵌在 `fp16safe.py`）。

---

## 使用

```
H3 模型 ──> Sol-Attn (V100) ──> 采样器（KSampler 等）
```

单节点同时完成 fp16 安全 + 稀疏，**不需要**再串 FP16Safe 节点。

### 参数说明

| 参数 | 默认 | 说明 |
|---|---|---|
| `fp16_safe` | true | 内嵌 FP16Safe（prescale /16 + 熔断 + fp32 重跑兜底）。关闭需另有 fp16 安全措施 |
| `tau` | 0.75 | 路由阈值 β，越大越稀疏。0.75 ≈ 40% 密度（质量 ≈ dense，推荐）；1.0 ≈ 26% 密度（更快，高动态/文字会掉质量） |
| `start_percent` | 0.2 | 进度低于此比例走 dense（turbo 4 步下第一步自然 dense） |
| `end_percent` | 0.9 | 进度高于此比例走 dense（尾部 10% 保真）；1.0 = 不启用，最快 |
| `min_tokens` | 1024 | 序列短于此数不走稀疏 |
| `dense_blocks` | `"0-1,-1"` | 保持 dense 的 transformer 块，`"0-2,-1"` = 前三层 + 最后一层 |
| `h3_prefix_tokens` | 1024 | KV sink 保底。**保持默认，与序列长度无关**；控制台 `S=...` 是序列长度，**勿设为 ≈S**（会导致末尾几帧崩坏） |
| `topk_blocks` | 32 | 每行保底块数：阈值路由会漏掉高动态块的 key（手/边缘丢失），topk 强制保留分数最高 K 块。0 = 关闭 |
| `debug_nan` / `profile` | false | 透传 FP16Safe 的 NaN 检测 / 耗时统计 |

### 推荐配置

- **默认即推荐**：`tau=0.75, topk_blocks=32, start_percent=0.2, end_percent=0.9, dense_blocks="0-1,-1"` → 480p/10s 43s/步、960×544/5s 24s/步
- **速度优先**：`tau=1.0, topk_blocks=16`（画质需自行确认）
- **极致质量**：`topk_blocks=64`（动态/文字最稳，速度明显变慢）
- **保守**：`dense_blocks="0-2,-1"` 或 `end_percent=0.8`
- **小分辨率（≤608）**：attention 占比低，收益小，建议不用本插件

---

## SLA Top-K (V100) 节点

配合 [lightx2v/Minimax-h3-Turbo-SLA](https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA) LoRA 使用（4 步蒸馏 + 85% 稀疏蒸馏）。LoRA 用 ComfyUI 原生 **LoraLoader** 直接加载（标准 rank-128，无需适配）。

```
H3 模型 ──> LoraLoader(SLA LoRA) ──> SLA Top-K (V100) ──> 采样器（turbo, 4 步）
```

### 参数说明

| 参数 | 默认 | 说明 |
|---|---|---|
| `sparsity_ratio` | 0.85 | 跳过的 key 块比例（0.85 = lightx2v 官方蒸馏值，实际密度 18-19%） |
| `start_percent` / `end_percent` | 0.2 / 0.9 | 采样窗口（同 Sol-Attn） |
| `min_tokens` | 1024 | 序列短于此数不走稀疏 |
| `dense_blocks` | `"0-1,-1"` | 保持 dense 的块 |
| `h3_prefix_tokens` | 1024 | 前缀 sink 保底 |
| 音频段保底 | 自动 | 从 `PackedLayout` 取音频段并强制不稀疏——SLA topk 会砍掉音频行的 key 导致音频崩（实测 <500Hz 能量 34% vs 正常 8-17%） |

### 实测（V100 真机，同 seed）

- 1280×736/4s：**38 s/步**（Sol-Attn 44 s、dense 80 s）
- 1280×736/8s：**115 s/步**（Sol-Attn 135 s，-15%）
- 960×544/5s：**20 s/步**（Sol-Attn 24 s，-17%）
- 480p/10s：41 s（与 Sol-Attn 持平，短序列收益小）

### 注意

- 与 Sol-Attn 节点**互斥**（`optimized_attention_override` 单槽位）
- SLA LoRA 与普通 turbo LoRA 速度相同（只改权重）；**它的价值在质量**——85% 稀疏下蒸馏过
- 论文完整 SLA 的线性注意力补偿需要配套微调权重（proj_l，lightx2v LoRA 不含），实测会恶化（rel 0.22→0.92），故本实现为纯 topk 稀疏

---

## 性能与验证

### 用户真机（ComfyUI 实跑）

| 方案 | 每步 | 说明 |
|---|---|---|
| 纯 FP16Safe | 71-74 s（480p/10s） | 基线 |
| Sol-Attn | 43 s（480p/10s） | **~1.7×**；960×544/5s 24 s vs 33 s（+27%） |
| SLA Top-K | 41 s（480p/10s） | 长序列优势更大（见上） |

- 单次 attention（S=29650）：sparse kernel 比 SDPA 快 **4.55×**（含路由 2.77×）
- 路由优化后：6.2 ms @ S=29650 / 35.6 ms @ S=98512

### v1.3.0：kernel 再快 1.538×

同一台 V100、同一脚本、只换 kernel 二进制（S=55969，50 层外推）：

| 版本 | kernel 本体 | 相对优化前 | 稀疏/dense |
|---|---|---|---|
| 优化前 | 591.4 ms | 1.00× | 4.42× |
| 中间版（去 P 段 smem + 96KB carveout） | 436.1 ms | 1.36× | 5.96× |
| **v1.3.0（Q/K 改 128-bit 向量化）** | **384.6 ms** | **1.538×** | **6.78×** |

真实模型单步 A/B（`minimax_h3_hybrid_fl2va_ref2va_b25-49-int8`，默认 `tau=0.75/topk=32`，只换 pyd）：

| 档位 | 优化前 | v1.3.0 | 加速 |
|---|---|---|---|
| 480p/10s | 30.1 s | **26.7 s** | **1.13×** |
| 960×544/5s | 18.7 s | **17.0 s** | **1.10×** |
| 1280×736/4s | 28.0 s | **24.9 s** | **1.12×** |

<sub>无头单步计时（不含采样器/VAE 开销），绝对值低于上面的真机数据，**比值**才是收益。该真实模型脚本依赖本机 ComfyUI 与 20.9GB 模型，未随仓库发布。</sub>

<details>
<summary><b>展开：为什么能快 1.538×（ncu 数据）</b></summary>

**起点瓶颈是 occupancy**：动态 smem 57,344 B → 1 block/SM，`warps_eligible 0.27`，73.3% 周期无 warp 可发。

- **第一刀**：smem 里的 P 段（8KB）是白占的——`convert_layout_C_to_A_v2` 的数据全来自寄存器 `rP`，传入的 `p_layout_warp` 只当坐标用。去掉后 smem 49,152 B，但 64KB 档仍只 1 block，于是显式设 `cudaFuncAttributePreferredSharedMemoryCarveout = MaxShared` 拉到 96KB 档 → 2 blocks/SM，TC 19.77% → 26.35%
- **第二刀**：ncu stall 排序 `mio_throttle 1.30` >> `wait 0.80` ≈ `long_scoreboard 0.79` > `not_selected 0.25` > `barrier 0.04`。TC 不是被 CUDA Core 打断（FMA 仅 4.91%），是被 MIO 队列拥塞卡住；`barrier 0.04` 说明双缓冲无效（还会把 smem 撑到 64KB 掉回 1 block）。根因是 `SmemCopyAtom` 逐元素 LDS，改成 `AutoVectorizingCopyWithAssumedAlignment<128>`（sm70 `Swizzle<3,3,3>` 保证 16B 对齐）用上 LDS.128 → TC 31.03%
- **数值不变**：100% 密度 vs dense SDPA `maxdiff 1e-4 / rel 3.8e-4`；100% 稠密下也从 0.73× 反超到 1.03~1.07×
- **天花板**：TC 31.03% 已对齐 dense SDPA 的 31.7%，L1TEX 72.3%；3 blocks/SM 需 ≤32KB/block，不可达

</details>

### 自己复现

```bash
python verify/verify_kernel_speed.py --seq 55969 --layers 50 --iters 5   # 指定 S
python verify/verify_kernel_speed.py --seq 0                             # 内置三档
```

输出每层路由 ms、路由+kernel ms、dense SDPA ms，并按层数外推每步；只依赖插件自身，无需模型。

### Linux 二进制

`.so` 与 `.pyd` 同步重编（WSL2 Ubuntu 24.04 + CUDA 12.8 nvcc + torch 2.10.0+cu128，`sm_70` 需在 `torch.cuda.get_arch_list()` 内）。真 V100 全密度对拍 dense SDPA：`maxdiff 1.2e-5 / rel 4.7e-4`；S=2048/H=8 全密度 1.00 ms。

---

## 质量对比（v1.2.0，1280×736/4s，同提示词/参考图/种子/LoRA）

<p align="center">
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_topk_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_topk_1280x736.gif" width="30%" alt="SLA Top-K（点击查看原视频）"></a>
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/solattn_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/solattn_1280x736.gif" width="30%" alt="Sol-Attn（点击查看原视频）"></a>
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/dense_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/dense_1280x736.gif" width="30%" alt="dense（点击查看原视频）"></a>
</p>

**左：SLA Top-K**（38s/步）｜**中：Sol-Attn**（44s/步）｜**右：dense**（80s/步）｜*GIF 为 360 宽预览，点击看 1280×736 原视频*

<p align="center">
  <img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_vs_sol_vs_dense_compare.png" width="70%" alt="帧对比（1s/3s）">
</p>

画面差异与 Sol-Attn vs dense 同量级（SSIM ~0.72-0.75）；SLA 音频 <500Hz 能量 11%（dense 8%、崩坏时 34%）。

---

## 原理（摘要）

1. **路由**（`routing.py`）：kc 块均值 / vc 块和 → diag 阈值（key 空间解析投影）→ 列均值路由（邻域 ±1）→ top-K 保底 → CSR 掩码，per-head 独立
2. **kernel**：keep-or-drop sparse kernel，只算选中块，fp16 + head_dim 128，sm70 CUTLASS（源码 `native/`）
3. **FP16Safe**：x/16 prescale → qkv → attention → out_proj 后 /16 还原（fp32），deferred isfinite 熔断，触发则整 forward fp32 重跑

---

## 已知限制

- 仅验证 **V100（sm_70）** + Python 3.12（cp312）。预编译二进制随 Release 提供，其他 Python 版本需自行编译
- sparse kernel 仅支持**全序列单次调用**（qlen == klen）；若上游改成 attention 分块调用会输出错误
- 质量以真机肉眼/PSNR 为准；精细文字/复杂肢体建议 `topk_blocks=64` 或加大 `dense_blocks`
- dense 兜底 = 原版 SDPA
- SLA 节点仅对 **lightx2v SLA LoRA**（或同稀疏路径蒸馏的权重）有质量保障；配普通 turbo LoRA 低密度下可能掉质量
- SLA 音频段保底依赖 ComfyUI H3 的 `PackedLayout`，上游改接口需同步适配

---

## 版本历史

- **v1.3.0（2026-11-30）**：sm70 sparse kernel **1.538×**（591.4 → 384.6 ms），数值不变（rel 3.8e-4）；真实模型三档 1.10-1.13×；**Linux `.so` 同步重编**（真 V100 全密度 rel 4.7e-4）；版本号改为单一来源 `version.py`，日志不再硬编码
- **v1.2.2（2026-08-28）**：修复 `h3_prefix_tokens` 文档误导（issue #3）——原文"建议 ≥ 实际前缀"被误读为按序列长度 S 调整，用户设 ≈S（19008）后末尾几帧崩坏；现统一为"保持默认 1024，与 S 无关"
- **v1.2.1（2026-08-27）**：**Linux 支持**（社区贡献，感谢 lesca）——新增 `native/setup_linux.py`（GCC 编译 + 自动 strip）；按平台加载 `.pyd` / `.so`
- **v1.2.0（2026-08-23）**：新增 **SLA Top-K** 节点（`sla_nodes.py` + `sla_routing.py`）——topk 块稀疏（smooth-k + 块均值 + 每行 top-K，对齐 LightX2V `get_block_map`）；**音频段自动保底**（修复 SLA 下音频崩坏）；路由流式分块 `route_chunk`（长序列路由显存 -74%）
- **v1.1.1（2026-08-22）**：路由性能（去同步、rank int32、视图化块统计，S=98512 路由 182→35.6 ms）；**top-K 保底**（`topk_blocks=32`，真实激活 rel 0.1157→0.0619，修复高动态下手部/边缘丢失）
- **v1.0.0（2026-08-20）**：首个正式版——内嵌 FP16Safe + Sol-Attn 稀疏（keep-or-drop kernel），480p/10s 43 s/步（~1.7× vs 纯 FP16Safe）

---

## 致谢与引用

本项目是**现成、验证过的实现**的组合：

| 组件 | 来源 | 用途 |
|---|---|---|
| **Sol-Attn 算法** | [arXiv 2607.24027](https://arxiv.org/abs/2607.24027)（NVlabs/Sana sol-engine，`Sana/techniques/sparse_backends/sol_attn/preprocess.py`） | 块统计 + diag 阈值 + 列均值路由 + keep-or-drop（`routing.py` 复刻） |
| **keep-or-drop kernel** | [rwashy/H3-V100](https://github.com/rwashy/H3-V100)（整体 GPL-3.0，其中 FlashAttention CUDA 组件 BSD 3-Clause，仅复制 BSD 部分）；上游 [flash-attention](https://github.com/Dao-AILab/flash-attention) + [Icbears/flash-attention-v100](https://github.com/Icbears/flash-attention-v100) | 选中块精确计算、未选中块跳过 |
| **fp16 NaN 安全** | [ComfyUI-MiniMaxH3-FP16Safe](https://github.com/aaalll12322/ComfyUI-MiniMaxH3-FP16Safe) v6.8.0（内嵌为 `fp16safe.py`） | prescale /16 + 熔断 + fp32 重跑 |
| **参数风格** | [kijai/ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton) | 参数体系对齐 |
| **SLA 算法** | [arXiv 2509.24006](https://arxiv.org/abs/2509.24006)（thu-ml/SLA） | topk 块稀疏（`sla_routing.py`，对齐 [LightX2V `get_block_map`](https://github.com/ModelTC/LightX2V/blob/main/lightx2v/common/ops/attn/utils/sla_util.py)） |
| **SLA LoRA** | [lightx2v/Minimax-h3-Turbo-SLA](https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA)（Apache-2.0） | 4 步蒸馏 + 85% 稀疏蒸馏 |

```bibtex
@article{solattn,
  title={Sol-Attn: Training-free Sparse Attention for Accelerating Image and Video Generation},
  author={NVlabs / Sana sol-engine team},
  journal={arXiv preprint arXiv:2607.24027},
  year={2026}
}

@article{zhang2025sla,
  title={SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention},
  author={Jintao Zhang and Haoxu Wang and Kai Jiang and Shuo Yang and Kaiwen Zheng and Haocheng Xi and Ziteng Wang and Hongzhou Zhu and Min Zhao and Ion Stoica and Joseph E. Gonzalez and Jianfei Chen and Jun Zhu},
  journal={arXiv preprint arXiv:2509.24006},
  year={2025}
}
```

- Sol-Attn：<https://arxiv.org/abs/2607.24027> ｜ 官方代码：<https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends/sol_attn>
- SLA：<https://arxiv.org/abs/2509.24006> ｜ <https://github.com/thu-ml/SLA> ｜ LoRA：<https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA>
