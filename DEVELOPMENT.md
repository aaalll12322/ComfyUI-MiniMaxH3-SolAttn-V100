# DEVELOPMENT — ComfyUI-MiniMaxH3-SolAttn-V100 开发与设计文档

> English: [DEVELOPMENT_EN.md](DEVELOPMENT_EN.md) · 使用文档: [README.md](README.md) / [README_EN.md](README_EN.md)
>
> **AI 辅助开发声明**：本项目由作者借助 AI 助手（DeepSeek-V4-Flash）完成开发，作者本人无计算机专业背景。本文档记录设计决策、验证数据与踩坑，供后续迭代与维护参考。

## 1. 目标

在 **V100（sm_70，单卡 16GB，无 bf16/fp8 硬件）** 上加速 MiniMax H3 视频生成的 attention 计算（480p 时占每步 ~79% 时间）。基线：纯 FP16Safe 71-74s/步（480p/10s）。

设计原则（用户明确要求）：
- **复用现成、验证过的实现**，不重造轮子（Sol-Attn 官方算法 + flash-attn 官方 sparse kernel）；
- **单节点**：一个 `Sol-Attn (V100)` 节点 = FP16Safe（fp16 安全）+ Sol-Attn 稀疏，工作流不再需要串联多个节点；
- 一切性能/质量结论以**真机实测**为准（GPU util/power/显存监控 + 用户真机视频判定）。

## 2. 架构

```
Sol-Attn (V100) 节点（单节点 patch）
├─ fp16_safe=True → 内嵌 FP16Safe（_load_fp16safe_nodes 扫 custom_nodes 加载其 nodes.py）
│    prescale x/16 → qkv_proj → attention → out_proj 后 fp32 ×16 还原
│    deferred isfinite 熔断：整 forward fp32 重跑兜底
├─ optimized_attention_override（分发入口）
│    ├─ 满足稀疏条件 → routing.py（kc/vc + diag 阈值 + 邻域±1 + sink）
│    │    → CSR 掩码 → varlen_fwd_sparse（keep-or-drop kernel，源码 native/ 或预编译 pyd）
│    └─ 不满足（mask/非 fp16/短序列/窗口外/dense_blocks）→ 原版 SDPA 兜底
└─ 稀疏防线：采样窗口（start_percent/end_percent）+ dense_blocks（保留 dense 层）
              + h3_prefix_tokens（KV sink 保底）
```

### 组件来源（全部复用现成实现）

| 组件 | 来源 | 说明 |
|---|---|---|
| `routing.py` | Sol-Attn 官方算法（[arXiv 2607.24027](https://arxiv.org/abs/2607.24027)，NVlabs sol-engine preprocess.py 复刻） | BLOCK=64、kc 块均值、vc 块和、diag 阈值、列均值路由、CSR 生成 |
| `comfy_v100_solattn_cuda.pyd` | 本仓库 native 源码编译（flash-attn 官方 sparse kernel 的 sm70 适配，sparse-only） | 仅 `varlen_fwd_sparse` 一个 op；源码在 `native/`，Release 附预编译 |
| FP16Safe | ComfyUI-MiniMaxH3-FP16Safe v6.8.0（逻辑内嵌 `fp16safe.py`） | 自包含：`_load_fp16safe_nodes` 直接 import 内置模块，无需外部插件 |

## 3. 关键设计决策

1. **稀疏 = keep-or-drop（per-head 独立）**：官方 Sol-Attn 的路由 + sparse kernel 精确计算选中块、跳过未选中块。实验证明在 H3 上块均值 zeroth-order 近似（kijai 融合两级）反而是负优化（4.3e-2 vs keep-or-drop 5.8e-3 的旧对比；最终以真机肉眼为准）。
2. **kernel 用 PAI 分支版而非官方版**：上游 fork 自带 sparse kernel 的 P 布局转换（手写 shfl 版）在 sm70 输出全零；PAI/Alibaba 分支用的 `convert_layout_C_to_A_v2`（复用 dense kernel 模板）正确。结论：**复用 = 完整实现 + 真机验证，不是只看代码**。
3. **dense 兜底 = 原版 SDPA**：大序列 + 低显存下，额外 kernel 的显存峰值换页会吃掉计算收益 → 保持最小内存足迹。用户实测 43s/步（比带额外 kernel 的组合快）。教训：**kernel 快 ≠ 端到端快，测速必须真机端到端**。
4. **路由向量化**：csr_from_sel 最初有 `for r in uniq` Python 循环（1562ms @ S=6154）；改为高级索引 + cumsum 槽位后 **10ms @ S=29650**。GPU 任务必须向量化（用户铁律）。
5. **`_sparse_attn` 不限制 S%64**：kernel（is_even_MN=false 路径）支持任意序列长度的边界处理（S=6154 实测正确）。
6. **采样窗口用 percent 语义**（kijai 风格）：`start_percent/end_percent` 由 transformer_options 的 `step/total_steps` 换算，缺省时回退 sigma>14 判断（turbo 4-step 第一步 sigma≈14.64 → 自然 dense）。
7. **top-k 保底（v1.1.1 质量修复）**：Sol-Attn 阈值路由是"均值对齐检测"（只保留 `scores > mean+τ·std` 的块），**高动态/新内容块的 key 与 query 对齐度低 → 恰好被过滤**（用户实测：手/边缘/肢体在动态帧丢失）。修复 = 每行保底 top-K：`combined_threshold = min(threshold, kthvalue(第 K 大))`，kthvalue 一次选择 O(N) 无排序，`sel = scores >= combined` 数学上 = 阈值路由 ∪ top-K。节点参数 `topk_blocks`（默认 32）。真实激活快照 rel 0.1157→0.0619（-47%）。
8. **阈值公式的 var 是 kc 跨块方差**（全局常数，对每个块相同）——"var 推高阈值剪动态块"是误解；动态块被剪只因对齐度低。**不要**改成 `mean - α·var`（会把无关块拉进来），top-K 保底才是对症。
9. **路由性能（v1.1）**：去 `sel_perm.any()` 每层 GPU→CPU 同步（LOW_VRAM 下打断权重预取流水线）；rank 改 int32；off 支持 nnz_s 缩小（kernel 运行时读 num_blks，多余槽位不读）；**块统计视图化**（fp16 view+sum，零 F.pad/float 拷贝——非连续输入上 F.pad 慢 ~17 倍）。S=98512 路由 182→35.6ms，S=174112 不再 OOM。
10. **SLA top-K 路由（v1.2，SLAV100 节点）逐行对齐 LightX2V `get_block_map`**：①**smooth-k**——k 先减序列均值再池化（SageAttention 技巧，官方训练路由用去中心化 key，块均值反映"变化"而非绝对大小，选块显著不同，必须对齐）；②打分 = pooled_qblocks @ pooled_kblocks^T（不乘 scale，排序不受正 scale 影响）；③topk = `int(topk_ratio × NB)` 截断（短序列保 1 块）；④选块用 kthvalue（无排序，并列多选无害——分数相等块多保留无损）。**不要**直接套 Sol-Attn 阈值路由（密度随内容浮动），SLA 是固定 top-K。
11. **音频段保底（v1.2 质量修复）**：H3 序列 `[text | ref | audio | video]`，音频是倒数第二段（video 前），`h3_prefix_tokens` 只保 text/ref → SLA topk 稀疏砍掉音频行 key 块 → **音频质量崩**（真机实测 <500Hz 能量 34% vs dense 8%，开头/结尾最严重）。修复：forward 桥接 hook 把 `minimax_payload` 的 `PackedLayout.segments` 音频段 (a,b) 注入 transformer_options（payload 不经过 transformer_options，需桥接），路由对音频段强制保留。真机：<500Hz 34%→11%（≈dense 8%）。Sol-Attn 无此问题（阈值路由 40% 密度自适应）。
12. **线性补偿实验（v1.2 结论：不可行）**：论文完整 SLA = 稀疏 + 线性注意力补偿（φ(Q)(φ(K)ᵀV)/φ(Q)Σφ(K)）+ Proj 投影层，但线性补偿**需要配套微调权重**（proj_l 缓解 softmax 与线性分布差异）。lightx2v LoRA 无 proj_l 且未蒸馏该路径——V100 实测（未蒸馏激活）：纯稀疏 rel 0.218 → 稀疏+线性 **0.915（恶化 4 倍）**。**结论：纯 top-K 就是 lightx2v SLA 的蒸馏目标与能力上限**；论文级 95% 稀疏需自训权重（无训练资源，不现实）。

## 4. 验证数据（本机 V100-SXM2-16GB, torch 2.8.0+cu128, ComfyUI Python 3.12）

### 4.1 kernel 数学正确性（vs PyTorch keep-or-drop 模拟）

| 测试 | rel-L2 |
|---|---|
| 全选掩码（=dense 语义） | 3.0e-4 |
| 单块 S=64 | 5.9e-6 |
| 每行不同掩码 S=256/1024/2048/4096（随机） | 2.1-2.7e-4 |
| S=6154 真实激活（含非 64 倍数边界） | 2.1e-4 |

### 4.2 速度（真实激活 / 480p 规模）

| 场景 | 耗时 | 倍率 |
|---|---|---|
| SDPA（S=6154） | 30.3ms | 1× |
| sparse kernel（S=6154） | 12.3ms | 2.46× |
| SDPA（S=29650） | 814ms | 1× |
| sparse kernel（S=29650） | 179ms | 4.55× |
| 路由+kernel（S=29650） | 294ms | 2.77× |

### 4.3 端到端（用户真实 ComfyUI，480p/10s）

| 方案 | s/步 | vs 基线 |
|---|---|---|
| 纯 FP16Safe | 71-74 | 1× |
| **Sol-Attn v1.0（tau=1.0）** | **43** | **~1.7×，画质肉眼无损** |

### 4.4 路由优化

| 版本 | 路由耗时 @S=29650 | 说明 |
|---|---|---|
| v1.0（nonzero 循环） | 1562ms | 逐行 Python 循环 |
| v1.0（scatter+masked_fill 初版） | 115ms | **有 bug**：`masked_fill_(~sel_perm)` 清的是列位置、scatter 写的是槽位位置 → 未选中列污染槽 0 → kernel vs sim rel 2.67 |
| **v1.0（高级索引）** | **10ms** | 只写选中位置；正确性恢复 rel 2.85e-4 |

另：kernel 直接吃非连续 q/k/v（按 stride 访问，实测更快）→ 省 3 次 contiguous 拷贝（~7ms）。

### 4.5 稀疏质量（诚实记录）

per-head keep-or-drop，τ=1.0 时密度 26.4%（S=6154 真实激活），vs dense 的 rel-L2 = **0.223**。早期记录的"5.8e-3"是 head 并集计算的假象（路由 per-head 选块、计算取并集 → 实际密度远高于报告值），度量不一致已作废。**尽管 rel 0.22，真实视频（turbo 4step）肉眼无损**——最终质量以真机判定为准（用户要求，替代纯 L∞/rel 指标）。

**⚠️ v1.0 质量判定覆盖不足**（用户 2026-08-21 反馈）：静态/中等场景无损，但**高动态/快速切镜/大量文字/复杂动作**下手指变形、边缘融化、肢体异常。根因 = 阈值路由"均值对齐检测"剪掉对齐度低的新内容块（见 §3.7）。修复 = top-k 保底（v1.1.1）。

### 4.6 v1.1.1 验证数据（路由优化 + top-k 保底）

**路由性能**（V100 真机，非连续输入、与节点相同路径）：

| S | v1.0 路由 | v1.1 路由 | 峰值显存（v1.1） |
|---|---|---|---|
| 29650 | 107ms | **6.2ms** | 1.04GB |
| 98512 | 182ms | **35.6ms** | 5.01GB |
| 174112 | 估算 450ms+（OOM 风险） | **110.7ms** | 11.94GB |

**top-k 质量**（真实激活快照 S=6154，vs dense 的 rel）：

| 配置 | rel | 密度 | 说明 |
|---|---|---|---|
| tau=1.0 topk=0（v1.0） | 0.1157 | 25.9% | 基线 |
| tau=1.0 topk=32 | 0.0640（-45%） | 36.3% | 仅加保底 |
| **tau=0.75 topk=32（推荐）** | **0.0619（-47%）** | 38.6% | 质量/速度平衡 |
| tau=0.75 topk=64 | 0.0237（-80%） | 66.6% | 极致质量，速度损失大 |

top-k 每行额外覆盖 ~10 个阈值漏掉的块（正是动态/新内容块）。

**端到端（用户真机，960×544/5s，S=20822，FLOW_AV，LOW_VRAM）**：

| 方案 | s/步 | vs dense |
|---|---|---|
| 纯 FP16Safe（dense） | 33 | 1× |
| **Sol-Attn v1.1.1（tau=0.75 + topk=32）** | **24** | **+27% 加速，质量肉眼≈dense** |

注：480p/10s（S≈98512）实测 42s/步（v1.1 路由 + tau=0.75），与 S=20822 工作流不可直接比较（不同 seq）。

**GPU 温度洞察**：稀疏 kernel 跑满 util 99% 时温度仅 51-59°C（dense 满负荷 70°C）= "高占用低功耗"（TC 未饱和）。**温度 ≠ GPU 空闲**，不能凭温度判断优化空间。

## 5. 踩坑记录

1. **diff 行尾符污染**：CRLF/LF 混用会让 diff 把整个文件标为不同 → 必须 `diff --strip-trailing-cr`。
2. **nvcc 模板错误行号偏移**：报错行号与源文件差 2 是 nvcc 对模板实例化错误的报告偏移，不要据此怀疑文件被旧缓存编译。
3. **作用域报错**：`rows_this_block`/`warp_row_base` 定义在嵌套块内、引用在外 → 内联为表达式解决。
4. **沙箱回收站**：`setup.py build_ext --inplace` 最后复制 pyd 时 safe-delete 被沙箱拦截（recycle-bin 不可用）→ 编译成功后手动 `cp` 产物（build/lib.win-amd64-cpython-312/*.pyd）。
5. **ninja 异常退出（0x40000004）**：`_bt`/`build` 状态损坏 → 完全清理两目录重编。
6. **编译并行**：默认串行 CPU 跑不满 → `MAX_JOBS=4` 并行（4m48s vs 串行 4m+ 单核）。
7. **调试 printf**：kernel 内的 SPARSE_* printf 是调试残留，上线前必须删除（性能 + 刷屏）。
8. **scatter+masked_fill 陷阱**：`off.scatter_(1, rank, col)` 写"槽位"，`masked_fill_(~sel)` 清"列位"——两者坐标系不一致会互相污染。用高级索引 `off[rows, pos] = col[cols]` 只写选中位置最稳。
9. **显存峰值换页吃收益（大序列 + 低显存）**：kernel 快 ≠ 端到端快；额外 kernel 的显存峰值导致模型换页，可吃掉全部计算收益。测速必须端到端真机，不能只看 kernel 单测。
10. **组件移除不彻底**：重构/改名时，除删除相关模块文件外，还要清理 nodes.py 中的 import、transformer_options 键、参数与日志引用——逐个 grep 确认无残留。
11. **非连续输入上 F.pad 慢 ~17 倍**（v1.1 实测）：q3 布局 [S,H,D] stride [D,S·D,1]，S 维跨 3.79M 跳转缓存全失效（S=29650 单次 pad 26ms vs 连续 1.55ms）。块统计改用视图化 view+sum（fp16 累加 64 项，误差 ~1e-3，对 sel 差异 0.006% 可忽略），不再 F.pad/全量 float()。
12. **sparse kernel 仅支持全序列 qlen==klen 单次调用**（v1.1 实测）：q 分块×全 k（qlen≠klen）输出错误（rel 11.4 vs dense）；q/k 同步分块语义也不对（rel 6.2）。若 ComfyUI 路径分块调用 attention 会输出爆炸——当前实现依赖全序列单次调用，改动路径必须重测。
13. **温度 ≠ 空闲**：稀疏 kernel util 99% 时温度 51-59°C（dense 70°C）——高占用低功耗特性（TC 未饱和），别用温度判断"还有优化空间"。
14. **PyTorch Linux wheel 与 Windows wheel 架构列表可能不同（v1.2.1 实测）**：本机 Linux torch 2.7.1+cu128 的 arch_list 无 sm_70（`['sm_75', ...]`），V100 上 matmul 报 `no kernel image`；Linux 2.10.0+cu128 含 sm_70 全通（Windows 2.8.0 亦含 sm_70）。若遇此问题，用 `torch.cuda.get_arch_list()` 快速判断并更换 torch 版本即可。
15. **Linux .so 体积膨胀是调试符号**：Ubuntu 默认 CFLAGS 带 `-g`，DWARF 占 ~5MB（5.88MB vs Windows pyd 972KB）；`strip --strip-debug` 后 984KB 相当。strip 必须放 `run()`（inplace 复制在 run 阶段完成），放 `build_extensions()` 不生效。
16. **Linux venv/编译缺件（Ubuntu 标准坑）**：`python3 -m venv` 需先装 `python3.12-venv`（ensurepip）；编译 C++ 扩展需 `python3.12-dev`（Python.h）+ `ninja-build`。
17. **WSL sudo 要密码卡死非交互**：`wsl -d <distro> -u root` 直接以 root 执行，绕开 sudo 密码提示（非交互 shell 会永远等输入）。
18. **镜像源假象**：curl 不带 `-L` 时 NVIDIA 源显示 0B（301 重定向）；清华/阿里云镜像无 `wsl-ubuntu` CUDA 目录（404），CUDA toolkit 只能 NVIDIA 官方源；torch wheel 用阿里云 `pytorch-wheels/cu128/`（平铺目录，非 PEP 503，需 `--find-links` + 文件名含 `+cu128`）。
19. **`h3_prefix_tokens` 设 ≈S 导致末尾帧崩坏（issue #3，2026-08-28 用户确认）**：控制台日志 `S=...` 是序列长度，被误读为该参数的建议值 → 用户设 19008（> S=18921 的总块数 296×64）→ sink 保底覆盖几乎全序列，超出设计语义 → 最后几帧画面崩坏 + 声音异常。**默认 1024 即可，与 S 无关**。教训：日志/文档里不得出现"建议 ≥ 实际前缀"这类引导用户按 S 调整的措辞（已全部改为"默认即可，勿设 ≈S"）。

## 6. 已知限制与后续方向

- **路由开销**：Python 层 ~35.6ms @ S=98512（v1.1），理论 GEMM 级 ~1-2ms。优化方向：fused routing CUDA kernel（重编译 pyd，消除 scores 中间张量）；步内相邻层路由复用（P1，需 PSNR 验证）。
- **稀疏质量边界**：top-K 保底（v1.1.1）已解决高动态/新内容误剪，但密度与质量的平衡仍靠 tau/topk 调参。极敏感场景（精细文字/复杂肢体）建议 topk=64 或扩 dense_blocks/end_percent。
- **tau_profile（per-block tau）**：kijai 支持按层配置 tau（敏感层低 τ、迟钝层高 τ），当前为全局 tau，后续可加。
- **平台**：仅 V100/sm_70 验证；Windows（pyd）+ Linux（so，v1.2.1 起，WSL2 真机验证）均支持；pyd/so 需在目标平台编译。
- **候选路线**：①自研 keep-or-drop CUTLASS kernel（绕开 PAI 实验代码）；②对照 NVlabs/Sana sol-engine `models/minimax_h3/A100/adapter.py`（官方 H3 适配 3.95×-4.52×）；③等官方参考实现。

## 7. 版本历史

- **v1.2.1（2026-08-27）**：**Linux 支持**（源自 issue #2 社区贡献 lesca）——新增 `native/setup_linux.py`（GCC 分支 + 自动 strip，产物 ~1MB）；`nodes.py`/`sla_nodes.py`/验证脚本 kernel 加载改平台分支（`.pyd`/`.so` 双后缀兜底）；验证脚本移入 `verify/` 子目录并去除内部版本号（`verify_routing_v11.py`→`verify_routing.py` 等），路径改相对（跨平台）；`__init__.py` 版本对齐 1.2.1；`.gitignore` 补 `*.so`。WSL2 + V100 真机验证：`verify_sla_topk_gpu.py` SLA topk 密度 28.9% rel-L2 0.2176、SolAttn 40.0%/0.1970、dense 27.21ms；`verify_routing.py` ALL PASS；strip 后 .so 加载 + 两节点注册正常。
- **v1.2.0（2026-08-23）**：新增 **SLA Top-K (V100)** 节点（`sla_nodes.py` + `sla_routing.py`，独立文件独立节点，与 SolAttn 互斥）：SLA topk 块稀疏（smooth-k + 块均值打分 + 每行 top-K，逐行对齐 LightX2V `get_block_map`）；**音频段自动保底**（PackedLayout forward 桥接，修复 SLA 稀疏下音频崩坏，<500Hz 34%→11%）；线性补偿实验结论（不可行，纯 topk = lightx2v 蒸馏目标）；含 v1.2 路由流式分块（`route_chunk`，S=174k 路由显存 5.7→1.5GB）。真机（同 seed）：1280×736/4s 38s/步（vs Sol 44s/dense 80s）、8s 115s（vs Sol 135s）、960×544/5s 20s（vs Sol 24s）、480p/10s 41s。验证：5/5 与 LightX2V 参考逐位对齐、chunk 一致性、GPU kernel 兼容。
- **v1.1.1（2026-08-22）**：节点默认配置改为推荐值 `tau=0.75, end_percent=0.9, dense_blocks="0-1,-1", h3_prefix_tokens=1024, topk_blocks=32`（开箱即用）：①路由性能——去每层 GPU→CPU 同步、rank int32、off 缩 NB/2、块统计视图化（S=98512 182→35.6ms，S=174112 不 OOM）；②**质量修复 top-K 保底**（`topk_blocks` 参数，default 32）：`combined = min(threshold, kthvalue(第K大))` 每行保底 K 块，真实激活 rel 0.1157→0.0619（-47%），解决高动态/新内容块误剪；③prefix debug：首次调用打印 S/密度/prefix/topk；④真机 960×544/5s（S=20822）：24s/步 vs dense 33s/步（+27%），质量肉眼≈dense；480p/10s（S≈98512）42s/步（tau=0.75）。推荐配置：`tau=0.75, end_percent=0.9, dense_blocks="0-1,-1", topk_blocks=32`。
- **v1.0.0（2026-08-20 正式版）**：单节点 = 内嵌 FP16Safe（`fp16safe.py`，v6.8.0 逻辑，自包含）+ Sol-Attn 稀疏（keep-or-drop，sparse-only kernel）。480p/10s 实测 **43s/步，画质肉眼无损**（~1.7× vs 纯 FP16Safe 71-74s）。参数对齐 kijai 风格；dense 兜底 = 原版 SDPA；Release 提供预编译 pyd。
