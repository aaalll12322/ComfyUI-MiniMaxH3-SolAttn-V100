# ComfyUI-MiniMaxH3-SolAttn-V100

**Attention sparsity accelerator for MiniMax H3 on V100 (sm_70) · ComfyUI custom node · `v1.3.0`**

[中文](README.md) ｜ [Results](#results) ｜ [Install](#install) ｜ [Parameters](#parameters) ｜ [SLA node](#sla-top-k-v100-node) ｜ [Performance](#performance--verification) ｜ [Changelog](#changelog)

> **AI-assisted development notice**: This project was developed by the author with the help of an AI assistant (DeepSeek-V4-Flash). The author has no computer-science background; code and docs were co-written with AI. The project is shared as-is under the MIT license; if you run into issues, please open an Issue.

---

## Results

Two bottlenecks when running MiniMax H3 on V100: attention takes ~79% of each step, and fp16 compute produces NaN (activation peaks ~500k). This plugin fixes both.

| Setup | 480p/10s | 960×544/5s | 1280×736/4s | Quality |
|---|---|---|---|---|
| Pure FP16Safe (baseline) | 71-74 s/step | 33 s/step | — | normal |
| **Sol-Attn (default tau=0.75, topk=32)** | **43 s/step** | **24 s/step** | **44 s/step** | visually ≈ dense |
| **SLA Top-K (+ SLA LoRA, 0.85)** | **41 s/step** | **20 s/step** | **38 s/step** | visually ≈ dense, audio OK |

The two nodes are **mutually exclusive** (attach one per MODEL):

- **Sol-Attn (V100)**: threshold routing (keep-or-drop), **no training, no paired LoRA** — drop it in place of the original node.
- **SLA Top-K (V100)**: top-K block sparsity, needs the lightx2v **Minimax-h3-Turbo-SLA LoRA** (4-step distilled). Lower density (15-19%), another 15-17% faster on long sequences.

---

## Install

### 1. Add the plugin

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100.git
```

### 2. Add the kernel (**required**)

Binaries are not committed. Download one file for your platform from [Releases](../../releases) and put it in the plugin root:

| Platform | File | Size | MD5 |
|---|---|---|---|
| Windows · Python 3.12 | `comfy_v100_solattn_cuda.cp312-win_amd64.v1.3.0.pyd` | 908,288 B | `3c7e49ab833be408c078ec13f90681dc` |
| Linux · Python 3.12 | `comfy_v100_solattn_cuda.cpython-312-x86_64-linux-gnu.v1.3.0.so` | 918,376 B | `a0730d4da1a21435577d1738ace69a3e` |

Keep the `comfy_v100_solattn_cuda*` prefix — the loader picks `.pyd` / `.so` by platform (the version suffix is fine).

**Build it yourself** (other Python versions / own binary):

```bash
# Windows (MSVC + CUDA Toolkit + Windows SDK)
cd native && python setup.py build_ext --inplace

# Linux (GCC + CUDA Toolkit 12.x + python3-dev + ninja)
cd native && CUDA_HOME=/usr/local/cuda-12.8 MAX_JOBS=8 python setup_linux.py build_ext --inplace
# output is stripped automatically; copy it into the plugin root
```

### 3. Restart ComfyUI

Requirements: ComfyUI (with `comfy/ldm/minimax`, PR #15224) ｜ NVIDIA **V100 (sm_70)** — other architectures fail at startup ｜ **no extra Python packages, no extra plugins** (FP16Safe is embedded in `fp16safe.py`).

---

## Usage

```
H3 model ──> Sol-Attn (V100) ──> sampler (KSampler etc.)
```

One node does fp16 safety + sparsity; you do **not** chain a separate FP16Safe node.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `fp16_safe` | true | Embedded FP16Safe (prescale /16 + breaker + fp32 rerun). Disable only if you have your own fp16 safety |
| `tau` | 0.75 | Routing threshold β; higher = sparser. 0.75 ≈ 40% density (quality ≈ dense, recommended); 1.0 ≈ 26% (faster, degrades on high motion/text) |
| `start_percent` | 0.2 | Below this progress, use dense (first step of a 4-step turbo run is dense anyway) |
| `end_percent` | 0.9 | Above this progress, use dense (last 10%); 1.0 = disabled, fastest |
| `min_tokens` | 1024 | Sequences shorter than this skip sparsity |
| `dense_blocks` | `"0-1,-1"` | Transformer blocks kept dense; `"0-2,-1"` = first three + last |
| `h3_prefix_tokens` | 1024 | KV sink guard. **Keep the default, unrelated to sequence length**; `S=...` in the log is the sequence length — **do not set ≈ S** (corrupts the last frames) |
| `topk_blocks` | 32 | Per-row guaranteed blocks: threshold routing misses high-motion keys (hands/edges). Forces the top-K blocks per row. 0 = off |
| `debug_nan` / `profile` | false | Pass through FP16Safe NaN detection / timing |

### Recommended

- **Default = recommended**: `tau=0.75, topk_blocks=32, start_percent=0.2, end_percent=0.9, dense_blocks="0-1,-1"` → 43 s/step at 480p/10s, 24 s/step at 960×544/5s
- **Speed first**: `tau=1.0, topk_blocks=16` (check quality yourself)
- **Max quality**: `topk_blocks=64` (dynamic/text detail, noticeably slower)
- **Conservative**: `dense_blocks="0-2,-1"` or `end_percent=0.8`
- **Small resolutions (≤608)**: attention share is low, gain is small — skip this plugin

---

## SLA Top-K (V100) node

Pairs with [lightx2v/Minimax-h3-Turbo-SLA](https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA) LoRA (4-step distilled + 85% sparsity-distilled). Load the LoRA with the native **LoraLoader** (standard rank-128, no adaptation needed).

```
H3 model ──> LoraLoader(SLA LoRA) ──> SLA Top-K (V100) ──> sampler (turbo, 4 steps)
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `sparsity_ratio` | 0.85 | Fraction of key blocks skipped (0.85 = lightx2v official; effective density 18-19%) |
| `start_percent` / `end_percent` | 0.2 / 0.9 | Sampling window (same as Sol-Attn) |
| `min_tokens` | 1024 | Sequences shorter than this skip sparsity |
| `dense_blocks` | `"0-1,-1"` | Blocks kept dense |
| `h3_prefix_tokens` | 1024 | Prefix sink guard |
| Audio-segment guard | automatic | Reads the audio segment from `PackedLayout` and keeps it dense — SLA top-K otherwise drops audio keys (measured <500 Hz energy 34% vs 8-17% normal) |

### Measured (real V100, same seed)

- 1280×736/4s: **38 s/step** (Sol-Attn 44 s, dense 80 s)
- 1280×736/8s: **115 s/step** (Sol-Attn 135 s, -15%)
- 960×544/5s: **20 s/step** (Sol-Attn 24 s, -17%)
- 480p/10s: 41 s (on par with Sol-Attn; short sequences gain little)

### Notes

- **Mutually exclusive** with the Sol-Attn node (`optimized_attention_override` is a single slot)
- SLA LoRA runs at the same speed as a normal turbo LoRA (weights only); **its value is quality** — distilled for 85% sparsity
- The paper's linear-attention compensation needs tuned weights (proj_l) that the lightx2v LoRA does not ship; measured it degrades quality (rel 0.22→0.92), so this is pure top-K sparsity

---

## Performance & verification

### Real machine (ComfyUI)

| Setup | Per step | Note |
|---|---|---|
| Pure FP16Safe | 71-74 s (480p/10s) | baseline |
| Sol-Attn | 43 s (480p/10s) | **~1.7×**; 960×544/5s 24 s vs 33 s (+27%) |
| SLA Top-K | 41 s (480p/10s) | bigger gains on long sequences |

- Single attention (S=29650): sparse kernel **4.55×** faster than SDPA (2.77× including routing)
- Routing: 6.2 ms @ S=29650 / 35.6 ms @ S=98512

### v1.3.0: kernel 1.538× faster

Same V100, same script, only the kernel binary swapped (S=55969, extrapolated ×50 layers):

| Build | Kernel only | vs before | sparse/dense |
|---|---|---|---|
| before | 591.4 ms | 1.00× | 4.42× |
| intermediate (drop P smem + 96KB carveout) | 436.1 ms | 1.36× | 5.96× |
| **v1.3.0 (128-bit vectorized Q/K)** | **384.6 ms** | **1.538×** | **6.78×** |

Real-model step A/B (`minimax_h3_hybrid_fl2va_ref2va_b25-49-int8`, default `tau=0.75/topk=32`, only the pyd swapped):

| Tier | before | v1.3.0 | Speedup |
|---|---|---|---|
| 480p/10s | 30.1 s | **26.7 s** | **1.13×** |
| 960×544/5s | 18.7 s | **17.0 s** | **1.10×** |
| 1280×736/4s | 28.0 s | **24.9 s** | **1.12×** |

<sub>Headless single-step timing (no sampler/VAE overhead): absolute values are lower than the real-machine numbers above, the **ratio** is the gain. That harness needs a local ComfyUI and the 20.9GB model, so it is not shipped.</sub>

<details>
<summary><b>Expand: why 1.538× (ncu data)</b></summary>

**The bottleneck was occupancy**: dynamic smem 57,344 B → 1 block/SM, `warps_eligible 0.27`, 73.3% of cycles with no eligible warp.

- **Step 1**: the P segment in smem (8 KB) was wasted — `convert_layout_C_to_A_v2` takes everything from registers `rP`, the passed `p_layout_warp` is only used as coordinates. Dropping it → smem 49,152 B, but the 64 KB carveout tier still allows 1 block, so set `cudaFuncAttributePreferredSharedMemoryCarveout = MaxShared` to reach the 96 KB tier → 2 blocks/SM, TC 19.77% → 26.35%
- **Step 2**: ncu stalls `mio_throttle 1.30` >> `wait 0.80` ≈ `long_scoreboard 0.79` > `not_selected 0.25` > `barrier 0.04`. TC is not interrupted by CUDA cores (FMA only 4.91%) but throttled by the MIO queue; `barrier 0.04` means double buffering cannot help (and would push smem to 64 KB, back to 1 block). Root cause: `SmemCopyAtom` was element-wise LDS; switching to `AutoVectorizingCopyWithAssumedAlignment<128>` (sm70 `Swizzle<3,3,3>` guarantees 16B alignment) enables LDS.128 → TC 31.03%
- **Numerics unchanged**: 100% density vs dense SDPA `maxdiff 1e-4 / rel 3.8e-4`; at full density it went from 0.73× to 1.03-1.07× of SDPA
- **Ceiling**: TC 31.03% matches dense SDPA's 31.7%, L1TEX 72.3%; 3 blocks/SM needs ≤32KB/block — out of reach

</details>

### Reproduce it

```bash
python verify/verify_kernel_speed.py --seq 55969 --layers 50 --iters 5   # given S
python verify/verify_kernel_speed.py --seq 0                             # three built-in tiers
```

Prints routing ms/layer, route+kernel ms/layer and dense SDPA ms/layer, extrapolated per step. Depends only on the plugin itself — no model needed.

### Linux binary

The `.so` was rebuilt alongside the `.pyd` (WSL2 Ubuntu 24.04 + CUDA 12.8 nvcc + torch 2.10.0+cu128; `sm_70` must be in `torch.cuda.get_arch_list()`). Verified on a real V100 at full density vs dense SDPA: `maxdiff 1.2e-5 / rel 4.7e-4`; S=2048/H=8 full density 1.00 ms.

---

## Quality comparison (v1.2.0, 1280×736/4s, same prompt/reference/seed/LoRA)

<p align="center">
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_topk_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_topk_1280x736.gif" width="30%" alt="SLA Top-K (click for the original video)"></a>
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/solattn_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/solattn_1280x736.gif" width="30%" alt="Sol-Attn (click for the original video)"></a>
  <a href="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/dense_1280x736.mp4"><img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/dense_1280x736.gif" width="30%" alt="dense (click for the original video)"></a>
</p>

**Left: SLA Top-K** (38 s/step) ｜ **Middle: Sol-Attn** (44 s/step) ｜ **Right: dense** (80 s/step) ｜ *GIFs are 360 px previews; click for the 1280×736 originals*

<p align="center">
  <img src="https://raw.githubusercontent.com/aaalll12322/ComfyUI-MiniMaxH3-SolAttn-V100/main/videos/sla_vs_sol_vs_dense_compare.png" width="70%" alt="frame comparison (1s/3s)">
</p>

Frame differences are on the same order as Sol-Attn vs dense (SSIM ~0.72-0.75); SLA audio <500 Hz energy 11% (dense 8%, broken 34%).

---

## How it works (summary)

1. **Routing** (`routing.py`): kc block mean / vc block sum → diag threshold (analytic projection in key space) → column-mean routing (neighbourhood ±1) → top-K guarantee → CSR mask, per head
2. **Kernel**: keep-or-drop sparse kernel, computes selected blocks only, fp16 + head_dim 128, sm70 CUTLASS (source in `native/`)
3. **FP16Safe**: x/16 prescale → qkv → attention → restore /16 after out_proj (fp32), deferred isfinite breaker, full fp32 rerun when triggered

---

## Known limitations

- Verified only on **V100 (sm_70)** + Python 3.12 (cp312). Prebuilt binaries ship via Releases; other Python versions must build their own
- The sparse kernel supports **one full-sequence call only** (qlen == klen); chunked attention calls from upstream would produce wrong output
- Quality is judged by eye/PSNR on real hardware; for fine text / complex limbs use `topk_blocks=64` or more `dense_blocks`
- Dense fallback = vanilla SDPA
- The SLA node is only quality-safe with the **lightx2v SLA LoRA** (or weights distilled on that sparse path); with a normal turbo LoRA quality may drop at low density
- The SLA audio guard relies on ComfyUI H3's `PackedLayout`; upstream changes need adaptation

---

## Changelog

- **v1.3.0 (2026-11-30)**: sm70 sparse kernel **1.538×** (591.4 → 384.6 ms), numerics unchanged (rel 3.8e-4); real-model tiers 1.10-1.13×; **Linux `.so` rebuilt** (real V100 full density rel 4.7e-4); single-source version (`version.py`), logs no longer hardcode the version
- **v1.2.2 (2026-08-28)**: fixed misleading `h3_prefix_tokens` docs (issue #3) — "suggest ≥ actual prefix" was misread as scaling with sequence length S; one user set ≈S (19008) and the last frames corrupted. Now: "keep default 1024, unrelated to S"
- **v1.2.1 (2026-08-27)**: **Linux support** (community contribution, thanks lesca) — `native/setup_linux.py` (GCC + auto-strip); platform-based `.pyd` / `.so` loading
- **v1.2.0 (2026-08-23)**: new **SLA Top-K** node (`sla_nodes.py` + `sla_routing.py`) — top-K block sparsity (smooth-k + block mean + per-row top-K, aligned with LightX2V `get_block_map`); **audio-segment guard** (fixes audio corruption); streaming `route_chunk` routing (-74% routing VRAM on long sequences)
- **v1.1.1 (2026-08-22)**: routing perf (no syncs, int32 rank, view-based block stats; S=98512 routing 182→35.6 ms); **top-K guarantee** (`topk_blocks=32`, real-activation rel 0.1157→0.0619, fixes hand/edge loss on high motion)
- **v1.0.0 (2026-08-20)**: first release — embedded FP16Safe + Sol-Attn sparsity (keep-or-drop kernel), 43 s/step at 480p/10s (~1.7× vs pure FP16Safe)

---

## Credits & citation

This project composes existing, verified implementations:

| Component | Source | Role |
|---|---|---|
| **Sol-Attn algorithm** | [arXiv 2607.24027](https://arxiv.org/abs/2607.24027) (NVlabs/Sana sol-engine, `Sana/techniques/sparse_backends/sol_attn/preprocess.py`) | block stats + diag threshold + column-mean routing + keep-or-drop (`routing.py`) |
| **keep-or-drop kernel** | [rwashy/H3-V100](https://github.com/rwashy/H3-V100) (project GPL-3.0, its FlashAttention CUDA component is BSD 3-Clause; only the BSD part is copied); upstream [flash-attention](https://github.com/Dao-AILab/flash-attention) + [Icbears/flash-attention-v100](https://github.com/Icbears/flash-attention-v100) | exact compute for selected blocks, skip the rest |
| **fp16 NaN safety** | [ComfyUI-MiniMaxH3-FP16Safe](https://github.com/aaalll12322/ComfyUI-MiniMaxH3-FP16Safe) v6.8.0 (embedded as `fp16safe.py`) | prescale /16 + breaker + fp32 rerun |
| **Parameter style** | [kijai/ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton) | parameter surface aligned |
| **SLA algorithm** | [arXiv 2509.24006](https://arxiv.org/abs/2509.24006) (thu-ml/SLA) | top-K block sparsity (`sla_routing.py`, aligned with [LightX2V `get_block_map`](https://github.com/ModelTC/LightX2V/blob/main/lightx2v/common/ops/attn/utils/sla_util.py)) |
| **SLA LoRA** | [lightx2v/Minimax-h3-Turbo-SLA](https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA) (Apache-2.0) | 4-step distilled + 85% sparsity-distilled |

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

- Sol-Attn: <https://arxiv.org/abs/2607.24027> ｜ code: <https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends/sol_attn>
- SLA: <https://arxiv.org/abs/2509.24006> ｜ <https://github.com/thu-ml/SLA> ｜ LoRA: <https://huggingface.co/lightx2v/Minimax-h3-Turbo-SLA>
