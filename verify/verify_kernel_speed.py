# -*- coding: utf-8 -*-
"""verify_kernel_speed.py — kernel 基准：路由 / 稀疏 kernel / dense SDPA 同 S 对照

只依赖插件自身（routing.py + 随插件分发的 kernel），无外部文件、无本机路径。
用于复现 README 中「路由+kernel 397.1 ms/层 @ S=55969」这类数字。

用法：
    python verify/verify_kernel_speed.py --seq 16174 --layers 50 --iters 5
    python verify/verify_kernel_speed.py --seq 0        # 跑内置三个档位

输出：每层路由 ms、路由+kernel ms、dense SDPA ms，并按 --layers 外推每步。
注：S 会自动向下取整到 64 的倍数（kernel 按 64 分块）。
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN))
import routing  # noqa: E402

EXT = ".so" if sys.platform.startswith("linux") else ".pyd"
_CANDIDATES = sorted(PLUGIN.glob(f"comfy_v100_solattn_cuda*{EXT}"))
if not _CANDIDATES:
    raise SystemExit(f"未找到 kernel：{PLUGIN}/comfy_v100_solattn_cuda*{EXT}")
torch.ops.load_library(str(_CANDIDATES[0]))

H, D = 56, 128


def build(S, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(S, H, D, device="cuda", dtype=torch.float16) * 0.3
    k = torch.randn(S, H, D, device="cuda", dtype=torch.float16) * 0.3
    v = torch.randn(S, H, D, device="cuda", dtype=torch.float16) * 0.3
    return q, k, v


def bench(fn, iters):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return min(ts)


def run_s(S, layers, iters, tau, topk):
    q, k, v = build(S)
    scale = 1.0 / math.sqrt(D)
    route = lambda: routing.build_sparse_csr(  # noqa: E731
        q, k, tau=tau, scale=scale, sink_tokens=1024, topk_k=topk)
    cnt, off, ccnt, cidx = route()
    dens = float(cnt.float().mean().item()) / max((S + 63) // 64, 1)
    cu = torch.tensor([0, S], dtype=torch.int32, device="cuda")

    t_route = bench(route, iters)
    t_full = bench(lambda: torch.ops.comfy_v100_solattn_cuda.varlen_fwd_sparse(
        q, k, v, None, cu, cu, cnt, off, ccnt, cidx, S, S, scale), iters)

    q4 = q.transpose(0, 1).unsqueeze(0).contiguous()
    k4 = k.transpose(0, 1).unsqueeze(0).contiguous()
    v4 = v.transpose(0, 1).unsqueeze(0).contiguous()
    t_dense = bench(lambda: torch.nn.functional.scaled_dot_product_attention(
        q4, k4, v4, scale=scale), max(1, iters // 2))

    print(f"\n===== S={S:,}  密度≈{dens * 100:.1f}%  (×{layers} 层外推) =====")
    print(f"路由            {t_route:8.1f} ms/层  ×{layers} = {t_route * layers / 1000:6.1f} s/步")
    print(f"路由+kernel     {t_full:8.1f} ms/层  ×{layers} = {t_full * layers / 1000:6.1f} s/步")
    print(f"dense SDPA      {t_dense:8.1f} ms/层  ×{layers} = {t_dense * layers / 1000:6.1f} s/步")
    print(f"稀疏 vs dense   {t_dense / t_full:.2f}×")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=0, help="0 = 内置档位 24514/43114/55969")
    ap.add_argument("--layers", type=int, default=50, help="H3 DiT 层数（外推用）")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--topk", type=int, default=32)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 设备")
    print(f"{torch.cuda.get_device_name(0)}  kernel={_CANDIDATES[0].name}  "
          f"tau={a.tau} topk={a.topk}")
    for raw in ([a.seq] if a.seq else [24514, 43114, 55969]):
        S = raw // 64 * 64
        try:
            run_s(S, a.layers, a.iters, a.tau, a.topk)
        except torch.cuda.OutOfMemoryError:
            print(f"\nS={S}: OOM（16GB 上限）")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
