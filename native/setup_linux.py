# -*- coding: utf-8 -*-
"""setup_linux.py — SolAttn (V100) Linux 编译入口（GCC + strip）。

与 setup.py（Windows/MSVC 专用）分离：Linux 用户编译 .so 请使用本文件。

用法：
    cd native
    CUDA_HOME=/usr/local/cuda-12.8 MAX_JOBS=8 python setup_linux.py build_ext --inplace

产物：comfy_v100_solattn_cuda.cpython-312-x86_64-linux-gnu.so（已 strip 调试符号）
"""
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
CSRC = ROOT / "csrc"
FLASH = CSRC / "flash_attn"


class LinuxBuildExtension(BuildExtension):
    """Linux：build 后 strip 调试符号（系统默认 -g 产生 DWARF，体积膨胀 ~6x；
    strip 后 ~1MB 与 Windows pyd 相当）。

    注意：inplace 复制在 run() 阶段完成，strip 必须放 run() 而非 build_extensions()。
    """

    def run(self):
        super().run()
        import subprocess

        for so in ROOT.glob("comfy_v100_solattn_cuda*.so"):
            subprocess.run(["strip", "--strip-debug", str(so)], check=False)


# SolAttn (V100) keep-or-drop sparse kernel only（flash-attn 官方 sparse kernel 的 sm70 适配）。
# 仅编译 varlen_fwd_sparse 一个 op；无 dense/backward op。
extension = CUDAExtension(
    name="comfy_v100_solattn_cuda",
    sources=[
        "csrc/flash_attn/flash_api.cpp",
        "csrc/flash_attn/flash_api_torch_lib.cpp",
        "csrc/flash_attn/src/flash_fwd_sparse_hdim128_sm70.cu",
    ],
    include_dirs=[
        str(FLASH),
        str(FLASH / "src"),
        str(CSRC / "common"),
        str(ROOT / "third_party" / "cutlass" / "include"),
    ],
    define_macros=[
        ("FLASH_NAMESPACE", "comfy_v100_solattn"),
        ("FLASHATTENTION_DISABLE_BACKWARD", None),
        ("FLASHATTENTION_DISABLE_DROPOUT", None),
        ("FLASHATTENTION_DISABLE_ALIBI", None),
        ("FLASHATTENTION_DISABLE_SOFTCAP", None),
        ("FLASHATTENTION_DISABLE_LOCAL", None),
        ("FLASHATTENTION_DISABLE_PYBIND", None),
        ("COMFY_V100_HDIM128_256_ONLY", None),
        ("CUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL", "1"),
        ("NOMINMAX", None),
    ],
    extra_compile_args={
        "cxx": ["-O3", "-std=c++17"],
        "nvcc": [
            "-O3",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-gencode=arch=compute_70,code=sm_70",
            "-Xcompiler=-fPIC",
            "-t", "8",                    # 单 .cu 内部并行编译（默认 1 线程）
            "-DFLASH_NAMESPACE=comfy_v100_solattn",
            "-DFLASHATTENTION_DISABLE_BACKWARD",
            "-DFLASHATTENTION_DISABLE_DROPOUT",
            "-DFLASHATTENTION_DISABLE_ALIBI",
            "-DFLASHATTENTION_DISABLE_SOFTCAP",
            "-DFLASHATTENTION_DISABLE_LOCAL",
            "-DFLASHATTENTION_DISABLE_PYBIND",
            "-DCOMFY_V100_HDIM128_256_ONLY",
            "-DCUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1",
            "-DNOMINMAX",
        ],
    },
)

setup(
    name="comfy-v100-solattn",
    version="1.3.0",
    ext_modules=[extension],
    cmdclass={"build_ext": LinuxBuildExtension.with_options(use_ninja=True)},
)
