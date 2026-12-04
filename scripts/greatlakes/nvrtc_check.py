"""Check, without a GPU, that mlx's CUDA backend can compile its runtime kernels: NVRTC
(the library mlx uses) compiles a kernel including every system header mlx's kernels
include, with the include paths mlx passes (its include folder, CCCL, $CUDA_HOME/include).

    CUDA_HOME=... mlx-venv/bin/python nvrtc_check.py      # run in the container; exit 1 on failure

mlx's CUDA wheel bundles CCCL, CuTe and CUTLASS but not the CUDA toolkit headers
(cuda_fp16.h, cooperative_groups.h, ...); without them the first generation fails with
"Can not find locations of CUDA headers" (job 212175). setup_mlx.sh installs them from
nvidia-cuda-runtime-cu12 and points CUDA_HOME there. Does not import mlx (that needs the
NVIDIA driver, absent on login nodes).
"""

import ctypes
import importlib.util
import os
import sys
from pathlib import Path

# The system headers mlx 0.32's runtime-compiled kernels include (from libmlx.so).
HEADERS = ["cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h", "cooperative_groups.h", "math_constants.h",
           "cuda/std/type_traits", "cuda/std/array", "cuda/std/tuple", "cuda/std/limits", "cuda/std/complex",
           "cuda/std/cmath", "cuda/cmath", "cuda/atomic", "cute/tensor.hpp", "cute/numeric/numeric_types.hpp",
           "cutlass/numeric_conversion.h", "cutlass/cutlass.h", "mlx/backend/cuda/device/config.h"]


def package_dir(name: str) -> Path:
    spec = importlib.util.find_spec(name)  # locates without importing
    if spec is None or not spec.submodule_search_locations:
        sys.exit(f"nvrtc check: package {name} not found")
    return Path(list(spec.submodule_search_locations)[0])


def main() -> int:
    mlx_inc = package_dir("mlx") / "include"
    nvrtc_lib = package_dir("nvidia") / "cuda_nvrtc" / "lib" / "libnvrtc.so.12"
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home or not (Path(cuda_home) / "include" / "cuda_fp16.h").is_file():
        print(f"  CUDA_HOME={cuda_home!r} has no include/cuda_fp16.h")
        return 1
    nvrtc = ctypes.CDLL(str(nvrtc_lib))
    major, minor = ctypes.c_int(), ctypes.c_int()
    nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    dirs = [mlx_inc, mlx_inc / "cccl", Path(cuda_home) / "include"]
    opts = [b"--gpu-architecture=sm_86", b"--device-as-default-execution-space"] + \
           [b"--include-path=" + str(d).encode() for d in dirs]
    failed = []
    for header in HEADERS:
        src = f"#include <{header}>\n__global__ void k(float* x) {{ x[0] = 1.f; }}\n".encode()
        prog = ctypes.c_void_p()
        nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"k.cu", 0, None, None)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        if rc != 0:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            failed.append(f"{header}: {' | '.join(log.value.decode(errors='replace').strip().splitlines()[:2])}")
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    print(f"  NVRTC {major.value}.{minor.value}, sm_86, CUDA_HOME={cuda_home}: "
          f"{len(HEADERS) - len(failed)}/{len(HEADERS)} of mlx's kernel headers compile")
    for line in failed:
        print("   FAIL", line)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
