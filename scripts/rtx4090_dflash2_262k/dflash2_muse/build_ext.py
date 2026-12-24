"""Build and audit dflash2_cuda.pyd offline. No CUDA runtime or device probes."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUDA = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1")
MSVC = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.52.37025")
KIT = Path(r"C:\Program Files (x86)\Windows Kits\10")
SDK = "10.0.26100.0"
MODULE = "dflash2_cuda"
MAX_REGISTERS = 64
EXPORTS = (
    "_SuffixIndex",
    "w4a16_q4_gemm", "w4a16_q4_gemm_b1", "bf16_projection", "embed_raw_q4", "fill_block_embed_raw",
    "rms_norm", "grouped_conv_prepare", "grouped_conv_finish_add_norm", "swiglu_bf16",
    "inject_kv_scatter", "inject_kv_scatter_host", "dflash2_swa_bidir_attn",
    "topk16_vocab", "selector_lattice_tree", "apply_tip_graft", "gpu_tip31_graft",
    "match_and_gather_taps",
)
NVFLAGS = (
    "--use-local-env", "-allow-unsupported-compiler", "-std=c++17", "-O3", "-arch=sm_89",
    "-Xptxas=-v", "--fmad=true", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
    "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
    "-Xcompiler=/MD,/EHsc,/Zc:__cplusplus,/utf-8", "-DNDEBUG",
)


def diagnostics(log):
    issue = re.search(r"(?im)^.*\b(?:warning|error|fatal)\b.*$", log)
    if issue:
        raise RuntimeError(issue[0])


def resources(log):
    diagnostics(log)
    reports = re.findall(
        r"Function properties for (\S+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, "
        r"(\d+) bytes spill loads\s+ptxas info\s*: Used (\d+) registers([^\n]*)", log)
    compiled = re.findall(r"Compiling entry function '(\S+)' for 'sm_89'", log)
    if not compiled or sorted(compiled) != sorted(r[0] for r in reports):
        raise RuntimeError("Missing PTXAS kernel resource reports")
    data = {}
    for name, stack, stores, loads, regs, other in reports:
        limit = 32 if "apply_tip_graft_kernel" in name else MAX_REGISTERS
        if "gpu_tip31_graft_kernel" in name:
            limit = 48
        if any(map(int, (stack, stores, loads))) or int(regs) > limit:
            raise RuntimeError(f"Exceeded stack/spill/register budget in {name} ({stack}/{stores}/{loads}/{regs})")
        smem = re.search(r"(\d+) bytes smem", other)
        data[name] = dict(registers=int(regs), shared_bytes=int(smem[1]) if smem else 0,
                          stack_bytes=int(stack), spill_stores_bytes=int(stores),
                          spill_loads_bytes=int(loads))
    return data


def audit(binary, env, data):
    dump = subprocess.check_output([CUDA / "bin/cuobjdump.exe", "--dump-sass", binary],
                                   env=env, cwd=binary.parent, text=True, stderr=subprocess.STDOUT)
    diagnostics(dump)
    if set(re.findall(r"arch\s*=\s*(sm_\w+)", dump)) != {"sm_89"}:
        raise RuntimeError("Expected only SM89 SASS")
    required = ("w4a16_q4_gemm_kernelILi128", "w4a16_q4_gemm_kernelILi256",
                "bf16_projection_kernel", "dflash2_swa_bidir_attn_kernel",
                "selector_lattice_tree_kernel")
    seen, audited = set(), set()
    for body in dump.split("Function : ")[1:]:
        name = body.partition("\n")[0].strip()
        if name in audited or name not in data:
            raise RuntimeError(f"Unexpected SASS function {name}")
        audited.add(name)
        stats = data[name]
        stats.update(streaming_loads=body.count("LDG.E.EF.128"),
                     vector_loads=len(re.findall(r"\bLDG(?:\.\w+)*\.128\b", body)),
                     vector_stores=len(re.findall(r"\bSTG(?:\.\w+)*\.128\b", body)),
                     bf16_mma=body.count("HMMA.16816.F32.BF16"),
                     async_copies=body.count("LDGSTS."), shared_matrix_loads=body.count("LDSM."),
                     local_loads=len(re.findall(r"\bLDL\b", body)),
                     local_stores=len(re.findall(r"\bSTL\b", body)))
        if stats["local_loads"] or stats["local_stores"]:
            raise RuntimeError(f"Local-memory traffic in {name}")
        if "topk_shards_kernelILi25E" in name and stats["streaming_loads"] < 3:
            raise RuntimeError("Expected three vectorized full-vocabulary loads")
        if "gpu_tip31_graft_kernel" in name and not stats["vector_loads"]:
            raise RuntimeError("Missing vectorized history scan")
        if "grouped_conv_prepare_kernel" in name and not (
                stats["vector_loads"] >= 4 and stats["vector_stores"]):
            raise RuntimeError("Missing vectorized grouped convolution")
        for op in required:
            if op in name:
                if not stats["bf16_mma"] or ("selector" not in op and not stats["streaming_loads"]):
                    raise RuntimeError(f"Missing streaming loads or BF16 MMA in {name}")
                if "gemm" in op and not stats["async_copies"]:
                    raise RuntimeError("Missing asynchronous X staging")
                if "attn" in op and not stats["shared_matrix_loads"]:
                    raise RuntimeError("Missing attention matrix loads")
                print(f"SASS {name} {stats}", flush=True)
                seen.add(op)
    if seen != set(required) or audited != data.keys():
        raise RuntimeError("Incomplete SASS coverage")
    for kernel in ("topk_shards_kernelILi4E", "topk_shards_kernelILi8E",
                   "topk_shards_kernelILi25E", "topk_merge_kernel", "match_path_kernel",
                   "gather_taps_kernel", "apply_tip_graft_kernel", "gpu_tip31_graft_kernel",
                   "grouped_conv_prepare_kernel", "rms_kernelILb1E"):
        if not any(kernel in name for name in data):
            raise RuntimeError(f"Missing SM89 kernel {kernel}")


def main():
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise SystemExit("Use the Windows x64 unsloth_studio interpreter")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
                      TMP=str(HERE), TEMP=str(HERE), TMPDIR=str(HERE))
    import torch
    if not torch.version.cuda or torch.cuda.is_initialized():
        raise RuntimeError("Expected CUDA PyTorch with CUDA uninitialized")
    torch_dir = Path(torch.__file__).resolve().parent
    cc = MSVC / "bin/Hostx64/x64"
    nvcc = CUDA / "bin/nvcc.exe"
    inc = [
        MSVC / "include", *(KIT / "Include" / SDK / d for d in ("ucrt", "shared", "um", "winrt")),
        CUDA / "include", Path(sysconfig.get_path("include")),
        torch_dir / "include", torch_dir / "include/torch/csrc/api/include",
    ]
    libs = [
        MSVC / "lib/x64", *(KIT / "Lib" / SDK / d / "x64" for d in ("ucrt", "um")),
        CUDA / "lib/x64", Path(sys.base_prefix) / "libs", torch_dir / "lib",
    ]
    for path in [cc / "cl.exe", cc / "link.exe", nvcc, *inc, *libs]:
        if not path.exists():
            raise FileNotFoundError(path)
    env = os.environ.copy()
    for name in ("CL", "_CL_", "LINK", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        env.pop(name, None)
    env["INCLUDE"] = os.pathsep.join(map(str, inc))
    env["LIB"] = os.pathsep.join(map(str, libs))
    env["PATH"] = os.pathsep.join(map(str, [
        cc, CUDA / "bin", CUDA / "bin/x64", KIT / "bin" / SDK / "x64",
        torch_dir / "lib", Path(sys.executable).parent, Path(sys.base_prefix),
        Path(os.environ["SystemRoot"]) / "System32", Path(os.environ["SystemRoot"]),
    ]))
    env["CUDA_PATH"] = str(CUDA)
    src = HERE / f"{MODULE}.cu"
    out = HERE / f"{MODULE}.pyd"

    def run(cwd, *command):
        print(Path(command[0]).name, flush=True)
        result = subprocess.run(list(map(str, command)), cwd=cwd, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        diagnostics(result.stdout)
        return result.stdout

    with tempfile.TemporaryDirectory(prefix="df-", dir=HERE) as tmp:
        env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        log = run(tmp, nvcc, *NVFLAGS, "-ccbin", cc, "-c", src, "-o", "kernels.obj")
        data = resources(log)
        if "--kernels-only" in sys.argv:
            audit(Path(tmp) / "kernels.obj", env, data)
            return
        run(tmp, cc / "cl.exe", "/nologo", "/c", "/TP", "/O2", "/MD", "/EHsc",
            "/std:c++17", "/Zc:__cplusplus", "/bigobj", "/utf-8", "/DNDEBUG",
            "/DNOMINMAX", "/DMUSE_DFLASH2_BINDINGS", f"/DTORCH_EXTENSION_NAME={MODULE}",
            "/Fobindings.obj", src)
        run(tmp, cc / "link.exe", "/NOLOGO", "/DLL", "/INCREMENTAL:NO", "/MACHINE:X64",
            f"/OUT:{out.name}", "kernels.obj", "bindings.obj", "cudart.lib", "c10.lib",
            "c10_cuda.lib", "torch.lib", "torch_cpu.lib", "torch_cuda.lib", "torch_python.lib",
            f"python{sys.version_info.major}{sys.version_info.minor}.lib")
        audit(Path(tmp) / out.name, env, data)
        probe = f"""
import os, pathlib, torch
assert os.environ['CUDA_VISIBLE_DEVICES'] == '-1' and not torch.cuda.is_initialized()
import {MODULE} as ext
assert pathlib.Path(ext.__file__).resolve() == pathlib.Path({out.name!r}).resolve()
assert all(callable(getattr(ext, fn)) for fn in {EXPORTS!r})
assert ext.HIST_CAP == 16384
assert ext.STOP_WORDS == 3 + (202048 + 31) // 32
assert ext._SuffixIndex([1,2,3,4,9,1,2,3,4]).match(1) == [9]
assert ext._SuffixIndex([]).match_after([1,2,3,7,1,2,3], max_len=1) == [7]
assert not torch.cuda.is_initialized()
print('CPU import OK', ext.__file__, 'CUDA initialized =', torch.cuda.is_initialized())
"""
        run(tmp, sys.executable, "-B", "-c", probe)
        os.replace(Path(tmp) / out.name, out)
        run(HERE, sys.executable, "-B", "-c", probe)
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization in build")
    receipt = {
        "torch": str(torch.__version__), "python": sys.executable,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "nvcc": str(nvcc),
        "flags": NVFLAGS, "msvc": str(cc), "sdk": SDK, "arch": "sm_89",
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "kernels": len(data), "max_registers": max(v["registers"] for v in data.values()),
        "stack_bytes": sum(v["stack_bytes"] for v in data.values()),
        "spill_stores_bytes": sum(v["spill_stores_bytes"] for v in data.values()),
        "spill_loads_bytes": sum(v["spill_loads_bytes"] for v in data.values()),
        "local_loads": sum(v["local_loads"] for v in data.values()),
        "local_stores": sum(v["local_stores"] for v in data.values()),
        "compiler_errors": 0, "compiler_warnings": 0, "torch_cuda_initialized": False,
        "registers": {k: v["registers"] for k, v in data.items()}, "exports": EXPORTS,
        "sass": data, "gpu_tests_run": False,
        "instruction_names": {"streaming_loads": "LDG.E.EF.128", "bf16_mma": "HMMA.16816.F32.BF16",
                              "async_copies": "LDGSTS", "shared_matrix_loads": "LDSM"},
    }
    (HERE / "build_validation.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("SM89 audit " + " ".join(f"{k}={receipt[k]}" for k in (
        "kernels", "compiler_errors", "compiler_warnings", "max_registers", "stack_bytes",
        "spill_stores_bytes", "spill_loads_bytes", "local_loads", "local_stores")))
    print(f"Installed {out} ({out.stat().st_size:,} bytes) SHA256={receipt['binary_sha256']}")


if __name__ == "__main__":
    main()
