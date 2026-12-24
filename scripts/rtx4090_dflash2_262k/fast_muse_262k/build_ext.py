"""CPU-only Windows build. Run with the target interpreter from unsloth_studio."""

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
MODULE = "muse_262k_cuda"
DP4A_M = (1, 2, 4, 6)
IMMA_M = (8, 12, 16, 24, 32)
IMMA_PTX = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
EXPORTS = (
    "embed_tok_norm_m_b1", "w4a8_dp4a_gemm_m_b1", "w4a8_dp4a_gemv_shortlist",
    "qkv_cache_262k_m_b1", "attention_swa_ring_tree_m_b1", "attention_global_q4_tree_m_b1",
    "prefill_write_q4_kv_b1", "gather_262k_b1", "residual_norm_quant_m_b1",
    "swiglu_quant_m_b1", "softcap_argmax_m_b1", "kv_commit_262k_b1",
    "kv_commit_262k_gpu_b1", "set_imma_small_n_warps", "get_imma_small_n_warps",
    "set_imma_v6_config", "get_imma_v6_config",
    "set_imma_down_warps", "get_imma_down_warps",
)


def check_diagnostics(log: str) -> None:
    diagnostic = re.search(r"(?im)^.*\b(?:warning|error)\b.*$", log)
    if diagnostic:
        raise RuntimeError(f"Compiler diagnostic: {diagnostic[0]}")


def check_spills(log: str) -> int:
    check_diagnostics(log)
    reports = re.findall(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if (not reports or len(reports) != log.count("Compiling entry function")
            or any(any(map(int, report)) for report in reports)):
        raise RuntimeError("Incomplete PTXAS report, stack frame or register spills, see compiler output")
    print(f"PTXAS confirmed zero stack and zero spills across {len(reports)} kernels", flush=True)
    return len(reports)


def check_local_memory(sass, expected):
    functions = re.findall(r"Function : (\S+)", sass)
    if len(functions) != len(expected) or set(functions) != set(expected):
        raise RuntimeError("SASS entry list differs from compiler reports")
    if re.search(r"\b(?:LDL|STL)\b", sass):
        raise RuntimeError("Unexpected SASS local memory access (LDL/STL)")
    print(f"SASS verified 0 LDL and 0 STL across {len(functions)} kernels", flush=True)


def check_sass(binary: Path, env: dict, *, detailed=False, registers=None):
    sass = subprocess.check_output([CUDA / "bin/cuobjdump.exe", "--dump-sass", binary],
                                   env=env, text=True)
    ptx = subprocess.check_output([CUDA / "bin/cuobjdump.exe", "--dump-ptx", binary],
                                  env=env, text=True)
    if "arch = sm_89" not in sass or ".target sm_89" not in ptx:
        raise RuntimeError("Missing sm_89 device code or embedded PTX")
    entries = {entry.partition("(")[0].strip(): entry for entry in ptx.split(".entry ")[1:]}
    check_local_memory(sass, entries if registers is None else registers)
    variants = []
    attention = {}
    softcap = []
    found = set()
    rows = set()
    for body in sass.split("Function : ")[1:]:
        name = body.partition("\n")[0].strip()
        match = re.search(r"(residual|embedding|swiglu|finish_down)_kernelILi(\d+)E(?:Lb([01])E)?", name)
        if match:
            kind, m, capture = match[1], int(match[2]), match[3] == "1"
            rows.add((kind, m, capture))
            if kind in ("residual", "embedding"):
                if body.count("LDG.E.128") < (8 if kind == "residual" else 4):
                    raise RuntimeError(f"Missing vector norm weights in {name}")
            elif kind == "swiglu" and body.count("LDG.E.64") != 10:
                raise RuntimeError(f"Unexpected SwiGLU gate/up loads in {name}")
            elif kind == "finish_down" and (body.count("FFMA") != 6 or "ATOM" in body):
                raise RuntimeError(f"Expected three ordered FP32 pair updates in {name}")
        match = re.search(r"merge_gated_quant_kernelILb([01])E", name)
        if match:
            save = match[1] == "1"
            rows.add(("merge", 0, save))
            # A lane reads a single float2 split state. The only other 64-bit
            # load is the four BF16 gate values.
            if (body.count("STG.E.64") != int(save) or body.count("LDG.E.128") != 4
                    or body.count("LDG.E.64") != 2
                    or body.count("SHFL.IDX") != 8 or "MUFU.EX2" not in body):
                raise RuntimeError(f"Unexpected fused attention merge loads, broadcasts or stores in {name}")
        match = re.search(r"attention_(global_q4|swa_ring)_tree_m_b1_kernelILi(\d+)E", name)
        if match:
            kind, stage = match[1], int(match[2])
            item = dict(name=name, max_stage=stage, streaming_loads=body.count("LDG.E.EF.128"),
                        bf16_mma=body.count("HMMA.16816.F32.BF16"),
                        tf32_mma=body.count("HMMA.1688.F32.TF32"),
                        key_matrices=body.count("LDSM.16.M88.4"),
                        value_matrices=body.count("LDSM.16.MT88.4"),
                        block_barriers=body.count("BAR.SYNC"), fp32_fma=body.count("FFMA"),
                        exp2=body.count("MUFU.EX2"))
            # Both two-warp schedules use one LDSM.x4 per A fragment and
            # transpose the four probability fragments once per tile.
            qk, _, pv = body.partition("MUFU.EX2")
            item.update(qk_mma=qk.count("HMMA."), pv_mma=pv.count("HMMA."),
                        probability_transposes=pv.count("MOVM.16.MT88"))
            # Two head states and 8 float4 accumulators, only in the epilogue.
            item.update(partial_stores=body.count("STG."), candidate_z="SR_CTAID.Z" in body)
            if (not item["candidate_z"] or item["partial_stores"] != 34
                    or body.count("STG.E.64") != 2 or "STG." in body.rpartition("HMMA.")[0]):
                raise RuntimeError(f"Unexpected split-KV scheduling or intermediate output: {item}")
            # Publish plus conditional reuse (every SWA tile after the first,
            # or a Global tile sharing the second buffer with hybrid history).
            if ((kind, stage) in attention or item["streaming_loads"] < (4 if kind == "global_q4" else 2)
                    or item["tf32_mma"] or not item["exp2"]
                    or item["block_barriers"] != 2 or item["probability_transposes"] != 4
                    or item["key_matrices"] != 16 or item["key_matrices"] != item["value_matrices"]
                    or item["qk_mma"] != item["key_matrices"]
                    or item["pv_mma"] != item["value_matrices"]
                    or body.count("HMMA.") != item["bf16_mma"]):
                raise RuntimeError(f"Unexpected streaming, QK or PV instructions: {item}")
            attention[kind, stage] = item
        match = re.search(r"softcap_kernelILi(\d+)ELb([01])E", name)
        if match:
            save = match[2] == "1"
            writes = body.count("STG.E.128")
            if bool(writes) != save or body.count("STG.E.64") != 1 or body.count("STG.") != writes + 1:
                raise RuntimeError(f"Unexpected softcap output stores in {name}")
            softcap.append(dict(name=name, m=int(match[1]), save_logits=save,
                                logits_stores=writes, id_stores=1))
        if not ("gemm_kernel" in name or "gemv_kernel" in name):
            continue
        loads = body.count("LDG.E.EF.128")
        dots = body.count("IDP.4A.U8.S8")
        shape = re.search(r"gem([vm])_kernelILi(\d+)ELi(\d+)E(?:Li(\d+)E)?(?:Lb([01])ELb([01])E)?", name)
        if not shape:
            raise RuntimeError(f"Could not identify projection shape in {name}")
        k = int(shape[2])
        m = int(shape[3]) if shape[1] == "m" else 1
        warps = int(shape[4]) if m in IMMA_M else int(shape[3]) if m == 1 else 4
        prefetch = shape[5] == "1"
        split = shape[6] == "1"
        # CUDA 13.1 cuobjdump prints IMMA.16832.S8.S8 with implicit S32.
        # Independently require explicit S32 inputs/outputs in this PTX entry.
        ops = re.findall(r"\bIMMA\.16832\.(?:S32\.)?S8\.S8(?=\s)", body)
        passes = (m + 15) // 16
        mma = len(ops)
        ffma = body.count("FFMA")
        codes = body.count("LDGSTS.E.BYPASS.128")
        shared = body.count("LDS.128")
        sums = len(re.findall(r"\bLDGSTS\.E\s", body)) if m in IMMA_M else body.count("LDGSTS.E.64")
        if loads < 1 or (m > 1 and (loads != (4 if prefetch else 2) or not codes or not sums or not shared)):
            raise RuntimeError(f"Missing streaming or activation staging instructions in {name}")
        if m in IMMA_M:
            # The loop with lookahead has two prologue loads plus two guarded
            # next-group loads. Both pairs must precede the first MMA.
            if body.partition("IMMA.")[0].count("LDG.E.EF.128") != loads:
                raise RuntimeError(f"Late weight issue in {name}")
            outputs = 2 * ((m + 7) // 8)
            # Split-K stores one corrected operand per suffix group plus a
            # prefix. PTXAS may share correction FMAs between the two paths.
            if (mma != passes * 8 or mma != body.count("IMMA.") or dots
                    or entries.get(name, "").count(IMMA_PTX) != mma
                    or not (2 * outputs <= ffma <= (2 + split) * outputs)
                    or (split and body.count("STG.E.64") != outputs)):
                raise RuntimeError(f"Unexpected IMMA/S32 or correction counts in {name}: {mma}/{ffma}")
        elif body.count("IMMA.") or dots != loads * 8 * m or (m > 1 and ffma != 4):
            raise RuntimeError(f"Unexpected IDP.4A.U8.S8 / FFMA counts in {name}: {dots}/{ffma}")
        found.add((m, k, warps, prefetch, split))
        variants.append(dict(name=name, m=m, k=k, warps=warps, streaming_loads=loads, mixed_dp4a=dots,
                             prefetch_w=prefetch, down_split_k=2 if split else 1,
                             imma_s32=mma, imma_opcode=ops[0] if mma else None, fp32_fma=ffma,
                             candidate_passes=passes, async_code_copies=codes,
                             async_sum_copies=sums, shared_loads=shared))
    expected = {(m, k, 8 if m == 1 else 4, False, False)
                for m in DP4A_M for k in (4096, 6656, 19968)}
    expected.add((1, 6656, 4, False, False))
    expected.update((m, k, w, prefetch, split) for m in IMMA_M for k in (4096, 6656, 19968)
                    for w in ((1, 2, 4, 8) if k == 6656 else (1, 2, 4))
                    for prefetch in (False, True) for split in ((False, True) if k == 19968 else (False,)))
    if found != expected or len(variants) != len(expected):
        raise RuntimeError(f"Missing {expected - found} or unexpected {found - expected} projections")
    expected_rows = {(kind, m, flag) for kind in ("embedding", "residual", "swiglu")
                     for m in DP4A_M + IMMA_M for flag in ((False, True) if kind == "residual" else (False,))}
    expected_rows.update(("finish_down", m, False) for m in IMMA_M)
    expected_rows.update(("merge", 0, save) for save in (True, False))
    if rows != expected_rows:
        raise RuntimeError(f"Missing or unexpected row kernels: {rows ^ expected_rows}")
    print(f"SASS LDG.E.EF.128 in {len(variants)} projections, 13 IDP.4A.U8.S8 and 130 signed IMMA."
          " PTX verified", IMMA_PTX, flush=True)
    if set(attention) != {(kind, s) for kind in ("global_q4", "swa_ring") for s in (16, 32)}:
        raise RuntimeError("Expected both 16- and 32-slot global and SWA kernels")
    if {(v["m"], v["save_logits"]) for v in softcap} != {
            (m, save) for m in DP4A_M + IMMA_M for save in (True, False)}:
        raise RuntimeError("Missing a softcap specialization")
    for kind, item in attention.items():
        print(f"SASS {kind} BF16 QK and PV: {item}", flush=True)
    print("SASS all 9 IDs-only softcap kernels store one int64 and no logits", flush=True)
    for kind in ("global_q4", "swa_ring"):
        attention[kind, 16]["wide"] = attention[kind, 32]
    result = variants, attention["global_q4", 16]
    return (*result, attention["swa_ring", 16], softcap) if detailed else result


def check_resources(binary: Path, env: dict, registers: dict, *, detailed=False):
    variants, packed, swa, softcap = check_sass(binary, env, detailed=True, registers=registers)
    usage = subprocess.check_output([CUDA / "bin/cuobjdump.exe", "--dump-resource-usage", binary],
                                    env=env, text=True)
    resources = re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", usage)
    if (len(resources) != len(registers) or
            {name: int(reg) for name, reg, _, _ in resources} != {k: int(v) for k, v in registers.items()}
            or any(int(stack) or int(local) for _, _, stack, local in resources)):
        raise RuntimeError("Binary register, stack or local memory reports disagree with PTXAS")
    print(f"cuobjdump verified zero stack and local memory for {len(resources)} entries", flush=True)
    for name, used in registers.items():
        if (any(s in name for s in ("merge_gated_quant", "residual_kernel", "embedding_kernel",
                                    "swiglu_kernel", "finish_down_kernel")) and int(used) > 64):
            raise RuntimeError(f"Register budget exceeded: {name} uses {used} > 64")
    for item in [*variants, packed, packed["wide"], swa, swa["wide"], *softcap]:
        used = int(registers[item["name"]])
        limit = 80 if item is swa or item is swa["wide"] else 64
        if item.get("prefetch_w") or item.get("down_split_k") == 2:
            if item["m"] > 16:
                limit = 80
            elif item["prefetch_w"] and item["down_split_k"] == 2:
                limit = 72
        if used > limit:
            raise RuntimeError(f"Register budget exceeded: {item['name']} uses {used} > {limit}")
        item["registers"] = used
    print("PTXAS max projection registers by (prefetch, split K):",
          {(p, s): max(v["registers"] for v in variants if v["prefetch_w"] == p and v["down_split_k"] == s)
           for p in (False, True) for s in (1, 2)}, flush=True)
    print("PTXAS max registers per row kernel:",
          {kind: max(int(r) for name, r in registers.items() if kind + "_kernel" in name)
           for kind in ("residual", "embedding", "merge_gated_quant", "swiglu", "finish_down")}, flush=True)
    for kind, kernel in (("global", packed), ("SWA", swa)):
        print(f"PTXAS {kind} registers (16, 32):", kernel["registers"], kernel["wide"]["registers"],
              flush=True)
    return (variants, packed, swa, softcap) if detailed else (variants, packed)


def main() -> None:
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise SystemExit("Use 64-bit Windows Python with CUDA PyTorch installed.")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import torch

    if torch.version.cuda is None or torch.cuda.is_initialized():
        raise RuntimeError("Expected a CUDA PyTorch wheel with no active CUDA context")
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
    # Keep the child environment short even on machines with very long PATHs.
    env["PATH"] = os.pathsep.join(map(str, [
        cc, CUDA / "bin", CUDA / "bin/x64", KIT / "bin" / SDK / "x64",
        torch_dir / "lib", Path(sys.executable).parent, Path(sys.base_prefix),
        Path(os.environ["SystemRoot"]) / "System32", Path(os.environ["SystemRoot"]),
    ]))
    env["CUDA_PATH"] = str(CUDA)
    src = HERE / "muse_262k_cuda.cu"
    out = HERE / (MODULE + ".pyd")
    print(f"Building {out.name} for Python {sys.version.split()[0]} / torch {torch.__version__} / sm_89", flush=True)

    def run(cwd, *command):
        print(f"  {Path(command[0]).name}", flush=True)
        result = subprocess.run(list(map(str, command)), cwd=cwd, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        print(result.stdout, end="", flush=True)
        result.check_returncode()
        check_diagnostics(result.stdout)
        return result.stdout

    # Separate host compilation avoids passing the PyTorch headers through nvcc.
    # --use-local-env also explicitly prevents nvcc from launching a VS setup script.
    with tempfile.TemporaryDirectory(prefix="long-", dir=HERE) as tmp:
        log = run(tmp, nvcc, "--use-local-env", "-allow-unsupported-compiler", "-ccbin", cc,
            "-std=c++17", "-O3", "-arch=sm_89", "-Xptxas=-v",
            # Preserve normal division, sqrt and denormals. GEMV needs ordered FMAs.
            "--fmad=true", "--prec-div=true", "--prec-sqrt=true", "--ftz=false",
            # VS 18's STL has a separate CUDA version gate from nvcc's host check.
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "-Xcompiler=/MD,/EHsc,/Zc:__cplusplus,/utf-8", "-DNDEBUG",
            "-c", src, "-o", "kernels.obj")
        kernels = check_spills(log)
        registers = dict(re.findall(r"Function properties for (\S+)\s+0 bytes stack frame,"
                                    r" 0 bytes spill stores, 0 bytes spill loads\s+"
                                    r"ptxas info\s*: Used (\d+) registers", log))
        if len(registers) != kernels:
            raise RuntimeError("Expected a complete zero-stack register report for every kernel")
        if "--kernels-only" in sys.argv:
            check_resources(Path(tmp) / "kernels.obj", env, registers)
            return
        run(tmp, cc / "cl.exe", "/nologo", "/c", "/TP", "/O2", "/MD", "/EHsc",
            "/std:c++17", "/Zc:__cplusplus", "/bigobj", "/utf-8", "/DNDEBUG",
            "/DNOMINMAX", "/DMUSE_BINDINGS", f"/DTORCH_EXTENSION_NAME={MODULE}",
            "/Fobindings.obj", src)
        run(tmp, cc / "link.exe", "/NOLOGO", "/DLL", "/INCREMENTAL:NO", "/MACHINE:X64",
            f"/OUT:{out.name}", "kernels.obj", "bindings.obj", "cudart.lib", "c10.lib",
            "c10_cuda.lib", "torch.lib", "torch_cpu.lib", "torch_cuda.lib", "torch_python.lib",
            f"python{sys.version_info.major}{sys.version_info.minor}.lib")
        variants, packed, swa, softcap = check_resources(Path(tmp) / out.name, env, registers, detailed=True)
        probe = f"""
import os, pathlib, sys
if 'native-first' in sys.argv:
    dlls = os.add_dll_directory({str(torch_dir / 'lib')!r})
else:
    import torch
import {MODULE} as ext
import torch
assert pathlib.Path(ext.__file__).resolve() == pathlib.Path({out.name!r}).resolve()
assert all(callable(getattr(ext, fn)) for fn in {EXPORTS!r})
assert ext.get_imma_small_n_warps() == 4
assert ext.get_imma_down_warps() == 0
assert ext.get_imma_v6_config() == (True, 4, 1)
assert (ext.NORM_THREADS, ext.RMS_CHAINS) == (512, 128)
assert (ext.SPLITS, ext.GTILE, ext.SWA_SPLITS, ext.SWA_TILES_PER_SPLIT, ext.SWA_SPAN) == (32, 32, 16, 4, 128)
assert not torch.cuda.is_initialized()
print("Max global dynamic shared bytes =", ext.MAX_CARRY_BYTES)
print("Wide global dynamic shared bytes =", ext.WIDE_GLOBAL_BYTES)
print('CPU import OK', ext.__file__, 'CUDA initialized =', torch.cuda.is_initialized())
"""
        run(tmp, sys.executable, "-B", "-c", probe, "native-first")
        os.replace(Path(tmp) / out.name, out)
    installed = run(HERE, sys.executable, "-B", "-c", probe)
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization in CPU-only build")
    def static_shared(item):
        smem = re.search(r"Function properties for " + re.escape(item["name"])
                         + r"\s+[^\n]+\s+ptxas info[^\n]*?(\d+) bytes smem", log)
        return int(smem[1]) if smem else 0

    dynamic = int(re.search(r"Max global dynamic shared bytes = (\d+)", installed)[1])
    wide = int(re.search(r"Wide global dynamic shared bytes = (\d+)", installed)[1])
    if static_shared(packed) != 44544 or dynamic != 0:
        raise RuntimeError("Expected two 32-row global buffers, 16 staging rows and zero carry")
    if (wide != 56320 or static_shared(packed["wide"]) != 0
            or static_shared(swa) != 27136 or static_shared(swa["wide"]) != 38912):
        raise RuntimeError("Unexpected wide global or SWA shared storage")
    receipt = {
        "torch": str(torch.__version__), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "nvcc": str(nvcc), "msvc": str(cc), "sdk": SDK, "arch": "sm_89",
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "kernels": kernels, "spill_stores_bytes": 0, "spill_loads_bytes": 0,
        "stack_bytes": 0, "local_bytes": 0, "ldl_count": 0, "stl_count": 0,
        "compiler_errors": 0, "compiler_warnings": 0, "torch_cuda_initialized": torch.cuda.is_initialized(),
        "global_attention_shared_bytes": static_shared(packed),
        "global_attention_max_dynamic_bytes": dynamic,
        "swa_attention_shared_bytes": static_shared(swa),
        "wide_global_attention_shared_bytes": static_shared(packed["wide"]),
        "wide_global_attention_dynamic_bytes": wide,
        "wide_swa_attention_shared_bytes": static_shared(swa["wide"]),
        "sass": {
            "global_qk": "HMMA.16816.F32.BF16", "global_pv": "HMMA.16816.F32.BF16",
            "swa_qk": "HMMA.16816.F32.BF16", "swa_pv": "HMMA.16816.F32.BF16",
            "projection_instructions": ["LDG.E.EF.128", "IDP.4A.U8.S8",
                                        *sorted({v["imma_opcode"] for v in variants if v["imma_s32"]})],
            "imma_ptx": IMMA_PTX, "imma_count": sum(v["imma_s32"] > 0 for v in variants),
            "prefetch_count": sum(v["prefetch_w"] for v in variants),
            "split_k_count": sum(v["down_split_k"] == 2 for v in variants),
            "merge_gated_quant_hot_bf16_stores": 0, "norm_threads": 512, "rms_chains": 128,
            "multi_token_staging": ["LDGSTS.E.BYPASS.128", "LDGSTS.E.64", "LDGSTS.E", "LDS.128"],
            "projection_count": len(variants),
        },
        "projections": variants, "global_attention": packed, "swa_attention": swa, "softcap": softcap,
        "registers": {k: int(v) for k, v in registers.items()}, "exports": EXPORTS,
    }
    (HERE / "build_validation.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Installed {out} ({out.stat().st_size:,} bytes)")
    print(f"Audit passed for {kernels} kernels: 0 errors, 0 warnings, 0 spill bytes, "
          "0 stack bytes, 0 LDL, 0 STL")


if __name__ == "__main__":
    main()
