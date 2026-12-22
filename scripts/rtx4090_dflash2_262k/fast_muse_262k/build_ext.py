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
EXPORTS = (
    "embed_tok_norm_m_b1", "w4a8_dp4a_gemm_m_b1", "w4a8_dp4a_gemv_shortlist",
    "qkv_cache_262k_m_b1", "attention_swa_ring_tree_m_b1", "attention_global_q4_tree_m_b1",
    "prefill_write_q4_kv_b1", "gather_262k_b1", "residual_norm_quant_m_b1",
    "swiglu_quant_m_b1", "softcap_argmax_m_b1", "kv_commit_262k_b1",
)


def check_diagnostics(log: str) -> None:
    diagnostic = re.search(r"(?im)^.*\b(?:warning|error)\b.*$", log)
    if diagnostic:
        raise RuntimeError(f"Compiler diagnostic: {diagnostic[0]}")


def check_spills(log: str) -> int:
    check_diagnostics(log)
    reports = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if (not reports or len(reports) != log.count("Compiling entry function")
            or any(int(stores) or int(loads) for stores, loads in reports)):
        raise RuntimeError("Incomplete PTXAS report or register spills, see compiler output")
    print(f"PTXAS confirmed zero spills across {len(reports)} kernels", flush=True)
    return len(reports)


def check_sass(binary: Path, env: dict, *, detailed=False):
    sass = subprocess.check_output([CUDA / "bin/cuobjdump.exe", "--dump-sass", binary],
                                   env=env, text=True)
    if "arch = sm_89" not in sass:
        raise RuntimeError("Missing sm_89 device code")
    variants = []
    attention = {}
    softcap = []
    found = set()
    for body in sass.split("Function : ")[1:]:
        name = body.partition("\n")[0].strip()
        match = re.search(r"attention_(global_q4|swa_ring)_tree_m_b1_kernel", name)
        if match:
            kind = match[1]
            item = dict(name=name, streaming_loads=body.count("LDG.E.EF.128"),
                        bf16_mma=body.count("HMMA.16816.F32.BF16"),
                        tf32_mma=body.count("HMMA.1688.F32.TF32"),
                        key_matrices=body.count("LDSM.16.M88.4"),
                        value_matrices=body.count("LDSM.16.MT88.4"),
                        block_barriers=body.count("BAR.SYNC"), fp32_fma=body.count("FFMA"),
                        exp2=body.count("MUFU.EX2"))
            # Global LDSM.x4 supplies one A fragment per MMA. SWA uses
            # each load as two B fragments. Count both sides of softmax.
            qk, _, pv = body.partition("MUFU.EX2")
            per_load = 1 if kind == "global_q4" else 2
            if kind == "global_q4":
                item.update(qk_mma=qk.count("HMMA."), pv_mma=pv.count("HMMA."),
                            probability_transposes=pv.count("MOVM.16.MT88"))
                if (item["block_barriers"] != 1 or item["probability_transposes"] != 4
                        or item["key_matrices"] != 16):
                    raise RuntimeError(f"Unexpected global tile schedule: {item}")
            if (kind in attention or item["streaming_loads"] < 2 or item["tf32_mma"]
                    or not item["exp2"] or not item["block_barriers"]
                    or item["key_matrices"] < 8 or item["key_matrices"] != item["value_matrices"]
                    or qk.count("HMMA.") != per_load * item["key_matrices"]
                    or pv.count("HMMA.") != per_load * item["value_matrices"]
                    or body.count("HMMA.") != item["bf16_mma"]):
                raise RuntimeError(f"Unexpected streaming, QK or PV instructions: {item}")
            attention[kind] = item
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
        shape = re.search(r"gem([vm])_kernelILi(\d+)ELi(\d+)E", name)
        if not shape:
            raise RuntimeError(f"Could not identify projection shape in {name}")
        k = int(shape[2])
        m = int(shape[3]) if shape[1] == "m" else 1
        # Every 16-byte packed word contributes 32 weights, i.e. exactly
        # eight 4-way integer products per activation. The 12/16 kernels
        # run the same dot body twice, retaining the loaded weight pair.
        passes = 2 if m > 8 else 1
        if loads < 1 or (m > 1 and loads != 2) or dots * passes != loads * 8 * m:
            raise RuntimeError(f"Unexpected LDG.E.EF.128 / IDP.4A.U8.S8 counts {loads}/{dots} in {name}")
        if m > 1 and (not all(op in body for op in ("LDGSTS.E.BYPASS.128", "LDGSTS.E.64", "LDS.128"))
                      or body.count("FFMA") != 4):
            raise RuntimeError(f"Missing staged codes, AG or paired FP32 corrections in {name}")
        found.add((m, k))
        variants.append(dict(name=name, m=m, k=k, streaming_loads=loads, mixed_dp4a=dots,
                             candidate_passes=passes, async_code_copies=body.count("LDGSTS.E.BYPASS.128"),
                             async_sum_copies=body.count("LDGSTS.E.64"), shared_loads=body.count("LDS.128")))
    expected = {(m, k) for m in (1, 2, 4, 6, 8, 12, 16) for k in (4096, 6656, 19968)}
    if found != expected or len(variants) != 22:
        raise RuntimeError(f"Expected 4 M=1 and 18 multi-token projections, got {len(variants)}")
    print(f"SASS confirmed LDG.E.EF.128 and IDP.4A.U8.S8 in all {len(variants)} projections", flush=True)
    if set(attention) != {"global_q4", "swa_ring"}:
        raise RuntimeError("Expected one global Q4 and one SWA ring attention kernel")
    if {(v["m"], v["save_logits"]) for v in softcap} != {
            (m, save) for m in (1, 2, 4, 6, 8, 12, 16) for save in (True, False)}:
        raise RuntimeError("Missing a softcap specialization")
    for kind, item in attention.items():
        print(f"SASS {kind} BF16 QK and PV: {item}", flush=True)
    print("SASS all 7 IDs-only softcap kernels store one int64 and no logits", flush=True)
    result = variants, attention["global_q4"]
    return (*result, attention["swa_ring"], softcap) if detailed else result


def check_resources(binary: Path, env: dict, registers: dict, *, detailed=False):
    variants, packed, swa, softcap = check_sass(binary, env, detailed=True)
    for item in [*variants, packed, swa, *softcap]:
        used = int(registers[item["name"]])
        limit = 80 if item is swa else 64
        if used > limit:
            raise RuntimeError(f"Register budget exceeded: {item['name']} uses {used} > {limit}")
        item["registers"] = used
    print("PTXAS projection registers by (M,K):",
          sorted((v["m"], v["k"], v["registers"]) for v in variants), flush=True)
    print("PTXAS global attention registers:", packed["registers"], flush=True)
    print("PTXAS SWA attention registers:", swa["registers"], flush=True)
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
assert not torch.cuda.is_initialized()
print("Max global dynamic shared bytes =", ext.MAX_CARRY_BYTES)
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
        return int(smem[1])

    dynamic = int(re.search(r"Max global dynamic shared bytes = (\d+)", installed)[1])
    if static_shared(packed) != 44544 or dynamic != 0:
        raise RuntimeError("Expected two 32-row global buffers, 16 staging rows and zero carry")
    receipt = {
        "torch": str(torch.__version__), "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "nvcc": str(nvcc), "msvc": str(cc), "sdk": SDK, "arch": "sm_89",
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "kernels": kernels, "spill_stores_bytes": 0, "spill_loads_bytes": 0,
        "compiler_errors": 0, "compiler_warnings": 0, "torch_cuda_initialized": torch.cuda.is_initialized(),
        "global_attention_shared_bytes": static_shared(packed),
        "global_attention_max_dynamic_bytes": dynamic,
        "swa_attention_shared_bytes": static_shared(swa),
        "sass": {
            "global_qk": "HMMA.16816.F32.BF16", "global_pv": "HMMA.16816.F32.BF16",
            "swa_qk": "HMMA.16816.F32.BF16", "swa_pv": "HMMA.16816.F32.BF16",
            "projection_instructions": ["LDG.E.EF.128", "IDP.4A.U8.S8"],
            "multi_token_staging": ["LDGSTS.E.BYPASS.128", "LDGSTS.E.64", "LDS.128"],
            "projection_count": len(variants),
        },
        "projections": variants, "global_attention": packed, "swa_attention": swa, "softcap": softcap,
        "registers": {k: int(v) for k, v in registers.items()}, "exports": EXPORTS,
    }
    (HERE / "build_validation.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Installed {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
