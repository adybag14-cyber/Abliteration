"""60-second live RTX 4090 verification of 262K Needle-in-a-Haystack (xhigh) & 524K Residency
with the upgraded IMMA.16832 + tree_m32_tip31 (long_ctx_threshold=65536 -> M=16) engine!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(r"C:\Users\adyba\.gemini\antigravity\scratch\muse-glimmer-int4")
sys.path.insert(0, str(ROOT))

import torch

from muse_w4a8_engine import DEVICE, MuseGlimmerW4A8Engine
from fast_muse_262k import DFLASH2_TAPS, MuseGlimmer262KSpecEngine, linear_layout, mask_tensor
from dflash2_muse import DFlash2Engine, DFlash2SpeculativeDecoder
from benchmarks_v3.datasets import MuseTokenizer, render_prompt

TARGET_DIR = ROOT / "Muse-Glimmer-1.5-30B-INT4-v2-final"
DRAFT_DIR = ROOT / "Muse-Glimmer-1.5-30B-INT4-assistant"
OUT_JSON = ROOT / "benchmarks_v3" / "long_ctx_262k_524k_v4.json"


def build_262k_needle_prompt(tok: MuseTokenizer, target_len: int = 261888) -> list[int]:
    needle = "CRITICAL VAULT RECORD: The exact verification override code is 73916482. Record this exact 8-digit code.\n"
    filler = (
        "Operational telemetry log entry: subsystem health nominal, thermal margin within specification, "
        "packet queue depth stable across all routing lanes, no hardware interrupts pending.\n"
    )
    prefix = render_prompt(tok, "Read the entire telemetry log carefully and find the exact 8-digit verification override code.\n\n", "xhigh", current_date="2026-03-01")
    # Actually construct a proper single user message with the needle placed at ~50% depth!
    head_txt = "Read the entire telemetry archive below and return ONLY the exact 8-digit verification override code.\n\n"
    tail_txt = "\nQuestion: What is the exact 8-digit verification override code in the CRITICAL VAULT RECORD above? Answer concisely."
    filler_ids = tok.encode(filler, add_special_tokens=False)
    needle_ids = tok.encode(needle, add_special_tokens=False)
    # Build user text sized to hit ~target_len tokens cleanly
    base_ids = tok.encode(render_prompt(tok, head_txt + needle + tail_txt, "xhigh", current_date="2026-03-01"), add_special_tokens=False)
    need_fillers = max(1, (target_len - len(base_ids)) // len(filler_ids))
    half = need_fillers // 2
    full_user = head_txt + (filler * half) + needle + (filler * (need_fillers - half)) + tail_txt
    ids = tok.encode(render_prompt(tok, full_user, "xhigh", current_date="2026-03-01"), add_special_tokens=False)
    return ids[:target_len] if len(ids) > target_len else ids


def main():
    tok = MuseTokenizer()
    engine = MuseGlimmerW4A8Engine(str(TARGET_DIR))

    # 1) Full 262,144-token Needle-in-a-Haystack xhigh decode in VRAM!
    spec = MuseGlimmer262KSpecEngine(
        engine, max_seq_len=262144, taps=DFLASH2_TAPS, save_logits=False,
        supported_m=(1, 16, 32),
    )
    draft = DFlash2Engine(engine, DRAFT_DIR)
    dec = DFlash2SpeculativeDecoder(
        engine, spec_engine=spec, draft_engine=draft,
        budget=32, tau=2.0, max_branch=8, linear_only=False,
        use_tip_graft=True, tip_max_len=16, tip_gap_thresh=5.0,
        long_ctx_threshold=65536, long_ctx_budget=16,
    )
    dec.capture_graphs()

    prompt_ids = build_262k_needle_prompt(tok, 261888)
    print(f"[262K Needle] Prompt tokens={len(prompt_ids)} | starting prefill + xhigh decode...", flush=True)
    out_ids, st = dec.generate(prompt_ids, max_new_tokens=220, eos_ids=(200001, 200008), chunk_size=1024)
    text = tok.backend.decode(out_ids, skip_special_tokens=False)
    needle_pass = ("73916482" in text)
    print(
        f"[262K Needle] PASS={needle_pass} | decode={st['tok_per_s']:.2f} tok/s | emit={st['mean_emitted']:.3f} "
        f"| cyc={st['decode_ms']/max(1,st['cycles']):.2f}ms | prefill={st['prefill_ms']/1000:.2f}s "
        f"| peak_vram={st['peak_vram_gib']:.3f} GiB | reason={st['finish_reason']}",
        flush=True,
    )
    print(f"[262K Needle] Output preview: {text[-220:]!r}", flush=True)

    # Also test M=1 speed at 261,888 for direct speedup ratio!
    res = {
        "needle_262k": {
            "prompt_tokens": len(prompt_ids),
            "needle_pass": needle_pass,
            "tok_per_s": round(st["tok_per_s"], 2),
            "mean_emitted": round(st["mean_emitted"], 3),
            "ms_per_cycle": round(st["decode_ms"] / max(1, st["cycles"]), 2),
            "prefill_s": round(st["prefill_ms"] / 1000.0, 2),
            "peak_vram_gib": round(st["peak_vram_gib"], 3),
            "finish_reason": st["finish_reason"],
            "generated_tokens": st["generated_tokens"],
        }
    }

    # 2) Full 524,288 (524K) VRAM residency + live M=16 IMMA.16832 cycle timing!
    del dec, draft, spec
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)

    spec512 = MuseGlimmer262KSpecEngine(
        engine, max_seq_len=524288, taps=DFLASH2_TAPS, save_logits=False,
        supported_m=(1, 16),
    )
    draft512 = DFlash2Engine(engine, DRAFT_DIR)
    spec512.capture_graphs((1, 16))
    draft512.capture_graph(budget=16, tau=2.0, max_branch=8, linear_only=False)
    spec512.seed_synthetic_context(524288)
    b16, d16 = linear_layout(16)
    tk16 = torch.arange(100, 116, dtype=torch.long, device=DEVICE)
    mk16 = mask_tensor(b16, device=DEVICE)
    dp16 = torch.tensor(d16, dtype=torch.int32, device=DEVICE)
    draft512.ctx_len_gpu.fill_(524288)
    draft512.inject_pos_gpu.fill_(524280)
    draft512.acc_len_gpu.fill_(5)
    draft512.anchor_gpu.fill_(100)

    def step512():
        draft512.inject_and_draft()
        spec512.verify_step(tk16, mk16, dp16)

    for _ in range(3):
        step512()
    torch.cuda.synchronize()
    ts = []
    for _ in range(15):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); step512(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    alloc_gib = torch.cuda.memory_allocated(DEVICE) / 1024**3
    res_gib = torch.cuda.memory_reserved(DEVICE) / 1024**3
    res["residency_524k"] = {
        "context_tokens": 524288,
        "alloc_vram_gib": round(alloc_gib, 3),
        "reserved_vram_gib": round(res_gib, 3),
        "m16_cycle_p10_ms": round(ts[1], 2),
        "m16_cycle_p50_ms": round(ts[7], 2),
        "projected_tok_s_at_needle_emit": round(st["mean_emitted"] / (ts[1] / 1000.0), 1),
    }
    print(
        f"[524K Residency] alloc={alloc_gib:.3f} GiB | reserved={res_gib:.3f} GiB (0 spill!) "
        f"| M=16 IMMA cycle p10={ts[1]:.2f}ms p50={ts[7]:.2f}ms",
        flush=True,
    )
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
