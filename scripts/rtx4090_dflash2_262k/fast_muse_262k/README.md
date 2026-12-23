# Muse-Glimmer long-context verifier for SM89

Run commands from the workspace root containing `muse_w4a8_engine.py`. This package owns its CUDA source, extension, graphs, scratch and KV. It shares the existing W4A8 model's stationary weight tensors. One instance supports one request on one CUDA stream. The decoder expects a fresh model without another engine's live caches.

## CPU validation

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
& 'C:\Users\adyba\unsloth_studio\Scripts\python.exe' -B .\fast_muse_262k\test_262k_cpu.py
```

Direct invocation rebuilds with CUDA 13.1, MSVC 14.52.37025 and Windows SDK 10.0.26100.0. Use `--no-build` to recheck the installed binary. The builder rejects compiler diagnostics and spills, checks register budgets and disassembles all four attention kernels, 28 projections and 18 softcap variants. The CPU suite compiles both Triton prefill variants offline for SM89. It reconstructs INT8 and BF16 fragments, checks slot order and compares a CPU model of the tiled reduction with serial M=1 and FP32 math SDPA. Device arithmetic and timings still require the GPU runner. See [build_validation.json](build_validation.json) and [cpu_validation.json](cpu_validation.json).

The existing `w4a8_dp4a_gemm_m_b1` entry point uses mixed unsigned/signed DP4A for native M=1, 2, 4, 6 and signed INT8 Tensor Cores for M=8, 12, 16, 24, 32. Each IMMA warp places 16 tokens on A and eight output rows on B. It reads packed weights directly into registers and reuses them across both token fragments when needed. The activation code and sum tiles are double buffered. For each group of 256, the kernel restores the unsigned dot product by adding `8 * sum(activation)` in int32 before applying the two ordered FP32 FMAs. CUDA 13.1 prints `IMMA.16832.S8.S8` in SASS. The audit also checks the explicit signed int32 accumulator in each embedded PTX entry.

Each attention CTA handles up to 16 candidates per split and KV bank. M=24 and 32 launch two query blocks along grid Z. Each has access to all staged ancestors, regardless of node order. Both QK and PV use BF16 Tensor Core instructions with FP32 accumulation. Softmax keeps the maximum and mass in FP32 and rounds probabilities only for PV.

Global Q4 attention stripes absolute 32-token tiles across 128 splits. Eight warps decode 128-bit packed K/V loads into alternating buffers with one barrier per tile. Two warps per candidate each handle eight query heads. Each lane keeps all 32 numerator floats in registers. The SM89 build uses 64 registers per thread. Through M=16 the CTA uses 44,544 static shared bytes and zero dynamic bytes. Larger tiles use 54,272 dynamic shared bytes including a 16×32 path table. A warp transposes each 8×8 probability fragment in registers and reuses it across all 128 output dimensions.

SWA uses one warp per candidate and KV bank for all 16 query heads, with 64 splits of 32 physical ring slots. An ancestor at depth `d` replaces slot `(p+d) % 2048` precisely when the old entry falls outside that query's window. Both kernels preserve the per-head reduction order across commits.

## Orchestrator GPU run

Use a separate GPU-visible PowerShell session on an idle RTX 4090. Keep the CPU-only session masked.

```powershell
& 'C:\Users\adyba\unsloth_studio\Scripts\python.exe' -B .\fast_muse_262k\verify_and_bench_262k.py --include-524k
```

The default model is `Muse-Glimmer-1.5-30B-INT4-v2-final`. The default draft is `eagle3_muse\eagle3_muse_v2.pt`. Use `--draft PATH` for another compatible trained checkpoint. Missing weights leave EAGLE-3 unmeasured. The shortlist alone cannot supply a draft. Omit `--include-524k` for a 262K-only run. The runner saves incremental results to `fast_muse_262k\bench_262k_results.json`. The full run includes a real 262,144-token prompt. Global prefill still has quadratic arithmetic cost. For a quicker partial check, use `--skip-needle --output .\fast_muse_262k\partial.json`.

- Prefill, all 52 KV layers, commit copies, the exact-width SDPA diagnostic against eager and the production graph against serial M=1 require bitwise equality. The W4A8 oracle uses independent dense BF16 KV and the same 1,024-token prefill boundaries. The runner checks all M from 1 through 32 on linear and tree paths at 128 and 2,200, including a continuation after commit. It also checks a reversed 32-slot device commit across a ring wrap, each native projection size against individual CUDA and Triton decode rows, and IDs-only softcap against saved logits.
- Only `graph_vs_eager` uses finite logits and exact greedy IDs for every row as its pass criterion. FP32 and BF16 mismatch counts remain visible. Direct global and SWA tests compare the pre-gate BF16 outputs to unrounded FP32 math SDPA at 128, 2,047, 2,200 and 4,093 tokens. They use standard normal Q and K and uniform V in [−1, 1] so the absolute error limit of 0.002 accommodates the BF16 output format.
- Graph timing uses finite synthetic KV at fixed lengths. Each replay evaluates the real target network. `kernel_breakdown` times separate graph passes across the 52 layers of projections, the LM head, 13 packed attention calls and 39 SWA calls. Attention times include merge and gating. These isolated timings can differ from a full replay due to cache and scheduling effects. Long rows include `delta_from_4096_ms`. `verified_candidate_tok_s` counts processed rows. EAGLE-3 `tok_s` counts generated tokens after the seed, including draft, acceptance and commit time. The five-slot copy metric times the copy primitive with the prefix held fixed.
- The native xhigh prompt contains `Reasoning strength: 512.`. The recall test inserts one code at token 65,536, checks the public answer and gives the full 262,144-token prompt separate response capacity. When draft weights are present, it restores the GPU-resident ring and final prompt state for the long EAGLE-3 test. The unchanged packed global prefix is shared. Only decode rates are compared on this restored prefix.
- A zero exit status requires successful functional tests, measured allocation and copy targets, and exact EAGLE-3 generation over 120 tokens/s on both short and long prompts. Missing draft weights, skipped recall and failed tests all leave the overall result unverified or failed. Inspect individual fields for the cause. Process-specific WDDM snapshots are advisory. Allocator counters alone cannot certify that no migration occurred between samples.

## API and storage

```python
from muse_w4a8_engine import MuseGlimmerW4A8Engine
from fast_muse_262k import MuseGlimmer262KSpecEngine

target = MuseGlimmerW4A8Engine("Muse-Glimmer-1.5-30B-INT4-v2-final")
verifier = MuseGlimmer262KSpecEngine(target, max_seq_len=262144)
verifier.capture_graphs((1, 6, 8, 12))
# Pass verifier and your existing DraftRollout to eagle3_muse.spec_decoder.SpecDecoder.
```

`prefill(ids)` and `prefill_chunked(ids, chunk_size=1024)` return a pending greedy seed and the last token's post-FFN residuals in the configured tap order. The default is `TAPS = (17, 34, 51)`. Chunk sizes 1 through 1,024 are supported. Through a chunk end of 3,072 the verifier uses bounded SDPA. Beyond that it streams 32-token tiles directly from packed global KV or from the old SWA ring and current chunk. It overwrites the ring only after the chunk's attention finishes. RoPE is computed for the live chunk or proposal.

For the DFlash-2 drafter, create the verifier with five taps and disable saved logits before graph capture.

```python
from fast_muse_262k import DFLASH2_TAPS, MuseGlimmer262KSpecEngine

verifier = MuseGlimmer262KSpecEngine(target, max_seq_len=524288,
                                     taps=DFLASH2_TAPS, save_logits=False)
seed, tail, start = verifier.prefill_with_taps(ids, tail_len=2048, chunk_size=1024)
```

`DFLASH2_TAPS = (0, 12, 24, 36, 48)`. A custom tuple may contain any distinct layer indices in 0 through 51. For `k = min(tail_len, len(ids))`, the owned BF16 tail has shape `[k, len(taps), 6656]` and starts at absolute position `len(ids) - k`. It survives later verification. A 2,048-token five-tap tail uses 130 MiB in addition to normal prefill workspaces. Sized prompts report progress as `(done, total)`. An unsized stream uses bounded lookahead and reports `total=None` until the end is known. Use `storage(n, rows=32, num_taps=5)` to include the five-tap verifier scratch in the persistent estimate.

`verify_step(tokens, masks, depths)` takes flat int64 IDs, int32 masks and int32 depths. Existing uint16 masks are accepted through M=16. Each mask includes self and ancestors in arbitrary node order. `tree_layout(parents)` and `linear_layout(m)` return unsigned Python integers. Use `mask_tensor` to preserve bit 31 when storing them as int32.

```python
from fast_muse_262k import mask_tensor, tree_layout
import torch

bits, depths = tree_layout(parents)
masks = mask_tensor(bits, device=verifier.device)
depths = torch.tensor(depths, device=verifier.device, dtype=torch.int32)
ids, taps = verifier.verify_step(tokens, masks, depths)
```

All M from 1 through 32 are accepted. Non-native sizes pad to the next of 1, 2, 4, 6, 8, 12, 16, 24, 32. One CUDA graph per native size reads the device position. Results are successor IDs and `[M, len(taps), 6656]` taps. By default `logits` and `logits_buf` alias [M, 202048] FP32 storage. With `save_logits=False` both expose zero rows. The verifier still computes softcapped FP32 argmax and avoids 12,931,072 bytes of logits stores at M=16. Clone any returned views needed beyond the next call.

Commit consumed inputs, including the seed, with `commit_linear(count)` or `commit_tree(path)`. Zero discards the proposal. `commit_262k` aliases tree commit. For a trusted host sequence, `check=False` skips Python path validation and retains pending-count and capacity checks. `step_m1(token_id)` consumes one token and returns the next ID. `pos` and `position` expose the confirmed prefix length. At full capacity verification still works because all proposals are staged separately. Only zero-length commits are then legal. `seed_synthetic_context(n)` discards the current request and initializes profiling data.

For device-side matching, pre-capture the required graphs and supply inputs on the verifier stream. Call `commit_tree_gpu(slots_i32_gpu, count_i32_gpu, host_count=None)` with a trusted root-to-node path. The slot vector and single count must be contiguous int32 tensors on the verifier device. A fixed 32-element vector works for any M. Only the first count entries are consumed. Ensure a legal path, enough remaining capacity and valid model positions. The device checks bounds and advances `pos_buf` in a separate same-stream launch. The raw extension also supports `advance_pos=False` for copy-only use.

Pass `host_count` only if the exact accepted count is already known on the host. Omitting it leaves the position on the device across successive graph replays and commits. A later read of `pos` or `position`, a nonempty host commit or the SDPA diagnostic then synchronizes the Python position once. Recreate caches and graphs when upgrading from a 16-slot build. The ring pitch is 2,080 and the global pitch is `capacity + 32`.

| Persistent tensor bytes with 32-row scratch | 262,144 | 524,288 |
|---|---:|---:|
| Model, norms and frequencies | 14,367,468,800 | 14,367,468,800 |
| 39 BF16 rings with 2,048 confirmed and 32 staged slots | 83,066,880 | 83,066,880 |
| 13 packed global layers including 32 staged slots | 1,090,652,160 | 2,181,171,200 |
| Shared verifier scratch | 74,640,068 | 74,640,068 |
| Total | 15,615,827,908 | 16,706,346,948 |
| Total GiB | 14.5434 | 15.5590 |

These sums exclude CUDA runtime and graph storage, allocator rounding, temporary tensors, snapshot and draft memory. The GPU report records allocated, reserved and peak figures at each phase.
