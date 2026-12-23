# Muse-Glimmer long-context verifier for SM89

Run commands from the workspace root containing `muse_w4a8_engine.py`. This package owns its CUDA source, extension, graphs, scratch and KV. It shares the existing W4A8 model's stationary weight tensors. One instance supports one request on one CUDA stream. The decoder expects a fresh model without another engine's live caches.

## CPU validation

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
& 'C:\Users\adyba\unsloth_studio\Scripts\python.exe' .\fast_muse_262k\build_ext.py
& 'C:\Users\adyba\unsloth_studio\Scripts\python.exe' .\fast_muse_262k\test_262k_cpu.py
```

Direct invocation rebuilds with CUDA 13.1, MSVC 14.52.37025 and Windows SDK 10.0.26100.0. Use `--no-build` to recheck the installed binary. The builder rejects compiler warnings, errors, spills, stack frames and SASS `LDL` or `STL` in any native kernel. It also checks register budgets and instruction sequences for the four attention kernels, 58 projections and 18 softcap variants. The suite also compiles the QKV and commit functions as x64 CPU code and emulates their warp shuffles. It compares staged BF16 K/V with the model's `fractional_q4_qdq(x, 32)` and checks packed commits against serial M=1. These tests cover pure Q4 and the 8,192-token hybrid boundary.

The suite compiles both Triton prefill variants offline for SM89. It reconstructs INT8 and BF16 fragments, checks slot order and compares a CPU model of the tiled reduction with serial M=1 and FP32 math SDPA. Device arithmetic and timings still require the GPU runner. See [build_validation.json](build_validation.json) and [cpu_validation.json](cpu_validation.json).

The existing `w4a8_dp4a_gemm_m_b1` entry point uses mixed unsigned/signed DP4A for native M=1, 2, 4, 6 and signed INT8 Tensor Cores for M=8, 12, 16, 24, 32. Each IMMA warp places 16 tokens on A and eight output rows on B. It reads packed weights directly into registers and reuses them across both token fragments when needed. The activation code and sum tiles are double buffered. For each group of 256, the kernel restores the unsigned dot product by adding `8 * sum(activation)` in int32 before applying the two ordered FP32 FMAs. CUDA 13.1 prints `IMMA.16832.S8.S8` in SASS. The audit also checks the explicit signed int32 accumulator in each embedded PTX entry.

For IMMA projections with `N <= 8704`, the default is four warps and 32 output rows per block. `N=6656` launches 208 blocks and `N=8704` launches 272. Use the host selector to compare one, two or four warps. Larger matrices always use four. The engine drops cached IMMA graphs when it detects a change. Warm up each setting before measurement. Direct replay of a previously saved graph still uses its original launch parameters.

```python
from fast_muse_262k import muse_262k_cuda as cuda
cuda.set_imma_small_n_warps(4)  # accepts 1, 2 or 4
```

## Global KV cache

`bf16_window=0` is the default. All 13 Global layers apply group-32 fractional Q4 to both K and V before attention, including the current token. For a hybrid BF16 prefix, set `bf16_window` to a positive multiple of 32, such as `8192`. The engine clamps the window `W` to the confirmed capacity. The physical Q4 pitch `P` is `capacity + 32` for pure Q4 and `max(1, capacity - W)` for hybrid KV.

| Tensors | Shape per layer | Contents |
|---|---|---|
| `k_bf16`, `v_bf16` | `[2, W + 32, 128]` | BF16 prefix followed by 32 proposal rows for attention |
| `k_q4`, `v_q4` | `[2, P, 64]` | Two unsigned nibbles per byte, low nibble first |
| `k_meta`, `v_meta` | `[2, P, 8]` | Four FP16 scales and four FP16 offsets |

The checkpoint has **two KV heads** serving 16 query heads each. The 8,704-wide projection supplies 4,096 Q, 256 K, 256 V and 4,096 gate values. The six-tensor tuple is `(k_bf16, v_bf16, k_q4, k_meta, v_q4, v_meta)`. The stacked tensors have a leading dimension of 13. Both `cache_layout(max_seq_len, bf16_window=0)` and `storage(max_seq_len, bf16_window=0)` live in `fast_muse_262k.layout`.

**Pure Q4.** The verifier uses the prefill encoder once per proposal. It stores the original codes and metadata at `capacity + slot` and decodes them to BF16 at `slot`. Self, ancestors and the SDPA diagnostic all read that same BF16 value. Both commit paths copy the original packed bytes into the confirmed row. Repacking BF16 can change the group extrema and the decoded values. The extra 32 packed slots use 130 KiB in total across both K and V, including metadata.

The unsigned nibbles cannot retain a per-value zero sign. For example, if a tiny negative minimum rounds to an FP16 offset of `-0`, the CPU reference can return `-0` for a value that the packed decoder reads as `+0`. Staging and confirmed storage decode the same packed bytes in this case.

**Hybrid KV.** Proposals retain their original BF16 values. Confirmed row `t < W` remains BF16. Row `t >= W` occupies Q4 index `t - W`. A query uses its original BF16 row for self and a Q4 round trip for strict ancestors in the archive range, matching serial commits across the boundary. A fully BF16 cache has a single dummy archive row. The SWA ring is independent of `bf16_window`.

## Attention schedule

Each split and KV head launches one block with `grid.z = 1` for every M. Both QK and PV use `HMMA.16816.F32.BF16`. Softmax keeps maximum and mass in FP32 and rounds probabilities for PV. The merge visits at most `ceil((P + depth + 1) / 32)` splits per query, capped at 128 for Global and 64 for SWA. A fixed graph can launch empty blocks, which return before loading KV.

| Attention | M | Registers per thread | Shared bytes per block | Query schedule |
|---|---:|---:|---:|---|
| Global | 1–16 | 64 | 44,544 static | Two warps per candidate |
| Global | 17–32 | 80 | 56,320 dynamic | 24 warps, up to 12 candidates per pass |
| SWA | 1–16 | 80 | 27,136 static | One warp per candidate |
| SWA | 17–32 | 80 | 38,912 static | 16 warps, two passes |

Global stripes 32-token tiles across 128 splits. BF16 and Q4 producers use 128-bit loads and the same K pair permutation. The narrow kernel alternates buffers except on a split using the second view of staged ancestors. A wide block holds up to three decoded tiles and builds one path table for all candidates. It evaluates each group against the same tiles, with 32 FP32 numerator values per lane in registers and no shared numerator array.

The narrow Global mapping already uses 1,024 threads at M=16. For longer wide splits the kernel reverses query order between batches. The last group stays in registers. Other groups resume from their FP32 split outputs in the existing global scratch arena. This adds intermediate output traffic even though each KV tile is fetched once. Device timings and device bitwise parity require separate measurement.

SWA stages each physical ring tile once. An ancestor at depth `d` replaces slot `(p+d) % 2048` when the old entry leaves that query's window. All 32 proposal indices can occur in any order.

## Orchestrator GPU run

Use a separate GPU-visible PowerShell session on an idle RTX 4090. Keep the CPU-only session masked.

```powershell
& 'C:\Users\adyba\unsloth_studio\Scripts\python.exe' -B .\fast_muse_262k\verify_and_bench_262k.py --include-524k
```

The defaults are `--bf16-window 0 --imma-small-n-warps 4`. Use `--bf16-window 8192` to test the hybrid boundary. The default model is `Muse-Glimmer-1.5-30B-INT4-v2-final`. The default draft is `eagle3_muse\eagle3_muse_v2.pt`. Use `--draft PATH` for another compatible trained checkpoint. Missing weights leave EAGLE-3 unmeasured. The shortlist alone cannot supply a draft. Omit `--include-524k` for a 262K-only run. The runner saves incremental results to `fast_muse_262k\bench_262k_results.json`. The full run includes a real 262,144-token prompt. Global prefill still has quadratic arithmetic cost. For a quicker partial check, use `--skip-needle --output .\fast_muse_262k\partial.json`.

- Prefill, all 52 KV layers, commit copies, the exact-width SDPA diagnostic against eager and the production graph against serial M=1 require bitwise equality. The W4A8 oracle uses independent dense BF16 KV and the same 1,024-token prefill boundaries. The runner checks all M from 1 through 32 on linear and tree paths at 128 and 2,200, including a continuation after commit. It compares linear and reversed trees against serial M=1 at 0 and 24,589 confirmed tokens by default, or 8,187 and 24,589 with `--bf16-window 8192`. It checks a reversed 32-slot device commit across a ring wrap, each native projection size against individual CUDA and Triton decode rows, and IDs-only softcap against saved logits.
- Only `graph_vs_eager` uses finite logits and exact greedy IDs for every row as its pass criterion. FP32 and BF16 mismatch counts remain visible. Direct global and SWA tests compare the pre-gate BF16 outputs to unrounded FP32 math SDPA at 128, 2,047, 2,200, 4,093, 8,187 and 12,317 tokens. They use standard normal Q and K and uniform V in [−1, 1] so the absolute error limit of 0.002 accommodates the BF16 output format.
- Graph timing uses finite synthetic KV at fixed lengths. Each replay evaluates the real target network. `kernel_breakdown` times separate graph passes across the 52 layers of projections, the LM head, 13 Global attention calls and 39 SWA calls. Attention times include merge and gating. These isolated timings can differ from a full replay due to cache and scheduling effects. Long rows include `delta_from_4096_ms`. `verified_candidate_tok_s` counts processed rows. EAGLE-3 `tok_s` counts generated tokens after the seed, including draft, acceptance and commit time. The five-slot copy metric times the copy primitive with the prefix held fixed.
- The native xhigh prompt contains `Reasoning strength: 512.`. The recall test inserts one code at token 65,536, checks the public answer and gives the full 262,144-token prompt separate response capacity. When draft weights are present, it restores the GPU-resident ring and final prompt state for the long EAGLE-3 test. The unchanged Global prefix is shared. Only decode rates are compared on this restored prefix.
- A zero exit status requires successful functional tests, measured allocation and copy targets, and exact EAGLE-3 generation over 120 tokens/s on both short and long prompts. Missing draft weights, skipped recall and failed tests all leave the overall result unverified or failed. Inspect individual fields for the cause. Process-specific WDDM snapshots are advisory. Allocator counters alone cannot certify that no migration occurred between samples.

## API and storage

```python
from muse_w4a8_engine import MuseGlimmerW4A8Engine
from fast_muse_262k import MuseGlimmer262KSpecEngine

target = MuseGlimmerW4A8Engine("Muse-Glimmer-1.5-30B-INT4-v2-final")
verifier = MuseGlimmer262KSpecEngine(target, max_seq_len=262144, bf16_window=0)
verifier.capture_graphs((1, 6, 8, 12))
# Pass verifier and your existing DraftRollout to eagle3_muse.spec_decoder.SpecDecoder.
```

`prefill(ids)` and `prefill_chunked(ids, chunk_size=1024)` return a pending greedy seed and the last token's post-FFN residuals in the configured tap order. The default is `TAPS = (17, 34, 51)`. Chunk sizes 1 through 1,024 are supported. Through a chunk end of 3,072 the verifier uses bounded SDPA. Beyond that it streams 32-token tiles directly from Global KV or from the old SWA ring and current chunk. It overwrites the ring only after the chunk's attention finishes. RoPE is computed for the live chunk or proposal.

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

Pass `host_count` only if the exact accepted count is already known on the host. Omitting it leaves the position on the device across successive graph replays and commits. A later read of `pos` or `position`, a nonempty host commit or the SDPA diagnostic then synchronizes the Python position once. Recreate caches and graphs after upgrading because the pure Q4 pitch now includes 32 private rows. The ring pitch is 2,080. The table uses `storage(max_seq_len, rows=32, num_taps=3, bf16_window=0)`.

| Persistent tensor bytes with 32-row scratch | 262,144 | 524,288 |
|---|---:|---:|
| Model, norms and frequencies | 14,367,468,800 | 14,367,468,800 |
| 39 BF16 rings with 2,048 confirmed and 32 staged slots | 83,066,880 | 83,066,880 |
| 13 Global BF16 staging buffers for K and V | 425,984 | 425,984 |
| 13 Global Q4 archives including staging and metadata | 1,090,652,160 | 2,181,171,200 |
| Shared verifier scratch | 74,640,068 | 74,640,068 |
| Total | 15,616,253,892 | 16,706,772,932 |
| Total GiB | 14.543770 | 15.559395 |

These sums exclude CUDA runtime and graph storage, allocator rounding, temporary tensors, snapshot and draft memory. The GPU report records allocated, reserved and peak figures at each phase.
