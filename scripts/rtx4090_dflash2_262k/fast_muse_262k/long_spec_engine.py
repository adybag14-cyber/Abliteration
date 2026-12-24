"""Single-request Muse-Glimmer verifier with hybrid Global and ring SWA KV.

Keep the model and all buffers alive on a single CUDA stream. Except for the
owned prefill tails, returned buffers are reused by the next call.
The confirmed capacity excludes 32 private proposal slots. A full cache can
still be verified (e.g. for profiling), but cannot accept another token.
"""
from __future__ import annotations

from collections import deque
from itertools import islice
import math
from operator import index
import secrets
import struct
from typing import TYPE_CHECKING, Iterable

import torch
import torch.nn.functional as F

from . import muse_262k_cuda as cuda
from .layout import (
    DIM, FFN, LAYERS, MAX_POSITION, STAGE, SUPPORTED_M, TAPS, VOCAB, WINDOW,
    _validate_layout, arena_bytes, cache_layout, linear_layout, mask_tensor, native_rows, storage, tree_layout,
)
from .prefill import SDPA_LIMIT, gather, run_chunk

if TYPE_CHECKING:
    from muse_w4a8_engine import MuseGlimmerW4A8Engine

DEFAULT_M = SUPPORTED_M
_LINEAR_SLOTS = tuple(tuple(range(n)) for n in range(STAGE + 1))


def _tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


class MuseGlimmer262KSpecEngine:
    """One position-independent graph per native row count, shared by all lengths.

    All 1..32 logical tree sizes are supported, with inactive rows padded to
    the next native projection variant. Only requested inputs may be committed.
    """

    def __init__(self, engine: MuseGlimmerW4A8Engine, max_seq_len: int = 262144,
                 supported_m: tuple[int, ...] = DEFAULT_M, taps: tuple[int, ...] = TAPS,
                 save_logits: bool = True, bf16_window: int = 0):
        if (not isinstance(taps, tuple) or not taps
                or any(type(i) is not int or not 0 <= i < LAYERS for i in taps)
                or len(set(taps)) != len(taps)):
            raise ValueError(f"Expected a nonempty tuple of unique layer indices in 0..{LAYERS-1}")
        self.taps = taps
        self._tap_index = {layer_idx: k for k, layer_idx in enumerate(taps)}
        self.save_logits = save_logits
        self.engine = engine
        self.device = engine.emb_packed.device
        self.max_seq_len = n = index(max_seq_len)
        self.supported_m = tuple(dict.fromkeys(map(index, supported_m)))
        if not self.supported_m or not set(self.supported_m).issubset(SUPPORTED_M):
            raise ValueError(f"Expected a nonempty subset of {SUPPORTED_M}")
        size = native_rows(max(self.supported_m))
        ring, packed = cache_layout(n, bf16_window)
        self.bf16_window = packed[0][0][2] - STAGE
        self.q4_cap = n - self.bf16_window
        if self.device.type != "cuda":
            raise ValueError("Load the reference model on CUDA first")
        if len(engine.layers) != LAYERS or any(
                l.is_global != ((i + 1) % 4 == 0) for i, l in enumerate(engine.layers)):
            raise ValueError("Expected the Muse-Glimmer 52-layer attention schedule")
        self._position: int | None = None
        self._position_dirty = False
        self._pending = 0
        self._pending_masks = None
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._native_graphs = {}
        self._imma_warps = cuda.get_imma_small_n_warps()
        self._down_warps = cuda.get_imma_down_warps()
        self._imma_config = cuda.get_imma_v6_config()
        self._capture_stream = None

        def alloc(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, device=self.device, dtype=dtype)

        self.layers = tuple(engine.layers)
        self.ring = tuple(alloc(*shape, dtype=dtype) for shape, dtype in ring)
        self.packed = tuple(alloc(*shape, dtype=dtype) for shape, dtype in packed)
        self.k_cache, self.v_cache = self.ring
        self.k_bf16, self.v_bf16, self.k_q4, self.k_meta, self.v_q4, self.v_meta = self.packed
        swa = iter(zip(*(t.unbind() for t in self.ring)))
        glob = iter(zip(*(t.unbind() for t in self.packed)))
        self._kv = tuple(next(glob if layer.is_global else swa) for layer in self.layers)
        self.kv_bytes = _tensor_bytes((*self.ring, *self.packed))
        self.pos_buf = alloc(1, dtype=torch.int32).zero_()
        # Request controls live outside the reusable scratch arena. Captures
        # retain this pointer even when the caller changes the distribution.
        self._sample_state = torch.zeros(8, dtype=torch.int32, device=self.device)
        self.set_sampling(seed=0)
        self._tokens = alloc(size, dtype=torch.int64).zero_()
        self._mask = alloc(size, dtype=torch.int32)
        self._self_bits = alloc(size, dtype=torch.int32)
        self._self_bits.copy_(mask_tensor(1 << i for i in range(size)))
        self._depth = alloc(size, dtype=torch.int32)
        # Logits are dead during split-KV. The same arena is reused for every
        # layer, every graph, and all context lengths. RoPE is only [M,64].
        arena = arena_bytes(size, cuda.SPLITS, cuda.PART)
        self._arena = alloc(arena // torch.float32.itemsize, dtype=torch.float32)
        self._logits = self._arena[:size * VOCAB].view(size, VOCAB)
        self._raw = self._arena[size * VOCAB:size * VOCAB * 3 // 2].view(torch.bfloat16).view(size, VOCAB)
        self._ids = alloc(size, dtype=torch.int64)
        self._hidden = alloc(size, len(self.taps), DIM)
        self.logits_buf = self._logits[:0]
        self._x = alloc(size, DIM)
        self._work = alloc(size * 2 * FFN)
        self._q = alloc(size, 32, 128)
        # The gate is live from QKVG until o_proj reuses _work. Attention
        # consumes it in place, including the unfused SDPA diagnostic.
        self._og = self._work[:size * 8704].view(size, 8704)[:, 4608:].view(size, 32, 128)
        self._act = (alloc(size * FFN, dtype=torch.int8), alloc(size, dtype=torch.float16),
                     alloc(size * (FFN // 256), dtype=torch.int32))
        self.scratch_bytes = _tensor_bytes((
            self._arena, self._ids, self._hidden, self._x, self._work, self._q,
            *self._act, self._tokens, self._mask, self._self_bits, self._depth, self.pos_buf))
        expected = storage(n, size, num_taps=len(self.taps), bf16_window=bf16_window)
        if self.scratch_bytes != expected["scratch_bytes"] or self.kv_bytes != expected["kv_bytes"]:
            raise RuntimeError("Inconsistent KV or scratch accounting")

    @torch.inference_mode()
    def set_sampling(self, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
                     seed: int | None = None) -> int:
        """Set the request distribution on the verifier stream and return its uint64 seed.

        Call before prefill or between replays. Replaying the same position and
        row with the same seed intentionally reuses the same Philox counter.
        """
        temperature, top_p = float(temperature), float(top_p)
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be finite and >= 0")
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0, 1]")
        if type(top_k) is not int or not 0 <= top_k <= 256:
            raise ValueError("top_k must be an integer in 0..256")
        seed = secrets.randbits(64) if seed is None else int(seed) & ((1 << 64) - 1)
        # Keep every positive temperature stochastic, including values whose
        # reciprocal would overflow FP32 or round to the greedy sentinel.
        inv = 0.0 if temperature == 0.0 else min(torch.finfo(torch.float32).max,
                                                max(2.0**-149, 1.0 / temperature))
        # Signed int32 storage must preserve both high bits of the seed.
        packed = struct.pack("<ffIQIII", inv, max(2.0**-149, top_p), top_k, seed, 0, 0, 0)
        state = torch.tensor(struct.unpack("<8i", packed), dtype=torch.int32, device="cpu")
        self._sample_state.copy_(state, non_blocking=True)
        self.temperature, self.top_p, self.top_k, self.seed = temperature, top_p, top_k, seed
        return seed

    @property
    def position(self):
        """Read back once only when a device-only commit left the host count unknown."""
        if self._position_dirty:
            self._position = int(self.pos_buf.item())
            self._position_dirty = False
        return self._position

    @property
    def pos(self):
        return self.position

    @property
    def logits(self):
        return self.logits_buf

    def _sdpa_attention(self, layer, bank, q, og, depths, q_act):
        """Untimed diagnostic using the eager backend and its exact live widths.

        Also exercises native staged writes, packed gather, ring addressing,
        speculative projections and gate. Kept outside graph performance data.
        """
        from muse_w4a8_engine import quantize_int8_act

        p = self._position
        m = len(depths)
        out = []
        for i, d in enumerate(depths):
            end = p + d + 1
            k, v = gather(bank, 0, end, p, self._mask[:m], self._depth[:m], i)
            mask = None
            if not layer.is_global and end > WINDOW:
                mask = (torch.arange(end, device=q.device) >= end - WINDOW)[None, None, None]
            y = F.scaled_dot_product_attention(q[i][None, :, None], k[None], v[None],
                                              attn_mask=mask, enable_gqa=True, scale=layer.attn_scale)
            out.append(y[0, :, 0])
        y = (torch.sigmoid(og.float()) * torch.stack(out).float()).bfloat16()
        for dst, src in zip(q_act, quantize_int8_act(y.view(m, 4096))):
            dst.copy_(src)

    def _launch(self, m, sdpa_depths=None):
        e, x = self.engine, self._x[:m]
        q, og = self._q[:m], self._og[:m]
        qkvg = self._work[:m * 8704].view(m, 8704)
        y = self._work[:m * DIM].view(m, DIM)
        gu = self._work[:m * 2 * FFN].view(m, 2 * FFN)
        depth, mask = self._depth[:m], self._mask[:m]
        cos, sin = e._make_rope((self.pos_buf + depth)[None])
        codes, scales, sums = self._act

        def act(k):
            return (codes[:m * k].view(m, k), scales[:m],
                    sums[:m * (k // 256)].view(m, k // 256))

        d_act, q_act, ff_act = act(DIM), act(4096), act(FFN)

        def linear(a, w, out, workspace=None):
            cuda.w4a8_dp4a_gemm_m_b1(*a, w.q_lin, w.scale, w.offset, out, workspace=workspace)

        cuda.embed_tok_norm_m_b1(self._tokens[:m], e.emb_packed, e.emb_scale, e.emb_offset,
                                 x, *d_act, self.layers[0].input_layernorm)
        for i, layer in enumerate(self.layers):
            bank = self._kv[i]
            linear(d_act, layer.qkvg_proj, qkvg)
            cuda.qkv_cache_262k_m_b1(qkvg, bank, q, None, cos, sin)
            if sdpa_depths is None:
                attention = (cuda.attention_global_q4_tree_m_b1 if layer.is_global
                             else cuda.attention_swa_ring_tree_m_b1)
                attention(q, og, bank, self.pos_buf, mask, depth, *q_act, self._arena, None)
            else:
                self._sdpa_attention(layer, bank, q, og, sdpa_depths, q_act)
            linear(q_act, layer.o_proj, y)
            cuda.residual_norm_quant_m_b1(x, y, layer.post_attention_layernorm,
                                           layer.pre_feedforward_layernorm, *d_act)
            linear(d_act, layer.gate_up_proj, gu)
            cuda.swiglu_quant_m_b1(gu, *ff_act)
            # After attention the arena is free until the next layer / logits.
            linear(ff_act, layer.down_proj, y, self._arena)
            pre = self.layers[i + 1].input_layernorm if i + 1 < LAYERS else e.norm_weight
            tap = self._hidden[:m, self._tap_index[i], :] if i in self._tap_index else None
            cuda.residual_norm_quant_m_b1(x, y, layer.post_feedforward_layernorm, pre, *d_act, tap)
        linear(d_act, e.lm_head, self._raw[:m])
        cuda.softcap_argmax_m_b1(self._raw[:m], self._logits[:m] if self.save_logits else None,
                                 self._ids[:m], self._sample_state, self.pos_buf, False)

    def _refresh_imma_graphs(self):
        # Captured launches bake in the C++ dispatch. Leave DP4A graphs alone.
        selected = cuda.get_imma_small_n_warps()
        down = cuda.get_imma_down_warps()
        config = cuda.get_imma_v6_config()
        if selected != self._imma_warps or down != self._down_warps or config != self._imma_config:
            for cache in (self.graphs, self._native_graphs):
                for rows in tuple(cache):
                    if native_rows(rows) >= 8:
                        del cache[rows]
            self._imma_warps = selected
            self._down_warps = down
            self._imma_config = config

    @torch.inference_mode()
    def capture_graphs(self, sizes: Iterable[int] | None = None, *,
                       positions: Iterable[int] = ()) -> None:
        sizes = self.supported_m if sizes is None else tuple(dict.fromkeys(map(index, sizes)))
        if not set(sizes).issubset(self.supported_m):
            raise ValueError("Unsupported candidate count")
        if any(not 0 <= index(p) <= self.max_seq_len for p in positions):
            raise ValueError("Position outside KV capacity")
        self._refresh_imma_graphs()
        jobs = sorted({native_rows(m) for m in sizes} - self._native_graphs.keys())
        if jobs:
            with torch.cuda.device(self.device):
                current = torch.cuda.current_stream(self.device)
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(device=self.device)
                stream = self._capture_stream
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    state = [self.pos_buf, self._tokens, self._mask, self._depth]
                    if self._position is not None:
                        state.extend((self._ids, self._hidden, self.logits_buf))
                    if self._pending:
                        # Warmup also overwrites the pending packed bytes in pure Q4 mode.
                        staged = self.packed if self.bf16_window == 0 else self.packed[:2]
                        state.extend(t[:, :, -STAGE:] for t in (*self.ring, *staged))
                    saved = [t.clone() for t in state]
                    try:
                        self._tokens.zero_()
                        self.pos_buf.zero_()
                        for m in jobs:
                            bits, depths = linear_layout(m)
                            self._mask[:m].copy_(mask_tensor(bits))
                            self._depth[:m].copy_(torch.tensor(depths, dtype=torch.int32))
                            self._launch(m)
                            self._launch(m)
                            stream.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=stream):
                                self._launch(m)
                            self._native_graphs[m] = graph
                    finally:
                        for t, before in zip(state, saved):
                            t.copy_(before)
                        current.wait_stream(stream)
        self.graphs.update((m, self._native_graphs[native_rows(m)]) for m in sizes)

    def _graph(self, m, pos=None):
        if m > 6:
            self._refresh_imma_graphs()
        if m not in self.graphs:
            self.capture_graphs((m,))
        return self.graphs[m]

    def _clear(self):
        self._position = None
        self._position_dirty = False
        self._pending = 0
        self._pending_masks = None
        self.logits_buf = self._logits[:0]

    @torch.inference_mode()
    def restore_position(self, pos: int) -> None:
        """Publish the length of KV already restored by the caller on this stream."""
        pos = index(pos)
        if not 0 <= pos <= self.max_seq_len:
            raise ValueError("Position outside KV capacity")
        self._clear()
        self.pos_buf.fill_(pos)
        self._position = pos

    @torch.inference_mode()
    def prefill_chunked(self, prompt_ids, chunk_size=1024, *, progress=None):
        """Replace the request. Return the pending token and [len(taps),DIM] last-token taps."""
        # Preserve the progress callback's known total for legacy generator callers.
        if not hasattr(prompt_ids, "__len__"):
            prompt_ids = list(map(index, prompt_ids))
        token, _, _ = self._prefill(prompt_ids, 0, chunk_size, progress)
        return token, self._hidden[0]

    @torch.inference_mode()
    def prefill_with_taps(self, prompt_ids, tail_len: int = 2048, chunk_size: int = 1024, *,
                          progress=None):
        """Return (seed, owned BF16 [k,len(taps),DIM] tail, absolute start).

        With an unsized iterator, progress receives total=None until the end
        is in lookahead. Only tail_len + chunk_size token IDs need buffering.
        """
        tail_len = index(tail_len)
        if tail_len < 1:
            raise ValueError("tail_len must be positive")
        return self._prefill(prompt_ids, tail_len, chunk_size, progress)

    @torch.inference_mode()
    def prefill_suffix_with_taps(self, suffix_ids, start_pos: int, *, tail_len: int = WINDOW,
                                 chunk_size: int = 1024, progress=None):
        """Append to confirmed KV. Progress counts suffix tokens, tap positions are absolute.

        Only the suffix contributes to the owned tail. If processing is interrupted,
        the ring may have been overwritten. Restore a snapshot or prefill anew.
        """
        start_pos = index(start_pos)
        if start_pos != self.position:
            raise ValueError("start_pos must equal the confirmed position")
        tail_len = index(tail_len)
        if tail_len < 1:
            raise ValueError("tail_len must be positive")
        return self._prefill(suffix_ids, tail_len, chunk_size, progress, start_pos=start_pos)

    def _prefill(self, prompt_ids, tail_len, chunk_size, progress, *, start_pos=0):
        chunk_size = index(chunk_size)
        if not 1 <= chunk_size <= 1024:
            raise ValueError("chunk_size must be in 1..1024")
        capacity = self.max_seq_len - start_pos
        total = len(prompt_ids) if hasattr(prompt_ids, "__len__") else None
        if total is not None:
            if not 1 <= total <= capacity:
                raise ValueError("Invalid prompt or prompt exceeds KV capacity")
            if isinstance(prompt_ids, (list, tuple, range)) and any(
                    not 0 <= index(token) < VOCAB for token in prompt_ids):
                raise ValueError("Invalid prompt token")
        # Tensor iteration would unbind the entire prompt, and on CUDA it
        # would also synchronize once per scalar. Transfer only live slices.
        tensor_ids = isinstance(prompt_ids, torch.Tensor)
        if tensor_ids:
            if prompt_ids.numel() != total or prompt_ids.is_floating_point() or prompt_ids.is_complex():
                raise ValueError("Expected one-dimensional integer prompt IDs")
            prompt_ids = prompt_ids.reshape(-1)
            # PyTorch lacks aminmax for the wider unsigned dtypes. All
            # uint16 IDs fit. A set sign bit on uint32/64 is out of range.
            if prompt_ids.dtype not in (torch.bool, torch.uint8, torch.uint16):
                signed = {torch.uint32: torch.int32, torch.uint64: torch.int64}
                check_ids = prompt_ids.view(signed.get(prompt_ids.dtype, prompt_ids.dtype))
                lo, hi = torch.aminmax(check_ids)
                if int(lo) < 0 or int(hi) >= VOCAB:
                    raise ValueError("Invalid prompt token")
        else:
            ids = map(index, prompt_ids)
        pending = deque()
        start, tail, tail_start = 0, None, None
        # Invalidate pending proposals and the host position before the first
        # in-place KV write. _clear leaves the confirmed KV tensors untouched.
        self._clear()
        with torch.cuda.device(self.device):
            while total is None or start < total:
                if tensor_ids:
                    n = min(chunk_size, total - start)
                    tokens = prompt_ids[start:start+n].to(device=self.device, dtype=torch.long)[None]
                else:
                    # Unknown-length streams need enough lookahead to decide whether
                    # this chunk overlaps the suffix before running its first layer.
                    need = (min(capacity + 1 - start, chunk_size + tail_len)
                            if total is None else min(chunk_size, total - start))
                    pending.extend(islice(ids, max(0, need - len(pending))))
                    if total is None and len(pending) < need:
                        total = start + len(pending)
                    n = min(chunk_size, len(pending))
                    if not n or start + len(pending) > capacity:
                        raise ValueError("Invalid prompt or prompt exceeds KV capacity")
                    chunk = [pending.popleft() for _ in range(n)]
                    if min(chunk) < 0 or max(chunk) >= VOCAB:
                        raise ValueError("Invalid prompt token")
                    tokens = torch.tensor([chunk], dtype=torch.long, device=self.device)
                end = start + n
                taps, tap_slice = {}, None
                if total is not None and tail_len and end > total - tail_len:
                    if tail is None:
                        tail_start = max(0, total - tail_len)
                        tail = self._hidden.new_empty((total - tail_start, len(self.taps), DIM))
                    first = max(start, tail_start)
                    tap_slice = slice(first - start, n)
                    dst = tail[first - tail_start:end - tail_start]
                    taps = dict(zip(self.taps, dst.unbind(1), strict=True))
                elif end == total:
                    taps = dict(zip(self.taps, self._hidden[0].unbind(), strict=True))
                x = run_chunk(self.engine, self._kv, tokens, start_pos + start, taps, tap_slice=tap_slice)
                if progress:
                    progress(end, total)
                start = end
            if tail is not None:
                self._hidden[0].copy_(tail[-1])
                tail_start += start_pos
            e = self.engine
            h = F.rms_norm(x.float(), (DIM,), e.norm_weight, 1e-5).bfloat16()
            raw = e.lm_head.forward(h).reshape(1, -1)
            if self.save_logits:
                self.logits_buf = self._logits[:1]
            if self.temperature > 0.0:
                self._sample_state[5].fill_(start_pos + total)
            # The extension bakes in the checkpoint's multiplier and softcap.
            if (raw.is_cuda and raw.dtype == torch.bfloat16
                    and e.output_multiplier == 0.19611613513818404 and e.softcap == 20.0):
                cuda.softcap_argmax_m_b1(raw, self.logits_buf if self.save_logits else None,
                                         self._ids[:1], self._sample_state, None, True)
            else:
                logits = torch.tanh(raw.float() * (e.output_multiplier / e.softcap)) * e.softcap
                if self.save_logits:
                    self.logits_buf[0].copy_(logits.view(-1))
                if self.temperature == 0.0:
                    self._ids[0].copy_(logits.argmax())
                else:
                    # Diagnostic heads with a different multiplier/dtype and CPU mocks.
                    self._ids[0].fill_(cuda._sample_cpu(logits.contiguous().cpu(),
                                                       self._sample_state.cpu(), is_prefill=True))
            self.pos_buf.fill_(start_pos + total)
            self._position = start_pos + total
            return int(self._ids[0].item()), tail, tail_start

    def prefill(self, prompt_ids):
        return self.prefill_chunked(prompt_ids)

    @torch.inference_mode()
    def seed_synthetic_context(self, target_len, seed=262144):
        """Initialize valid finite KV for latency tests. Discards any real request."""
        n = index(target_len)
        if not 0 <= n <= self.max_seq_len:
            raise ValueError("Synthetic length outside the cache")
        self._clear()
        rng = torch.Generator(device=self.device).manual_seed(seed)
        for ring in self.ring:
            ring[:, :, :min(n, WINDOW)].normal_(generator=rng)
        for prefix in (self.k_bf16, self.v_bf16):
            prefix[:, :, :min(n, self.bf16_window)].normal_(generator=rng)
        archived = max(0, n - self.bf16_window)
        for q, meta in ((self.k_q4, self.k_meta), (self.v_q4, self.v_meta)):
            q[:, :, :archived].random_(0, 256, generator=rng)
            meta[:, :, :archived, :4].fill_(0.125)
            meta[:, :, :archived, 4:].fill_(-7.5)
        self.pos_buf.fill_(n)
        self._position = n

    @torch.inference_mode()
    def verify_step(self, cand_tok_ids, tree_mask, pos_offsets):
        """Replay once, returning successor IDs [M] and post-FFN taps [M,len(taps),D].

        GPU callers supply valid in-vocabulary IDs, int32 ancestor masks
        (uint16 also accepted through M=16), int32 depths and a valid path.
        CPU layouts are checked for cycles and ancestry. The graph path
        requires no readback.
        """
        return self._verify(cand_tok_ids, tree_mask, pos_offsets, False)

    @torch.inference_mode()
    def verify_step_sdpa(self, cand_tok_ids, tree_mask, pos_offsets):
        """Diagnostic with eager attention on short prefixes, outside graph timing."""
        return self._verify(cand_tok_ids, tree_mask, pos_offsets, True)

    def _verify(self, cand_tok_ids, tree_mask, pos_offsets, sdpa):
        # Graphs always use pos_buf. Only the eager diagnostic requires
        # a host position to slice the confirmed prefix.
        pos, m = self.position if sdpa else self._position, cand_tok_ids.numel()
        if pos is None:
            raise RuntimeError("Call prefill() first")
        if m not in self.supported_m or pos + m > MAX_POSITION:
            raise ValueError(f"Unsupported M={m} or model position limit exceeded at {pos}")
        if sdpa and pos + m > SDPA_LIMIT:
            raise ValueError("SDPA diagnostic exceeds bounded scratch limit")
        inputs = ((cand_tok_ids, self._tokens), (tree_mask, self._mask), (pos_offsets, self._depth))
        for src, dst in inputs:
            legacy = dst is self._mask and m <= 16 and src.dtype == torch.uint16
            if (src.shape != (m,) or (src.dtype != dst.dtype and not legacy)
                    or src.device.type not in ("cpu", "cuda")):
                raise ValueError(f"Expected [{m}] {dst.dtype} tensor")
            if src.is_cuda and src.device != self.device:
                raise ValueError("All CUDA inputs must be on the verifier's device")
        masks = None
        if not cand_tok_ids.is_cuda and any(t < 0 or t >= VOCAB for t in cand_tok_ids.tolist()):
            raise ValueError("Candidate outside the vocabulary")
        if sdpa or (not tree_mask.is_cuda and not pos_offsets.is_cuda):
            masks = _validate_layout(tree_mask.tolist(), pos_offsets.tolist())
        rows = native_rows(m)
        graph = None if sdpa else self._graph(m, pos)
        self._pending, self._pending_masks = 0, None
        for src, dst in inputs:
            if src.dtype == torch.uint16:
                # CUDA copy kernels need only support ordinary signed types.
                # Bit 15 may be set in a valid 16-node path.
                dst[:m].copy_(src.view(torch.int16), non_blocking=True)
                if m == 16:
                    dst[:m].bitwise_and_(0xffff)
            else:
                dst[:m].copy_(src, non_blocking=True)
        if m < rows:
            # Padding consists of isolated self-only rows. Their logits and
            # staging slots cannot be selected by any real row or commit.
            self._tokens[m:rows].zero_()
            self._depth[m:rows].zero_()
            self._mask[m:rows].copy_(self._self_bits[m:rows])
        if sdpa:
            self._launch(rows, self._depth[:rows].tolist())
        else:
            graph.replay()
        self.logits_buf = self._logits[:m if self.save_logits else 0]
        self._pending, self._pending_masks = m, masks
        return self._ids[:m], self._hidden[:m]

    def _check_commit(self, slots):
        if not self._pending:
            raise RuntimeError("No uncommitted verification")
        mask = 0
        for i in slots:
            if not 0 <= i < self._pending or mask & (1 << i):
                raise ValueError("Accepted slots must be unique and in the pending tree")
            mask |= 1 << i
            if self._pending_masks is not None and self._pending_masks[i] != mask:
                raise ValueError("Accepted slots must be a root-to-node path")

        if slots and self.position + len(slots) > self.max_seq_len:
            raise ValueError("Commit would exceed confirmed KV capacity")

    @torch.inference_mode()
    def commit_tree(self, accepted_node_indices, *, check=True):
        """Commit a root-to-node path. Use check=False only for a trusted host sequence."""
        slots = list(map(index, accepted_node_indices)) if check else accepted_node_indices
        n = len(slots)
        if check:
            self._check_commit(slots)
        elif not self._pending or n > self._pending or (n and self.position + n > self.max_seq_len):
            raise ValueError("Commit exceeds the pending tree or KV capacity")
        if n:
            cuda.kv_commit_262k_b1(self.ring, self.packed, self.pos_buf, slots)
            self._position += n
            self.pos_buf.fill_(self._position)
        self._pending, self._pending_masks = 0, None

    commit_262k = commit_tree

    @torch.inference_mode()
    def commit_tree_gpu(self, slots_i32_gpu, count_i32_gpu, host_count: int | None = None):
        """Commit a trusted device path on the current stream, without readback.

        Supply a contiguous int32 vector of indices and one int32 count.
        If provided, host_count must already equal that count. Otherwise the
        device owns the position until pos/position, a nonempty host commit
        or the SDPA diagnostic needs it. The caller guarantees a valid path,
        sufficient remaining capacity and positions within the model limit.
        """
        if not self._pending:
            raise RuntimeError("No uncommitted verification")
        if (slots_i32_gpu.ndim != 1 or count_i32_gpu.numel() != 1 or
                any(t.device != self.device or t.dtype != torch.int32 or not t.is_contiguous()
                    for t in (slots_i32_gpu, count_i32_gpu))):
            raise ValueError("Expected a contiguous int32 vector and count on the verifier device")
        # A fixed-width matcher can always supply a 32-element vector.
        slots = slots_i32_gpu[:self._pending]
        if host_count is not None:
            if type(host_count) is not int or not 0 <= host_count <= slots.numel():
                raise ValueError("Expected an integer count within the pending tree")
            if self._position + host_count > self.max_seq_len:
                raise ValueError("Commit would exceed confirmed KV capacity")
        cuda.kv_commit_262k_gpu_b1(self.ring, self.packed, self.pos_buf, slots, count_i32_gpu, True,
                                  capacity=self.max_seq_len)
        if host_count is None:
            self._position_dirty = True
        else:
            self._position += host_count
        self._pending, self._pending_masks = 0, None

    def commit_linear(self, n_accepted, *, check=True):
        n = index(n_accepted)
        if not 0 <= n <= STAGE:
            raise ValueError(f"Expected 0..{STAGE} accepted inputs including the seed")
        self.commit_tree(_LINEAR_SLOTS[n], check=check)

    @torch.inference_mode()
    def step_m1(self, token_id):
        """Consume and commit a single pending token. Return its successor as an int."""
        token = (token_id.reshape(1) if isinstance(token_id, torch.Tensor)
                 else torch.tensor([index(token_id)], dtype=torch.long))
        successors, _ = self.verify_step(token, torch.ones(1, dtype=torch.uint16),
                                         torch.zeros(1, dtype=torch.int32))
        self.commit_linear(1)
        return int(successors[0].item())
