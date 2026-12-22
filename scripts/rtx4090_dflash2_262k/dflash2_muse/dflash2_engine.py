"""Batch-one DFlash-2 drafter for the Muse-Glimmer 262K verifier.

Construct DFlash2SpeculativeDecoder(target_engine) with a loaded MuseGlimmerW4A8Engine.
The verifier consumes the root plus accepted proposals. Its final prediction is
the next pending anchor. One draft graph always injects the *previous* path
before producing a new tree. Use one request and one calling stream at a time.
All tensors returned by the drafter are borrowed until the next operation.
"""
from __future__ import annotations

import json
import math
import time
from operator import index
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open

if __package__:
    from . import dflash2_cuda as cuda
else:
    import dflash2_cuda as cuda

DRAFT_DIR = Path(__file__).resolve().parents[1] / "Muse-Glimmer-1.5-30B-INT4-assistant"
TAPS = (0, 12, 24, 36, 48)
D, F, VOCAB, WINDOW = 6656, 19968, 202048, 2048
BLOCK, STEPS, MASK, PREFILL_ROWS = 16, 15, 201818, 256
MAX_POSITION = 1 << 20
BF, INT, LONG = torch.bfloat16, torch.int32, torch.int64
GIB = 1 << 30


def pack_q4_linear_from_hf(packed: torch.Tensor) -> torch.Tensor:
    """Merge HF bytes j and j+64 into Meta bytes 2j and 2j+1 within each group."""
    if packed.dtype != torch.uint8 or packed.ndim != 2 or packed.shape[1] % 128:
        raise ValueError("Expected HF uint8 [N,K/2] for K divisible by 256")
    raw = packed.unflatten(1, (-1, 128))
    a, b = raw[..., :64], raw[..., 64:]
    result = torch.empty(raw.shape, dtype=torch.uint8, device=packed.device)
    result[..., ::2] = (a & 15) | (b << 4)
    result[..., 1::2] = (a >> 4) | (b & 240)
    return result.flatten(1)


def checkpoint_layout():
    """Return the exact expected safetensors shape and data type for every key."""
    entries = {
        "candidate_selector.predecessor_codebook": ((VOCAB, 256), "BF16"),
        "candidate_selector.successor_codebook": ((VOCAB, 256), "BF16"),
        "candidate_selector.hidden_projection.weight": ((256, D), "BF16"),
        "hidden_norm.weight": ((D,), "BF16"),
        "norm.weight": ((D,), "BF16"),
    }

    def matrix(prefix, n, k):
        entries[prefix + ".weight_packed"] = ((n, k // 2), "U8")
        for param in ("scale", "offset"):
            entries[prefix + ".weight_" + param] = ((n, k // 256), "F16")

    matrix("fc", D, 5 * D)
    for i in range(5):
        p = f"layers.{i}."
        for name, n in (("q", 4096), ("k", 1024), ("v", 1024)):
            matrix(p + f"self_attn.{name}_proj", n, D)
        matrix(p + "self_attn.o_proj", D, 4096)
        for name in ("gate", "up"):
            matrix(p + f"mlp.{name}_proj", F, D)
        matrix(p + "mlp.down_proj", D, F)
        for name in ("input_layernorm", "post_attention_layernorm"):
            entries[p + name + ".weight"] = ((D,), "BF16")
        for name in ("q_norm", "k_norm"):
            entries[p + "self_attn." + name + ".weight"] = ((128,), "BF16")
        for name in ("attention_conv", "mlp_conv"):
            entries[p + name + ".base_kernel"] = ((2, 2, D), "BF16")
            entries[p + name + ".kernel_projection.weight"] = ((1664, D), "BF16")
    return entries


def _validate_checkpoint(directory, f):
    def config(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    cfg = config("config.json")
    quant = config("packed_quant_config.json")
    idx = config("model.safetensors.index.json")
    expected = dict(hidden_size=D, intermediate_size=F, num_hidden_layers=5,
                    num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                    vocab_size=VOCAB, sliding_window=WINDOW, is_causal=False,
                    rms_norm_eps=1e-5, layer_types=["sliding_attention"] * 5,
                    num_target_layers=52, max_position_embeddings=MAX_POSITION)
    flash = dict(block_size=BLOCK, mask_token_id=MASK, conv_kernel_size=2, conv_group_size=16,
                 selector_rank=256, selector_top_k=16, target_layer_ids=[i + 1 for i in TAPS])
    for source, parameters in ((cfg, expected), (cfg["dflash_config"], flash),
                               (cfg["rope_parameters"], dict(rope_theta=500000., rope_type="default")),
                               (quant, dict(packing_order="low_nibble_even_col", group_size=256,
                                            code_dtype="uint4", quant_axis=-1))):
        for key, value in parameters.items():
            if source.get(key) != value:
                raise ValueError(f"Expected {key}={value}, got {source.get(key)}")
    layout = checkpoint_layout()
    if idx["weight_map"] != dict.fromkeys(layout, "model.safetensors") or set(f.keys()) != layout.keys():
        raise ValueError("Unexpected DFlash-2 index or tensor names")
    size = 0
    for name, (shape, dtype) in layout.items():
        item = f.get_slice(name)
        if tuple(item.get_shape()) != shape or item.get_dtype() != dtype:
            raise ValueError(f"Expected {name} {shape} {dtype}")
        size += math.prod(shape) * (1 if dtype == "U8" else 2)
    if size != idx["metadata"]["total_size"]:
        raise ValueError("Mismatched checkpoint payload size")
    return size


class Q4(NamedTuple):
    q_lin: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor

    def project(self, x, out):
        cuda.w4a16_q4_gemm_b1(x, *self, out)


class Layer(NamedTuple):
    input_norm: torch.Tensor
    post_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    qkv_proj: Q4
    kv_proj: Q4
    o_proj: Q4
    gate_up_proj: Q4
    down_proj: Q4
    attn_base: torch.Tensor
    attn_proj: torch.Tensor
    mlp_base: torch.Tensor
    mlp_proj: torch.Tensor


class Weights(NamedTuple):
    fc: Q4
    hidden_norm: torch.Tensor
    norm: torch.Tensor
    sel_hidden: torch.Tensor
    sel_prev: torch.Tensor
    sel_next: torch.Tensor
    layers: tuple[Layer, ...]


def _load_weights(directory, device):
    """Pack on CPU directly into the final fused row ranges. Never materialize a dense Q4 matrix."""
    directory = Path(directory)
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as f:
        _validate_checkpoint(directory, f)
        get = f.get_tensor

        def dense(name):
            return get(name).to(device)

        def norm(name):
            return get(name + ".weight").float().to(device)

        def packed(*names):
            src = [get(name + ".weight_packed") for name in names]
            n, k2 = sum(t.shape[0] for t in src), src[0].shape[1]
            dst = Q4(torch.empty((n, k2), device=device, dtype=torch.uint8),
                     torch.empty((n, k2 // 128), device=device, dtype=torch.float16),
                     torch.empty((n, k2 // 128), device=device, dtype=torch.float16))
            start = 0
            for name, raw in zip(names, src):
                end = start + len(raw)
                for j in range(0, len(raw), 512):
                    chunk = pack_q4_linear_from_hf(raw[j:j + 512])
                    dst.q_lin[start + j:start + j + len(chunk)].copy_(chunk)
                dst.scale[start:end].copy_(get(name + ".weight_scale"))
                dst.offset[start:end].copy_(get(name + ".weight_offset"))
                start = end
            return dst

        layers = []
        for i in range(5):
            p = f"layers.{i}."
            attn, mlp = p + "self_attn.", p + "mlp."
            qkv = packed(*(attn + name + "_proj" for name in ("q", "k", "v")))
            kv = Q4(*(x[4096:6144] for x in qkv))
            layers.append(Layer(
                norm(p + "input_layernorm"), norm(p + "post_attention_layernorm"),
                norm(attn + "q_norm"), norm(attn + "k_norm"), qkv, kv, packed(attn + "o_proj"),
                packed(mlp + "gate_proj", mlp + "up_proj"), packed(mlp + "down_proj"),
                dense(p + "attention_conv.base_kernel"), dense(p + "attention_conv.kernel_projection.weight"),
                dense(p + "mlp_conv.base_kernel"), dense(p + "mlp_conv.kernel_projection.weight")))
        return Weights(packed("fc"), norm("hidden_norm"), norm("norm"),
                       dense("candidate_selector.hidden_projection.weight"),
                       dense("candidate_selector.predecessor_codebook"),
                       dense("candidate_selector.successor_codebook"), tuple(layers))


def _unique_bytes(items):
    """Count each backing storage once, including all fused slices and scratch aliases."""
    stores = {}

    def visit(x):
        if isinstance(x, torch.Tensor):
            store = x.untyped_storage()
            stores[store.data_ptr()] = store.nbytes()
        elif isinstance(x, tuple):
            for child in x:
                visit(child)
    visit(items)
    return sum(stores.values())


class _Scratch:
    def __init__(self, device):
        def alloc(*shape, dtype=BF):
            return torch.empty(shape, dtype=dtype, device=device)

        # Disjoint lifetimes. The input taps, residual output after norm, selector
        # gate and selection results that cross an arena boundary live separately.
        self.logits = alloc(STEPS, VOCAB)
        arena = self.logits.flatten()
        self.prefill_h = arena[:PREFILL_ROWS * D].view(PREFILL_ROWS, D)
        self.prefill_kv = arena[PREFILL_ROWS * D:PREFILL_ROWS * (D + 2048)].view(PREFILL_ROWS, 2048)
        self.h = alloc(BLOCK, D)
        self.slots_h = self.h[1:]
        self.x, self.conv, self.dyn = (
            t.view(BLOCK, -1) for t in arena[:BLOCK * (2 * D + 1664)].split(
                (BLOCK * D, BLOCK * D, BLOCK * 1664)))
        work = arena[BLOCK * (2 * D + 1664):]
        self.qkv = work[:BLOCK * 6144].view(BLOCK, 6144)
        self.attn = work[BLOCK * 6144:BLOCK * 10240].view(BLOCK, 4096)
        self.partial = work[BLOCK * 10240:].view(torch.float32)[:cuda.ATTN_PARTIAL_FLOATS]
        if self.partial.numel() != cuda.ATTN_PARTIAL_FLOATS:
            raise RuntimeError("Insufficient attention scratch")
        self.gu = work[:BLOCK * 2 * F].view(BLOCK, 2 * F)
        self.act = work[BLOCK * 2 * F:BLOCK * 3 * F].view(BLOCK, F)
        self.gate = alloc(STEPS, 256)
        self.cand_ids = alloc(STEPS, 16, dtype=LONG)
        self.values = alloc(STEPS, 16, dtype=torch.float32)
        self.topk = alloc(cuda.TOPK_SCRATCH_WORDS, dtype=INT)
        self.taps = alloc(BLOCK, 5, D).zero_()
        self.tokens = alloc(BLOCK, dtype=LONG).zero_()
        self.masks = alloc(BLOCK, dtype=torch.uint16)
        self.depths = alloc(BLOCK, dtype=INT).zero_()
        self.parents = alloc(BLOCK, dtype=INT).fill_(-1)
        self.anchor = alloc(1, dtype=LONG).zero_()
        self.context = alloc(1, dtype=INT).zero_()
        self.start = alloc(1, dtype=INT).zero_()
        # One 200-byte D2H transfer supplies everything needed by commit_tree.
        self.packet = alloc(25, dtype=LONG).zero_()
        self.emitted = self.packet[:16]
        self.slots = self.packet[16:24].view(INT)
        self.count = self.packet[24:].view(INT)[:1]

    @property
    def nbytes(self):
        return _unique_bytes(tuple(vars(self).values()))


def _policy(budget, tau, max_branch, linear_only):
    budget, max_branch, tau = index(budget), index(max_branch), float(tau)
    if not (1 <= budget <= 16 and 1 <= max_branch <= 16 and 2. ** -149 <= tau <= 3.4028234e38):
        raise ValueError("Expected budget and max_branch in 1..16 and positive finite FP32 tau")
    return budget, tau, max_branch, bool(linear_only)


class DFlash2Engine:
    """SM89 W4A16 drafter with fixed-address scratch and one replaceable graph."""

    def __init__(self, target_engine, draft_dir=DRAFT_DIR):
        self.target = target_engine
        self.device = target_engine.emb_packed.device
        if self.device.type != "cuda":
            raise ValueError("Load the Muse-Glimmer target on CUDA before constructing the drafter")
        self.emb_packed = target_engine.emb_packed
        self.emb_scale = target_engine.emb_scale
        self.emb_offset = target_engine.emb_offset
        self.lm_head = target_engine.lm_head
        self._head = Q4(self.lm_head.q_lin, self.lm_head.scale, self.lm_head.offset)
        for tensors in ((self.emb_packed, self.emb_scale, self.emb_offset), self._head):
            for x, width, dtype in zip(tensors, (D // 2, 26, 26),
                                       (torch.uint8, torch.float16, torch.float16)):
                if (x.device != self.device or x.dtype != dtype or not x.is_contiguous()
                        or x.shape != (VOCAB, width)):
                    raise ValueError("Expected packed target embedding and head on the same device")
        self.weights = w = _load_weights(draft_dir, self.device)
        self.layers, self.fc = w.layers, w.fc
        self.k_ring, self.v_ring = (torch.empty((5, 8, WINDOW, 128), device=self.device, dtype=BF)
                                    for _ in range(2))
        self._banks = tuple(zip(self.k_ring.unbind(), self.v_ring.unbind()))
        self.buf = b = _Scratch(self.device)
        self.anchor_gpu, self.ctx_len_gpu = b.anchor, b.context
        self.inject_pos_gpu, self.acc_len_gpu = b.start, b.count
        self.inject_taps = b.taps
        self.weight_bytes = _unique_bytes(w)
        self.kv_bytes = _unique_bytes((self.k_ring, self.v_ring))
        self.scratch_bytes = b.nbytes
        self.persistent_bytes = self.weight_bytes + self.kv_bytes + self.scratch_bytes
        self.graph = None
        self._stream = None
        self.policy = None
        self._outputs = None

    def _inject(self, flat, start=None):
        b = self.buf
        n = flat.shape[0]
        h, kv = b.prefill_h[:n], b.prefill_kv[:n]
        self.fc.project(flat, h)
        cuda.rms_norm(h, self.weights.hidden_norm, h)
        for layer, (k, v) in zip(self.layers, self._banks):
            layer.kv_proj.project(h, kv)
            if start is None:
                cuda.inject_kv_scatter(kv, layer.k_norm, k, v, b.start, b.count)
            else:
                cuda.inject_kv_scatter_host(kv, layer.k_norm, k, v, start, n)

    @torch.inference_mode()
    def inject_prefill_taps(self, tail_taps, start_pos: int):
        """Write the surviving prompt suffix and arm cycle zero with zero pending rows.

        start_pos is the absolute position of tail_taps[0]. The caller supplies
        the entire surviving suffix or has already injected earlier chunks.
        """
        start_pos = index(start_pos)
        if (tail_taps.ndim != 3 or tail_taps.shape[1:] != (5, D) or tail_taps.dtype != BF
                or tail_taps.device != self.device or start_pos < 0
                or start_pos + len(tail_taps) > MAX_POSITION):
            raise ValueError("Expected BF16 prompt tail [N,5,6656] at a valid absolute position")
        end = start_pos + len(tail_taps)
        for i in range(max(0, len(tail_taps) - WINDOW), len(tail_taps), PREFILL_ROWS):
            part = tail_taps[i:i + PREFILL_ROWS].contiguous()
            self._inject(part.view(len(part), 5 * D), start_pos + i)
        self.ctx_len_gpu.fill_(end)
        self.inject_pos_gpu.fill_(end)
        self.acc_len_gpu.zero_()

    def _launch(self, policy):
        b, w = self.buf, self.weights
        self._inject(b.taps.view(BLOCK, 5 * D))
        cuda.fill_block_embed_raw(b.anchor, MASK, self.emb_packed, self.emb_scale, self.emb_offset, b.x)
        cuda.rms_norm(b.x, self.layers[0].input_norm, b.h)
        for i, (layer, (k, v)) in enumerate(zip(self.layers, self._banks)):
            cuda.bf16_projection(b.h, layer.attn_proj, b.dyn)
            cuda.grouped_conv_prepare(b.h, b.dyn, layer.attn_base, b.conv)
            layer.qkv_proj.project(b.conv, b.qkv)
            cuda.dflash2_swa_bidir_attn(b.qkv, layer.q_norm, layer.k_norm, k, v,
                                        b.context, b.attn, b.partial)
            layer.o_proj.project(b.attn, b.conv)
            cuda.grouped_conv_finish_add_norm(b.conv, b.dyn, layer.attn_base, b.x, layer.post_norm, b.h)
            cuda.bf16_projection(b.h, layer.mlp_proj, b.dyn)
            cuda.grouped_conv_prepare(b.h, b.dyn, layer.mlp_base, b.conv)
            layer.gate_up_proj.project(b.conv, b.gu)
            cuda.swiglu_bf16(b.gu, b.act)
            layer.down_proj.project(b.act, b.conv)
            next_norm = self.layers[i + 1].input_norm if i < 4 else w.norm
            cuda.grouped_conv_finish_add_norm(b.conv, b.dyn, layer.mlp_base, b.x, next_norm, b.h)
        # Project only slots 1..15. Raw BF16 logits, unit multiplier, no softcap.
        self._head.project(b.slots_h, b.logits)
        cuda.topk16_vocab(b.logits, b.cand_ids, b.values, b.topk)
        cuda.bf16_projection(b.slots_h, w.sel_hidden, b.gate)
        cuda.selector_lattice_tree(b.gate, w.sel_prev, w.sel_next, b.cand_ids, b.values, b.anchor,
                                   b.tokens, b.masks, b.depths, b.parents, *policy)

    @torch.inference_mode()
    def capture_graph(self, budget=16, tau=2.0, max_branch=8, linear_only=False):
        """Warm and capture injection, the five layers, target head, top-16 and selection."""
        policy = _policy(budget, tau, max_branch, linear_only)
        if policy == self.policy and self.graph is not None:
            return self.graph
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=self.device)
            stream, b = self._stream, self.buf
            stream.wait_stream(current)
            try:
                with torch.cuda.stream(stream):
                    # Deterministic isolated padding for non-native verification widths.
                    b.tokens.zero_()
                    b.masks.copy_(torch.tensor([1 << j for j in range(BLOCK)], dtype=torch.uint16))
                    b.depths.zero_()
                    b.parents.fill_(-1)
                    for _ in range(2):
                        self._launch(policy)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self._launch(policy)
            finally:
                current.wait_stream(stream)
        self.policy, self.graph = policy, graph
        self._outputs = (b.tokens[:policy[0]], b.masks[:policy[0]], b.depths[:policy[0]])
        return graph

    @torch.inference_mode()
    def draft_only(self, anchor=None):
        """First proposal after prefill. Optionally supply the target's first prediction."""
        if anchor is not None:
            if isinstance(anchor, torch.Tensor):
                self.anchor_gpu.copy_(anchor.reshape(1))
            else:
                token = index(anchor)
                if not 0 <= token < VOCAB:
                    raise ValueError("Anchor outside vocabulary")
                self.anchor_gpu.fill_(token)
        self.acc_len_gpu.zero_()
        return self.inject_and_draft()

    @torch.inference_mode()
    def inject_and_draft(self):
        """Replay the same graph at every position and return borrowed verifier inputs."""
        if self.graph is None:
            self.capture_graph()
        self.graph.replay()
        return self._outputs

    @torch.inference_mode()
    def match_and_gather_taps(self, preds, taps, budget=None):
        """Advance context and keep the *old* start for the next graph's KV scatter."""
        b = self.buf
        cuda.match_and_gather_taps(preds, b.tokens, b.parents, taps, b.taps, b.slots,
                                   b.emitted, b.count, b.anchor, b.start, b.context,
                                   self.policy[0] if budget is None else budget)
        return b.packet



class DFlash2SpeculativeDecoder:
    """Greedy, single-request decoder. Supply a target or reuse a compatible verifier.

    Graph preparation is excluded from the timings. The prefill seed is the first
    generated token. Decode throughput and mean emission count subsequent tokens,
    including a correction or bonus, and exclude any suffix after EOS.
    """

    def __init__(self, target_engine, draft_dir=DRAFT_DIR, *, max_seq_len=262144,
                 budget=16, tau=2.0, max_branch=8, linear_only=False,
                 spec_engine=None, draft_engine=None):
        self.policy = _policy(budget, tau, max_branch, linear_only)
        if spec_engine is None:
            from fast_muse_262k import MuseGlimmer262KSpecEngine
            spec_engine = MuseGlimmer262KSpecEngine(
                target_engine, max_seq_len=max_seq_len, taps=TAPS,
                save_logits=False, supported_m=(1, 12, 16))
        if (spec_engine.engine is not target_engine or spec_engine.taps != TAPS or
                spec_engine.save_logits or 1 not in spec_engine.supported_m):
            raise ValueError("Verifier must share the target, capture DFlash-2 taps and disable logits")
        self.spec_engine = spec_engine
        self.device = spec_engine.device
        # Choose an already-supported native row count. Padding after the active
        # prefix is self-only, and match never considers these rows.
        widths = [m for m in spec_engine.supported_m if m >= self.policy[0] and m in (1, 2, 4, 6, 8, 12, 16)]
        if not widths:
            raise ValueError("No supported verifier width covers the tree budget")
        self.verify_m = min(widths)
        if draft_engine is None:
            draft_engine = DFlash2Engine(target_engine, draft_dir)
        if draft_engine.target is not target_engine:
            raise ValueError("The drafter and verifier must share the same target instance")
        self.draft_engine = draft_engine
        b = draft_engine.buf
        self._verify_inputs = (b.tokens[:self.verify_m], b.masks[:self.verify_m], b.depths[:self.verify_m])
        self._root_inputs = (b.anchor, b.masks[:1], b.depths[:1])
        self._host = torch.empty_like(b.packet, device="cpu", pin_memory=True)
        self._emitted = self._host[:16].numpy()
        self._slots = self._host[16:24].view(INT).numpy()
        self._count = self._host[24:].view(INT).numpy()

    def capture_graphs(self):
        self.spec_engine.capture_graphs((1, self.verify_m))
        self.draft_engine.capture_graph(*self.policy)

    def _decode(self, first, max_new, eos):
        spec, draft = self.spec_engine, self.draft_engine
        b, budget = draft.buf, self.policy[0]
        out, cycles = [first], 0
        b.anchor.fill_(first)
        while len(out) < max_new and out[-1] not in eos and spec.position < spec.max_seq_len:
            pos = spec.position
            if pos + BLOCK <= MAX_POSITION:
                draft.inject_and_draft()
                preds, taps = spec.verify_step(*self._verify_inputs)
                packet = draft.match_and_gather_taps(preds, taps, budget)
            else:
                # No spare rotary positions for a 16-row draft block. Only
                # the pending anchor is consumed at the model's hard boundary.
                preds, taps = spec.verify_step(*self._root_inputs)
                packet = draft.match_and_gather_taps(preds, taps, 1)
            self._host.copy_(packet)
            accepted = int(self._count[0])
            if not 1 <= accepted <= budget:
                raise RuntimeError(f"Invalid accepted path length {accepted}")
            take = min(accepted, max_new - len(out), spec.max_seq_len - pos)
            emitted = self._emitted[:take].tolist()
            for i, token in enumerate(emitted):
                if token in eos:
                    take = i + 1
                    del emitted[take:]
                    break
            spec.commit_tree(self._slots[:take].tolist())
            if take != accepted:
                # Keep both engines at the same logical boundary on a partial
                # terminal commit. The prefix of the gathered taps remains valid.
                b.count.fill_(take)
                b.context.fill_(pos + take)
                b.anchor.fill_(emitted[-1])
            out.extend(emitted)
            cycles += 1
        reason = "eos" if out[-1] in eos else ("length" if len(out) == max_new else "capacity")
        return out, cycles, reason

    @torch.inference_mode()
    def generate(self, prompt_ids, max_new_tokens=256, eos_ids=(200001,), chunk_size=1024):
        """Return generated IDs (including the seed and EOS) and synchronized wall-clock stats."""
        limit, chunk_size = index(max_new_tokens), index(chunk_size)
        if limit < 0 or not 1 <= chunk_size <= 1024:
            raise ValueError("Expected max_new_tokens >= 0 and chunk_size in 1..1024")
        eos = frozenset(map(index, eos_ids))
        if limit == 0:
            return [], dict(prefill_ms=0., decode_ms=0., tok_per_s=0., mean_emitted=0., cycles=0,
                            peak_vram_gib=torch.cuda.memory_allocated(self.device) / GIB,
                            generated_tokens=0, decode_tokens=0, finish_reason="length")
        with torch.cuda.device(self.device):
            self.capture_graphs()
            stream = torch.cuda.current_stream(self.device)
            stream.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)
            before = time.perf_counter()
            first, tail, start = self.spec_engine.prefill_with_taps(
                prompt_ids, tail_len=WINDOW, chunk_size=chunk_size)
            self.draft_engine.inject_prefill_taps(tail, start)
            del tail
            stream.synchronize()
            middle = time.perf_counter()
            out, cycles, reason = self._decode(index(first), limit, eos)
            stream.synchronize()
            after = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(self.device)
        decoded = len(out) - 1
        stats = dict(prefill_ms=(middle - before) * 1000., decode_ms=(after - middle) * 1000.,
                     tok_per_s=decoded / (after - middle) if after > middle else 0.,
                     mean_emitted=decoded / cycles if cycles else 0., cycles=cycles,
                     peak_vram_gib=peak / GIB, generated_tokens=len(out), decode_tokens=decoded,
                     finish_reason=reason)
        return out, stats

