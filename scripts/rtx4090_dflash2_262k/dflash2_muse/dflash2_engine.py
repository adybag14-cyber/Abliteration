"""Batch-one DFlash-2 drafter for the Muse-Glimmer 262K verifier.

Construct DFlash2SpeculativeDecoder(target_engine) with a loaded MuseGlimmerW4A8Engine.
The verifier consumes the root plus accepted proposals. Its final prediction is
the next pending anchor. Each draft graph injects the *previous* path
before producing a new tree. Use one request and one calling stream at a time.
All tensors returned by the drafter are borrowed until the next operation.
"""
from __future__ import annotations

import json
import math
import sys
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
NODES, PATH, MAX_GRAFT = 32, 32, 8
MIN_TIP_DEPTH = 12
HIST_CAP = cuda.HIST_CAP
NATIVE_M = (1, 2, 4, 6, 8, 12, 16, 24, 32)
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


def _draft_head(head, hot_vocab_ids):
    """Freeze a private local-to-global map before slicing the three packed tensors."""
    if hot_vocab_ids is None:
        return head, None
    if (not isinstance(hot_vocab_ids, torch.Tensor) or hot_vocab_ids.dtype != LONG
            or hot_vocab_ids.ndim != 1 or not 16 <= len(hot_vocab_ids) <= VOCAB
            or len(hot_vocab_ids) % 16):
        raise ValueError("Expected a 1D int64 hot vocabulary of size 16..202048 divisible by 16")
    # Validate once, outside capture and before submitting any indexing kernels.
    ids = hot_vocab_ids.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
    if ids.min().item() < 0 or ids.max().item() >= VOCAB or ids.unique().numel() != len(ids):
        raise ValueError("Hot vocabulary IDs must be unique and in range")
    ids = ids.to(head.q_lin.device)
    return Q4(*(x.index_select(0, ids) for x in head)), ids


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
        elif isinstance(x, dict):
            for child in x.values():
                visit(child)
    visit(items)
    return sum(stores.values())


def _packet_views(packet):
    # 32 int64 successor IDs, 32 int32 slots, int32 count and optional GPU tip hit.
    return packet[:32], packet[32:48].view(INT), packet[48:].view(INT)[:1]


class _Scratch:
    def __init__(self, device, vocab_size=VOCAB):
        def alloc(*shape, dtype=BF):
            return torch.empty(shape, dtype=dtype, device=device)

        # Disjoint lifetimes. The input taps, residual output after norm, selector
        # gate and selection results that cross an arena boundary live separately.
        # A [:, :vocab_size] slice of full-width logits is strided. GEMM and
        # top-k require compact rows even for a 16-entry hot vocabulary.
        prefix = BLOCK * (2 * D + 1664)
        arena = alloc(max(STEPS * vocab_size, PREFILL_ROWS * (D + 2048),
                          prefix + max(BLOCK * 3 * F, BLOCK * 10240 + 2 * cuda.ATTN_PARTIAL_FLOATS)))
        self.logits = arena[:STEPS * vocab_size].view(STEPS, vocab_size)
        self.prefill_h = arena[:PREFILL_ROWS * D].view(PREFILL_ROWS, D)
        self.prefill_kv = arena[PREFILL_ROWS * D:PREFILL_ROWS * (D + 2048)].view(PREFILL_ROWS, 2048)
        self.h = alloc(BLOCK, D)
        self.slots_h = self.h[1:]
        self.x, self.conv, self.dyn = (
            t.view(BLOCK, -1) for t in arena[:prefix].split(
                (BLOCK * D, BLOCK * D, BLOCK * 1664)))
        work = arena[prefix:]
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
        self.taps = alloc(PATH, 5, D).zero_()
        self.tokens = alloc(NODES, dtype=LONG)
        self.masks_i32 = alloc(NODES, dtype=INT)
        self.masks = self.masks_i32  # compatibility with direct kernel callers
        self.masks_u16 = alloc(BLOCK, dtype=torch.uint16)
        self.depths = alloc(NODES, dtype=INT)
        self.parents = alloc(NODES, dtype=INT)
        # A non-native long-context budget may need padding restored during
        # decode. Keep the self-only masks on device, including signed bit 31.
        self._padding_masks = torch.tensor([1 << j for j in range(NODES)],
                                           dtype=LONG, device="cpu").int().to(device)
        self.reset_tree()
        self.graft_packet = self.graft_tokens = self.graft_len_gpu = None
        self._tip_packets = {}
        self.tip_query = self.tip_reply = self.tip_tokens = self.tip_len_gpu = None
        self.history = self.hist_tokens = self.hist_len = None
        self.anchor = alloc(1, dtype=LONG).zero_()
        self.context = alloc(1, dtype=INT).zero_()
        self.start = alloc(1, dtype=INT).zero_()
        # One 392-byte D2H transfer, with the same layout on both sides.
        self.packet = alloc(49, dtype=LONG).zero_()
        self.emitted, self.slots, self.count = _packet_views(self.packet)
        self.tip_hit = self.packet.view(INT)[-1:]

    def reset_tree(self):
        self.tokens.zero_()
        self.depths.zero_()
        self.parents.fill_(-1)
        self.masks_i32.copy_(self._padding_masks)
        self.masks_u16.copy_(self.masks_i32[:BLOCK])

    def enable_graft(self):
        if self.graft_packet is None:
            self.graft_packet = self.context.new_zeros(2 * MAX_GRAFT + 1)
            self.graft_tokens = self.graft_packet[:-1].view(LONG)
            self.graft_len_gpu = self.graft_packet[-1:]

    def enable_gpu_history(self):
        if self.history is None:
            # Keep the cursor contiguous with the ring for a single prefill copy.
            self.history = self.context.new_zeros(HIST_CAP + 1)
            self.hist_tokens, self.hist_len = self.history[:-1], self.history[-1:]

    def enable_tip(self, tip_min_depth=STEPS, tip_max_candidates=1):
        # A shared drafter may switch between capture policies. Keep the
        # addresses for each layout stable, including the original int64[17].
        key = tip_min_depth, tip_max_candidates
        if key not in self._tip_packets:
            if key == (STEPS, 1):
                query = self.anchor.new_zeros(BLOCK + 1)
            else:
                # 16 int64 IDs and (node, depth) per candidate, then FP32 gap bits.
                query = self.context.new_zeros((2 * BLOCK + 2) * tip_max_candidates + 1)
            # int32 IDs and a final length word, enough to reach depth 31.
            reply = self.context.new_zeros(PATH - tip_min_depth)
            self._tip_packets[key] = query, reply, reply[:-1], reply[-1:]
        self.tip_query, self.tip_reply, self.tip_tokens, self.tip_len_gpu = self._tip_packets[key]

    @property
    def nbytes(self):
        return _unique_bytes(tuple(vars(self).values()))


def _policy(budget, tau, max_branch, linear_only):
    budget, max_branch, tau = index(budget), index(max_branch), float(tau)
    if not (1 <= budget <= NODES and 1 <= max_branch <= 16 and 2. ** -149 <= tau <= 3.4028234e38):
        raise ValueError("Expected budget in 1..32, max_branch in 1..16 and positive finite FP32 tau")
    return budget, tau, max_branch, bool(linear_only)


def _selector_options(tau_high_conf, gap_lo, gap_hi, tip_min_depth, tip_max_candidates):
    """Only override native defaults when an optional policy is active."""
    high = 0. if tau_high_conf is None else float(tau_high_conf)
    lo, hi = float(gap_lo), float(gap_hi)
    if not all(abs(x) <= 3.4028234e38 for x in (high, lo, hi)) or 0 < high < 2. ** -149:
        raise ValueError("Expected finite FP32 tau_high_conf, gap_lo and gap_hi")
    depth, count = index(tip_min_depth), index(tip_max_candidates)
    if not MIN_TIP_DEPTH <= depth <= STEPS or not 1 <= count <= 4:
        raise ValueError("Expected tip_min_depth in 12..15 and tip_max_candidates in 1..4")
    options = {}
    if high > 0.:
        options.update(tau_high_conf=high, gap_lo=lo, gap_hi=hi)
    if (depth, count) != (STEPS, 1):
        options.update(tip_min_depth=depth, tip_max_candidates=count)
    return options


def _graft_limit(max_graft, use_ngram_graft=None, default=0):
    if max_graft is None:
        max_graft = default or (6 if use_ngram_graft else 0)
    limit = index(max_graft)
    if not 0 <= limit <= MAX_GRAFT:
        raise ValueError("Expected max_graft in 0..8")
    return 0 if use_ngram_graft is False else limit


def _tip_limits(tip_min_depth, tip_max_len, tip_gap_thresh):
    length, gap = index(tip_max_len), float(tip_gap_thresh)
    max_len = PATH - 1 - tip_min_depth
    if not 1 <= length <= max_len or not abs(gap) <= 3.4028234e38:
        raise ValueError(f"Expected tip_max_len in 1..{max_len} and a finite tip_gap_thresh")
    return length, gap


class _TipPolicy(NamedTuple):
    tip_min_match: int
    tip_min_match_low_gap: int
    tip_high_gap: float
    tip_protect_slots: int
    tip_full_gap: float
    tip_root_fallback: bool
    tip_root_gap: float

    def validate(self, budget):
        if not (3 <= self.tip_min_match <= 6 and 3 <= self.tip_min_match_low_gap <= 6):
            raise ValueError("Expected minimum n-gram lengths in 3..6")
        if not 0 <= self.tip_protect_slots <= max(0, budget - 2):
            raise ValueError("Expected tip_protect_slots in 0..budget-2")
        if not all(abs(x) <= 3.4028234e38 for x in
                   (self.tip_high_gap, self.tip_full_gap, self.tip_root_gap)):
            raise ValueError("Expected finite FP32 tip gap thresholds")
        return self


class FastSuffixMatcher:
    """Index only n-grams with a known continuation, longest then most recent.

    The host index keeps verified history, including the pending anchor.
    Root queries use 4..6-grams. Tip queries also allow 3-grams and search
    the speculative spine without adding it to verified history.
    """

    def __init__(self, prompt_ids=(), max_graft=6):
        self.max_graft = _graft_limit(max_graft)
        if isinstance(prompt_ids, torch.Tensor):
            prompt_ids = prompt_ids.reshape(-1).tolist()
        self._index = cuda._SuffixIndex(prompt_ids)

    def extend(self, tokens):
        """Append a batch of verified token IDs, including the new pending anchor."""
        self._index.extend(tokens)

    def match(self):
        return self._index.match(self.max_graft)

    def match_after(self, spine_tokens, max_len=16, min_n=3, max_n=6):
        """Return the continuation of history + spine_tokens without committing any draft IDs."""
        return self._index.match_after(spine_tokens, max_len, min_n, max_n)


class DFlash2Engine:
    """SM89 W4A16 drafter with fixed-address scratch shared by captured graphs."""

    def __init__(self, target_engine, draft_dir=DRAFT_DIR, *,
                 hot_vocab_ids: torch.Tensor | None = None, max_graft=None, use_ngram_graft=None,
                 use_gpu_tip31: bool = False):
        self.target = target_engine
        self.max_graft = _graft_limit(max_graft, use_ngram_graft)
        self.use_gpu_tip31 = bool(use_gpu_tip31)
        self.device = target_engine.emb_packed.device
        if self.device.type != "cuda":
            raise ValueError("Load the Muse-Glimmer target on CUDA before constructing the drafter")
        self.emb_packed = target_engine.emb_packed
        self.emb_scale = target_engine.emb_scale
        self.emb_offset = target_engine.emb_offset
        self.lm_head = target_engine.lm_head
        full_head = Q4(self.lm_head.q_lin, self.lm_head.scale, self.lm_head.offset)
        for tensors in ((self.emb_packed, self.emb_scale, self.emb_offset), full_head):
            for x, width, dtype in zip(tensors, (D // 2, 26, 26),
                                       (torch.uint8, torch.float16, torch.float16)):
                if (x.device != self.device or x.dtype != dtype or not x.is_contiguous()
                        or x.shape != (VOCAB, width)):
                    raise ValueError("Expected packed target embedding and head on the same device")
        self._head, self.hot_vocab_ids = _draft_head(full_head, hot_vocab_ids)
        self.hot_head = self._head if self.hot_vocab_ids is not None else None
        self.weights = w = _load_weights(draft_dir, self.device)
        self.layers, self.fc = w.layers, w.fc
        self.k_ring, self.v_ring = (torch.empty((5, 8, WINDOW, 128), device=self.device, dtype=BF)
                                    for _ in range(2))
        self._banks = tuple(zip(self.k_ring.unbind(), self.v_ring.unbind()))
        self.buf = b = _Scratch(self.device, len(self._head.q_lin))
        if self.max_graft:
            b.enable_graft()
        if self.use_gpu_tip31:
            b.enable_gpu_history()
        self.anchor_gpu, self.ctx_len_gpu = b.anchor, b.context
        self.inject_pos_gpu, self.acc_len_gpu = b.start, b.count
        self.inject_taps = b.taps
        self.weight_bytes = _unique_bytes(w)
        self.kv_bytes = _unique_bytes((self.k_ring, self.v_ring))
        self.graph = None
        self._graphs = {}
        self._active_budget = None
        self._use_tip_graft = False
        self._use_gpu_tip31 = False
        self._graph_key = None
        self._stream = None
        self.policy = None
        self._outputs = None

    @property
    def hot_head_bytes(self):
        return _unique_bytes(self.hot_head)

    @property
    def hot_vocab_bytes(self):
        return self.hot_head_bytes + _unique_bytes(self.hot_vocab_ids)

    @property
    def scratch_bytes(self):
        return self.buf.nbytes

    @property
    def persistent_bytes(self):
        return self.weight_bytes + self.hot_vocab_bytes + self.kv_bytes + self.scratch_bytes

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

    @torch.inference_mode()
    def seed_gpu_history(self, prompt_ids, first_token):
        """Reset the fixed-address ring to the prompt suffix and pending anchor."""
        b = self.buf
        b.enable_gpu_history()
        first = index(first_token)
        if not 0 <= first < VOCAB:
            raise ValueError("Anchor outside vocabulary")
        if isinstance(prompt_ids, torch.Tensor):
            tail = prompt_ids.reshape(-1)[1 - HIST_CAP:]
        else:
            tail = torch.as_tensor(prompt_ids[1 - HIST_CAP:], dtype=INT, device="cpu")
        n = len(tail)
        # Keep a device-resident prompt on device. For host IDs, stage the
        # complete packet on CPU and enqueue exactly one H2D copy.
        seed = b.history if tail.is_cuda else torch.zeros_like(b.history, device="cpu")
        seed[:n].copy_(tail)
        seed[n].fill_(first)
        seed[-1].fill_(n + 1)
        if seed is not b.history:
            b.history.copy_(seed, non_blocking=True)

    def _launch(self, policy, mask_dtype=INT, max_graft=0, use_tip_graft=False, inject_rows=None,
                gpu_tip=None, **selector_options):
        b, w = self.buf, self.weights
        if inject_rows is None:
            inject_rows = PATH if use_tip_graft else BLOCK
        self._inject(b.taps[:inject_rows].view(inject_rows, 5 * D))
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
        cuda.topk16_vocab(b.logits, b.cand_ids, b.values, b.topk, b.logits.shape[1], self.hot_vocab_ids)
        cuda.bf16_projection(b.slots_h, w.sel_hidden, b.gate)
        cuda.selector_lattice_tree(b.gate, w.sel_prev, w.sel_next, b.cand_ids, b.values, b.anchor,
                                   b.tokens, b.masks_i32, b.depths, b.parents, *policy,
                                   graft_tokens=b.graft_tokens, graft_len_gpu=b.graft_len_gpu,
                                   max_graft=max_graft, tip_query=b.tip_query if use_tip_graft else None,
                                   **selector_options)
        if gpu_tip is not None:
            length, gap, last_pos, settings = gpu_tip
            options = settings._asdict()
            # A smaller long-context tree still needs space for a graft.
            options["tip_protect_slots"] = min(settings.tip_protect_slots, policy[0] - 2)
            cuda.gpu_tip31_graft(b.tip_query, b.hist_tokens, b.hist_len, b.tokens, b.masks_i32,
                                 b.depths, b.parents, policy[0], length, gap,
                                 tip_max_candidates=selector_options.get("tip_max_candidates", 1),
                                 tip_min_depth=selector_options.get("tip_min_depth", STEPS),
                                 ctx_len_gpu=b.context, last_tip_pos=last_pos, tip_hit=b.tip_hit,
                                 **options)
        if mask_dtype == torch.uint16:
            b.masks_u16.copy_(b.masks_i32[:BLOCK])

    @torch.inference_mode()
    def capture_graph(self, budget=16, tau=2.0, max_branch=8, linear_only=False, *,
                      mask_dtype=None, max_graft=None, use_tip_graft=False, long_ctx_budget=None,
                      tau_high_conf: float | None = None, gap_lo: float = 2.5, gap_hi: float = 5.0,
                      tip_min_depth: int = 15, tip_max_candidates: int = 1,
                      use_gpu_tip31: bool | None = None, tip_max_len: int = 16,
                      tip_gap_thresh: float = 5.0, max_seq_len: int = MAX_POSITION,
                      tip_min_match: int = 3, tip_min_match_low_gap: int = 3,
                      tip_high_gap: float = 5.0, tip_protect_slots: int = 0,
                      tip_full_gap: float = 8.5, tip_root_fallback: bool = False,
                      tip_root_gap: float = 4.5):
        """Capture one denoising block per replay, sharing buffers across all policies.

        A tip-enabled request can enter either budget with 17..32 pending
        rows. Capture both injection sizes up front so a short path still
        costs one 16-row tile, even immediately after a budget switch.
        """
        policy = _policy(budget, tau, max_branch, linear_only)
        selector = _selector_options(tau_high_conf, gap_lo, gap_hi, tip_min_depth, tip_max_candidates)
        if use_gpu_tip31 is None:
            use_gpu_tip31 = getattr(self, "use_gpu_tip31", False)
        use_tip_graft = use_tip_graft or use_gpu_tip31
        gpu_tip = None
        if use_gpu_tip31:
            # Preserve the host gate before verification, including the hard
            # rotary limit and the last short block of the verifier cache.
            last_pos = min(MAX_POSITION - PATH, index(max_seq_len) - BLOCK - 1)
            settings = _TipPolicy(index(tip_min_match), index(tip_min_match_low_gap), float(tip_high_gap),
                                  index(tip_protect_slots), float(tip_full_gap), bool(tip_root_fallback),
                                  float(tip_root_gap)).validate(budget)
            gpu_tip = (*_tip_limits(tip_min_depth, tip_max_len, tip_gap_thresh), last_pos, settings)
        if mask_dtype is None:
            mask_dtype = torch.uint16 if budget <= BLOCK else INT
        if mask_dtype != INT and (mask_dtype != torch.uint16 or budget > BLOCK):
            raise ValueError("Expected int32 masks, or uint16 at widths up to 16")
        if use_tip_graft and (budget < 20 or mask_dtype != INT):
            raise ValueError("Tip grafting requires budget >= 20 and int32 masks")
        if long_ctx_budget is not None and not 1 <= index(long_ctx_budget) < budget:
            raise ValueError("Expected a smaller positive long context budget")
        cap = _graft_limit(max_graft, default=self.max_graft)
        key = (policy, mask_dtype, cap if budget >= 20 else 0, use_tip_graft, long_ctx_budget,
               tuple(selector.items()), gpu_tip)
        if use_gpu_tip31:
            self.buf.enable_gpu_history()
        if use_tip_graft:
            # Restore the correct packet even on a cache hit after another
            # decoder has been constructed with the same draft engine.
            self.buf.enable_tip(tip_min_depth, tip_max_candidates)
        if key == self._graph_key and self.graph is not None:
            return self.graph
        budgets = (budget,) if long_ctx_budget is None else (budget, long_ctx_budget)
        sizes = (BLOCK, PATH) if use_tip_graft else (BLOCK,)
        graphs, launches = {}, {}
        with torch.cuda.device(self.device):
            if key[2]:
                self.buf.enable_graft()
            current = torch.cuda.current_stream(self.device)
            if self._stream is None:
                self._stream = torch.cuda.Stream(device=self.device)
            stream, b = self._stream, self.buf
            masks = b.masks_i32 if mask_dtype == INT else b.masks_u16
            stream.wait_stream(current)
            try:
                with torch.cuda.stream(stream):
                    for active in budgets:
                        b.reset_tree()
                        outputs = (b.tokens[:active], masks[:active], b.depths[:active])
                        args = ((active, *policy[1:]), mask_dtype, cap if active >= 20 else 0,
                                use_tip_graft and active >= 20)
                        options = dict(selector, gpu_tip=gpu_tip) if gpu_tip and active >= 20 else selector
                        launches[active] = args, options
                        for rows in sizes:
                            for _ in range(2):
                                self._launch(*args, inject_rows=rows, **options)
                            stream.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=stream):
                                self._launch(*args, inject_rows=rows, **options)
                            graphs[active, rows] = graph, outputs
            finally:
                current.wait_stream(stream)
        self.policy, self._graph_key, self._graphs = policy, key, graphs
        self._launches = launches
        self._active_budget, self._use_tip_graft = budget, use_tip_graft
        self._use_gpu_tip31 = use_gpu_tip31
        # Direct callers with no host count must be safe for the longest path.
        self.graph, self._outputs = graphs[budget, sizes[-1]]
        return self.graph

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
    def inject_and_draft(self, *, budget=None, pending_count=None):
        """Replay one graph, selecting injection size from the previous commit."""
        if self.graph is None:
            self.capture_graph(NODES if self.use_gpu_tip31 else BLOCK)
        self._active_budget = self.policy[0] if budget is None else budget
        if budget is None and pending_count is None:
            graph, outputs = self.graph, self._outputs
        else:
            wide = self._use_tip_graft if pending_count is None else pending_count > BLOCK
            graph, outputs = self._graphs[self._active_budget, PATH if wide else BLOCK]
        graph.replay()
        return outputs

    @torch.inference_mode()
    def apply_tip_graft(self, d15_node, tip_len):
        """Apply the staged reply to a depth 12..15 leaf. Keep the legacy argument name."""
        if tip_len <= 0:
            return
        b, budget = self.buf, self._active_budget
        if (not self._use_tip_graft or self._use_gpu_tip31 or budget < 20
                or not MIN_TIP_DEPTH <= d15_node < budget):
            raise ValueError("Expected an active tip graph and a deep leaf")
        cuda.apply_tip_graft(b.tokens, b.masks_i32, b.depths, b.parents, b.tip_tokens,
                             b.tip_len_gpu, d15_node, budget)

    @torch.inference_mode()
    def match_and_gather_taps(self, preds, taps, budget=None, *, max_emit=None, stop=None):
        """Advance context and keep the *old* start for the next graph's KV scatter."""
        b = self.buf
        if budget is None:
            budget = self._active_budget
        if max_emit is None:
            max_emit = PATH if self._use_tip_graft and budget >= 20 else BLOCK
        history = (b.hist_tokens, b.hist_len) if self._use_gpu_tip31 else ()
        if stop is not None:
            history = (*history, stop) if history else (None, None, stop)
        cuda.match_and_gather_taps(preds, b.tokens, b.parents, taps, b.taps, b.slots,
                                   b.emitted, b.count, b.anchor, b.start, b.context, budget, max_emit,
                                   *history)
        return b.packet



class DFlash2SpeculativeDecoder:
    """Single-request decoder. Supply a target or reuse a compatible verifier.

    Graph preparation is excluded from the timings. The prefill seed is the first
    generated token. Decode throughput and mean emission count subsequent tokens,
    including a correction or bonus, and exclude any suffix after EOS.

    At budget >= 20, use_ngram_graft=True enables up to six continuation
    tokens by default. An explicit max_graft in 0..8 overrides that length.
    use_tip_graft=True can extend up to depth 31. The default checks the
    first depth-15 tip. Set tip_min_depth=12 and tip_max_candidates=2 to
    try the two deepest leaves in order. The gap gate applies to both.
    use_gpu_tip31=True enables the same tip policy inside the draft graph,
    using the last 16384 tokens including the anchor. It takes precedence over use_tip_graft.
    Up to four leaves are tried in depth then slot order. Below tip_high_gap
    the longer of the two minimum match lengths applies. Below tip_full_gap
    tip_protect_slots reserves a prefix (capped at active budget minus two).
    tip_root_fallback permits a 4..6-gram root lookup below tip_root_gap
    when all eligible deep tips miss. These refinements are opt-in.
    use_mega_graph captures the full GPU cycle. Host tip queries and
    capacity tails retain the separate draft and verifier replays.
    The optional root n-gram graft still uses its full-history host index.
    A positive tau_high_conf interpolates from tau at gap_lo to tau_high_conf
    at gap_hi using the mean draft top-two logit gap. With gap_hi <= gap_lo
    the transition is a step at gap_hi. None or a nonpositive value disables it.
    The optional long context policy takes effect at the start of a verification cycle.
    A hot vocabulary affects only the draft head. The target always supplies
    the full-vocabulary predictions used for acceptance and correction.
    """

    def __init__(self, target_engine, draft_dir=DRAFT_DIR, *, max_seq_len=262144,
                 budget=16, tau=2.0, max_branch=8, linear_only=False,
                 spec_engine=None, draft_engine=None, use_ngram_graft=None, max_graft=None,
                 hot_vocab_ids: torch.Tensor | None = None, use_tip_graft: bool = False,
                 tip_max_len: int = 16, tip_gap_thresh: float = 5.0,
                 long_ctx_threshold: int | None = None, long_ctx_budget: int = 16,
                 tau_high_conf: float | None = None, gap_lo: float = 2.5, gap_hi: float = 5.0,
                 tip_min_depth: int = 15, tip_max_candidates: int = 1,
                 use_gpu_tip31: bool = False, use_mega_graph: bool = True,
                 tip_min_match: int = 3, tip_min_match_low_gap: int = 3,
                 tip_high_gap: float = 5.0, tip_protect_slots: int = 0,
                 tip_full_gap: float = 8.5, tip_root_fallback: bool = False,
                 tip_root_gap: float = 4.5):
        self.policy = _policy(budget, tau, max_branch, linear_only)
        self.use_mega_graph = bool(use_mega_graph)
        self._mega_graphs, self._mega_key = {}, None
        self._tip_policy = _TipPolicy(index(tip_min_match), index(tip_min_match_low_gap),
                                      float(tip_high_gap), index(tip_protect_slots),
                                      float(tip_full_gap), bool(tip_root_fallback),
                                      float(tip_root_gap)).validate(budget)
        self.tip_min_depth, self.tip_max_candidates = index(tip_min_depth), index(tip_max_candidates)
        self._selector_options = _selector_options(tau_high_conf, gap_lo, gap_hi,
                                                   self.tip_min_depth, self.tip_max_candidates)
        self.use_gpu_tip31 = bool(use_gpu_tip31)
        self.use_tip_graft = bool(use_tip_graft or self.use_gpu_tip31)
        self._host_tip = self.use_tip_graft and not self.use_gpu_tip31
        self.tip_max_len, self.tip_gap_thresh = _tip_limits(self.tip_min_depth, tip_max_len, tip_gap_thresh)
        if self.use_tip_graft and budget < 20:
            raise ValueError("Tip grafting requires budget >= 20 and int32 masks")
        self.long_ctx_threshold = None if long_ctx_threshold is None else index(long_ctx_threshold)
        self.long_ctx_budget = index(long_ctx_budget)
        if (not 1 <= self.long_ctx_budget <= NODES or
                (self.long_ctx_threshold is not None and self.long_ctx_threshold < 0)):
            raise ValueError("Expected long_ctx_budget in 1..32 and a nonnegative long_ctx_threshold")
        self.long_verify_m = None
        if self.long_ctx_threshold is not None and self.long_ctx_budget < budget:
            self.long_verify_m = next(m for m in NATIVE_M if m >= self.long_ctx_budget)
        limit = _graft_limit(max_graft, use_ngram_graft, getattr(draft_engine, "max_graft", 0))
        self.max_graft = limit if budget >= 20 else 0
        self._had_suffix = True
        if spec_engine is None:
            from fast_muse_262k import MuseGlimmer262KSpecEngine
            width = next(m for m in NATIVE_M if m >= budget)
            supported = tuple(sorted({1, width, self.long_verify_m or 1}))
            spec_engine = MuseGlimmer262KSpecEngine(
                target_engine, max_seq_len=max_seq_len, taps=TAPS,
                save_logits=False, supported_m=supported)
        if (spec_engine.engine is not target_engine or spec_engine.taps != TAPS or
                spec_engine.save_logits or 1 not in spec_engine.supported_m):
            raise ValueError("Verifier must share the target, capture DFlash-2 taps and disable logits")
        self.spec_engine = spec_engine
        self.device = spec_engine.device
        # Choose an already-supported native row count. Padding after the active
        # prefix is self-only, and match never considers these rows.
        widths = [m for m in spec_engine.supported_m if m >= budget and m in NATIVE_M]
        if not widths:
            raise ValueError("No supported verifier width covers the tree budget")
        self.verify_m = min(widths)
        if self.long_verify_m is not None and self.long_verify_m not in spec_engine.supported_m:
            raise ValueError(f"Verifier must support long context width M={self.long_verify_m}")
        self._capture_widths = tuple(sorted({1, self.verify_m, self.long_verify_m or 1}))
        self.mask_dtype = spec_engine._mask.dtype
        if self.mask_dtype != INT and (self.mask_dtype != torch.uint16 or self.verify_m > BLOCK):
            raise ValueError("Verifier needs int32 masks above 16 rows, or uint16/int32 up to 16")
        if draft_engine is None:
            draft_engine = DFlash2Engine(target_engine, draft_dir, hot_vocab_ids=hot_vocab_ids,
                                         max_graft=self.max_graft, use_gpu_tip31=self.use_gpu_tip31)
        elif hot_vocab_ids is not None and (draft_engine.hot_vocab_ids is None or
                not torch.equal(draft_engine.hot_vocab_ids, hot_vocab_ids.to(self.device))):
            raise ValueError("Supplied drafter must already use the requested hot vocabulary")
        if draft_engine.target is not target_engine:
            raise ValueError("The drafter and verifier must share the same target instance")
        self.draft_engine = draft_engine
        b = draft_engine.buf
        masks = b.masks_i32 if self.mask_dtype == INT else b.masks_u16
        self._verify_inputs = (b.tokens[:self.verify_m], masks[:self.verify_m], b.depths[:self.verify_m])
        self._long_inputs = (None if self.long_verify_m is None else
                             tuple(t[:self.long_verify_m] for t in self._verify_inputs))
        self._root_inputs = (b.anchor, masks[:1], b.depths[:1])
        pin = b.packet.is_cuda
        self._host = torch.empty_like(b.packet, device="cpu", pin_memory=pin)
        self._stop = b.context.new_empty(3 + (VOCAB + 31) // 32)
        self._stop_key = None
        self._emitted, self._slots, self._count = (t.numpy() for t in _packet_views(self._host))
        if self.max_graft:
            b.enable_graft()
            self._graft_host = torch.zeros_like(b.graft_packet, device="cpu", pin_memory=pin)
            self._graft_ids = self._graft_host[:-1].view(LONG).numpy()
            self._graft_len = self._graft_host[-1:].numpy()
        if self.use_tip_graft:
            b.enable_tip(self.tip_min_depth, self.tip_max_candidates)
        if self.use_gpu_tip31:
            b.enable_gpu_history()
            self._tip_hit = self._host.view(INT)[-1:].numpy()
        elif self._host_tip:
            count = self.tip_max_candidates
            self._tip_host = torch.empty_like(b.tip_query, device="cpu", pin_memory=pin)
            words = self._tip_host.view(INT)
            ids, meta = words[:2 * BLOCK * count], words[2 * BLOCK * count:]
            # The suffix index already contains the anchor at depth zero.
            self._tip_spines = ids.view(LONG).view(count, BLOCK).numpy()[:, 1:]
            self._tip_spine = self._tip_spines[0]
            self._tip_node = meta[:-1:2].numpy()
            self._tip_depth = None if len(meta) == 2 else meta[1:-1:2].numpy()
            self._tip_gap = meta[-1:].view(torch.float32).numpy()
            self._tip_reply = torch.zeros_like(b.tip_reply, device="cpu", pin_memory=pin)
            self._tip_words = self._tip_reply.numpy()

    @torch.inference_mode()
    def capture_graphs(self):
        self.spec_engine.capture_graphs(self._capture_widths)
        options = dict(mask_dtype=self.mask_dtype, max_graft=self.max_graft, **self._selector_options)
        if self.use_gpu_tip31:
            options.update(use_gpu_tip31=True, tip_max_len=self.tip_max_len,
                           tip_gap_thresh=self.tip_gap_thresh, max_seq_len=self.spec_engine.max_seq_len,
                           **self._tip_policy._asdict())
        elif self._host_tip:
            options["use_tip_graft"] = True
        if not self.use_gpu_tip31 and getattr(self.draft_engine, "use_gpu_tip31", False):
            options["use_gpu_tip31"] = False
        if self._long_inputs is not None:
            options["long_ctx_budget"] = self.long_ctx_budget
        self.draft_engine.capture_graph(*self.policy, **options)
        spec, draft = self.spec_engine, self.draft_engine
        # Keep standalone graphs for the server, short capacity tails and
        # adapters that only implement the public verify/commit methods.
        if (self.use_mega_graph and not self._host_tip and hasattr(draft, "_launches")
                and hasattr(spec, "_launch")):
            self._capture_mega_graphs()

    def _capture_mega_graphs(self):
        from fast_muse_262k import muse_262k_cuda as verifier_cuda

        spec, draft = self.spec_engine, self.draft_engine
        # Verifier graph replacement also invalidates captured native dispatch
        # (e.g. a change in the selected IMMA warp count).
        key = draft.graph, tuple(spec.graphs[m] for m in self._capture_widths)
        if key == self._mega_key:
            return
        graphs = {}
        with torch.cuda.device(self.device):
            stream = draft._stream
            current = torch.cuda.current_stream(self.device)
            stream.wait_stream(current)
            try:
                # The component graphs already warmed both launchers. Never
                # warm up a real commit against a live or unseeded KV cache.
                for budget, rows in draft._graphs:
                    graph = torch.cuda.CUDAGraph()
                    # Ordinary captured events establish only graph-internal
                    # dependencies. This node must be visible to the CPU.
                    done = torch.cuda.Event(external=True)
                    with torch.cuda.graph(graph, stream=stream):
                        self._launch_mega(budget, rows, verifier_cuda.kv_commit_262k_gpu_b1)
                        done.record(stream)
                    graphs[budget, rows] = graph, done
            finally:
                current.wait_stream(stream)
        self._mega_graphs, self._mega_key = graphs, key

    def _pad_tree(self, inputs, budget):
        # A budget switch can leave branches in now-isolated padding.
        b = self.draft_engine.buf
        padding = slice(budget, len(inputs[0]))
        b.tokens[padding].zero_()
        b.depths[padding].zero_()
        b.parents[padding].fill_(-1)
        inputs[1][padding].copy_(b._padding_masks[padding])

    def _launch_mega(self, budget, rows, commit):
        spec, draft = self.spec_engine, self.draft_engine
        b = draft.buf
        args, options = draft._launches[budget]
        draft._launch(*args, inject_rows=rows, **options)
        inputs = self._verify_inputs if budget == self.policy[0] else self._long_inputs
        m = len(inputs[0])
        if budget < m:
            self._pad_tree(inputs, budget)
        for src, dst in zip(inputs, (spec._tokens, spec._mask, spec._depth)):
            dst[:m].copy_(src, non_blocking=True)
        spec._launch(m)
        max_emit = PATH if self.use_gpu_tip31 and budget >= 20 else BLOCK
        draft.match_and_gather_taps(spec._ids[:m], spec._hidden[:m], budget,
                                    max_emit=max_emit, stop=self._stop)
        # The device count equals b.count on a full path. On a clipped path
        # it protects older SWA rows that a position rewind cannot restore.
        commit(spec.ring, spec.packed, spec.pos_buf, b.slots[:m], self._stop[:1], True,
               capacity=spec.max_seq_len)
        self._host.copy_(b.packet, non_blocking=True)

    def _prepare_stop(self, end, eos):
        # end is absolute, so the packet stays constant across replays.
        # Short lists upload only the header and IDs. For a large custom
        # set, bound device lookup to a single word without recapturing.
        key = end, frozenset(eos)
        if key != self._stop_key:
            ids = [x for x in key[1] if 0 <= x < VOCAB]
            if len(ids) <= PATH:
                host = torch.tensor([0, end, len(ids), *ids], device="cpu", dtype=INT,
                                    pin_memory=self._stop.is_cuda)
            else:
                host = torch.zeros_like(self._stop, device="cpu", pin_memory=self._stop.is_cuda)
                host[1], host[2] = end, -1
                words = host[3:].numpy().view("uint32")
                for token in ids:
                    words[token >> 5] |= 1 << (token & 31)
            self._stop[:len(host)].copy_(host, non_blocking=True)
            self._stop_key = key
        return self._stop

    def _stage_graft(self, suffix):
        # One pinned 68-byte transfer. The synchronous packet readback at the
        # end of the previous cycle guarantees the host buffer can be reused.
        if suffix:
            self._graft_ids[:len(suffix)] = suffix
        self._graft_len[0] = len(suffix)
        self.draft_engine.buf.graft_packet.copy_(self._graft_host, non_blocking=True)

    def _try_tip(self, matcher, budget, stats=None):
        draft = self.draft_engine
        self._tip_host.copy_(draft.buf.tip_query)
        if not float(self._tip_gap[0]) >= self.tip_gap_thresh:
            return False
        for i in range(self.tip_max_candidates):
            node = int(self._tip_node[i])
            depth = STEPS if self._tip_depth is None else int(self._tip_depth[i])
            if not (self.tip_min_depth <= depth <= STEPS and depth <= node < budget - 1):
                continue
            limit = min(self.tip_max_len, PATH - 1 - depth, budget - 1 - node)
            suffix = matcher.match_after(self._tip_spines[i, :depth].tolist(),
                                         max_len=limit, min_n=3, max_n=6)
            if not suffix:
                continue
            self._tip_words[:len(suffix)] = suffix
            self._tip_words[-1] = len(suffix)
            draft.buf.tip_reply.copy_(self._tip_reply, non_blocking=True)
            draft.apply_tip_graft(node, len(suffix))
            if stats is not None:
                key = "tip_hits_secondary" if i else "tip_hits_primary"
                stats[key] = stats.get(key, 0) + 1
            return True
        return False

    def step_cycle(self, pos, budget, pending, remaining, eos, *, matcher=None, stats=None):
        """Return one owned list of committed successors, clipped at the first stop.

        Call after capture, prefill and seeding the anchor (and GPU history).
        Use the current verifier position, zero pending on cycle one, then
        len(emitted) pending. The calling stream and request must be exclusive.
        """
        spec, draft = self.spec_engine, self.draft_engine
        capacity = min(spec.max_seq_len, MAX_POSITION)
        if remaining <= 0 or pos >= capacity:
            return []
        if pos != spec.position or not 0 <= pending <= PATH:
            raise ValueError("Expected the current verifier position and 0..32 pending rows")
        if budget == self.policy[0]:
            inputs = self._verify_inputs
        elif self._long_inputs is not None and budget == self.long_ctx_budget:
            inputs = self._long_inputs
        else:
            raise ValueError("Budget was not captured for this decoder")
        b = draft.buf
        rows = PATH if pending > BLOCK else BLOCK
        # The native verifier checks the entire padded width against the
        # rotary limit. Confirmed KV capacity excludes its private staging.
        root_only = pos + max(BLOCK, len(inputs[0])) > MAX_POSITION
        wide = self.use_gpu_tip31 and budget >= 20
        max_emit = PATH if wide else BLOCK
        mega = (self._mega_graphs.get((budget, rows)) if self.use_mega_graph
                and not root_only and pos + budget <= capacity else None)
        stop = None
        if mega or (self.use_gpu_tip31 and isinstance(draft, DFlash2Engine)):
            stop = self._prepare_stop(min(pos + remaining, capacity), eos)
        if not root_only and matcher is not None and self.max_graft and budget >= 20:
            suffix = matcher.match()
            # Clear the previous request's suffix on the first miss.
            if suffix or not pending or self._had_suffix:
                self._stage_graft(suffix)
            self._had_suffix = bool(suffix)
        if mega:
            draft._active_budget = budget
            graph, done = mega
            graph.replay()
            done.synchronize()
        else:
            if root_only:
                preds, taps = spec.verify_step(*self._root_inputs)
                max_emit = 1
                packet = (draft.match_and_gather_taps(preds, taps, 1, stop=stop) if stop is not None
                          else draft.match_and_gather_taps(preds, taps, 1))
            else:
                if self.use_tip_graft or self._long_inputs is not None:
                    draft.inject_and_draft(budget=budget, pending_count=pending)
                else:
                    draft.inject_and_draft()
                if budget < len(inputs[0]):
                    self._pad_tree(inputs, budget)
                if (self._host_tip and budget >= 20 and matcher is not None
                        and pos + PATH <= MAX_POSITION and capacity - pos > BLOCK):
                    if self._try_tip(matcher, budget, stats):
                        max_emit = PATH
                preds, taps = spec.verify_step(*inputs)
                if stop is not None:
                    packet = draft.match_and_gather_taps(preds, taps, budget, max_emit=max_emit, stop=stop)
                elif self.use_tip_graft:
                    packet = draft.match_and_gather_taps(preds, taps, budget, max_emit=max_emit)
                else:
                    packet = draft.match_and_gather_taps(preds, taps, budget)
            self._host.copy_(packet)
        accepted = int(self._count[0])
        if not 1 <= accepted <= min(budget, max_emit):
            raise RuntimeError(f"Invalid accepted path length {accepted}")
        take = min(accepted, remaining, capacity - pos)
        emitted = self._emitted[:take].tolist()
        for i, token in enumerate(emitted):
            if token in eos:
                take = i + 1
                del emitted[take:]
                break
        if mega:
            # All banks and the device cursor were committed before D2H.
            spec._position = pos + take
            spec._position_dirty = False
            spec._pending, spec._pending_masks = 0, None
            if take != accepted:
                spec.pos_buf.fill_(pos + take)
        elif take == accepted and hasattr(spec, "commit_tree_gpu"):
            spec.commit_tree_gpu(b.slots, b.count, host_count=take)
        else:
            spec.commit_tree(self._slots[:take].tolist())
        if take != accepted:
            b.count.fill_(take)
            b.context.fill_(pos + take)
            b.anchor.fill_(emitted[-1])
        if stats is not None:
            stats["over16_cycles"] = stats.get("over16_cycles", 0) + (accepted > BLOCK)
            stats["max_accepted"] = max(stats.get("max_accepted", 0), accepted)
            if wide and max_emit == PATH:
                hit = int(self._tip_hit[0])
                if hit:
                    key = ("tip_root_hits" if hit == -1 else
                           "tip_hits_primary" if hit == 1 else "tip_hits_secondary")
                    stats[key] = stats.get(key, 0) + 1
        if matcher is not None:
            matcher.extend(emitted)
        return emitted

    def _decode(self, first, max_new, eos, matcher=None, stats=None):
        spec = self.spec_engine
        capacity = min(spec.max_seq_len, MAX_POSITION)
        pending = cycles = 0
        budget = self.policy[0]
        if stats is not None:
            stats.update(tip_hits_primary=0, tip_hits_secondary=0, tip_root_hits=0,
                         over16_cycles=0, max_accepted=0)
        out = [first]
        self.draft_engine.buf.anchor.fill_(first)
        if matcher is not None:
            matcher.extend(out)
        while len(out) < max_new and out[-1] not in eos and spec.position < capacity:
            pos = spec.position
            if self._long_inputs is not None and pos >= self.long_ctx_threshold:
                budget = self.long_ctx_budget
                if budget < 20:
                    matcher = None
            emitted = self.step_cycle(pos, budget, pending, max_new - len(out), eos,
                                      matcher=matcher, stats=stats)
            out.extend(emitted)
            pending = len(emitted)
            cycles += 1
        reason = "eos" if out[-1] in eos else ("length" if len(out) == max_new else "capacity")
        return out, cycles, reason

    @torch.inference_mode()
    def generate(self, prompt_ids, max_new_tokens=256, eos_ids=(200001,), chunk_size=1024,
                 *, temperature=0.0, top_p=1.0, top_k=0, seed=None):
        """Return IDs including the prefill token and EOS. The default is greedy.

        Positive temperatures enable sampling in the verifier, including prefill.
        Acceptance stats precede terminal clipping.
        tip_hits_primary and tip_hits_secondary count staged continuations,
        regardless of how many of their tokens the target subsequently accepts.
        """
        limit, chunk_size = index(max_new_tokens), index(chunk_size)
        if limit < 0 or not 1 <= chunk_size <= 1024:
            raise ValueError("Expected max_new_tokens >= 0 and chunk_size in 1..1024")
        if type(temperature) not in (int, float) or not 0 <= temperature <= sys.float_info.max:
            raise ValueError("temperature must be finite and nonnegative")
        if type(top_p) not in (int, float) or not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(top_k) is not int or not 0 <= top_k <= 256:
            raise ValueError("top_k must be an integer in 0..256")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer or None")
        temperature, top_p = float(temperature), float(top_p)
        set_sampling = getattr(self.spec_engine, "set_sampling", None)
        if temperature > 0 and set_sampling is None:
            raise NotImplementedError("Stochastic decoding requires a verifier with set_sampling")
        stats = dict(temperature=temperature, top_p=top_p, top_k=top_k)
        eos = frozenset(map(index, eos_ids))
        if limit == 0:
            return [], dict(**stats, prefill_ms=0., decode_ms=0., tok_per_s=0., mean_emitted=0., cycles=0,
                            peak_vram_gib=torch.cuda.memory_allocated(self.device) / GIB,
                            generated_tokens=0, decode_tokens=0, finish_reason="length",
                            over16_cycles=0, max_accepted=0, tip_hits_primary=0, tip_hits_secondary=0,
                            tip_root_hits=0)
        with torch.cuda.device(self.device):
            self.capture_graphs()
            stream = torch.cuda.current_stream(self.device)
            stream.synchronize()
            torch.cuda.reset_peak_memory_stats(self.device)
            before = time.perf_counter()
            matcher = (FastSuffixMatcher(prompt_ids, self.max_graft)
                       if self.max_graft or self._host_tip else None)
            # Reset greedy calls too, since the captured verifier is shared across requests.
            if set_sampling is not None:
                set_sampling(temperature=temperature, top_p=top_p, top_k=top_k, seed=seed)
            first, tail, start = self.spec_engine.prefill_with_taps(
                prompt_ids, tail_len=WINDOW, chunk_size=chunk_size)
            self.draft_engine.inject_prefill_taps(tail, start)
            first = index(first)
            if self.use_gpu_tip31:
                self.draft_engine.seed_gpu_history(prompt_ids, first)
            if (limit > 1 and first not in eos and (self._mega_graphs or
                    (self.use_gpu_tip31 and isinstance(self.draft_engine, DFlash2Engine)))):
                end = min(self.spec_engine.position + limit - 1, self.spec_engine.max_seq_len, MAX_POSITION)
                self._prepare_stop(end, eos)
            del tail
            stream.synchronize()
            middle = time.perf_counter()
            out, cycles, reason = self._decode(first, limit, eos, matcher, stats)
            stream.synchronize()
            after = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(self.device)
        decoded = len(out) - 1
        stats.update(prefill_ms=(middle - before) * 1000., decode_ms=(after - middle) * 1000.,
                     tok_per_s=decoded / (after - middle) if after > middle else 0.,
                     mean_emitted=decoded / cycles if cycles else 0., cycles=cycles,
                     peak_vram_gib=peak / GIB, generated_tokens=len(out), decode_tokens=decoded,
                     finish_reason=reason)
        return out, stats

