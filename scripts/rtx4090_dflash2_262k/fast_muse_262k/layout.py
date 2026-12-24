"""Tensor sizes and candidate algebra, independent of CUDA and the DLL."""
from operator import index
from typing import Iterable

import torch

DIM, FFN, VOCAB, WINDOW = 6656, 19968, 202048, 2048
TAPS = (17, 34, 51)
DFLASH2_TAPS = (0, 12, 24, 36, 48)
LAYERS = 52
STAGE = 32
SPLITS, PART = 32, 132  # Global has the largest attention workspace.
KV_HEADS = 2  # checkpoint num_key_value_heads, 16 query heads per KV head
MAX_POSITION = 1048576
NATIVE_M = (1, 2, 4, 6, 8, 12, 16, 24, 32)
SUPPORTED_M = tuple(range(1, STAGE + 1))
GIB = 1 << 30


def native_rows(m):
    if m not in SUPPORTED_M:
        raise ValueError(f"Expected M in 1..{STAGE}")
    return next(n for n in NATIVE_M if m <= n)


def cache_layout(max_seq_len, bf16_window: int = 0):
    """Pure Q4 keeps the original packed proposals after the confirmed rows."""
    n, window = index(max_seq_len), index(bf16_window)
    if not 1 <= n <= MAX_POSITION:
        raise ValueError("Capacity outside the model position range")
    if window < 0 or window % 32:
        raise ValueError("bf16_window must be a nonnegative multiple of 32")
    window = min(window, n)
    pitch = n + STAGE if window == 0 else max(1, n - window)  # dummy if entirely BF16
    ring = (39, KV_HEADS, WINDOW + STAGE, 128), torch.bfloat16
    prefix = (13, KV_HEADS, window + STAGE, 128), torch.bfloat16
    codes = (13, KV_HEADS, pitch, 64), torch.uint8
    # Each of four gs=32 groups needs both an FP16 scale and an FP16 offset.
    meta = (13, KV_HEADS, pitch, 8), torch.float16
    return (ring, ring), (prefix, prefix, codes, meta, codes, meta)


def arena_bytes(rows, splits=SPLITS, part=PART):
    """FP32 logits and BF16 head output share storage with split-KV partials."""
    return rows * max(VOCAB * 6, 32 * splits * part * 4)


def storage(max_seq_len, rows=STAGE, num_taps=len(TAPS), bf16_window: int = 0):
    """Live tensor payload. Excludes allocator rounding, graphs, driver and transient memory."""
    from math import prod

    def count(entries):
        return sum(prod(shape) * dtype.itemsize for shape, dtype in entries)

    num_taps = index(num_taps)
    if not 1 <= num_taps <= LAYERS:
        raise ValueError(f"Expected 1..{LAYERS} taps")
    ring, bank = cache_layout(max_seq_len, bf16_window)
    ring, prefix, archive = count(ring), count(bank[:2]), count(bank[2:])
    packed = prefix + archive
    # 64 FP32 frequencies, 209 FP32 norms and 210 packed matrices with
    # 128 bytes of weights and two FP16 parameters per group of 256.
    matrix_elements = 2 * VOCAB * DIM + LAYERS * DIM * (8704 + 4096 + 3 * FFN)
    model = matrix_elements // 256 * 132 + 4 * (64 + (1 + 4 * LAYERS) * DIM)
    r = native_rows(rows)
    arena = arena_bytes(r)
    # Per row: token, mask, padding mask, depth, ID, BF16 work and quantization.
    # Only Q needs separate storage. The output gate is a view into QKVG.
    scratch = (arena + 4 + r * (8 + 3 * 4 + 8 + 2 * ((1 + num_taps) * DIM + 2 * FFN + 4096)
                                + FFN + 2 + 4 * (FFN // 256)))
    return dict(model_bytes=model, swa_bytes=ring, global_bf16_bytes=prefix, global_q4_bytes=archive,
                global_bytes=packed, kv_bytes=ring + packed,
                scratch_bytes=scratch, persistent_bytes=model + ring + packed + scratch)


def pack_q4(x):
    """Canonical low-even/high-odd diagnostic encoder, four scales then four offsets."""
    if x.size(-1) != 128:
        raise ValueError("KV head width must be 128")
    rows = x.float().unflatten(-1, (4, 32))
    lo, hi = torch.aminmax(rows, dim=-1)
    span = torch.where(hi > lo, hi - lo, hi.abs())
    sc = (span * (1.0 / 15.0)).clamp_min(2.0 ** -24).half()
    off = (lo / sc.float()).half()
    q = (rows / sc.float()[..., None] - off.float()[..., None]).round().clamp(0, 15)
    q = q.flatten(-2).byte()
    return q[..., ::2] | (q[..., 1::2] << 4), torch.cat((sc, off), dim=-1)


def unpack_q4(codes, meta, dtype=torch.bfloat16):
    sc, off = meta.float().chunk(2, dim=-1)
    q = torch.stack((codes & 15, codes >> 4), -1).reshape(*codes.shape[:-1], 4, 32)
    return ((q.float() + off[..., None]) * sc[..., None]).flatten(-2).to(dtype)


# Same pending-token contract and path validation as fast_muse_spec_decode.
def tree_layout(parents: Iterable[int]) -> tuple[list[int], list[int]]:
    """Return unsigned Python ancestor masks and depths. The root's parent is -1.

    Node order is arbitrary. A legal tree has one root and no cycles.
    """
    parents = tuple(map(index, parents))
    m = len(parents)
    if not 1 <= m <= STAGE or parents.count(-1) != 1:
        raise ValueError(f"Expected one root and 1..{STAGE} nodes")
    masks = []
    for i in range(m):
        bits = 0
        while i != -1:
            if not 0 <= i < m or bits & (1 << i):
                raise ValueError("Invalid parent or cycle")
            bits |= 1 << i
            i = parents[i]
        masks.append(bits)
    return masks, [b.bit_count() - 1 for b in masks]


def linear_layout(m: int) -> tuple[list[int], list[int]]:
    m = index(m)
    if not 1 <= m <= STAGE:
        raise ValueError(f"Expected M in 1..{STAGE}")
    return [(1 << (i + 1)) - 1 for i in range(m)], list(range(m))


def mask_tensor(masks, device=None):
    """Encode unsigned layout bits in signed int32 storage, including bit 31."""
    return torch.tensor([b if b < 1 << 31 else b - (1 << 32) for b in masks],
                        dtype=torch.int32, device=device)


def _validate_layout(masks, depths):
    m = len(masks)
    if not 1 <= m <= STAGE or len(depths) != m:
        raise ValueError("Invalid layout length")
    masks = [b + (1 << 32) if -(1 << 31) <= b < 0 else b for b in map(index, masks)]
    parents = []
    for i, bits in enumerate(masks):
        if not 0 < bits < (1 << m) or not bits & (1 << i):
            raise ValueError("Invalid self or ancestor bits")
        others = bits ^ (1 << i)
        parents.append(masks.index(others) if others else -1)
    if tree_layout(parents) != (masks, list(depths)):
        raise ValueError("Invalid ancestor masks or logical depths")
    return tuple(masks)


class NgramSpeculator:
    """Incremental longest 5/4/3-gram lookup over the prompt and all channels.

    Index only occurrences with a known successor. A proposal never changes
    history. Extend once with the prefill prediction and then with each actual
    greedy output, including the correction or bonus token.
    """

    def __init__(self, prompt_ids: Iterable[int] = (), k: int = 5):
        self.k = index(k)
        if self.k < 0:
            raise ValueError("k must be nonnegative")
        self.history: list[int] = []
        self._next: dict[tuple[int, ...], int] = {}
        self.extend(prompt_ids)

    def extend(self, tokens: Iterable[int]) -> None:
        h = self.history
        for token in tokens:
            token = index(token)
            end = len(h)
            for n in (3, 4, 5):
                if end >= n:
                    self._next[tuple(h[-n:])] = end
            h.append(token)

    def propose(self, k: int | None = None) -> list[int]:
        k = self.k if k is None else index(k)
        if k < 0:
            raise ValueError("k must be nonnegative")
        h = self.history
        for n in (5, 4, 3):
            if len(h) >= n:
                start = self._next.get(tuple(h[-n:]))
                if start is not None:
                    return h[start:start + k]
        return []


def accepted_predictions(draft: list[int], predictions: list[int]) -> list[int]:
    """One output per consumed input, ending in a correction or a bonus."""
    if len(predictions) != 1 + len(draft):
        raise ValueError("Expected one prediction per input including the seed")
    for i, token in enumerate(draft):
        if predictions[i] != token:
            return predictions[:i + 1]
    return predictions
