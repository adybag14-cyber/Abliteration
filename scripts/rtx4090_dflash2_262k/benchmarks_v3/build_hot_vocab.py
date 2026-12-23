"""Build and audit two CPU Muse token shortlists. Run from any directory."""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True

import json
import keyword
from collections import Counter, defaultdict
from pathlib import Path

import torch

if __package__:
    from . import datasets as ds
else:
    import datasets as ds

SIZES = {"32k": 32768, "65k": 65536}
REPORT = ds.DATA / "hot_vocab_coverage.json"
# Independent syntax samples. No evaluation prompts, answers or rubrics in the ranking.
CODE = """
#include <algorithm>
#include <vector>
template <typename T> std::vector<T> filter(const std::vector<T>& values);
__global__ void scale(float *out, const float *in, int size) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < size; k += blockDim.x * gridDim.x)
        out[k] = in[k] * 0.5f;
}
export async function request<T>(url: string): Promise<T> {
    const res = await fetch(url);
    if (!res.ok) throw new Error(res.statusText);
    return res.json();
}
def encode(data: dict[str, int]) -> list[str]:
    return [f"{key}={value}" for key, value in sorted(data.items())]
if __name__ == "__main__":
    import argparse, json, pathlib, sys
    print(json.dumps([True, None, False]))
SELECT category, COUNT(*) AS count FROM products WHERE stock > 0 GROUP BY category ORDER BY count DESC;
#!/bin/bash
set -euo pipefail
for arg in "$@"; do printf '%s' "$arg"; done
""" + " ".join(keyword.kwlist + keyword.softkwlist)
AGENT = """
<|start|>assistant to=self<|message|>Check the selected control and active window first.
<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>
<atem:function_calls><atem:invoke name="computer"><atem:parameter name="action">click</atem:parameter>
{"tool": "terminal", "arguments": {"cwd": "/workspace", "cmd": "ls -al"}}
desktop accessibility tree: role, name, state, bounds, focused, selected, keyboard, mouse, button, menu
import pyautogui
pyautogui.moveTo(750, 400)
pyautogui.click(350, 120)
pyautogui.rightClick(215, 210)
pyautogui.hotkey('ctrl', 'l')
pyautogui.write('file:///home/user/Documents/report.txt')
pyautogui.press('enter')
bash("pwd")
"""


def training_frequencies():
    counts = defaultdict(Counter)
    with ds.LIBERATION.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            ids = row["input_ids"]
            if not 0 < row["assistant_start"] < len(ids) or not 0 <= min(ids) <= max(ids) < ds.VOCAB:
                raise ValueError("Invalid pretokenized liberation record")
            counts[row["source"]].update(ids)
    if not counts:
        raise ValueError("Empty calibration corpus")
    return counts


def rank_tokens(tok, groups):
    """Blend BPE rank with source-balanced observed frequencies. Ties favor lower IDs."""
    required = set(range(ds.SPECIAL_START, ds.VOCAB))
    if set(tok.backend.get_added_tokens_decoder()) != required:
        raise ValueError("Expected exactly the 2,048 Muse control and reserved IDs")
    # Reserve a common core. The prior gives earlier merges precedence over
    # rare corpus singletons. Equal mass per source limits long-document bias.
    required.update(range(16384))
    required.update(tok.encode(CODE + AGENT))
    parts = list(groups.values())
    scores = Counter()
    for counts in parts:
        total = counts.total()
        for token, count in counts.items():
            scores[token] += (10**9 * count) // (total * len(parts))
    for i in range(ds.SPECIAL_START):
        scores[i] += 10**9 // (i + 128)
    if len(required) > min(SIZES.values()):
        raise ValueError("Mandatory IDs exceed the smallest budget")
    ranked = sorted((i for i in range(ds.SPECIAL_START) if i not in required),
                    key=lambda i: (-scores[i], i))
    return sorted(required) + ranked


def coverage_counters(tok, groups):
    # Keep the public audit independent of gated, optional suites.
    public = ds.manifest()
    counts = {public[name]["file"]: Counter(
        i for case in ds.cases(suite) for i in case.encode(tok))
        for suite, name in ds.SUITES.items() if name in public}
    counts[ds.LIBERATION.name] = sum(groups.values(), Counter())
    counts["special_ids"] = Counter(range(ds.SPECIAL_START, ds.VOCAB))
    return counts


def measure(allowed, freq):
    total = freq.total()
    hits = sum(n for i, n in freq.items() if i in allowed)
    return dict(hits=hits, total=total, misses=total - hits, percent=100 * hits / total,
                distinct=len(freq), distinct_hits=len(allowed.intersection(freq)))


def validate(table, size):
    if table.dtype != torch.int64 or table.device.type != "cpu" or tuple(table.shape) != (size,):
        raise ValueError("Expected 1-D CPU int64 hot IDs of the requested size")
    ids = table.tolist()
    if (ids[0] < 0 or ids[-1] >= ds.VOCAB or ids != sorted(set(ids))
            or ids[-2048:] != list(range(ds.SPECIAL_START, ds.VOCAB))):
        raise ValueError("Invalid order, range, uniqueness or special IDs")
    return set(ids)


def load_table(label):
    table = torch.load(ds.HERE / f"hot_vocab_{label}.pt", weights_only=True, map_location="cpu")
    validate(table, SIZES[label])
    return table


def main():
    if torch.cuda.is_initialized():
        raise RuntimeError("Run this builder in a fresh CPU process")
    tok = ds.MuseTokenizer()
    groups = training_frequencies()
    ranked = rank_tokens(tok, groups)
    observations = coverage_counters(tok, groups)
    report = dict(
        method="Fixed total budgets. All 2048 special IDs, first 16384 BPE merges, code and tool anchors. "
               "Remaining slots by BPE rank prior plus source-balanced liberation frequencies.",
        coverage="Token occurrences in full chat prefixes, including choices, excluding keys, rubrics and tests. "
                 "Liberation uses complete original input_ids and is in-sample.",
        calibration_tokens={name: group.total() for name, group in groups.items()},
        sha256={p.name: ds.sha256(p) for p in (
            ds.MODEL / "tokenizer.json", ds.MODEL / "tokenizer_config.json", ds.MODEL / "chat_template.jinja",
            ds.LIBERATION, ds.DATA / "manifest.json", Path(__file__), ds.HERE / "datasets.py")},
        tables={})
    for label, size in SIZES.items():
        path = ds.HERE / f"hot_vocab_{label}.pt"
        table = torch.tensor(sorted(ranked[:size]), device="cpu", dtype=torch.int64)
        validate(table, size)
        # File objects give a stable internal archive name regardless of output path.
        tmp = path.with_suffix(".pt.tmp")
        with tmp.open("wb") as stream:
            torch.save(table, stream)
        tmp.replace(path)
        ids = set(load_table(label).tolist())
        scores = {name: measure(ids, freq) for name, freq in observations.items()}
        report["tables"][label] = dict(file=path.name, size=size, sha256=ds.sha256(path),
                                       bpe_prefix_retained=len(ids.intersection(range(size))), coverage=scores)
        for name, stat in scores.items():
            print(f"{label:>3} {name:28} {stat['hits']:6}/{stat['total']:<6} {stat['percent']:.6f}%")
    REPORT.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA unexpectedly initialized")
    print("CUDA initialized: False")


if __name__ == "__main__":
    main()
