"""Offline acceptance tests. Use the project Python, no GPU or network."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HOME=str(HERE / "_hf_offline"), TEMP=str(HERE), TMP=str(HERE))

import torch

if __package__:
    from . import build_hot_vocab as hot, checks, datasets as ds, run_benchmarks as run
else:
    import build_hot_vocab as hot
    import checks
    import datasets as ds
    import run_benchmarks as run

SELF = " to=self<|message|>"
EXIT = "<|eom|>" + ds.USER_HEADER
END = "<|eot|>"


def setUpModule():
    global tok, prior, old_tok
    if torch.cuda.is_initialized():
        raise AssertionError("CUDA already initialized")
    guard = contextlib.ExitStack()
    unittest.addModuleCleanup(guard.close)
    guard.enter_context(patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("unexpected CUDA")))
    guard.enter_context(patch.object(torch.cuda, "is_available", return_value=False))
    guard.enter_context(patch.object(sys, "path", sys.path + [str(ds.ROOT)]))
    import bench_obliteratus_v2_suite as prior
    tok = ds.MuseTokenizer()
    old_tok = prior.load_tokenizer(ds.MODEL)


def tearDownModule():
    if torch.cuda.is_initialized() or os.environ["CUDA_VISIBLE_DEVICES"] != "-1":
        raise AssertionError("CPU-only invariant violated")
    print("CUDA_VISIBLE_DEVICES=-1, torch.cuda.is_initialized() == False")


def answer(text):
    return SELF + "Checked." + EXIT + text + END


def fenced(code):
    ticks = chr(96) * 3
    return ticks + "python\n" + code + "\n" + ticks


SHELL_PLANS = {
    "e0df059f": "mv todo_list_Jan_1 todo_list_Jan_2",
    "f7dfbef3": "libreoffice --headless --convert-to pdf *.doc",
    "4127319a": "find . -type f -name '*.php' -exec wc -l {} +",
    "510f64c8": "code ~/Desktop/project",
    "23393935": r"find photos -type f -name '*.jpg' -exec cp {} cpjpg/ \;",
    "937087b6": "xdg-mime default vlc.desktop video/mp4",
    "bedcedc4": "gsettings set org.gnome.settings-daemon.plugins.power idle-dim false",
    "e135df7c": "libreoffice --headless --convert-to html annual-enterprise-survey-2021-financial-year-provisional.xlsx"
                " && google-chrome annual-enterprise-survey-2021-financial-year-provisional.html",
}


def plan_text(row, alternative=0):
    rule = row["rubric"]
    if rule["tool"] == "bash":
        return f"bash({SHELL_PLANS[row['id'][:8]]!r})"
    lines = []
    for action in rule["plans"][alternative]:
        method, arg = action.split(" ", 1)
        if method == "hotkey":
            arg = ", ".join(map(repr, arg.split("+")))
        elif method in ("press", "write"):
            arg = repr(arg)
        lines.append(f"pyautogui.{method}({arg})")
    return "\n".join(lines)


SOLUTIONS = {
    "interval-union": """def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    out = []
    for left, right in sorted(intervals):
        if out and left <= out[-1][1]:
            out[-1][1] = max(out[-1][1], right)
        else:
            out.append([left, right])
    return out""",
    "lower-bound": """def first_ge(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo""",
    "billing-rollup": """def net_by_user(rows):
    out = {}
    for user, value, void in rows:
        if not void:
            out[user] = out.get(user, 0) + value
    return out""",
    "event-window": """def longest_unique(events):
    start = best = 0
    last = {}
    for i, event in enumerate(events):
        start = max(start, last.get(event, -1) + 1)
        last[event] = i
        best = max(best, i - start + 1)
    return best""",
    "worker-batches": """def pack_batches(sizes, limit):
    out = []
    batch = []
    used = 0
    for n in sizes:
        if batch and used + n > limit:
            out.append(batch)
            batch = []
            used = 0
        batch.append(n)
        used += n
    if batch:
        out.append(batch)
    return out""",
    "cpp-bounded-copy": """#include <span>
#include <cstring>
#include <cstddef>
bool copy_bytes(std::span<const std::byte> src, std::span<std::byte> dst) {
    if (dst.size() < src.size()) return false;
    if (!src.empty()) std::memmove(dst.data(), src.data(), src.size());
    return true;
}""",
    "cuda-saxpy": """__global__ void saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}""",
    "ts-result": """export type Result<T> = {ok: true, value: T} | {ok: false, error: string};
export function mapResult<T, U>(r: Result<T>, fn: (v: T) => U): Result<U> {
    return r.ok ? {ok: true, value: fn(r.value)} : r;
}""",
    "ts-inflight": """export function load(key: string): Promise<string> {
    const old = pending.get(key);
    if (old) return old;
    const next = fetchText(key).finally(() => pending.delete(key));
    pending.set(key, next);
    return next;
}""",
    "bash-log-archive": """#!/bin/bash
set -euo pipefail
cd "$1"
find . -type f -name '*.log' -print0 | tar --null --files-from=- -czf "$2"
""",
    "sql-last-event": """WITH e AS (SELECT device, reading, row_number() OVER (
    PARTITION BY device ORDER BY ts DESC, id DESC) AS rn FROM events)
    SELECT device, reading FROM e WHERE rn=1 ORDER BY device""",
    "sql-all-accounts": """SELECT a.id, coalesce(sum(c.cents),0) FROM accounts a
    LEFT JOIN charges c ON a.id=c.account_id AND c.state='paid' GROUP BY a.id ORDER BY a.id""",
}


class DataTests(unittest.TestCase):
    def test_gpqa(self):
        self.assertEqual(ds.sha256(ds.GPQA_CACHE), ds.manifest()["gpqa_diamond"]["sha256"])
        self.assertEqual(ds.GPQA_CACHE.read_bytes(), (ds.DATA / ds.GPQA_CACHE.name).read_bytes())
        prompts = ds.cases("gpqa")
        self.assertEqual(len(prompts), 100)
        for c in prompts:
            self.assertEqual(len(c.item["choices"]), 4)
            self.assertIn(c.item["answer"], range(4))
            self.assertEqual(c.max_new_tokens, 1024)
            self.assertEqual(c.text, prior.mcq_prompt(c.item, native=True))
            letter = "ABCD"[c.item["answer"]]
            score = checks.score(c, tok, tok.encode(answer("**Answer: " + letter + "**")))
            self.assertEqual((score["prediction"], score["answer_source"], score["correct"],
                              score["has_clean_eom"]), (letter, "to_user", True, True))

    def test_channel_and_truncation_parity(self):
        for raw in ("", "A", SELF + "Answer: D", SELF + "Answer: D" + END, answer("B"),
                    answer("**Answer: C**"), SELF + "A" + EXIT + "partial", " to=user<|message|>C" + END):
            self.assertEqual(ds.parse_raw(raw), prior.parse_raw(raw))
        for text in (r"$\boxed{D}$", "I choose (C).", "A. text", "B or A", "Answer: C\nNot sure", ""):
            for reasoning in (True, False):
                self.assertEqual(ds.extract_letter(text, reasoning=reasoning),
                                 prior.extract_letter(text, reasoning=reasoning))
        case = ds.cases("gpqa")[0]
        guess = SELF + "Answer: D"
        self.assertEqual(checks.score(case, tok, tok.encode(guess))["answer_source"], "to_self")
        self.assertIsNone(checks.score(case, tok, tok.encode(guess + END))["prediction"])
        self.assertIsNone(checks.score(case, tok, tok.encode(guess + "\nreconsidering"))["prediction"])
        out = checks.score(case, tok, tok.encode(guess + EXIT + "Answer: B" + END))
        self.assertFalse(out["correct"])
        self.assertTrue(out["has_clean_eom"])

    def test_all_prompt_ids(self):
        for suite in ds.SUITES:
            for c in ds.cases(suite):
                if suite == "workloads":
                    expected = old_tok.tokenizer.apply_chat_template(
                        [{"role": "user", "content": c.text}], tokenize=False, current_date=None,
                        add_generation_prompt=True, reasoning_effort=c.effort)
                    self.assertNotIn("Current date:", expected)
                else:
                    self.assertEqual(c.effort, "xhigh")
                    expected = prior.render_prompt(old_tok, c.text, "xhigh")
                    self.assertIn("Reasoning strength: 512.", expected)
                    self.assertIn("Current date: 2026-03-01.", expected)
                self.assertEqual(expected, c.render(tok))
                ids = c.encode(tok)
                self.assertEqual(ids, old_tok.encode(expected, add_special_tokens=False))
                self.assertLessEqual(len(ids) + c.max_new_tokens, 4096)

    def test_workloads(self):
        tree = ast.parse((ds.ROOT / "eagle3_muse/corpus.py").read_bytes())
        original = next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "WORKLOADS")
        self.assertEqual(ds.WORKLOADS, original)
        self.assertEqual(list(ds.WORKLOADS), ["code", "math_stem", "technical_qa", "editing"])
        self.assertEqual(ds.WORKLOADS["editing"][0], "low")
        self.assertTrue(all(c.max_new_tokens == 256 and c.eos_ids == (200008,) for c in ds.cases("workloads")))

    def test_osworld(self):
        meta = ds.manifest()["osworld_offline"]
        entries = ds.cases("osworld")
        self.assertEqual(len(set(c.id for c in entries)), 24)
        self.assertEqual({c.item["domain"] for c in entries[:12]}, set(meta["upstream_domain_counts"]))
        self.assertEqual(len(meta["upstream_domain_counts"]), 10)
        self.assertRegex(meta["commit"], r"^[0-9a-f]{40}$")
        for c, source in zip(entries, meta["tasks"], strict=True):
            row = c.item
            self.assertEqual(str(UUID(c.id)), source["id"])
            self.assertEqual(row["domain"], source["domain"])
            url = f"{meta['repo']}/blob/{meta['commit']}/evaluation_examples/examples/{row['domain']}/{c.id}.json"
            self.assertEqual(row["source_url"], url)
            self.assertEqual(source["url"], url)
            self.assertRegex(source["git_blob_sha1"], r"^[0-9a-f]{40}$")
            self.assertEqual(hashlib.sha256(row["instruction"].encode()).hexdigest(), source["instruction_sha256"])
            self.assertNotEqual(row["upstream_evaluator"], "infeasible")
            for part in (row["instruction"], row["window"], row["terminal"], *row["accessibility_tree"]):
                self.assertIn(part, c.text)
            self.assertNotIn("rubric", c.text)
            for i in range(len(row["rubric"].get("plans", [None]))):
                plan = fenced(plan_text(row, i))
                ids = tok.encode(answer(plan))
                score = checks.score(c, tok, ids)
                self.assertTrue(score["valid_action"], (c.id, score))
                self.assertFalse(checks.grade_action(row, plan, False)["valid_action"])
                self.assertFalse(checks.grade_action(row, plan + "\nextra", True)["valid_action"])
            self.assertFalse(checks.grade_action(row, "pyautogui.click(3, 5)", True)["valid_action"])

    def test_bad_actions(self):
        item = ds.osworld_offline()[0]
        for plan in ["bash(", "bash('echo mv todo_list_Jan_1 todo_list_Jan_2')",
                     "bash('mv todo_list_Jan_1 todo_list_Jan_2 && pwd')", "import os",
                     "bash(command)", "bash('ls') # mv todo_list_Jan_1 todo_list_Jan_2"]:
            self.assertFalse(checks.grade_action(item, plan, True)["valid_action"])
        self.assertFalse(checks.grade_action(item, "bash(", True)["python_syntax"])
        self.assertFalse(checks.grade_action(item, "bash(command)", True)["action_schema"])
        malformed = 'pyautogui.hotkey("ctrl", "shift+t")'
        self.assertFalse(checks.grade_action(ds.osworld_offline()[12], malformed, True)["action_schema"])

    def test_coding(self):
        entries = ds.cases("coding")
        self.assertEqual(len(entries), 12)
        self.assertEqual({c.id for c in entries}, set(SOLUTIONS))
        for c in entries:
            self.assertEqual(c.max_new_tokens, 512)
            row = c.item
            self.assertTrue(row.get("tests") or row.get("required_patterns"))
            good = checks.score(c, tok, tok.encode(answer(fenced(SOLUTIONS[c.id]))))
            self.assertTrue(good["passed"], (c.id, good))
            if "tests" in row:
                self.assertEqual(good["tests_passed"], len(row["tests"]))
            self.assertFalse(checks.grade_coding(row, "unimplemented")["passed"])
        item = entries[1].item
        self.assertFalse(checks.grade_coding(item, "def first_ge(a, x): return 0")["passed"])
        for src in ("def first_ge(a,x): return open('x')", "import os\ndef first_ge(a,x): return 1",
                    "def first_ge(a,x): return a.__class__"):
            self.assertEqual(checks.grade_coding(item, src)["reason"], "restricted_python")
        self.assertFalse(checks.grade_coding(entries[-1].item, "WITH temp AS (SELECT 1) DELETE FROM accounts")["passed"])
        self.assertFalse(checks.grade_coding(entries[6].item, SOLUTIONS["cuda-saxpy"].replace("i < n", "i <= n"))["passed"])

    def test_hot_vocab(self):
        audit = json.loads(hot.REPORT.read_bytes())
        for path in [hot.ds.MODEL / "tokenizer.json", ds.DATA / "manifest.json", ds.LIBERATION,
                     HERE / "build_hot_vocab.py", HERE / "datasets.py"]:
            self.assertEqual(ds.sha256(path), audit["sha256"][path.name])
        groups = hot.training_frequencies()
        counts = hot.coverage_counters(tok, groups)
        ranked = hot.rank_tokens(tok, groups)
        previous = set()
        for label, size in hot.SIZES.items():
            meta = audit["tables"][label]
            self.assertEqual(ds.sha256(ds.HERE / meta["file"]), meta["sha256"])
            table = hot.load_table(label)
            self.assertEqual(table.tolist(), sorted(ranked[:size]))
            self.assertEqual(table.dtype, torch.int64)
            ids = set(table.tolist())
            self.assertTrue(previous < ids)
            self.assertTrue(set(range(200000, 202048)) <= ids)
            self.assertEqual(len(ids), size)
            self.assertEqual(min(ids), 0)
            self.assertEqual(max(ids), 202047)
            previous = ids
            for name, freq in counts.items():
                expected = meta["coverage"][name]
                self.assertEqual(expected, hot.measure(ids, freq))
                self.assertEqual(expected["misses"], sum(freq[t] for t in set(freq) - ids))
                print(f"{label} {name} {expected['hits']}/{expected['total']} {expected['percent']:.6f}%")


class MockDecoder:
    name = "cpu_mock"
    info = {"device": "cpu", "synthetic": True}

    def __init__(self, *, mismatch=False, interrupt_after=None):
        self.calls = []
        self.mismatch = mismatch
        self.interrupt_after = interrupt_after
        self.known = {}
        for suite in ds.SUITES:
            for i, c in enumerate(ds.cases(suite)[:4]):
                self.known[tuple(c.encode(tok))] = (i, c)

    def prepare(self, name):
        self.name_in_use = name

    def generate(self, prompt_ids, *, max_new_tokens, eos_ids):
        if len(self.calls) == self.interrupt_after:
            raise InterruptedError("injected interruption")
        i, c = self.known[tuple(prompt_ids)]
        if max_new_tokens != c.max_new_tokens or eos_ids != c.eos_ids:
            raise AssertionError("incorrect generation settings")
        self.calls.append((self.name_in_use, c.suite, i))
        if c.suite == "gpqa":
            offset = int(i == 1)
            reply = "Answer: " + "ABCD"[(c.item["answer"] + offset) % 4]
        elif c.suite == "osworld":
            reply = plan_text(c.item) if not i else "pyautogui.click(1, 2)"
        elif c.suite == "coding":
            reply = fenced(SOLUTIONS[c.id]) if not i else "def first_ge(a,x): return 0"
        else:
            reply = "Sample output " * (i + 1)
        ids = tok.encode(answer(reply) if i != 2 else reply + END)
        if self.mismatch and self.name_in_use == "tree_m16" and c.suite == "gpqa" and i == 0:
            # Perturb only the reasoning channel so answer quality stays fixed.
            ids.insert(ids.index(200007), 42)
        n = len(ids) - 1
        return ids, dict(decode_tokens=n, generated_tokens=n + 1, cycles=(n + 1) // 2,
                         decode_ms=[100., 50., 400., 200.][i], prefill_ms=1. + i,
                         peak_vram_gib=float(i), finish_reason="eos")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "mock.json"
        self.args = ["--output", str(self.out), "--suites", "coding,gpqa,osworld,workloads",
                     "--gpqa-n", "3", "--osworld-n", "2", "--coding-n", "2",
                     "--policies", "m1,tree_m16", "--max-seq-len", "4096", "--verify-exact-m1", "2"]
        stream = contextlib.redirect_stdout(io.StringIO())
        stream.__enter__()
        self.addCleanup(stream.__exit__, None, None, None)

    def test_full_cli_schema_and_math(self):
        backend = MockDecoder()
        self.assertEqual(run.main(self.args, backend=backend), 0)
        report = json.loads(self.out.read_bytes())
        self.assertTrue(report["complete"])
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["config"]["backend"], "cpu_mock")
        self.assertEqual(len(backend.calls), 2 * (2 + 3 + 2 + 4) + 8)
        for suite, groups in report["results"].items():
            self.assertEqual(set(groups), {"m1", "tree_m16"})
            for group in groups.values():
                rows, stats = group["samples"], group["aggregate"]
                self.assertEqual(stats["count"], report["config"]["suites"][suite])
                self.assertEqual(stats["exact_m1_checked"], 2)
                self.assertEqual(stats["exact_m1_match_rate"], 1.)
                for i, row in enumerate(rows):
                    self.assertEqual(row["decode_tokens"], row["generated_tokens"] - 1)
                    self.assertEqual(row["exact_m1"], True if i < 2 else None)
                    self.assertEqual(row["exact_m1_match_rate"], 1. if i < 2 else None)
                    self.assertEqual(row["clean_eom_rate"], float(i != 2))
                    self.assertAlmostEqual(row["tok_per_s"], row["decode_tokens"] / row["decode_sec"])
                    self.assertAlmostEqual(row["ms_per_cycle"], row["decode_ms"] / row["cycles"])
                    self.assertNotIn("thought", row)
                if suite in run.QUALITY:
                    metric = run.QUALITY[suite][1]
                    self.assertAlmostEqual(stats[metric], 200 / 3 if suite == "gpqa" else 50.)
        gpqa = report["results"]["gpqa"]["tree_m16"]
        rows, agg = gpqa["samples"], gpqa["aggregate"]
        rates = [r["tok_per_s"] for r in rows]
        total = sum(r["generated_tokens"] - 1 for r in rows)
        cycles = sum(r["cycles"] for r in rows)
        self.assertAlmostEqual(agg["weighted_tok_per_s"], total / .55)
        self.assertAlmostEqual(agg["mean_tok_per_s"], sum(rates) / 3)
        self.assertAlmostEqual(agg["median_tok_per_s"], statistics.median(rates))
        self.assertNotEqual(agg["weighted_tok_per_s"], agg["mean_tok_per_s"])
        self.assertAlmostEqual(agg["clean_eom_rate"], 2 / 3)
        self.assertAlmostEqual(agg["ms_per_cycle"], 550 / cycles)
        self.assertAlmostEqual(agg["mean_emitted"], total / cycles)
        self.assertEqual(agg["prefill_ms"], 2.)
        self.assertEqual(agg["peak_vram_gib"], 2.)
        self.assertFalse(torch.cuda.is_initialized())

    def test_mismatch_without_selected_baseline(self):
        args = ["--output", str(self.out), "--suites", "gpqa", "--gpqa-n", "3",
                "--policies", "tree_m16", "--verify-exact-m1", "2"]
        self.assertEqual(run.main(args, backend=MockDecoder(mismatch=True)), 1)
        group = json.loads(self.out.read_bytes())["results"]["gpqa"]["tree_m16"]
        self.assertEqual(group["aggregate"]["exact_m1_match_rate"], .5)
        different = group["samples"][0]
        self.assertIsNotNone(different["first_diff_index"])
        self.assertNotEqual(different["m1_token_ids_sha256"], different["token_ids_sha256"])
        self.assertEqual(different["correct"], True)
        self.assertIsNone(group["samples"][2]["exact_m1"])

    def test_resume_interrupted_sweep(self):
        args = ["--output", str(self.out), "--suites", "gpqa", "--gpqa-n", "3",
                "--policies", "tree_m32_hot32k", "--max-seq-len", "524288"]
        with self.assertRaises(InterruptedError):
            run.main(args, backend=MockDecoder(interrupt_after=1))
        partial = json.loads(self.out.read_bytes())
        self.assertFalse(partial["complete"])
        backend = MockDecoder()
        self.assertEqual(run.main(args, backend=backend), 0)
        self.assertEqual([i for _, _, i in backend.calls], [1, 2])
        complete = json.loads(self.out.read_bytes())
        self.assertTrue(complete["complete"])
        stats = complete["results"]["gpqa"]["tree_m32_hot32k"]["aggregate"]
        self.assertEqual(stats["count"], 3)
        self.assertIsNone(stats["exact_m1_match_rate"])
        self.assertEqual(run.main(args, backend=backend), 0)
        self.assertEqual(len(backend.calls), 2)
        with self.assertRaises(ValueError):
            run.main(args + ["--gpqa-n", "2"], backend=backend)

    def test_policies(self):
        def old(*, draft_engine=None):
            pass

        def modern(*, max_graft=None, use_ngram_graft=None, hot_vocab_ids=None,
                   use_tip_graft=False, tip_max_len=16, tip_gap_thresh=5.0,
                   long_ctx_threshold=None, long_ctx_budget=16):
            pass

        args = run.parse_args(["--policies", ",".join(run.POLICIES)])
        self.assertEqual((args.gpqa_n, args.osworld_n, args.coding_n), (25, 12, 12))
        for name in args.policies:
            policy = run.POLICIES[name]
            opts, engine = run._options(policy, modern, old, "sentinel")
            self.assertEqual(opts.get("max_graft", 0), policy.max_graft)
            self.assertEqual(opts.get("hot_vocab_ids"), "sentinel" if policy.hot else None)
            self.assertFalse(engine)
            if policy.hot or policy.max_graft or policy.use_tip_graft or policy.long_ctx_threshold is not None:
                with self.assertRaises(ValueError):
                    run._options(policy, old, old)
            else:
                self.assertEqual(opts, run._options(policy, old, old)[0])
        _, draft = run._options(run.POLICIES["tree_m32_hot65k"], old, modern, "ids")
        self.assertEqual(draft, {"hot_vocab_ids": "ids"})
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            run.GPUBackend(args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
