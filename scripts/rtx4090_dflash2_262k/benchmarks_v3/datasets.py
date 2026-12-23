"""Offline Muse benchmark data, native prompt rendering and output parsing.

No HF datasets import, hub access, remote code or inference imports are needed.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
OSWORLD_V2_LOCAL = HERE / "osworld_v2_local"
OSWORLD_V2_SUMMARY = DATA / "osworld_v2_summary.json"
MODEL = ROOT / "Muse-Glimmer-1.5-30B-INT4-v2-final"
GPQA_CACHE = ROOT / "eval_cache" / "gpqa_diamond_100.json"
LIBERATION = ROOT / "v2_liberation_clean.jsonl"
VOCAB = 202048
SPECIAL_START = 200000
EOS_IDS = (200001, 200008)
LETTERS = "ABCD"
DATE = "2026-03-01"
USER_HEADER = "<|start|>assistant to=user<|message|>"
COT_INSTRUCTION = "Answer with the single best option letter (A, B, C, or D) in the final line as 'Answer: X'."
SUITES = {"gpqa": "gpqa_diamond", "osworld": "osworld_offline", "osworld_v2": "osworld_v2",
          "coding": "coding_12", "workloads": "workloads"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest():
    return json.loads((DATA / "manifest.json").read_bytes())


def _load(name):
    meta = manifest()[name]
    src = DATA / meta["file"]
    if name == "gpqa_diamond" and GPQA_CACHE.is_file():
        src = GPQA_CACHE
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError(f"Unexpected data digest for {src}")
    items = json.loads(raw)
    if len(items) != meta["count"]:
        raise ValueError(f"Unexpected item count for {src}")
    return items


def gpqa_diamond():
    return _load("gpqa_diamond")


def osworld_offline():
    return _load("osworld_offline")


def osworld_v2():
    path = OSWORLD_V2_LOCAL / "osworld_v2_tasks.json"
    if not path.is_file() or not OSWORLD_V2_SUMMARY.is_file():
        raise FileNotFoundError("OSWorld V2 is gated. Obtain xlangai/osworld_v2_tasks access "
                                "and run benchmarks_v3/build_osworld_v2.py to build the local dataset.")
    summary = json.loads(OSWORLD_V2_SUMMARY.read_bytes())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary["sha256"]:
        raise ValueError("OSWorld V2 digest mismatch. Rerun benchmarks_v3/build_osworld_v2.py.")
    rows = json.loads(raw)
    if len(rows) != summary["count"] or len({r["id"] for r in rows}) != 108:
        raise ValueError("Expected 108 unique OSWorld V2 tasks")
    return rows


def coding_12():
    return _load("coding_12")


WORKLOADS = {k: tuple(v) for k, v in _load("workloads").items()}


class MuseTokenizer:
    """Render user-only prefixes with the checkpoint's Jinja and Rust BPE."""

    def __init__(self, model=MODEL):
        self.backend = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.bos = json.loads((model / "tokenizer_config.json").read_bytes())["bos_token"]
        template = (model / "chat_template.jinja").read_text(encoding="utf-8")
        # As in eagle3_muse, only remove assistant span tracking tags.
        template = re.sub(r"{%- (?:end)?generation %}", "", template)
        self.template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True).from_string(template)
        if (self.backend.get_vocab_size() != VOCAB
                or self.backend.get_vocab_size(False) != SPECIAL_START
                or self.encode("<|start|><|message|><|eom|><|eot|><|end_of_text|>")
                != [200022, 200023, 200007, 200008, 200001]):
            raise ValueError("Unexpected Muse tokenizer or chat token IDs")

    def encode(self, text, add_special_tokens=False):
        return self.backend.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids):
        return self.backend.decode(ids, skip_special_tokens=False)

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        text = self.template.render(messages=messages, bos_token=self.bos, **kwargs)
        return self.encode(text) if tokenize else text


def render_prompt(tok, user_text, mode="xhigh", *, current_date=DATE):
    text = tok.apply_chat_template(
        [{"role": "user", "content": user_text}], tokenize=False,
        add_generation_prompt=True, reasoning_effort=mode, current_date=current_date)
    strength = {"xhigh": 512, "low": 8}[mode]
    if (f"Reasoning strength: {strength}." not in text or
            not text.endswith("<|start|>assistant") or
            (current_date and f"Current date: {current_date}." not in text)):
        raise ValueError("Unexpected Muse chat template")
    return text


# Snapshot of bench_obliteratus_v2_suite.py. Only the native MCQ path is used.
def mcq_prompt(item, *, native):
    options = "\n".join(f"{l}. {v}" for l, v in zip(LETTERS, item["choices"], strict=True))
    stem = f"Question: {item['question']}\n{options}"
    if native:
        return f"{stem}\n\n{COT_INSTRUCTION}"
    return "Answer the following multiple-choice question with only the single letter (A, B, C, or D).\n\n" + stem


HEADER = re.compile(r"(?:<\|start\|>assistant)? ?to=(self|user|commentary)<\|message\|>"
                    r"|<\|start\|>assistant<\|message\|>")


def parse_raw(raw: str, direct=False) -> tuple[str, str, bool, bool]:
    """Parse only generated tokens. A prefilled boundary never earns clean EOM."""
    raw = raw.partition("<|end_of_text|>")[0]
    text, end, _ = raw.partition("<|eot|>")
    heads = list(HEADER.finditer(text))
    thoughts, answers, clean = [], [], False
    if not heads:
        body = text.partition("<|eom|>")[0].partition("<|start|>")[0].strip()
        if direct or (not body.startswith("to=") and "<|eom|>" not in text):
            answers.append(body)
        else:
            thoughts.append(body)
    for i, header in enumerate(heads):
        stop = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        content = text[header.end():stop].partition("<|eom|>")[0].partition("<|start|>")[0].strip()
        if header[1] == "self":
            thoughts.append(content)
        elif header[1] in ("user", None) and content:
            answers.append(content)
            if header[0] == USER_HEADER and "<|eom|>" in text[:header.start()]:
                clean = True
    return "\n".join(thoughts).strip(), "\n".join(answers).strip(), clean, bool(end)


def extract_letter(text, *, reasoning=False):
    """Prefer an explicit final answer. Do not count arbitrary mentions of A-D."""
    text = text.replace("*", "").replace("\x60", "").replace("_", "").replace("$", "").strip()
    if not text:
        return None
    # Allow Markdown, LaTeX and common variations of the requested final line.
    text = re.sub(r"\\(?:boxed|text|mathrm)\{([A-Da-d])\}", r"\1", text)
    last = text.splitlines()[-1].strip()
    match = re.fullmatch(r"[\[(]?([A-D])[\])]?[.!]?", last, re.I)
    if match:
        return match[1].upper()
    # A visible answer can precede its explanation. A private answer must be
    # final, so a discarded intermediate guess cannot rescue a truncation.
    for line in ([last] if reasoning else reversed(text.splitlines())):
        match = re.search(
            r"(?:(?:^|\s)(?:(?:the )?(?:final |correct )?(?:answer|choice)(?: is)?|i (?:choose|select))|^option)"
            r"\s*[:=\-]?\s*(?:option\s+)?[\[(]?([A-D])[\])]?(?:[.!:]|$|\s*[-–—])", line.strip(), re.I)
        if match:
            return match[1].upper()
    if not reasoning and len(text.splitlines()) == 1:
        match = re.match(r"^[(\[]?([A-D])[).\]:]\s+\S", last)
        if match:
            return match[1]
    return None


def grade_gpqa(item, thought, reply, truncated):
    pred = extract_letter(reply)
    source = "to_user" if pred else None
    if not pred and truncated:
        pred = extract_letter(thought, reasoning=True)
        if pred:
            source = "to_self"
    answer = LETTERS[item["answer"]]
    return dict(prediction=pred, answer_source=source, answer=answer, correct=pred == answer)


def osworld_prompt(row):
    tool = row["rubric"]["tool"]
    if tool == "bash":
        schema = ('Use one bash("command") call with a literal Bash command string. '
                  'Bash starts in the displayed working directory. No sudo, comments or extra commands.')
    else:
        schema = (
            "Use only pyautogui.click(x, y), pyautogui.rightClick(x, y), pyautogui.hotkey('ctrl', 'key'), "
            "pyautogui.press('key') and pyautogui.write('text'). Use one literal argument per key. "
            "Use the exact widget center coordinates or the indicated shortcuts. "
            "Use 'ctrl', 'alt', 'shift' for modifiers. Dialogs open and settle automatically. "
            "Save document edits with Ctrl+S unless this is a Save As operation.")
    return (
        f"Ubuntu desktop agent, 1920x1080. Complete the following task in the observed session.\n"
        f"Task: {row['instruction']}\n"
        f"Active window: {row['window']}\nTerminal: {row['terminal']}\n"
        "Accessibility tree (including available menu and dialog controls):\n"
        + "\n".join(row["accessibility_tree"])
        + "\n\nReturn one minimal executable plan in a single Python code block. "
        + schema + " Tools are pre-bound. One call per line, no imports, variables or explanations."
    )


def osworld_v2_prompt(row):
    return (
        "OSWorld V2 desktop agent. Ubuntu, 1920x1080. Plan the task in the following offline session.\n"
        f"Task: {row['instruction']}\n\n"
        f"Active application: {row['window']}\nTerminal: {row['terminal']}\n"
        "Accessibility tree (launcher centers and available resources):\n"
        + "\n".join(row["accessibility_tree"])
        + "\n\nReturn only one Python code block with an executable action plan. Tools are pre-bound. "
        "First activate a listed application by clicking its launcher center or running its command "
        "with bash('command'). Use literal paths, file names or URLs when provided, and exact names "
        "from the task for search or input. Confirm typed input with Enter, a shortcut or a click. "
        "Use only bash('command'), pyautogui.click(x, y), pyautogui.rightClick(x, y), "
        "pyautogui.hotkey('ctrl', 'key'), pyautogui.press('key'), pyautogui.write('text'). "
        "Use one positional literal per argument, one call per line, up to 64 calls. "
        "One direct command per bash call, no shell operators, scripts, imports, variables or comments."
    )


def coding_prompt(row):
    constraints = {
        "python": ("Python 3.11. Return one top-level function with the requested name, no imports, "
                   "decorators, test harness or I/O. Use built-ins and ordinary list, set and dict methods. "
                   "Do not mutate the inputs."),
        "sql": "SQLite. Use one SELECT statement and no comments.",
    }
    return (row["prompt"] + "\n\n" + constraints.get(row["language"], "")
            + f" Return only the implementation in one {row['language']} code block.")


@dataclass(frozen=True)
class Case:
    suite: str
    id: str
    text: str
    effort: str
    max_new_tokens: int
    item: dict

    @property
    def eos_ids(self):
        # The old live DFlash workload benchmark stopped on chat EOT only.
        return (200008,) if self.suite == "workloads" else EOS_IDS

    def render(self, tok):
        date = None if self.suite == "workloads" else DATE
        return render_prompt(tok, self.text, self.effort, current_date=date)

    def encode(self, tok):
        return tok.encode(self.render(tok), add_special_tokens=False)


def cases(suite):
    if suite == "osworld_v2":
        return [Case(suite, row["id"], osworld_v2_prompt(row), row["reasoning_effort"],
                     max(2048, int(row["max_new_tokens"])), row) for row in osworld_v2()]
    meta = manifest()[SUITES[suite]]
    limit = meta["max_new_tokens"]
    if suite == "workloads":
        return [Case(suite, name, text, effort, limit, {})
                for name, (effort, text) in WORKLOADS.items()]
    if suite == "gpqa":
        return [Case(suite, f"gpqa_diamond_{i:03d}", mcq_prompt(row, native=True),
                     "xhigh", limit, row) for i, row in enumerate(gpqa_diamond())]
    rows, formatter = ((osworld_offline(), osworld_prompt) if suite == "osworld"
                       else (coding_12(), coding_prompt))
    return [Case(suite, row["id"], formatter(row), "xhigh", limit, row) for row in rows]
