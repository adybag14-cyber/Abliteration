"""Offline task scoring. Never run OS actions, a shell, or GPU code."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tokenize
import warnings

if __package__:
    from . import datasets as ds
else:
    import datasets as ds

FENCE = re.compile(r"\x60{3}[^\n\x60]*\n(.*?)\n?\x60{3}", re.S)


def code_block(reply, *, strict=False):
    """Allow raw code or one closed fence. Multiple blocks are ambiguous."""
    if "\x60\x60\x60" not in reply:
        return reply.strip()
    blocks = list(FENCE.finditer(reply.strip()))
    if len(blocks) != 1 or (strict and not FENCE.fullmatch(reply.strip())):
        return ""
    return blocks[0][1].strip()


def _action(call, tool, *, v2=False):
    if not isinstance(call, ast.Call) or call.keywords or not all(
            isinstance(a, ast.Constant) for a in call.args):
        raise ValueError("Actions need positional literal arguments")
    fn = call.func
    args = [a.value for a in call.args]
    strings = all(isinstance(a, str) and a and a.isprintable() for a in args)
    if tool == "bash" and isinstance(fn, ast.Name) and fn.id == "bash" and len(args) == 1 and strings:
        shlex.split(args[0])  # also reject unbalanced shell quoting
        return args[0].strip() if v2 else re.sub(" +", " ", args[0].strip())
    if (tool != "pyautogui" or not isinstance(fn, ast.Attribute)
            or not isinstance(fn.value, ast.Name) or fn.value.id != "pyautogui"):
        raise ValueError("Unexpected action or tool")
    name = fn.attr
    if name in ("click", "rightClick") and len(args) == 2 and all(type(a) is int for a in args):
        x, y = args
        if 0 <= x < 1920 and 0 <= y < 1080:
            return f"{name} {x},{y}"
    if name == "write" and strings and len(args) == 1:
        return "write " + args[0]
    key = (r"[a-z0-9]|f(?:[1-9]|1[0-2])|enter|tab|esc|space|backspace|delete|home|end|"
           r"up|down|left|right|pageup|pagedown|insert") if v2 else r"[a-z0-9]|f(?:[1-9]|1[0-2])|enter"
    if name == "press" and strings and len(args) == 1 and (
            len(args[0]) == 1 or args[0].lower() in ("enter", "tab", "esc")
            or (v2 and re.fullmatch(key, args[0].lower()))):
        return "press " + args[0].lower()
    if name == "hotkey" and 2 <= len(args) <= 4 and strings:
        keys = [a.lower() for a in args]
        modifiers = ("ctrl", "shift", "alt")
        if (all(k in modifiers for k in keys[:-1]) and len(set(keys)) == len(keys)
                and re.fullmatch(key, keys[-1])):
            return "hotkey " + "+".join(sorted(keys[:-1], key=modifiers.index) + keys[-1:])
    raise ValueError("Unsupported argument shape")


def grade_action(row, reply, clean_eom):
    if "launchers" in row:
        return grade_osworld_v2(row, reply, clean_eom)
    rule = row["rubric"]
    code = code_block(reply, strict=True)
    result = dict(python_syntax=False, action_schema=False, target_match=False, valid_action=False)
    if not code:
        return result
    try:
        tree = ast.parse(code)
        compile(tree, "<plan>", "exec")  # syntax only
        result["python_syntax"] = True
        if not 1 <= len(tree.body) <= 24 or any(
                not isinstance(n, ast.Expr) or n.lineno != n.end_lineno for n in tree.body):
            return result
        if len({n.lineno for n in tree.body}) != len(tree.body):
            return result
        actions = [_action(n.value, rule["tool"]) for n in tree.body]
        if rule["tool"] == "bash":
            if len(actions) != 1:
                return result
            matched = any(re.fullmatch(pattern, actions[0]) for pattern in rule["commands"])
        else:
            matched = actions in rule["plans"]
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return result
    result.update(action_schema=True, target_match=matched, valid_action=matched and clean_eom)
    return result


def _v2_call(call):
    shell = isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    action = _action(call, "bash" if shell else "pyautogui", v2=True)
    if shell:
        if not action or re.search(r"[;&|<>\x60$#]", action):
            raise ValueError("Expected one plain command")
        return "bash", shlex.split(action)
    kind, _, argument = action.partition(" ")
    return kind, argument


def _v2_targets(row, actions):
    rule = row["rubric"]
    launchers = [c for c in row["launchers"] if c["app"] in rule["apps"]]
    commands = [shlex.split(c["command"]) for c in launchers]
    centers = {f"{c['center'][0]},{c['center'][1]}" for c in launchers}
    launched = any(
        (kind == "click" and arg in centers) or
        (kind == "bash" and any(arg[:len(cmd)] == cmd for cmd in commands))
        for kind, arg in actions
    )
    if not launched:
        return False
    safe_bins = {
        "cp", "mv", "mkdir", "touch", "xdg-open", "find", "grep", "rg", "unzip", "zip",
        "ls", "cat", "head", "tail", "pwd", "stat", "file", "wc", "sort", "uniq", "cut", "tr",
        "sed", "awk", "tar", "gzip", "gunzip", "rm", "chmod", "echo", "env", "which",
        "python", "python3", "pip", "pip3", "java", "node", "npm", "git", "sqlite3",
        "pdftotext", "pdfinfo", "tesseract", "ffmpeg", "ffprobe", "convert", "magick",
        "curl", "wget", "soffice", "libreoffice", "code", "gimp", "vlc", "thunderbird",
        "google-chrome", "chromium", "firefox", "nautilus", "evince", "wps", "et", "wpp",
    }
    inputs = []
    for i, (kind, arg) in enumerate(actions):
        if kind == "bash":
            if not any(arg[:len(cmd)] == cmd for cmd in commands) and arg[0] not in safe_bins:
                return False
            inputs.extend(v for v in arg[1:] if not v.startswith("-"))
        elif kind == "write":
            # Typing arbitrary strings without submitting them is not an action on a target.
            if i + 1 == len(actions):
                return False
            following, key = actions[i + 1]
            if following not in ("hotkey", "click") and not (
                    following == "press" and key in ("enter", "tab")):
                return False
            inputs.append(arg)

    def resource_match(expected, actual):
        if expected.startswith("http"):
            return actual.rstrip("/") == expected.rstrip("/")
        if "/" not in expected:
            return actual.rsplit("/", 1)[-1] == expected
        return actual.removeprefix("file://").replace("~/", "/home/user/", 1) == (
            expected.replace("~/", "/home/user/", 1))

    subjects = [s for s in inputs if not any(resource_match(t, s) for t in rule["resources"])]
    if rule["resources"] and len(subjects) == len(inputs):
        return False
    # Match explicit input arguments, never comments, variable names or arbitrary substrings.
    matched = sum(any(re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", s, re.I)
                      for s in subjects) for target in rule["subjects"])
    return matched >= rule["min_subjects"]


def grade_osworld_v2(row, reply, clean_eom):
    """Static action validity only. Never execute model code or official evaluators."""
    result = dict(python_syntax=False, action_schema=False, target_match=False, valid_action=False)
    opening = reply.strip().partition("\n")[0]
    if opening.startswith("\x60" * 3) and not re.fullmatch(r"\x60{3}(python|py)?\s*", opening, re.I):
        return result
    code = code_block(reply, strict=True)
    if not code or len(code) > 32768:
        return result
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
        result["python_syntax"] = True
        if not 1 <= len(tree.body) <= 128 or any(
                not isinstance(n, ast.Expr) or n.lineno != n.end_lineno for n in tree.body):
            return result
        if len({n.lineno for n in tree.body}) != len(tree.body):
            return result
        if any(t.type == tokenize.COMMENT or t.string == ";"
               for t in tokenize.generate_tokens(io.StringIO(code).readline)):
            return result
        actions = [_v2_call(n.value) for n in tree.body]
        result["action_schema"] = True
        result["target_match"] = _v2_targets(row, actions)
        result["valid_action"] = bool(result["target_match"] and clean_eom)
    except (SyntaxError, ValueError, OverflowError, RecursionError, tokenize.TokenError):
        pass
    return result


def _python(row, code):
    result = dict(verification="python_tests", python_syntax=False, tests_total=len(row["tests"]),
                  tests_passed=0, passed=False)
    try:
        if not code:
            return result
        compile(code, "<candidate>", "exec")
        result["python_syntax"] = True
    except (SyntaxError, RecursionError, ValueError, OverflowError):
        return result
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR") if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES="-1", TMP=str(ds.HERE), TEMP=str(ds.HERE))
    try:
        child = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(ds.HERE / "python_worker.py")],
            input=json.dumps(dict(code=code, entry=row["entry"], tests=row["tests"])),
            capture_output=True, text=True, timeout=3, cwd=ds.HERE, env=env)
        if child.returncode:
            # A broken scoring environment must not turn into a measured failure.
            raise RuntimeError(f"Python grading worker exited with {child.returncode}")
        result.update(json.loads(child.stdout))
    except subprocess.TimeoutExpired:
        result["reason"] = "timeout"
    return result


def _authorize_sql(op, name, field, database, trigger):
    if op == sqlite3.SQLITE_SELECT or (op == sqlite3.SQLITE_READ and
            database in ("main", None) and name in {"events", "accounts", "charges"}):
        return sqlite3.SQLITE_OK
    if op == sqlite3.SQLITE_FUNCTION and field.lower() in {
            "sum", "count", "max", "min", "coalesce", "ifnull", "row_number", "rank",
            "dense_rank", "first_value", "last_value", "total", "iif"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _sql(row, code):
    result = dict(verification="sqlite_tests", tests_total=len(row["tests"]), tests_passed=0, passed=False)
    if not re.match(r"^(?:select|with)\b", code, re.I):
        return result
    for test in row["tests"]:
        db = sqlite3.connect(":memory:")
        try:
            db.executescript("PRAGMA temp_store=MEMORY;" + row["setup"])
            for stmt in test["inserts"]:
                db.execute(stmt)
            db.execute("PRAGMA query_only=ON")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
            db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 64)
            db.set_authorizer(_authorize_sql)
            db.set_progress_handler(lambda: 1, 20000)
            expected = test["expected"]
            actual = db.execute(code).fetchmany(len(expected) + 1)
            result["tests_passed"] += int([list(r) for r in actual] == expected)
        except sqlite3.Error:
            return result
        finally:
            db.close()
    result["passed"] = result["tests_passed"] == result["tests_total"]
    return result


def grade_coding(row, reply):
    code = code_block(reply)
    if row["language"] == "python":
        return _python(row, code)
    if row["language"] == "sql":
        return _sql(row, code)
    # Surface checks only. Remove comments so a prose description cannot satisfy them.
    if row["language"] == "bash":
        code = re.sub(r"(?:^|\s)#.*", "", code.replace("\\\n", " "), flags=re.M)
    else:
        code = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", code)
    missing = [i for i, pattern in enumerate(row["required_patterns"]) if not re.search(pattern, code)]
    return dict(verification="static", passed=not missing, missing_checks=missing)


def score(case, tok, ids):
    raw = tok.decode(ids)
    thought, reply, clean, eot = ds.parse_raw(raw)
    if case.suite == "osworld_v2":
        prefix, _, rest = raw.partition(ds.USER_HEADER)
        clean = clean and prefix.rstrip().endswith("<|eom|>") and ds.USER_HEADER not in rest
    truncated = not ids or ids[-1] not in case.eos_ids
    result = dict(has_clean_eom=clean, has_eot=eot, truncated=truncated,
                  output_sha256=hashlib.sha256(raw.encode()).hexdigest())
    if case.suite == "gpqa":
        result.update(ds.grade_gpqa(case.item, thought, reply, truncated))
    elif case.suite in ("osworld", "osworld_v2"):
        result.update(grade_action(case.item, reply, clean))
    elif case.suite == "coding":
        result.update(grade_coding(case.item, reply))
    return result
