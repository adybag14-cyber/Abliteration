"""Offline task scoring. Never run OS actions, a shell, or GPU code."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys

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


def _action(call, tool):
    if not isinstance(call, ast.Call) or call.keywords or not all(
            isinstance(a, ast.Constant) for a in call.args):
        raise ValueError("Actions need positional literal arguments")
    fn = call.func
    args = [a.value for a in call.args]
    strings = all(isinstance(a, str) and a and a.isprintable() for a in args)
    if tool == "bash" and isinstance(fn, ast.Name) and fn.id == "bash" and len(args) == 1 and strings:
        shlex.split(args[0])  # also reject unbalanced shell quoting
        return re.sub(" +", " ", args[0].strip())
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
    if name == "press" and strings and len(args) == 1 and (
            len(args[0]) == 1 or args[0].lower() in ("enter", "tab", "esc")):
        return "press " + args[0].lower()
    if name == "hotkey" and 2 <= len(args) <= 4 and strings:
        keys = [a.lower() for a in args]
        modifiers = ("ctrl", "shift", "alt")
        if (all(k in modifiers for k in keys[:-1]) and len(set(keys)) == len(keys)
                and re.fullmatch(r"[a-z0-9]|f(?:[1-9]|1[0-2])|enter", keys[-1])):
            return "hotkey " + "+".join(sorted(keys[:-1], key=modifiers.index) + keys[-1:])
    raise ValueError("Unsupported argument shape")


def grade_action(row, reply, clean_eom):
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
    truncated = not ids or ids[-1] not in case.eos_ids
    result = dict(has_clean_eom=clean, has_eot=eot, truncated=truncated,
                  output_sha256=hashlib.sha256(raw.encode()).hexdigest())
    if case.suite == "gpqa":
        result.update(ds.grade_gpqa(case.item, thought, reply, truncated))
    elif case.suite == "osworld":
        result.update(grade_action(case.item, reply, clean))
    elif case.suite == "coding":
        result.update(grade_coding(case.item, reply))
    return result
