"""One restricted Python answer per short-lived, isolated CPU interpreter.

This worker is only for the suite's small pure functions. It rejects general
Python programs. It does not provide OS isolation for adversarial submissions.
"""

import ast
import builtins
import json
import os
import sys

SAFE = {
    name: getattr(builtins, name) for name in
    "abs all any bool dict enumerate float int len list max min range reversed round "
    "set slice sorted str sum tuple zip".split()
}
METHODS = frozenset(
    "add append clear copy count discard extend get index insert items keys pop remove "
    "reverse setdefault sort update values".split())
NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Expr,
    ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.While, ast.If,
    ast.Break, ast.Continue, ast.Pass, ast.Name, ast.Constant, ast.List,
    ast.Tuple, ast.Set, ast.Dict, ast.Slice, ast.Subscript, ast.Call, ast.keyword,
    ast.Load, ast.Store, ast.Del, ast.Delete, ast.Attribute, ast.Lambda,
    ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension,
    ast.BinOp, ast.BoolOp, ast.Compare, ast.UnaryOp, ast.IfExp, ast.And, ast.Or,
    ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot, ast.BitOr, ast.RShift, ast.Starred,
)


def memory_limit():
    limit = 128 * 1024 * 1024
    if os.name != "nt":
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        return
    import ctypes as c
    from ctypes import wintypes as w

    class BasicLimits(c.Structure):
        _fields_ = [("times", c.c_int64 * 2), ("flags", w.DWORD),
                    ("working_set", c.c_size_t * 2), ("processes", w.DWORD),
                    ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

    class ExtendedLimits(c.Structure):
        _fields_ = [("basic", BasicLimits), ("io", c.c_uint64 * 6),
                    ("process_memory", c.c_size_t), ("other", c.c_size_t * 3)]

    dll = c.WinDLL("kernel32", use_last_error=True)
    dll.CreateJobObjectW.restype = w.HANDLE
    dll.SetInformationJobObject.argtypes = (w.HANDLE, c.c_int, c.c_void_p, w.DWORD)
    dll.AssignProcessToJobObject.argtypes = (w.HANDLE, w.HANDLE)
    job = dll.CreateJobObjectW(None, None)
    info = ExtendedLimits()
    info.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.process_memory = limit
    if (not job or not dll.SetInformationJobObject(job, 9, c.byref(info), c.sizeof(info))
            or not dll.AssignProcessToJobObject(job, w.HANDLE(-1))):
        raise c.WinError(c.get_last_error())
    # The job handle lives until this worker exits.


def allowed(tree, entry):
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    fn = tree.body[0]
    if fn.name != entry or fn.decorator_list:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            return False
        if isinstance(node, ast.FunctionDef) and node is not fn:
            return False
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False
        if isinstance(node, ast.Attribute) and (node.attr not in METHODS or not isinstance(node.ctx, ast.Load)):
            return False
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Attribute)
                or isinstance(node.func, ast.Name) and node.func.id in SAFE):
            return False
    return True


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], v) for k, v in b.items())
    return a == b


def check(code, entry, tests):
    tree = ast.parse(code)
    if not allowed(tree, entry):
        return {"passed": False, "reason": "restricted_python", "tests_passed": 0}
    scope = {"__builtins__": SAFE}
    exec(compile(tree, "<candidate>", "exec"), scope)
    passed = 0
    for test in tests:
        args = json.loads(json.dumps(test["args"]))
        try:
            output = scope[entry](*args)
            passed += int(same(output, test["expected"]) and same(args, test["args"]))
        except Exception:
            pass
    return dict(passed=passed == len(tests), tests_passed=passed)


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1" or not sys.flags.isolated:
        sys.exit("Use the CPU scoring harness")
    memory_limit()
    payload = json.load(sys.stdin)
    try:
        result = check(**payload)
    except Exception:
        result = dict(passed=False, reason="python_error", tests_passed=0)
    print(json.dumps(result))
