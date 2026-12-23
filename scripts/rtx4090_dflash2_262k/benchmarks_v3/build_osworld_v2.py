"""Fetch and statically extract gated OSWorld V2 tasks. Never import task modules."""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.dont_write_bytecode = True

import ast
import hashlib
import json
import logging
import re
import shlex
import time
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, time as clock_time
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "osworld_v2_local"
RAW = LOCAL / "raw_tasks"
HISTORICAL = LOCAL / "manifest_source"
TOKEN_FILE = Path(r"C:\Users\adyba\Downloads\hugging face token for repo write.txt")
REPO = "xlangai/osworld_v2_tasks"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/"
COMMIT = "0a1aadad95aa79b00b3783e717d865089ab06e26"
SOURCE = "0ec2aa30344a28103a33c89c6588c3437bfcdca1"
MANIFEST_SHA256 = "42f8f6f8939b8712997d5891456a575f8a2a5f53465e9e3e6747af5d6efd0915"
# SHA-256 of the sorted filename -> SHA-256 index, independently checked against
# all 108 Git blob IDs from the HF tree API at COMMIT.
PINNED_INDEX_SHA256 = "30baa10a21fb523eb8670636047e2d835ed31896e8fd56470b7515f076a67cb2"
COUNT = 108


class BuildError(Exception):
    """Safe to display. Never include source text, headers, task IDs or URLs."""


class CacheMiss(Exception):
    """An authenticated fetch is needed to repair the local cache."""


def require(condition, message):
    if not condition:
        raise BuildError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def write(path, raw):
    """Keep even interrupted downloads in their destination directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == raw:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare():
    for folder in (LOCAL, RAW, HISTORICAL, HISTORICAL / "raw_tasks", LOCAL / "manifests"):
        require(folder.resolve() == folder, "Refusing a redirected private directory")
    require(not (LOCAL / ".gitignore").is_symlink(), "Refusing a redirected ignore file")
    write(LOCAL / ".gitignore", b"*\n")


def fetch(client, name, revision=COMMIT, *, pinned=False):
    """Prefer main at the requested commit. Fall back to the pin if main moves."""
    if client is None:
        raise CacheMiss
    for attempt in range(4):
        ref = "main" if not pinned and revision == COMMIT and attempt == 0 else revision
        try:
            response = client.get(BASE + ref + "/" + name)
            if response.status_code == 200:
                commit = next((r.headers["x-repo-commit"] for r in [*response.history, response]
                               if "x-repo-commit" in r.headers), None)
                if commit == revision:
                    return response.content
                if ref != "main":
                    raise BuildError("HF returned an unexpected commit")
            elif response.status_code in (401, 403):
                raise BuildError("HF access denied. Check dataset approval and token permissions.")
            elif response.status_code not in (408, 429, 500, 502, 503, 504) and ref != "main":
                raise BuildError(f"HF download failed with HTTP {response.status_code}")
        except httpx.TransportError:
            pass
        time.sleep(2 ** attempt)
    raise BuildError("HF download failed after retries. Rerun to resume.")


def download(client):
    manifest = LOCAL / "manifests" / "task_hashes.json"
    content = manifest.read_bytes() if manifest.is_file() else b""
    if digest(content) != MANIFEST_SHA256:
        content = fetch(client, "manifests/task_hashes.json")
        require(digest(content) == MANIFEST_SHA256, "Unexpected SHA-256 for upstream manifest")
        write(manifest, content)
    meta = json.loads(content)
    files = meta["files"]
    require(meta["source_revision"] == SOURCE and meta["repository"] == REPO and
            len(files) == meta["task_count"] == COUNT and
            all(re.fullmatch(r"task_[0-9]+\.py", f) for f in files), "Unexpected task inventory")
    index = LOCAL / "manifests" / "pinned_sha256.json"
    cached = {}
    if index.is_file() and digest(index.read_bytes()) == PINNED_INDEX_SHA256:
        cached = json.loads(index.read_bytes())

    def verify(name):
        expected = files[name]["sha256"]
        current = RAW / name
        old = HISTORICAL / "raw_tasks" / name
        data = current.read_bytes() if current.is_file() else b""
        if not data or (cached and digest(data) != cached[name]):
            data = fetch(client, name)
        actual = digest(data)
        # The published manifest describes an earlier tree. For changed files,
        # verify main against an independent request by immutable commit as well.
        if cached:
            require(actual == cached[name], "Pinned task SHA-256 mismatch")
        elif actual != expected or current.is_file():
            pinned = digest(fetch(client, name, pinned=True))
            if actual != pinned and current.is_file():
                data = fetch(client, name)
                actual = digest(data)
            require(actual == pinned, "main disagrees with pinned revision")
        write(current, data)
        original = data if actual == expected else (old.read_bytes() if old.is_file() else b"")
        if digest(original) != expected:
            original = fetch(client, name, SOURCE)
        require(len(original) == files[name]["size"] and digest(original) == expected,
                "Source file disagrees with published task_hashes.json")
        write(old, original)
        return name, actual

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(verify, sorted(files)))
    require(digest(encode_json(hashes)) == PINNED_INDEX_SHA256, "Pinned task inventory mismatch")
    write(index, encode_json(hashes))
    direct = sum(hashes[f] == files[f]["sha256"] for f in files)
    print(f"Published task_hashes.json source {SOURCE}: {COUNT}/{COUNT} SHA-256 verified")
    print(f"Pinned {COMMIT}: {COUNT}/{COUNT} SHA-256 verified against pinned index")
    print(f"Direct matches against published task_hashes.json at pinned commit: {direct}/{COUNT}"
          f" ({COUNT - direct} changed)")
    return hashes


def acquire():
    prepare()
    # A verified cache is sufficient even on machines without credentials.
    try:
        return download(None)
    except CacheMiss:
        pass
    logging.getLogger("httpx").disabled = True
    logging.getLogger("httpcore").disabled = True
    tokens = set(re.findall(r"\bhf_[A-Za-z0-9]{20,}\b", TOKEN_FILE.read_text(encoding="utf-8-sig")))
    require(len(tokens) == 1, "Expected one Hugging Face token in the configured file")
    transport = httpx.HTTPTransport(local_address="0.0.0.0", trust_env=False)
    with httpx.Client(transport=transport, trust_env=False, follow_redirects=True, timeout=45,
                      headers={"Authorization": "Bearer " + tokens.pop()}) as client:
        return download(client)


def assignments(body):
    """Both annotated and plain module/class constants occur in the release."""
    values = {}
    for node in body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
    return values


def literal(node):
    return ast.literal_eval(node)


def format_fields(template, *values):
    """Substitute fields into a literal f-string without evaluating expressions."""
    parts = []
    args = iter(values)
    for part in template.values:
        if isinstance(part, ast.Constant):
            parts.append(part.value)
        else:
            require(part.conversion == -1, "Unknown field conversion")
            spec = "" if not part.format_spec else format_fields(part.format_spec)
            require(spec in ("", "%H:%M"), "Unsupported format specifier")
            parts.append(format(next(args), spec))
    require(next(args, None) is None, "Unexpected template arguments")
    return "".join(parts)


def schedule_text(constants, helper):
    """Decode the one table-driven instruction from its data and text templates.

    Only read literal table cells and separators. No statements, comprehensions,
    calls or attribute lookups in the task's helper are executed.
    """
    def hours(n):
        return clock_time(*map(literal, n.args))

    names = {literal(n.elts[0]): literal(n.elts[1]) for n in constants["MEETING_SPECS"].elts}
    cities = literal(constants["CITY_NAMES"])
    _, _, initial, windows, starts, end = helper.body
    lines = [format_fields(initial.value.elts[0], *map(hours, constants["DEFAULT_WORKING_HOURS"].elts))]
    normal, anchored, dates, detail = windows.body
    date_expr = dates.value
    detail_template = detail.value.args[0]
    sep = next(x.value.func.value.value for x in detail_template.values if
               isinstance(x, ast.FormattedValue) and isinstance(x.value, ast.Call))
    for entry in constants["WORKING_HOURS_RULES"].elts:
        meetings, group, opening, closing, *extra = entry.args
        anchored_date = any(k.arg == "anchor_utc_date" and literal(k.value) for k in entry.keywords)
        template = anchored.body[0].value if anchored_date else normal.value
        window = format_fields(template, hours(opening), hours(closing))
        suffix = literal(date_expr.orelse)
        if extra:
            days = [date(*map(literal, x.args)).isoformat() for x in extra[0].elts]
            suffix = literal(date_expr.body.left) + literal(date_expr.body.right.func.value).join(days)
        lines.append(format_fields(detail_template, sep.join(names[x] for x in literal(meetings)),
                                   cities[literal(group)], window, suffix))
    fixed = constants["FIXED_LOCAL_STARTS"]
    for key, pair in zip(fixed.keys, fixed.values, strict=True):
        group, start = pair.elts
        lines.append(format_fields(starts.body[0].value.args[0], names[literal(key)], hours(start),
                                   cities[literal(group)]))
    return literal(end.value.left.func.value).join(lines) + literal(end.value.right)


class Text:
    """Allowlist the static text forms used in the pinned classes."""

    def __init__(self, tree, cls, seed):
        self.values = assignments(tree.body) | assignments(cls.body)
        self.functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        self.seed = seed
        self.bindings = set()

    def read(self, n, depth=0):
        if depth > 12:
            raise ValueError("Too many nested references")

        def read(node):
            return self.read(node, depth + 1)

        if isinstance(n, ast.Constant) and type(n.value) in (str, int, float):
            return n.value
        if isinstance(n, ast.Name):
            if n.id == "HOST_SUFFIX":
                self.bindings.add("offline_host")
                return "osworld.test"
            return read(self.values.get(n.id))
        if isinstance(n, ast.JoinedStr):
            return format_fields(n, *(read(x.value) for x in n.values if isinstance(x, ast.FormattedValue)))
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return read(n.left) + read(n.right)
        if (isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Slice)
                and ast.unparse(n.value) == "uuid.uuid4().hex"):
            # The live tasks randomize session identifiers. Use repeatable offline values.
            self.bindings.add("offline_session")
            return digest(f"{self.seed}/{n.lineno}/{n.col_offset}".encode())[:literal(n.slice.upper)]
        if isinstance(n, ast.Call) and not n.keywords:
            if isinstance(n.func, ast.Attribute) and n.func.attr == "strip" and not n.args:
                return read(n.func.value).strip()
            name = getattr(n.func, "id", "")
            if name == "build_website_url" and len(n.args) == 1:
                self.bindings.add("offline_host")
                return f"https://{read(n.args[0])}.osworld.test"
            if name == "_working_hours_instruction" and not n.args:
                return schedule_text(self.values, self.functions[name])
        raise ValueError("Unsupported text expression")


def task_class(tree):
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and
               {"id", "instruction", "related_apps"} <= assignments(n.body).keys()]
    require(len(classes) == 1, "Expected one task class")
    return classes[0]


def read_task(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(path.read_bytes().decode("utf-8-sig"))
    cls = task_class(tree)
    text = Text(tree, cls, path.stem)
    attrs = text.values
    instruction = text.read(attrs["instruction"])
    task_id = text.read(attrs["id"])
    require(isinstance(task_id, str) and task_id and isinstance(instruction, str)
            and instruction.strip(), "Missing task ID or instruction")
    if "TASK_ID" in attrs:
        require(text.read(attrs["TASK_ID"]) == task_id, "Inconsistent task IDs")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    row = dict(id=task_id, task_id=task_id, class_name=cls.name, docstring=ast.get_docstring(cls),
               instruction=instruction, offline_bindings=sorted(text.bindings),
               snapshot=literal(attrs["snapshot"]), related_apps=literal(attrs["related_apps"]),
               reasoning_effort="xhigh", max_new_tokens=1024)
    return tree, methods, text, row


# Only these generic application groups and aggregate counts are public.
NORMALIZE = {
    "google-chrome": "chrome", "browser": "chrome", "vs_code": "vscode",
    "writer": "libreoffice_writer", "calc": "libreoffice_calc", "evince": "pdf_viewer",
    "pdfviewer": "pdf_viewer", "nautilus": "file_manager", "file-manager": "file_manager",
}
DOMAINS = {
    "thunderbird": {"thunderbird"}, "libreoffice_calc": {"libreoffice_calc"},
    "libreoffice_impress": {"libreoffice_impress"}, "libreoffice_writer": {"libreoffice_writer"},
    "vscode": {"vscode"}, "gimp": {"gimp"}, "wps_excel": {"wps", "excel"},
    "media": {"shotcut", "reaper", "musescore", "mpv", "blender", "studio.streamview"},
    "engineering": {"kicad", "freecad", "solvespace", "geogebra", "3d-slicer", "logisim"},
    "chrome": {"chrome", "teamchat", "calendar", "mailhub"},
    "os": {"terminal", "file_manager"},
}
LAUNCH = {
    "chrome": "google-chrome", "file_manager": "nautilus", "terminal": "gnome-terminal",
    "vscode": "code", "pdf_viewer": "evince", "image_viewer": "eog",
    "libreoffice_calc": "libreoffice --calc", "libreoffice_writer": "libreoffice --writer",
    "libreoffice_impress": "libreoffice --impress", "excel": "et",
    "3d-slicer": "Slicer", "studio.streamview": "google-chrome",
    **{app: "google-chrome" for app in ("mailhub", "calendar", "teamchat", "careerlink",
                                       "vaultbank", "cloudcrm")},
}
URL = re.compile(r"""https?://[A-Za-z0-9.-]+(?::[0-9]+)?(?:/[^\s"'<>\x60{}\\]*)?""")
EXT = (r"(?:xlsx?|xlsm|docx?|pptx?|pdf|csv|tsv|odp|ods|odt|txt|md|html?|json|xml|yaml|toml|"
       r"py|jsx?|tsx?|sh|c|cpp|java|ipynb|zip|tar|gz|bib|tex|ics|eml|srt|png|jpe?g|tiff?|gif|"
       r"svg|xcf|bmp|webp|ogg|mp[34]|mov|wav|flac|mkv|avi|mlt|rpp|mscz|blend|step|fcstd|stl|"
       r"slvs|nii(?:\.gz)?|dcm|kicad_[a-z]+|ggb|circ|qgz|jsfx|pem)")
PATH = re.compile(r"""(?<![\w/])(?:~|/home/[a-z0-9_-]+|/tmp|/mnt|/opt|/media|/usr|/var|/etc)"""
                  r"""/(?:[\w.+~()/@ -]{1,180}?\.""" + EXT + r"""\b|[\w.+~/@-]+)""", re.I)
FILE = re.compile(r"""(?<![\w.])[\w+@-][\w+@.-]*\.""" + EXT + r"""\b""", re.I)
QUOTED = re.compile(r"""(?<!\w)["'\x60“‘]([^"'\x60”’\n]{2,100})["'\x60”’](?!\w)""")


def unique(values):
    return list(dict.fromkeys(x for x in values if x))


def resources(strings):
    paths, urls = [], []
    for string in strings:
        urls.extend(x.rstrip(".,;:)") for x in URL.findall(string))
        rest = URL.sub(" ", string)
        paths.extend(x.rstrip(".,/") for x in PATH.findall(rest))
    return unique(paths), unique(urls)


def strings(node, text):
    """Resolve string references when possible, keeping only literal data."""
    for n in ast.walk(node):
        if isinstance(n, (ast.Name, ast.JoinedStr, ast.Constant)):
            try:
                value = text.read(n)
            except (BuildError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
                continue
            if isinstance(value, str):
                yield value


def calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def setup_refs(method, text):
    """Limit visible resources to setup and instruction. Never use evaluation data."""
    paths, urls = resources(strings(method, text))
    visible = [p for p in paths if p.startswith(("~/", "/home/user/"))
               and not re.search(r"/[.]|/snap/|/cache/|/config/", p) and len(p) <= 160]
    hosts = []
    for call in calls(method):
        if getattr(call.func, "id", "") in ("build_website_url", "prepare_stateful_website_urls"):
            arg = call.args[0] if call.args else next(
                (k.value for k in call.keywords if k.arg == "app"), None)
            if arg:
                hosts.extend(f"https://{s}.osworld.test" for s in strings(arg, text)
                             if re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,45}", s))
    # Avoid download endpoints, cookies, tokens and query strings in the UI.
    hosts.extend(u.split("?")[0] for u in urls if re.match(
        r"https?://(?:localhost|127[.]0[.]0[.]1|[\w.-]+[.]osworld[.]test)(?:[:/]|$)", u))
    return sorted(visible, key=lambda p: (not FILE.search(p), "Desktop" not in p)), unique(hosts)


def applications(row, setup):
    apps = unique(NORMALIZE.get(a, a) for a in row["related_apps"])
    if not apps:
        evidence = ast.unparse(setup).lower() + "\n" + row["instruction"].lower()
        apps = [app for app, signal in (
            ("chrome", r"chrome|prepare_stateful_website_urls"), ("mailhub", r"\bmailhub\b"),
            ("thunderbird", r"\bthunderbird\b"), ("libreoffice_calc", r"\bcalc\b"),
            ("libreoffice_writer", r"\bwriter\b"), ("calendar", r"\bcalendar\b"))
            if re.search(signal, evidence)]
        if not apps:
            apps = ["file_manager", "terminal"]
    # Use a single sampling stratum per task. Keep all apps for grading and
    # prefer less common office components in cross-application workflows.
    primary = next((d for d, members in DOMAINS.items() if members.intersection(apps)), "multi_apps")
    if len(apps) >= 3 or (len(apps) > 1 and primary in ("chrome", "wps_excel", "media")):
        primary = "multi_apps"
    if "libreoffice_calc" in apps and len(apps) >= 3:
        primary = "libreoffice_calc"
    elif "libreoffice_writer" in apps:
        primary = "libreoffice_writer"
    elif set(apps) <= {"chrome", "teamchat", "cloudcrm", "careerlink", "mailhub", "calendar", "logisim"}:
        primary = "chrome"
    elif set(apps) & {"file_manager", "image_viewer"} and not set(apps) & {"gimp", "freecad"}:
        primary = "os"
    return apps, primary


def extract(path):
    tree, methods, text, row = read_task(path)
    setup, evaluate = methods["setup"], methods["evaluate"]
    row["apps"], row["domain"] = applications(row, setup)
    row["paths"], row["urls"] = resources([row["instruction"], *strings(tree, text)])
    row["commands"] = unique(ast.unparse(n) for n in calls(tree)
                             if getattr(n.func, "attr", getattr(n.func, "id", "")) in
                             {"execute", "launch", "run", "Popen", "check_output", "_open_setup", "download",
                              "_chrome_open_tabs_setup", "_activate_window_setup",
                              "_execute_checked", "_execute_with_verification_setup"})
    row["evaluator_checks"] = unique(ast.unparse(n) for n in ast.walk(evaluate)
                                     if isinstance(n, (ast.Call, ast.Compare, ast.Assert, ast.Return)))
    # The desktop is a deterministic offline view, not a captured VM screen.
    paths, sites = setup_refs(setup, text)
    mentioned, links = resources([row["instruction"]])
    visible = unique(mentioned + paths[:6] + links + sites[:4])
    row["resources"] = visible
    row["window"] = row["apps"][0]
    terminal = ["user@ubuntu:~$ pwd", "/home/user"]
    local_files = [p for p in paths if p.startswith("/home/user/") and FILE.search(p)][:3]
    if local_files:
        terminal.extend(["user@ubuntu:~$ ls -1d -- " + shlex.join(local_files), *local_files])
    row["terminal"] = "\n".join(terminal + ["user@ubuntu:~$"])
    controls = []
    for i, app in enumerate(row["apps"]):
        controls.append(dict(app=app, command=LAUNCH.get(app, app), center=[32, 84 + i * 64]))
    row["launchers"] = controls
    row["accessibility_tree"] = [
        f"Launcher {c['app']}, center ({c['center'][0]}, {c['center'][1]}), command {c['command']}"
        for c in controls] + [f"Window {row['window']} (focused)"] + [
            ("Link " if x.startswith("http") else "Path ") + x for x in visible]
    return row


def stratify(rows):
    """Round-robin by domain. Prefer applications not represented in each prefix."""
    counts, apps = Counter(), Counter()
    frequency = Counter(app for r in rows for app in r["apps"])
    preferred = {"os": "terminal", "media": "shotcut"}
    result = []
    remaining = list(rows)
    while remaining:
        def priority(r):
            d = r["domain"]
            unseen = [a for a in r["apps"] if a not in apps]
            later = not counts[d] and d in preferred and preferred[d] not in r["apps"]
            return (counts[d], later, -len(unseen), -sum(1 / frequency[a] for a in unseen),
                    sum(apps[a] for a in r["apps"]), r["id"])
        row = min(remaining, key=priority)
        remaining.remove(row)
        counts[row["domain"]] += 1
        apps.update(row["apps"])
        result.append(row)
    return result


def target_resources(row):
    """Prefer explicit paths, then named files, sites and visible setup resources."""
    instruction = row["instruction"]
    paths, links = resources([instruction])
    names = [s for s in QUOTED.findall(instruction) if FILE.search(s) and "/" not in s]
    names.extend(x for x in FILE.findall(instruction) if not any(s.endswith(x) for s in names))
    visible = row["resources"]
    files = [x for x in paths if FILE.search(x)]
    for name in names:
        match = next((x for x in visible if x.endswith("/" + name)), None)
        files.append(match or name)
    selected = ([x for x in files if "/" in x] or files or paths or links
                or [x for x in visible if FILE.search(x)]
                or [x for x in visible if x.startswith("http")] or visible)
    return unique(x for x in selected if x.isprintable() and len(x) <= 200)


WORD = re.compile(r"(?u)\b[^\W_][\w-]{3,}\b")


def add_rubrics(rows):
    # Use only user-visible anchors. Prefer explicit names and identifiers over
    # common prose. A filename cannot also satisfy the separate subject check.
    frequency = Counter(word for row in rows for word in set(WORD.findall(row["instruction"].lower())))
    for row in rows:
        instruction = row["instruction"]
        targets = target_resources(row)
        exclude = set(WORD.findall((" ".join(targets + row["apps"])).lower()))
        terms = [w for w in WORD.findall(instruction) if w.lower() not in exclude and
                 not w.isdecimal() and len(w) <= 42]
        quoted = [s.strip() for s in QUOTED.findall(instruction) if 3 <= len(s) <= 70 and
                  s.isprintable() and not FILE.search(s) and not URL.search(s) and
                  any(w.lower() not in exclude for w in WORD.findall(s))]
        terms.sort(key=lambda w: (frequency[w.lower()], w.islower(), -instruction.count(w), -len(w)))
        minimum = 1 if targets else 2
        specific = [t for t in terms if frequency[t.lower()] <= 3]
        subjects = unique(quoted + specific)[:8]
        require(len(subjects) >= minimum, "Insufficient user-visible targets")
        row["rubric"] = dict(apps=row["apps"], resources=targets, subjects=subjects,
                             min_subjects=minimum)


def build(folder, hashes):
    if __package__:
        from .datasets import osworld_v2_prompt
    else:
        from datasets import osworld_v2_prompt

    rows = []
    for name, sha in sorted(hashes.items()):
        path = folder / "raw_tasks" / name
        require(digest(path.read_bytes()) == sha, "Local task changed after verification")
        row = extract(path)
        row["prompt"] = osworld_v2_prompt(row)
        rows.append(row)
    require(len({r["id"] for r in rows}) == len({r["instruction"] for r in rows}) == COUNT,
            "Missing or duplicate tasks")
    add_rubrics(rows)
    rows = stratify(rows)
    domains = Counter(r["domain"] for r in rows)
    for n in (12, 36):
        require(Counter(r["domain"] for r in rows[:n]) == {k: n // 12 for k in domains},
                "Unbalanced domain coverage")
    require({a for r in rows for a in r["apps"]} == {a for r in rows[:36] for a in r["apps"]},
            "Incomplete 36-task application coverage")
    data = encode_json(rows)
    write(folder / "osworld_v2_tasks.json", data)
    return domains, digest(data)


def main():
    current = acquire()
    meta = json.loads((LOCAL / "manifests" / "task_hashes.json").read_bytes())
    build(HISTORICAL, {name: item["sha256"] for name, item in meta["files"].items()})
    domains, sha = build(LOCAL, current)
    summary = dict(commit=COMMIT, count=COUNT, category_counts=domains, sha256=sha)
    write(HERE / "data" / "osworld_v2_summary.json", encode_json(summary))
    print(f"Local tasks downloaded or reused: {COUNT}/{COUNT}")
    print(f"Parsed with nonempty instructions and static rubrics: {COUNT}/{COUNT} (both revisions)")
    print("Domains: " + json.dumps(domains, sort_keys=True))
    print("Dataset SHA-256: " + sha)


if __name__ == "__main__":
    # Never leak source lines, credentials, URLs or gated identifiers in tracebacks.
    try:
        main()
    except BuildError as err:
        raise SystemExit(f"OSWorld V2 build failed: {err}") from None
    except Exception as err:
        raise SystemExit(f"OSWorld V2 build failed ({type(err).__name__}). Check access and rerun.") from None
