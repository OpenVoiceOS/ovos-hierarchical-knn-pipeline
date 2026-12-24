#!/usr/bin/env python3
"""Compare the tables, commands and code blocks of the pages with the source files."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_hierarchical_knn_pipeline"
PAGES = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8")
         for p in [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]}
ERRORS = []
COUNTS = {}


def check(what, page, got, expected):
    COUNTS[what] = COUNTS.get(what, 0) + 1
    if got != expected:
        ERRORS.append(f"{page}: {what}: page has {got!r}, source has {expected!r}")


def tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def table(page, *header):
    """Rows of the table whose first header cells are `header`."""
    lines = PAGES[page].splitlines()
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[:len(header)] == list(header):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            return rows
    ERRORS.append(f"{page}: no table {header}")
    return []


def code(cell):
    return cell.strip("`")


def shown(value):
    """A Python default in the spelling that the tables use."""
    if value is None:
        return "none"
    if value is False or value == []:
        return "false" if value is False else "[]"
    return str(value)


plugin = tree(PKG / "__init__.py")
constants = {n.targets[0].id: ast.literal_eval(n.value) for n in plugin.body
             if isinstance(n, ast.Assign) and n.targets[0].id.startswith("_SPECIAL")}
cls = next(n for n in plugin.body if isinstance(n, ast.ClassDef))
methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
calls = [n for n in ast.walk(cls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]

# settings keys and defaults
settings = {}
for call in calls:
    if ast.unparse(call.func) == "self.config.get":
        key = ast.literal_eval(call.args[0])
        settings.setdefault(key, ast.literal_eval(call.args[1]) if len(call.args) > 1 else None)
settings["ignore_intents"] = []  # `get("ignore_intents") or []`
for page in ("README.md", "docs/configuration.md"):
    rows = {code(r[0]): code(r[1]) for r in table(page, "Key", "Default")}
    check("settings keys", page, sorted(rows), sorted(settings))
    for key, default in settings.items():
        check("settings default", page, f"{key}={rows.get(key)}", f"{key}={shown(default)}")

# stages
entry = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["entry-points"]["opm.pipeline"]
name = next(iter(entry))
stages = {f"{name}-{level}": f"conf_{level}" for level in ("high", "medium", "low")
          if f"match_{level}" in methods}
rows = table("docs/configuration.md", "Stage")
check("stage table", "docs/configuration.md", {code(r[0]): code(r[1]) for r in rows}, stages)

# JSON blocks
for page, text in PAGES.items():
    for block in re.findall(r"^```json\n(.*?)^```", text, re.S | re.M):
        intents = json.loads(block)["intents"]
        section = intents.get(name, {})
        check("JSON settings keys", page, sorted(set(section) - set(settings)), [])
        check("JSON section names", page, sorted(set(intents) - {name, "pipeline"}), [])
        ids = [s for s in intents.get("pipeline", []) if "knn" in s]
        check("JSON stage names", page, [s for s in ids if s not in stages], [])

# special labels
needles = constants["_SPECIAL_LABEL_PIPELINES"]
mapping = {}
for node in ast.walk(methods["_match"]):
    if isinstance(node, ast.If) and ast.unparse(node.test).startswith("label == "):
        label = node.test.comparators[0].value
        values = {a.targets[0].id: a.value.value for a in node.body}
        mapping[label] = [values["label"], values["skill_id"], needles[label]]
rows = table("docs/matching.md", "Label", "Match type")
check("special labels", "docs/matching.md", {code(r[0]): [code(c) for c in r[1:]] for r in rows}, mapping)
check("special label set", "docs/matching.md", sorted(constants["_SPECIAL_LABELS"]), sorted(mapping))

# bus messages
listened = {c.args[0].value for c in calls if ast.unparse(c.func) == "self.bus.on"}
section = PAGES["docs/matching.md"].split("## Registered intents")[1].split("###")[0]
check("bus messages", "docs/matching.md", sorted(re.findall(r"^- `([^`]+)`", section, re.M)), sorted(listened))
asked = {}
for engine in ("adapt", "padatious"):
    strings = [c.value for c in ast.walk(methods[f"_get_{engine}_intents"])
               if isinstance(c, ast.Constant) and str(c.value).startswith("intent.service")]
    asked[engine.title()] = sorted(strings)
rows = table("docs/matching.md", "Engine")
check("manifest messages", "docs/matching.md", {r[0]: sorted(code(c) for c in r[1:]) for r in rows}, asked)


# script options
def options(script):
    found = {}
    for node in ast.walk(tree(ROOT / "train" / script)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            kw = {k.arg: k.value for k in node.keywords}
            default = ast.literal_eval(kw["default"]) if "default" in kw else None
            if "action" in kw and ast.unparse(kw["action"]) == "'store_true'":
                default = False
            found[node.args[0].value] = default
    return found


build = options("build_index.py")
rows = {code(r[0]): code(r[1]) for r in table("docs/training.md", "Option")}
check("build options", "docs/training.md", sorted(rows), sorted(build))
for flag, default in build.items():
    want = " ".join(default) if isinstance(default, list) else str(default)
    check("build default", "docs/training.md", f"{flag}={rows.get(flag)}", f"{flag}={want}")

# languages
want = set(build["--langs"])
rows = table("docs/matching.md", "Language")
got = {code(r[1].split("as ")[1]) for r in rows if r[1].startswith("yes")}
check("default languages", "docs/matching.md", sorted(got), sorted(want))
for r in rows:
    check("language row", "docs/matching.md", f"{r[0]}:{r[1].startswith('yes')}",
          f"{r[0]}:{r[0].split('-')[0] in want}")

# commands
for page, text in PAGES.items():
    for script, args in re.findall(r"^python train/(\w+\.py)([^\n]*)", text, re.M):
        check("script exists", page, (ROOT / "train" / script).is_file(), True)
        for flag in re.findall(r"(?<=\s)--[\w-]+", args):
            check("command flag", page, f"{script} {flag}", f"{script} {flag}" if flag in options(script) else None)

# classifier signatures
classifier = next(n for n in tree(PKG / "classifier.py").body if isinstance(n, ast.ClassDef))
funcs = {n.name: n for n in classifier.body if isinstance(n, ast.FunctionDef)}


def params(func):
    return [a.arg for a in func.args.args if a.arg not in ("self", "cls")]


init = funcs["__init__"]
defaults = dict(zip(params(init)[-len(init.args.defaults):],
                    (ast.literal_eval(d) for d in init.args.defaults)))
rows = {code(r[0]): code(r[1]) for r in table("docs/api-reference.md", "Argument")}
check("constructor arguments", "docs/api-reference.md", sorted(rows), sorted(defaults))
for arg, default in defaults.items():
    want = f'"{default}"' if isinstance(default, str) else str(default)
    check("constructor default", "docs/api-reference.md", f"{arg}={rows.get(arg)}", f"{arg}={want}")
for signature, listed in re.findall(r"^\| `(\w+)\(([^)]*)\)`", PAGES["docs/api-reference.md"], re.M):
    want = params(funcs[signature]) if signature in funcs else None
    check("method signature", "docs/api-reference.md", [p for p in listed.split(", ") if p], want)

# encoder selection
encoders = {n.name: n for n in tree(PKG / "encoders.py").body if isinstance(n, ast.ClassDef)}


def attribute(cls_name, attr):
    return next(ast.literal_eval(n.value) for n in encoders[cls_name].body
                if isinstance(n, ast.Assign) and n.targets[0].id == attr)


order = [[f"onnx/{attribute('EmbeddingGemmaEncoder', 'ONNX_FILENAME')}", "EmbeddingGemmaEncoder"]]
order += [[f"onnx/{f}", "GraniteEncoder"] for f in attribute("GraniteEncoder", "ONNX_FILENAMES")]
order += [["none of these", "StaticModelEncoder"]]
rows = table("docs/encoders.md", "File in the model directory")
check("encoder order", "docs/encoders.md", [[code(c) for c in r] for r in rows], order)

# Python blocks parse, and each classifier method they call exists
for page, text in PAGES.items():
    for block in re.findall(r"^```python\n(.*?)^```", text, re.S | re.M):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") in ("clf", "HierarchicalPairKNNClassifier"):
                check("classifier method", page, node.attr, node.attr if node.attr in funcs else None)

for what, count in sorted(COUNTS.items()):
    print(f"compared {count:3d} {what}")
for error in ERRORS:
    print("DIFF", error)
print(f"check_examples: {sum(COUNTS.values())} comparisons, {len(ERRORS)} differences")
sys.exit(1 if ERRORS else 0)
