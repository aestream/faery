"""Validates the agent skills in skills/ so they stay in sync with the library.

Static checks (no faery import needed):
- SKILL.md frontmatter schema: name matches the directory and is a
  lowercase-hyphen slug, description is 1-1024 chars, license is present,
  metadata.display-name is present, and metadata.faery-version matches the
  version in pyproject.toml.
- skills/README.md indexes every skill.
- Every examples/*.py has a recorded .expected stdout file.
- Every SKILL.md pins at least one <!-- expect: ... --> assertion; each
  assertion appears verbatim in one of the skill's .expected files, and every
  .expected line containing digits is covered by an assertion.
- Quickstart paths mentioned in SKILL.md exist, in both forms
  (skills/<name>/examples/<file> and examples/<file>).
- Every docs/<file>.md pointer exists in the repository and carries an
  aestream.github.io/faery URL on the same line (dual pointers, so they
  resolve both in a clone and after `npx skills add` copies the skill out).
- Every <!-- guardrail: Class.method -> Type --> assertion matches the
  declared return annotation in the python/faery/ sources (parsed with ast,
  so it checks what IDEs and LLMs see, including methods rebound at runtime).

Example checks (need faery importable; skipped otherwise):
- Runs each examples/*.py and diffs stdout against the .expected recording.
- Examples that require an optional dependency (torch, jax, norse) are
  skipped when that dependency is not installed; any other failure fails.

Usage:
    python skills/check_skills.py             # static checks
    python skills/check_skills.py --examples   # static + example runs
    python skills/check_skills.py --bless      # re-record .expected files
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills"
PYTHON_DIR = ROOT / "python" / "faery"
DOCS_URL = "https://aestream.github.io/faery"

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
EXPECT_RE = re.compile(r"<!-- expect: (.*?) -->")
GUARDRAIL_RE = re.compile(r"<!-- guardrail: (\w+)\.(\w+) -> ([\w.]+) -->")
DOCS_POINTER_RE = re.compile(r"`(docs/[^`]+\.md)`")
REPO_EXAMPLE_RE = re.compile(r"skills/([a-z0-9-]+)/examples/([\w.]+)")
SKILL_EXAMPLE_RE = re.compile(r"`examples/([\w.]+\.py)`")
DIGITS_RE = re.compile(r"\d")


def parse_frontmatter(text: str) -> tuple[dict, dict] | None:
    """Minimal YAML-frontmatter parser: flat key: value lines, folded scalars
    (key: >- / key: > with indented continuation lines), and a flow-map
    metadata: {k: v, ...}. Enough for the SKILL.md schema, not general YAML."""
    match = re.match(r"^---\r?\n([\s\S]*?)\r?\n---", text)
    if not match:
        return None
    fields: dict[str, str] = {}
    metadata: dict[str, str] = {}
    lines = match.group(1).split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        kv = re.match(r"^([a-zA-Z0-9_-]+):\s*(.*)$", line)
        if not kv:
            index += 1
            continue
        key, raw_value = kv.group(1), kv.group(2).strip()
        if raw_value in (">-", ">", ""):
            parts = []
            index += 1
            while index < len(lines) and re.match(r"^\s+\S", lines[index]):
                parts.append(lines[index].strip())
                index += 1
            fields[key] = " ".join(parts)
            continue
        if key == "metadata" and raw_value.startswith("{") and raw_value.endswith("}"):
            for pair in raw_value[1:-1].split(","):
                pm = re.match(r"^\s*([\w-]+):\s*(.+?)\s*$", pair)
                if pm:
                    metadata[pm.group(1)] = pm.group(2).strip("\"'")
        fields[key] = raw_value.strip("\"'")
        index += 1
    return fields, metadata


def faery_version(root: Path) -> str | None:
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        return None
    match = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.M)
    return match.group(1) if match else None


class SourceIndex:
    """Maps class names to their AST ClassDef, across python/faery/."""

    def __init__(self, python_dir: Path):
        self.classes: dict[str, tuple[Path, ast.ClassDef]] = {}
        self.trees: dict[Path, ast.Module] = {}
        for path in sorted(python_dir.rglob("*.py")):
            tree = ast.parse(path.read_text())
            self.trees[path] = tree
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self.classes.setdefault(node.name, (path, node))

    def find_method_return(self, class_name: str, method_name: str) -> str | None:
        """Declared return annotation of class_name.method_name, searching the
        class body and then its same-file bases. None if not found."""
        visited: set[str] = set()

        def base_name(node: ast.expr) -> str | None:
            if isinstance(node, ast.Name):
                return node.id
            if isinstance(node, ast.Attribute):
                return node.attr
            if isinstance(node, ast.Subscript):
                return base_name(node.value)
            return None

        def search(name: str) -> str | None:
            if name in visited or name not in self.classes:
                return None
            visited.add(name)
            path, class_def = self.classes[name]
            for item in class_def.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return ast.unparse(item.returns) if item.returns else ""
            for base in class_def.bases:
                result = search(base_name(base)) if base_name(base) else None
                if result is not None:
                    return result
            return None

        return search(class_name)


def short_name(annotation: str) -> str:
    """Comparable name of an annotation: the outermost type's last dotted
    component, ignoring quotes (forward references), module qualifiers, and
    generic parameters.

    frame_stream.Frame -> Frame; collections.abc.Iterator[numpy.ndarray] ->
    Iterator; "collections.abc.Iterator[torch.Tensor]" -> Iterator;
    numpy.ndarray -> ndarray."""
    outermost = annotation.strip().strip("\"'").split("[", 1)[0]
    return outermost.split(".")[-1].strip()


def find_skill_problems(root: Path) -> list[str]:
    problems: list[str] = []
    if not SKILLS_DIR.exists():
        return ["skills/ directory is missing"]

    version = faery_version(root)
    if version is None:
        problems.append("pyproject.toml: no version found")

    readme_path = SKILLS_DIR / "README.md"
    readme = readme_path.read_text() if readme_path.exists() else ""
    if not readme:
        problems.append("skills/README.md is missing or empty")

    source_index = SourceIndex(PYTHON_DIR) if PYTHON_DIR.exists() else None
    if source_index is None:
        problems.append("python/faery/ directory is missing")

    skill_dirs = sorted(
        d
        for d in SKILLS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith((".", "__"))
    )
    if not skill_dirs:
        problems.append("skills/ contains no skill directories")

    seen: set[str] = set()
    for skill_dir in skill_dirs:
        name = skill_dir.name
        prefix = f"skills/{name}"
        skill_md = skill_dir / "SKILL.md"
        if not skill_md.exists():
            problems.append(f"{prefix}: missing SKILL.md")
            continue
        text = skill_md.read_text()
        parsed = parse_frontmatter(text)
        if parsed is None:
            problems.append(f"{prefix}/SKILL.md: no YAML frontmatter block")
            continue
        fields, metadata = parsed

        if fields.get("name") != name:
            problems.append(
                f"{prefix}/SKILL.md: frontmatter name {fields.get('name')!r} "
                f"does not match directory {name!r}"
            )
        if not NAME_RE.match(name):
            problems.append(f"{prefix}: directory name is not a lowercase-hyphen slug")
        if name in seen:
            problems.append(f"{prefix}: duplicate skill name")
        seen.add(name)

        description = fields.get("description", "")
        if not (1 <= len(description) <= 1024):
            problems.append(
                f"{prefix}/SKILL.md: description must be 1-1024 chars "
                f"(got {len(description)})"
            )
        if not fields.get("license"):
            problems.append(f"{prefix}/SKILL.md: missing license")
        if not metadata.get("display-name"):
            problems.append(f"{prefix}/SKILL.md: missing metadata.display-name")
        if version is not None and metadata.get("faery-version") != version:
            problems.append(
                f"{prefix}/SKILL.md: metadata.faery-version "
                f"{metadata.get('faery-version')!r} != pyproject.toml version {version!r}"
            )

        if name not in readme:
            problems.append(f"skills/README.md does not index {name!r}")

        # Examples: every .py has a .expected; expect assertions are pinned.
        examples_dir = skill_dir / "examples"
        expected_files: dict[str, str] = {}
        if examples_dir.exists():
            for script in sorted(examples_dir.glob("*.py")):
                expected = script.with_suffix(script.suffix + ".expected")
                if not expected.exists():
                    problems.append(f"{prefix}: {script.name} has no .expected recording")
                else:
                    expected_files[script.name] = expected.read_text()
        if not expected_files:
            problems.append(f"{prefix}: no recorded examples found")

        expects = EXPECT_RE.findall(text)
        if not expects:
            problems.append(f"{prefix}/SKILL.md: pins no <!-- expect: ... --> assertions")
        all_recorded_lines = {
            line for content in expected_files.values() for line in content.splitlines()
        }
        for expect in expects:
            if expect not in all_recorded_lines:
                problems.append(
                    f"{prefix}/SKILL.md: expect assertion not found in any "
                    f".expected recording: {expect!r}"
                )
        for script_name, content in expected_files.items():
            for line in content.splitlines():
                if DIGITS_RE.search(line) and line not in expects:
                    problems.append(
                        f"{prefix}: {script_name}.expected line with digits is not "
                        f"pinned by an expect assertion: {line!r}"
                    )

        # Quickstart paths, both forms.
        for skill_name, file_name in REPO_EXAMPLE_RE.findall(text):
            path = root / "skills" / skill_name / "examples" / file_name
            if not path.exists():
                problems.append(f"{prefix}/SKILL.md: quickstart path does not exist: {path}")
        for file_name in SKILL_EXAMPLE_RE.findall(text):
            path = skill_dir / "examples" / file_name
            if not path.exists():
                problems.append(f"{prefix}/SKILL.md: quickstart path does not exist: {path}")

        # Docs pointers: file exists + URL on the same line.
        for line in text.splitlines():
            for docs_path in DOCS_POINTER_RE.findall(line):
                if not (root / docs_path).exists():
                    problems.append(f"{prefix}/SKILL.md: docs pointer does not exist: {docs_path}")
                if DOCS_URL not in line:
                    problems.append(
                        f"{prefix}/SKILL.md: docs pointer {docs_path} lacks a "
                        f"{DOCS_URL} URL on the same line"
                    )

        # Guardrails: declared return annotations in the sources.
        for class_name, method_name, target in GUARDRAIL_RE.findall(text):
            if source_index is None:
                continue
            actual = source_index.find_method_return(class_name, method_name)
            if actual is None:
                problems.append(
                    f"{prefix}/SKILL.md: guardrail {class_name}.{method_name} "
                    f"not found in python/faery/ sources"
                )
            elif short_name(actual) != short_name(target):
                problems.append(
                    f"{prefix}/SKILL.md: guardrail {class_name}.{method_name} -> "
                    f"{target} but the sources declare -> {actual}"
                )

    return problems


OPTIONAL_DEPS = {"torch", "jax", "norse"}
"""Third-party modules an example may require. Examples that fail with
ModuleNotFoundError for one of these are skipped, not failed, so skills can
ship torch/jax/norse examples without pinning those heavy dependencies in
skills/requirements.txt. Any other import error still fails the check."""


def run_example_problems(root: Path, bless: bool = False) -> list[str]:
    """Run each skill example and diff stdout against its .expected recording.

    Skipped (returns []) when faery is not importable in this environment.
    Examples requiring an optional dependency (torch, jax, norse) are skipped
    when that dependency is missing."""
    try:
        import faery  # noqa: F401
    except ImportError:
        return []

    problems: list[str] = []
    for skill_dir in sorted(
        d
        for d in SKILLS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith((".", "__"))
    ):
        examples_dir = skill_dir / "examples"
        if not examples_dir.exists():
            continue
        for script in sorted(examples_dir.glob("*.py")):
            expected = script.with_suffix(script.suffix + ".expected")
            result = subprocess.run(
                [sys.executable, str(script)],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=300,
            )
            if result.returncode != 0:
                missing = re.search(
                    r"ModuleNotFoundError: No module named '([\w.]+)'", result.stderr
                )
                if missing and missing.group(1).split(".")[0] in OPTIONAL_DEPS:
                    print(
                        f"SKIP: skills/{skill_dir.name}/{script.name} "
                        f"(optional dependency {missing.group(1)!r} not installed)"
                    )
                    continue
                problems.append(
                    f"skills/{skill_dir.name}: {script.name} exited with "
                    f"{result.returncode}:\n{result.stderr.strip()}"
                )
                continue
            if bless:
                expected.write_text(result.stdout)
                continue
            if not expected.exists():
                problems.append(f"skills/{skill_dir.name}: {script.name} has no .expected")
                continue
            if result.stdout != expected.read_text():
                problems.append(
                    f"skills/{skill_dir.name}: {script.name} stdout differs from "
                    f"{expected.name}:\n--- expected ---\n{expected.read_text()}"
                    f"--- actual ---\n{result.stdout}"
                )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true", help="also run the examples")
    parser.add_argument("--bless", action="store_true", help="re-record .expected files")
    args = parser.parse_args()

    problems = find_skill_problems(ROOT)
    if args.examples or args.bless:
        problems += run_example_problems(ROOT, bless=args.bless)

    if problems:
        for problem in problems:
            print(f"PROBLEM: {problem}")
        return 1
    print("All skill checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
