import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills"))

import check_skills  # noqa: E402


def test_skill_structure():
    """Static checks: frontmatter, version sync, README index, recorded
    examples, expect assertions, quickstart paths, docs pointers, and
    guardrail assertions against the declared return types."""
    problems = check_skills.find_skill_problems(ROOT)
    assert not problems, "\n".join(problems)


def test_skill_examples():
    """Runs each skill example and diffs stdout against its .expected
    recording. Skipped when faery is not importable in this environment."""
    pytest.importorskip("faery")
    problems = check_skills.run_example_problems(ROOT)
    assert not problems, "\n".join(problems)
