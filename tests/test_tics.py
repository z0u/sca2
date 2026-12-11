"""Tests for the writing-tic check — tics in the prose a change adds."""

import json
import subprocess
from pathlib import Path

import pytest

from tests.conftest import load_script

tics = load_script("tics")


def names(path: str, text: str) -> list[str]:
    return [h.tic.name for h in tics.check(path, text)]


@pytest.mark.parametrize(
    "text",
    [
        "The term is what places the op at this rate.",
        "What transfers from M1 is the shape of the schedule.",
        "So the margin sits at 0.4.",
        "The ratio carries the finding.",
        "The table reads as a staircase.",
        "This is not just a scale change.",
        "## What the model sees",
        "The LR peak was the culprit.",
        "That is the part the human most wants a hand in.",
    ],
)
def test_flags_tics(text: str) -> None:
    assert names("notes.md", text)


@pytest.mark.parametrize(
    "text",
    [
        "The term places the op at this rate.",
        "What is the shape of the schedule?",
        "What does the anchor follow at the `=` sites?",
        "Holdout exact match rises, and Fisher's exact test agrees.",
        'Avoid "is what" and words like "hedge".',
        "Name the `carry` of the scan.",
        "It reads as a staircase. <!-- tic-ok -->",
    ],
)
def test_leaves_plain_prose(text: str) -> None:
    assert names("notes.md", text) == []


def test_skips_anti_example_blocks() -> None:
    text = "<anti-example>\nThe term is what places the op.\n</anti-example>\nThe term places the op.\n"
    assert names("notes.md", text) == []


def test_scripts_check_strings_and_comments_only() -> None:
    text = 'carry = step(carry)  # the margin sits here\nlabel = "plain"\nmo.md("The op lands on e1.")\n'
    hits = tics.check("docs/x/report.py", text)
    assert [(h.line, h.text) for h in hits] == [(1, "sits"), (3, "lands")]


def test_line_numbers_limit_the_check() -> None:
    text = "The margin sits at 0.4.\nThe margin is 0.4.\nIt lands at 0.3.\n"
    assert [h.line for h in tics.check("notes.md", text, lines={2, 3})] == [3]


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def commit(repo: Path, message: str) -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A page with an old tic on `main`, and a `work` branch checked out."""
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "page.md").write_text("The margin sits at 0.4.\n")
    (tmp_path / "src.py").write_text("# the op lands here\n")
    commit(tmp_path, "base")
    git(tmp_path, "checkout", "-q", "-b", "work")
    return tmp_path


def test_branch_checks_added_lines_only(repo: Path) -> None:
    (repo / "docs" / "page.md").write_text("The margin sits at 0.4.\nThe term is what places it.\n")
    (repo / "docs" / "new.md").write_text("Plain.\nIt reads as noise.\n")
    (repo / "src.py").write_text("# the op lands here\n# and it carries on\n")
    commit(repo, "work")
    hits = tics.branch_hits("main", root=repo)
    assert {(h.path, h.line) for h in hits} == {("docs/page.md", 2), ("docs/new.md", 2)}


def test_hook_checks_the_edited_lines(repo: Path) -> None:
    page = repo / "docs" / "page.md"
    page.write_text("The margin sits at 0.4.\nThe term is what places it.\n")
    payload = {
        "tool_name": "Edit",
        "tool_input": {"file_path": str(page), "old_string": "x", "new_string": "The term is what places it."},
    }
    assert [h.line for h in tics.hook_hits(json.loads(json.dumps(payload)), root=repo)] == [2]
    payload = {"tool_name": "Write", "tool_input": {"file_path": str(page)}}
    assert [h.line for h in tics.hook_hits(payload, root=repo)] == [2]
    (fresh := repo / "docs" / "fresh.md").write_text("It sits here.\nIt lands there.\n")
    payload = {"tool_name": "Write", "tool_input": {"file_path": str(fresh)}}
    assert [h.line for h in tics.hook_hits(payload, root=repo)] == [1, 2]
    payload = {"tool_name": "Write", "tool_input": {"file_path": str(repo / "src.py")}}
    assert tics.hook_hits(payload, root=repo) == []
