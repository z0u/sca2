#!/usr/bin/env python
"""Writing tics in added prose: the words and constructions that the ``text-lint`` skill lists.

The tics come up often, and in review each one pulls the reader out of the argument. The skills describe them, but a description is easy to miss while drafting, so this check names them in the lines a change adds. It runs three ways:

- ``tics.py BASE`` checks the lines this branch added since its merge base with *BASE* (committed content, as a push would send it). CI and the pre-push hook run it this way, and it exits 1 on a hit.
- ``tics.py --hook`` reads a Claude Code ``PostToolUse`` payload on stdin and checks the lines that one Edit or Write produced. It exits 2 with the hits on stderr, which the agent sees as feedback; the edit has already happened, so nothing is blocked.
- ``tics.py --files PATH...`` checks whole files, for an audit of existing text.

Prose means Markdown files anywhere, and the strings and comments of the literate scripts under ``docs/`` (code is skipped, so a JAX ``carry`` doesn't count).

Only patterns that rarely misfire are listed, since a check that cries wolf gets ignored. Words that are often literal here ("cost", "gap") stay with the skill and the reviewers. A match is skipped when it sits inside double quotes or backticks (prose that quotes a tic to talk about it), inside an ``<anti-example>`` block, or on a line that carries ``tic-ok``.
"""

import argparse
import difflib
import io
import json
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent.parent.resolve()


@dataclass(frozen=True)
class Tic:
    name: str
    pattern: re.Pattern[str]
    hint: str


def tic(name: str, pattern: str, hint: str, flags: int = re.IGNORECASE) -> Tic:
    return Tic(name, re.compile(pattern, flags), hint)


# Keep in step with the lists in .agents/skills/text-lint/SKILL.md.
TICS = [
    tic("cleft", r"\b(?:is|are|was|were) what\b", 'say it in one clause: "X is what places Y" → "X places Y"'),
    tic(
        "cleft",
        r"(?:^|[.!?;:]\s+|^\s*(?:[-*]|\d+\.)\s+)What\s+(?!if\b|about\b)[^.!?\n]{1,60}?\s(?:is|are|was|were)\s",
        'say it in one clause: "What transfers is the shape" → "The shape transfers"',
        0,
    ),
    tic(
        "equative",
        r"\b(?:is|are|was|were) the (?:thing|part|place|one|bit)s? (?:that|which|where|we|you|it|the)\b",
        'give the action a verb: "that is the part the human wants" → "the human wants that part"',
    ),
    tic("evocative heading", r"^#+\s+What\b", 'name what the section contains: "Training data", "Findings"', 0),
    tic(
        "emphasis word", r"\b(?:honest(?:ly)?|genuine(?:ly)?|crucial(?:ly)?|directly)\b", "drop it, or say what it adds"
    ),
    tic("emphasis word", r"\bexact(?:ly)?\b(?![ -](?:match|test))", "drop it, or give the precision as a number"),
    tic("hedge", r"\bhedg(?:e|es|ed|ing)\b", "say how sure we are in plain words"),
    tic("heavy transition", r"\b(?:Furthermore|In conclusion|By construction)\b", "just continue the thought"),
    tic("metaphor", r"\bknobs?\b", '"setting", "parameter", or the name of the thing'),
    tic("metaphor", r"\bread(?:s|ing)? as\b", '"is", "looks like", or "means"'),
    tic("metaphor", r"\bcarr(?:y|ies|ied|ying)\b", '"has", "shows", "gives", or "copies"'),
    tic("metaphor", r"\b(?:sits|lands|landed)\b", '"is", or the measured value'),
    tic("metaphor", r"\b(?:buys?|bought)\b", "say what it gains"),
    tic("contrastive", r"\bnot (?:just|only|merely)\b", 'say the second part alone: "not just X, but Y" → "Y"'),
    tic("body metaphor", r"\b(?:warts?|wrinkles?|by a hair)\b", "describe the problem or the margin plainly"),
    tic(
        "adversarial",
        r"\b(?:culprits?|suspects?|guilty|punish(?:es|ed|ing)?|casualt(?:y|ies))\b",
        'describe what happened: "the cause", "removes"',
    ),
]

QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|`[^`\n]*`')
ANTI_OPEN, ANTI_CLOSE = re.compile(r"<anti-example\b"), re.compile(r"</anti-example\b")
OPT_OUT = "tic-ok"
MAX_SHOWN = 20  # hits the hook lists, so a rewritten report doesn't flood the agent
QUOTES = "\"\"\"|'''|\"|'"
DELIMITERS = re.compile(f"^[rRbBuUfF]*(?:{QUOTES})|(?:{QUOTES})$")  # a string token's own quotes


@dataclass(frozen=True)
class Hit:
    path: str
    line: int
    text: str
    tic: Tic

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.tic.name} {self.text!r}; {self.tic.hint}"


def in_scope(path: str) -> bool:
    return path.endswith(".md") or (path.startswith("docs/") and path.endswith(".py"))


def prose_lines(path: str, text: str) -> dict[int, str]:
    """The prose on each line of *text*, by 1-based line number: every line of Markdown, or the strings and comments of a script."""
    lines = text.splitlines()
    if not path.endswith(".py"):
        return dict(enumerate(lines, 1))
    prose: dict[int, list[str]] = {}
    kinds = {tokenize.STRING, tokenize.COMMENT, getattr(tokenize, "FSTRING_MIDDLE", -1)}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in kinds:
                for i, part in enumerate(tok.string.splitlines() or [""]):
                    part = DELIMITERS.sub("", part) if tok.type == tokenize.STRING else part
                    prose.setdefault(tok.start[0] + i, []).append(part)
    except tokenize.TokenError, SyntaxError, IndentationError:
        return dict(enumerate(lines, 1))
    return {n: " ".join(parts) for n, parts in prose.items()}


def anti_example_lines(text: str) -> set[int]:
    """Line numbers inside ``<anti-example ...>`` blocks, tags included."""
    inside, skip = False, set()
    for n, line in enumerate(text.splitlines(), 1):
        if ANTI_OPEN.search(line):
            inside = True
        if inside:
            skip.add(n)
        if ANTI_CLOSE.search(line):
            inside = False
    return skip


def is_question(prose: str, end: int) -> bool:
    stop = re.search(r"[.!?\n]", prose[end:])
    return bool(stop and stop.group() == "?")


def check(path: str, text: str, lines: Iterable[int] | None = None) -> list[Hit]:
    """Tics in *text* (the content of *path*), on the given line numbers or on every line."""
    prose = prose_lines(path, text)
    skip = anti_example_lines(text)
    wanted = sorted(prose) if lines is None else sorted(set(lines) & prose.keys())
    hits = []
    for n in wanted:
        if n in skip or OPT_OUT in text.splitlines()[n - 1]:
            continue
        line = QUOTED.sub(lambda m: " " * len(m.group()), prose[n])
        for t in TICS:
            for m in t.pattern.finditer(line):
                if (
                    t.name == "cleft"
                    and m.group().lstrip(" -*.!?;:0123456789").startswith("What")
                    and is_question(line, m.end())
                ):
                    continue
                hits.append(Hit(path, n, m.group().strip(" .!?;:-*"), t))
    return hits


# Sources of text


def git(*args: str, root: Path = ROOT) -> str:
    out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed\n{out.stderr.strip()}")
    return out.stdout


def added_lines(base: str, root: Path = ROOT) -> dict[str, set[int]]:
    """For each in-scope file, the line numbers at ``HEAD`` that were added since the merge base with *base*."""
    merge_base = git("merge-base", base, "HEAD", root=root).strip()
    diff = git("diff", "-U0", "--no-color", "--no-renames", "--diff-filter=AM", merge_base, "HEAD", root=root)
    added: dict[str, set[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            name = line[4:].removeprefix("b/")
            path = name if name != "/dev/null" and in_scope(name) else None
        elif path and (m := re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)):
            start, count = int(m.group(1)), int(m.group(2) or 1)
            added.setdefault(path, set()).update(range(start, start + count))
    return added


def branch_hits(base: str, root: Path = ROOT) -> list[Hit]:
    hits = []
    for path, lines in sorted(added_lines(base, root).items()):
        hits += check(path, git("show", f"HEAD:{path}", root=root), lines)
    return hits


def lines_since_head(path: str, text: str, root: Path) -> set[int] | None:
    """The lines of *text* that differ from the file at ``HEAD``, or None when ``HEAD`` has no such file."""
    show = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=root, capture_output=True, text=True)
    if show.returncode != 0:
        return None
    matcher = difflib.SequenceMatcher(None, show.stdout.splitlines(), text.splitlines(), autojunk=False)
    return {n + 1 for op, _, _, j1, j2 in matcher.get_opcodes() if op in ("replace", "insert") for n in range(j1, j2)}


def edited_lines(path: str, text: str, payload: dict, root: Path) -> set[int] | None:
    """The lines of the edited file that one tool call wrote; for a Write, those that differ from ``HEAD`` (None: all)."""
    tool_input = payload.get("tool_input", {})
    if payload.get("tool_name") == "Write":
        return lines_since_head(path, text, root)
    news = [e.get("new_string", "") for e in tool_input.get("edits", [])] or [tool_input.get("new_string", "")]
    lines: set[int] = set()
    for new in news:
        if not new.strip():
            continue
        at = text.find(new)
        while at >= 0:
            first = text.count("\n", 0, at) + 1
            lines.update(range(first, first + new.count("\n") + 1))
            at = text.find(new, at + 1)
    return lines


def hook_hits(payload: dict, root: Path = ROOT) -> list[Hit]:
    file_path = payload.get("tool_input", {}).get("file_path", "")
    try:
        rel = Path(file_path).resolve().relative_to(root).as_posix()
    except ValueError:
        return []
    if not in_scope(rel) or not (root / rel).is_file():
        return []
    text = (root / rel).read_text()
    return check(rel, text, edited_lines(rel, text, payload, root))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", nargs="?", help="check lines added since the merge base with this ref, e.g. origin/main")
    ap.add_argument("--hook", action="store_true", help="read a PostToolUse payload on stdin")
    ap.add_argument("--files", nargs="+", type=Path, help="check whole files")
    args = ap.parse_args()

    if args.hook:
        try:
            hits = hook_hits(json.load(sys.stdin))
        except json.JSONDecodeError, OSError, UnicodeDecodeError:
            return 0
        if hits:
            shown = hits[:MAX_SHOWN] + ([] if len(hits) <= MAX_SHOWN else [f"... and {len(hits) - MAX_SHOWN} more"])
            print("Writing tics in the text just written (see the text-lint skill):", file=sys.stderr)
            print("\n".join(f"  {h}" for h in shown), file=sys.stderr)
            print(f"Rephrase them, or mark a deliberate use with {OPT_OUT!r} on the line.", file=sys.stderr)
            return 2
        return 0

    if args.files:
        hits = [h for p in args.files for h in check(p.as_posix(), p.read_text())]
    elif args.base:
        hits = branch_hits(args.base)
    else:
        ap.error("give a base ref, --files, or --hook")
    for h in hits:
        print(h)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
