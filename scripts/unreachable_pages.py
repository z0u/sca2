#!/usr/bin/env python
"""Name every site page that no chain of links reaches from the index.

The site has one way in, `docs/index.md`, and readers move on by following links. A page nothing links to is still built and served, but nobody finds it unless they already have its URL: the GR comparison plan sat in a PR preview at `m2/d2.3/gr-comparison.html` with nothing pointing at it. This check makes that loud in the PR that adds the page, where linking it is a one-line fix.

A page is what the site renders: each Markdown file under `docs/` but a `README.md`, and each report (`mini.reports.reports`). Starting from the roots, it follows the relative links in each page's source: `[text](target)` in Markdown, and the same inside a report's prose strings. A target resolves the way the site build resolves it (`build_site.LinkResolver`): a report's `.py`, its directory (`../ex-2.1.1/`) or its key (as `mini.reports.export_key` names it, but relative to the *docs* given, so a test can use its own tree), a Markdown page by `.md` or by its rendered `.html`, and a root-absolute `/docs/...` against the repository root. External links, fragments alone, and source files that aren't pages are ignored.

The glossary is a root too: every report's margin notes link it, but the build writes those links, so they aren't in any source.
"""

import argparse
import re
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

from mini.reports import reports

ROOT = Path(__file__).parent.parent.resolve()
DOCS = ROOT / "docs"

ROOTS = ("index.md", "glossary.md")
"""Docs-relative pages a reader reaches without a written link: the site's front page, and the glossary every report's margin notes link."""

LINK = re.compile(r"\]\(\s*(?:<([^>]+)>|([^)\s]+))")
"""The target of a Markdown link or image, `[text](target)` or `[text](<target>)`; a title after the target is left off."""


def pages(docs: Path) -> dict[str, Path]:
    """Every page the site renders, by each docs-relative name a link may use for it."""
    names: dict[str, Path] = {}
    for md in docs.rglob("*.md"):
        if md.name == "README.md":
            continue
        rel = md.relative_to(docs).as_posix()
        names[rel] = md
        names[PurePosixPath(rel).with_suffix(".html").as_posix()] = md
        names[PurePosixPath(rel).with_suffix("").as_posix()] = md  # the folder URL that redirects to it
    for report in reports(docs):
        rel = report.relative_to(docs)
        key = rel.parent if rel.stem == "report" and rel.parent != Path(".") else rel.with_suffix("")
        for name in (rel.as_posix(), rel.with_suffix(".md").as_posix(), key.as_posix(), f"{key.as_posix()}/index.html"):
            names[name] = report
    return names


def targets(page: Path, docs: Path) -> list[str]:
    """The docs-relative names *page* links to, normalized (no fragment, query or trailing slash); external and out-of-tree links left out."""
    found = []
    for angled, bare in LINK.findall(page.read_text("utf-8", errors="ignore")):
        raw = angled or bare
        target = unquote(raw.split("#", 1)[0].split("?", 1)[0])
        if not target or re.match(r"^[a-z][a-z0-9+.-]*:", target):
            continue
        path = (docs.parent / target.lstrip("/")) if target.startswith("/") else (page.parent / target)
        try:
            rel = path.resolve().relative_to(docs.resolve()).as_posix()
        except ValueError:
            continue
        found.append(rel.rstrip("/"))
    return found


def unreachable(docs: Path = DOCS) -> list[Path]:
    """The pages under *docs* that no chain of links reaches from :data:`ROOTS`, sorted."""
    names = pages(docs)
    every = set(names.values())
    seen: set[Path] = set()
    todo = [names[r] for r in ROOTS if r in names]
    while todo:
        page = todo.pop()
        if page in seen:
            continue
        seen.add(page)
        todo += [names[t] for t in targets(page, docs) if t in names]
    return sorted(every - seen)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    orphans = unreachable()
    if not orphans:
        return
    for page in orphans:
        print(f"{page.relative_to(ROOT)}: no chain of links reaches this page from docs/index.md", file=sys.stderr)
    print(
        "Link each page from the index, or from a page the index reaches (a design doc from its deliverable's entry, a report from its experiment list).",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    main()
