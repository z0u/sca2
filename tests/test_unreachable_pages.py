"""The reachability check: does it follow every way a page links another, and name the pages no chain of links reaches?"""

from pathlib import Path

from tests.conftest import load_script

unreachable_pages = load_script("unreachable_pages")

REPORT = "# title: {title}\n'''\n{prose}\n'''\n"


def write(docs: Path, rel: str, text: str) -> None:
    path = docs / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def orphans(docs: Path) -> list[str]:
    return [p.relative_to(docs).as_posix() for p in unreachable_pages.unreachable(docs)]


def test_every_kind_of_link_the_site_resolves_is_followed(tmp_path: Path):
    """The index links a report by its script and a design doc by its rendered name; the report links the next by its folder and a page by its folder URL; that page links one more from the repository root."""
    docs = tmp_path / "docs"
    write(docs, "index.md", "[a](./m2/a/report.py) and [plan](m2/plan.html#goals)\n")
    write(docs, "m2/plan.md", "Plan.\n")
    write(docs, "m2/a/report.py", REPORT.format(title="A", prose="See [b](../b/) and [notes](../notes/)."))
    write(docs, "m2/b/report.py", REPORT.format(title="B", prose="Nothing further."))
    write(docs, "m2/notes.md", "See [the deeper note](</docs/m2/deep note.md>).\n")
    write(docs, "m2/deep note.md", "Deep.\n")
    assert orphans(docs) == []


def test_a_page_nothing_links_to_is_named(tmp_path: Path):
    """A link to a source file, an external URL, or a fragment alone reaches nothing; the docs README and a source-only script aren't pages; the glossary is reached without a link."""
    docs = tmp_path / "docs"
    write(docs, "index.md", "[code](./m2/a/experiment.py), [web](https://example.com/m2/b/), [here](#top)\n")
    write(docs, "glossary.md", "Terms.\n")
    write(docs, "README.md", "Not a page.\n")
    write(docs, "m2/a/experiment.py", "x = 1\n")
    write(docs, "m2/a/report.py", REPORT.format(title="A", prose="Orphaned."))
    write(docs, "m2/b/plan.md", "Orphaned too.\n")
    write(docs, "m2/c/example.py", "# title: Example\n# mini:source-only\nx = 1\n")
    assert orphans(docs) == ["m2/a/report.py", "m2/b/plan.md"]
