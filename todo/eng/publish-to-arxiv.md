---
status: open
tags: [publishing, lit, D2.2]
opened: 2026-12-09
---
# Produce an arXiv version of a post

A version of the D2.2 post for arXiv is under consideration. arXiv wants TeX source for a paper made with TeX, so this needs a path from our pages to a LaTeX project: the opposite direction to [paper-converter](./paper-converter.md).

Others have built most of this. Before writing anything, it's worth comparing a few existing routes:

- Pandoc from the woven Markdown (`.mini/lit/<key>/index.md`) to LaTeX, with an arXiv-style template. This is the closest fit to what `mini.lit` already produces.
- MyST Markdown (`mystmd`), which exports to LaTeX and PDF through templates, including arXiv ones.
- Quarto, which also has arXiv templates, though its Markdown dialect differs from ours.

The parts likely to need work, whichever route is chosen:

- Figures written as HTML or SVG (the interactive equation widget, `table_html` and `cell_html` tables, smooth-step charts) need static PDF or PNG versions and LaTeX tables.
- Margin notes from the glossary have no direct LaTeX equivalent. They could become footnotes, `\marginpar`, or a glossary section.
- Links to other reports become citations, or links to the published site snapshot (`v/d2.2`).
- The post itself was written on LessWrong, so its final text may differ from the report pages, and it will need the arXiv-specific front matter (abstract, authors, categories).

A small spike on one report page would show which route needs the least custom code, before committing to the whole post.
