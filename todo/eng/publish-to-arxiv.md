---
status: open
tags: [publishing, lit, D2.2]
opened: 2026-12-09
---
# Produce an arXiv version of a post

A paper version of the D2.2 work for arXiv is under consideration. arXiv wants TeX source for a paper made with TeX, so this needs a path from our pages to a LaTeX project: the opposite direction to [paper-converter](./paper-converter.md).

Others have built most of this. Before writing anything, it's worth comparing a few existing routes:

- Pandoc from the woven Markdown (`.mini/lit/<key>/index.md`) to LaTeX, with an arXiv-style template. This is the closest fit to what `mini.lit` already produces.
- MyST Markdown (`mystmd`), which exports to LaTeX and PDF through templates, including arXiv ones.
- Quarto, which also has arXiv templates, though its Markdown dialect differs from ours.

A post written for LessWrong won't convert straight into a paper. The likely workflow is to draft the paper in Markdown or a Claude Doc, convert it to LaTeX once, then polish and submit the LaTeX. So the tool only needs a good first conversion, and editorial questions such as what margin notes become are settled while drafting.

The parts likely to need work in the conversion:

- Figures written as HTML or SVG (the interactive equation widget, `table_html` and `cell_html` tables, smooth-step charts) need static PDF or PNG versions and LaTeX tables.
- Links to other reports become citations, or links to the published site snapshot (`v/d2.2`).
- The arXiv front matter (abstract, authors, categories) and a bibliography file.

A small spike on one report page would show which route needs the least custom code.
