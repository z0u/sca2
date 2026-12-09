---
status: open
tags: [tooling, lit, print, mini]
opened: 2026-12-09
---
# Bring the arXiv paper converter into the repo

Papers from related work get printed for review on paper, as with the gradient routing and SGTM prints. The converter that makes them lives outside the repo, in the project's shared folder (`tools/arxiv-print/`). It has two scripts of about 190 lines in all. `texnum.py` inlines `\input` files and numbers sections, figures, tables, and cross-references. `tex2md.py` cuts the body out of the TeX source (from `\begin{document}` to the bibliography), runs pandoc to get Markdown, converts PDF figures to PNG with `pdftoppm`, and adjusts the math for KaTeX. The result is a `paper.md` that `./go render` prints like any other page. Since [print-without-the-shared-glossary](./print-without-the-shared-glossary.md), a page outside `docs/` gets no shared glossary, so the converted paper needs no extra key.

It would be useful as a command here first, something like `./go paper <arxiv-id> -o <dir>`, and later in the `mini` library beside `mini.lit` and the print pipeline, once it has handled three or four papers.

## What it needs

- Fetch the source from the arXiv e-print endpoint given an id, instead of taking a downloaded tree. Read the title and authors from the source or the arXiv API, instead of six positional arguments.
- Lean on pandoc more than on regex. The current scripts pull the body out and resolve numbering with regular expressions before pandoc sees the text, which suits the two papers they have seen but will need a fix for each new paper's macros. Pandoc can read the whole document, preamble included, and expand simple `\newcommand` macros itself. Numbering could come from `--number-sections` and the pandoc-crossref filter, and a short Lua filter could drop the appendices and bibliography. It's worth trying that first and keeping regex only for what pandoc gets wrong.
- Say clearly when `pandoc` or `pdftoppm` (poppler) is missing, since uv can't install them. Our containers have both; a `mini` user may not.
- A test on a tiny TeX fixture covering section and figure numbering, a cross-reference, a macro, and a PDF figure.

Related: [publish-to-arxiv](./publish-to-arxiv.md), the opposite direction.
