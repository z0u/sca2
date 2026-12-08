---
status: open
tags: [print, glossary]
opened: 2026-12-04
---
# Print a page without the shared glossary

`./go render` applies the shared glossary (`docs/glossary.md`, through `mini.lit.notes`) to every page it weaves, including a Markdown page from outside `docs/`. That suits our own drafts, but a third-party paper printed this way picks up our definitions: in the print of the gradient routing paper, the paper's own use of "alignment" got our margin note "How far a state points along e₁…", and the SGTM print had the same note. A reader could take it for the authors' text.

A page could opt out, either with a front-matter key (`glossary: off`) or with a `./go render` flag, so that a paper converted from arXiv (`tools/arxiv-print/` in the project's shared folder) prints with its local terms only. Pages outside `docs/` could also default to no shared glossary, since they are not ours to annotate; that may be the simpler rule, as long as our own drafts in the shared folder can still turn it on.

Related: [break-long-sections-at-subsections](./break-long-sections-at-subsections.md), the other change that the paper prints asked for.
