---
status: open
tags: [publishing, reports]
opened: 2026-12-29
---
# Open a report at a figure from the index lightbox

The index pages show each report as a strip of thumbnails, and clicking one opens the full-size figure in the lightbox (`src/mini/lightbox.js`). From there a reader can step through the strip, but the only way into the report is the report link beside the strip, which opens at the top. A button in the lightbox that opens the report scrolled to the figure on show would let someone go from a figure that caught their eye to the text around it in one step.

The report page needs something to scroll to. Figures have no `id` today, so the build would need to give each one a stable anchor (from its asset stem, which `report_figures` already reads), and the strip would need each thumbnail to name its report URL with that fragment. On a report page the lightbox already has a "Go to figure" button that closes the panel and scrolls the page; on an index page the same button could navigate to the report instead.
