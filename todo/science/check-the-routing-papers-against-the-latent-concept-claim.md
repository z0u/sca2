---
status: open
priority: high
tags: [routing, D2.3, writing]
opened: 2026-12-18
---
# Check the gradient routing and SGTM papers against what the scout says of them

The Discussion of the masking scout, and the notes for the D2.3 write-up in `docs/m2/d2.3/gr-comparison.md`, say three things about the two papers from memory. Each needs checking against the paper before a post or a comparison cites it.

- How the mask is keyed in each test (a class, a set of tokens, a label on a document, an episode type), and whether any test has a concept that no token or position marks. A document label is closer to our latent op than a token set; say how the papers place the mask within such a document (the whole of it, or per token by frequency).
- What each paper claims about unlabelled data being drawn into the routed parts (absorption), and at which label rates it was shown. The scout saw it for SGTM at 1 label in 2, and saw the stream mask lose removal at 1 in 10 and 1 in 50.
- What "label rate" means in each paper, and whether it matches our 1 in N of the concept contexts. SGTM also reports on wrong labels.

Papers: Cloud et al. 2024 (arXiv 2410.04332) and Shilov, Cloud et al. 2025 (arXiv 2512.05648).
