---
status: done
tags: [anchoring, D2.3]
opened: 2026-12-17
closed: 2026-12-23
---
# The anchor with the embedding table held off e₁

The masking scout (E13, E14) found that a syntax token embedding starts with a small chance component on e₁ at initialization (about ±0.12 in 64 dimensions), and that gradient routing grows it into a latch. Holding every token embedding at zero on e₁, from initialization on, removed the latch (`RouteSpec.clean_embedding`; `clean_embedding_rows` does the same for the anchor).

The anchor keeps the table off the axis with its anti term, which acts on the embedding slice from the first step and is strongest there. Would the anchor do as well, or better, with the table held off e₁ as a hard constraint? If so, the anti term might be weaker, or need less of its falloff with depth, since part of what it does now is hold the token embeddings off the axis. A first step: the recipe of record with the table held at zero on e₁, at the stored seeds, with the anti weights as they are and with a flat, weaker anti term; compare removal, spill, and the lean of the color embeddings (the embedding-lean experiment).

## Notes

**2026-12-22, housekeeping** — Two earlier runs held the table off e₁ under the anchor, so a first step could start from them. The late-pull experiment (`docs/m2/late-pull/`) has a `deep-clean` arm that zeroes the e₁ component of every embedding after each step, with the pull on blocks 2 to 4 only and the anti term on every slice. There the spill of the full edit fell to about the selectivity criterion, with removal and the task as before, and in its E4 the anti hold changed the spill less than in `deep`. Its `whole` arm is the recipe of record at the same seeds, so a run with the pull on every slice and the table held off e₁ would pair with it. Before the in-context grammar, ex-2.2.7 ran `syntax-off-axis` (stored as `rows-clean`), which held only the syntax embeddings off e₁.

**2026-12-23** — Closed without a run. The earlier runs above already show that a hard constraint on the table helps the anchor, and the recipe of record keeps the anti term alone to stay simple. The routing threads (mask push, update mask) already hold the table off e₁ as part of their base, so the constraint gets tested there as D2.3 needs it.
