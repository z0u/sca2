---
status: open
tags: [D2.3, anchoring, training]
opened: 2026-12-05
---
# Give lightness its own axis, to speed the HSV rise and keep it off e₁

Two problems may share a cause. The model learns the three HSV ops in a second rise after a plateau, and on some seeds that rise comes late: in [ex-2.2.23](/docs/m2/ex-2.2.23/report.py), two of five anchored runs missed it at 200 epochs and no control did, though every run made it by 400. And the edit spills onto the lightness-related ops because every anchored run puts lightness onto e₁ in the color embedding table ([embedding-lean](/docs/m2/embedding-lean/report.py)).

The HSV ops need each color's hue, saturation and value, which aren't linear in RGB, so the plateau may be the time it takes those features to form. A post on gradient routing in GRAFT ([Gradient Routing Creates a Headstart](https://www.lesswrong.com/posts/e3CKvARMn9ra8Ba6M/gradient-routing-creates-a-headstart)) found that, without routing, a behavior lands in whichever module gets a headstart from its random starting weights or from learning faster. Lightness may land on e₁ for a similar reason: the anchor gives e₁ a headstart, and lightness is a cheap stand-in for `difference` at the embedding.

Two ways to change where lightness lands, from simplest:

- Zero the e₁ component of the embedding table at initialization, so no color starts with a random lean along e₁. The weights still get gradients, so this only removes the headstart from the starting weights; [ex-2.2.7](/docs/m2/ex-2.2.7/report.py) tried a hard version (`clean_embedding_rows` after every step, non-color rows only). It costs one line and could run first.
- Anchor lightness to an axis of its own (e₂, say) with a pull on the color embeddings. The labels are free, since every color token's HSV is known. This might shorten the plateau as well as keep lightness off e₁, and it would show SCA used to build something rather than to remove it.

Check first whether the recipe of record still has late risers at all: the [fixed-confirm](/docs/m2/fixed-confirm/report.py) runs (seeds 712–719) record per-op scores along training, so that is an analysis of stored trajectories. Gradient routing is a third option (route the gradients of HSV contexts into a reserved region), but it gives the skill a place without the features, so it seems less likely to help.

Related: [anchor-the-not-difference-end-of-the-arc](./anchor-the-not-difference-end-of-the-arc.md), which also proposes a second anchored axis.
