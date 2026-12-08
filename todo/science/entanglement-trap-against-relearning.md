---
status: open
tags: [D2.3, anchoring, intervention]
opened: 2026-12-04
---
# An entanglement trap to resist relearning after an edit

Robust unlearning, where an edited model can't relearn the removed concept from a little fine-tuning, may be close to impossible in general. It asks a generalist to be bad at learning one subfield, and the SGTM and gradient routing papers both show relearning that is slowed rather than prevented. One way around that would be to design the model so that relearning is expensive: an engineered circuit that "traps" a fine-tune. For example, the concept could be entangled after the edit with something the model needs, so that bringing the concept back would mean rearranging latent space rather than refilling one direction.

Removing a concept leaves a gap at three levels, and each suggests a different route back:

- **Geometry**: with SCA, the ablated direction is a hole in latent space, a reserved direction with nothing on it. It may make the edit conspicuous, since someone inspecting the model with interpretability tools could notice an empty direction.
- **Circuits**: the downstream circuits that read the concept are still there, connected to nothing. Relearning only has to put the feature back somewhere those circuits can read it, so it can reuse them, and it need not use the old direction (though that direction and the weights that wrote to it are spare capacity, so it might).
- **Knowledge**: the concept may be easy to infer from what the model kept, as with `difference` and the other ops. A fine-tune can rebuild it from related retain knowledge even if no circuit is left over.

This may explain why distillation (Lee et al., 2025, "Distillation robustifies unlearning") resists relearning better than an edit: the student builds latent space from scratch, so the hole in the geometry never exists and the orphaned circuits are never learned. The knowledge-level gap would remain. So the questions are: how visible is the empty direction, does relearning reuse the old circuits (and the old direction), and can a trap be designed that makes each route costly?

This bears on D2.3 because the asymmetrical edit also designs circuits around the anchored concept. A relearning test for an edit to the states (as opposed to deleted weights) is still open in the GR comparison plan, and would be needed here too.
