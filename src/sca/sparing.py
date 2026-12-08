"""The anchor with its anti term spared on chosen contexts.

Under a fixed label draw the pull reaches a few `difference` contexts and the anti term presses e₁ down on every other
position, the unlabelled `difference` contexts included, for the whole run. The two terms then act on disjoint sets of
contexts, and the writer can satisfy both at once by telling the labelled contexts apart instead of writing the op
onto e₁ wherever it appears (the fixed-labels runs put more e₁ on their labelled contexts than on the rest). This
module is the anchored step (`sca.anchoring.make_anchored_train_step`) with one addition: a per-position weight on
the anti term, so chosen contexts can be left out of it. Which contexts are spared is the caller's: every true
`difference` context (an oracle, to see whether the lever works at all), or a set the model's own judgement picks.

It is a separate module so that the anchored step, and every result it has trained, stays as it is.
"""

from __future__ import annotations

import equinox as eqx
import numpy as np
import optax
from jaxtyping import Array, Float, Int, PyTree

from sca.anchoring import (
    ANCHOR_AXES,
    _check_step_options,
    _take_slices,
    anti_subspace_term,
    pooled_anchor_term,
)
from sca.model import LanguageModel
from sca.training.loop import cross_entropy


def spare_draw(context_op: np.ndarray, anchored_op_id: int) -> np.ndarray:
    """The oracle's spared set: every context whose op is the anchored one, indexed like *context_op*."""
    return context_op == anchored_op_id


def make_spared_train_step(
    optimizer: optax.GradientTransformation,
    tau: float,
    n_lines: int,
    slices: tuple[int, ...] | None = None,
    anti_slices: tuple[int, ...] | None = None,
    axes: tuple[int, ...] = ANCHOR_AXES,
    pool_slices: bool = False,
    slice_tau: float | None = None,
    scheduled_tau: bool = False,
):
    """Build a jitted training step: cross-entropy, the pooled anchor term, and the anti term weighted per position.

    The options are the anchored step's (`make_anchored_train_step`): a pooled pull at *tau* over *slices*, the anti
    term over *anti_slices* (the same set by default), an optional pool over slices at *slice_tau*, and a scheduled
    temperature. The call shape is the anchored step's with the spared mask in place of its `pool` argument:
    `(model, opt_state, x, y, mask, line_id, weight, anti_weight, line_w, spare, taus)`, so
    `sca.compute.training._scanned` drives it unchanged.

    *spare* is 1 at every position of a spared context and 0 elsewhere. The anti term's mean runs over the live
    positions that are not spared (`anti_subspace_term` with `live × (1 − spare)`), so sparing a context takes it out
    of the term altogether rather than leaving it in the mean at weight zero. With *spare* all zeros the step is the
    anchored step, value for value. The returned anti reading is the term as trained, over the unspared positions.
    """
    _check_step_options(tau, n_lines, slices, anti_slices, pool_slices, slice_tau, None, scheduled_tau)
    sel = None if slices is None else tuple(sorted(set(slices)))
    anti_sel = sel if anti_slices is None else tuple(sorted(set(anti_slices)))

    @eqx.filter_jit
    def train_step(
        model: LanguageModel,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        weight: Float[Array, ""],
        anti_weight: Float[Array, ""] | Float[Array, " S"],
        line_w: Float[Array, "B N"] | None = None,
        spare: Float[Array, "B T"] | None = None,
        taus: Float[Array, " 2"] | None = None,
    ) -> tuple[LanguageModel, PyTree, Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
        if scheduled_tau != (taus is not None):
            raise ValueError("pass taus exactly when the step was built with scheduled_tau")
        slice_tau_now = slice_tau if taus is None or slice_tau is None else taus[1]

        def loss_fn(model: LanguageModel):
            states, logits = model.stream_and_logits(x)
            live = (x != 0).astype(states.dtype)
            kept = live if spare is None else live * (1.0 - spare)
            task = cross_entropy(logits, y)
            anchor = pooled_anchor_term(
                _take_slices(states, sel),
                mask,
                line_id,
                n_lines,
                tau if taus is None else taus[0],
                axes,
                line_w,
                None,
                None,
                pool_slices,
                slice_tau_now,
                None,
            )
            repelled = _take_slices(states, anti_sel)
            anti = anti_subspace_term(repelled, kept, axes)
            if anti_weight.ndim == 0:
                return task + weight * anchor + anti_weight * anti, (task, anchor, anti)
            weighted = anti_subspace_term(repelled, kept, axes, slice_w=anti_weight)
            return task + weight * anchor + weighted, (task, anchor, anti)

        (_, (task, anchor, anti)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        model = model.normalize_weights()
        return model, opt_state, task, anchor, anti

    return train_step
