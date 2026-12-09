"""The anchor and anti terms at the mid-block states as well as between blocks.

Each block of nGPT takes two residual steps: the attention writes to the stream, then the MLP of the same block reads
it and writes again (`sca.model.ngpt.Block`). The anchored step (`sca.anchoring.make_anchored_train_step`) reads the
slices between blocks only, so nothing in training sees the state between a block's attention and its MLP (the
mid-block state). The mid-block-edit experiment found that the attention of block 1 writes about as much e₁ there on
the other ops as on `difference`, so an edit or a weight ablation that reaches the mid-block states acts on every op.

This module is the anchored step with the mid-block states exposed (`stream_mid_and_logits`) and both terms able to
act on them: the anti term with a weight of its own at each mid-block state, and the pull pooled over chosen mid-block
states beside the slices it already pools. It is a separate module so that the anchored step, and every result it has
trained, stays as it is.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PyTree

from sca.anchoring import ANCHOR_AXES, _check_step_options, _take_slices, anti_subspace_term, pooled_anchor_term
from sca.model import NGPT
from sca.training.loop import cross_entropy


def stream_mid_and_logits(
    model: NGPT, idx: Int[Array, "B T"]
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "L B T C"], Float[Array, "B T V"]]:
    """`NGPT.stream_and_logits` with the mid-block states beside it: the state after each block's attention step and
    before its MLP, one per block (block 1 first). Blocks stay gradient-checkpointed, and the between-block slices and
    logits are those of `stream_and_logits`, value for value.
    """
    x = model.embed(idx)
    states, mids = [x], []
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)

    def run(block, h):
        m = block._step(h, block.attn(h, enc, allowed), block.s_attn)
        return block._step(m, block.mlp(m), block.s_mlp), m

    run_block = eqx.filter_checkpoint(run)
    for block in model.transformer.blocks:
        x, m = run_block(block, x)
        states.append(x)
        mids.append(m)
    return jnp.stack(states), jnp.stack(mids), (x @ model.transformer.readout.T) * model.s_z()


def mid_holds(holds: tuple[float, ...]) -> tuple[float, ...]:
    """Anti-term holds for the mid-block states from the holds of the slices around them: block *b*'s mid-block state
    lies between slices *b* − 1 and *b*, so it takes the mean of their holds (the falloff is a straight line over the
    slices, so this is the same line at *b* − ½). *holds* has one entry per slice, the embedding first.
    """
    return tuple((holds[b - 1] + holds[b]) / 2 for b in range(1, len(holds)))


def make_midblock_train_step(
    optimizer: optax.GradientTransformation,
    tau: float,
    n_lines: int,
    n_layer: int,
    slices: tuple[int, ...] | None = None,
    anti_slices: tuple[int, ...] | None = None,
    axes: tuple[int, ...] = ANCHOR_AXES,
    pool_slices: bool = False,
    slice_tau: float | None = None,
    scheduled_tau: bool = False,
    mid_pull: tuple[int, ...] = (),
    mid_anti: bool = True,
):
    """Build a jitted training step: cross-entropy, the pooled anchor term, and the anti term with per-slice weights,
    each able to act on the mid-block states.

    The options are the anchored step's (`make_anchored_train_step`) for a pooled pull. The call shape is the spared
    step's (`sca.sparing.make_spared_train_step`), `(model, opt_state, x, y, mask, line_id, weight, anti_weight,
    line_w, spare, taus)`, so `sca.compute.training._scanned` drives it unchanged; *spare* is accepted and ignored.

    *anti_weight* is a vector: one weight per slice of *anti_slices* (in slice order), then, with *mid_anti*, one per
    mid-block state (block 1 first). Each slice's mean of cos² is weighted and divided by the count of between-block
    slices the term acts on, as `anti_subspace_term` does, so the between-block part of the term is the anchored
    step's at the same weights and each mid-block state adds a term of the same form on top.

    *mid_pull* names blocks (from 1) whose mid-block states join the slices the pull pools over, after them. It needs
    *pool_slices*, since a pull per slice would take a mean over the mid-block states and change the weight of the
    rest. Empty, the pull is the anchored step's.

    The returned anti reading is the unweighted mean of cos² over the between-block slices, as the anchored step
    returns it, so trajectories stay comparable; the mid-block alignment is the caller's to record.
    """
    _check_step_options(tau, n_lines, slices, anti_slices, pool_slices, slice_tau, None, scheduled_tau)
    if mid_pull and not pool_slices:
        raise ValueError("mid_pull needs pool_slices, so the mid-block states join one pool with the slices")
    if not set(mid_pull) <= set(range(1, n_layer + 1)):
        raise ValueError(f"mid_pull names blocks 1 to {n_layer}, got {mid_pull}")
    sel = None if slices is None else tuple(sorted(set(slices)))
    anti_sel = sel if anti_slices is None else tuple(sorted(set(anti_slices)))
    mid_sel = tuple(b - 1 for b in sorted(set(mid_pull)))

    @eqx.filter_jit
    def train_step(
        model: NGPT,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        weight: Float[Array, ""],
        anti_weight: Float[Array, " S"],
        line_w: Float[Array, "B N"] | None = None,
        spare: Float[Array, "B T"] | None = None,
        taus: Float[Array, " 2"] | None = None,
    ) -> tuple[NGPT, PyTree, Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
        del spare
        if scheduled_tau != (taus is not None):
            raise ValueError("pass taus exactly when the step was built with scheduled_tau")
        slice_tau_now = slice_tau if taus is None or slice_tau is None else taus[1]

        def loss_fn(model: NGPT):
            states, mids, logits = stream_mid_and_logits(model, x)
            live = (x != 0).astype(states.dtype)
            task = cross_entropy(logits, y)
            pulled = _take_slices(states, sel)
            if mid_sel:
                pulled = jnp.concatenate([pulled, jnp.stack([mids[i] for i in mid_sel])])
            anchor = pooled_anchor_term(
                pulled,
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
            n_between = repelled.shape[0]
            anti = anti_subspace_term(repelled, live, axes)
            weighted = anti_subspace_term(repelled, live, axes, slice_w=anti_weight[:n_between])
            if mid_anti:
                # `anti_subspace_term` divides by the count of slices it is given; rescale to the between-block count
                # so each mid-block state's weight means what a slice's does.
                scale = mids.shape[0] / n_between
                weighted = weighted + scale * anti_subspace_term(mids, live, axes, slice_w=anti_weight[n_between:])
            return task + weight * anchor + weighted, (task, anchor, anti)

        (_, (task, anchor, anti)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        model = model.normalize_weights()
        return model, opt_state, task, anchor, anti

    return train_step
