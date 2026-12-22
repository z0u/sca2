"""Gradient routing on the residual stream, and SGTM's set-aside heads and units.

Two ways to localize a concept with a mask on the backward pass in place of a term in the loss, built to be compared with concept anchoring (`sca.anchoring`) on the same batches and labels.

- **GR on e₁** (`RouteSpec`, `make_routed_train_step`): the anchor with its two terms swapped for gradient masks. On a labelled context the gradient that flows back through the stream at the pulled slices keeps only its e₁ component, so what that context teaches the earlier blocks to write, they write onto e₁ (Cloud et al. 2024, the stream form of their California experiment). On every context the gradient through e₁ is scaled by `1 − push`: zero stops other contexts from teaching the blocks to write e₁, and a push above 1 sends them the other way, as a negative mask weight does in their Expand-Route-Ablate runs. Removal is the anchor's own edit.
- **SGTM** (Shilov, Cloud et al. 2025; `SetAside`, `make_sgtm_train_step`, `remove_set_aside`): one or more heads and a few MLP units in every block are set aside for the concept. A context labelled with it updates only those parameters; a context labelled as not having it runs with them switched off in the forward pass; every other context trains as usual. Removal switches them off for good.
- **The labels** (`sample_routed_batches`): the batches and concept labels of `sample_anchored_batches` at the same seed, draw for draw, with a second mask of the contexts labelled as not having the concept, from a draw fixed for the run.

A mask changes nothing in the forward pass, so every step here computes the same loss as the plain step; only where the update goes differs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, Bool, Float, Int, PyTree

from sca.anchoring import (
    ANCHOR_AXES,
    AnchorSpec,
    Crop,
    LabelSpec,
    _context_mask,
    _line_weights,
    _take_slices,
    anti_subspace_term,
    axes_alignment,
    clean_embedding_rows,
    pooled_anchor_term,
)
from sca.config import DataConfig, ModelConfig
from sca.model.ngpt import NGPT, Block, CausalSelfAttention
from sca.model._shared import merge_heads, normalize, split_heads
from sca.training.loop import cross_entropy

# =============================================================================================
# Gradient masks on the stream
# =============================================================================================


def route_gradient(x: Float[Array, "..."], m: Float[Array, "..."]) -> Float[Array, "..."]:
    """*x* unchanged in the forward pass; its gradient multiplied by *m* in the backward pass.

    The forward value is `x + 0`, the same bits as *x*, where `m·x + (1 − m)·stop_gradient(x)` would round. The
    gradient of `x − stop_gradient(x)` is 1, so the cotangent that reaches *x* is `1 + (m − 1) = m`.
    """
    return x + (x - jax.lax.stop_gradient(x)) * (m - 1.0)


@jax.custom_vjp
def mute_outward(x: Float[Array, "..."], w: Float[Array, "..."]) -> Float[Array, "..."]:
    """*x* unchanged in the forward pass; in the backward pass, each component of its gradient that points away from
    zero is multiplied by *w*, and the rest passes whole.

    A component points away from zero when a descent step along it would grow the size of that component of *x*:
    the step is the negative gradient, so that is where the gradient and *x* have opposite signs.
    """
    return x


def _mute_outward_fwd(x, w):
    return x, (x, w)


def _mute_outward_bwd(res, g):
    x, w = res
    return jnp.where(g * x < 0, g * w, g), jnp.zeros_like(w)


mute_outward.defvjp(_mute_outward_fwd, _mute_outward_bwd)


def stream_and_logits_routed(
    model: NGPT,
    idx: Int[Array, "B T"],
    masks: Float[Array, "L1 B T C"],
    outward: Float[Array, "L1 B T C"] | None = None,
    block_local: bool = False,
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "B T V"]]:
    """`NGPT.stream_and_logits` with a gradient mask on the state at every slice (`route_gradient`).

    The forward pass is the same as the model's own, value for value: the masks act only on the way back. A mask of
    ones everywhere is the plain gradient. *outward*, when given, scales only the components of the gradient that
    point away from zero (`mute_outward`), after *masks*.

    Under *block_local* the masks at slice *i + 1* reach only the parameters of block *i*, the block that writes
    that slice, and the gradient passed back to the block's input is plain (`RouteSpec.block_local`).
    """

    def route(h, i):
        h = route_gradient(h, masks[i])
        return h if outward is None else mute_outward(h, outward[i])

    x = route(model.embed(idx), 0)
    states = [x]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)
    run_block = eqx.filter_checkpoint(lambda block, h: block(h, enc, allowed))
    for i, block in enumerate(model.transformer.blocks):
        if block_local:
            # Two copies of the block: one reaches the parameters through the masks, the other reaches the input
            # with the plain gradient. The second adds exactly zero in the forward pass.
            to_params = route(run_block(block, jax.lax.stop_gradient(x)), i + 1)
            to_input = run_block(_stop_params(block), x)
            x = to_params + (to_input - jax.lax.stop_gradient(to_input))
        else:
            x = route(run_block(block, x), i + 1)
        states.append(x)
    return jnp.stack(states), (x @ model.transformer.readout.T) * model.s_z()


def _stop_params(module: PyTree) -> PyTree:
    """*module* with no gradient reaching its arrays."""
    return jax.tree.map(lambda a: jax.lax.stop_gradient(a) if eqx.is_inexact_array(a) else a, module)


@dataclass(frozen=True)
class RouteSpec:
    """GR on e₁: where the masks act, and how the pull mask is shared out over a labelled context.

    *slices* are the slices the pull mask acts on (the anchor's `anchor_slices`), and *push_slices* the ones the
    push acts on (the anchor's anti slices; `None` is every slice). *axes* is the anchored direction, as for the
    anchor.

    *tau* and *slice_tau* focus the pull mask the way the anchor pools its pull. With *tau* set, each labelled
    context shares its e₁ gradient out over its positions by the softmin of `1 − cos` at that temperature (the
    weights `pooled_anchor_term` puts on its positions), scaled so the weights average 1 over the context: positions
    whose state already leans toward e₁ take more of the routed gradient. With *slice_tau* set too, the slices are
    weighted the same way, by the softmin over slices of each slice's pooled `1 − cos`. `None` shares it evenly.
    Focusing reads the stream once more without gradients, so it costs a forward pass.

    *shield_embedding* stops a labelled context from updating the embedding table: its gradient at the embedding
    slice is scaled by `1 − route`, on every component. Without it the table receives, from a labelled context, only
    the gradient that came back along the axes, much of it straight down the residual path onto the axis components
    of the token embeddings.

    *anti_term* makes the push the anchor's own anti-subspace term in the loss (`anti_subspace_term`, weighted per
    slice by the push vector) in place of a mask on the gradient through the axes: the hybrid of the pull mask with
    the anchor's geometric push.

    *reader_mask* limits what a labelled context teaches the readers of the pulled slices (`reader_keep`): its task
    loss updates their input weights only where they read the axes. It is a mask on parameter gradients, as SGTM's
    are, where the pull mask is a mask on the gradient through the states; the two can be used together.
    """

    slices: tuple[int, ...] = (1, 2, 3)
    push_slices: tuple[int, ...] | None = None
    axes: tuple[int, ...] = ANCHOR_AXES
    tau: float | None = None
    slice_tau: float | None = None
    scheduled_focus: bool = False
    """Whether the two focusing temperatures move over training. The step then takes them as an input (`taus`),
    and `tau` and `slice_tau` fix only the form of the focus, so `tau` must be set."""
    focus_selects: bool = False
    """Whether the focus weights decide where the pull mask is on, in place of how the e₁ gradient is shared out.
    Each weight is divided by the largest in its context and slice, and the mask strength at a position is scaled
    by the result: the position that leans most toward e₁ has the whole mask, and a position that leans little
    keeps nearly all of its gradient, off the axes too. The axis components keep their plain gradient everywhere.
    The weights of the slices (`slice_tau`) cancel in the division, so they have no effect here. Needs `tau`."""
    focus_selects_slices: bool = False
    """Under `focus_selects`, divide each weight by the largest in its context over every pulled slice, where the
    default divides slice by slice. The weights of the slices then count: only the slice that leans most toward e₁
    has a position with the whole mask, and a slice with no lean keeps nearly all of its gradient. Needs
    `slice_tau`."""
    focus_abs: bool = False
    """Focus on the size of the alignment in place of its signed value, so that a state along −e₁ can lead its
    context as one along e₁ can. Routing does not set the sign of what it places on the axis."""
    shield_embedding: bool = False
    clean_embedding: bool = False
    """Hold the embedding table off the axis for the whole run: after every step the anchor-axis component of every
    token embedding is zeroed and the embeddings are put back on the sphere (`clean_embedding_rows`).
    `train_routed` does the same to the initial table, so no token embedding ever has a component on the axis."""
    push_outward: bool = False
    """Whether the push turns down only the part of the axis gradient that points away from zero (`mute_outward`),
    so a context keeps the gradient that would move its state toward zero on the axis and loses some of what would
    move it further out. The default turns down the axis gradient whichever way it points."""
    push_unlabelled: bool = False
    """Whether the push acts on the unlabelled contexts alone. By default it turns down the e₁ gradient at every
    position the pull mask leaves partly open, those of labelled contexts included; with this set, a labelled
    context keeps its whole e₁ gradient wherever the pull mask does not act."""
    writer_decay: bool = False
    """Whether the push vector acts as a decay on the writers in place of a mask: after each update, the e₁ rows
    (`axes`) of the output projections of block *b* (attention and MLP), which write slice *b + 1*, are scaled by
    `1 − push[b + 1]`, before the weights are renormalized. It acts on every step whatever the labels; the caller
    scales the push by the learning rate (`train_routed`), as decoupled weight decay is."""
    update_mute: bool = False
    """Whether the push vector mutes the update of the writers in place of the backprop: the task gradient of the
    contexts with no label (`labelled == 0`) is taken apart from that of the labelled ones, and on the e₁ rows of
    the output projections of block *b* its part that would move a weight away from zero (`g · w < 0`) is scaled
    by `1 − push[b + 1]`. The labelled contexts and every other weight keep their whole gradient."""
    block_local: bool = False
    """Whether the masks act on each block's own update alone: the masks at slice *i + 1* (the pull mask, and the
    push or its outward form) scale the gradient that reaches the parameters of block *i*, which writes that slice,
    and the gradient passed back to earlier blocks is plain. The masks then act once on each block, where on the
    backprop the mask at a slice reaches every block before it, compounding with depth. The embedding table keeps
    the mask at slice 0 as before. It costs a second forward pass of each block."""
    anti_term: bool = False
    reader_mask: bool = False


def reader_keep(model: NGPT, spec: RouteSpec) -> PyTree:
    """A pytree like the model's trainable arrays: what a labelled context may update under `spec.reader_mask`.

    It is 1 everywhere except on the input weights of the blocks that read a pulled slice (block *i* reads slice
    *i*): the query, key and value projection of the attention and the up-projection of the MLP, which reads the
    state after the attention step. There it is 1 on the columns that read `spec.axes` and 0 on every other
    column, so a labelled context teaches those readers only how to use the axes.
    """
    params = eqx.filter(model, eqx.is_inexact_array)
    keep = jax.tree.map(jnp.ones_like, params)
    blocks = model.transformer.blocks
    for i in sorted(set(spec.slices)):
        if i >= len(blocks):
            continue
        cols = jnp.zeros(blocks[i].attn.qkv.weight.shape[1]).at[jnp.asarray(spec.axes)].set(1.0)
        keep = eqx.tree_at(
            lambda m, i=i: (m.transformer.blocks[i].attn.qkv.weight, m.transformer.blocks[i].mlp.fc.weight),
            keep,
            (
                jnp.broadcast_to(cols[None, :], blocks[i].attn.qkv.weight.shape),
                jnp.broadcast_to(cols[None, :], blocks[i].mlp.fc.weight.shape),
            ),
        )
    return keep


def _writer_rows(model: PyTree) -> list:
    """The output projections of every block, in block order: attention then MLP."""
    return [w for b in model.transformer.blocks for w in (b.attn.proj.weight, b.mlp.proj.weight)]


def _writer_keep(model: NGPT, push: Float[Array, " L1"]) -> list:
    return [1.0 - push[b + 1] for b in range(len(model.transformer.blocks)) for _ in range(2)]


def decay_writer_rows(model: NGPT, push: Float[Array, " L1"], axes: tuple[int, ...]) -> NGPT:
    """Scale the e₁ rows of the writers of block *b* by `1 − push[b + 1]` (see `RouteSpec.writer_decay`)."""
    rows = jnp.asarray(axes)
    new = [w.at[rows].multiply(k) for w, k in zip(_writer_rows(model), _writer_keep(model, push), strict=True)]
    return eqx.tree_at(_writer_rows, model, new)


def mute_writer_growth(grads: PyTree, model: NGPT, push: Float[Array, " L1"], axes: tuple[int, ...]) -> PyTree:
    """Scale the part of *grads* on the writers' e₁ rows that would move a weight away from zero by
    `1 − push[b + 1]` (see `RouteSpec.update_mute`). *grads* has the structure of the model's trainable arrays.
    """
    rows = jnp.asarray(axes)

    def one(g, w, k):
        gr, wr = g[rows], w[rows]
        return g.at[rows].set(jnp.where(gr * wr < 0, gr * k, gr))

    keep = _writer_keep(model, push)
    new = [one(g, w, k) for g, w, k in zip(_writer_rows(grads), _writer_rows(model), keep, strict=True)]
    return eqx.tree_at(_writer_rows, grads, new)


def _focus_weights(
    cos: Float[Array, "S B T"],
    member: Bool[Array, "B T N"],
    tau: float | Float[Array, ""],
    slice_tau: float | Float[Array, ""] | None,
) -> Float[Array, "S B T"]:
    """The pull mask weight of each labelled position and slice, averaging 1 over each line (see `RouteSpec`).

    *member* says which labelled line each position belongs to. Positions outside every labelled line get 0.
    """
    x = 1.0 - cos  # (S, B, T)
    sel = member[None]  # (1, B, T, N)
    count = member.sum(axis=1)  # (B, N)
    labeled = count > 0
    xw = jnp.where(sel, x[..., None], jnp.inf)  # (S, B, T, N)
    lmin = jnp.where(labeled, xw.min(axis=2), 0.0)  # (S, B, N)
    z = jnp.where(sel, jnp.exp(-(x[..., None] - lmin[:, :, None, :]) / tau), 0.0)  # (S, B, T, N)
    zsum = z.sum(axis=2)  # (S, B, N)
    w_pos = z / jnp.where(labeled, zsum, 1.0)[:, :, None, :] * count[None, :, None, :]  # mean 1 per line and slice
    if slice_tau is None:
        w = w_pos
    else:
        pooled = lmin - tau * jnp.log(jnp.where(labeled, zsum / jnp.maximum(count, 1), 1.0))  # (S, B, N)
        p = jax.nn.softmax(-pooled / slice_tau, axis=0) * cos.shape[0]  # mean 1 over slices
        w = w_pos * p[:, :, None, :]
    return w.sum(axis=-1)  # each position is in one line at most


def routing_masks(
    states: Float[Array, "L1 B T C"],
    labelled: Float[Array, "B T"],
    line_id: Int[Array, "B T"],
    n_lines: int,
    route: Float[Array, ""],
    push: Float[Array, " L1"],
    spec: RouteSpec,
    focus_taus: tuple[Float[Array, ""], Float[Array, ""]] | None = None,
) -> Float[Array, "L1 B T C"]:
    """The gradient mask at every slice, position and component, for GR on e₁.

    *labelled* is the weight of the routing at each position: 1 on a labelled context the crop policy keeps, 0
    elsewhere. *route* is the scheduled strength of the pull mask, from 0 (no routing) to 1 (the gradient off the
    axes removed). At a labelled position of a pulled slice the off-axis components keep `1 − r` of their gradient
    and the axis components `(1 − r)(1 − push) + r·focus`, where `r = route × labelled`; everywhere else the axis
    components keep `1 − push` (on unlabelled contexts alone, under `spec.push_unlabelled`) and the rest all of it.
    *push* has one entry per slice, zero where it does not act.
    *states* are read for focusing only, without gradients. *focus_taus* gives the two focusing temperatures
    (positions, slices) at this step, in place of `spec.tau` and `spec.slice_tau` (`RouteSpec.scheduled_focus`).
    Under `spec.focus_selects` the focus scales `r` at each position and the focus in the formula is 1.
    """
    L1, B, T, C = states.shape
    on_axes = jnp.zeros(C).at[jnp.asarray(spec.axes)].set(1.0)
    pulled = np.zeros(L1, np.float32)
    pulled[list(spec.slices)] = 1.0
    r = route * labelled[None] * jnp.asarray(pulled)[:, None, None]  # (L1, B, T)
    if spec.tau is None:
        focus = jnp.ones((L1, B, T))
    else:
        sel = tuple(sorted(spec.slices))
        cos = axes_alignment(jax.lax.stop_gradient(states[jnp.asarray(sel)]), spec.axes)  # (S, B, T)
        if spec.focus_abs:
            cos = jnp.abs(cos)
        member = (line_id[..., None] == jnp.arange(n_lines)) & (labelled[..., None] > 0)
        tau, slice_tau = (spec.tau, spec.slice_tau) if focus_taus is None else focus_taus
        w = _focus_weights(cos, member, tau, None if spec.slice_tau is None else slice_tau)
        if spec.focus_selects:
            top = jnp.where(member[None], w[..., None], 0.0).max(axis=2)  # (S, B, N): the largest weight of each line
            if spec.focus_selects_slices:
                top = jnp.broadcast_to(top.max(axis=0, keepdims=True), top.shape)
            top_here = (member[None] * top[:, :, None, :]).sum(axis=-1)  # (S, B, T)
            r = r.at[jnp.asarray(sel)].multiply(w / jnp.maximum(top_here, 1e-12))
            focus = jnp.ones((L1, B, T))
        else:
            focus = jnp.ones((L1, B, T)).at[jnp.asarray(sel)].set(w)
    keep = 1.0 - push[:, None, None]  # (L1, 1, 1)
    if spec.push_unlabelled:
        keep = jnp.where(labelled[None] > 0, 1.0, keep)  # (L1, B, T)
    axis_w = (1.0 - r) * keep + r * focus
    off_w = 1.0 - r
    masks = off_w[..., None] * (1.0 - on_axes) + axis_w[..., None] * on_axes
    if spec.shield_embedding:
        masks = masks.at[0].multiply((1.0 - route * labelled)[..., None])
    return masks


def outward_masks(
    push: Float[Array, " L1"], labelled: Float[Array, "B T"], width: int, spec: RouteSpec
) -> Float[Array, "L1 B T C"]:
    """The weights `mute_outward` puts on the gradient at every slice, position and component, for a push under
    `spec.push_outward`: `1 − push` on the axis components (of the unlabelled positions alone, under
    `spec.push_unlabelled`), and 1 everywhere else.
    """
    on_axes = jnp.zeros(width).at[jnp.asarray(spec.axes)].set(1.0)
    open_to = (labelled <= 0) if spec.push_unlabelled else jnp.ones_like(labelled, dtype=bool)
    muted = push[:, None, None] * open_to[None]  # (L1, B, T)
    return 1.0 - muted[..., None] * on_axes


def _join_two_part(g_rest: PyTree, g_lab: PyTree, model: NGPT, spec: RouteSpec, push: Float[Array, " L1"]) -> PyTree:
    """Sum the two parts of the gradient, muting the rest on the writers (`update_mute`) or keeping the labelled part
    off the readers' other input columns (`reader_mask`).
    """
    if spec.update_mute:
        return jax.tree.map(jnp.add, mute_writer_growth(g_rest, model, push, spec.axes), g_lab)
    return jax.tree.map(lambda a, b, k: a + b * k, g_rest, g_lab, reader_keep(model, spec))


def _two_part_grads(model: NGPT, x, y, lab, masks, outward, terms, block_local: bool = False) -> tuple:
    """The gradients of the task loss on the positions weighted by *lab* and on the rest (with the *terms* on the
    states), from one forward pass; also the task loss and the states.
    """
    params, static = eqx.partition(model, eqx.is_inexact_array)
    scored = (y != 0).astype(jnp.float32)
    n = jnp.maximum(jnp.sum(scored), 1.0)
    lab = lab * scored

    def parts(p):
        states, logits = stream_and_logits_routed(eqx.combine(p, static), x, masks, outward, block_local)
        losses = _per_token_ce(logits, y)
        extra = terms(states)
        return (jnp.sum(losses * (scored - lab)) / n + extra, jnp.sum(losses * lab) / n), (states, extra)

    (rest, lab_loss), pullback, (states, extra) = jax.vjp(parts, params, has_aux=True)
    (g_rest,) = pullback((jnp.ones(()), jnp.zeros(())))
    (g_lab,) = pullback((jnp.zeros(()), jnp.ones(())))
    return g_rest, g_lab, rest + lab_loss - extra, states


def make_routed_train_step(  # noqa: C901 — one step with the options of the masks and the terms
    optimizer: optax.GradientTransformation, spec: RouteSpec, n_lines: int, pull: AnchorSpec | None = None
):
    """Build a jitted training step for GR on e₁: cross-entropy alone, with the gradient masked by `routing_masks`.

    The step takes the anchored step's batch, `(x, y, mask, line_id)`, then the scheduled *route* strength and the
    *push* vector (one entry per slice), then the crop policy's line weights and, unused here, the retain mask, so
    `sca.compute.routing.train_routed` drives it and SGTM's step through one loop. It returns the model, the
    optimizer state, the task loss, and two readings with no gradient: the mean `1 − cos` over the labelled
    positions at the pulled slices (the anchor term's view), and the mean `cos²` over every live position at the
    push slices (the anti term's view).

    *pull* adds the anchor's own pull to the loss beside the masks: `pooled_anchor_term` on the slices the pull mask
    acts on, pooled as *pull* says (it needs `tau` set). The step then takes `taus`, a vector of the pull weight and
    the two pooling temperatures at this step. Under `spec.scheduled_focus` the step takes `taus` too, and the
    same two temperatures focus the mask. With `spec.anti_term` as well, and the masks at a route strength of
    zero, the step is the anchored step.
    """
    if pull is not None and pull.tau is None:
        raise ValueError("the pull term needs a pooled anchor (tau set)")
    if (spec.scheduled_focus or spec.focus_selects) and spec.tau is None:
        raise ValueError("a scheduled or selecting focus needs a focused mask (tau set)")
    if spec.focus_selects_slices and not (spec.focus_selects and spec.slice_tau is not None):
        raise ValueError("selecting over slices needs a selecting focus with slice_tau set")
    pull_w = None if pull is None or pull.slice_w is None else jnp.asarray(pull.slice_w, dtype=jnp.float32)
    push_sel = None if spec.push_slices is None else tuple(sorted(spec.push_slices))
    pull_sel = tuple(sorted(spec.slices))

    @eqx.filter_jit
    def train_step(
        model: NGPT,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        route: Float[Array, ""],
        push: Float[Array, " L1"],
        line_w: Float[Array, "B N"] | None = None,
        retain: Float[Array, "B T"] | None = None,
        taus: Float[Array, " 3"] | None = None,
    ):
        del retain
        if (pull is not None or spec.scheduled_focus) != (taus is not None):
            raise ValueError("pass taus exactly when the step has a pull term or a scheduled focus")
        L1 = len(model.transformer.blocks) + 1
        push_v = push if push_sel is None else push * jnp.zeros(L1).at[jnp.asarray(push_sel)].set(1.0)
        labelled = mask if line_w is None else mask * jnp.take_along_axis(line_w, line_id, axis=1)
        live = (x != 0).astype(jnp.float32)
        if spec.tau is not None:
            states0 = jax.lax.stop_gradient(model.residual_stream(x))
        else:
            states0 = jnp.zeros((L1, *x.shape, model.transformer.wte.shape[1]))

        off_mask = spec.anti_term or spec.push_outward or spec.writer_decay or spec.update_mute
        mask_push = jnp.zeros_like(push_v) if off_mask else push_v
        focus_taus = (taus[1], taus[2]) if spec.scheduled_focus and taus is not None else None
        masks = routing_masks(states0, labelled, line_id, n_lines, route, mask_push, spec, focus_taus)
        outward = outward_masks(push_v, labelled, states0.shape[-1], spec) if spec.push_outward else None

        def terms(states):
            loss = jnp.zeros(())
            if spec.anti_term:
                loss = loss + anti_subspace_term(states, live, spec.axes, slice_w=push_v)
            if pull is not None and taus is not None:
                term = pooled_anchor_term(
                    _take_slices(states, pull_sel),
                    mask,
                    line_id,
                    n_lines,
                    taus[1],
                    spec.axes,
                    line_w,
                    None,
                    pull.hinge,
                    pull.pool_slices,
                    None if pull.slice_tau is None else taus[2],
                    pull_w,
                )
                loss = loss + taus[0] * term
            return loss

        def loss_fn(m):
            states, logits = stream_and_logits_routed(m, x, masks, outward, spec.block_local)
            task = cross_entropy(logits, y)
            return task + terms(states), (task, states)

        if spec.update_mute or spec.reader_mask:
            # The task loss in two parts by position, pulled back separately through one forward pass, as in the
            # SGTM step: the labelled contexts, and the rest with the terms on the states. Under `reader_mask` the
            # labelled part is kept off the readers' other input columns; under `update_mute` the rest is muted on
            # the writers.
            lab = (labelled > 0).astype(jnp.float32) if spec.update_mute else labelled
            g_rest, g_lab, task, states = _two_part_grads(model, x, y, lab, masks, outward, terms, spec.block_local)
            grads = _join_two_part(g_rest, g_lab, model, spec, push_v)
        else:
            (_, (task, states)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        if spec.writer_decay:
            model = decay_writer_rows(model, push_v, spec.axes)
        model = model.normalize_weights()
        if spec.clean_embedding:
            model = clean_embedding_rows(model, jnp.arange(model.transformer.wte.shape[0]))

        states = jax.lax.stop_gradient(states)
        cos = axes_alignment(states, spec.axes)  # (L1, B, T)
        pulled = cos[jnp.asarray(pull_sel)]
        pull_view = jnp.sum((1.0 - pulled) * labelled) / (len(pull_sel) * (jnp.sum(labelled) + 1e-8))
        anti_cos = cos if push_sel is None else cos[jnp.asarray(push_sel)]
        anti_view = jnp.sum(anti_cos**2 * live) / (anti_cos.shape[0] * (jnp.sum(live) + 1e-8))
        return model, opt_state, task, pull_view, anti_view

    return train_step


# =============================================================================================
# SGTM: set-aside heads and units
# =============================================================================================


@dataclass(frozen=True)
class SetAside:
    """The heads and MLP units SGTM sets aside for the concept, the same in every block named.

    *heads* and *units* are indices within a block; *blocks* are 0-based block indices, `None` for every block.
    The default, one head of eight and eight MLP units of 256, is SGTM's one head and about 3% of the MLP; one head
    here is an eighth of the attention, where SGTM's was a thirty-second.

    Every other parameter (the embedding and readout tables, the scalar gains) is a retain parameter, as in SGTM's
    default.
    """

    heads: tuple[int, ...] = (0,)
    units: tuple[int, ...] = field(default_factory=lambda: tuple(range(8)))
    blocks: tuple[int, ...] | None = None

    def in_block(self, i: int) -> bool:
        return self.blocks is None or i in self.blocks


def _gated_attention(
    attn: CausalSelfAttention,
    x: Float[Array, "B T C"],
    enc,
    allowed: Bool[Array, "B T T"],
    head_gate: Float[Array, "B T H"] | None,
) -> Float[Array, "B T C"]:
    """`CausalSelfAttention.__call__` with each head's output at each position multiplied by *head_gate*."""
    _B, T, _C = x.shape
    q, k, v = jnp.split(attn.qkv(x), [attn.n_kq_tot, 2 * attn.n_kq_tot], axis=-1)
    q = split_heads(q, attn.n_head)
    k = split_heads(k, attn.n_head)
    v = split_heads(v, attn.n_head)
    q, k = enc(q, k)
    q = normalize(q)
    k = normalize(k)
    att = (q @ k.swapaxes(-2, -1)) * attn.s_qk()
    att = jnp.where(allowed[:, None], att, -jnp.inf)
    att = jax.nn.softmax(att, axis=-1)
    y = att @ v  # (B, H, T, D)
    if head_gate is not None:
        y = y * head_gate.swapaxes(1, 2)[..., None]
    return attn.proj(merge_heads(y))


def _gated_block(
    block: Block,
    h: Float[Array, "B T C"],
    enc,
    allowed: Bool[Array, "B T T"],
    head_gate: Float[Array, "B T H"] | None,
    unit_gate: Float[Array, "B T F"] | None,
) -> Float[Array, "B T C"]:
    """`Block.__call__` with the set-aside heads and units gated per position."""
    h = block._step(h, _gated_attention(block.attn, h, enc, allowed, head_gate), block.s_attn)
    mlp = block.mlp
    a = jax.nn.gelu(mlp.fc(h) * (mlp.s_u() * mlp.su_base), approximate=False)
    if unit_gate is not None:
        a = a * unit_gate
    return block._step(h, mlp.proj(a), block.s_mlp)


def _gates(spec: SetAside, off: Float[Array, "B T"], n_head: int, n_ff: int):
    """The per-position head and unit gates: 1 everywhere except the set-aside parts where *off* is 1."""
    head_set = jnp.zeros(n_head).at[jnp.asarray(spec.heads)].set(1.0)
    unit_set = jnp.zeros(n_ff).at[jnp.asarray(spec.units)].set(1.0)
    return 1.0 - off[..., None] * head_set, 1.0 - off[..., None] * unit_set


def stream_and_logits_set_aside(
    model: NGPT, idx: Int[Array, "B T"], spec: SetAside, off: Float[Array, "B T"] | None
) -> tuple[Float[Array, "L1 B T C"], Float[Array, "B T V"]]:
    """The stream and logits with the set-aside heads and units switched off where *off* is 1 (SGTM's forward mask
    on retain-labelled contexts). `None` is the model's own forward pass.
    """
    x = model.embed(idx)
    states = [x]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(idx)
    blocks = model.transformer.blocks
    if off is None:
        hg = ug = None
    else:
        hg, ug = _gates(spec, off, blocks[0].attn.n_head, blocks[0].mlp.fc.weight.shape[0])
    for i, block in enumerate(blocks):
        on = off is not None and spec.in_block(i)
        x = _gated_block(block, x, enc, allowed, hg if on else None, ug if on else None)
        states.append(x)
    return jnp.stack(states), (x @ model.transformer.readout.T) * model.s_z()


def set_aside_mask(model: NGPT, spec: SetAside) -> PyTree:
    """A pytree like the model's trainable arrays, 1 on the set-aside parameters and 0 on every other.

    Per block: the query, key and value rows of each set-aside head, its columns of the output projection, and the
    up-projection rows and down-projection columns of each set-aside unit.
    """
    params = eqx.filter(model, eqx.is_inexact_array)
    mask = jax.tree.map(jnp.zeros_like, params)
    for i, b in enumerate(model.transformer.blocks):
        if not spec.in_block(i):
            continue
        a, mlp = b.attn, b.mlp
        d = a.n_kq_tot // a.n_head
        rows = np.zeros(a.qkv.weight.shape[0], np.float32)
        cols = np.zeros(a.proj.weight.shape[1], np.float32)
        for h in spec.heads:
            for part in range(3):
                rows[part * a.n_kq_tot + h * d : part * a.n_kq_tot + (h + 1) * d] = 1.0
            cols[h * d : (h + 1) * d] = 1.0
        units = np.zeros(mlp.fc.weight.shape[0], np.float32)
        units[list(spec.units)] = 1.0
        mask = eqx.tree_at(
            lambda m, i=i: (
                m.transformer.blocks[i].attn.qkv.weight,
                m.transformer.blocks[i].attn.proj.weight,
                m.transformer.blocks[i].mlp.fc.weight,
                m.transformer.blocks[i].mlp.proj.weight,
            ),
            mask,
            (
                jnp.broadcast_to(jnp.asarray(rows)[:, None], a.qkv.weight.shape),
                jnp.broadcast_to(jnp.asarray(cols)[None, :], a.proj.weight.shape),
                jnp.broadcast_to(jnp.asarray(units)[:, None], mlp.fc.weight.shape),
                jnp.broadcast_to(jnp.asarray(units)[None, :], mlp.proj.weight.shape),
            ),
        )
    return mask


def _per_token_ce(logits: Float[Array, "B T V"], targets: Int[Array, "B T"]) -> Float[Array, "B T"]:
    """`sca.training.loop.cross_entropy` before its mean: the loss at every position."""
    target = targets[..., None] == jnp.arange(logits.shape[-1])
    return jax.nn.logsumexp(logits, axis=-1) - jnp.where(target, logits, 0.0).sum(-1)


def make_sgtm_train_step(optimizer: optax.GradientTransformation, spec: SetAside):
    """Build a jitted training step for SGTM.

    The loss is the plain cross-entropy over the batch, from one forward pass in which the retain-labelled contexts
    (*retain*) run with the set-aside parts switched off. It is split in two by position: the labelled contexts
    (*mask*) and the rest. Each part is pulled back separately through that one forward pass, and the gradient of
    the labelled part is kept on the set-aside parameters only, so a labelled context updates nothing else. The sum
    of the two is the plain gradient wherever no context is labelled.

    With Adam, a parameter whose gradient is masked on a step still moves by its momentum from earlier steps. SGTM
    masks the gradient before the optimizer too, so this is the method as published.

    The call shape is `make_routed_train_step`'s; *route*, *push*, *line_id* and *line_w* are unused. It returns the
    model, the optimizer state, the task loss, the loss on the labelled positions, and the share of live positions
    that ran with the set-aside parts switched off.
    """

    @eqx.filter_jit
    def train_step(
        model: NGPT,
        opt_state: PyTree,
        x: Int[Array, "B T"],
        y: Int[Array, "B T"],
        mask: Float[Array, "B T"],
        line_id: Int[Array, "B T"],
        route: Float[Array, ""],
        push: Float[Array, " L1"],
        line_w: Float[Array, "B N"] | None = None,
        retain: Float[Array, "B T"] | None = None,
    ):
        del line_id, route, push, line_w
        off = jnp.zeros(x.shape) if retain is None else retain
        live = (y != 0).astype(jnp.float32)
        n = jnp.maximum(jnp.sum(live), 1.0)
        forget = mask * live
        params, static = eqx.partition(model, eqx.is_inexact_array)

        def parts(p):
            _, logits = stream_and_logits_set_aside(eqx.combine(p, static), x, spec, off)
            losses = _per_token_ce(logits, y)
            return jnp.sum(losses * (live - forget)) / n, jnp.sum(losses * forget) / n

        (rest, fgt), pullback = jax.vjp(parts, params)
        (g_rest,) = pullback((jnp.ones(()), jnp.zeros(())))
        (g_fgt,) = pullback((jnp.zeros(()), jnp.ones(())))
        keep = set_aside_mask(model, spec)
        grads = jax.tree.map(lambda a, b, k: a + b * k, g_rest, g_fgt, keep)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        model = eqx.apply_updates(model, updates)
        model = model.normalize_weights()
        share_off = jnp.sum(off * (x != 0)) / jnp.maximum(jnp.sum(x != 0), 1)
        return model, opt_state, rest + fgt, fgt, share_off

    return train_step


def remove_set_aside(model: NGPT, spec: SetAside, dose: float = 1.0) -> NGPT:
    """The model with the set-aside heads and units turned down by *dose*: SGTM's removal, graded.

    Scales the output-projection columns of each set-aside head and the down-projection columns of each set-aside
    unit by `1 − dose`, which is the forward mask of `stream_and_logits_set_aside` at every position (the sub-module
    output is linear in those columns). The weights are not put back on the sphere, so call this on a trained model
    and score it; do not train it further.
    """
    keep = 1.0 - dose
    for i, b in enumerate(model.transformer.blocks):
        if not spec.in_block(i):
            continue
        d = b.attn.n_kq_tot // b.attn.n_head
        cols = np.ones(b.attn.proj.weight.shape[1], np.float32)
        for h in spec.heads:
            cols[h * d : (h + 1) * d] = keep
        units = np.ones(b.mlp.proj.weight.shape[1], np.float32)
        units[list(spec.units)] = keep
        model = eqx.tree_at(
            lambda m, i=i: (m.transformer.blocks[i].attn.proj.weight, m.transformer.blocks[i].mlp.proj.weight),
            model,
            (b.attn.proj.weight * jnp.asarray(cols)[None, :], b.mlp.proj.weight * jnp.asarray(units)[None, :]),
        )
    return model


# =============================================================================================
# Labels
# =============================================================================================


def retain_draw(context_op: np.ndarray, anchored_op_id: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A fixed draw of retain labels: each context whose op is not the anchored one is labelled with probability
    *rate*, once for the run. Indexed like *context_op*.
    """
    return (rng.random(len(context_op)) < rate) & (context_op != anchored_op_id)


def sample_routed_batches(
    data: Int[np.ndarray, " T"],
    data_config: DataConfig,
    model_config: ModelConfig,
    n_batches: int,
    rng: np.random.Generator,
    spec: LabelSpec,
    newline_id: int,
    min_line_tokens: int,
    crop: Crop | None = None,
    retain: np.ndarray | None = None,
    loss_mask: Int[np.ndarray, " T"] | None = None,
    roles: tuple[int, ...] | None = None,
    role_period: int = 0,
) -> Iterator[tuple]:
    """Yield *n_batches* of `(x, y, mask, line_id, line_w, retain_mask)` for the in-context grammar.

    `sample_anchored_batches` yields the first five under `context` keying with `lines=True` and this
    *crop* (all ones for `None`), drawn the same way from *rng*, so a run here sees the batches and concept labels
    of an anchored run at the same seed. *retain* is a boolean per context (`retain_draw`), or `None` for none; the
    retain mask is 1 at every position of a context it labels, and it draws nothing from *rng*.

    *roles* limits the concept mask to some positions of a labelled context: those whose offset from the start of
    the context, modulo *role_period* (the tokens per equation), is in *roles*. It uses the layout of the corpus,
    which real text does not give, so it serves as an oracle. `None` keeps every position; the draws are the same.
    """
    if spec.keying != "context":
        raise ValueError("sample_routed_batches needs context keying")
    from sca.data.incontext import line_boundaries

    block_size = model_config.block_size
    n_starts = len(data) - block_size - 1
    if n_starts < 1:
        raise ValueError(f"Corpus of {len(data)} tokens is too short for block size {block_size}")
    offsets = np.arange(block_size)
    n_lines = block_size // min_line_tokens + 2
    line_starts = line_boundaries(data, newline_id)
    ends = np.concatenate([line_starts[1:], [len(data)]])

    for _ in range(n_batches):
        starts = rng.integers(0, n_starts, size=data_config.batch_size)
        x = np.stack([data[s : s + block_size] for s in starts])
        y = np.stack([data[s + 1 : s + block_size + 1] for s in starts])
        if data_config.padding_chance:
            for i in np.flatnonzero(rng.random(len(starts)) < data_config.padding_chance):
                pad_length = int(rng.integers(1, block_size // 3))
                x[i, :pad_length] = 0
                if pad_length > 1:
                    y[i, : pad_length - 1] = 0
        absolute = starts[:, None] + offsets
        line = np.searchsorted(line_starts, absolute, side="right") - 1
        role = absolute - line_starts[line]
        line_tokens = ends[line] - line_starts[line]
        local = line - line[:, :1]
        if loss_mask is not None:
            y = np.where(loss_mask[np.minimum(absolute + 1, len(data) - 1)], 0, y)
        mask = _context_mask(spec, rng, line, local, role, n_lines, absolute) & (x != 0)
        if roles is not None:
            mask &= np.isin(role % role_period, roles)
        line_w = (
            np.ones((x.shape[0], n_lines), np.float32)
            if crop is None
            else _line_weights(crop, x, local, role, n_lines, line_tokens)
        )
        retain_mask = np.zeros(x.shape, bool) if retain is None else retain[line] & (x != 0)
        yield (
            x,
            y,
            mask.astype(np.float32),
            local.astype(np.int32),
            line_w.astype(np.float32),
            retain_mask.astype(np.float32),
        )
