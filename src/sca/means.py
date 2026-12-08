"""The anchor with a term on the difference of class means.

The pull places the fitting end of the evidence on e₁ and leaves the other end to the loss, so the direction the
e₁ edit removes, the difference between the mean state of a fitting example and of a non-fitting one, lies partly
off the axis in every run (the fixed-draw report). This module adds one term that asks for that difference itself to
lie on e₁: Ω = 1 − cos(e₁, z_c − z_¬c), with z_c the pooled state of each labelled line, averaged over the labelled
lines of the batch, and z_¬c the mean state over the live positions of the unlabelled lines, which is what the anti
term already treats as "not c". It needs no role labels. Under a sparse draw most batches carry no labelled line and
contribute nothing, as the pull does now.

It is a separate module so that the anchored and spared steps, and every result they have trained, stay as they are.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, Int, PyTree

from sca.anchoring import (
    ANCHOR_AXES,
    _check_step_options,
    _is_inf,
    _take_slices,
    anti_subspace_term,
    axes_alignment,
    pooled_anchor_term,
)
from sca.model import LanguageModel
from sca.training.loop import cross_entropy


def mean_difference_term(
    states: Float[Array, "L1 B T C"],
    mask: Float[Array, "B T"],
    line_id: Int[Array, "B T"],
    n_lines: int,
    tau: float | Float[Array, ""],
    live: Float[Array, "B T"],
    axes: tuple[int, ...] = ANCHOR_AXES,
    contrast: Float[Array, "B T"] | None = None,
    first: Float[Array, "B T"] | None = None,
    matched: bool = False,
) -> Float[Array, ""]:
    """Mean over slices of `1 − cos` between the span of *axes* and the difference of class means, z_c − z_¬c.

    z_c is the softmin-pooled state of each labelled line (the weights of the pull's mellowmax over `1 − cos` at
    *tau*, held fixed so the term moves states rather than the choice of position), averaged over the labelled lines
    of the batch; z_¬c is the mean state over the live positions of every unlabelled line, narrowed to the positions
    *contrast* marks when it is given (the answer positions, for the oracle form). *mask* and *line_id* mark the
    labelled positions and group them into lines, as in `pooled_anchor_term`. A batch with no labelled line, or with
    no position left for z_¬c, contributes zero.

    Two forms take the classes at the same role. With *first*, z_c is the plain mean over the positions of the
    labelled lines that *first* marks (the answers of the labelled lines, with the same mask as *contrast*: the
    role-matched oracle), and z_¬c leaves every position of a labelled line out. With *matched*, z_¬c is pooled
    within each unlabelled line by the same softmin, over `1 − cos(s_t, z_c)` at *tau* with the weights held fixed,
    then averaged over the unlabelled lines: each line is read at the position most like the pooled labelled state,
    which matches the role without being told it.
    """
    member = (line_id[..., None] == jnp.arange(n_lines)) & (mask[..., None] > 0)  # (B, T, N)
    count = member.sum(axis=1)  # (B, N)
    labeled = count > 0
    n_labeled = labeled.sum()
    if _is_inf(tau):
        w = member[None].astype(states.dtype) / jnp.maximum(count, 1)[None, :, None, :]  # (1, B, T, N)
    else:
        x = 1.0 - axes_alignment(states, axes)  # (L1, B, T)
        xw = jnp.where(member[None], x[..., None], jnp.inf)  # (L1, B, T, N)
        lmin = jnp.where(labeled, xw.min(axis=2), 0.0)
        z = jnp.exp(jnp.where(member[None], -(x[..., None] - lmin[:, :, None, :]) / tau, -jnp.inf))
        w = z / jnp.maximum(z.sum(axis=2, keepdims=True), 1e-30)
    w = jax.lax.stop_gradient(w)
    pooled = jnp.einsum(
        "lbtn,lbtc->lbnc", jnp.broadcast_to(w, (states.shape[0], *w.shape[1:])), states
    )  # (L1, B, N, C)
    z_c = (pooled * labeled[None, :, :, None]).sum(axis=(1, 2)) / jnp.maximum(n_labeled, 1)  # (L1, C)
    line_of = line_id[..., None] == jnp.arange(n_lines)  # (B, T, N), every position of every line
    in_labeled_line = (line_of & labeled[:, None, :]).any(axis=-1)  # (B, T)
    have_first = n_labeled > 0
    if first is not None:
        first_pos = live * first * in_labeled_line.astype(live.dtype)
        z_c = jnp.einsum("bt,lbtc->lc", first_pos, states) / jnp.maximum(first_pos.sum(), 1.0)
        have_first = first_pos.sum() > 0
        unlabeled = live * (1.0 - in_labeled_line.astype(live.dtype))
    else:
        labeled_pos = (member & labeled[:, None, :]).any(axis=-1)  # (B, T)
        unlabeled = live * (1.0 - labeled_pos.astype(live.dtype))
    if contrast is not None:
        unlabeled = unlabeled * contrast
    if matched:
        candidate = line_of & (unlabeled > 0)[..., None] & ~labeled[:, None, :]  # (B, T, N)
        has = candidate.any(axis=1)  # (B, N)
        if _is_inf(tau):
            v = candidate[None].astype(states.dtype) / jnp.maximum(candidate.sum(axis=1), 1)[None, :, None, :]
        else:
            z_hat = z_c / (jnp.linalg.norm(z_c, axis=-1, keepdims=True) + 1e-8)  # (L1, C)
            sim = jnp.einsum("lbtc,lc->lbt", states, z_hat) / (jnp.linalg.norm(states, axis=-1) + 1e-8)
            x = 1.0 - sim  # (L1, B, T)
            xw = jnp.where(candidate[None], x[..., None], jnp.inf)  # (L1, B, T, N)
            lmin = jnp.where(has, xw.min(axis=2), 0.0)
            e = jnp.exp(jnp.where(candidate[None], -(x[..., None] - lmin[:, :, None, :]) / tau, -jnp.inf))
            v = e / jnp.maximum(e.sum(axis=2, keepdims=True), 1e-30)
        v = jax.lax.stop_gradient(v)
        per_line = jnp.einsum("lbtn,lbtc->lbnc", jnp.broadcast_to(v, (states.shape[0], *v.shape[1:])), states)
        n_second = has.sum()
        z_nc = (per_line * has[None, :, :, None]).sum(axis=(1, 2)) / jnp.maximum(n_second, 1)  # (L1, C)
    else:
        n_second = unlabeled.sum()
        z_nc = jnp.einsum("bt,lbtc->lc", unlabeled, states) / jnp.maximum(n_second, 1.0)
    d = z_c - z_nc
    cos = axes_alignment(d, axes) / (jnp.linalg.norm(d, axis=-1) + 1e-8)  # (L1,)
    return jnp.where(have_first & (n_second > 0), (1.0 - cos).mean(), 0.0)


def make_mean_difference_train_step(
    optimizer: optax.GradientTransformation,
    omega: float,
    tau: float,
    n_lines: int,
    slices: tuple[int, ...] | None = None,
    anti_slices: tuple[int, ...] | None = None,
    axes: tuple[int, ...] = ANCHOR_AXES,
    pool_slices: bool = False,
    slice_tau: float | None = None,
    scheduled_tau: bool = False,
    after_token: int | None = None,
    pull: float = 1.0,
    both_after: bool = False,
    matched: bool = False,
):
    """Build a jitted training step: the spared step (`sca.sparing.make_spared_train_step`) plus the mean-difference
    term at *omega* times the anchor weight, over the pulled *slices* at the pull's position temperature. *pull*
    scales the anchor term itself (zero replaces the pull with the mean-difference term; the anchor reading is still
    returned).

    *after_token* narrows z_¬c to the positions that follow that token (the answers, after `=`): the oracle form,
    which knows the grammar's syntax. `None` is the plain mean over every unlabelled position. *both_after* takes
    z_c at those positions too, within the labelled lines, so that both classes are answers (the role-matched
    oracle). *matched* pools z_¬c within each unlabelled line at the position most like z_c (`mean_difference_term`).

    The call shape is the spared step's, `(model, opt_state, x, y, mask, line_id, weight, anti_weight, line_w, spare,
    taus)`, and the result adds the mean-difference reading after the anti reading:
    `(model, opt_state, task, anchor, anti, omega_term)`. With *omega* at zero the update is the spared step's.
    """
    _check_step_options(tau, n_lines, slices, anti_slices, pool_slices, slice_tau, None, scheduled_tau)
    if both_after and after_token is None:
        raise ValueError("both_after takes the first class at the positions after after_token, so set it")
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
    ) -> tuple[LanguageModel, PyTree, Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
        if scheduled_tau != (taus is not None):
            raise ValueError("pass taus exactly when the step was built with scheduled_tau")
        tau_now = tau if taus is None else taus[0]
        slice_tau_now = slice_tau if taus is None or slice_tau is None else taus[1]

        def loss_fn(model: LanguageModel):
            states, logits = model.stream_and_logits(x)
            live = (x != 0).astype(states.dtype)
            kept = live if spare is None else live * (1.0 - spare)
            task = cross_entropy(logits, y)
            pulled = _take_slices(states, sel)
            anchor = pooled_anchor_term(
                pulled, mask, line_id, n_lines, tau_now, axes, line_w, None, None, pool_slices, slice_tau_now, None
            )
            contrast = None
            if after_token is not None:
                contrast = jnp.pad((x[:, :-1] == after_token).astype(live.dtype), ((0, 0), (1, 0)))
            first = contrast if both_after else None
            means = mean_difference_term(pulled, mask, line_id, n_lines, tau_now, live, axes, contrast, first, matched)
            repelled = _take_slices(states, anti_sel)
            anti = anti_subspace_term(repelled, kept, axes)
            loss = task + pull * weight * anchor + omega * weight * means
            if anti_weight.ndim == 0:
                return loss + anti_weight * anti, (task, anchor, anti, means)
            weighted = anti_subspace_term(repelled, kept, axes, slice_w=anti_weight)
            return loss + weighted, (task, anchor, anti, means)

        (_, (task, anchor, anti, means)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(model)
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
        model = eqx.apply_updates(model, updates)
        model = model.normalize_weights()
        return model, opt_state, task, anchor, anti, means

    return train_step
