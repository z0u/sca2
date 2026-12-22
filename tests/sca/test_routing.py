"""Gradient routing on e₁ and SGTM: the masks leave the forward pass alone and send the update where they say."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from sca.anchoring import AnchorSpec, LabelSpec, make_anchored_train_step, sample_anchored_batches
from sca.config import DataConfig, ModelConfig
from sca.model import build_model
from sca.routing import (
    decay_writer_rows,
    mute_writer_growth,
    RouteSpec,
    SetAside,
    make_routed_train_step,
    make_sgtm_train_step,
    mute_outward,
    remove_set_aside,
    retain_draw,
    route_gradient,
    routing_masks,
    sample_routed_batches,
    set_aside_mask,
    stream_and_logits_routed,
    stream_and_logits_set_aside,
)
from sca.training.loop import make_train_step

NEWLINE = 3


def model_config() -> ModelConfig:
    return ModelConfig(vocab_size=64, block_size=32, n_embd=16, n_head=2, n_head_dim=8, n_ff=32, n_layer=3)


def data_config(padding_chance: float = 0.1) -> DataConfig:
    return DataConfig(batch_size=8, oversample=64, train_split=0.9, padding_chance=padding_chance)


def corpus(n_contexts: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Contexts of lengths cycling 8, 10, 12, each closed by `NEWLINE`, and a random op per context (0 to 2)."""
    rng = np.random.default_rng(0)
    lengths = np.array([8, 10, 12])[np.arange(n_contexts) % 3]
    chunks = [np.concatenate([rng.integers(4, 30, size=n - 1), [NEWLINE]]) for n in lengths]
    return np.concatenate(chunks).astype(np.int32), rng.integers(0, 3, size=n_contexts)


def spec_of(context_op: np.ndarray, rate: float = 0.5) -> LabelSpec:
    fixed = np.random.default_rng(5).random(len(context_op)) < rate
    return LabelSpec(
        p=np.zeros(1), keying="context", context_op=context_op, anchored_op_id=0, label_rate=rate, fixed_draw=fixed
    )


def model():
    return build_model(model_config(), key=jr.key(0))


def leaves_close(a, b, **kw):
    for x, y in zip(
        jax.tree.leaves(eqx.filter(a, eqx.is_array)), jax.tree.leaves(eqx.filter(b, eqx.is_array)), strict=True
    ):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), **kw)


def test_route_gradient_keeps_the_value_and_scales_the_gradient():
    x = jnp.array([0.3, -1.2, 2.0])
    m = jnp.array([1.0, 0.0, -0.5])
    np.testing.assert_array_equal(route_gradient(x, m), x)
    g = jax.grad(lambda x: jnp.sum(route_gradient(x, m) * jnp.array([2.0, 3.0, 4.0])))(x)
    np.testing.assert_allclose(g, [2.0, 0.0, -2.0])


def test_routed_forward_is_the_model_forward():
    m = model()
    idx = jnp.asarray(np.random.default_rng(1).integers(1, 30, size=(2, 32)))
    masks = jnp.asarray(np.random.default_rng(2).random((4, 2, 32, 16)), jnp.float32)
    s1, l1 = m.stream_and_logits(idx)
    s2, l2 = stream_and_logits_routed(m, idx, masks)
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    np.testing.assert_array_equal(np.asarray(l1), np.asarray(l2))


def test_sampler_matches_the_anchored_sampler_draw_for_draw():
    data, ops = corpus()
    spec = spec_of(ops)
    mc, dc = model_config(), data_config()
    old = sample_anchored_batches(
        data, dc, mc, 4, np.random.default_rng(3), spec, lines=True, crop="whole", newline_id=NEWLINE, min_line_tokens=8
    )
    new = sample_routed_batches(data, dc, mc, 4, np.random.default_rng(3), spec, NEWLINE, 8, crop="whole")
    for a, b in zip(old, new, strict=True):
        for u, v in zip(a, b[:5], strict=True):
            np.testing.assert_array_equal(u, v)


def test_retain_mask_covers_unlabelled_contexts_of_other_ops_only():
    data, ops = corpus()
    spec = spec_of(ops)
    retain = retain_draw(ops, 0, 0.5, np.random.default_rng(4))
    assert retain.any() and not retain[ops == 0].any()
    mc, dc = model_config(), data_config(0.0)
    for _, _, mask, _, _, kept in sample_routed_batches(
        data, dc, mc, 4, np.random.default_rng(3), spec, NEWLINE, 8, retain=retain
    ):
        assert kept.any()
        assert not (kept * mask).any()  # never both


def test_routing_masks_route_labelled_positions_onto_the_axis():
    L1, B, T, C = 4, 1, 6, 5
    labelled = jnp.array([[0, 1, 1, 1, 0, 0]], jnp.float32)
    line_id = jnp.array([[0, 1, 1, 1, 2, 2]])
    push = jnp.array([0.0, 0.5, 0.5, 2.0])
    spec = RouteSpec(slices=(1, 2))
    m = routing_masks(jnp.zeros((L1, B, T, C)), labelled, line_id, 3, jnp.asarray(1.0), push, spec)
    # A labelled position at a pulled slice: the axis keeps its gradient, the rest loses it.
    np.testing.assert_allclose(m[1, 0, 2], [1, 0, 0, 0, 0])
    # The same position at a slice the pull leaves alone: only the push acts.
    np.testing.assert_allclose(m[3, 0, 2], [-1, 1, 1, 1, 1])
    # An unlabelled position: the push scales the axis.
    np.testing.assert_allclose(m[1, 0, 0], [0.5, 1, 1, 1, 1])
    # Half-strength routing interpolates.
    h = routing_masks(jnp.zeros((L1, B, T, C)), labelled, line_id, 3, jnp.asarray(0.5), push, spec)
    np.testing.assert_allclose(h[1, 0, 2], [0.75, 0.5, 0.5, 0.5, 0.5])


def test_push_on_unlabelled_contexts_leaves_labelled_ones_whole():
    L1, B, T, C = 4, 1, 6, 5
    labelled = jnp.array([[0, 1, 1, 1, 0, 0]], jnp.float32)
    line_id = jnp.array([[0, 1, 1, 1, 2, 2]])
    push = jnp.array([0.5, 0.5, 0.5, 0.5])
    spec = RouteSpec(slices=(1, 2), push_unlabelled=True)
    m = routing_masks(jnp.zeros((L1, B, T, C)), labelled, line_id, 3, jnp.asarray(0.5), push, spec)
    # A labelled position at a slice the pull leaves alone keeps its whole gradient.
    np.testing.assert_allclose(m[3, 0, 2], [1, 1, 1, 1, 1])
    # At a pulled slice the axis keeps all of it and the rest loses the routed share, with no push.
    np.testing.assert_allclose(m[1, 0, 2], [1, 0.5, 0.5, 0.5, 0.5])
    # An unlabelled position is pushed as before.
    np.testing.assert_allclose(m[1, 0, 0], [0.5, 1, 1, 1, 1])
    np.testing.assert_allclose(m[0, 0, 5], [0.5, 1, 1, 1, 1])


def test_mute_outward_scales_only_the_gradient_that_points_away_from_zero():
    x = jnp.array([0.5, 0.5, -0.5, -0.5, 0.0])
    w = jnp.full(5, 0.25)
    up = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0])  # d(loss)/d(y) for loss = up · y
    g = jax.grad(lambda v: jnp.sum(up * mute_outward(v, w)))(x)
    # A descent step is −g: at x = 0.5 a gradient of −1 grows it (muted), +1 shrinks it (whole); mirrored below zero.
    np.testing.assert_allclose(g, [1.0, -0.25, 0.25, -1.0, 1.0])
    np.testing.assert_allclose(mute_outward(x, w), x)


def test_focus_shares_the_routed_gradient_toward_aligned_positions():
    L1, B, T, C = 2, 1, 4, 3
    states = np.zeros((L1, B, T, C), np.float32)
    states[..., 1] = 1.0
    states[1, 0, 2] = [1.0, 0.0, 0.0]  # one position already on the axis
    labelled = jnp.ones((B, T))
    spec = RouteSpec(slices=(1,), tau=0.1)
    m = routing_masks(jnp.asarray(states), labelled, jnp.zeros((B, T), int), 1, jnp.asarray(1.0), jnp.zeros(L1), spec)
    axis = np.asarray(m[1, 0, :, 0])
    np.testing.assert_allclose(axis.mean(), 1.0, rtol=1e-5)
    assert axis[2] > 3.9 and axis[0] < 0.01


def test_routed_step_without_routing_is_the_plain_step():
    data, ops = corpus()
    x, y, mask, line_id, line_w, retain = next(
        sample_routed_batches(
            data, data_config(), model_config(), 1, np.random.default_rng(3), spec_of(ops), NEWLINE, 8
        )
    )
    opt = optax.adam(1e-2)
    m0 = model()
    plain = make_train_step(opt)
    a, _, _ = plain(m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y)
    routed = make_routed_train_step(opt, RouteSpec(), n_lines=8)
    b, _, *_ = routed(
        m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y, mask, line_id, jnp.asarray(0.0), jnp.zeros(4), line_w
    )
    leaves_close(a, b, rtol=1e-5, atol=1e-6)


def test_full_routing_keeps_labelled_updates_off_the_embedding_except_through_the_axis():
    """With every position labelled and routed at slice 1, the embedding table learns only through the e₁ part of
    the gradient at slice 1, so the update to the table is what the e₁ component alone would give."""
    m0 = model()
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    mask = jnp.ones(x.shape)
    line_id = jnp.zeros(x.shape, int)
    opt = optax.sgd(1.0)
    spec = RouteSpec(slices=(1,), push_slices=(1,))
    step = make_routed_train_step(opt, spec, n_lines=1)
    params = eqx.filter(m0, eqx.is_inexact_array)
    m1, *_ = step(m0, opt.init(params), x, y, mask, line_id, jnp.asarray(1.0), jnp.zeros(4))

    def via_axis(m):
        h = m.embed(x)
        out = m.transformer.blocks[0](h, m.transformer.rotary_enc, m.attention_mask(x))
        out = out.at[..., 1:].set(jax.lax.stop_gradient(out[..., 1:]))  # only e₁ carries gradient back
        for b in m.transformer.blocks[1:]:
            out = b(out, m.transformer.rotary_enc, m.attention_mask(x))
        logits = (out @ m.transformer.readout.T) * m.s_z()
        from sca.training.loop import cross_entropy

        return cross_entropy(logits, y)

    g = eqx.filter_grad(via_axis)(m0)
    expected = m0.transformer.wte - g.transformer.wte
    expected = expected / jnp.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(np.asarray(m1.transformer.wte), np.asarray(expected), rtol=1e-4, atol=1e-5)


def test_set_aside_forward_is_the_model_forward_when_nothing_is_off():
    m = model()
    idx = jnp.asarray(np.random.default_rng(1).integers(1, 30, size=(2, 32)))
    s1, l1 = m.stream_and_logits(idx)
    s2, l2 = stream_and_logits_set_aside(m, idx, SetAside(units=(0, 1)), jnp.zeros(idx.shape))
    np.testing.assert_allclose(np.asarray(s1), np.asarray(s2), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(l1), np.asarray(l2), rtol=1e-6, atol=1e-6)


def test_removal_is_the_forward_mask_everywhere():
    m = model()
    spec = SetAside(heads=(1,), units=(0, 3), blocks=(0, 2))
    idx = jnp.asarray(np.random.default_rng(1).integers(1, 30, size=(2, 32)))
    _, masked = stream_and_logits_set_aside(m, idx, spec, jnp.ones(idx.shape))
    np.testing.assert_allclose(np.asarray(remove_set_aside(m, spec)(idx)), np.asarray(masked), rtol=1e-5, atol=1e-5)
    # Half a dose is between none and all of it.
    half = np.asarray(remove_set_aside(m, spec, 0.5)(idx))
    assert not np.allclose(half, np.asarray(masked)) and not np.allclose(half, np.asarray(m(idx)))


def test_set_aside_mask_marks_the_head_rows_and_unit_columns():
    m = model()
    spec = SetAside(heads=(1,), units=(2,))
    mask = set_aside_mask(m, spec)
    b = mask.transformer.blocks[0]
    qkv = np.asarray(b.attn.qkv.weight)[:, 0]
    d, nkq = 8, 16
    expected = np.zeros(3 * nkq)
    for part in range(3):
        expected[part * nkq + d : part * nkq + 2 * d] = 1
    np.testing.assert_array_equal(qkv, expected)
    np.testing.assert_array_equal(np.asarray(b.attn.proj.weight)[0], np.repeat([0, 1], 8))
    np.testing.assert_array_equal(np.asarray(b.mlp.fc.weight)[:, 0], np.eye(32)[2])
    np.testing.assert_array_equal(np.asarray(b.mlp.proj.weight)[0], np.eye(32)[2])
    assert float(jnp.sum(mask.transformer.wte)) == 0.0


def test_sgtm_step_without_labels_is_the_plain_step():
    data, ops = corpus()
    x, y, mask, line_id, line_w, retain = next(
        sample_routed_batches(
            data, data_config(), model_config(), 1, np.random.default_rng(3), spec_of(ops), NEWLINE, 8
        )
    )
    opt = optax.adam(1e-2)
    m0 = model()
    a, _, _ = make_train_step(opt)(m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y)
    step = make_sgtm_train_step(opt, SetAside())
    b, *_ = step(
        m0,
        opt.init(eqx.filter(m0, eqx.is_inexact_array)),
        x,
        y,
        0 * mask,
        line_id,
        0.0,
        jnp.zeros(4),
        line_w,
        0 * retain,
    )
    leaves_close(a, b, rtol=1e-5, atol=1e-6)


def test_a_labelled_batch_updates_only_the_set_aside_parameters():
    m0 = model()
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    spec = SetAside(heads=(0,), units=(0, 1))
    opt = optax.sgd(0.5)
    step = make_sgtm_train_step(opt, spec)
    m1, *_ = step(
        m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y, jnp.ones(x.shape), jnp.zeros(x.shape, int),
        0.0, jnp.zeros(4),
    )  # fmt: skip
    keep = set_aside_mask(m0, spec)
    moved = jax.tree.map(
        lambda a, b: jnp.abs(a - b), eqx.filter(m1, eqx.is_inexact_array), eqx.filter(m0, eqx.is_inexact_array)
    )
    off = max(float(jnp.max(d * (1 - k))) for d, k in zip(jax.tree.leaves(moved), jax.tree.leaves(keep), strict=True))
    on = sum(float(jnp.sum(d * k)) for d, k in zip(jax.tree.leaves(moved), jax.tree.leaves(keep), strict=True))
    assert on > 1e-3
    assert off < 1e-6  # unmoved but for the rounding of putting the rows back on the sphere


def test_a_retain_labelled_batch_leaves_the_set_aside_parameters_alone():
    m0 = model()
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    spec = SetAside(heads=(0,), units=(0, 1))
    opt = optax.sgd(0.5)
    step = make_sgtm_train_step(opt, spec)
    m1, *_ = step(
        m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y, jnp.zeros(x.shape), jnp.zeros(x.shape, int),
        0.0, jnp.zeros(4), None, jnp.ones(x.shape),
    )  # fmt: skip
    keep = set_aside_mask(m0, spec)
    moved = jax.tree.map(
        lambda a, b: jnp.abs(a - b), eqx.filter(m1, eqx.is_inexact_array), eqx.filter(m0, eqx.is_inexact_array)
    )
    on = max(float(jnp.max(d * k)) for d, k in zip(jax.tree.leaves(moved), jax.tree.leaves(keep), strict=True))
    assert on < 1e-6


def test_a_shielded_embedding_table_takes_no_update_from_a_labelled_context():
    """With an untied readout, as the experiments have: a tied table would still learn through the readout."""
    m0 = build_model(model_config().model_copy(update={"tie_embeddings": False}), key=jr.key(0))
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    opt = optax.sgd(1.0)
    step = make_routed_train_step(opt, RouteSpec(shield_embedding=True), n_lines=1)
    params = eqx.filter(m0, eqx.is_inexact_array)
    m1, *_ = step(m0, opt.init(params), x, y, jnp.ones(x.shape), jnp.zeros(x.shape, int), jnp.asarray(1.0), jnp.zeros(4))  # fmt: skip
    unmoved = m0.normalize_weights().transformer.wte  # the step puts the rows back on the sphere
    np.testing.assert_allclose(np.asarray(m1.transformer.wte), np.asarray(unmoved), atol=1e-6)
    assert float(jnp.abs(m1.transformer.readout - m0.normalize_weights().transformer.readout).max()) > 1e-6


def test_a_clean_embedding_table_has_no_component_on_the_axis_after_a_step():
    m0 = build_model(model_config().model_copy(update={"tie_embeddings": False}), key=jr.key(0))
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    opt = optax.sgd(1.0)
    step = make_routed_train_step(opt, RouteSpec(clean_embedding=True), n_lines=1)
    params = eqx.filter(m0, eqx.is_inexact_array)
    m1, *_ = step(m0, opt.init(params), x, y, jnp.ones(x.shape), jnp.zeros(x.shape, int), jnp.asarray(1.0), jnp.zeros(4))  # fmt: skip
    wte = np.asarray(m1.transformer.wte)
    np.testing.assert_allclose(wte[:, 0], 0.0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(wte, axis=1), 1.0, atol=1e-5)
    assert float(np.abs(wte - np.asarray(m0.normalize_weights().transformer.wte))[:, 1:].max()) > 1e-6


def test_the_anti_term_moves_the_update_and_leaves_the_task_loss_reported():
    m0 = model()
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    opt = optax.sgd(1.0)
    params = eqx.filter(m0, eqx.is_inexact_array)
    args = (m0, opt.init(params), x, y, jnp.zeros(x.shape), jnp.zeros(x.shape, int), jnp.asarray(1.0))
    plain, _, task0, *_ = make_routed_train_step(opt, RouteSpec(), n_lines=1)(*args, jnp.zeros(4))
    hybrid, _, task1, *_ = make_routed_train_step(opt, RouteSpec(anti_term=True), n_lines=1)(*args, jnp.full(4, 5.0))
    np.testing.assert_allclose(float(task0), float(task1), rtol=1e-6)
    assert float(jnp.abs(hybrid.transformer.wte - plain.transformer.wte).max()) > 1e-6


def test_an_outward_push_is_its_own_update_and_nothing_at_zero_weight():
    m0 = model()
    x = jnp.asarray(np.random.default_rng(1).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    opt = optax.sgd(1.0)
    params = eqx.filter(m0, eqx.is_inexact_array)
    args = (m0, opt.init(params), x, y, jnp.zeros(x.shape), jnp.zeros(x.shape, int), jnp.asarray(1.0))

    def wte(spec, push):
        return make_routed_train_step(opt, spec, n_lines=1)(*args, jnp.full(4, push))[0].transformer.wte

    plain = wte(RouteSpec(), 0.0)
    np.testing.assert_allclose(wte(RouteSpec(push_outward=True), 0.0), plain, atol=1e-7)
    outward, both = wte(RouteSpec(push_outward=True), 1.0), wte(RouteSpec(), 1.0)
    assert float(jnp.abs(outward - plain).max()) > 1e-6
    assert float(jnp.abs(outward - both).max()) > 1e-6


def reader_step(spec, mask, seed=1):
    """One SGD step of the routed step with no stream mask, and the model it started from."""
    m0 = build_model(model_config().model_copy(update={"tie_embeddings": False}), key=jr.key(0))
    x = jnp.asarray(np.random.default_rng(seed).integers(4, 30, size=(2, 32)))
    y = jnp.roll(x, -1, axis=1)
    opt = optax.sgd(1.0)
    step = make_routed_train_step(opt, spec, n_lines=1)
    state = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    out = step(m0, state, x, y, jnp.asarray(mask, jnp.float32), jnp.zeros(x.shape, int), jnp.asarray(0.0), jnp.zeros(4))
    return m0, out[0], out[2]


def test_the_reader_mask_with_no_labelled_context_is_the_plain_step():
    _, plain, task0 = reader_step(RouteSpec(), np.zeros((2, 32)))
    _, masked, task1 = reader_step(RouteSpec(reader_mask=True), np.zeros((2, 32)))
    np.testing.assert_allclose(float(task0), float(task1), rtol=1e-5)
    leaves_close(masked, plain, atol=1e-5)


def test_a_labelled_context_teaches_the_readers_of_a_pulled_slice_only_through_the_axis():
    """With every context labelled, the readers' other input columns move only by the renormalization."""
    m0, plain, _ = reader_step(RouteSpec(), np.ones((2, 32)))
    _, masked, _ = reader_step(RouteSpec(reader_mask=True, slices=(1, 2)), np.ones((2, 32)))
    for get in (
        lambda m, i: m.transformer.blocks[i].attn.qkv.weight,
        lambda m, i: m.transformer.blocks[i].mlp.fc.weight,
    ):
        for i in (1, 2):
            before, after = np.asarray(get(m0, i)), np.asarray(get(masked, i))
            # Off the axis, each row keeps its direction: only its length changed, when the row was renormalized.
            cos = (before[:, 1:] * after[:, 1:]).sum(1) / (
                np.linalg.norm(before[:, 1:], axis=1) * np.linalg.norm(after[:, 1:], axis=1)
            )
            np.testing.assert_allclose(cos, 1.0, atol=1e-6)
            assert np.abs(after[:, 0] - before[:, 0]).max() > 1e-6
        # A block that reads no pulled slice is updated as in the plain step.
        np.testing.assert_allclose(np.asarray(get(masked, 0)), np.asarray(get(plain, 0)), atol=1e-5)


def test_the_pull_term_with_the_anti_term_and_no_mask_is_the_anchored_step():
    data, ops = corpus()
    x, y, mask, line_id, line_w, _ = next(
        sample_routed_batches(
            data, data_config(), model_config(), 1, np.random.default_rng(3), spec_of(ops), NEWLINE, 8, crop="whole"
        )
    )
    assert float(mask.sum()) > 0
    opt = optax.sgd(1.0)
    m0 = model()
    state = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    n_lines = line_w.shape[1]
    anchored = make_anchored_train_step(opt, tau=0.1, n_lines=n_lines, slices=(1, 2, 3), anti_slices=(0, 1, 2, 3))
    want, _, task0, *_ = anchored(m0, state, x, y, mask, line_id, jnp.asarray(2.0), jnp.full(4, 0.3), line_w)
    routed = make_routed_train_step(
        opt,
        RouteSpec(anti_term=True),
        n_lines,
        pull=AnchorSpec(peak=2.0, warmup_epochs=1, anneal_start=2, anneal_end=3, tau=0.1),
    )
    got, _, task1, *_ = routed(
        m0, state, x, y, mask, line_id, jnp.asarray(0.0), jnp.full(4, 0.3), line_w, None,
        taus=jnp.asarray([2.0, 0.1, 1.0]),
    )  # fmt: skip
    np.testing.assert_allclose(float(task0), float(task1), rtol=1e-6)
    assert float(jnp.abs(want.transformer.wte - m0.transformer.wte).max()) > 1e-6
    leaves_close(got, want, atol=1e-5)


@pytest.mark.parametrize("tau", [None, 0.1])
def test_routed_step_compiles_with_line_weights(tau):
    data, ops = corpus()
    x, y, mask, line_id, line_w, retain = next(
        sample_routed_batches(
            data, data_config(), model_config(), 1, np.random.default_rng(3), spec_of(ops), NEWLINE, 8, crop="whole"
        )
    )
    opt = optax.adam(1e-2)
    m0 = model()
    step = make_routed_train_step(opt, RouteSpec(tau=tau, slice_tau=0.1 if tau else None), n_lines=line_w.shape[1])
    _, _, task, pull, anti = step(
        m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y, mask, line_id, jnp.asarray(1.0),
        jnp.full(4, 0.2), line_w, retain,
    )  # fmt: skip
    assert np.isfinite([float(task), float(pull), float(anti)]).all()


def test_anchored_and_routed_steps_share_a_call_shape():
    """The routed step takes the anchored step's leading arguments, so one scan loop can drive either."""
    opt = optax.adam(1e-2)
    make_anchored_train_step(opt)  # builds
    make_routed_train_step(opt, RouteSpec(), n_lines=4)
    make_sgtm_train_step(opt, SetAside())


# The training loop


@pytest.fixture
def data_dir(tmp_path):
    from sca.compute.data_pipelines import save_data
    from sca.config import CorpusMetadata, TokenizerConfig

    data, _ = corpus(120)
    metadata = CorpusMetadata(
        tokenizer_config=TokenizerConfig(vocabulary=[str(i) for i in range(30)]),
        total_tokens=len(data),
        total_chars=len(data),
        sources=[],
    )
    save_data(data, metadata, tmp_path / "corpus")
    return tmp_path / "corpus"


def training_config():
    from sca.config import OptimizerConfig, SchedulerConfig, TokenizerConfig, TrainingConfig

    return TrainingConfig(
        model=model_config(),
        tokenizer=TokenizerConfig(vocabulary=[str(i) for i in range(30)]),
        data=DataConfig(batch_size=8, oversample=8, train_split=0.9, padding_chance=0.1),
        optimizer=OptimizerConfig(weight_decay=0, learning_rate=3e-2, betas=(0.9, 0.95)),
        scheduler=SchedulerConfig(epochs=6, warmup_epochs=1, min_lr_factor=0.01),
        seed=0,
    )


def run(data_dir, path, method, **kw):
    from sca.anchoring import AnchorSpec, AntiSpec
    from sca.compute.routing import train_routed

    # The split keeps the first 90% of the corpus for training, and the context ops index the whole corpus.
    _, ops = corpus(120)
    tokens = np.array([[5, 6, 7, NEWLINE]] * 2, dtype=np.int32)
    return train_routed(
        training_config(),
        data_dir,
        method=method,
        label_p=spec_of(ops),
        probe_tokens=tokens,
        probe_weights=np.array([1.0, 0.0]),
        newline_id=NEWLINE,
        min_line_tokens=8,
        checkpoint_dir=path,
        anchor=AnchorSpec(peak=1.0, warmup_epochs=1, anneal_start=5, anneal_end=6),
        anti=AntiSpec(
            lam=1.0, peak_ratio=1.0, hold_ratio=0.5, anneal_end=3, anchor_anneal_start=5, anchor_anneal_end=6
        ),
        traj_stride=5,
        **kw,
    )


@pytest.mark.parametrize("method", [RouteSpec(tau=0.1, slice_tau=0.1), SetAside(units=(0, 1))])
def test_train_routed_runs_and_records(data_dir, tmp_path, method):
    _, ops = corpus(120)
    retain = retain_draw(ops, 0, 0.3, np.random.default_rng(0)) if isinstance(method, SetAside) else None
    _, metrics, traj = run(data_dir, tmp_path / "run", method, crop="whole", retain=retain)
    assert len(metrics) == 6
    assert np.isfinite(traj["val_loss"]).all() and np.isfinite(traj["anchor"]).all()
    assert metrics[-1].train_loss < metrics[0].train_loss


def test_train_routed_runs_with_the_pull_term(data_dir, tmp_path):
    pull = AnchorSpec(peak=1.0, warmup_epochs=1, anneal_start=5, anneal_end=6, tau=0.1)
    _, metrics, traj = run(data_dir, tmp_path / "run", RouteSpec(anti_term=True), crop="whole", pull=pull)
    assert len(metrics) == 6 and np.isfinite(traj["val_loss"]).all()


def test_a_resumed_routed_run_is_the_straight_run(data_dir, tmp_path):
    from sca.compute.training import resume_state_dir

    spec = RouteSpec(push_slices=(0, 1))
    straight, m1, t1 = run(data_dir, tmp_path / "straight", spec, keep_epochs=(2, 4))
    run(data_dir, tmp_path / "stopped", spec, stop_epoch=3, keep_epochs=(2, 4))
    resumed, m2, t2 = run(
        data_dir, tmp_path / "resumed", spec, keep_epochs=(2, 4), resume_from=resume_state_dir(tmp_path / "stopped")
    )
    for a, b in zip(
        jax.tree.leaves(eqx.filter(straight, eqx.is_array)),
        jax.tree.leaves(eqx.filter(resumed, eqx.is_array)),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
    assert m1 == m2
    np.testing.assert_array_equal(t1["m_op1"], t2["m_op1"])


def test_roles_limit_the_mask_to_some_positions_of_a_labelled_context():
    data, ops = corpus()
    mc, dc = model_config(), data_config()
    args = (data, dc, mc, 4, np.random.default_rng(3), spec_of(ops), NEWLINE, 8)
    whole = list(sample_routed_batches(*args))
    args = (data, dc, mc, 4, np.random.default_rng(3), spec_of(ops), NEWLINE, 8)
    some = list(sample_routed_batches(*args, roles=(3,), role_period=4))
    assert sum(w[2].sum() for w in whole) > 0
    for w, s in zip(whole, some, strict=True):
        np.testing.assert_array_equal(w[0], s[0])  # the same batches
        assert np.all(s[2] <= w[2])  # a subset of the labelled positions
    kept = sum(s[2].sum() for s in some)
    assert 0 < kept < sum(w[2].sum() for w in whole)


def test_set_aside_parts_can_be_added_beside_a_full_model():
    """A head and units beyond the usual sizes (attention wider than the stream) can be set aside and removed."""
    mc = ModelConfig(vocab_size=64, block_size=32, n_embd=16, n_head=3, n_head_dim=8, n_ff=64, n_layer=3)
    m = build_model(mc, key=jr.key(0))
    spec = SetAside(heads=(2,), units=tuple(range(32, 40)))
    idx = jnp.asarray(np.random.default_rng(1).integers(1, 30, size=(2, 32)))
    _, full = m.stream_and_logits(idx)
    _, off = stream_and_logits_set_aside(m, idx, spec, jnp.ones(idx.shape))
    _, removed = remove_set_aside(m, spec).stream_and_logits(idx)
    assert not np.allclose(np.asarray(full), np.asarray(off))
    np.testing.assert_allclose(np.asarray(off), np.asarray(removed), atol=1e-5)


def test_focus_temperatures_given_per_step_match_the_fixed_ones_and_soften_the_focus():
    L1, B, T, C = 3, 1, 6, 4
    rng = np.random.default_rng(0)
    states = jnp.asarray(rng.normal(size=(L1, B, T, C)).astype(np.float32))
    labelled, line_id = jnp.ones((B, T)), jnp.zeros((B, T), int)
    args = (states, labelled, line_id, 1, jnp.asarray(1.0), jnp.zeros(L1))
    spec = RouteSpec(slices=(1, 2), tau=0.1, slice_tau=0.1, scheduled_focus=True)
    fixed = routing_masks(*args, spec)
    same = routing_masks(*args, spec, (jnp.asarray(0.1), jnp.asarray(0.1)))
    soft = routing_masks(*args, spec, (jnp.asarray(10.0), jnp.asarray(10.0)))
    np.testing.assert_allclose(same, fixed, rtol=1e-5)
    # A soft focus spreads the routed gradient: the axis weights at the pulled slices are closer to 1 everywhere.
    assert float(jnp.abs(soft[1:, ..., 0] - 1).max()) < float(jnp.abs(fixed[1:, ..., 0] - 1).max())


def test_a_selecting_focus_masks_the_leading_position_and_leaves_the_axis_gradient_whole():
    L1, B, T, C = 3, 2, 6, 4
    rng = np.random.default_rng(1)
    states = jnp.asarray(rng.normal(size=(L1, B, T, C)).astype(np.float32))
    # Two lines in the first window (the second one unlabelled), one labelled line in the second window.
    labelled = jnp.asarray([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]], jnp.float32)
    line_id = jnp.asarray([[0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 2, 2]])
    args = (states, labelled, line_id, 3, jnp.asarray(1.0), jnp.zeros(L1))
    masks = routing_masks(*args, RouteSpec(slices=(1, 2), tau=0.1, slice_tau=0.1, focus_selects=True))
    off, axis = masks[..., 1], masks[..., 0]
    np.testing.assert_allclose(axis, 1.0, rtol=1e-6)  # the gradient along e₁ passes everywhere
    np.testing.assert_allclose(off[0], 1.0)  # the embedding slice is not pulled
    np.testing.assert_allclose(off[1:, 0, 3:], 1.0)  # an unlabelled line keeps its gradient
    # In each labelled line and pulled slice, the position that leans most to e₁ has the whole mask.
    cos = np.asarray(states[..., 0] / jnp.linalg.norm(states, axis=-1))
    for sl in (1, 2):
        for b, span in ((0, slice(0, 3)), (1, slice(0, 6))):
            line = np.asarray(off[sl, b, span])
            assert line.min() < 1e-6 and int(line.argmin()) == int(cos[sl, b, span].argmax())
            assert (line >= 0).all() and (line <= 1).all()
    # A soft temperature spreads the mask over more of the line; a sharp one leaves the other positions free.
    soft = routing_masks(*args, RouteSpec(slices=(1, 2), tau=10.0, focus_selects=True))[1:, 1, :, 1]
    sharp = routing_masks(*args, RouteSpec(slices=(1, 2), tau=0.01, focus_selects=True))[1:, 1, :, 1]
    assert float(soft.mean()) < float(off[1:, 1].mean()) < float(sharp.mean())
    # Over slices too: one position of the line has the whole mask at one slice, and no slice is masked more.
    both = RouteSpec(slices=(1, 2), tau=0.1, slice_tau=0.1, focus_selects=True, focus_selects_slices=True)
    over = routing_masks(*args, both)[1:, 1, :, 1]
    assert int((over < 1e-6).sum()) == 1 and bool((over >= off[1:, 1] - 1e-6).all())
    # A focus on the size of the alignment gives the whole mask to the position that leans most in either direction.
    sized = routing_masks(*args, RouteSpec(slices=(1, 2), tau=0.1, slice_tau=0.1, focus_selects=True, focus_abs=True))
    for sl in (1, 2):
        line = np.asarray(sized[sl, 1, :, 1])
        assert int(line.argmin()) == int(np.abs(cos[sl, 1]).argmax())


def test_a_writer_decay_shrinks_only_the_axis_rows_of_the_writers():
    m0 = model()
    n = len(m0.transformer.blocks)
    decayed = decay_writer_rows(m0, jnp.full(n + 1, 0.5), (0,))
    for b0, b1 in zip(m0.transformer.blocks, decayed.transformer.blocks, strict=True):
        for w0, w1 in ((b0.attn.proj.weight, b1.attn.proj.weight), (b0.mlp.proj.weight, b1.mlp.proj.weight)):
            np.testing.assert_allclose(w1[0], 0.5 * w0[0], rtol=1e-6)
            np.testing.assert_allclose(w1[1:], w0[1:])
        np.testing.assert_allclose(b1.attn.qkv.weight, b0.attn.qkv.weight)
    np.testing.assert_allclose(decayed.transformer.wte, m0.transformer.wte)


def test_an_update_mute_scales_only_the_gradient_that_grows_an_axis_row():
    m0 = model()
    n = len(m0.transformer.blocks)
    grads = jax.tree.map(jnp.ones_like, eqx.filter(m0, eqx.is_inexact_array))
    muted = mute_writer_growth(grads, m0, jnp.full(n + 1, 0.75), (0,))
    w = m0.transformer.blocks[0].attn.proj.weight
    g = muted.transformer.blocks[0].attn.proj.weight
    # A gradient of +1 moves a weight down: away from zero where the weight is negative.
    np.testing.assert_allclose(g[0], jnp.where(w[0] < 0, 0.25, 1.0), rtol=1e-6)
    np.testing.assert_allclose(g[1:], 1.0)
    np.testing.assert_allclose(muted.transformer.blocks[0].mlp.fc.weight, 1.0)


def test_an_update_mute_at_zero_weight_and_a_decay_at_zero_weight_are_the_plain_step():
    _, plain, task0 = reader_step(RouteSpec(), np.zeros((2, 32)))
    for spec in (RouteSpec(update_mute=True), RouteSpec(writer_decay=True)):
        _, other, task1 = reader_step(spec, np.zeros((2, 32)))
        np.testing.assert_allclose(float(task0), float(task1), rtol=1e-5)
        leaves_close(other, plain, atol=1e-5)


def _grads_of(m, x, masks, block_local):
    def loss(p):
        _, logits = stream_and_logits_routed(p, x, masks, None, block_local)
        return jnp.sum(logits**2)

    return eqx.filter_grad(loss)(m)


def test_a_block_local_forward_is_the_model_forward():
    m = model()
    x = jr.randint(jr.key(1), (2, 12), 4, 30)
    ones = jnp.ones((len(m.transformer.blocks) + 1, 2, 12, model_config().n_embd))
    states, logits = stream_and_logits_routed(m, x, ones * 0.3, None, True)
    assert jnp.array_equal(states, m.residual_stream(x))
    assert jnp.array_equal(logits, stream_and_logits_routed(m, x, ones)[1])


def test_block_local_masks_of_ones_give_the_plain_gradient():
    m = model()
    x = jr.randint(jr.key(1), (2, 12), 4, 30)
    ones = jnp.ones((len(m.transformer.blocks) + 1, 2, 12, model_config().n_embd))
    leaves_close(_grads_of(m, x, ones, True), _grads_of(m, x, ones, False), atol=1e-5)


def test_a_block_local_mask_stops_only_the_block_that_writes_its_slice():
    m = model()
    x = jr.randint(jr.key(1), (2, 12), 4, 30)
    ones = jnp.ones((len(m.transformer.blocks) + 1, 2, 12, model_config().n_embd))
    masks = ones.at[2].set(0.0)  # slice 2, written by block 1
    local, plain = _grads_of(m, x, masks, True), _grads_of(m, x, ones, False)
    backprop = _grads_of(m, x, masks, False)
    blocks = lambda g: g.transformer.blocks  # noqa: E731
    assert all(jnp.all(a == 0) for a in jax.tree.leaves(eqx.filter(blocks(local)[1], eqx.is_inexact_array)))
    # The blocks before it learn as with no mask; on the backprop they learn nothing either.
    leaves_close(blocks(local)[0], blocks(plain)[0], atol=1e-5)
    leaves_close(blocks(local)[2], blocks(plain)[2], atol=1e-5)
    assert all(jnp.all(a == 0) for a in jax.tree.leaves(eqx.filter(blocks(backprop)[0], eqx.is_inexact_array)))
