"""The anchor with a spared anti term: the anchored step when nothing is spared, and the spared contexts leave the term."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from sca.anchoring import anti_subspace_term, make_anchored_train_step
from sca.routing import sample_routed_batches
from sca.sparing import make_spared_train_step, spare_draw
from tests.sca.test_routing import NEWLINE, corpus, data_config, leaves_close, model, model_config, spec_of


def batch(spare=None, seed: int = 3):
    data, ops = corpus()
    return next(
        sample_routed_batches(
            data, data_config(), model_config(), 1, np.random.default_rng(seed), spec_of(ops), NEWLINE, 8,
            crop="whole", retain=spare,
        )
    )  # fmt: skip


def test_spare_draw_marks_the_anchored_op_alone():
    _, ops = corpus()
    spared = spare_draw(ops, 0)
    assert spared.shape == ops.shape and (spared == (ops == 0)).all()


@pytest.mark.parametrize("vector", [False, True])
def test_spared_step_with_nothing_spared_is_the_anchored_step(vector):
    x, y, mask, line_id, line_w, spare = batch()
    assert not spare.any()
    opt = optax.adam(1e-2)
    m0 = model()
    anchored = make_anchored_train_step(opt, tau=0.1, n_lines=6, slices=(1, 2, 3), pool_slices=True, slice_tau=0.1)
    spared = make_spared_train_step(opt, tau=0.1, n_lines=6, slices=(1, 2, 3), pool_slices=True, slice_tau=0.1)
    w = jnp.asarray(0.5)
    aw = jnp.asarray([0.2, 0.1, 0.05]) if vector else jnp.asarray(0.2)
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    a, _, ta, aa, na = anchored(m0, s0, x, y, mask, line_id, w, aw, line_w)
    b, _, tb, ab, nb = spared(m0, s0, x, y, mask, line_id, w, aw, line_w, spare)
    leaves_close(a, b, rtol=1e-6, atol=1e-7)
    assert np.allclose([ta, aa, na], [tb, ab, nb], rtol=1e-6)


def test_a_spared_context_leaves_the_anti_term():
    """The anti reading over the unspared positions is the term over those positions alone."""
    _, ops = corpus()
    x, y, mask, line_id, line_w, spare = batch(spare_draw(ops, 0))
    assert spare.any() and not spare.all()
    assert not (spare.astype(bool) & ~(x != 0)).any()  # pad is never spared
    m0 = model()
    states, _ = m0.stream_and_logits(x)
    live = (x != 0).astype(jnp.float32)
    expected = anti_subspace_term(states[1:], live * (1.0 - spare))
    opt = optax.adam(1e-2)
    spared = make_spared_train_step(opt, tau=0.1, n_lines=6, slices=(1, 2, 3))
    _, _, _, _, anti = spared(
        m0, opt.init(eqx.filter(m0, eqx.is_inexact_array)), x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.2),
        line_w, spare,
    )  # fmt: skip
    assert np.isclose(float(anti), float(expected), rtol=1e-5)
    assert not np.isclose(float(anti), float(anti_subspace_term(states[1:], live)), rtol=1e-3)


def test_sparing_changes_the_update_only_through_the_anti_term():
    """With the anti weight at zero, sparing changes nothing; with it on, the spared and unspared steps differ."""
    _, ops = corpus()
    x, y, mask, line_id, line_w, spare = batch(spare_draw(ops, 0))
    opt = optax.adam(1e-2)
    m0 = model()
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    step = make_spared_train_step(opt, tau=0.1, n_lines=6, slices=(1, 2, 3))
    none = jnp.zeros_like(spare)
    a, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.0), line_w, none)
    b, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.0), line_w, spare)
    leaves_close(a, b, rtol=1e-6, atol=1e-7)
    c, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.2), line_w, none)
    d, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.2), line_w, spare)
    gap = max(
        float(jnp.abs(p - q).max())
        for p, q in zip(jax.tree.leaves(eqx.filter(c, eqx.is_array)), jax.tree.leaves(eqx.filter(d, eqx.is_array)), strict=True)
    )  # fmt: skip
    assert gap > 1e-6


def test_train_spared_runs_and_resumes(tmp_path):
    from sca.anchoring import AnchorSpec, AntiSpec
    from sca.compute.sparing import train_spared
    from sca.compute.training import resume_state_dir
    from tests.sca.test_routing import training_config

    from sca.compute.data_pipelines import save_data
    from sca.config import CorpusMetadata, TokenizerConfig

    data, ops = corpus(120)
    metadata = CorpusMetadata(
        tokenizer_config=TokenizerConfig(vocabulary=[str(i) for i in range(30)]), total_tokens=len(data),
        total_chars=len(data), sources=[],
    )  # fmt: skip
    save_data(data, metadata, tmp_path / "corpus")
    tokens = np.array([[5, 6, 7, NEWLINE]] * 2, dtype=np.int32)

    def run(path, **kw):
        return train_spared(
            training_config(),
            tmp_path / "corpus",
            anchor=AnchorSpec(peak=1.0, warmup_epochs=1, anneal_start=5, anneal_end=6, tau=0.1, pool_slices=True,
                              slice_tau=0.1, tau_start=1.0, tau_anneal_end=2),
            anti=AntiSpec(lam=1.0, peak_ratio=1.0, hold_ratio=0.5, anneal_end=3, anchor_anneal_start=5,
                          anchor_anneal_end=6, hold=(0.2, 0.1, 0.05)),
            spare=spare_draw(ops, 0),
            label_p=spec_of(ops),
            probe_tokens=tokens,
            probe_weights=np.array([1.0, 0.0]),
            newline_id=NEWLINE,
            min_line_tokens=8,
            checkpoint_dir=path,
            anchor_slices=(1, 2, 3),
            crop="whole",
            traj_stride=5,
            **kw,
        )  # fmt: skip

    straight, metrics, traj = run(tmp_path / "straight", keep_epochs=(2, 4))
    assert len(metrics) == 6 and np.isfinite(traj["val_loss"]).all() and np.isfinite(traj["anti"]).all()
    assert metrics[-1].train_loss < metrics[0].train_loss
    run(tmp_path / "stopped", stop_epoch=3, keep_epochs=(2, 4))
    resumed, m2, _ = run(tmp_path / "resumed", keep_epochs=(2, 4), resume_from=resume_state_dir(tmp_path / "stopped"))
    leaves_close(straight, resumed, rtol=1e-5, atol=1e-6)
    assert len(m2) == 6
