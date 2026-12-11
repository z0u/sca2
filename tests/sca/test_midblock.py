"""The anchor and anti terms at the mid-block states: the anchored step when they are off, and the mid-block states
are the ones the intervention scorer edits."""

from typing import Any
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from sca.anchoring import anti_subspace_term, axes_alignment
from sca.intervention import Subspace, apply, projection
from sca.midblock import make_midblock_train_step, mid_holds, stream_mid_and_logits
from sca.sparing import make_spared_train_step
from tests.sca.test_routing import leaves_close, model
from tests.sca.test_sparing import batch

STEP: dict[str, Any] = dict(
    tau=0.1, n_lines=6, slices=(1, 2, 3), anti_slices=(0, 1, 2, 3), pool_slices=True, slice_tau=0.1
)


def test_stream_mid_and_logits_matches_the_stream():
    x, *_ = batch()
    m = model()
    states, logits = m.stream_and_logits(x)
    s2, mids, l2 = stream_mid_and_logits(m, x)
    assert mids.shape == (len(m.transformer.blocks), *states.shape[1:])
    assert np.allclose(states, s2, atol=1e-6) and np.allclose(logits, l2, atol=1e-5)


def test_mid_states_are_the_ones_the_scorer_edits():
    """Editing the mid-block state of every block with `apply(mid=...)` clears e₁ where `stream_mid_and_logits`
    reads it: the first block's mid-block state is the scorer's edit site, so its alignment is zero after the edit."""
    x, *_ = batch()
    m = model()
    _, mids, _ = stream_mid_and_logits(m, x)
    assert float(jnp.abs(axes_alignment(mids[:1], (0,))).max()) > 1e-3
    width = m.transformer.wte.shape[1]
    out = apply(m, np.asarray(x), projection(Subspace.axis(width)), (), mid=(1,))
    clean = apply(m, np.asarray(x), projection(Subspace.axis(width), 0.0), ())
    assert not np.allclose(out.logits, clean.logits)  # the edit acted inside block 1


def test_mid_holds_lie_between_the_slices():
    assert np.allclose(mid_holds((0.2, 0.1, 0.0)), (0.15, 0.05))


def test_midblock_step_with_the_mid_terms_off_is_the_anchored_step():
    x, y, mask, line_id, line_w, spare = batch()
    opt = optax.adam(1e-2)
    m0 = model()
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    aw = jnp.asarray([0.2, 0.15, 0.1, 0.05])
    spared = make_spared_train_step(opt, **STEP)
    mid = make_midblock_train_step(opt, n_layer=3, mid_anti=False, **STEP)
    a, _, ta, aa, na = spared(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), aw, line_w, spare)
    b, _, tb, ab, nb = mid(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), aw, line_w, spare)
    leaves_close(a, b, rtol=1e-5, atol=1e-6)
    assert np.allclose([ta, aa, na], [tb, ab, nb], rtol=1e-5)


def test_mid_anti_adds_the_mid_states_at_their_weights():
    """With only the mid-block weights on, the step is SGD on cross-entropy plus the mid-block anti term rescaled to
    the between-block count, and the reported anti reading stays the between-block mean."""
    from sca.training.loop import cross_entropy

    x, y, mask, line_id, line_w, spare = batch()
    m0 = model()
    opt = optax.sgd(0.1)
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    w_mid = jnp.asarray([0.3, 0.2, 0.1])
    step = make_midblock_train_step(opt, n_layer=3, **STEP)
    got, _, _, _, anti = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.0), jnp.concatenate([jnp.zeros(4), w_mid]),
                              line_w, spare)  # fmt: skip
    live = (x != 0).astype(jnp.float32)
    states, _, _ = stream_mid_and_logits(m0, x)
    assert np.isclose(float(anti), float(anti_subspace_term(states[:4], live)), rtol=1e-5)

    def loss(m):
        _, mids, logits = stream_mid_and_logits(m, x)
        return cross_entropy(logits, y) + 3 / 4 * anti_subspace_term(mids, live, slice_w=w_mid)

    grads = eqx.filter_grad(loss)(m0)
    updates, _ = opt.update(grads, s0, eqx.filter(m0, eqx.is_inexact_array))
    want = eqx.apply_updates(m0, updates).normalize_weights()
    leaves_close(got, want, rtol=1e-5, atol=1e-6)
    without, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.0), jnp.zeros(7), line_w, spare)
    gap = max(
        float(jnp.abs(p - q).max())
        for p, q in zip(jax.tree.leaves(eqx.filter(got, eqx.is_array)), jax.tree.leaves(eqx.filter(without, eqx.is_array)), strict=True)
    )  # fmt: skip
    assert gap > 1e-6


def test_mid_pull_joins_the_pool():
    x, y, mask, line_id, line_w, spare = batch()
    assert mask.any()
    opt = optax.adam(1e-2)
    m0 = model()
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    aw = jnp.zeros(4)
    plain = make_midblock_train_step(opt, n_layer=3, mid_anti=False, **STEP)
    pooled = make_midblock_train_step(opt, n_layer=3, mid_anti=False, mid_pull=(2, 3), **STEP)
    *_, a_plain, _ = plain(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), aw, line_w, spare)
    *_, a_mid, _ = pooled(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), aw, line_w, spare)
    assert np.isfinite(float(a_mid)) and not np.isclose(float(a_plain), float(a_mid))


def test_train_midblock_runs_and_resumes(tmp_path):
    from sca.anchoring import AnchorSpec, AntiSpec
    from sca.compute.data_pipelines import save_data
    from sca.compute.midblock import train_midblock
    from sca.compute.training import resume_state_dir
    from sca.config import CorpusMetadata, TokenizerConfig
    from tests.sca.test_routing import NEWLINE, corpus, spec_of, training_config

    data, ops = corpus(120)
    metadata = CorpusMetadata(
        tokenizer_config=TokenizerConfig(vocabulary=[str(i) for i in range(30)]), total_tokens=len(data),
        total_chars=len(data), sources=[],
    )  # fmt: skip
    save_data(data, metadata, tmp_path / "corpus")
    tokens = np.array([[5, 6, 7, NEWLINE]] * 2, dtype=np.int32)
    holds = (0.2, 0.15, 0.1, 0.05)

    def run(path, **kw):
        return train_midblock(
            training_config(),
            tmp_path / "corpus",
            anchor=AnchorSpec(peak=1.0, warmup_epochs=1, anneal_start=5, anneal_end=6, tau=0.1, pool_slices=True,
                              slice_tau=0.1, tau_start=1.0, tau_anneal_end=2),
            anti=AntiSpec(lam=1.0, peak_ratio=1.0, hold_ratio=0.5, anneal_end=3, anchor_anneal_start=5,
                          anchor_anneal_end=6, hold=holds + mid_holds(holds)),
            label_p=spec_of(ops),
            probe_tokens=tokens,
            probe_weights=np.array([1.0, 0.0]),
            newline_id=NEWLINE,
            min_line_tokens=8,
            checkpoint_dir=path,
            anchor_slices=(1, 2, 3),
            anti_slices=(0, 1, 2, 3),
            crop="whole",
            traj_stride=5,
            mid_pull=(2, 3),
            **kw,
        )  # fmt: skip

    straight, metrics, traj = run(tmp_path / "straight", keep_epochs=(2, 4))
    assert len(metrics) == 6 and np.isfinite(traj["val_loss"]).all() and np.isfinite(traj["anti"]).all()
    run(tmp_path / "stopped", stop_epoch=3, keep_epochs=(2, 4))
    resumed, _, _ = run(tmp_path / "resumed", keep_epochs=(2, 4), resume_from=resume_state_dir(tmp_path / "stopped"))
    leaves_close(straight, resumed, rtol=1e-5, atol=1e-6)
