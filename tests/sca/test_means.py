"""The mean-difference term: zero without labels, a hand computation at τ = ∞, and the step around it."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from sca.means import make_mean_difference_train_step, mean_difference_term
from sca.sparing import make_spared_train_step
from tests.sca.test_routing import leaves_close, model
from tests.sca.test_sparing import batch


def _states(x):
    states, _ = model().stream_and_logits(x)
    return states[1:4], (x != 0).astype(jnp.float32)


def test_no_labelled_line_means_no_term():
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    none = jnp.zeros_like(mask)
    assert float(mean_difference_term(states, none, line_id, 6, 0.1, live)) == 0.0


def test_the_term_at_infinite_tau_is_the_cosine_of_the_difference_of_plain_means():
    x, y, mask, line_id, line_w, _ = batch()
    assert mask.any()
    states, live = _states(x)
    s, m, lid, lv = (np.asarray(a) for a in (states, mask, line_id, live))
    member = (lid[..., None] == np.arange(6)) & (m[..., None] > 0)  # (B, T, N)
    labeled = member.sum(1) > 0  # (B, N)
    per_line = np.einsum("btn,lbtc->lbnc", member, s) / np.maximum(member.sum(1), 1)[None, :, :, None]
    z_c = per_line[:, labeled].mean(axis=1)  # (L, C)
    unl = lv * ~(member & labeled[:, None, :]).any(-1)
    z_nc = np.einsum("bt,lbtc->lc", unl, s) / unl.sum()
    d = z_c - z_nc
    expected = float((1.0 - d[:, 0] / np.linalg.norm(d, axis=-1)).mean())
    got = float(mean_difference_term(states, mask, line_id, 6, float("inf"), live))
    assert np.isclose(got, expected, rtol=1e-5)


def test_sharper_tau_pools_toward_the_best_aligned_position():
    """At a finite τ the labelled lines' states are pooled where cos is highest; the term stays finite and bounded."""
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    vals = [float(mean_difference_term(states, mask, line_id, 6, t, live)) for t in (float("inf"), 1.0, 0.1, 0.01)]
    assert all(np.isfinite(vals)) and all(0.0 <= v <= 2.0 for v in vals)
    assert not np.isclose(vals[0], vals[-1])


def test_the_contrast_narrows_the_second_class():
    """With a contrast mask the second class is the marked unlabelled positions alone; an empty contrast gives zero."""
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    full = float(mean_difference_term(states, mask, line_id, 6, 0.1, live))
    half = jnp.asarray((np.arange(x.shape[1]) % 2 == 0)[None, :].repeat(x.shape[0], 0), jnp.float32)
    narrowed = float(mean_difference_term(states, mask, line_id, 6, 0.1, live, contrast=half))
    assert np.isfinite(narrowed) and not np.isclose(full, narrowed)
    assert float(mean_difference_term(states, mask, line_id, 6, 0.1, live, contrast=jnp.zeros_like(live))) == 0.0


def test_omega_zero_is_the_spared_step():
    x, y, mask, line_id, line_w, spare = batch()
    opt = optax.adam(1e-2)
    m0 = model()
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    a, _, ta, aa, na = make_spared_train_step(
        opt, tau=0.1, n_lines=6, slices=(1, 2, 3), pool_slices=True, slice_tau=0.1
    )(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.2), line_w, spare)
    b, _, tb, ab, nb, om = make_mean_difference_train_step(opt, 0.0, tau=0.1, n_lines=6, slices=(1, 2, 3), pool_slices=True, slice_tau=0.1)(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.2), line_w, spare)  # fmt: skip
    leaves_close(a, b, rtol=1e-6, atol=1e-7)
    assert np.allclose([ta, aa, na], [tb, ab, nb], rtol=1e-6) and 0.0 <= float(om) <= 2.0


def test_pull_zero_drops_the_anchor_term_from_the_update():
    """With the pull scaled to zero the anchor weight no longer moves the update; the anchor reading is still returned."""
    x, y, mask, line_id, line_w, spare = batch()
    opt = optax.adam(1e-2)
    m0 = model()
    s0 = opt.init(eqx.filter(m0, eqx.is_inexact_array))
    step = make_mean_difference_train_step(opt, 1.0, tau=0.1, n_lines=6, slices=(1, 2, 3), pull=0.0)
    a, _, _, aa, _, _ = step(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.0), line_w, spare)
    b, *_ = step(m0, s0, x, y, mask, line_id, jnp.asarray(5.0), jnp.asarray(0.0), line_w, spare)
    assert float(aa) > 0.0
    full = make_mean_difference_train_step(opt, 1.0, tau=0.1, n_lines=6, slices=(1, 2, 3))
    c, *_ = full(m0, s0, x, y, mask, line_id, jnp.asarray(0.5), jnp.asarray(0.0), line_w, spare)
    gap = max(
        float(jnp.abs(p - q).max())
        for p, q in zip(jax.tree.leaves(eqx.filter(a, eqx.is_array)), jax.tree.leaves(eqx.filter(c, eqx.is_array)), strict=True)
    )  # fmt: skip
    assert gap > 1e-6


def test_the_term_trains_down():
    """Steps on the term alone (no task gradient worth the name) lower its reading on the same batch."""
    x, y, mask, line_id, line_w, spare = batch()
    opt = optax.adam(1e-2)
    m = model()
    s = opt.init(eqx.filter(m, eqx.is_inexact_array))
    step = make_mean_difference_train_step(opt, 50.0, tau=0.1, n_lines=6, slices=(1, 2, 3))
    readings = []
    for _ in range(12):
        m, s, _, _, _, om = step(m, s, x, y, mask, line_id, jnp.asarray(1.0), jnp.asarray(0.0), line_w, spare)
        readings.append(float(om))
    assert readings[-1] < readings[0]


def test_train_spared_with_omega_runs(tmp_path):
    from sca.anchoring import AnchorSpec, AntiSpec
    from sca.compute.data_pipelines import save_data
    from sca.compute.sparing import train_spared
    from sca.config import CorpusMetadata, TokenizerConfig
    from tests.sca.test_routing import NEWLINE, corpus, spec_of, training_config

    data, ops = corpus(120)
    metadata = CorpusMetadata(
        tokenizer_config=TokenizerConfig(vocabulary=[str(i) for i in range(30)]), total_tokens=len(data),
        total_chars=len(data), sources=[],
    )  # fmt: skip
    save_data(data, metadata, tmp_path / "corpus")
    tokens = np.array([[5, 6, 7, NEWLINE]] * 2, dtype=np.int32)
    _, metrics, traj = train_spared(
        training_config(),
        tmp_path / "corpus",
        anchor=AnchorSpec(peak=1.0, warmup_epochs=1, anneal_start=5, anneal_end=6, tau=0.1, pool_slices=True,
                          slice_tau=0.1, tau_start=1.0, tau_anneal_end=2),
        anti=AntiSpec(lam=1.0, peak_ratio=1.0, hold_ratio=0.5, anneal_end=3, anchor_anneal_start=5,
                      anchor_anneal_end=6, hold=(0.2, 0.1, 0.05)),
        spare=np.zeros(len(ops), bool),
        label_p=spec_of(ops),
        probe_tokens=tokens,
        probe_weights=np.array([1.0, 0.0]),
        newline_id=NEWLINE,
        min_line_tokens=8,
        checkpoint_dir=tmp_path / "run",
        anchor_slices=(1, 2, 3),
        crop="whole",
        traj_stride=5,
        omega=1.0,
    )  # fmt: skip
    assert len(metrics) == 6 and np.isfinite(traj["omega"]).all() and traj["omega"].max() > 0


def _common_token(x) -> int:
    """The test corpus has no `=`; the batch's most frequent token stands in for it."""
    return int(np.bincount(np.asarray(x).ravel())[4:].argmax() + 4)


def _after(x, token: int):
    return jnp.pad((x[:, :-1] == token).astype(jnp.float32), ((0, 0), (1, 0)))


def test_the_role_matched_oracle_at_infinite_tau_compares_answers_with_answers():
    """With `first`, z_c is the plain mean over the labelled lines' answers and z_¬c leaves the labelled lines out."""
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    ans = _after(x, _common_token(x))
    s, m, lid, lv, an = (np.asarray(a) for a in (states, mask, line_id, live, ans))
    line_of = lid[..., None] == np.arange(6)
    labeled = (line_of & (m[..., None] > 0)).sum(1) > 0  # (B, N)
    in_lab = (line_of & labeled[:, None, :]).any(-1)
    first = lv * an * in_lab
    assert first.sum() > 0
    z_c = np.einsum("bt,lbtc->lc", first, s) / first.sum()
    second = lv * ~in_lab * an
    z_nc = np.einsum("bt,lbtc->lc", second, s) / second.sum()
    d = z_c - z_nc
    expected = float((1.0 - d[:, 0] / np.linalg.norm(d, axis=-1)).mean())
    got = float(mean_difference_term(states, mask, line_id, 6, float("inf"), live, contrast=ans, first=ans))
    assert np.isclose(got, expected, rtol=1e-5)


def test_matched_pooling_at_infinite_tau_is_the_mean_of_per_line_means():
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    s, m, lid, lv = (np.asarray(a) for a in (states, mask, line_id, live))
    line_of = lid[..., None] == np.arange(6)
    member = line_of & (m[..., None] > 0)
    labeled = member.sum(1) > 0
    per_line = np.einsum("btn,lbtc->lbnc", member, s) / np.maximum(member.sum(1), 1)[None, :, :, None]
    z_c = per_line[:, labeled].mean(axis=1)
    cand = line_of & (lv > 0)[..., None] & ~labeled[:, None, :]
    has = cand.any(1)
    means = np.einsum("btn,lbtc->lbnc", cand, s) / np.maximum(cand.sum(1), 1)[None, :, :, None]
    z_nc = means[:, has].mean(axis=1)
    d = z_c - z_nc
    expected = float((1.0 - d[:, 0] / np.linalg.norm(d, axis=-1)).mean())
    got = float(mean_difference_term(states, mask, line_id, 6, float("inf"), live, matched=True))
    assert np.isclose(got, expected, rtol=1e-5)


def test_matched_pooling_at_a_finite_tau_reads_each_line_near_its_best_match():
    x, y, mask, line_id, line_w, _ = batch()
    states, live = _states(x)
    vals = [
        float(mean_difference_term(states, mask, line_id, 6, t, live, matched=True)) for t in (float("inf"), 0.1, 0.01)
    ]
    plain = float(mean_difference_term(states, mask, line_id, 6, 0.1, live))
    assert all(np.isfinite(vals)) and all(0.0 <= v <= 2.0 for v in vals)
    assert not np.isclose(vals[0], vals[-1]) and not np.isclose(vals[1], plain)


def test_both_after_needs_after_token():
    import pytest

    with pytest.raises(ValueError):
        make_mean_difference_train_step(optax.adam(1e-2), 1.0, tau=0.1, n_lines=6, both_after=True)


def test_the_matched_and_role_matched_steps_run_and_train_down():
    x, y, mask, line_id, line_w, spare = batch()
    opt = optax.adam(1e-2)
    matched = make_mean_difference_train_step(opt, 50.0, tau=0.1, n_lines=6, slices=(1, 2, 3), matched=True)
    role_matched = make_mean_difference_train_step(
        opt, 50.0, tau=0.1, n_lines=6, slices=(1, 2, 3), after_token=_common_token(x), both_after=True
    )
    for step in (matched, role_matched):
        m = model()
        s = opt.init(eqx.filter(m, eqx.is_inexact_array))
        readings = []
        for _ in range(12):
            m, s, _, _, _, om = step(m, s, x, y, mask, line_id, jnp.asarray(1.0), jnp.asarray(0.0), line_w, spare)
            readings.append(float(om))
        assert readings[0] > 0.0 and readings[-1] < readings[0]
