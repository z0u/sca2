"""The training loop for the anchor with a spared anti term (`sca.sparing`).

`train_spared` is `sca.compute.training.train_anchored` with the anchored step swapped for `make_spared_train_step`
and the anchored sampler for `sca.routing.sample_routed_batches`, which draws the same batches and labels at the same
seed and adds a per-context mask, here the contexts the anti term spares. It keeps the anchored loop's trajectory,
kept checkpoints, and stop-and-resume. It is a separate function so that the anchored loop, and every result it has
trained, stays as it is; the fallback control and the embedding constraint are not carried over.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from sca.anchoring import PROMPT_SPAN, AnchorSpec, AntiSpec, Crop, LabelSpec, alignment, margin, softmin_weights
from sca.compute.data_pipelines import load_data
from sca.compute.model import save_checkpoint
from sca.compute.training import (
    SCAN_STEPS,
    _anti_at,
    _dispatch_sizes,
    _load_resume,
    _Prefetch,
    _save_resume,
    _scanned,
    kept_checkpoint_dir,
    resume_state_dir,
)
from sca.config import TrainingConfig
from sca.data.batches import batches_per_epoch, sample_batches, split_data
from sca.model import LanguageModel, build_model
from sca.routing import sample_routed_batches
from sca.means import make_mean_difference_train_step
from sca.sparing import make_spared_train_step
from sca.training.loop import eval_step
from sca.training.metrics import TrainingMetrics
from sca.training.optimizer import configure_optimizer
from sca.training.scheduler import configure_schedule
from mini.progress import emit_metrics, emit_progress, expect_metrics


def train_spared(  # noqa: C901 — `train_anchored`'s loop, with its options
    config: TrainingConfig,
    data_dir: Path,
    *,
    anchor: AnchorSpec,
    anti: AntiSpec,
    spare: np.ndarray,
    label_p: LabelSpec,
    probe_tokens: np.ndarray,
    probe_weights: np.ndarray,
    newline_id: int,
    min_line_tokens: int,
    checkpoint_dir: Path,
    anchor_slices: tuple[int, ...] | None = None,
    anti_slices: tuple[int, ...] | None = None,
    crop: Crop | None = None,
    checkpoint_every: int | None = None,
    traj_stride: int = 50,
    n_val_batches: int = 4,
    on_record: Callable[[int, LanguageModel], None] | None = None,
    loss_mask: np.ndarray | None = None,
    stop_epoch: int | None = None,
    keep_epochs: tuple[int, ...] = (),
    resume_from: Path | None = None,
    omega: float = 0.0,
    after_token: int | None = None,
    pull: float = 1.0,
    both_after: bool = False,
    matched: bool = False,
) -> tuple[LanguageModel, list[TrainingMetrics], dict[str, np.ndarray]]:
    """Train with the anchor and an anti term that leaves the *spare* contexts out, recording the anchored trajectory.

    *omega* above zero adds the mean-difference term (`sca.means`) at that multiple of the anchor weight; the
    trajectory then carries its reading as `omega`. *after_token* narrows its second class to the positions after
    that token, and *pull* scales the anchor term (zero replaces the pull with the mean-difference term). *both_after*
    takes its first class at those positions too, and *matched* pools its second class within each unlabelled line at
    the position most like the first (`make_mean_difference_train_step`).

    *spare* is a boolean per context, indexed like the labels' `context_op` (`sca.sparing.spare_draw` for the
    oracle's set). Every other argument is `train_anchored`'s, for a pooled anchor (`anchor.tau` set) under `context`
    keying. The trajectory's `anti` is the term over the unspared positions, as trained.
    """
    if anchor.tau is None:
        raise ValueError("the spared step pools its pull, so anchor.tau must be set")
    data, metadata = load_data(data_dir)
    assert metadata.tokenizer_config.vocab_size <= config.model.vocab_size, "Vocab size mismatch"

    model = build_model(config.model, key=jr.key(config.seed))
    rng = np.random.default_rng(config.seed)
    train_data, val_data = split_data(data, config.data.train_split)
    epoch_length = batches_per_epoch(len(train_data), config.data, config.model)
    val_length = batches_per_epoch(len(val_data), config.data, config.model, oversample=1)
    if checkpoint_every is None:
        checkpoint_every = max(1, config.scheduler.epochs // 50)

    schedule = configure_schedule(config.scheduler, config.optimizer.learning_rate, epoch_length)
    optimizer = configure_optimizer(model, config.optimizer, schedule)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    n_lines = config.model.block_size // min_line_tokens + 2
    if omega == 0 and pull != 1.0:
        raise ValueError("pull scales the anchor term only alongside the mean-difference term (omega > 0)")
    make_step = (
        make_spared_train_step
        if omega == 0
        else partial(
            make_mean_difference_train_step,
            omega=omega,
            after_token=after_token,
            pull=pull,
            both_after=both_after,
            matched=matched,
        )
    )
    step_fn = make_step(
        optimizer,
        tau=anchor.tau,
        n_lines=n_lines,
        slices=anchor_slices,
        anti_slices=anti_slices,
        axes=anchor.axes,
        pool_slices=anchor.pool_slices,
        slice_tau=anchor.slice_tau,
        scheduled_tau=anchor.scheduled_tau,
    )
    extra = (0.0,) * (3 if omega == 0 else 2)  # outputs to the six the scan expects
    train_steps = _scanned(lambda *a, **kw: (*step_fn(*a, **kw), *extra), SCAN_STEPS, anchor.scheduled_tau)

    val_rng = np.random.default_rng(config.seed + 10_000)
    val_batches = list(sample_batches(val_data, config.data, config.model, max(n_val_batches, val_length), val_rng))
    total_steps = config.scheduler.epochs * epoch_length
    tokens_per_epoch = epoch_length * config.data.batch_size * config.model.block_size
    all_metrics: list[TrainingMetrics] = []
    keys = ("step", "epoch", "lr", "weight", "anti_weight", "m_op1", "m_span", "alpha_op1")
    traj: dict[str, list] = {
        k: [] for k in (*keys, "val_loss", "anchor", "anti", "pi", "alpha_roles", "m_line", "omega")
    }
    if anchor.scheduled_tau:
        traj["tau"] = []
    step = 0

    def record(
        step: int, weight: float, anti_weight, anchor_loss: float, anti_loss: float, omega_loss: float = 0.0
    ) -> None:
        alpha = alignment(model, probe_tokens, axes=anchor.axes)[:, :, :PROMPT_SPAN]
        m = margin(alpha, probe_weights)
        m_op1 = float(m[:, 0].mean())
        m_span = float(m.max(axis=1).mean())
        traj["alpha_op1"].append(float(alpha[:, :, 0].mean()))
        traj["alpha_roles"].append(alpha.mean(axis=1))
        m_line = float(margin(alpha, probe_weights).max(axis=1).mean())
        traj["m_line"].append(m_line)
        taus = anchor.taus(step / epoch_length)
        traj["pi"].append(np.einsum("lct,c->lt", softmin_weights(1.0 - alpha, taus[0]), probe_weights))
        if anchor.scheduled_tau:
            traj["tau"].append(taus)
        traj["step"].append(step)
        traj["epoch"].append(step / epoch_length)
        traj["lr"].append(float(jnp.asarray(schedule(step))))
        traj["weight"].append(weight)
        traj["anti_weight"].append(anti_weight)
        traj["m_op1"].append(m_op1)
        traj["m_span"].append(m_span)
        traj["val_loss"].append(float(np.mean([float(eval_step(model, x, y)) for x, y in val_batches])))
        traj["anchor"].append(anchor_loss)
        traj["anti"].append(anti_loss)
        traj["omega"].append(omega_loss)
        emit_metrics(m_op1=m_op1, m_span=m_span, m_line=m_line)
        if on_record is not None:
            on_record(len(traj["step"]) - 1, model)

    expect_metrics(loss="down", anchor="down", m_op1="up", m_span="up", m_line="up")
    end = config.scheduler.epochs if stop_epoch is None else stop_epoch
    start = 0
    if resume_from is not None:
        model, opt_state, state = _load_resume(resume_from, model, opt_state)
        if state["config"] != config.model_dump(mode="json"):
            raise ValueError("the resume state was written by a run with another config")
        if (state["epoch_length"], state["traj_stride"]) != (epoch_length, traj_stride):
            raise ValueError("the resume state was written with another epoch length or trajectory stride")
        start, step = state["epoch"], state["step"]
        if start >= end:
            raise ValueError(f"the resume state is at epoch {start}, which is not before the end ({end})")
        rng.bit_generator.state = state["rng"]
        traj.clear()
        traj.update(state["traj"])
        all_metrics = list(state["metrics"])
        if start in keep_epochs:
            save_checkpoint(model, config, all_metrics[-1], kept_checkpoint_dir(checkpoint_dir, start))

    anchor_losses, anti_losses, omega_losses = [0.0], [0.0], [0.0]
    for epoch in range(start, end):
        train_losses, anchor_losses, anti_losses, omega_losses = [], [], [], []
        batches = sample_routed_batches(
            train_data,
            config.data,
            config.model,
            epoch_length,
            rng,
            label_p,
            newline_id,
            min_line_tokens,
            crop=crop,
            retain=spare,
            loss_mask=loss_mask,
        )
        sizes = _dispatch_sizes(step, epoch_length, traj_stride)
        drawn = _Prefetch(batches, sizes)
        for n in sizes:
            stacked = drawn.get()
            ats = [epoch + (len(train_losses) + i) / epoch_length for i in range(n)]
            weights = [float(anchor(at)) for at in ats]
            anti_weights = [_anti_at(anti, at) for at in ats]
            taus = [anchor.taus(at) for at in ats]
            pad = SCAN_STEPS - n
            model, opt_state, outs = train_steps(
                model,
                opt_state,
                stacked,
                np.asarray(weights + [0.0] * pad, np.float32),
                np.asarray(anti_weights + [np.zeros_like(anti_weights[0])] * pad, np.float32),
                np.nan_to_num(np.asarray(taus + [taus[-1]] * pad, np.float32), nan=1.0, posinf=1.0),
                np.arange(SCAN_STEPS) < n,
            )
            loss, anchor_loss, anti_loss, omega_loss, *_ = np.asarray(outs[:n]).T.tolist()
            train_losses += loss
            anchor_losses += anchor_loss
            anti_losses += anti_loss
            omega_losses += omega_loss
            step += n
            emit_metrics(loss=loss[-1], anchor=anchor_loss[-1], anchor_weight=weights[-1])
            emit_progress(step, total_steps)
            if step % traj_stride == 0:
                record(step, weights[-1], anti_weights[-1], anchor_loss[-1], anti_loss[-1], omega_loss[-1])
        drawn.join()
        assert next(batches, None) is None

        val_losses = [
            float(eval_step(model, x, y))
            for x, y in sample_batches(val_data, config.data, config.model, val_length, rng)
        ]
        all_metrics.append(
            TrainingMetrics(
                epoch=epoch,
                learning_rate=float(jnp.asarray(schedule(step))),
                val_loss=float(np.mean(val_losses)),
                training_tokens=(epoch + 1) * tokens_per_epoch,
                train_loss=float(np.mean(train_losses)),
            )
        )
        if epoch > 0 and epoch % checkpoint_every == 0:
            save_checkpoint(model, config, all_metrics[-1], checkpoint_dir)
        if epoch + 1 in keep_epochs and epoch + 1 < end:
            save_checkpoint(model, config, all_metrics[-1], kept_checkpoint_dir(checkpoint_dir, epoch + 1))

    if end < config.scheduler.epochs:
        _save_resume(
            resume_state_dir(checkpoint_dir),
            model,
            opt_state,
            {
                "config": config.model_dump(mode="json"),
                "epoch_length": epoch_length,
                "traj_stride": traj_stride,
                "epoch": end,
                "step": step,
                "rng": rng.bit_generator.state,
                "traj": traj,
                "metrics": all_metrics,
            },
        )
    record(
        step,
        float(anchor(end)),
        _anti_at(anti, end),
        float(np.mean(anchor_losses)),
        float(np.mean(anti_losses)),
        float(np.mean(omega_losses)),
    )
    if all_metrics:
        save_checkpoint(model, config, all_metrics[-1], checkpoint_dir)
    return model, all_metrics, {k: np.asarray(v, dtype=np.float32) for k, v in traj.items()}
