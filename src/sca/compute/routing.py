"""The training loop for the gradient-masking methods (`sca.routing`): GR on e₁ and SGTM.

`train_routed` is `sca.compute.training.train_anchored` with the anchored step swapped for one of the masking steps and the anchored sampler for `sample_routed_batches`, which draws the same batches and concept labels at the same seed and adds the retain labels SGTM uses. It keeps the anchored loop's trajectory, kept checkpoints, and stop-and-resume, so an experiment can screen these runs at epoch 64 and carry them on as it does the anchored ones. It is a separate function so that the anchored loop, and every result it has trained, stays as it is.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from sca.anchoring import (
    PROMPT_SPAN,
    AnchorSpec,
    AntiSpec,
    Crop,
    LabelSpec,
    alignment,
    clean_embedding_rows,
    margin,
    softmin_weights,
)
from sca.compute.data_pipelines import load_data
from sca.compute.model import save_checkpoint
from sca.compute.training import (
    SCAN_STEPS,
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
from sca.routing import RouteSpec, SetAside, make_routed_train_step, make_sgtm_train_step, sample_routed_batches
from sca.training.loop import eval_step
from sca.training.metrics import TrainingMetrics
from sca.training.optimizer import configure_optimizer
from sca.training.scheduler import configure_schedule
from mini.progress import emit_metrics, emit_progress, expect_metrics


def route_strength(anchor: AnchorSpec | None, epoch: float) -> float:
    """The pull mask strength at *epoch*: the anchor schedule scaled to reach 1 at its peak, so GR on e₁ ramps in,
    holds and eases off when the anchor would. 0 without a schedule.
    """
    if anchor is None or anchor.peak == 0:
        return 0.0
    return float(np.clip(anchor(epoch) / anchor.peak, 0.0, 1.0))


def push_vector(anti: AntiSpec | None, epoch: float, scale: float, slices: tuple[int, ...] | None, n_slices: int):
    """The push at every slice at *epoch*: the anti schedule times *scale*, placed on the push *slices* (every slice
    for `None`); a scalar schedule is spread over them, a per-slice one placed one weight per slice.
    """
    out = np.zeros(n_slices, np.float32)
    if anti is None:
        return out
    sel = list(range(n_slices)) if slices is None else sorted(set(slices))
    out[sel] = np.asarray(anti(epoch), np.float32) * scale
    return out


def train_routed(  # noqa: C901 — `train_anchored`'s loop, with its options
    config: TrainingConfig,
    data_dir: Path,
    *,
    method: RouteSpec | SetAside,
    label_p: LabelSpec,
    probe_tokens: np.ndarray,
    probe_weights: np.ndarray,
    newline_id: int,
    min_line_tokens: int,
    checkpoint_dir: Path,
    anchor: AnchorSpec | None = None,
    anti: AntiSpec | None = None,
    push_scale: float = 1.0,
    push_const: float | tuple[float, ...] | None = None,
    pull: AnchorSpec | None = None,
    retain: np.ndarray | None = None,
    crop: Crop | None = None,
    checkpoint_every: int | None = None,
    traj_stride: int = 50,
    n_val_batches: int = 4,
    on_record: Callable[[int, LanguageModel], None] | None = None,
    loss_mask: np.ndarray | None = None,
    roles: tuple[int, ...] | None = None,
    role_period: int = 0,
    stop_epoch: int | None = None,
    keep_epochs: tuple[int, ...] = (),
    resume_from: Path | None = None,
    focus_delay: float = 0.0,
) -> tuple[LanguageModel, list[TrainingMetrics], dict[str, np.ndarray]]:
    """Train with GR on e₁ (*method* a `RouteSpec`) or SGTM (a `SetAside`), recording the anchored loop's trajectory.

    For GR on e₁, *anchor* schedules the pull mask (`route_strength`; only its schedule is used, and its pooling
    temperatures feed the trajectory's softmin profile as in the anchored loop), and *anti* times *push_scale*
    schedules the push (`push_vector`) on `method.push_slices`. For SGTM both are ignored; *retain* is the fixed
    draw of retain labels, one boolean per context (`sca.routing.retain_draw`), or `None` for none.

    *push_const* holds the push at one value on every push slice for the whole run, in place of the anti schedule (a
    fixed mask, as the gradient routing paper used), or at one value per push slice when it is a tuple.

    Under `method.writer_decay` the push is a decay on the writers, and is scaled by the learning rate at each step,
    as decoupled weight decay is, so *push_scale* times the anti schedule is the decay weight.

    *roles* and *role_period* limit the concept mask to some positions of each labelled context
    (`sample_routed_batches`), an oracle that uses the layout of the corpus.

    *pull* adds the anchor's own pull term to the loss beside the masks, on its own schedule of weight and pooling
    temperatures (`make_routed_train_step`), so *anchor* can hold the mask fixed while the term follows the recipe.

    The rest is `train_anchored`'s: see its arguments. The trajectory's `weight` is the pull mask strength, its
    `anti_weight` the push vector, and its `anchor` and `anti` the two readings the masking steps return (for SGTM,
    the loss on the labelled positions and the share of positions run with the set-aside parts off).
    """
    data, metadata = load_data(data_dir)
    assert metadata.tokenizer_config.vocab_size <= config.model.vocab_size, "Vocab size mismatch"

    model = build_model(config.model, key=jr.key(config.seed))
    if isinstance(method, RouteSpec) and method.clean_embedding:
        model = clean_embedding_rows(model, jnp.arange(model.transformer.wte.shape[0]))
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
    n_slices = config.model.n_layer + 1
    if isinstance(method, RouteSpec):
        inner = make_routed_train_step(optimizer, method, n_lines, pull)
        push_slices = method.push_slices
        axes = method.axes
    else:
        inner = make_sgtm_train_step(optimizer, method)
        anchor = anti = pull = None
        push_slices = None
        axes = (0,)

    decays = isinstance(method, RouteSpec) and method.writer_decay

    def push_at(epoch: float) -> np.ndarray:
        if push_const is None or not isinstance(method, RouteSpec):
            out = push_vector(anti, epoch, push_scale, push_slices, n_slices)
            # A decay on the writers is decoupled weight decay: its rate is the learning rate times the weight.
            return out * float(jnp.asarray(schedule(int(epoch * epoch_length)))) if decays else out
        out = np.zeros(n_slices, np.float32)
        out[list(range(n_slices)) if push_slices is None else sorted(set(push_slices))] = push_const
        return out

    focus_scheduled = isinstance(method, RouteSpec) and method.scheduled_focus
    train_steps = _scanned(
        lambda *a, **kw: (*inner(*a, **kw), 0.0, 0.0, 0.0),
        SCAN_STEPS,
        scheduled_tau=pull is not None or focus_scheduled,
    )

    def extras_at(epoch: float) -> list[float]:
        """The pull term's weight and its two pooling temperatures, or under a scheduled focus the temperatures of
        the mask (from *anchor*); ones when there is neither.
        """
        source = pull if pull is not None else anchor if focus_scheduled else None
        if source is None:
            return [1.0, 1.0, 1.0]
        tau, slice_tau = source.taus(epoch if pull is not None else max(epoch - focus_delay, 0.0))
        return [float(pull(epoch)) if pull is not None else 1.0, tau, 1.0 if np.isnan(slice_tau) else slice_tau]

    val_rng = np.random.default_rng(config.seed + 10_000)
    val_batches = list(sample_batches(val_data, config.data, config.model, max(n_val_batches, val_length), val_rng))
    total_steps = config.scheduler.epochs * epoch_length
    tokens_per_epoch = epoch_length * config.data.batch_size * config.model.block_size
    all_metrics: list[TrainingMetrics] = []
    keys = ("step", "epoch", "lr", "weight", "anti_weight", "m_op1", "m_span", "alpha_op1")
    traj: dict[str, list] = {k: [] for k in (*keys, "val_loss", "anchor", "anti", "pi", "alpha_roles", "m_line")}
    step = 0
    taus_of = anchor.taus if anchor is not None else (lambda _e: (np.inf, np.nan))

    def record(step: int, weight: float, push: np.ndarray, pull_view: float, anti_view: float) -> None:
        alpha = alignment(model, probe_tokens, axes=axes)[:, :, :PROMPT_SPAN]
        m = margin(alpha, probe_weights)
        m_op1 = float(m[:, 0].mean())
        m_span = float(m.max(axis=1).mean())
        traj["alpha_op1"].append(float(alpha[:, :, 0].mean()))
        traj["alpha_roles"].append(alpha.mean(axis=1))
        m_line = float(margin(alpha, probe_weights).max(axis=1).mean())
        traj["m_line"].append(m_line)
        taus = taus_of(step / epoch_length)
        traj["pi"].append(np.einsum("lct,c->lt", softmin_weights(1.0 - alpha, taus[0]), probe_weights))
        traj["step"].append(step)
        traj["epoch"].append(step / epoch_length)
        traj["lr"].append(float(jnp.asarray(schedule(step))))
        traj["weight"].append(weight)
        traj["anti_weight"].append(push)
        traj["m_op1"].append(m_op1)
        traj["m_span"].append(m_span)
        traj["val_loss"].append(float(np.mean([float(eval_step(model, x, y)) for x, y in val_batches])))
        traj["anchor"].append(pull_view)
        traj["anti"].append(anti_view)
        emit_metrics(m_op1=m_op1, m_span=m_span, m_line=m_line)
        if on_record is not None:
            on_record(len(traj["step"]) - 1, model)

    expect_metrics(loss="down", m_op1="up", m_span="up", m_line="up")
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

    pull_views, anti_views = [0.0], [0.0]
    for epoch in range(start, end):
        train_losses, pull_views, anti_views = [], [], []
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
            retain=retain,
            loss_mask=loss_mask,
            roles=roles,
            role_period=role_period,
        )
        sizes = _dispatch_sizes(step, epoch_length, traj_stride)
        drawn = _Prefetch(batches, sizes)
        for n in sizes:
            stacked = drawn.get()
            ats = [epoch + (len(train_losses) + i) / epoch_length for i in range(n)]
            routes = [route_strength(anchor, at) for at in ats]
            pushes = [push_at(at) for at in ats]
            pad = SCAN_STEPS - n
            model, opt_state, outs = train_steps(
                model,
                opt_state,
                stacked,
                np.asarray(routes + [0.0] * pad, np.float32),
                np.asarray(pushes + [np.zeros(n_slices, np.float32)] * pad, np.float32),
                np.asarray([extras_at(at) for at in ats] + [[1.0, 1.0, 1.0]] * pad, np.float32),
                np.arange(SCAN_STEPS) < n,
            )
            loss, pull_view, anti_view, *_ = np.asarray(outs[:n]).T.tolist()
            train_losses += loss
            pull_views += pull_view
            anti_views += anti_view
            step += n
            emit_metrics(loss=loss[-1], route=routes[-1])
            emit_progress(step, total_steps)
            if step % traj_stride == 0:
                record(step, routes[-1], pushes[-1], pull_view[-1], anti_view[-1])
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
        route_strength(anchor, end),
        push_at(end),
        float(np.mean(pull_views)),
        float(np.mean(anti_views)),
    )
    if all_metrics:
        save_checkpoint(model, config, all_metrics[-1], checkpoint_dir)
    return model, all_metrics, {k: np.asarray(v, dtype=np.float32) for k, v in traj.items()}
