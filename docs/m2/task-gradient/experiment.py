"""Task gradient along e₁: how large the gradient the task sends along e₁ is over training, beside the anchor terms.

The mask-push experiment found that a directional mute held flat for the whole run keeps other ops off e₁, while the
anchor needs its anti term eased over training. One account: a mute scales a gradient the task already sends, so it
fades as that gradient quietens; a loss term adds a gradient of its own, so a flat weight keeps its strength after
the task has quietened (`todo/science/anchor-weights-from-the-task-gradient.md`). This experiment checks the first
half of that account on stored runs of the recipe of record, with no new training: does the task gradient along e₁
fall over training, and does the scheduled anti term fall with it?

It reads the fixed confirmation's runs (`τ_ℓ fixed` at seeds 712 to 719), which kept checkpoints at epochs 16, 32,
64 and every 32 epochs after, plus their end checkpoints and the untrained model of each seed. On each, over the same
training batches (drawn as training draws them, labels included), it takes the gradient of each loss term with respect
to the residual-stream state at every slice: the task's cross-entropy, the pull and the anti term, the last two
unweighted, so the schedule can be applied after. Each gradient is the full one arriving at that state through the
blocks above it. Its part along e₁, tangential to the sphere the states live on, is summed over positions,
along with the part whose descent step moves the state away from zero along e₁ (what a directional mute reduces).

    bin/mini run docs/m2/task-gradient/experiment.py --app modal --max-containers 8 --budget 30m
    bin/mini status task-gradient
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np

from mini import Ctx, Experiment


def _load_sibling(name: str, alias: str):
    """A sibling experiment's module, by path and left out of `sys.modules`, as the ex-2.2 experiments do."""
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / name / "experiment.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module


fc = _load_sibling("fixed-confirm", "task_gradient_fc")
ac = fc.ac
sps = fc.sps
ex2222 = fc.ex2222
ex2221 = sps.ex2221
ex2216 = ex2221.ex2216

OP_NAMES = fc.OP_NAMES
ANCHORED_OP = fc.ANCHORED_OP
K = fc.K
EPOCHS = fc.EPOCHS
SEEDS: tuple[int, ...] = fc.SEEDS
KEPT_EPOCHS: tuple[int, ...] = tuple(sorted({*fc.STOP_KEEP, *fc.FINISH_KEEP}))
# The checkpoints measured: the untrained model (epoch 0), every kept one, and the end.
MEASURED_EPOCHS: tuple[int, ...] = (0, *KEPT_EPOCHS, EPOCHS)
N_BATCHES = 32
# Training batches per checkpoint, the same draws at every checkpoint of a run: at one label in fifty, a batch
# holds only a few labelled contexts, so the pull needs more than a few batches.
BATCH_SEED = 515_000
# Seeds the batch draw (added to the model seed), apart from the training stream.

PREFIX = "reports/m2/task-gradient"
RESULTS_REF = PREFIX + "/results"
BY_OP_REF = PREFIX + "/by-op"


def stream_with_deltas(model, x, deltas):
    """The residual stream and logits with *deltas* `(L1, B, T, C)` added to the state at each slice, so the
    gradient with respect to a delta at zero is the gradient arriving at that state (`NGPT.stream_and_logits`
    otherwise, without the gradient checkpointing).
    """
    import jax.numpy as jnp

    h = model.embed(x) + deltas[0]
    states = [h]
    enc = model.transformer.rotary_enc
    allowed = model.attention_mask(x)
    for i, block in enumerate(model.transformer.blocks):
        h = block(h, enc, allowed) + deltas[i + 1]
        states.append(h)
    return jnp.stack(states), (h @ model.transformer.readout.T) * model.s_z()


def gradients_one(config, anchor: dict, anti: dict, anchor_slices, anti_slices, corpus, labels, kept_checkpoints,
                  checkpoint, label: str, epochs: tuple[int, ...], end: int, n_batches: int = N_BATCHES) -> list[dict]:  # fmt: skip
    """The per-slice e₁ part of each term's state gradient at each checkpoint of one run (see the module docstring).

    Every sum is over the positions of one batch, averaged over *n_batches*; the terms are means, so a sum over
    positions is the size of the push the term gives the batch as a whole. Keys, each a list over slices:

    - `task`, `pull`, `anti`: Σ |g·e₁| over live positions, with g the tangential gradient (pull and anti
      unweighted);
    - `anti_sched`: the same for the anti term with its per-slice weights at that epoch inside the term, as training
      applies them;
    - `task_out`: the part of `task` whose descent step moves the state away from zero along e₁ (what a directional
      mute reduces; at one label in fifty, nearly every context is unlabelled);
    - `task_signed`: Σ of the descent step's e₁ move signed toward ±e₁ (positive: the task pushes states onto e₁);
    - `task_norm`: Σ |g| over live positions, every direction;
    - `alpha_abs`: mean |cos(h, e₁)| over live positions;
    - `alpha_max`: the largest |cos(h, e₁)| over the positions of each line (a context, or the part of one the crop
      shows), averaged over lines;
    - `n_pulled`: positions the pull acts on (labelled), a scalar.

    Beside these, the schedule at that epoch: `pull_w`, `anti_w` (one per anti slice) and `taus`.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from sca.anchoring import (
        AnchorSpec,
        AntiSpec,
        LabelSpec,
        _take_slices,
        anti_subspace_term,
        pooled_anchor_term,
        sample_anchored_batches,
    )
    from sca.compute.data_pipelines import load_data
    from sca.data.batches import split_data
    from sca.data.incontext import context_length
    from sca.data.named_colors import WordTokenizer
    from sca.model import build_model
    from sca.training.loop import cross_entropy
    from mini.store import get

    spec_a, spec_n = AnchorSpec(**anchor), AntiSpec(**anti)
    workdir = ex2221.get_data_dir() / "task-gradient" / label
    a_id = OP_NAMES.index(ANCHORED_OP)
    with np.load(get(labels, workdir / "labels.npz")) as z:
        spec = LabelSpec(
            p=np.zeros(config.model.vocab_size),
            keying="context",
            context_op=z["op_ids"],
            anchored_op_id=a_id,
            label_rate=ex2216.LABEL_RATE,
            variant="whole",
            context_len=z["context_len"],
            fixed_draw=z["fixed_draw"] if "fixed_draw" in z.files else None,
        )
        loss_mask = z["loss_mask"] if "loss_mask" in z.files else None
    data, _ = load_data(get(corpus, workdir / "corpus"))
    train_data, _ = split_data(data, config.data.train_split)
    tokenizer = WordTokenizer(config.tokenizer)
    min_line = context_length(K)
    n_lines = config.model.block_size // min_line + 2
    rng = np.random.default_rng(config.seed + BATCH_SEED)
    batches = list(
        sample_anchored_batches(
            train_data, config.data, config.model, n_batches, rng, spec, spec_a.span, lines=True,
            crop=ex2221.CROP_POLICY, newline_id=tokenizer.stoi["\n"], min_line_tokens=min_line, loss_mask=loss_mask,
        )
    )  # fmt: skip
    axis = spec_a.axes[0]
    sel = tuple(sorted(set(anchor_slices)))
    anti_sel = tuple(sorted(set(anti_slices)))
    pull_w = None if spec_a.slice_w is None else jnp.asarray(spec_a.slice_w, dtype=jnp.float32)

    @eqx.filter_jit
    def grads(model, x, y, mask, line_id, line_w, taus, anti_w):
        def terms(d):
            states, logits = stream_with_deltas(model, x, d)
            live = (x != 0).astype(states.dtype)
            task = cross_entropy(logits, y)
            pull = pooled_anchor_term(
                _take_slices(states, sel), mask, line_id, n_lines, taus[0], spec_a.axes, line_w, None,
                spec_a.hinge, spec_a.pool_slices, taus[1] if spec_a.slice_tau is not None else None, pull_w,
            )  # fmt: skip
            repelled = _take_slices(states, anti_sel)
            anti_ = anti_subspace_term(repelled, live, spec_a.axes)
            # As the training step weights it: the per-slice weights inside the term, so the gradient a slice gets
            # from the slices above has their weights.
            weighted = anti_subspace_term(repelled, live, spec_a.axes, slice_w=anti_w)
            return jnp.stack([task, pull, anti_, weighted]), states

        L1 = len(model.transformer.blocks) + 1
        d0 = jnp.zeros((L1, *x.shape, model.transformer.wte.shape[1]), jnp.float32)
        jac, states = jax.jacrev(terms, has_aux=True)(d0)  # (3, L1, B, T, C)
        h = states / jnp.linalg.norm(states, axis=-1, keepdims=True)
        jac = jac - (jac * h).sum(-1, keepdims=True) * h  # tangential to the sphere
        c = jac[..., axis]  # (3, L1, B, T)
        cos = h[..., axis]
        live = (x != 0).astype(jnp.float32)
        toward = -c[0] * jnp.sign(cos)  # the descent step's e₁ move, positive away from zero
        absc = jnp.abs(c)
        # Largest |α| over the positions of each line (a context, or the part of it the crop shows), then the mean
        # over lines.
        member = (line_id[None] == jnp.arange(line_w.shape[1])[:, None, None]) * live[None]  # (N, B, T)
        peak = (jnp.abs(cos)[:, None] * member[None]).max(-1)  # (L1, N, B)
        present = member.sum(-1) > 0  # (N, B)

        def tot(v):
            return (v * live).sum((-1, -2))

        return {
            "task": tot(absc[0]),
            "pull": tot(absc[1]),
            "anti": tot(absc[2]),
            "anti_sched": tot(absc[3]),
            "task_out": tot(jnp.maximum(toward, 0.0)),
            "task_signed": tot(toward),
            "task_norm": tot(jnp.linalg.norm(jac[0], axis=-1)),
            "alpha_abs": tot(jnp.abs(cos)) / live.sum(),
            "alpha_max": (peak * present).sum((-1, -2)) / present.sum(),
            "n_pulled": mask.sum(),
        }

    def measure(model, epoch: int) -> dict:
        taus = np.nan_to_num(np.asarray(spec_a.taus(float(epoch)), np.float32), nan=1.0, posinf=1.0)
        anti_w = np.broadcast_to(np.asarray(spec_n(float(epoch)), np.float64), (len(anti_sel),))
        out: dict[str, np.ndarray] = {}
        for b in batches:
            x, y, mask, line_id, line_w = b[:5]
            r = grads(model, x, y, mask, line_id, line_w, jnp.asarray(taus), jnp.asarray(anti_w, jnp.float32))
            for k, v in r.items():
                out[k] = out.get(k, 0.0) + np.asarray(v) / len(batches)
        return {
            "label": label,
            "epoch": epoch,
            **{k: v.tolist() for k, v in out.items()},
            "pull_w": float(spec_a(float(epoch))),
            "anti_w": anti_w.tolist(),
            "taus": taus.tolist(),
        }

    rows = []
    for e in epochs:
        if e == 0:
            model = build_model(config.model, key=jr.key(config.seed))
        elif e == end:
            model, _, _, _ = ex2216._load_run(checkpoint, workdir / "end")
        else:
            model = ex2221.kept_checkpoint(kept_checkpoints, e, workdir / "kept")[0]
        rows.append(measure(model, e))
    return rows


N_PER_OP = 64
# Held-out contexts per op for the measurement by op, the first of each op in the held-out set.


def by_op_one(config, anchor: dict, anti: dict, anti_slices, holdout, kept_checkpoints, checkpoint, label: str,
              epochs: tuple[int, ...], end: int, n_per_op: int = N_PER_OP) -> list[dict]:  # fmt: skip
    """The e₁ part of the task and anti gradients at each state, on held-out contexts of one op at a time, at each
    checkpoint of one run: where `gradients_one` sums over training batches with every op mixed, this keeps the
    anchored op apart from the rest, and keeps the sign.

    Each op is its own batch of *n_per_op* whole contexts (the loss a mean over that batch), so the sums compare
    across ops. Keys, per op in `OP_NAMES` order and then per slice, each a sum over positions:

    - `task`: Σ |g·e₁|, g the tangent gradient of the cross-entropy;
    - `task_in`: the part whose descent step moves the state toward ±e₁ (|α| up);
    - `task_net`: Σ of the descent step's e₁ move, signed toward ±e₁ (positive: |α| up);
    - `task_norm`: Σ |g|;
    - `anti`: Σ |g·e₁| for the anti term with its per-slice weights at that epoch inside it (its descent step always
      moves |α| down);
    - `alpha_abs`: mean |α| over positions.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr

    from sca.anchoring import AnchorSpec, AntiSpec, _take_slices, anti_subspace_term
    from sca.model import build_model
    from sca.training.loop import cross_entropy
    from mini.store import get

    spec_a, spec_n = AnchorSpec(**anchor), AntiSpec(**anti)
    workdir = ex2221.get_data_dir() / "task-gradient-by-op" / label
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    groups = [ho.tokens[np.flatnonzero(ho.op_ids == o)[:n_per_op]] for o in range(len(OP_NAMES))]
    axis = spec_a.axes[0]
    anti_sel = tuple(sorted(set(anti_slices)))

    @eqx.filter_jit
    def grads(model, tokens, anti_w):
        x, y = tokens[:, :-1], tokens[:, 1:]

        def terms(d):
            states, logits = stream_with_deltas(model, x, d)
            live = (x != 0).astype(states.dtype)
            task = cross_entropy(logits, y)
            anti_ = anti_subspace_term(_take_slices(states, anti_sel), live, spec_a.axes, slice_w=anti_w)
            return jnp.stack([task, anti_]), states

        L1 = len(model.transformer.blocks) + 1
        d0 = jnp.zeros((L1, *x.shape, model.transformer.wte.shape[1]), jnp.float32)
        jac, states = jax.jacrev(terms, has_aux=True)(d0)
        h = states / jnp.linalg.norm(states, axis=-1, keepdims=True)
        jac = jac - (jac * h).sum(-1, keepdims=True) * h
        c = jac[..., axis]
        cos = h[..., axis]
        live = (x != 0).astype(jnp.float32)
        inward = -c[0] * jnp.sign(cos)

        def tot(v):
            return (v * live).sum((-1, -2))

        return {
            "task": tot(jnp.abs(c[0])),
            "task_in": tot(jnp.maximum(inward, 0.0)),
            "task_net": tot(inward),
            "task_norm": tot(jnp.linalg.norm(jac[0], axis=-1)),
            "anti": tot(jnp.abs(c[1])),
            "alpha_abs": tot(jnp.abs(cos)) / live.sum(),
        }

    def measure(model, epoch: int) -> dict:
        anti_w = np.broadcast_to(np.asarray(spec_n(float(epoch)), np.float64), (len(anti_sel),))
        per = [grads(model, jnp.asarray(g), jnp.asarray(anti_w, jnp.float32)) for g in groups]
        keys = per[0].keys()
        return {"label": label, "epoch": epoch} | {k: [np.asarray(r[k]).tolist() for r in per] for k in keys}

    rows = []
    for e in epochs:
        if e == 0:
            model = build_model(config.model, key=jr.key(config.seed))
        elif e == end:
            model, _, _, _ = ex2216._load_run(checkpoint, workdir / "end")
        else:
            model = ex2221.kept_checkpoint(kept_checkpoints, e, workdir / "kept")[0]
        rows.append(measure(model, e))
    return rows


def resolve_runs(seeds: tuple[int, ...]) -> list[dict]:
    """The fixed confirmation's end and kept checkpoints at *seeds*, by ref."""
    from mini.store import get_ref

    out = []
    for s in seeds:
        lab = fc.label_of(s, None)
        ck, kept = get_ref(fc.CHECKPOINT_REF.format(label=lab)), get_ref(fc.KEPT_REF.format(label=lab))
        assert ck is not None and kept is not None, f"not pinned: {lab}"
        out.append({"label": lab, "model_seed": s, "checkpoint": ck, "kept_checkpoints": kept})
    return out


def design() -> dict[str, Any]:
    return {
        "experiment": "task-gradient",
        "source": "fixed-confirm",
        "seeds": list(SEEDS),
        "epochs": list(MEASURED_EPOCHS),
        "n_batches": N_BATCHES,
        "anchor_slices": [1, 2, 3],
        "anti_slices": list(sps.EVERY),
    }


def publish(rows: list[list[dict]]) -> dict:
    import json

    from mini.store import put, set_ref

    body = {"design": design(), "runs": [r for run_rows in rows for r in run_rows]}
    set_ref(RESULTS_REF, put(json.dumps(body).encode(), name="task-gradient-results.json"))
    return {"n_rows": len(body["runs"])}


def publish_by_op(rows: list[list[dict]]) -> dict:
    import json

    from mini.store import put, set_ref

    body = {"design": design() | {"ops": list(OP_NAMES), "n_per_op": N_PER_OP}, "runs": [r for x in rows for r in x]}
    set_ref(BY_OP_REF, put(json.dumps(body).encode(), name="task-gradient-by-op.json"))
    return {"n_rows": len(body["runs"])}


def run(ctx: Ctx, seeds: tuple[int, ...] = SEEDS, epochs: tuple[int, ...] = MEASURED_EPOCHS,
        n_batches: int = N_BATCHES, publishes: bool = True) -> dict:  # fmt: skip
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    found = ctx.run(resolve_runs, seeds, role="prep")
    rows = {r["model_seed"]: r for r in fc.rows_of(resolved["meta"], seeds, None)}
    n = len(found)
    measured = ctx.map(
        gradients_one,
        [rows[f["model_seed"]]["config"] for f in found],
        [rows[f["model_seed"]]["anchor"] for f in found],
        [rows[f["model_seed"]]["anti"] for f in found],
        [rows[f["model_seed"]]["anchor_slices"] for f in found],
        [sps.EVERY] * n,
        [resolved["corpus"]] * n,
        [resolved["labels"]] * n,
        [f["kept_checkpoints"] for f in found],
        [f["checkpoint"] for f in found],
        [f["label"] for f in found],
        [epochs] * n,
        [EPOCHS] * n,
        [n_batches] * n,
        role="measure",
    )
    by_op = ctx.map(
        by_op_one,
        [rows[f["model_seed"]]["config"] for f in found],
        [rows[f["model_seed"]]["anchor"] for f in found],
        [rows[f["model_seed"]]["anti"] for f in found],
        [sps.EVERY] * n,
        [resolved["holdout"]] * n,
        [f["kept_checkpoints"] for f in found],
        [f["checkpoint"] for f in found],
        [f["label"] for f in found],
        [epochs] * n,
        [EPOCHS] * n,
        role="measure",
    )
    if not publishes:
        return {"rows": [len(m) for m in measured], "first": measured[0][0], "by_op": by_op[0][0]}
    ctx.run(publish_by_op, by_op, role="prep")
    return ctx.run(publish, measured, role="prep")


def main(ctx: Ctx) -> dict:
    return run(ctx)


def smoke(ctx: Ctx) -> dict:
    """One seed, three checkpoints, one batch."""
    return run(ctx, seeds=SEEDS[:1], epochs=(0, 16, EPOCHS), n_batches=1, publishes=False)


COMPUTE = {
    "prep": dict(cpu=2, timeout=900),
    # A d64 model, 15 checkpoints, a few batches each with three backward passes: minutes on a CPU.
    "measure": dict(cpu=4, memory=16384, timeout=2400, watchdog=900),
}

experiment = Experiment(name="task-gradient", main=main, roles=COMPUTE)
