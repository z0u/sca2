"""Anti balance: the anti gradient beside the anchor gradient on the flat-anti runs, at the states and at the weights.

The task-gradient experiment found that on the recipe of record the scheduled anti gradient along e₁ stays within
0.5× to 1.4× of the anchor gradient along e₁ at slices 1 to 3 from epoch 16 on, though nothing in the schedule was
set to keep them in balance. A weight set during training to hold that balance would need no hand-made schedule. This
experiment asks two things of the stored flat-anti runs (eight anti weights, five of them constant, at seeds 720 to
727, with known outcomes), with no new training:

- does the balance predict which runs end well, or does it only track the weight?
- would a controller that holds the balance settle at a steady weight, or keep climbing?

On each kept checkpoint it takes, over the same training batches as task-gradient (drawn as training draws them),
the state gradients of `task-gradient` (`gradients_one`) and the by-op measurement (`by_op_one`), and one more: the
gradient of each term with respect to the weights (`params_one`). At the weights, the balance needs no setpoint: the
anti weight at which the anti gradient cancels the part of the task and anchor gradients along it is
λ* = −⟨∇anti, ∇(task + anchor)⟩ / ‖∇anti‖².

    bin/mini run docs/m2/anti-balance/experiment.py --app modal --max-containers 24 --budget 1h
    bin/mini status anti-balance --app modal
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


tg = _load_sibling("task-gradient", "anti_balance_tg")
fa = _load_sibling("flat-anti", "anti_balance_fa")
fc, sps, ex2222 = fa.fc, fa.sps, fa.ex2222
ex2221 = tg.ex2221
ex2216 = tg.ex2216

NAME = "anti-balance"
OP_NAMES = fa.OP_NAMES
ANCHORED_OP = fa.ANCHORED_OP
K = fa.K
EPOCHS = fa.EPOCHS
SEEDS: tuple[int, ...] = fa.SEEDS
CONDITIONS = fa.CONDITIONS
MEASURED_EPOCHS: tuple[int, ...] = (0, *fa.KEEP, EPOCHS)
N_BATCHES = tg.N_BATCHES
BATCH_SEED = tg.BATCH_SEED

TERMS = ("task", "pull", "anti", "anti_sched")
"""The terms of `params_one`, in the order of its Gram matrices: the task, the anchor term at weight 1, the anti term
at weight 1 on every slice, and the anti term with its per-slice weights at that epoch inside it."""
GROUPS = ("emb", "attn", "mlp", "rest")
"""Weight groups: the embedding table (and an untied readout), the attention matrices, the MLP matrices, and the
rest (the gains and scales)."""

PREFIX = "reports/m2/anti-balance"
STATE_REF = PREFIX + "/state"
BY_OP_REF = PREFIX + "/by-op"
PARAMS_REF = PREFIX + "/params"


def _tables(tree) -> dict[str, list[tuple[Any, int]]]:
    """The matrices nGPT keeps on the sphere, by group, each with the axis it is normalized over
    (`NGPT.normalize_weights`). *tree* is the model or a pytree of its shape.
    """
    t = tree.transformer
    emb = [(t.wte, 1)] + ([] if t.lm_head is None else [(t.lm_head, 1)])
    attn = [(b.attn.qkv.weight, 1) for b in t.blocks] + [(b.attn.proj.weight, 0) for b in t.blocks]
    mlp = [(b.mlp.fc.weight, 1) for b in t.blocks] + [(b.mlp.proj.weight, 0) for b in t.blocks]
    return {"emb": emb, "attn": attn, "mlp": mlp}


def _grams(mean: dict[str, np.ndarray], sq: dict[str, np.ndarray], tables: dict[str, list]) -> tuple[dict, dict, dict]:
    """Gram matrices by group of the mean gradients *mean* (each (terms, n)), plain and weighted by 1/√*sq*, with the
    rows or columns of the sphere-bound matrices in *tables* made tangent to the model's unit ones first (the
    projection is linear and the model is fixed, so it can follow the mean).
    """
    gram, gram_p, n = {}, {}, {}
    for g in GROUPS:
        m = mean[g]
        if g in tables:
            parts, at = [], 0
            for w, ax in tables[g]:
                w = np.asarray(w)
                j = m[:, at : at + w.size].reshape(len(m), *w.shape)
                j = j - (j * w[None]).sum(ax + 1, keepdims=True) * w[None]
                parts.append(j.reshape(len(m), -1))
                at += w.size
            m = np.concatenate(parts, 1)
        p = 1.0 / (np.sqrt(sq[g]) + 1e-12)
        gram[g], gram_p[g], n[g] = (m @ m.T).tolist(), ((m * p) @ m.T).tolist(), int(m.shape[1])
    return gram, gram_p, n


def params_one(config, anchor: dict, anti: dict, anchor_slices, anti_slices, corpus, labels, kept_checkpoints,
               checkpoint, label: str, epochs: tuple[int, ...], end: int, n_batches: int = N_BATCHES) -> list[dict]:  # fmt: skip
    """The gradient of each term in `TERMS` with respect to the weights, at each checkpoint of one run, as Gram
    matrices by weight group, on the batches of `task-gradient.gradients_one`.

    Each gradient is the mean over *n_batches* batches. On the matrices nGPT keeps on the sphere, it is made tangent
    to each unit row or column, since the part off the sphere is undone by the normalization after each step. Keys:

    - `gram`: by group, the 4 × 4 matrix of inner products ⟨∇a, ∇b⟩ over the terms;
    - `gram_p`: the same with each coordinate weighted by 1/√v, with v the mean over batches of the squared
      gradient of the whole loss at the scheduled weights: a stand-in for the scaling AdamW gives each weight
      (the kept checkpoints hold no optimizer state);
    - `n`: weights per group.

    Beside these, `pull_w` and `anti_w` (the scheduled weights at that epoch).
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

    # The batches, as `gradients_one` draws them.
    spec_a, spec_n = AnchorSpec(**anchor), AntiSpec(**anti)
    workdir = ex2221.get_data_dir() / NAME / label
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
    sel = tuple(sorted(set(anchor_slices)))
    anti_sel = tuple(sorted(set(anti_slices)))
    pull_w = None if spec_a.slice_w is None else jnp.asarray(spec_a.slice_w, dtype=jnp.float32)

    @eqx.filter_jit
    def grads(model, x, y, mask, line_id, line_w, taus, anti_w):
        params, static = eqx.partition(model, eqx.is_inexact_array)

        def terms(p):
            states, logits = eqx.combine(p, static).stream_and_logits(x)
            live = (x != 0).astype(states.dtype)
            pull = pooled_anchor_term(
                _take_slices(states, sel), mask, line_id, n_lines, taus[0], spec_a.axes, line_w, None,
                spec_a.hinge, spec_a.pool_slices, taus[1] if spec_a.slice_tau is not None else None, pull_w,
            )  # fmt: skip
            repelled = _take_slices(states, anti_sel)
            return jnp.stack([
                cross_entropy(logits, y),
                pull,
                anti_subspace_term(repelled, live, spec_a.axes),
                anti_subspace_term(repelled, live, spec_a.axes, slice_w=anti_w),
            ])  # fmt: skip

        return jax.jacrev(terms)(params)  # leaves (4, ...)

    def flat(tree) -> dict[str, np.ndarray]:
        """Each group's leaves as one (4, n) matrix."""
        tables = _tables(tree)
        ids = {id(a) for pairs in tables.values() for a, _ in pairs}
        out = {g: np.concatenate([np.asarray(a).reshape(len(TERMS), -1) for a, _ in pairs], 1) for g, pairs in tables.items()}  # fmt: skip
        rest = [np.asarray(a).reshape(len(TERMS), -1) for a in jax.tree.leaves(tree) if id(a) not in ids]
        out["rest"] = np.concatenate(rest, 1) if rest else np.zeros((len(TERMS), 0))
        return out

    def measure(model, epoch: int) -> dict:
        taus = np.nan_to_num(np.asarray(spec_a.taus(float(epoch)), np.float32), nan=1.0, posinf=1.0)
        anti_w = np.broadcast_to(np.asarray(spec_n(float(epoch)), np.float64), (len(anti_sel),))
        lam = float(spec_a(float(epoch)))
        mix = np.array([1.0, lam, 0.0, 1.0])  # the whole loss at the scheduled weights
        mean: dict[str, np.ndarray] = {}
        sq: dict[str, np.ndarray] = {}
        for b in batches:
            x, y, mask, line_id, line_w = b[:5]
            jac = grads(model, x, y, mask, line_id, line_w, jnp.asarray(taus), jnp.asarray(anti_w, jnp.float32))
            for g, m in flat(jac).items():
                mean[g] = mean.get(g, 0.0) + m / len(batches)
                sq[g] = sq.get(g, 0.0) + (mix @ m) ** 2 / len(batches)
        gram, gram_p, n = _grams(mean, sq, _tables(model))
        return {"label": label, "epoch": epoch, "gram": gram, "gram_p": gram_p, "n": n, "pull_w": lam,
                "anti_w": anti_w.tolist()}  # fmt: skip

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


def resolve_runs(labels: list[str]) -> list[dict]:
    """The flat-anti end and kept checkpoints of *labels*, by ref."""
    from mini.store import get_ref

    out = []
    for lab in labels:
        ck, kept = get_ref(fa.CHECKPOINT_REF.format(label=lab)), get_ref(fa.KEPT_REF.format(label=lab))
        assert ck is not None and kept is not None, f"not pinned: {lab}"
        out.append({"label": lab, "checkpoint": ck, "kept_checkpoints": kept})
    return out


def design() -> dict[str, Any]:
    return {
        "experiment": NAME,
        "source": "flat-anti",
        "conditions": [c.name for c in CONDITIONS],
        "seeds": list(SEEDS),
        "epochs": list(MEASURED_EPOCHS),
        "n_batches": N_BATCHES,
        "anchor_slices": [1, 2, 3],
        "anti_slices": list(sps.EVERY),
        "terms": list(TERMS),
        "groups": list(GROUPS),
        "ops": list(OP_NAMES),
    }


def publish(ref: str, name: str, meta: dict[str, dict], rows: list[list[dict]]) -> dict:
    import json

    from mini.store import put, set_ref

    body = {"design": design(), "runs": [meta[r["label"]] | r for x in rows for r in x]}
    set_ref(ref, put(json.dumps(body).encode(), name=f"{NAME}-{name}.json"))
    return {"n_rows": len(body["runs"])}


def run(ctx: Ctx, conditions=CONDITIONS, seeds: tuple[int, ...] = SEEDS, epochs: tuple[int, ...] = MEASURED_EPOCHS,
        n_batches: int = N_BATCHES, publishes: bool = True) -> dict:  # fmt: skip
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    rows = fa.rows_of(resolved["meta"], tuple(conditions), seeds)
    found = ctx.run(resolve_runs, [r["label"] for r in rows], role="prep")
    n = len(rows)
    common = (
        [r["config"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [r["anchor_slices"] for r in rows],
        [sps.EVERY] * n,
        [resolved["corpus"]] * n,
        [resolved["labels"]] * n,
        [f["kept_checkpoints"] for f in found],
        [f["checkpoint"] for f in found],
        [r["label"] for r in rows],
        [epochs] * n,
        [EPOCHS] * n,
        [n_batches] * n,
    )
    state = ctx.map(tg.gradients_one, *common, role="measure")
    params = ctx.map(params_one, *common, role="measure")
    by_op = ctx.map(
        tg.by_op_one,
        [r["config"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [sps.EVERY] * n,
        [resolved["holdout"]] * n,
        [f["kept_checkpoints"] for f in found],
        [f["checkpoint"] for f in found],
        [r["label"] for r in rows],
        [epochs] * n,
        [EPOCHS] * n,
        role="measure",
    )
    if not publishes:
        return {"state": state[0][-1], "params": params[0][-1], "by_op": by_op[0][-1]}
    meta = {r["label"]: {"kind": r["kind"], "model_seed": r["model_seed"]} for r in rows}
    ctx.run(publish, BY_OP_REF, "by-op", meta, by_op, role="prep")
    ctx.run(publish, PARAMS_REF, "params", meta, params, role="prep")
    return ctx.run(publish, STATE_REF, "state", meta, state, role="prep")


def main(ctx: Ctx) -> dict:
    return run(ctx)


def smoke(ctx: Ctx) -> dict:
    """One run, two checkpoints, one batch."""
    return run(ctx, conditions=CONDITIONS[-2:-1], seeds=SEEDS[:1], epochs=(16, EPOCHS), n_batches=1, publishes=False)


COMPUTE = {
    "prep": dict(cpu=2, timeout=900),
    # As task-gradient: a d64 model, 15 checkpoints, a few batches each; minutes on a CPU.
    "measure": dict(cpu=4, memory=16384, timeout=2400, watchdog=900),
}

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
