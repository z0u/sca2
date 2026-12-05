"""Masking scout: GR on e₁ and SGTM in the anchor's setting, a few runs at a time.

The harness for the exploratory steps of the GR comparison (`docs/m2/d2.3/gr-comparison.md`). Each condition trains
the recipe of record's config, batches and schedules with one fixed draw of labels at 1/50 (as the fixed labels
experiment drew them), and swaps the anchor's terms for gradient masks:

- `gr-e1`: GR on e₁ (`sca.routing.RouteSpec`). A labelled context's gradient reaches the residual stream at slices 1
  to 3 only along e₁, shared over its positions and slices by the anchor's pooling temperatures; on every other
  context the e₁ gradient is turned down by the push, which follows the anchor's anti schedule.
- `sgtm`: SGTM (`sca.routing.SetAside`). A labelled context updates only the set-aside head and units of each block;
  a retain-labelled context (1 in 10 of the other ops' contexts) runs with them off.

Each finished run is scored on the held-out set, per op: exact match on the clean pass, with e₁ projected out at
every slice (the anchor's edit), and with the set-aside parts removed (SGTM's).

    MINI_PROFILE=dev bin/mini run docs/m2/masking-scout/experiment.py --app modal   # STAGE = "smoke"
    bin/mini status masking-scout
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np

from mini import Ctx, Experiment, get_data_dir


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


fl = _load_sibling("fixed-labels", "masking_scout_fl")
fc, ex2222 = fl.fc, fl.ex2222
ex2221 = fl.ex2221
ex2216, ex2218 = ex2221.ex2216, ex2221.ex2218

NAME = "masking-scout"
OP_NAMES = fl.OP_NAMES
ANCHORED_OP = fl.ANCHORED_OP
K = fl.K
EPOCHS = fl.EPOCHS
RATE = fl.DEFAULT_RATE
"""The fixed draw at 1/50, as the fixed labels experiment's main runs."""
RETAIN_RATE = 0.1
"""SGTM's retain labels: one in ten of the other ops' contexts, drawn once per run."""
RETAIN_SALT = 51
"""Folded into the model seed for the retain draw, a stream apart from the concept labels' (`fl.DRAW_SALT`)."""
SEEDS: tuple[int, ...] = (900, 901)
"""Apart from the seeds of D2.2 (704 to 743) and of the final comparison (744 on)."""

CONDITIONS: dict[str, dict[str, Any]] = {
    "gr-e1": {"method": "route", "slices": (1, 2, 3), "tau": 0.1, "slice_tau": 0.1, "push_scale": 1.0},
    "sgtm": {"method": "set-aside", "heads": (0,), "units": tuple(range(8)), "retain_rate": RETAIN_RATE},
}

BUDGET_USD = 2


def label_of(condition: str, seed: int, epochs: int = EPOCHS) -> str:
    return f"{NAME}-{condition}-s{seed}" + ("" if epochs == EPOCHS else f"-x{epochs}")


def method_of(c: dict[str, Any]):
    from sca.routing import RouteSpec, SetAside

    if c["method"] == "route":
        return RouteSpec(slices=tuple(c["slices"]), tau=c["tau"], slice_tau=c["slice_tau"])
    return SetAside(heads=tuple(c["heads"]), units=tuple(c["units"]))


def train_one(config, condition: dict, anchor: dict, anti: dict, corpus, labels, probes, holdout, traj_stride: int,
              label: str, model_seed: int) -> dict:  # fmt: skip
    """One run of *condition*, recording every *traj_stride* steps the alignment with e₁ at every slice over the
    anchored op's probes and the other ops' (`alpha_anchored`, `alpha_other`, each slice by position), and the
    expected exact match per op on a slice of the held-out set (`eem_per_op`).
    """
    from sca.anchoring import AnchorSpec, AntiSpec, LabelSpec, alignment
    from sca.compute.routing import train_routed
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.routing import retain_draw
    from mini.store import get, put

    workdir = get_data_dir() / "runs" / label
    corpus_dir = get(corpus, workdir / "corpus")
    tokenizer = WordTokenizer(config.tokenizer)
    n_ops = len(OP_NAMES)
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
            fixed_draw=z["fixed_draw"],
        )
        context_op = z["op_ids"]
    retain = None
    if condition.get("retain_rate"):
        rng = np.random.default_rng([model_seed, RETAIN_SALT])
        retain = retain_draw(context_op, a_id, condition["retain_rate"], rng)
    with np.load(get(probes, workdir / "probes.npz")) as z:
        probe_tokens = z["tokens"]
    per_op = len(probe_tokens) // n_ops
    weights = np.concatenate([np.full(per_op, 1.0 if o == ANCHORED_OP else 0.0) for o in OP_NAMES])
    weights = weights / weights.sum()

    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    sub = np.concatenate([np.flatnonzero(ho.op_ids == o)[: ex2221.N_TRAJ_EEM_PER_OP] for o in range(n_ops)])
    color_ids = np.array([tokenizer.stoi[n] for n in PALETTE])
    tok2color = np.full(config.model.vocab_size, -1)
    tok2color[color_ids] = np.arange(len(PALETTE))
    sub_ho = ex2216.Holdout(
        ho.tokens[sub], ho.op_ids[sub], ho.posterior[sub], np.empty(0), np.empty((0, 0), dtype=np.int32),
        np.empty(0, dtype=np.int64), np.empty(0, dtype=bool),
    )  # fmt: skip
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    probe_ctx = ex2216._post_queries(P, sub_ho, K, tok2color)
    identity = projection(Subspace.axis(config.model.n_embd), 0.0)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    extra: dict[str, list] = {"alpha_anchored": [], "alpha_other": [], "eem_per_op": []}

    def on_record(_index: int, model) -> None:
        cos = alignment(model, probe_tokens)  # (L1, N, T)
        extra["alpha_anchored"].append(np.round(cos[:, weights > 0].mean(1), 4).tolist())
        extra["alpha_other"].append(np.round(cos[:, weights == 0].mean(1), 4).tolist())
        p = ex2216._color_probs(logits_at(model, sub_ho.tokens, identity, (), eq_role), color_ids)
        eem = ex2216._match(table, probe_ctx, p)
        extra["eem_per_op"].append([round(float(eem[sub_ho.op_ids == o].mean()), 4) for o in range(n_ops)])

    _, metrics, traj = train_routed(
        config,
        corpus_dir,
        method=method_of(condition),
        label_p=spec,
        probe_tokens=probe_tokens,
        probe_weights=weights,
        newline_id=tokenizer.stoi["\n"],
        min_line_tokens=ex2221.context_length(K),
        checkpoint_dir=workdir,
        anchor=AnchorSpec(**anchor),
        anti=AntiSpec(**anti),
        push_scale=condition.get("push_scale", 1.0),
        retain=retain,
        crop=ex2221.CROP_POLICY,
        traj_stride=traj_stride,
        on_record=on_record,
    )
    return {
        "label": label,
        "val_loss": [m.val_loss for m in metrics],
        "train_loss": [m.train_loss for m in metrics],
        "traj": {k: np.asarray(v).tolist() for k, v in traj.items()} | extra,
        "n_retain": int(retain.sum()) if retain is not None else 0,
        "checkpoint": put(workdir / "model", name=f"{NAME}-{label}-ckpt"),
    }


def score_one(checkpoint, condition: dict, holdout, label: str) -> dict:
    """Expected exact match per op on the whole held-out set: clean (`clean`), with e₁ projected out at every slice and
    position (`edit_e1`), and with the set-aside parts removed (`remove`, SGTM only).
    """
    from sca.compute.model import load_checkpoint
    from sca.data.named_colors import WordTokenizer
    from sca.data.ops import PALETTE
    from sca.intervention import Subspace, logits_at, projection
    from sca.model.ngpt import NGPT
    from sca.routing import SetAside, remove_set_aside
    from mini.store import get

    workdir = get_data_dir() / "score" / label
    get(checkpoint, workdir / "model")
    model, config, _ = load_checkpoint(workdir)
    assert isinstance(model, NGPT)
    ho = ex2216.load_holdout(get(holdout, workdir / "holdout.npz"), K)
    tokenizer = WordTokenizer(config.tokenizer)
    color_ids = np.array([tokenizer.stoi[n] for n in PALETTE])
    tok2color = np.full(config.model.vocab_size, -1)
    tok2color[color_ids] = np.arange(len(PALETTE))
    P = ex2216._get_posterior()
    table = P.build_table(ex2218.table_of(OP_NAMES))
    ctx = ex2216._post_queries(P, ho, K, tok2color)
    eq_role = ex2216.query_role(K, ex2216.QUERY_EQ)
    width = config.model.n_embd
    every = tuple(range(config.model.n_layer + 1))
    identity = projection(Subspace.axis(width), 0.0)
    edit = projection(Subspace.axis(width), 1.0)

    def per_op(m, op, slices) -> list[float]:
        p = ex2216._color_probs(logits_at(m, ho.tokens, op, slices, eq_role), color_ids)
        x = ex2216._match(table, ctx, p)
        return [round(float(x[ho.op_ids == o].mean()), 5) for o in range(len(OP_NAMES))]

    out = {
        "label": label,
        "ops": list(OP_NAMES),
        "clean": per_op(model, identity, ()),
        "edit_e1": per_op(model, edit, every),
    }
    method = method_of(condition)
    if isinstance(method, SetAside):
        out["remove"] = per_op(remove_set_aside(model, method), identity, ())
    return out


def rows_of(meta, conditions: tuple[str, ...], seeds: tuple[int, ...], epochs: int) -> list[dict]:
    """One row per (condition, seed): the fixed labels experiment's row at the seed (config, schedules), with the
    condition's masks in place of the terms.
    """
    base = {r["model_seed"]: r for r in fl.rows_of(meta, [(RATE, s) for s in seeds], None, epochs)}
    return [
        base[s] | {"kind": c, "condition": CONDITIONS[c], "label": label_of(c, s, epochs)}
        for c in conditions
        for s in seeds
    ]


def run(ctx: Ctx, conditions: tuple[str, ...] = tuple(CONDITIONS), seeds: tuple[int, ...] = SEEDS[:1],
        epochs: int = EPOCHS) -> dict:  # fmt: skip
    resolved = ctx.run(ex2222.resolve_reused, [], role="prep")
    draws = ctx.map(fl.draw_labels, [resolved["labels"]] * len(seeds), list(seeds), [fl.RATES[RATE]] * len(seeds), role="prep")  # fmt: skip
    by_seed = dict(zip(seeds, draws, strict=True))
    rows = rows_of(resolved["meta"], conditions, seeds, epochs)
    n = len(rows)
    stride = [
        max(1, round(fc.sps.TRAJ_STRIDE_EPOCHS * ex2222.ex2217.epoch_length_of(resolved["meta"].total_tokens, r["config"])))
        for r in rows
    ]  # fmt: skip
    done = ctx.map(
        train_one,
        [r["config"] for r in rows],
        [r["condition"] for r in rows],
        [r["anchor"] for r in rows],
        [r["anti"] for r in rows],
        [resolved["corpus"]] * n,
        [by_seed[r["model_seed"]]["labels"] for r in rows],
        [resolved["probes"]] * n,
        [resolved["holdout"]] * n,
        stride,
        [r["label"] for r in rows],
        [r["model_seed"] for r in rows],
        role="train",
    )
    scored = ctx.map(
        score_one,
        [t["checkpoint"] for t in done],
        [r["condition"] for r in rows],
        [resolved["holdout"]] * n,
        [r["label"] for r in rows],
        role="measure",
    )
    return {"runs": [{"label": s["label"], "clean": s["clean"], "edit_e1": s["edit_e1"], "remove": s.get("remove")} for s in scored]}  # fmt: skip


def smoke(ctx: Ctx) -> dict:
    """Both conditions at one seed for eight epochs, scored."""
    return run(ctx, epochs=8)


STAGE = "smoke"
"""Which entry `main` runs."""


def main(ctx: Ctx) -> dict:
    return {"smoke": smoke, "run": run}[STAGE](ctx)


COMPUTE = fl.COMPUTE

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
