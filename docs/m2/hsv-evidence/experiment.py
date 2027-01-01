"""HSV evidence: where and when the per-example judgement for each HSV op becomes readable, on stored checkpoints.

Evidence for `difference` is written at slice 1, at the example answers (the block1-edit experiment). This experiment
asks the same of the three HSV ops, which every run learns in one step after a plateau, before any HSV op is anchored.
With no new training, it reads stored checkpoints of three sets of runs:

- the recipe of record (`difference` anchored), the fixed confirmation at seeds 712 to 719, with checkpoints kept
  every 32 epochs and at the end;
- unanchored controls at the same seeds (the anneal confirmation's, end checkpoints only);
- two unanchored controls of the masking scout at seeds 902 and 903, with checkpoints kept at epochs 4 to 256 on a
  doubling grid and at the end.

On each checkpoint it takes:

- the skill on each op (expected exact match at the query, on the held-out contexts), so the HSV step can be placed;
- for `difference` and each HSV op, whether an example fits the op, decoded by a linear probe from the state at its
  answer, at each slice (AUC on held-out contexts). Also on the examples that fit none of the four ops learned first
  (`mix`, `lighten`, `darken`, `difference`), since answers of different ops often coincide and the probe could
  otherwise find an HSV op through one of them;
- how well each color attribute (RGB channels, hue as a point on the chroma disc, saturation, value) is decoded
  linearly from the color embeddings, with cross-validation over the 216 colors.

    bin/mini run docs/m2/hsv-evidence/experiment.py --app modal --max-containers 18 --budget 30m
    bin/mini status hsv-evidence --app modal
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


lr = _load_sibling("low-runs", "hsv_evidence_lr")
ms = _load_sibling("masking-scout", "hsv_evidence_ms")
fc, ac = lr.fc, lr.ac
ex2216, ex2221, ex2222 = lr.ex2216, lr.ex2221, lr.ex2222

NAME = "hsv-evidence"
OP_NAMES = lr.OP_NAMES
K = lr.K
UNIT = lr.UNIT
ANSWERS = lr.ANSWERS
N_SLICES = lr.N_SLICES
PROBED_OPS = ("difference", "hue-hsv", "sat-hsv", "value-hsv")
EARLY_OPS = ("mix", "lighten", "darken", "difference")
"""The ops every run learns before the HSV step. The exclusive probe keeps only the examples that fit none of them."""
N_FOLDS = 8
RIDGE = 1e-2
SEEDS: tuple[int, ...] = fc.SEEDS
KEPT_CONTROL_SEEDS: tuple[int, ...] = (902, 903)

PREFIX = "reports/m2/hsv-evidence"
ROWS_REF = PREFIX + "/rows"


def runs() -> list[dict[str, Any]]:
    """Every run this experiment reads, with the refs of its end checkpoint and (where published) its kept ones."""
    out = []
    for s in SEEDS:
        label = fc.label_of(s, None)
        out.append({"label": label, "kind": "anchored", "model_seed": s,
                    "checkpoint": fc.CHECKPOINT_REF.format(label=label), "kept": fc.KEPT_REF.format(label=label)})  # fmt: skip
        label = ac.label_of(s, None, "control")
        out.append({"label": label, "kind": "control", "model_seed": s,
                    "checkpoint": ac.CHECKPOINT_REF.format(label=label), "kept": None})  # fmt: skip
    for s in KEPT_CONTROL_SEEDS:
        label = f"{ms.NAME}-control-r2-s{s}"
        out.append({"label": label, "kind": "control, kept", "model_seed": s,
                    "checkpoint": ms.CHECKPOINT_REF.format(label=label), "kept": ms.KEPT_REF.format(label=label)})  # fmt: skip
    return out


def resolve(rows: list[dict]) -> dict:
    """The held-out set and every run's checkpoint artifacts, by ref."""
    from mini.store import get_ref

    holdout = get_ref(ex2221.HOLDOUT_REF.format(key=ex2222.MAIN_KEY))
    found = {r["checkpoint"]: get_ref(r["checkpoint"]) for r in rows}
    found |= {r["kept"]: get_ref(r["kept"]) for r in rows if r["kept"] is not None}
    missing = [k for k, v in found.items() if v is None]
    assert holdout is not None and not missing, f"not published: {missing}"
    return {"holdout": holdout, "artifacts": found}


def embedding_r2(model, color_ids) -> dict[str, float]:
    """Cross-validated ridge R² of each color attribute from the color embeddings (216 colors, `N_FOLDS` folds)."""
    import colorsys

    from sca.data.ops import TOP, colors

    emb = np.asarray(model.transformer.wte)[np.asarray(color_ids)].astype(np.float64)
    rgb = np.array(colors(), float) / TOP
    hsv = np.array([colorsys.rgb_to_hsv(*c) for c in rgb])
    targets = {
        "red": rgb[:, 0],
        "green": rgb[:, 1],
        "blue": rgb[:, 2],
        "hue (x)": hsv[:, 1] * np.cos(2 * np.pi * hsv[:, 0]),
        "hue (y)": hsv[:, 1] * np.sin(2 * np.pi * hsv[:, 0]),
        "saturation": hsv[:, 1],
        "value": hsv[:, 2],
    }
    fold = np.random.default_rng(0).permutation(len(emb)) % N_FOLDS
    out = {}
    for name, t in targets.items():
        pred = np.zeros_like(t)
        for f in range(N_FOLDS):
            tr = fold != f
            mu, tm = emb[tr].mean(0), t[tr].mean()
            x = emb[tr] - mu
            w = np.linalg.solve(x.T @ x + RIDGE * tr.sum() * np.eye(emb.shape[1]), x.T @ (t[tr] - tm))
            pred[~tr] = (emb[~tr] - mu) @ w + tm
        out[name] = float(1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return out


def measure(model, scorer, tok2color) -> dict:
    """Every measurement on one checkpoint: per-op skill, the fits probes by slice, and the embedding decoding."""
    from sca.intervention import Subspace, projection

    ho = scorer.ho
    width = model.transformer.wte.shape[1]
    clean = scorer.score(model, projection(Subspace.axis(width), 0.0), ())
    st = lr._states(model, ho.tokens)
    n_colors = len(scorer.color_ids)
    y = tok2color[ho.tokens[:, list(ANSWERS)]]
    a = tok2color[ho.tokens[:, [UNIT * i for i in range(K)]]]
    b = tok2color[ho.tokens[:, [UNIT * i + 2 for i in range(K)]]]
    fit = scorer.table.lookup(a * n_colors + b, y) > 0  # (ops, contexts, examples)
    groups = np.repeat(np.arange(len(ho.tokens)), K)
    early = np.any([fit[OP_NAMES.index(o)] for o in EARLY_OPS], axis=0).ravel()
    probe: dict[str, dict] = {}
    for o in PROBED_OPS:
        fits = fit[OP_NAMES.index(o)].ravel().astype(float)
        row: dict[str, Any] = {"base_rate": float(fits.mean()), "all": [], "exclusive": []}
        for s in range(N_SLICES):
            x = np.asarray(st[s][:, list(ANSWERS)].reshape(-1, width), np.float64)
            row["all"].append(lr._probe_auc(x, fits, groups))
            if o not in EARLY_OPS:
                row["exclusive"].append(lr._probe_auc(x[~early], fits[~early], groups[~early]))
        probe[o] = row
    return {
        "skill": dict(zip(OP_NAMES, scorer.per_op(clean).tolist(), strict=True)),
        "probe": probe,
        "embedding": embedding_r2(model, scorer.color_ids),
    }


def measure_one(kept, checkpoint, holdout, label: str) -> list[dict]:
    """The measurements on each checkpoint a run kept (if any), and on its end checkpoint."""
    from mini import get_data_dir
    from mini.store import get

    workdir = get_data_dir() / NAME / label
    end_model, _, color_ids, tok2color = ex2216._load_run(checkpoint, workdir)
    scorer = lr._Scorer(get(holdout, workdir / "holdout.npz"), tok2color, color_ids)
    out = []
    if kept is not None:
        epochs = sorted(int(c.name.split("/")[0].removeprefix("epoch-")) for c in kept.children)
        for e in epochs:
            model = ex2221.kept_checkpoint(kept, e, workdir / "kept")[0]
            out.append({"label": label, "epoch": e} | measure(model, scorer, tok2color))
    out.append({"label": label, "epoch": lr.EPOCHS} | measure(end_model, scorer, tok2color))
    return out


def design() -> dict[str, Any]:
    return {
        "experiment": NAME,
        "sources": ["fixed-confirm", "anneal-confirm", "masking-scout"],
        "ops": list(OP_NAMES),
        "probed_ops": list(PROBED_OPS),
        "early_ops": list(EARLY_OPS),
        "k": K,
        "answers": list(ANSWERS),
        "n_slices": N_SLICES,
        "n_folds": N_FOLDS,
    }


def publish(rows: list[dict], measured: list[list[dict]]) -> dict:
    import json

    from mini.store import put, set_ref

    meta = {r["label"]: {k: r[k] for k in ("kind", "model_seed")} for r in rows}
    body = {"design": design(), "runs": [meta[m["label"]] | m for ms_ in measured for m in ms_]}
    set_ref(ROWS_REF, put(json.dumps(body).encode(), name=f"{NAME}-rows.json"))
    return {"n_rows": len(body["runs"])}


def main(ctx: Ctx) -> dict:
    rows = runs()
    resolved = ctx.run(resolve, rows, role="prep")
    arts = resolved["artifacts"]
    measured = ctx.map(
        measure_one,
        [None if r["kept"] is None else arts[r["kept"]] for r in rows],
        [arts[r["checkpoint"]] for r in rows],
        [resolved["holdout"]] * len(rows),
        [r["label"] for r in rows],
        role="measure",
    )
    return ctx.run(publish, rows, measured, role="prep")


COMPUTE = {
    "prep": dict(cpu=2, timeout=900),
    # A d64 model, up to fourteen checkpoints per run, two forward passes over the 14,000 held-out contexts and a
    # few small ridge fits each: a few minutes per run on a CPU.
    "measure": dict(cpu=4, memory=16384, timeout=2400, watchdog=900),
}

experiment = Experiment(name=NAME, main=main, roles=COMPUTE)
