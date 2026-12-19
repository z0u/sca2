# SCA2: Concept control in transformers with Sparse Concept Anchoring

Develop a training-time method for transformers that puts concepts where you can find them, so removal has predictable efficacy and bounded side-effects.

## Project summary

Post-hoc interpretability tools (sparse autoencoders, probes, concept activation vectors) search for concepts after training. If a concept is fragmented across redundant directions, the search can miss some of them, and suppressing the ones you found may leave the rest intact — a completeness problem that post-hoc methods can't rule out.

Sparse Concept Anchoring (SCA) adds a light geometric regularizer to the training objective, guiding a concept toward a known location (a direction or subspace) using a small number of noisy labels. Because the concept then lives where you put it, suppressing or ablating it has side-effects you can bound analytically from the geometry, before running the intervention. We don't know of another training-time localization method with that property.

This is part of a milestone program.

![Milestone map: M1 (autoencoders) complete, M2 (transformers) in progress, M3 (language models) and M4 (LLM fine-tunes) planned. Within M2, D2.1 (anchor a concept) and D2.2 (operations and steering) are complete, D2.3 (asymmetric verification) is in progress, and D2.4 (publication) is under way.](/docs/public/milestones.svg)

- M1 anchored concepts in autoencoders. Done: [published in GRaM @ ICLR 2026](https://arxiv.org/abs/2512.12469). [M1 blog post](/references/d1.3-intervening-sca.md); [source](https://github.com/z0u/ex-preppy)
- **M2 tests whether it transfers to transformers (this project)**
- M3 and M4: Small language models and LLM fine-tunes with real safety targets, sycophancy the lead candidate.

### M2

M2 trains a small transformer to do vector math. The vectors are colors, in a synthetic color-mixing domain with unambiguous ground truth (`red + blue = purple`):

- D2.1: Does SCA work in a transformer at all? [Reports](/docs/index.md#d21-anchoring-in-a-transformer)

  Anchor a concept such as _red_ across the residual stream in the color-mixing task; probe each layer for the anchored concept, and confirm that completion accuracy (predicting the correct result color) matches an un-anchored baseline.

  Done. See [D2.1 blog post](/references/d2.1-anchored-transformer.md).

- D2.2: Abstract concepts and steering. [Reports](/docs/index.md#d22-anchoring-an-operation)

  Anchor an abstract _operation_ that the model infers from solved examples in its context (e.g. _difference_, rather than a concrete attribute like _redness_); sweep over layers; confirm task performance is intact and that suppression scales as it did in the autoencoders.

  Done. See the [D2.2 post](https://www.lesswrong.com/posts/vHseiM5wgnJkD9gNw/anchoring-and-removing-an-inferred-concept-in-a-transformer) ([snapshot](/references/d2.2-anchoring-and-removing-inferred-concept.md)), and the [D2.2 design doc](/docs/m2/d2.2/design.md) for the recipe, the claims, and what comes next.

- D2.3: Engineering asymmetry

  Add a verification task to the in-context grammar: given a context whose query comes with a candidate answer, the model ends the line with `TRUE` or `FALSE`, saying whether the candidate follows the examples. Then test whether an edit can remove _completion_ (producing the answer) while keeping _verification_ (recognizing a right one): the experimental analog for letting a model recognize a behavior without being able to produce it. D2.2 found that the anchor holds the evidence for the op, which verification also draws on, so this will likely need a designed circuit; the leads are under Future work in the [D2.2 design doc](/docs/m2/d2.2/design.md#future-work).

- D2.4: Consolidation and publication

  Ongoing through M2: each deliverable is written up as a post as it finishes, so the D2.1 and D2.2 posts are the first two pieces of D2.4. The [experiment site](https://z0u.github.io/sca2) holds every report they draw on.

Why the synthetic domain first, rather than language models straight away? A toy domain keeps a negative result interpretable. In an LLM, a null result at this stage could mean the method failed, or it could mean any of the other things that can go wrong in language-model training. The color domain removes those confounds, so M2 tests the method itself.

## Working in this repo

Use `./go` for the repo (deps, checks, reports, the site) and `mini` for experiments (compute, durable results).

A full pass over one experiment looks like this:

```bash
./go install                                   # once per checkout: deps + git hooks
./go auth --check                              # confirm Modal + HF credentials

# Science loop — experiments run under mini (memoized: re-runs only what changed)
mini run docs/m2/ex-2.1.2/experiment.py --app modal --budget 2h
mini status ex-2.1.2                           # read-only; also: watch, logs, results
mini retry docs/m2/ex-2.1.2/experiment.py      # after a fix — finished tasks are reused

# Report loop — reports read stored results; they never re-run the experiment
./go serve docs/m2/ex-2.1.2/report.py          # edit live, with reload
./go preview                                   # export stale reports → local site → :8000
./go check --fix                               # lint/format/types/tests before committing

# Ship
./go publish docs/m2/ex-2.1.2/report.py        # sync the report bundle to the publish tier
git push                                       # open a PR; merging to main deploys the site
```

<details>
<summary><b>Launch &amp; advance</b> — <code>mini run</code></summary>

`mini run` launches the next stage and returns at once. Each call advances the DAG by one wake; finished tasks are memo hits, so re-running only does what's left.

```console
$ bin/mini run docs/demo/experiment.py --app modal --budget 2h
demo:
  ◌ train_one  train_one-5b23f9ed87eb  queued  ⧖ queued 1s ago  [fc-01KXYEE4WJ…]
  ◌ train_one  train_one-dbf269543ed8  queued  ⧖ queued 1s ago  [fc-01KXYEE503…]
… suspended — 2 task(s) in flight (re-run to advance)
```

`◌ queued` is launched-but-not-yet-running; `--budget` caps the run's wall-clock.
</details>

<details>
<summary><b>Wait for the next event</b> — <code>mini watch</code></summary>

`mini watch` blocks until the run settles or something needs your attention. It never advances the DAG, so interrupting it leaves the workers running.

```console
$ bin/mini watch demo --timeout 10m
⚠ needs attention: train_one-dbf269543ed8 settled failed
demo  —  running  (3 tasks)
```

Exit codes: `0`: settled all-done, `1`: settled with a failure, `3`: needs attention, `124`: timed out with work still in flight.
</details>

<details>
<summary><b>Check in</b> — <code>mini status --brief</code></summary>

`mini status` is like `watch`, but designed for polling. `--brief` prints the aggregate state, a count by state, and the tasks that need attention (failed / stale / wedged / long-queued):

```console
$ bin/mini status demo --brief
demo  —  failed  (3 tasks)
  2 done · 1 failed
  ✗ train_one  train_one-dbf269543ed8  failed  !! RuntimeError: synthetic mid-stage failure
```

Identical failures collapse to one counted line. A failed task drops off this list once it's re-run (or the function is edited).

Plain `mini status` lists every task with its metrics and heartbeat.
</details>

<details>
<summary><b>Recover</b> — <code>mini logs</code>, <code>mini retry</code></summary>

`FAILED` and `CANCELLED` are terminal: a plain `mini run` won't relaunch them. After fixing the problem `retry` re-runs just the failed tasks (finished ones stay memo hits):

```console
$ bin/mini logs demo train_one-dbf269543ed8
…
RuntimeError: synthetic mid-stage failure

$ bin/mini retry docs/demo/experiment.py --app modal
retrying 1 task(s): train_one-dbf269543ed8
```
</details>

## Related work

The closest existing method, gradient routing ([Cloud et al., 2024](https://arxiv.org/abs/2410.04332)), also steers where a concept lands during training, but by masking gradients rather than shaping the loss.

## License and citation

The code is under the [MIT License](/LICENSE). The prose, figures and reports (the README, `docs/` and the published site) are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The papers and posts in `references/` keep their own terms, since some are co-authored or by others.

To cite this work, use [`CITATION.cff`](/CITATION.cff); GitHub shows it as "Cite this repository".
