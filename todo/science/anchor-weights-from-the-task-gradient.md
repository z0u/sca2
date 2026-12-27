---
status: done
tags: [anchoring, schedule, mask-push]
opened: 2026-12-22
closed: 2026-12-27
---
# Anchor term weights set from the size of the task gradient

In the mask-push experiment (E8), the directional mute worked with a flat weight held for the whole run, while the anchor needs its anti term eased over training. One account: a mute scales a gradient the task already sends, so its effect shrinks as that gradient shrinks over training and follows the learning dynamics of the model with no schedule of its own. A loss term adds a gradient of its own, so a flat weight keeps acting at the same strength after the task gradient has quietened. The paper review asked whether the anchor could get the same property by tying its term weights to the size of the task gradient, so that the pull and anti terms act as a fraction of what the task sends at each slice.

To try: scale the anchor and anti term gradients at each slice to a fixed fraction of the norm of the task gradient arriving there (computed inside the backward pass, with no gradient through the scale), held flat over training, beside the scheduled recipe. A first check is whether the account holds at all: compare the norm of the task gradient along $e_1$ over training with the recipe schedule of the anti term. If the two already fall together, the schedule may be doing this by hand.

## Notes

**2026-12-22, task-gradient thread** — The first check ran on the fixed confirmation's kept checkpoints ([task-gradient](/docs/m2/task-gradient/report.py)). The task gradient along e₁ grows over training rather than quietening. From epoch 16 on, an anti term at a flat weight keeps its share of the task push along e₁ to within about a factor of two, so a weight set as a fixed fraction of the task gradient would act much like a flat anti weight, which earlier reports found lowers removal late and loses grading. The recipe lowers the share by easing the weight, most at the deep slices. Whether to close or reshape this item is open.

**2026-12-23, anti-balance thread** — A second check asked whether an anti weight could be set to hold the anti gradient along e₁ level with the anchor gradient, which the task-gradient report found in rough balance on the recipe ([anti-balance](/docs/m2/anti-balance/report.py)). On the flat-anti runs the two balance at every anti weight from 0.115 to 0.2, because the anchor gradient grows with the weight and absorbs most of the change, so the balance does not pick out a weight. A controller holding it would get little to steer by: the fixed point is not pinned down, the spread between runs is about as wide as the whole range tried, and the setpoint of one depends on the label rate. At the weights (λ* with an AdamW stand-in) the anti gradient roughly cancels the others along it in every condition, and λ* scatters too widely to set a weight by. One hint: at 0.2, runs where the anti term ran ahead of the anchor removed less. No controller scout was launched.

**2026-12-27, housekeeping** — Closed: on 12-24, after the anti-balance report, the search for a control expression for the anti term was set aside for now. Both checks found no task-tied or balance-tied rule that picks a weight, so the next step would be a new design rather than more of this item. Reopen it, or open a fresh item, if a self-tuning anti weight comes back.
