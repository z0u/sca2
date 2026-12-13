---
status: done
tags: [cli]
opened: 2026-07-14
closed: 2026-12-13
bundle: cli-devx
---
# No way to delete an experiment's memo state

From the 2026-07-14 cold-exploration session on CLI usability; the copy-pasteable-hints / sorting / help-text tier shipped (see [mi-ni#57](https://github.com/z0u/mi-ni/issues/57) for the running thread).

`mini gc <name>` sweeps only stale attempt files/superseded records, so a scratch or renamed experiment's DONE records live forever — on Modal too (a `cli-probe` probe experiment now sits there as a permanent example). Wants a `mini rm <name>` with the same dry-run-by-default posture as gc. The manual escape hatch, verified: `bin/modal dict delete mini-cp-<name> --yes` plus `bin/modal volume delete <name> --yes` clears both planes — which is roughly what `mini rm` would wrap.

## Notes

**2026-12-13, tech-debt routine** — Shipped as `mini rm <name>`: dry run by default, `--apply` deletes. Locally it removes `.mini/<name>`; on Modal the control `Dict`, the Volume and the local launch stamp, in the active profile's Environment. It refuses while a task is in flight, and refuses a Volume holding `store/refs/` (a bucketless run's artifact store). Artifact blobs are left to `mini gc --store`. Checked live on the dev Environment with a throwaway `Dict` and Volume. The `cli-probe` experiment named above no longer shows on dev; it may still sit in the base Environment, which this session left alone.
