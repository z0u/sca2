---
name: backup
description: Nightly pull-based backup of a mi-ni project's GitHub repo, Hugging Face store bucket, and publish repo, installed from the mi-ni template's `templates/backup/` into a separate backup repo. Use to set it up, check that it is running, or restore.
---

# Backups the project's own tokens cannot reach

A nightly job in a separate GitHub repo, under a separate account, pulls from the sources and writes to three targets that belong to the backup account: a mirror repo on GitHub for the code, a dataset on the Hub for the publish history, and a bucket on the Hub for the store. No token held by a development environment can reach any of them. The job never deletes anything the source still has, and never runs code fetched from the sources.

There isn't a second copy of the files in this project: the setup below fetches the template from mi-ni (upstream), as explained in [eng/environments.md](/eng/environments.md). The template lives at [`templates/backup/`](https://github.com/z0u/mi-ni/tree/main/templates/backup) and holds a workflow, `backup.py` (which makes the three copies), a restore note, and a README. This page is the runbook; the human's steps are marked.

Reads use read-only tokens from the account that owns the sources, and only for private sources; public ones are read anonymously. Writes use credentials from the backup account: the Hub targets get tokens minted fresh each run from their trusted publishers, so no long-lived write token is stored for them, and the mirror repo takes one stored fine-grained token, because the job's own token may not push workflow files.

Each copy keeps its own kind of history. In the mirror repo, the `mirror` branch tracks `main` on the source, and a `snap/<date>` tag records the tip each night. The backup bucket holds a copy of the store bucket, and keeps a file for 90 days after the source drops it. In the dataset, `pub/` replays the history of the publish repo one commit at a time, so every revision that a `publish.lock` has pinned stays recoverable, and `store/refs/` keeps every version of the store's name → artifact pointers, which the bucket would forget on overwrite, since it has no history.

## Setting it up

1. Create the backup account (human). A second account on both services covers more than scoped tokens do: a compromised login, or a slip by the owner. A plus-addressed email (`you+backup@…`) counts as a distinct account on both services and still reaches your inbox; GitHub's terms allow one such machine account beside a personal one, for automated tasks only. Give it its own password and 2FA, keep the recovery codes offline, and never log in from machines that hold day-to-day tokens. Don't add the project's account as a collaborator on the backup repos, since collaborators on personal repos get write access. A backup of public sources can be public; a private source gets private backups.

2. Create the backup repo (`<owner>/<project>-backup`) under the backup account and put the template in it. Don't copy the files from a development machine, which would put a backup-account credential there; use a Codespace on the backup repo, whose `GITHUB_TOKEN` is scoped to that repo. The template comes from `z0u/mi-ni`, which is public, so the Codespace needs no credential to fetch it, and the bootstrap only reads from the sources, like the nightly job. Initialise the repo with a README so a Codespace can open it, then in its terminal:

   ```bash
   curl -sL https://github.com/z0u/mi-ni/archive/refs/heads/main.tar.gz \
     | tar xz --strip-components=3 --wildcards '*/templates/backup'
   ```

   Uncomment the `env:` block and fill in the six names (the sources are `z0u/sca2`, `z0u/sca2-store`, and `z0u/sca2-pub`), fill in the README title, commit to the default branch (only the schedule on that branch runs), and delete the Codespace. The fallback is a fine-grained PAT with contents write on that one repo, used once and revoked. Then add a ruleset (Settings → Rules → Rulesets) for all branches that blocks force pushes and restricts deletions, with an empty bypass list, so the job's own token can't rewrite the history of the workflow that runs it.

3. Create the mirror repo (human, in the backup account): `<owner>/<project>-mirror`, empty, with the visibility from step 1. Three settings make it safe to push a foreign history into, and the job checks the first before every push:

   - Settings → Actions → General → Disable actions. Pushes made with a personal token trigger workflows, and the source's commits include its workflow files; with Actions off, nothing pushed here can run.
   - Settings → Rules → Rulesets: for all branches, block force pushes and restrict deletions; for all tags, restrict updates and deletions. Leave the bypass list empty, so the rule binds the token below and a `snap/<date>` tag is permanent.
   - A fine-grained personal access token of the backup account, scoped to this one repo: Contents read and write, Workflows read and write, Administration read (how the job reads the Actions setting). Put it in the `MIRROR_GH_TOKEN` secret of the backup repo and note its expiry; the code copy fails cleanly when it lapses.

   This is the one stored write credential. It lives wholly in the backup account, reaches one repo that holds no secrets, and the rulesets let it only append.

4. Create the Hub targets (human, in the backup account): the dataset `<ns>/<project>-backup` and the bucket `<ns>/<project>-backup-store`, with the visibility from step 1. Leave the bucket in the default storage region, the same as the source bucket, since the server-side copy works only within one region. These have to be human steps: an agent session holds the project's token, which can't create repos under another account.

5. Connect the write side (human, in the backup account). Under Trusted Publishers on the dataset's settings page, and again on the bucket's, add GitHub Actions with repository `<owner>/<project>-backup`, branch `main`, and workflow `backup.yml`. Each run then mints two tokens that last an hour and reach one target each; there is nothing to paste or rotate. To store a token instead, put a fine-grained one with write on the dataset and the bucket, and nothing else, in the `HF_TOKEN` secret of the backup repo, and the workflow skips the minting steps.

   The exchange failed once on a day the Hub was returning 500s, with `invalid_grant: This operation was aborted` while `repository`, `ref`, and `workflow_ref` all matched the job; the same workflow minted fine the next day. That message is the wording of a cancelled request rather than a claim mismatch, so treat it as a transient error on the Hub's side and retry later. GitHub's immutable subject claim (`sub` as `repo:<owner>@<id>/<repo>@<id>:ref:…`, on every repo created after 2026-07-15) is accepted, so a new backup repo needs no opt-out. If a retry still fails with matching claims, report it to the Hub with the `Request ID` the CLI prints.

   Until then, the stored-token fallback still keeps the two accounts apart: that token reaches only the two backup targets and lives wholly in the backup account. The only loss is that it doesn't rotate itself each run.

6. If any source is private, add read tokens (human, in the project's account): a fine-grained HF token with read on the bucket and the publish repo in `SOURCE_HF_TOKEN`, and a fine-grained GitHub token with contents read on the source repo in `SOURCE_GH_TOKEN`. Both are read-only, so a leak of the secrets in the backup repo can't delete anything, and revoking one only pauses the backup. Public sources need neither.

   Check visibility rather than assuming it, and check it the right way. The store bucket is a bucket, not a dataset, so `GET /api/datasets/<ns>/<name>` answers 401 for it however it is configured, and that 401 means "no such dataset" rather than "private". Ask `HfApi().bucket_info(...)`, or read it anonymously with `HfApi(token=False)`. Watch the credential too: `HF_TOKEN` is often unset in a devcontainer shell, the token sitting in `~/.cache/huggingface/token` where the client finds it on its own, so a hand-rolled `curl -H "Authorization: Bearer $HF_TOKEN"` sends an empty credential and 401s for that reason instead.

7. Run it once (Actions → Backup → Run workflow), then check each copy against the sources. The `mirror` branch should be at the tip of `main` on the source, with a `snap/<date>` tag. The backup bucket should hold `cas/…` and `refs/…`, with the same file count as the source. The dataset should hold `store/refs/…` and `pub/…`, with `pub/SOURCE_COMMIT` naming the head commit of the publish repo. And `state/last-run.json` should have the counts and no `errors` key.

   Before any of that, a dry run can size the first copy. It needs no write token, and no token at all for public sources (pass `SOURCE_HF_TOKEN=…` for a private one). It fetches the source into whatever `--repo` names, so point that at a scratch repo, and run it from the backup repo's checkout, where `backup.py` is at the root:

   ```bash
   git init -q /tmp/scratch
   SOURCE_REPO=… SOURCE_BUCKET=… SOURCE_PUBLISH_REPO=… \
   MIRROR_REPO=… BACKUP_DATASET=… BACKUP_BUCKET=… \
     python backup.py --dry-run --repo /tmp/scratch --state /tmp/scratch/state.json
   ```

8. Protect the sources too. This is independent of the backup and nearly free. Protect `main` with a ruleset (or a branch rule with bypass off) that restricts deletions and blocks force pushes, and add a tag ruleset beside it. `./go auth` requests contents, issues, pull requests, and actions on the PAT, never administration, so a scoped PAT can't lift such a rule. Keep HF tokens fine-grained and per-repo, and assume `repo.write` can delete a whole repo. Engineering environments hold a dev-pair token instead (see the `storage-envs` skill), which takes one production write token out of circulation.

## Why the code goes to a second repo

`GITHUB_TOKEN` may not create or update files under `.github/workflows/`, and no permission grants it, so a mirror pushed into the backup repo itself is rejected for any source with workflows: `refusing to allow a GitHub App to create or update workflow ... without 'workflows' permission`. Excluding or renaming those files is not a way out. They sit inside the commit trees, so dropping them means rewriting every commit, and rewritten shas give up what makes this a backup: the snapshot would no longer record the source's real tip, the descendant check would compare against a history that exists nowhere else, and a restore would return a repo that is not the one that was lost.

A personal token with workflows write can push them, and that is the token the code copy uses. But a push made with a personal token triggers workflows, and the commits include the source's. So the mirror lives in a repo of its own with Actions off, and the job reads that setting through the API before each push and refuses while it is on. Disabling workflows one by one after the push does not fix this: the API only knows workflow files that have already reached a pushed ref, so a new one would run once first.

## Keeping it running

GitHub disables a scheduled workflow in a public repo after 60 days without repository activity. The job commits `state/` on every run, and that commit counts; a private repo is exempt anyway. If it stops, the `workflow_dispatch` trigger restarts it. The minted write tokens need no rotation. The mirror token and a stored read token, if there is one, are the secrets with an expiry; the code copy fails on its own, with the other two unaffected, when the mirror token lapses.

Two signals say the history of a source was rewritten, which is the incident the backup exists for. The run emits a `::warning::` when `main` on the source is no longer a descendant of the mirror, and the `pub` copy fails when its marker names a commit the publish history no longer contains. Inspect before doing anything else; the snapshots and replayed commits already hold the record, and the other copies keep running.

The store copy follows the source with a delay, and the run record says how far behind it is. `missing` in `state/last-run.json` counts files the backup bucket holds that the source no longer does, and `state/store-missing.json` names them with the date each was first missed; `expired` counts the ones deleted that night, their window having passed. A `mini gc --store` upstream shows up as a batch of newly missing files and nothing else. If more than half of the backed-up files vanish from the source in one night, the run emits a `::warning::` and starts their clocks as usual, so there is the whole window to look. Nothing shortens a clock: the source can start one by deleting a file, and a lost or reset manifest only delays every expiry.

Two flags have defaults in `backup.py`, and you change them on the `python backup.py` line in the workflow. `--max-commits` (200) caps how much publish history one night replays, leaving the rest for later nights; the `pub` copy pays a round trip per commit however small (a first replay of 57 commits took five and a half minutes), so this is the flag that matters for a long history. `--retain-days` (90) is how long the backup bucket keeps a file after the source drops it, longer than the 14-day grace of `mini gc --store` by design, so a blob swept by mistake is still recoverable a season later. The store copy moves no bytes through the runner, since the Hub copies bucket files server-side by content hash, so a large store needs only a listing and a few API calls. Reads of a public source are anonymous by design, which the Hub warns about; if a first replay drags, a read-only `SOURCE_HF_TOKEN` gets higher rate limits without making any stored secret writable.

## Restoring

`RESTORE.md` in the backup repo ([template](https://github.com/z0u/mi-ni/blob/main/templates/backup/RESTORE.md)) covers the three copies. Each restores on its own and needs only write access to the target; the store comes back server-side, in seconds. Once a quarter, restore into throwaway targets and compare, and refresh a copy on a machine of your own. Seeding a dev pair from the backup (see the `storage-envs` skill) runs through the same steps and leaves you with something usable.