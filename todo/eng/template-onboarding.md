---
status: open
tags: [mini, tooling]
opened: 2026-12-18
---
# A setup walkthrough for a new project made from the mi-ni template

A project made from the template needs a fair amount of setup before its first experiment, and nothing lists it in one place. Today it lives in several docs, in this repo's history, and in memory. A walkthrough would help the next project, and it would make the template easier for someone else to adopt.

What it would cover, as far as this repo shows:

- **Storage.** The two Hugging Face pairs (bucket and dataset repo), production and `dev`, named in `[tool.mini]` and `[tool.mini.profiles.dev]`. Whether each is public or private, and what the publish tier exposes (see [publish-tier hardening](publish-tier-hardening.md)).
- **Compute.** Modal tokens and the Modal environment for `dev`.
- **Secrets.** Where each token goes for local work, for CI, and for a cloud environment: `HF_TOKEN`, Modal, Pushover for `bin/notify`. `./go auth --check` already validates some of them.
- **Publishing.** GitHub Pages for the site, the print bucket, and the CI token that writes it.
- **Identity.** `LICENSE`, `CITATION.cff` (authors, ORCID, title, abstract), the README summary, and `pyproject.toml` project metadata. mi-ni's own `CITATION.cff` is a starting point.
- **Agents.** The cloud environment setup script that copies the repo hooks (see `eng/operations.md`), the routines in `.claude/routines/`, and the `WELFARE.md` contact settings.
- **Clean-up.** The template experiments that a new project doesn't need (see [remove the template experiments](remove-template-experiments.md)), and [backups](backups.md).

The form is open. One option is a `./go setup` (later `mini setup`) that checks each item and prints what is missing, the way `./go auth --check` does for tokens. Another is a skill that walks an agent through the list with the person, asking for the values it can't find. A checklist page in the template docs could come first and feed either one.

This belongs in mi-ni once it exists. It is tracked here because this repo is where the setup steps were learned.
