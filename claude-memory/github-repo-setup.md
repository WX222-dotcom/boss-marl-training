---
name: github-repo-setup
description: projects-v3 is pushed to a private GitHub repo; how nested repos are vendored and what is deliberately not uploaded
metadata:
  node_type: memory
  type: project
  originSessionId: 3a32f728-3efe-449c-9626-6ade2ee79f43
  modified: 2026-12-23T18:32:25.856Z
---

On 2026-12-23 `projects-v3` was pushed to the private repo https://github.com/WX222-dotcom/boss-marl-training (local `master` tracks `origin/main`, first commit `d6658fd`).

The five subfolders (BenchMARL, rl, tensordict, VectorizedMultiAgentSimulator, ControllingBehavioralDiversity) keep their own upstream `.git`; their files were added to the top-level repo with `git update-index --add`, not as submodules. `core.filemode=false` is set in the top-level repo.

**Why:** the user asked that data and experiment results not be uploaded. Claude also left out results.md, experiment-note.txt, gradps-related.txt and giveme.md because they report results or describe the unpublished paper; the user was told. They then asked for Claude-related files to be uploaded, so CLAUDE.md and a copy of these memory notes (in claude-memory/) are in the repo; the rest stay excluded.

**How to apply:** run git from the `projects-v3` root, and check `git status` for new result files before committing (`.gitignore` covers the known ones). No GitHub login is stored, so a push needs a token from the user; never write a token to memory or the repo.
