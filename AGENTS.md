# Repository working notes

- Read `PROJECT_STATE.md` before continuing; update the current status, evidence and next steps when project state changes.
- On 2026-12-07 the user authorized publishing the effective dual/LN recipes to `main`, all attempted directions to experimental branches, and renaming experimental branches `exp_<content>`. This supersedes the older baseline-only and Token-only publication restrictions.
- Publish only to remote `project` (`DanielZheng2024/Multimodal_DASP_26FALL`). Preserve upstream `he4cs/DASP` attribution, history and original baseline defaults.
- `main` exposes the validated recipes and their matched controls. Experimental branches retain complete attempts, failures, protocols and measured outcomes. See `docs/BRANCHES.md`.
- Keep historical results immutable. New runs use new directories. Publication manifests list original file hashes and intentional omissions; distinguish measured GPU results from publication-time checks.
- Keep datasets, model checkpoints, credentials, compiled local helpers and process handles out of Git.
