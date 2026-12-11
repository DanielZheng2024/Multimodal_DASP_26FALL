# Repository working notes

- Read `PROJECT_STATE.md` before continuing; update the current status, evidence and next steps when project state changes.
- On 2026-12-07 the user authorized publishing the effective dual/LN recipes to `main`, all attempted directions to experimental branches, and renaming experimental branches `exp_<content>`. This supersedes the older baseline-only and Token-only publication restrictions.
- On 2026-12-11 the user authorized merging the strongest experimental branch and final method into `main`. The merged `exp_dual_continual` history is retained; `--recipe final` exposes the frozen state_plus configuration and its measured controls. Roadmap text and frozen copies remain local and ignored. Do not equate the highest observed mean with proven superiority over size_plus.
- Later on 2026-12-11 the user authorized removing unnecessary repository files or ignoring them. Main now keeps runtime dependencies and compact evidence listed in `docs/repository-layout.json`. Raw artifacts and research-only scripts remain at immutable commit `c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a` and experimental branches; do not restore bulk archives to main. Run `experiments/verify_publication.py` on a clean checkout, and distinguish summary checks from historical per-sample audits.
- Publish only to remote `project` (`DanielZheng2024/Multimodal_DASP_26FALL`). Preserve upstream `he4cs/DASP` attribution, history and original baseline defaults.
- `main` exposes the validated recipes and their matched controls. Experimental branches retain complete attempts, failures, protocols and measured outcomes. See `docs/BRANCHES.md`.
- Keep historical results immutable. New runs use new directories. Publication manifests list original file hashes and intentional omissions; distinguish measured GPU results from publication-time checks.
- Keep datasets, model checkpoints, credentials, compiled local helpers and process handles out of Git.
