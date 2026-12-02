# Repository working notes

- Read `PROJECT_STATE.md` before continuing project work. Update its date, completed work, evidence, limitations, and next steps when a task changes project state.
- This publication contains the original Source/DASP baseline and its reproduction records. Preserve default algorithm settings and learning rates.
- Per the user's instruction, unsuccessful method variants and learning-rate experiments belong in `PROJECT_STATE.md` only. Do not commit their implementations unless the user changes that scope.
- Keep historical baseline result files immutable. New evaluations use a new run directory; distinguish archived measurements from newly verified executions.
- Do not commit datasets, model checkpoints, credentials, or local runtime state. Preserve upstream attribution and history.
