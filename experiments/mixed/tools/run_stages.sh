#!/usr/bin/env bash
# Run this after reviewing the stock comparison. Stop before the 48 jobs on any replay mismatch.
set -eu -o pipefail
umask 077
base="$(cd "$(dirname "$0")/.." && pwd)"
cd "$base"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
test "$(cat outputs/reproduction/exit-code)" = 0
test ! -e outputs/supplement-complete.json
test -f outputs/reproduction/reproduction.json
(cd data && sha256sum --quiet -c ../metadata/media.sha256)
for stage in replay supplement; do
    if [[ -f "outputs/$stage-complete.json" ]]; then continue; fi
    date -u +%FT%TZ
    if python -u -B tools/run_mixed.py --stage "$stage" >>"outputs/$stage.log" 2>&1; then
        echo 0 > "outputs/$stage.exit"
        tail -n 2 "outputs/$stage.log"
    else
        rc=$?
        echo "$rc" > "outputs/$stage.exit"
        tail -n 20 "outputs/$stage.log"
        exit "$rc"
    fi
done
python -B tools/analyze.py
date -u +%FT%TZ
