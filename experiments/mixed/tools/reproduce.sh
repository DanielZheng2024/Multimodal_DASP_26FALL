#!/bin/bash
# Run from the experiment directory containing code/, data/, ckpt/, tools/ and metadata/.
set -euo pipefail
umask 077
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
base=$PWD
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
out=$base/outputs/reproduction
mkdir -p "$out"
test ! -e "$out/stock.csv" || { echo "Refusing to overwrite stock evaluation"; exit 2; }
test -f "$base/metadata/media.sha256"
date -u +%FT%TZ > "$out/start.utc"
trap 'rc=$?; echo "$rc" > "$out/exit-code"; date -u +%FT%TZ > "$out/finish.utc"' EXIT
echo '39ae5324aa39c6e87868a914424706505c611d899a124235a2eaf4bde3804527  ckpt/cav-mae-ft-vgg.pth' | sha256sum -c -
echo 'd433d2c48f5ffc543f0bc6bb6d35930f720f6f32df36b88a83317d9222f1dd0c  code/results/mixed.csv' | sha256sum -c -
(cd code && sha256sum -c ../metadata/source.sha256 > "$out/source-verify.txt")
(cd data && sha256sum -c ../metadata/media.sha256 > "$out/media-verify.txt")
test "$(wc -l < "$out/media-verify.txt")" -eq 7178
python -V
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpu.csv"
python -m pip freeze > "$out/environment.txt"
python - <<'PY'
import torch, torchaudio, torchvision, timm, numpy
print(torch.cuda.get_device_name(),torch.__version__,torchaudio.__version__,torchvision.__version__,timm.__version__,numpy.__version__)
assert torch.cuda.is_available()
PY
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 2 > "$out/samples-gpu.csv" &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || true; echo "$rc" > "$out/exit-code"; date -u +%FT%TZ > "$out/finish.utc"' EXIT
cd code
time python -B -u evaluate.py --dataset vggsound --protocol mixed --table --data "$base/data" --ckpt "$base/ckpt" --output "$out/stock.csv"
cd "$base"
python -B tools/compare.py code/results/mixed.csv "$out/stock.csv" "$out"
