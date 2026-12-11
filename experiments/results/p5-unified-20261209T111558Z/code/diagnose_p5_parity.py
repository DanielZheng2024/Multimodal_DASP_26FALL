import sys
import os
deterministic = '--deterministic' in sys.argv
if deterministic:
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
root = Path('/workspace/DASP-roadmap-20261206')
sys.path[:0] = [str(root / 'experiments'), str(root)]
import json
import gc
import torch
import phase3_data as data
import evaluate_plus as wrapper
data.setup()
if deterministic:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
wrapper.install('ks50')
run = Path(sys.argv[1])
loader, _ = data.loader('ks50', data.CONDITIONS['audio_gaussian_noise'])
inputs = []
for a, v, _ in loader:
    inputs.append((a, v))
    if len(inputs) == 2: break
snapshots = []
for name in ('dual_lr4', 'dual_lr4', 'fallback_lr4'):
    _, model = wrapper.evaluator.make_model('ks50', 1, name, run)
    if name == 'fallback_lr4': model.policy['fallback'] = False
    model.reset()
    states = []
    for tensors in inputs:
        with torch.no_grad(): out = model(tuple(t.cuda() for t in tensors))
        states.append({'out': out.cpu(), 'last': dict(model.last),
                       'params': {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if p.requires_grad}})
    snapshots.append(states)
    del model, out
    gc.collect(); torch.cuda.empty_cache()
results = []
for which in (1, 2):
    for batch in range(2):
        a, b = snapshots[0][batch], snapshots[which][batch]
        diffs = {n: float((p-b['params'][n]).abs().max()) for n,p in a['params'].items()}
        results.append({'comparison': 'repeat' if which == 1 else 'new', 'batch': batch,
                        'max_output_error': float((a['out'] - b['out']).abs().max()),
                        'predictions_differ': int((a['out'].argmax(1) != b['out'].argmax(1)).sum()),
                        'parameter_max_diffs': diffs, 'old': a['last'], 'new': b['last']})
data.write_json(run / ('disabled-parity-deterministic.json' if deterministic else 'disabled-parity-diagnostic.json'), results)
print(json.dumps(results))
