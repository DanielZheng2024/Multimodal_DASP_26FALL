"""Audited prequential evaluation for dual, continual and closure experiments."""
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
import phase3_data as data
from dasp_phase3 import Phase3DASP, VARIANTS
from methods.dasp import DASP
from methods.pta import PTA
from methods.source import Source
from models.model import get_model


def make_model(dataset, seed, name, run):
    data.seed_all(seed)
    cfg = data.settings(dataset, seed)
    classes = 50 if dataset == 'ks50' else 309
    backbone = get_model(cfg, classes, 'cuda')
    thresholds = json.loads((run / ('thresholds-' + dataset + '.json')).read_text())['thresholds']['64']
    if name == 'source':
        model = Source(cfg, backbone, classes)
    elif name == 'baseline':
        model = DASP(cfg, backbone, classes)
        def observe(za, zv, redundancy, update):
            ra, rv = redundancy
            model.last = {'r_audio': ra, 'r_video': rv, 'routed': update,
                          'expected_optimizer_steps': int(update),
                          'gate': ('a' if ra > rv else 'v') if update else None}
        model.observe_batch = observe
    elif name == 'pta':
        model = PTA(cfg, backbone, classes)
        original = model.loss_calculation
        def observe_loss(inputs):
            output, loss, update = original(inputs)
            model.last = {'routed': update, 'expected_optimizer_steps': int(update),
                          'loss': float(loss.detach()) if loss is not None else None}
            if update:
                assert torch.isfinite(loss), 'Nonfinite PTA loss'
            return output, loss, update
        model.loss_calculation = observe_loss
    else:
        model = Phase3DASP(cfg, backbone, VARIANTS[name], thresholds)
    return cfg, model.cuda().eval()


def conditions(phase, cfg):
    single = list(data.SINGLES)
    if phase == 'dual_dev':
        return [[k] for k in [*data.DIAGONAL, *single, 'clean']], 'dev'
    if phase == 'dual_confirm':
        return [[k] for k in [*[k for k in data.DUALS if k not in data.DIAGONAL], *single, 'clean']], 'holdout'
    if phase in ('vgg_transfer', 'vgg_confirm'):
        return [[k] for k in data.CONDITIONS], 'dev' if phase == 'vgg_transfer' else 'holdout'
    if phase in ('closure_dev', 'closure_confirm'):
        return [[k] for k in [*single, 'clean']], 'dev' if phase == 'closure_dev' else 'holdout'
    if phase.startswith('closure_stress'):
        groups = [[k for k in single if k.startswith(side)] for side in ('video', 'audio')]
        if phase.endswith('reverse'):
            groups = [list(reversed(group)) for group in groups]
        return groups, 'dev'
    if phase.startswith('continual'):
        sequence = []
        for condition in cfg.CORRUPTION.DOMAIN_SEQUENCE:
            side, method = next(iter(condition.items()))
            key = side + '_' + method
            data.CONDITIONS[key] = dict(condition)
            sequence.append(key)
        if 'reverse' in phase:
            sequence.reverse()
        return [sequence], 'holdout' if 'confirm' in phase else 'dev'
    raise ValueError(phase)


def summarize(rows):
    result = {}
    for group, prefix in [('dual', 'dual_'), ('audio', 'audio_'), ('video', 'video_')]:
        selected = [r for k, r in rows.items() if k.startswith(prefix)]
        result[group + '_mean'] = float(np.mean([r['correct'] / r['n'] for r in selected])) if selected else None
    single = [r for k, r in rows.items() if k.startswith(('audio_', 'video_'))]
    corrupt = [r for k, r in rows.items() if k != 'clean']
    for group, selected in [('single', single), ('corrupt', corrupt)]:
        result[group + '_mean'] = float(np.mean([r['correct']/r['n'] for r in selected])) if selected else None
    result['clean'] = rows['clean']['correct']/rows['clean']['n'] if 'clean' in rows else None
    for segment in ('early', 'late'):
        batches = [b for key, row in rows.items() if key != 'clean' for b in row['batches']
                   if (b['domain_batch'] < 2) == (segment == 'early')]
        result[segment] = sum(b['correct'] for b in batches)/sum(b['n'] for b in batches) if batches else None
    stream_late = [b for key,row in rows.items() if key!='clean' for b in row['batches'] if b['stream_batch']>=8]
    result['stream_late'] = sum(b['correct'] for b in stream_late)/sum(b['n'] for b in stream_late) if stream_late else None
    result.update(seconds=sum(r['seconds'] for r in rows.values()), peak_MiB=max(r['peak_MiB'] for r in rows.values()),
        optimizer_steps=sum(b['optimizer_steps'] for r in rows.values() for b in r['batches']),
        reset_events=sum('plastic_reset' in b for r in rows.values() for b in r['batches']))
    return result


def evaluate(run, dataset, phase, seed, name):
    data.setup();out = run / f'{dataset}-{phase}-{seed}-{name}.json'
    assert not out.exists() and not out.with_suffix('.partial.json').exists()
    cfg, model = make_model(dataset, seed, name, run)
    initial = {n: p.detach().clone() for n, p in model.model.named_parameters() if p.requires_grad}
    steps = [0]
    def record(*_):
        steps[0] += 1
    hook = model.optimizer.register_step_post_hook(record) if model.optimizer is not None else None
    sequences, split = conditions(phase, cfg)
    rows = {}
    for sequence in sequences:
        model.reset();stream_batch = 0
        for n, p in model.model.named_parameters():
            if n in initial:
                assert torch.equal(p, initial[n]), n
        for key in sequence:
            condition = data.CONDITIONS[key]
            loader, ids = data.loader(dataset, condition, 5, split, seed)
            predictions, targets, batches = [], [], []
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start = time.perf_counter()
            for domain_batch, (audio, video, labels) in enumerate(loader):
                before = steps[0]
                with torch.no_grad():
                    logits = model((audio.cuda(), video.cuda()))
                assert logits.shape == (len(labels), 50 if dataset == 'ks50' else 309)
                assert torch.isfinite(logits).all()
                predicted = logits.detach().argmax(1).cpu()
                predictions.extend(predicted.tolist());targets.extend(labels.tolist())
                detail = dict(getattr(model, 'last', {}))
                detail.update(n=len(labels), correct=int(predicted.eq(labels).sum()),
                              stream_batch=stream_batch, domain_batch=domain_batch, optimizer_steps=steps[0]-before)
                assert detail['optimizer_steps'] == detail.get('expected_optimizer_steps', 0), detail
                if 'quadrant' in detail:
                    truth = 'both' if len(condition)==2 else next(iter(condition),'clean')
                    detail['scoring_route_correct'] = detail['quadrant'] == truth
                batches.append(detail);stream_batch += 1
            torch.cuda.synchronize()
            row = {'condition': condition, 'ids': ids, 'labels': targets, 'predictions': predictions,
                   'n': len(ids), 'correct': sum(p==y for p,y in zip(predictions,targets)), 'batches': batches,
                   'seconds': time.perf_counter()-start, 'peak_MiB': torch.cuda.max_memory_allocated()/2**20}
            assert len(predictions) == row['n']
            if key == 'clean' and name != 'pta':
                assert not any(b['optimizer_steps'] for b in batches)
            rows[key] = row
            payload = {'dataset': dataset, 'phase': phase, 'seed': seed, 'variant': name, 'policy': VARIANTS[name],
                       'trainable_params': model.num_trainable_params, 'rows': rows,
                       'method_sha256': data.digest(data.ROOT/'experiments/dasp_phase3.py'),
                       'evaluator_sha256': data.digest(__file__), 'split': split,
                       'threshold_sha256': data.digest(run/('thresholds-'+dataset+'.json'))}
            data.write_json(out.with_suffix('.partial.json'), payload)
            print('RESULT '+json.dumps({'condition': key, 'correct': row['correct'], 'n': row['n'],
                                       'seconds': row['seconds'], 'peak_MiB': row['peak_MiB']}), flush=True)
    payload.update(complete=True, summary=summarize(rows));data.write_json(out,payload)
    out.with_suffix('.partial.json').unlink()
    if hook is not None:hook.remove()
    del model,initial;gc.collect();torch.cuda.empty_cache()
    print('COMPLETE '+json.dumps(payload['summary']),flush=True)
    return payload


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--dataset',default='ks50')
    p.add_argument('--phase',required=True);p.add_argument('--seed',type=int,default=1);p.add_argument('--variant',choices=VARIANTS,required=True)
    a=p.parse_args();evaluate(a.run.resolve(),a.dataset,a.phase,a.seed,a.variant)
