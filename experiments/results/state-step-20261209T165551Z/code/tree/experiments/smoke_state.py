"""Real-input state transitions and deterministic parity with archived P5 methods."""
import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import phase3_data as data
from evaluate_state import make_model


def cleanup(model):
    del model
    gc.collect();torch.cuda.empty_cache()


def main(run, dataset):
    data.setup()
    keys = ['clean', 'audio_gaussian_noise', 'video_glass_blur', 'dual_gaussian_noise_gaussian_noise']
    inputs = {}
    for key in keys:
        loader, _ = data.loader(dataset, data.CONDITIONS[key])
        inputs[key] = []
        for audio, video, _ in loader:
            inputs[key].append((audio, video))
            if len(inputs[key]) == 2:
                break
    names = ['size_plus', 'state_plus'] if dataset == 'ks50' else ['size_plus', 'state_no_ln', 'fixed_a4', 'state_plus']
    records = {}
    for name in names:
        _, model = make_model(dataset, 1, name, run)
        initial = {n: p.detach().clone() for n, p in model.model.named_parameters() if p.requires_grad}
        initial_lrs = {g['name']: g['lr'] for g in model.optimizer.param_groups}
        records[name] = {}
        for key in keys:
            model.reset();events = []
            for tensors in inputs[key]:
                x = tuple(t.cuda() for t in tensors)
                with torch.enable_grad(), torch.amp.autocast('cuda'):
                    before, loss, _ = model.loss_calculation(x)
                    expected = before.detach().clone();del before, loss
                with torch.no_grad():
                    out = model(x)
                assert torch.equal(out, expected), (dataset, name, key, 'prequential')
                detail = dict(model.last)
                assert detail['optimizer_steps'] == detail['expected_optimizer_steps']
                if key == 'clean': assert detail['optimizer_steps'] == 0
                rates = model.policy['both_plastic_lrs'] if detail['quadrant'] == 'both' and 'both_plastic_lrs' in model.policy else model.policy['plastic_lrs']
                assert detail['external_lrs'] == {s: float(model.cfg.OPTIM.LR)*r for s, r in rates.items()}
                if detail['gate'] == 'both':
                    assert detail['kl'] == 0
                    for n, p in model.model.named_parameters():
                        if n.startswith('internal_adapter'):
                            assert torch.equal(p, initial[n]), n
                for c in detail.get('calibration_by_side', {}).values():
                    assert abs(c['actual_relative_step']/c['target']-1) <= .10
                for n in model.ln_names:
                    assert torch.equal(model.source_ln[n.removeprefix('module.')], initial[n])
                events.append(detail)
            records[name][key] = events
        model.reset()
        assert not model.optimizer.state and not model.calibrations
        assert {g['name']: g['lr'] for g in model.optimizer.param_groups} == initial_lrs
        for n, p in model.model.named_parameters():
            if n in initial: assert torch.equal(p, initial[n])
        del model, initial, x, out, expected
        gc.collect();torch.cuda.empty_cache()
        print('SMOKE ' + dataset + ' ' + name + ' passed', flush=True)

    # A real continuous state sequence verifies restoration without resetting Adam/LN.
    _, model = make_model(dataset, 1, 'state_plus', run)
    sequence = ['dual_gaussian_noise_gaussian_noise', 'audio_gaussian_noise',
                'dual_gaussian_noise_gaussian_noise', 'video_glass_blur', 'clean']
    transitions, ln_lrs = [], None
    for index, key in enumerate(sequence):
        before_states = len(model.optimizer.state)
        with torch.no_grad():
            model(tuple(t.cuda() for t in inputs[key][0]))
        assert len(model.optimizer.state) >= before_states
        current_ln = {g['name']: g['lr'] for g in model.optimizer.param_groups if g['name'].startswith('ln_')}
        if ln_lrs is None: ln_lrs = current_ln
        else: assert current_ln == ln_lrs
        assert set(model.calibrations) == {'a', 'v'}
        detail = dict(model.last)
        branch = 'both' if key.startswith('dual_') else 'default'
        assert detail['state_lr_branch'] == branch
        transitions.append(detail)
    del model;gc.collect();torch.cuda.empty_cache()

    # Compatibility checks use deterministic kernels only, as in P5.
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.deterministic = True
    import evaluate_plus as old
    if dataset == 'vggsound':
        import evaluate_plus_size
        evaluate_plus_size.install(run)
        legacy_name = 'size_plus'
    else:
        old.install(dataset);legacy_name = 'plus'
    parity, parameters = {}, {}
    _, model = old.evaluator.make_model(dataset, 1, legacy_name, run)
    for key in keys:
        model.reset()
        for index, tensors in enumerate(inputs[key]):
            with torch.no_grad():
                parity[(key, index)] = model(tuple(t.cuda() for t in tensors)).detach().cpu()
        parameters[key] = {n: p.detach().cpu().clone() for n, p in model.model.named_parameters() if p.requires_grad}
    del model;gc.collect();torch.cuda.empty_cache()
    for name in ('size_plus', 'state_plus'):
        _, model = make_model(dataset, 1, name, run)
        for key in keys:
            if dataset == 'vggsound' and name == 'state_plus' and key.startswith('dual_'):
                continue
            model.reset()
            for index, tensors in enumerate(inputs[key]):
                with torch.no_grad():
                    output = model(tuple(t.cuda() for t in tensors)).detach().cpu()
                assert torch.equal(output, parity[(key, index)]), (name, key, index, 'logits')
            for n, p in model.model.named_parameters():
                if p.requires_grad:
                    assert torch.equal(p.detach().cpu(), parameters[key][n]), (name, key, n)
        del model;gc.collect();torch.cuda.empty_cache()
    data.write_json(run / f'smoke-{dataset}.json', {'complete': True, 'records': records,
        'transitions': transitions, 'legacy_logits_and_parameter_parity': True,
        'deterministic_parity_only': True, 'method_sha256': data.digest(data.ROOT / 'experiments/dasp_state.py')})


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('run', type=Path);p.add_argument('--dataset', required=True)
    a = p.parse_args();main(a.run.resolve(), a.dataset)
