"""Real-batch tests for P5 gradients, calibration, prediction timing and reset."""
import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import phase3_data as data
import evaluate_plus as wrapper
from dasp_plus import NAMES, PlusDASP, entropy_and_marginal, route_from_redundancy


def contracts():
    t = {'audio': .4, 'video': .4}
    assert route_from_redundancy(.5, .5, t, .05) == ('both', 'both')
    assert route_from_redundancy(.41, .39, t, .05) == ('audio', 'a')
    assert route_from_redundancy(.39, .41, t, .05) == ('video', 'v')
    assert route_from_redundancy(.2, .3, t, .05) == ('clean', 'v')
    assert route_from_redundancy(.3, .2, t, .05) == ('clean', 'a')
    assert route_from_redundancy(.2, .21, t, .05) == ('clean', None)
    assert route_from_redundancy(.2, .3, t, .05, False) == ('clean', None)
    logits = torch.tensor([[5., 0., -1.], [.1, .2, .3], [0., 4., -2.]], requires_grad=True)
    _, uniform, _ = entropy_and_marginal(logits, 3)
    ent, corrected, weights = entropy_and_marginal(logits, 3, True, True)
    _, legacy, _ = entropy_and_marginal(logits, 3, True, False)
    assert torch.equal(uniform, corrected) and not torch.allclose(uniform, legacy)
    assert not weights.requires_grad
    grad1 = torch.autograd.grad((uniform * uniform.log()).sum(), logits, retain_graph=True)[0]
    grad2 = torch.autograd.grad((corrected * corrected.log()).sum(), logits, retain_graph=True)[0]
    assert torch.equal(grad1, grad2) and torch.isfinite(ent)


def main(run, dataset):
    contracts()
    data.setup()
    wrapper.install(dataset)
    keys = ['clean', 'audio_gaussian_noise', 'video_glass_blur', 'dual_gaussian_noise_gaussian_noise']
    inputs = {}
    for key in keys:
        loader, _ = data.loader(dataset, data.CONDITIONS[key])
        batches = []
        for audio, video, _ in loader:
            batches.append((audio, video))
            if len(batches) == 2:
                break
        inputs[key] = batches
    records = {}
    for name in NAMES:
        _, model = wrapper.evaluator.make_model(dataset, 1, name, run)
        initial = {n: p.detach().clone() for n, p in model.model.named_parameters() if p.requires_grad}
        initial_lrs = [g['lr'] for g in model.optimizer.param_groups]
        records[name] = {}
        for key in keys:
            model.reset()
            events = []
            for tensors in inputs[key]:
                x = tuple(t.cuda() for t in tensors)
                with torch.enable_grad(), torch.amp.autocast('cuda'):
                    before, loss, _ = model.loss_calculation(x)
                    expected = before.detach().clone()
                    del before, loss
                with torch.no_grad():
                    out = model(x)
                assert torch.equal(out, expected), (dataset, name, key, 'prequential')
                detail = dict(model.last)
                assert detail['optimizer_steps'] == detail['expected_optimizer_steps']
                if key == 'clean':
                    assert detail['optimizer_steps'] == 0
                if detail['gate'] == 'both':
                    assert detail['kl'] == 0
                    for n, p in model.model.named_parameters():
                        if n.startswith('internal_adapter'):
                            assert torch.equal(p, initial[n]), n
                    for side in ('a', 'v'):
                        assert not torch.equal(getattr(model.model, 'external_adapter_' + side).weight,
                                               initial['external_adapter_' + side + '.weight'])
                for side, c in detail.get('calibration_by_side', {}).items():
                    assert abs(c['actual_relative_step'] / c['target'] - 1) <= .10
                if model.source_ln:
                    # Routing source uses immutable LN even after the live tails update.
                    cached_source = tuple(t.detach().clone() for t in model._source_cache[1:])
                    with torch.no_grad(), torch.amp.autocast('cuda'):
                        source_after = model.source_forward(x)
                        for a, b in zip(source_after[1:], cached_source):
                            assert torch.equal(a, b)
                    for n in model.ln_names:
                        assert torch.equal(model.source_ln[n.removeprefix('module.')], initial[n])
                events.append(detail)
            records[name][key] = events
            if model.source_ln and key.startswith('dual_'):
                assert set(model.calibrations) == {'a', 'v'}
                for side in ('a', 'v'):
                    assert any(not torch.equal(p, initial[n]) for n, p in model.model.named_parameters()
                               if n in model.ln_names and n.startswith('module.blocks_' + side + '.'))
            model.reset()
            assert not model.optimizer.state and not model.calibrations
            assert [g['lr'] for g in model.optimizer.param_groups] == initial_lrs
            for n, p in model.model.named_parameters():
                if n in initial:
                    assert torch.equal(p, initial[n]), n
        print('SMOKE ' + dataset + ' ' + name + ' passed', flush=True)
        del model, initial, out, expected
        gc.collect()
        torch.cuda.empty_cache()
    # Disabling the new routing/LN/weight options must reproduce the previous dual implementation.
    # The historical CUDA backward is not bitwise deterministic; use deterministic kernels
    # for this compatibility check only. The formal matrix retains the original numerics.
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    parity = {}
    for name in ('dual_lr4', 'fallback_lr4'):
        _, model = wrapper.evaluator.make_model(dataset, 1, name, run)
        if name == 'fallback_lr4':
            model.policy['fallback'] = False
        for key in keys:
            model.reset()
            for index, tensors in enumerate(inputs[key]):
                with torch.no_grad():
                    out = model(tuple(t.cuda() for t in tensors)).detach().cpu()
                item = (key, index)
                if name == 'dual_lr4':
                    parity[item] = out
                else:
                    assert torch.equal(out, parity[item]), (dataset, key, index, 'disabled parity')
        del model, out
        gc.collect()
        torch.cuda.empty_cache()
    data.write_json(run / ('smoke-' + dataset + '.json'), {'complete': True, 'records': records,
                    'disabled_dual_bitwise_parity': True,
                    'parity_check_deterministic_kernels': True,
                    'method_sha256': data.digest(data.ROOT / 'experiments/dasp_plus.py')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--dataset', required=True)
    a = p.parse_args()
    main(a.run, a.dataset)
