"""Observe existing decoder outputs; perform all reranking after evaluation on CPU."""
import json
from pathlib import Path
import sys

import torch

import ks50_next as trial
from dasp_next import candidate_mask


def main(directory):
    trial.setup()
    run = Path(directory).resolve()
    capture_dir = run / 'reranking-capture'
    capture_dir.mkdir()
    records = []
    original_factory = trial.make_model

    def make_observed_model(seed, variant):
        cfg, model = original_factory(seed, variant)
        decoder = model.model.module.forward_decoder
        latest = {}

        def observe_decoder(tokens):
            output = decoder(tokens)
            source = model._source_cache
            side = model.last_gate
            if source is not None and side in ('a', 'v'):
                if tokens is source[2 if side == 'a' else 1]:
                    latest['teacher'] = output.detach().cpu()
            return output

        def observe_forward(module, inputs, output):
            record = {'joint': output.detach().cpu(), 'gate': module.last_gate}
            if module.last_gate is not None:
                record['teacher'] = latest.pop('teacher')
            records.append(record)

        model.model.module.forward_decoder = observe_decoder
        model.register_forward_hook(observe_forward)
        return cfg, model

    trial.make_model = make_observed_model
    measured = trial.evaluate('dev', 1, 'plastic_lr4', capture_dir)
    reference = json.loads((run / 'dev-1-plastic_lr4.json').read_text())
    differences = {}
    for key, row in measured['rows'].items():
        other = reference['rows'][key]
        assert row['ids'] == other['ids'] and row['labels'] == other['labels']
        differences[key] = sum(p != q for p, q in zip(row['predictions'], other['predictions']))
    trial.evaluation.write_json(run / 'reranking-capture-parity.json', differences)
    assert not any(differences.values()), differences

    generator = torch.Generator(device='cpu').manual_seed(20261206)
    rows = {}
    index = 0
    trace = {}
    for key, row in measured['rows'].items():
        selected = records[index:index + len(row['batches'])]
        index += len(row['batches'])
        if key == 'clean':
            continue
        joint = torch.cat([item['joint'] for item in selected]).float()
        teacher = torch.cat([item['teacher'] for item in selected]).float()
        target = torch.tensor(row['labels'])
        prediction = joint.argmax(1)
        assert prediction.tolist() == row['predictions']
        right = prediction.eq(target)
        probabilities = teacher.softmax(1)
        counts = {}
        for mode in ('top5', 'nucleus', 'random'):
            mask = candidate_mask(probabilities, mode, generator)
            modified = joint.masked_fill(~mask, -torch.inf).argmax(1).eq(target)
            counts[mode] = {
                'correct': int(modified.sum()), 'rescued': int((modified & ~right).sum()),
                'damaged': int((~modified & right).sum()),
                'covered': int(mask.gather(1, target[:, None]).sum()),
                'candidate_sum': int(mask.sum())}
        rows[key] = {'n': row['n'], 'ids': row['ids'], 'original_correct': int(right.sum()),
                     'original_predictions': prediction.tolist(), 'reranking': counts}
        trace[key] = {'joint_logits': joint.tolist(), 'teacher_logits': teacher.tolist(),
                      'labels': row['labels'], 'ids': row['ids']}
        print('RERANK ' + json.dumps({'condition': key, 'original': int(right.sum()), 'methods': counts}), flush=True)
    assert index == len(records)
    trial.evaluation.write_json(run / 'candidate-reranking-logits.json', trace)
    trial.evaluation.write_json(run / 'candidate-reranking-corrected.json', {
        'complete': True, 'label_usage': 'Scoring only', 'method': 'plastic_lr4', 'rows': rows,
        'capture': 'Existing source-teacher decoder and pre-update joint outputs; no added GPU forward',
        'mask_device': 'CPU', 'random_seed': 20261206,
        'script_sha256': trial.evaluation.digest(__file__)})


if __name__ == '__main__':
    main(sys.argv[1])
