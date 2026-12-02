"""Run the archived Source/DASP baseline protocol without server-specific paths."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = [{'video':'gaussian_noise'}, {'audio':'gaussian_noise'},
              {'video':'glass_blur'}, {'audio':'traffic'}, {'video':'fog'}, {'audio':'rain'}]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['ks50', 'vggsound'], default=['ks50', 'vggsound'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Print commands without loading data or running CUDA')
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('Do not repeat datasets')
    run = (args.output or ROOT/'logs'/('baseline-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))).resolve()
    settings = ['SETTING','reset_each_shift','TEST.BATCH_SIZE','64','TEST.NUM_WORKERS','4',
                'CORRUPTION.NUM_EX','-1','RNG_SEED','1','PRINT_EVERY','25','SAVE_DIR',str(run/'details')]
    jobs = []
    for dataset in args.datasets:
        for method in ['source', 'dasp']:
            for scope in ['clean', 'single5']:
                name = f'{dataset}_{method}_{scope}'
                command = [sys.executable,'-u',str(ROOT/'experiments/baseline/record_run.py'),str(run/(name+'.json')),
                           '--cfg',f'cfgs/{dataset}_c/dasp.yaml','MODEL.ADAPTATION',method,
                           'CORRUPTION.DOMAIN_SEQUENCE','[{}]' if scope=='clean' else repr(CONDITIONS),
                           'CORRUPTION.SEVERITY','[0]' if scope=='clean' else '[5]',*settings]
                jobs.append({'name':name,'dataset':dataset,'method':method,'scope':scope,'argv':command})
    if args.dry_run:
        print(json.dumps({'cwd':str(ROOT),'output':str(run),'jobs':jobs}, indent=2))
        return
    if run.exists():
        parser.error(f'Refusing to overwrite existing output directory: {run}')
    run.mkdir(parents=True)
    write(run/'commands.json', jobs)
    paths = ['.source-commit','conf.py','test_time.py','utils/eval_utils.py','methods/base.py','methods/source.py',
             'methods/dasp.py','models/model.py','models/cav_mae.py','datasets/AudiosetDataset.py',
             'datasets/corruption_datasets.py','datasets/data_loading.py','preprocess/make_corruptions_audio.py',
             'experiments/baseline/run.py','experiments/baseline/record_run.py','experiments/baseline/audio_overlay.py']
    for dataset in args.datasets:
        folder = 'ks50' if dataset=='ks50' else 'vggsound'
        paths += [f'cfgs/{folder}_c/dasp.yaml', f'datasets/{folder}_list/test_list.json',
                  f'datasets/{folder}_list/class_labels_indices.csv']
    paths += [f'ckpt/cav-mae-ft-{ "ks50" if d=="ks50" else "vgg" }.pth' for d in args.datasets]
    paths += [p.relative_to(ROOT).as_posix() for p in (ROOT/'preprocess/noisy_audios').glob('*.wav')]
    state = {'state':'running','completed':[],'total_jobs':len(jobs)}
    try:
        before = {name:digest(ROOT/name) for name in paths}
        write(run/'provenance.json', {'upstream_base':(ROOT/'.source-commit').read_text().strip(),
              'code_inputs_and_checkpoints_sha256':before,'conditions':CONDITIONS,
              'historical_run':'baseline-B-20261201T142133Z',
              'runner_note':'Portable orchestration; official in-memory overlay replaces historical prep/run_dual.py. No algorithm changes.'})
        with (run/'environment.txt').open('w', encoding='utf-8') as log:
            for command in [[sys.executable,'-VV'],[sys.executable,'-m','pip','list','--format=freeze'],
                            ['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv']]:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        env = {**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
               'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'}
        for job in jobs:
            state['current'] = job['name'];write(run/'status.json', state)
            started = time.perf_counter()
            with (run/(job['name']+'.log')).open('w', encoding='utf-8') as log:
                result = subprocess.run(job['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{job['name']} exited {result.returncode}; see its log")
            records = json.loads((run/(job['name']+'.json')).read_text())['rows']
            assert len(records)==(1 if job['scope']=='clean' else 6)
            state['completed'].append({'name':job['name'],'wall_seconds':time.perf_counter()-started})
        assert all(digest(ROOT/name)==sha for name,sha in before.items()), 'An input changed during evaluation'
        rows = []
        for job in jobs:
            data = json.loads((run/(job['name']+'.json')).read_text())
            rows += [{'dataset':job['dataset'],'method':job['method'],'scope':job['scope'],**r} for r in data['rows']]
        assert len(rows)==14*len(args.datasets)
        write(run/'results.json',rows)
        with (run/'results.csv').open('w',encoding='utf-8',newline='') as stream:
            fields=['dataset','method','scope','modality','corruption','severity','samples','correct',
                    'accuracy_percent','elapsed_seconds','peak_allocated_MiB']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in rows:
                record=dict(row);condition=record.pop('corruption')
                record['modality']=next(iter(condition),'clean');record['corruption']=next(iter(condition.values()),'clean')
                writer.writerow(record)
        state.update(state='complete',results=len(rows),inputs_reverified=True)
        write(run/'status.json',state)
        print(f'BASELINE_COMPLETE {run}')
    except BaseException:
        state.update(state='failed',error=traceback.format_exc());write(run/'status.json',state)
        raise


if __name__=='__main__':
    main()
