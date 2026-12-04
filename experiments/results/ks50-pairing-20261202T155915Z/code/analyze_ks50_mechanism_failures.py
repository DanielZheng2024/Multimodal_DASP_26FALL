"""Post-hoc scoring only: locate conditional-input gains along fixed streams."""
import json
from pathlib import Path
import sys
import numpy as np


def read(path):return json.loads(path.read_text())


def main(directory):
    run=Path(directory).resolve()
    assert read(run/'status.json')['state']=='complete'
    report={'role':'Post-hoc label-based scoring; never an adaptation signal or reselection rule',
            'segments':{'early':[0,512],'later':[512,1968]},'comparisons':{}}
    for suite,target in [('original',run),('novel',run/'novel')]:
        report['comparisons'][suite]={}
        for reference in ['baseline','plastic_lr4']:
            entries={}
            for seed in [1,2,3]:
                a=read(target/f'holdout-{seed}-{reference}.json')
                b=read(target/f'holdout-{seed}-context_self_lr4.json')
                for key,row in a['rows'].items():
                    if key=='clean':continue
                    other=b['rows'][key]
                    assert row['ids']==other['ids'] and row['labels']==other['labels']
                    source=np.equal(row['predictions'],row['labels']);method=np.equal(other['predictions'],row['labels'])
                    for segment,(lo,hi) in {'all':(0,len(source)),'early':(0,512),'later':(512,len(source))}.items():
                        s=source[lo:hi];m=method[lo:hi]
                        entry=entries.setdefault(key,{}).setdefault(segment,{'seed_gain_pp':[],
                            'source_right_method_wrong_instances':0,'source_wrong_method_right_instances':0})
                        entry['seed_gain_pp'].append(100*float(np.mean(m.astype(float)-s.astype(float))))
                        entry['source_right_method_wrong_instances']+=int(np.sum(s&~m))
                        entry['source_wrong_method_right_instances']+=int(np.sum(~s&m))
            aggregate={}
            for segment in ['all','early','later']:
                aggregate[segment]=float(np.mean([v[segment]['seed_gain_pp'] for v in entries.values()]))
            report['comparisons'][suite][reference]={'condition_segments':entries,'mean_gain_pp':aggregate}
    (run/'stream-diagnosis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({suite:{ref:p['mean_gain_pp'] for ref,p in refs.items()} for suite,refs in report['comparisons'].items()},indent=2))


if __name__=='__main__':main(sys.argv[1])
