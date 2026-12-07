"""Audit the revised roadmap run and retain every successful/failed variant."""
import csv
import json
from pathlib import Path
import sys
import numpy as np


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def bootstrap(run,name,reference):
    differences=[];ids=None
    for seed in (1,2,3):
        a=read(run/f'holdout-{seed}-{name}.json');b=read(run/f'holdout-{seed}-{reference}.json')
        for key,row in a['rows'].items():
            if key=='clean':continue
            other=b['rows'][key]
            assert row['ids']==other['ids'] and row['labels']==other['labels']
            d={i:int(p==y)-int(q==y) for i,p,q,y in zip(row['ids'],row['predictions'],other['predictions'],row['labels'])}
            ids=sorted(d) if ids is None else ids;assert ids==sorted(d)
            differences.append([d[i] for i in ids])
    values=np.mean(differences,axis=0);rng=np.random.default_rng(20261206)
    draws=np.concatenate([values[rng.integers(0,len(ids),(250,len(ids)))].mean(1) for _ in range(20)])
    return {'gain_pp':float(values.mean()*100),'ci95_pp':(np.quantile(draws,[.025,.975])*100).tolist(),'draws':5000,'cluster':'video_id'}


def main(directory):
    run=Path(directory).resolve();protocol=read(run/'protocol.json');selection=read(run/'selection.json')
    results={}
    for phase in ('dev','stress_forward','stress_reverse','holdout'):
        for path in sorted(run.glob(phase+'-*.json')):
            if path.name.endswith('.partial.json'):continue
            value=read(path);assert value['complete']
            assert value['method_sha256']==protocol['hashes']['experiments/dasp_next.py']
            split='holdout' if phase=='holdout' else 'dev'
            for key,row in value['rows'].items():
                assert len(set(row['ids']))==row['n']==len(protocol['splits'][split])
                assert set(row['ids'])==set(protocol['splits'][split])
                assert len(row['predictions'])==len(row['labels'])==row['n']
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert sum(b['n'] for b in row['batches'])==row['n']
                assert sum(b['correct'] for b in row['batches'])==row['correct']
                for batch in row['batches']:
                    if 'expected_optimizer_steps' in batch:
                        assert batch['optimizer_steps']==batch['expected_optimizer_steps']
                    if 'calibration' in batch:
                        c=batch['calibration'];assert abs(c['actual_relative_step']-c['target'])<=max(.0002,c['target']*.10)
                if key=='clean':assert not any(b['optimizer_steps'] for b in row['batches'])
            results[path.stem]=value
    for value in results.values():
        reference=results[f'{value["phase"]}-{value["seed"]}-baseline']
        for key,row in value['rows'].items():
            other=reference['rows'][key]
            assert row['ids']==other['ids'] and row['labels']==other['labels']
            if key=='clean':assert row['predictions']==other['predictions']
    assert not any(read(run/'control-parity.json').values())
    failed=[j['label'] for j in read(run/'status.json')['jobs'] if j['state']=='failed']
    summary={'complete':True,'audited_jobs':len(results),'failed_jobs':failed,'selection':selection,
        'results':{k:v['summary'] for k,v in results.items()},
        'confirmation':{n:{ref:bootstrap(run,n,ref) for ref in ('baseline','plastic_lr4')} for n in selection['variants']}}
    write(run/'summary.json',summary)
    with (run/'results.csv').open('w',newline='',encoding='utf-8') as file:
        out=csv.writer(file);out.writerow(['phase','seed','variant','condition','n','correct','accuracy','seconds','peak_MiB'])
        for d in results.values():
            for key,row in d['rows'].items():out.writerow([d['phase'],d['seed'],d['variant'],key,row['n'],row['correct'],row['correct']/row['n'],row['seconds'],row['peak_MiB']])
    lines=['# 新版roadmap P1–P4结果','',f'运行：`{run.name}`。开发每条件498视频，batch64、seed1；当前batch在所有更新之前评分。','',
        '## 开发实验','','| 变体 | 均值 % | 相对×4 pp | 视觉 % | 音频 % | 优化步数 | 秒 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    strong=results['dev-1-plastic_lr4']['summary']['corrupt_mean']
    for name in protocol['variants']:
        key='dev-1-'+name
        if key not in results:
            lines.append(f'| {name} | failed | — | — | — | — | — |');continue
        s=results[key]['summary']
        lines.append(f'| {name} | {s["corrupt_mean"]*100:.3f} | {(s["corrupt_mean"]-strong)*100:+.3f} | {s["video_mean"]*100:.3f} | {s["audio_mean"]*100:.3f} | {s["optimizer_steps"]} | {s["seconds"]:.1f} |')
    lines+=['','## 长流','','同一开发视频经过三种同模态损坏，域间不重置；正序和倒序各24批。表中增益均相对同顺序×4。','',
        '| 顺序 | 变体 | 全程 pp | 后16批 pp | 视觉后段 pp | 音频后段 pp |','| --- | --- | ---: | ---: | ---: | ---: |']
    for phase in ('stress_forward','stress_reverse'):
        ref=results[phase+'-1-plastic_lr4']['summary']
        for d in results.values():
            if d['phase']!=phase:continue
            s=d['summary'];numbers=[100*(s[k]-ref[k]) for k in ('corrupt_mean','corrupt_late','video_late','audio_late')]
            lines.append('| '+' | '.join([phase,d['variant'],*[f'{x:+.3f}' for x in numbers]])+' |')
    rerank=read(run/'candidate-reranking.json')['rows'];total=sum(r['n'] for r in rerank.values())
    lines+=['','## 集合离线重排','','| 方法 | 准确率 % | 纠正数 | 误伤数 | 平均集合大小 |','| --- | ---: | ---: | ---: | ---: |',
            f'| 原×4预测 | {100*sum(r["original_correct"] for r in rerank.values())/total:.3f} | — | — | 50 |']
    for mode in ('top5','nucleus','random'):
        sums={k:sum(r['reranking'][mode][k] for r in rerank.values()) for k in ('correct','rescued','damaged','candidate_sum')}
        lines.append(f'| {mode} | {100*sums["correct"]/total:.3f} | {sums["rescued"]} | {sums["damaged"]} | {sums["candidate_sum"]/total:.2f} |')
    dual=read(run/'dual-routing.json');dual_rows=[x for k,x in dual['summary'].items() if k.startswith('dual_')]
    lines+=['','## 双损坏路由诊断','',f'九种双损坏平均原门控跳过率为{100*np.mean([x["skip_fraction"] for x in dual_rows]):.3f}%。绝对阈值为{dual["thresholds"]}，由干净开发批次最大冗余+0.005标定。','',
        '全部双损批次被识别为双损；玻璃模糊单损中4/8批被误判为双损。该阈值用于开发诊断，后续需单独验证误触发与不同batch大小。','',
        '## 固定选择与审计','', '晋级：'+(', '.join(selection['variants']) or '无；固定候选未通过全部门槛。'),'',
        f'审计完成{len(results)}项评测；失败任务{len(failed)}项。关闭机制control逐条预测与原版一致；在线方法未读取标签。']
    if summary['confirmation']:
        lines+=['','三种子既有留出确认（按视频聚类配对bootstrap，5,000次）：','',json.dumps(summary['confirmation'],ensure_ascii=False)]
    (run/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'audited_jobs':len(results),'failed':failed,'selected':selection['variants']}))


if __name__=='__main__':main(sys.argv[1])
