"""Audit paired rows and report frozen dual/continual/cross-task comparisons."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def paired(results,dataset,phase,candidate,reference,prefix):
    blocks=[];all_ids=None;seeds=[]
    for seed in (1,2,3):
        left=results.get(f'{dataset}-{phase}-{seed}-{candidate}')
        right=results.get(f'{dataset}-{phase}-{seed}-{reference}')
        if left is None or right is None:continue
        seeds.append(seed)
        for key,row in left['rows'].items():
            if prefix=='single' and not key.startswith(('audio_','video_')):continue
            if prefix=='dual' and not key.startswith('dual_'):continue
            if prefix=='corrupt' and key=='clean':continue
            other=right['rows'][key]
            assert row['ids']==other['ids'] and row['labels']==other['labels']
            diff={i:int(p==y)-int(q==y) for i,p,q,y in zip(row['ids'],row['predictions'],other['predictions'],row['labels'])}
            ids=sorted(diff)
            if all_ids is None:all_ids=ids
            assert ids==all_ids
            blocks.append([diff[i] for i in ids])
    if not blocks:return None
    values=np.mean(blocks,axis=0);rng=np.random.default_rng(20261206)
    draws=np.concatenate([values[rng.integers(0,len(values),(250,len(values)))].mean(1) for _ in range(20)])
    return {'gain_pp':float(values.mean()*100),'ci95_pp':(np.quantile(draws,[.025,.975])*100).tolist(),
            'videos':len(values),'seeds':seeds,'conditions_times_seeds':len(blocks),'resampling':'5000 paired video-ID clusters; conditional on evaluated stream orders'}


def main(directory):
    run=Path(directory);protocol=read(run/'protocol.json');status=read(run/'status.json')
    results={};failures=[]
    for job in status['jobs']:
        if job['state']=='failed':failures.append(job['label'])
        if job['state']!='complete' or not job['label'].startswith(('ks50-','vggsound-')):continue
        value=read(run/(job['label']+'.json'));assert value['complete']
        assert value['method_sha256']==protocol['hashes']['experiments/dasp_phase3.py']
        assert value['evaluator_sha256']==protocol['hashes']['experiments/evaluate_phase3.py']
        expected=set(protocol['splits'][value['dataset']][value['split']])
        for key,row in value['rows'].items():
            assert len(row['ids'])==len(set(row['ids']))==row['n']==len(expected)
            assert set(row['ids'])==expected
            assert len(row['labels'])==len(row['predictions'])==row['n']
            assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
            assert sum(b['n'] for b in row['batches'])==row['n']
            assert sum(b['correct'] for b in row['batches'])==row['correct']
            for batch in row['batches']:
                assert batch['optimizer_steps']==batch.get('expected_optimizer_steps',0)
                if 'calibration' in batch:
                    c=batch['calibration'];assert abs(c['actual_relative_step']/c['target']-1)<=.1
                if 'plastic_reset' in batch:
                    e=batch['plastic_reset'];assert abs(e['after_norm']-e['before_norm']*e['decay'])<=max(1e-7,e['before_norm']*1e-6)
                    assert e['optimizer_moments_cleared']
        results[job['label']]=value
    for value in results.values():
        ref=results[f'{value["dataset"]}-{value["phase"]}-{value["seed"]}-plastic_lr4']
        for key,row in value['rows'].items():
            other=ref['rows'][key]
            assert row['ids']==other['ids'] and row['labels']==other['labels']
            if key=='clean' and value['variant']!='pta':assert row['predictions']==other['predictions']
    selections={stage:read(run/(stage+'-selection.json')) for stage in ('dual','continual','closure','transfer')}
    comparisons={}
    candidate=selections['dual']['selected']
    if candidate:
        comparisons['ks50_dual']={ref:{group:paired(results,'ks50','dual_confirm',candidate,ref,group)
            for group in ('dual','single')} for ref in ('baseline','plastic_lr4','pta')}
    candidate=selections['closure']['selected']
    if candidate:
        comparisons['ks50_closure']={ref:paired(results,'ks50','closure_confirm',candidate,ref,'single') for ref in ('baseline','plastic_lr4')}
    candidate=selections['transfer']['variant']
    comparisons['vgg_transfer']={ref:{group:paired(results,'vggsound','vgg_confirm',candidate,ref,group)
        for group in ('dual','single')} for ref in ('baseline','plastic_lr4','pta')}
    validation=read(run/'routing-validation-ks50.json');routing={}
    for row in validation['rows'].values():
        key=f'severity{row["severity"]}-batch{row["batch_size"]}'
        values=routing.setdefault(key,{'correct':0,'total':0,'clean_false_positive':0,'clean_batches':0,'confusion':{}})
        for b in row['batches']:
            truth=row['truth'];prediction=b['predicted']
            values['total']+=1;values['correct']+=int(truth==prediction)
            pair=truth+'->'+prediction;values['confusion'][pair]=values['confusion'].get(pair,0)+1
            if truth=='clean':values['clean_batches']+=1;values['clean_false_positive']+=int(prediction!='clean')
    reset_diagnostics={}
    for label,value in results.items():
        if value['variant'] not in ('shift_reset_lr4','periodic_reset_lr4'):continue
        events=near=0;detected_domains=set()
        for domain,(key,row) in enumerate(value['rows'].items()):
            for b in row['batches']:
                if 'plastic_reset' in b:
                    events+=1
                    if domain>0 and b['domain_batch']<2:near+=1;detected_domains.add(key)
        reset_diagnostics[label]={'events':events,'within_first_two_batches_after_shift':near,
                                  'domains_detected':len(detected_domains),'boundaries':len(value['rows'])-1}
    counts=Counter(v['dataset']+'/'+v['phase'] for v in results.values())
    summary={'complete':True,'audited_jobs':len(results),'jobs_by_dataset_phase':dict(counts),'failed_jobs':failures,
        'conditions':sum(len(v['rows']) for v in results.values()),
        'scored_instances':sum(r['n'] for v in results.values() for r in v['rows'].values()),
        'selections':selections,'comparisons':comparisons,'routing_validation':routing,'reset_diagnostics':reset_diagnostics,
        'results':{label:value['summary'] for label,value in results.items()}}
    write(run/'summary.json',summary)
    with (run/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['dataset','phase','seed','variant','condition','n','correct','accuracy','seconds','peak_MiB','steps','resets'])
        for value in results.values():
            for key,row in value['rows'].items():
                writer.writerow([value['dataset'],value['phase'],value['seed'],value['variant'],key,row['n'],row['correct'],row['correct']/row['n'],row['seconds'],row['peak_MiB'],sum(b['optimizer_steps'] for b in row['batches']),sum('plastic_reset' in b for b in row['batches'])])
    lines=['# 第三轮：双损、continual 与跨任务验证','',f'Run ID：`{run.name}`。审计{len(results)}项评测、{summary["conditions"]}条件、{summary["scored_instances"]:,}条计分实例。','',
           '冻结矩阵和门槛见`code/PHASE3_PLAN.md`。开发与确认分开报告；当前batch先预测、后更新，检测软重置在当前正常更新后执行。','',
           '## 阈值独立强度验证','','| 设置 | 路由正确批/总批 | 干净误触发/干净批 |','| --- | ---: | ---: |']
    for key,row in routing.items():lines.append(f'| {key} | {row["correct"]}/{row["total"]} | {row["clean_false_positive"]}/{row["clean_batches"]} |')
    for dataset,phase in dict.fromkeys((v['dataset'],v['phase']) for v in results.values()):
        lines+=['',f'## {dataset} / {phase}','','| 种子 | 方案 | 双损 % | 单损 % | 全部受损 % | 干净 % | 步数 | 重置事件 | 秒 |','| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for value in results.values():
            if (value['dataset'],value['phase'])!=(dataset,phase):continue
            s=value['summary'];numbers=[f'{s[k]*100:.3f}' if s[k] is not None else '—' for k in ('dual_mean','single_mean','corrupt_mean','clean')]
            lines.append('| '+' | '.join([str(value['seed']),value['variant'],*numbers,str(s['optimizer_steps']),str(s['reset_events']),f'{s["seconds"]:.1f}'])+' |')
    lines+=['','## 固定选型','',f'双损：{selections["dual"]["selected"] or "无候选过线"}；continual：{selections["continual"]["selected"] or "未过线"}；单模态收官：{selections["closure"]["selected"] or "未过线"}。',
        '',f'VGGSound固定迁移：{selections["transfer"]["variant"]}。每类4个开发和4个互斥确认视频；两组均为本轮pilot。',
        '','## 配对确认','','```json',json.dumps(comparisons,indent=2,ensure_ascii=False),'```','',
        '区间按视频ID聚类重采样5,000次，合并已运行的条件与种子，条件于这些流顺序。KS50确认是既有视频留出的重复确认；六组非对角组合此前只做过Source诊断。',
        '',f'失败任务：{failures}。完整路由混淆、域切换事件、逐条预测和逐批更新记录保存在JSON中。']
    (run/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('audited_jobs','conditions','scored_instances','failed_jobs')}))


if __name__=='__main__':main(sys.argv[1])
