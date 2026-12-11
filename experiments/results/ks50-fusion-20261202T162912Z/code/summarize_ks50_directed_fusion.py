"""Audit directional fusion, cached controls, and bounded confirmation results."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import sys
from summarize_ks50_mechanisms import read,digest,paired,CONDITIONS

NAMES={'baseline':'原版 DASP','control':'关闭掩码的记录对照','plastic_lr4':'原版可塑学习率×4',
       'source_plain':'原网络，不适应','source_directed':'单向保护，不适应',
       'directed_lr1':'单向保护，原学习率','directed_lr4':'单向保护，×4',
       'soft_directed_lr4':'软单向保护，×4','bidirectional_lr4':'切断双向融合，×4'}


def main(directory):
    run=Path(directory).resolve();root=Path(__file__).resolve().parents[1]
    status,protocol,selection=[read(run/n) for n in ['status.json','protocol.json','selection.json']]
    assert status['state']=='complete' and status['hashes_reverified']
    assert read(run/'smoke.json')['complete']
    assert not any(read(run/'control-parity.json').values())
    hashes={**protocol['hashes'],**read(run/'supporting-source-hashes.json')['hashes']}
    for name,sha in hashes.items():assert digest(root/name)==sha,name
    data_status=read(run/'novel-data/data-status.json');data=read(run/'novel-data/data-manifest.json')
    assert digest(run/'novel-data/data-manifest.json')==data_status['manifest_sha256']
    for name,sha in data['input_hashes'].items():assert digest(root/name)==sha,name
    for row in data['files']:
        assert (root/row['path']).stat().st_size==row['bytes'] and digest(root/row['path'])==row['sha256']
    reused=[]
    if (run/'reference-provenance.json').exists():
        provenance=read(run/'reference-provenance.json')
        for item in provenance['files']:
            assert digest(run/item['destination'])==digest(Path(item['source']))==item['sha256']
            reused.append(run/item['destination'])
    files=[]
    for target in [run,run/'novel']:
        files.extend(f for f in target.glob('*.json') if re.match(r'^(dev|holdout)-[0-9]+-',f.name))
    assert len(files)==len(status['jobs'])
    assert all(j['state']=='complete' and j['exit_code']==0 for j in status['jobs'])
    rows=[];orders={};labels={};steps={}
    for f in files+reused:
        p=read(f);assert p['complete'] and p['method_sha256']==hashes['experiments/ks50_mechanisms.py']
        cached=f in reused
        if not cached:assert p['intervention_sha256']==hashes['experiments/ks50_directed_fusion.py']
        expected=protocol['splits'][p['phase']]
        for key,r in p['rows'].items():
            assert len(r['ids'])==len(set(r['ids']))==len(expected)==r['n']==len(r['labels'])==len(r['predictions'])
            assert set(r['ids'])==set(expected)
            assert r['correct']==sum(a==b for a,b in zip(r['labels'],r['predictions']))
            assert all(isinstance(q,int) and 0<=q<50 for q in r['predictions'])
            assert orders.setdefault((p['phase'],p['seed'],key),r['ids'])==r['ids']
            for i,y in zip(r['ids'],r['labels']):assert labels.setdefault(i,y)==y
            if r['batches']:
                assert sum(b['n'] for b in r['batches'])==r['n']
                if key=='clean' or p['policy'].get('no_update'):
                    assert all(not b['updated'] and not b['optimizer_stepped'] for b in r['batches'])
                k='/'.join([p['suite'],p['phase'],p['variant']]);s=steps.setdefault(k,{'eligible':0,'stepped':0})
                s['eligible']+=sum(b['updated'] for b in r['batches']);s['stepped']+=sum(b['optimizer_stepped'] for b in r['batches'])
            rows.append({'suite':p['suite'],'phase':p['phase'],'seed':p['seed'],'variant':p['variant'],'condition':key,
                'n':r['n'],'correct':r['correct'],'accuracy_percent':100*r['correct']/r['n'],'seconds':r['seconds'],
                'peak_MiB':r['peak_MiB'],'cached_reference':cached,'result_file':str(f.relative_to(run))})
    dev={name:read(run/f'dev-1-{name}.json')['summary'] for name in protocol['variants']}
    lines=['# Kinetics50：联合融合中的可靠侧保护','',
        '只考虑单模态受损。DASP原KL约束可靠侧单独预测；此处检验联合融合时，阻止受损侧影响可靠侧是否有价值。只在共享融合块改变注意力边，骨干权重、池化分类头、原门控、损失及稳定/可塑适配器保持不变。无新增可训练参数。','',
        '- 单向硬保护：可靠query不能读取受损key/value，反向信息流保留。',
        '- 单向软保护：相同边的注意力乘以可靠/受损冗余指标之比；不增加可调损失权重。',
        '- 机制对照：不适应时是否已有收益；切断两个方向是否同样有效。',
        '- 使用原门控决定方向，未向方法提供真实受损模态。干净门控不触发时保持原计算。','',
        '真实数据smoke检查了掩码方向、可靠token与单模态融合输出的一致性、重置和不更新对照。关闭掩码的对照与原版开发集逐条预测一致。','',
        '## 冻结协议','',
        '三个适应候选中最多选一个：开发均值须比×4至少高0.3个百分点、比原版至少高0.2，干净下降不超过0.5。按开发均值选择，不再追加搜索。过线后做原六类与预留两类的三种子确认；三个机制消融各追加单种子。没有另外安排全量复测。',
        '相同代码和协议的前轮参考只有通过开发预测一致性检查才允许复用，来源与SHA完整记录；不满足则重跑。具体冻结规则保存在`preregistered.json`和`protocol.json`。','',
        '开发498视频，种子1；确认使用既有1,968视频、种子1/2/3、每域重置，batch64，5级损坏，在更新前计分。原六类用于开发；额外对比度与人群噪声类型未参与选择，但沿用既有视频，并非独立新视频集。所有标签只用于评分/开发选择。','',
        '## 开发结果','','| 方案 | 六项均值 % | 相对原版（百分点） | 相对×4（百分点） |','|---|---:|---:|---:|']
    for name,s in dev.items():lines.append(f"| {NAMES[name]} | {100*s['corrupt_mean']:.3f} | {100*(s['corrupt_mean']-dev['baseline']['corrupt_mean']):+.3f} | {100*(s['corrupt_mean']-dev['plastic_lr4']['corrupt_mean']):+.3f} |")
    development_deltas={}
    comparisons=[('source_directed','source_plain'),('directed_lr1','baseline'),
                 ('directed_lr4','plastic_lr4'),('soft_directed_lr4','plastic_lr4'),('bidirectional_lr4','plastic_lr4')]
    for candidate,reference in comparisons:
        a=read(run/f'dev-1-{candidate}.json');b=read(run/f'dev-1-{reference}.json')
        development_deltas[candidate]={key:100*(row['correct']-b['rows'][key]['correct'])/row['n'] for key,row in a['rows'].items()}
    lines += ['', '各条件开发增益，单位为百分点；不适应方案对比不适应原网络，其余对比相同学习率的原版：','',
        '| 条件 | 不适应单向保护 | 原学习率单向 | ×4单向 | ×4软单向 | ×4双向隔离 |','|---|---:|---:|---:|---:|---:|']
    for key in development_deltas['source_directed']:
        lines.append('| '+CONDITIONS[key]+' | '+' | '.join(f'{development_deltas[n][key]:+.3f}' for n,_ in comparisons)+' |')
    confirmation={};ablations={}
    if not selection['variants']:lines += ['', '三个候选均未达到冻结的开发门槛，因此没有追加留出评测，没有复用对照成绩，也没有改变掩码后继续搜索。','']
    for suite,target in [('original',run),('novel',run/'novel')]:
        if not selection['variants']:continue
        reference=run/'references'/suite if selection['reuse_references'] else target
        name=selection['variants'][0]
        a=paired(target,name,'baseline',protocol['splits']['holdout'],reference)
        b=paired(target,name,'plastic_lr4',protocol['splits']['holdout'],reference)
        confirmation[suite]={'variant':name,'vs_original':a,'vs_lr4':b}
        lo,hi=b['paired_video_95ci_pp']
        lines += ['', '## '+('原六类确认' if suite=='original' else '预留两类确认'),'',
            f"{NAMES[name]}平均{a['candidate_percent']:.3f}%；相对原版{a['gain_pp']:+.3f}、相对×4 {b['gain_pp']:+.3f}个百分点。相对×4的视频配对95%区间[{lo:+.3f}, {hi:+.3f}]个百分点。",'',
            '| 条件 | 相对×4（百分点） |','|---|---:|']
        for key,gain in b['condition_gains_pp'].items():lines.append(f'| {CONDITIONS[key]} | {gain:+.3f} |')
        ablations[suite]={n:read(target/f'holdout-1-{n}.json')['summary'] for n in ['source_plain','source_directed','bidirectional_lr4']}
        lines += ['', '单种子机制消融，仅供解释，不等同于三种子确认：','', '| 方案 | 受损均值 % |','|---|---:|']
        for n,s in ablations[suite].items():lines.append(f"| {NAMES[n]} | {100*s['corrupt_mean']:.3f} |")
    newrows=[r for r in rows if not r['cached_reference']]
    lines += ['', '## 成本与审计','',
        f"本轮新执行{len(status['jobs'])}个评测进程、{len(newrows)}个条件结果，主流程{status['seconds']/60:.1f}分钟；峰值CUDA allocated {max(r['peak_MiB'] for r in newrows):.1f}MiB。复用参考文件{len(reused)}个（如有，不能计作新实验）。",'',
        '参考来自前一轮相同代码、权重和协议；逐开发样本差异在`reference-dev-parity.json`，缓存来源和SHA在`reference-provenance.json`（仅进入确认时生成）。原版必须完全一致、×4最多1条数值差异才允许复用，否则重新跑参考。','',
        '代码/输入哈希、4,932份新增受损文件SHA、样本集合/顺序/标签/预测计数、干净不更新和优化器实际步数均已检查。区间按视频ID配对重采样5,000次，保留该视频所有条件与种子；只反映已运行序列的条件不确定性。','']
    summary={'development':dev,'development_condition_deltas':development_deltas,
        'selected':selection['variants'],'confirmation':confirmation,'ablations':ablations,
        'jobs':len(status['jobs']),'condition_rows':len(newrows),'cached_reference_files':len(reused),
        'seconds':status['seconds'],'max_peak_MiB':max(r['peak_MiB'] for r in newrows),'optimizer_steps':steps}
    (run/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (run/'final-audit.json').write_text(json.dumps({'verified_utc':datetime.now(timezone.utc).isoformat(),
        'new_result_files':len(files),'cached_result_files':len(reused),'input_hashes':hashes,
        'generated_files_rehashed':len(data['files']),'control_parity':True},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main(sys.argv[1])
