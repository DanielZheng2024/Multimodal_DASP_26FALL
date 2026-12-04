"""Audit and summarize method experiments, including reserved-corruption tests."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np

NAMES={'baseline':'原版 DASP','control':'同计算流程记录对照','plastic_lr4':'原版可塑学习率×4',
       'anchor_lr1':'固定可靠侧，原学习率','anchor_lr4':'固定可靠侧，×4',
       'relation_lr1':'关系迁移，原学习率','relation_lr4':'关系迁移，×4',
       'relation_strong_lr4':'较强关系迁移，×4','anchor_relation_lr4':'固定可靠侧+关系迁移，×4',
       'context_self_lr4':'本侧上下文，容量对照','context_cross_lr4':'可靠侧上下文修正',
       'paired_01_lr4':'音画配对约束，权重0.1','paired_03_lr4':'音画配对约束，权重0.3',
       'paired_context_lr4':'配对约束+可靠侧条件输入'}
CONDITIONS={'video_gaussian':'画面高斯','audio_gaussian':'音频高斯','video_glass':'画面玻璃模糊',
            'audio_traffic':'音频车流','video_fog':'画面雾化','audio_rain':'音频雨声',
            'video_contrast':'画面对比度','audio_crowd':'音频人群','clean':'干净'}


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def paired(directory,variant,reference,ids,reference_directory=None):
    scores=[];bases=[];seeds=[];clean=[];differences=[];runtime=[];by_condition={}
    for seed in (1,2,3):
        a=read((reference_directory or directory)/f'holdout-{seed}-{reference}.json');b=read(directory/f'holdout-{seed}-{variant}.json')
        bases.append(100*a['summary']['corrupt_mean']);scores.append(100*b['summary']['corrupt_mean'])
        seeds.append(scores[-1]-bases[-1]);clean.append(100*(b['summary']['clean']-a['summary']['clean']))
        runtime.append(b['summary']['seconds']/a['summary']['seconds'])
        assert a['rows'].keys()==b['rows'].keys()
        for key,row in a['rows'].items():
            other=b['rows'][key];assert row['ids']==other['ids'] and row['labels']==other['labels']
            delta=[int(q==y)-int(p==y) for p,q,y in zip(row['predictions'],other['predictions'],row['labels'])]
            by_condition.setdefault(key,[]).append(100*float(np.mean(delta)))
            if key!='clean':
                mapping=dict(zip(row['ids'],delta));differences.append([mapping[i] for i in ids])
    per_video=100*np.mean(differences,axis=0);rng=np.random.default_rng(20261203);boot=[]
    for _ in range(50):boot.extend(per_video[rng.integers(0,len(ids),size=(100,len(ids)))].mean(1).tolist())
    return {'reference_percent':float(np.mean(bases)),'candidate_percent':float(np.mean(scores)),
            'gain_pp':float(np.mean(seeds)),'seed_gains_pp':seeds,'clean_gain_pp':float(np.mean(clean)),
            'paired_video_95ci_pp':np.quantile(boot,[.025,.975]).tolist(),'runtime_ratio':float(np.mean(runtime)),
            'condition_gains_pp':{k:float(np.mean(v)) for k,v in by_condition.items()}}


def main(directory):
    run=Path(directory).resolve();root=Path(__file__).resolve().parents[1]
    status,protocol,selection=[read(run/name) for name in ('status.json','protocol.json','selection.json')]
    followup=protocol.get('round')=='paired_followup'
    names=dict(NAMES)
    if followup:
        names.update(context_self_lr4='同参数量，本侧条件输入',context_cross_lr4='同参数量，可靠侧条件输入')
    assert status['state']=='complete' and status['hashes_reverified']
    assert all(j['state']=='complete' and j['exit_code']==0 for j in status['jobs'])
    assert read(run/'smoke.json')['complete']
    assert not any(read(run/'control-parity.json').values())
    hashes={**protocol['hashes'],**read(run/'supporting-source-hashes.json')['hashes']}
    for name,sha in hashes.items():assert digest(root/name)==sha,name
    data_status=read(run/'novel-data/data-status.json');assert data_status['state']=='complete'
    data_file=run/'novel-data/data-manifest.json';assert digest(data_file)==data_status['manifest_sha256']
    data=read(data_file)
    for name,sha in data['input_hashes'].items():assert digest(root/name)==sha,name
    # Every generated file is checked again after evaluation. No source copies are used by adaptation.
    for row in data['files']:
        assert (root/row['path']).stat().st_size==row['bytes']
        assert digest(root/row['path'])==row['sha256'],row['path']
    development={name:read(run/f'dev-1-{name}.json') for name in protocol['variants']}
    original=development['baseline']['summary']['corrupt_mean']
    strong=development['plastic_lr4']['summary']['corrupt_mean']
    rows=[];result_count=0;orders={};labels={};skips={};routes={}
    for target in (run,run/'novel'):
        for f in sorted(target.glob('*.json')):
            if not re.match(r'^(dev|holdout|full)-[0-9]+-',f.name):continue
            assert '.partial.' not in f.name,f
            result=read(f);assert result['complete'] and result['method_sha256']==protocol['hashes']['experiments/ks50_mechanisms.py']
            if followup:assert result['intervention_sha256']==protocol['hashes']['experiments/ks50_pairing.py']
            result_count+=1
            expected=protocol['splits'][result['phase']] if result['phase']!='full' else protocol['splits']['dev']+protocol['splits']['holdout']
            for key,row in result['rows'].items():
                n=row['n'];assert n==len(expected)==len(row['predictions'])==len(row['labels'])
                assert len(set(row['ids']))==n and set(row['ids'])==set(expected)
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert all(isinstance(p,int) and 0<=p<50 for p in row['predictions'])
                orderkey=(result['phase'],result['seed'],key)
                assert orders.setdefault(orderkey,row['ids'])==row['ids']
                for video_id,label in zip(row['ids'],row['labels']):assert labels.setdefault(video_id,label)==label
                if row['batches']:
                    assert sum(b['n'] for b in row['batches'])==n
                    if key=='clean':assert all(not b['updated'] and not b['optimizer_stepped'] for b in row['batches'])
                    k=(result['suite'],result['phase'],result['variant'])
                    entry=skips.setdefault(k,{'eligible':0,'stepped':0})
                    entry['eligible']+=sum(b['updated'] for b in row['batches']);entry['stepped']+=sum(b['optimizer_stepped'] for b in row['batches'])
                    if result['phase']=='holdout' and result['variant']=='plastic_lr4':
                        route=routes.setdefault(key,{'batches':0,'routed':0,'correctly_routed':0})
                        route['batches']+=len(row['batches']);route['routed']+=sum(b['routed'] for b in row['batches'])
                        expected_side='a' if key.startswith('audio') else 'v'
                        route['correctly_routed']+=sum(b['routed'] and b['gate']==expected_side for b in row['batches']) if key!='clean' else 0
                rows.append({'suite':result['suite'],'phase':result['phase'],'seed':result['seed'],'variant':result['variant'],
                    'condition':key,'n':n,'correct':row['correct'],'accuracy_percent':100*row['correct']/n,
                    'seconds':row['seconds'],'peak_MiB':row['peak_MiB'],'result_file':str(f.relative_to(run))})
    assert result_count==len(status['jobs'])
    lines=['# Kinetics50：方法机制实验','',
           '本轮仍只处理单模态受损。原版诊断门控、骨干网络、预训练权重、每域重置、batch=64和每批一步更新保持不变；在更新前计分。标签仅用于评分及开发集选择，适应阶段只接收当前音频和画面。','',
           '## 三条机制及对照','',
           '1. **固定可靠侧**：切断联合损失到可靠侧稳定适配器的梯度，并去掉已无作用的KL项。检验原来的“稳定分支”更新是否造成负迁移；这也是对稳定适配器必要性的消融。两侧稳定参数均被逐域验证没有变化。',
           '2. **跨模态关系迁移**：可靠侧冻结特征提供当前批样本间相似度；受损侧经过可塑适配器及共享融合块后，学习同样的关系。先按当前批中心化再逐样本归一化，最小化去除对角线后的余弦相似度矩阵均方差。没有复制教师类别伪标签，也不要求两个模态的特征坐标相等。新增一次受损侧融合块前向。',
           '3. **可靠侧上下文修正**：保留原满秩线性适配器，增加由另一模态平均token特征驱动的768→32→768残差，并广播到当前受损侧token。新增模块输出零初始化。另设完全相同参数量的“本侧上下文”对照，检验收益是否来自跨模态信息。两个新模块共增加98,304个参数；没有增加编码器前向。','',
           '学习率1倍/4倍只用于提供匹配对照。关系损失权重1和3，以及固定可靠侧+关系迁移组合，在读取本轮开发结果前一并冻结。上述均为待检验方案，不宣称是已有文献中从未出现的新方法。','',
           '## 数据和选择协议','',
           '原开发集498视频、种子1；既有留出集1,968视频、种子1/2/3。原六种5级损坏用于开发和既有留出确认。使用仓库原有生成算子，额外生成5级画面对比度下降、音频人群噪声，各2,466份；评测只用既有留出视频。这两类损坏未参与开发选择，但视频并非全新独立样本。',
           f"新数据共{len(data['files']):,}个文件、{data_status['bytes']/2**30:.2f}GiB，生成用时{data_status['seconds']/60:.2f}分钟；预处理程序、噪声素材、原始输入及生成文件均有SHA-256记录，生成文件在评测后再次核验。原六种损坏数据未重新生成。",'',
           '开发过线要求：相对原版至少+0.2个百分点、相对相同学习率对照至少+0.1个百分点，干净下降不超过0.5个百分点；跨模态上下文还必须比同容量本侧上下文至少高0.1个百分点。每家族选与匹配对照增益最大者，再取最多两个家族。进入确认后不再改参数。原版及×4都保留，必要时同时确认容量对照。','',
           '## 开发结果','',
           '| 方案 | 六项均值 % | 相对原版（百分点） | 相对×4（百分点） | 配置可训练参数数 |',
           '|---|---:|---:|---:|---:|']
    if followup:
        index=lines.index('## 数据和选择协议')
        lines=['# Kinetics50：条件输入与配对约束后续实验','',
            '前一轮固定可靠侧、全关系迁移和新增低秩上下文支路均未达到开发门槛。该轮的无标签首批诊断显示，跨模态上下文支路的修正范数只有原线性支路的0.44%–0.58%。本轮不复写这些负结果，继续检验以下固定方案。','',
            '## 两条机制及对照','',
            '1. **同参数量条件输入**：仍用原来的768×768可塑矩阵W，将输入改为受损token加上冻结的上下文向量，再按每个样本恢复到原token的Frobenius范数。输出仍是原token加W的修正，零初始化仍为恒等映射。本侧上下文和可靠侧上下文都测试，均没有新增参数。',
            '2. **音画配对约束**：对当前批受损侧和可靠侧的融合后特征分别中心化、归一化，用双向对比损失拉近同一视频的音画特征。监督来自输入的配对关系，不是动作类别标签或教师类别伪标签。可靠侧停止梯度；每批额外计算一次受损侧融合块，不重复运行编码器。',
            '3. **组合**：可靠侧条件输入加权重0.1的配对约束。所有候选固定可塑学习率×4；配对温度固定0.1，权重0.1/0.3及组合在本轮成绩产生前冻结。',
            '跨模态条件输入须超过同参数量本侧输入对照才能单独证明跨模态信息收益；如果本侧输入更优，应归因于本侧结构变化。组合的开发消融可作初步参考，未单独做留出消融时不能声称每个组件都有独立贡献。','']+lines[index:]
    for name,payload in development.items():
        score=payload['summary']['corrupt_mean']
        lines.append(f"| {names[name]} | {100*score:.3f} | {100*(score-original):+.3f} | {100*(score-strong):+.3f} | {payload['trainable_params']:,} |")
    if not followup:
        lines += ['', '表中的参数数是优化器配置数量。固定可靠侧方案中，稳定适配器虽然保留在配置中，但梯度被切断且权重不变，实际只更新两侧可塑适配器（总计1,179,648个参数，单批只激活其中一侧）。','']
    confirmation={}
    for suite,target in [('original',run),('novel',run/'novel')]:
        if not selection['variants']:continue
        lines += ['## '+('原六种损坏：三种子确认' if suite=='original' else '预留损坏类型：三种子确认'),'',
                  '| 方案 | 平均准确率 % | 相对原版（百分点） | 相对×4（百分点） | 相对×4各种子增益 | 相对×4的95%区间 |',
                  '|---|---:|---:|---:|---|---|']
        confirmation[suite]={}
        for name in selection['variants']:
            a=paired(target,name,'baseline',selection['splits']['holdout'])
            b=paired(target,name,'plastic_lr4',selection['splits']['holdout'])
            confirmation[suite][name]={'vs_original':a,'vs_lr4':b}
            if name!='context_self_lr4' and (target/'holdout-1-context_self_lr4.json').exists():
                confirmation[suite][name]['vs_capacity_control']=paired(target,name,'context_self_lr4',selection['splits']['holdout'])
            seeds=' / '.join(f'{x:+.3f}' for x in b['seed_gains_pp']);lo,hi=b['paired_video_95ci_pp']
            lines.append(f"| {names[name]} | {a['candidate_percent']:.3f} | {a['gain_pp']:+.3f} | {b['gain_pp']:+.3f} | {seeds} | [{lo:+.3f}, {hi:+.3f}] |")
        lines += ['', '| 条件 | '+' | '.join(names[n]+'相对×4（百分点）' for n in selection['variants'])+' |',
                  '|---|'+'---:|'*len(selection['variants'])]
        keys=next(iter(confirmation[suite].values()))['vs_lr4']['condition_gains_pp']
        for key in keys:
            lines.append('| '+CONDITIONS[key]+' | '+' | '.join(f"{confirmation[suite][n]['vs_lr4']['condition_gains_pp'][key]:+.3f}" for n in selection['variants'])+' |')
        lines += ['', '95%区间按视频ID配对重采样5,000次，同一视频的所有损坏与三个种子一起保留。区间条件于已运行序列，不替代更多独立视频、流顺序或数据集验证。','']
    if not selection['variants']:lines += ['没有候选通过预先规定的开发门槛，没有执行留出或预留损坏类型评测。','']
    if routes:
        lines += ['## 原门控在确认集上的表现','','| 条件 | 批次数 | 触发适应 | 路由到真实受损侧 |','|---|---:|---:|---:|']
        for key,v in routes.items():lines.append(f"| {CONDITIONS[key]} | {v['batches']} | {v['routed']} | {v['correctly_routed']} |")
    full={}
    for f in sorted(run.glob('full-1-*.json')):
        p=read(f);full[p['variant']]=p['summary']
    if full:
        lines += ['', '## 全量描述性复测','','全量2,466视频含开发与留出样本，种子1，不作为额外独立验证。','','| 方案 | 六项均值 % | 干净 % |','|---|---:|---:|']
        for name,s in full.items():lines.append(f"| {names[name]} | {100*s['corrupt_mean']:.3f} | {100*s['clean']:.3f} |")
    step_status=None
    if (run/'step-control/status.json').exists():
        step_status=read(run/'step-control/status.json')
        assert step_status['state']=='complete'
        assert step_status.get('skipped') and not step_status['jobs'], 'Executed step controls require a separate analysis'
        lines += ['', '## 首步校准对照的条件执行','',
            '另预注册了只改变原版可塑学习率的对照，按无标签首批特征步长分别校准音频与画面。但候选没有通过“原六种与预留类型都超过×4”的确认条件，因此按预定规则跳过了该对照，没有进一步围绕留出结果调参。校准来源与冻结时间保存在`step-control-preregistered.json`。','']
    lines += ['', '## 检查与成本','',
              f"完成{len(status['jobs'])}个评测进程、{len(rows)}个条件结果；主流程墙钟{status['seconds']/60:.1f}分钟，峰值PyTorch CUDA allocated显存{max(r['peak_MiB'] for r in rows):.1f}MiB。原版与记录对照开发预测逐条一致；重置、干净不更新、固定可靠侧保护、梯度路径、媒体读取和有限数检查均在真实运行中执行。",'',
              '| 套件/阶段/方案 | 允许更新批次 | 实际优化器步数 |','|---|---:|---:|']
    for k,v in skips.items():lines.append(f"| {' / '.join(k)} | {v['eligible']} | {v['stepped']} |")
    lines += ['', '方法文件、运行器、预处理、输入清单和检查点哈希均在结束后复核。代码快照在`code/`，冻结规则在`protocol.json`，筛选详情在`selection.json`，每个任务JSON保留视频ID、标签、预测、门控与更新记录。','']
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (run/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    summary={'development':{n:p['summary'] for n,p in development.items()},'selected':selection['variants'],
        'confirmation':confirmation,'full':full,'routes':routes,'optimizer_steps':{'/'.join(k):v for k,v in skips.items()},
        'seconds':status['seconds'],'jobs':len(status['jobs']),'condition_rows':len(rows),'max_peak_MiB':max(r['peak_MiB'] for r in rows),
        'step_control_status':step_status}
    (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (run/'final-audit.json').write_text(json.dumps({'verified_utc':datetime.now(timezone.utc).isoformat(),
        'result_files':result_count,'condition_rows':len(rows),'input_hashes':hashes,'generated_files_rehashed':len(data['files']),
        'data_manifest_sha256':data_status['manifest_sha256'],'control_parity':True},indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main(sys.argv[1])
