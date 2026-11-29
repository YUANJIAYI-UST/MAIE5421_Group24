"""Frozen A/C/D seed repeats: prepare, verify, then run a resumable serial queue."""
import argparse
import ctypes
import csv
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONPATH'] = str(PROJECT/'.local_deps/member4_opencv_4_12') + os.pathsep + str(PROJECT)
sys.path.insert(0, str(PROJECT/'.local_deps/member4_opencv_4_12'))
import torch
from transparent_seg.train import seed_everything, shared_parameter_hash
from transparent_seg.model import TransparentSegformer
from transparent_seg.prepare import sha256_file
from transparent_seg.protocol import validate_frozen_protocol, validate_initialization, MULTISEED_SCOPE
from transparent_seg.evaluate_resumable import atomic_json, exclusive_run

ROOT = Path('runs/member4_multiseed_20261126')
CONFIG = Path('configs/member4_multiseed_20261126')
TEST = Path('manifests/member1_final_20261029/v1/test.json')
GSD = Path('manifests/member4_gsd_reviewed_v2_20261116/test_full.json')
PY = str(PROJECT/'.venv/Scripts/python.exe')

def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def require(ok, msg):
    if not ok: raise ValueError(msg)
def save(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(Path(p), value)
def state(status, **kw): save(ROOT/'state.json', dict(status=status, time=time.time(), **kw))
def child(args, label):
    log = ROOT/'logs'/f'{label}_{time.time_ns()}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('x', encoding='utf-8') as f:
        proc = subprocess.Popen(args, cwd=PROJECT, stdout=f, stderr=subprocess.STDOUT)
        state('running', step=label, pid=proc.pid, log=str(log), command=args)
        try: code = proc.wait()
        except BaseException:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'], capture_output=True)
            raise
    require(code == 0, f'{label} failed: {log}')

def prepare():
    require(not ROOT.exists() and not CONFIG.exists(), 'Preserve existing freezes')
    require(torch.cuda.is_available() and '5090' in torch.cuda.get_device_name(0)
            and torch.cuda.is_bf16_supported(), 'Expected BF16-capable local 5090')
    base = read('configs/member2_full_A_20261114.json')
    for k in ['frozen_protocol','frozen_protocol_sha256']: base.pop(k)
    hashes = {}
    for seed in [43,44]:
        check = []
        for boundary in [False, True]:
            seed_everything(seed)
            model = TransparentSegformer(boundary, True, base['encoder_revision'], '.cache/huggingface')
            check.append(shared_parameter_hash(model)); del model
        require(check[0] == check[1], 'A/C/D common initialization differs')
        hashes[str(seed)] = check[0]
    require(hashes['43'] != hashes['44'], 'Distinct seeds have identical initial states')
    CONFIG.mkdir(parents=True); ROOT.mkdir(parents=True)
    meta = {s:read(base[k]) for s,k in [('train','train_manifest'),('validation','val_manifest')]}
    for seed in [43,44]:
        for m in 'ACD':
            c = dict(base, seed=seed, ablation=m, augmentation=m!='A', boundary=m=='D')
            if m=='D': c.update(boundary_radius=2, boundary_weight=.1)
            p = CONFIG/f'{m}_{seed}_protocol.json'
            save(p, {'scope':MULTISEED_SCOPE,'config':c,'data_protocol_id':base['data_protocol_id'],
                'reference_A':{'config_path':'configs/member2_full_A_20261114.json'},
                'data':{s:{'count':len(meta[s]['samples']),'sha256':base['expected_manifest_sha256'][s]} for s in meta},
                'initial_hashes':hashes,'initial_shared_state_sha256':hashes[str(seed)],
                'budget':{'epochs':30,'batches_per_epoch':620,'optimizer_steps':18600}})
            c.update(frozen_protocol=p.as_posix(),frozen_protocol_sha256=sha256_file(p))
            save(CONFIG/f'{m}_{seed}.json',c)
            validate_frozen_protocol(c,meta['train'],meta['validation'])
            validate_initialization(c,hashes[str(seed)])
    # Preserve both baseline results and their model identities without touching them.
    old = read('reports/member4_completion_20261118/verification.json')
    legacy = ['reports/member4_completion_20261118/verification.json']
    for model in 'ACD':
        from scripts.summarize_member4_completion import RUNS, GSDS, SHAS
        folder=RUNS[model]
        legacy += [str(p) for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.csv')]
        if model in GSDS:
            legacy += [str(p) for p in GSDS[model].rglob('*') if p.is_file() and p.suffix in ('.json','.csv')]
    files=list(Path('transparent_seg').glob('*.py'))+[Path(__file__).relative_to(PROJECT)]+list(CONFIG.glob('*.json'))
    files += [TEST,GSD,Path(base['train_manifest']),Path(base['val_manifest']),Path('configs/member2_full_A_20261114.json')]
    sources={p.as_posix():sha256_file(p) for p in files}
    for name in sources:
        dest=ROOT/'source_snapshot'/name; dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(name,dest)
    save(ROOT/'plan.json',{'seeds':[42,43,44],'new_seeds':[43,44],'models':['A','C','D'],
        'initial_hashes':hashes,'files':sources,'preserved_seed42':{p:sha256_file(p) for p in legacy},
        'selection':'Complete validation foreground IoU each epoch; earliest strict maximum',
        'conditions':'clean plus all 12 fixed conditions, all 4428 test images',
        'GSD':'A/D only, fixed 813 records, no tuning',
        'reporting':'All seeds; sample standard deviation; paired differences; B remains seed42 only',
        'authorization':'User authorized protocol extension, pilots and automatic formal queue on 2026-11-26',
        'deadline_note':'Previous November 25 date has passed; do not backdate these supplementary runs.'})
    print(json.dumps({'prepared':True,'initial_hashes':hashes}),flush=True)

def check_freeze():
    p=read(ROOT/'plan.json')
    for name,sha in {**p['files'],**p['preserved_seed42']}.items():
        require(sha256_file(name)==sha, 'Frozen file changed: '+name)
    require(torch.cuda.is_available() and '5090' in torch.cuda.get_device_name(0), 'Wrong GPU')
    return p

def pilot():
    check_freeze()
    reports=[]
    for m,seed in [('A',43),('C',43),('D',43),('D',44)]:
        tag=f'{m}_{seed}'; folder=ROOT/'pilot'/tag
        c=read(CONFIG/f'{tag}.json')
        c.pop('frozen_protocol');c.pop('frozen_protocol_sha256')
        c.update(purpose='pilot',epochs=1,max_steps_per_epoch=20)
        cfg=ROOT/'pilot_configs'/f'{tag}.json'; save(cfg,c)
        if not (folder/'best.pt').exists():
            child([PY,'-X','utf8','-u','-B','-m','transparent_seg.train','--config',str(cfg),'--output',str(folder)],'pilot_'+tag)
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
        rows=[json.loads(x) for x in (folder/'history.jsonl').read_text().splitlines()]
        require(len(rows)==1 and ck['global_step']==20 and rows[0]['validation']['all']['images']==995,'Pilot incomplete')
        require(all(math.isfinite(v) for v in rows[0]['loss'].values()),'Nonfinite loss')
        require(all(torch.isfinite(v).all().item() for v in ck['model'].values()),'Nonfinite weights')
        require(ck['initial_shared_state_sha256']==read(ROOT/'plan.json')['initial_hashes'][str(seed)],'Pilot initialization differs')
        from transparent_seg.evaluate import load_checkpoint
        loaded,_=load_checkpoint(folder/'best.pt','cpu');del loaded,ck
        reports.append({'model':m,'seed':seed,'steps':20,'validation_images':995,'reload_passed':True,
                        'seconds':rows[0]['seconds'],'peak_cuda_memory_mb':rows[0]['peak_cuda_memory_mb']})
    save(ROOT/'pilot_report.json',{'passed':True,'runs':reports,'formal_weights_used':False})
    print(json.dumps(reports),flush=True)

def trained(folder,config):
    attempts=sorted(folder.glob('train_*'))
    if not attempts:return None,None,[]
    rows=[]
    for a in attempts:
        if (a/'history.jsonl').exists():rows += [json.loads(x) for x in (a/'history.jsonl').read_text().splitlines()]
    checkpoint=attempts[-1]/'last.pt'
    require(checkpoint.exists(),'Incomplete training startup; preserve and diagnose '+str(attempts[-1]))
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    require(ck['config']==config and [r['epoch'] for r in rows]==list(range(1,ck['epoch']+1)), 'Training history/config mismatch')
    if ck['epoch']<30:return None,checkpoint,rows
    require(ck['global_step']==18600 and all(r['optimizer_steps_per_epoch']==620 for r in rows),'Budget differs')
    best=attempts[-1]/'best.pt'; b=torch.load(best,map_location='cpu',weights_only=True)
    selected=max(rows,key=lambda r:r['validation']['all']['foreground_iou'])
    require(b['epoch']==selected['epoch'] and b['validation_foreground_iou']==selected['validation']['all']['foreground_iou'],'Selection mismatch')
    validate_initialization(config,b['initial_shared_state_sha256'])
    return best,None,rows

def summarize():
    from scripts import summarize_member4_completion as audit
    from scripts.summarize_member4_completion import write_csv
    runs=[]; paired=[]
    for seed in [42,43,44]:
        for m in 'ACD':
            if seed==42:folder=audit.RUNS[m]
            else:
                folder=ROOT/f'{m}_{seed}'/'test'
                audit.SHAS[m]=read(folder/'identity.json')['checkpoint_sha256']
            table,checks,_,_=audit.audit_run(m,folder,TEST,list(audit.CONDITIONS))
            for group in ['all','easy','hard']:
                for metric in audit.METRICS:
                    clean=next(r[metric] for r in table if r['condition']=='clean' and r['subset']==group)*100
                    mean=statistics.mean(r[metric]*100 for r in table if r['condition']!='clean' and r['subset']==group)
                    for label,v in [('clean',clean),('perturbed_mean',mean),('drop',clean-mean)]:
                        runs.append(dict(seed=seed,model=m,dataset='Trans10K',subset=group,metric=metric,statistic=label,value=v))
            if m in 'AD':
                gfolder=audit.GSDS[m] if seed==42 else ROOT/f'{m}_{seed}'/'gsd'
                gtable,_,_,_=audit.audit_run(m,gfolder,GSD,['clean'])
                for metric in audit.METRICS:runs.append(dict(seed=seed,model=m,dataset='GSD',subset='all',metric=metric,statistic='clean',value=gtable[0][metric]*100))
    out=ROOT/'summary';out.mkdir(exist_ok=True)
    write_csv(out/'individual_seeds.csv',runs)
    keys=['model','dataset','subset','metric','statistic']
    groups={tuple(r[k] for k in keys) for r in runs};aggregate=[]
    for key in sorted(groups):
        values=[r['value'] for r in runs if tuple(r[k] for k in keys)==key]
        require(len(values)==3,'Missing seed')
        aggregate.append(dict(zip(keys,key),mean=statistics.mean(values),sample_std=statistics.stdev(values),n=3))
    write_csv(out/'mean_std.csv',aggregate)
    index={(r['seed'],r['model'],r['dataset'],r['subset'],r['metric'],r['statistic']):r['value'] for r in runs}
    for target in 'CD':
        for row in aggregate:
            if row['model']!=target:continue
            tail=tuple(row[k] for k in keys[1:])
            deltas=[index[(s,target,*tail)]-index[(s,'A',*tail)] for s in [42,43,44]]
            paired.append(dict(comparison=target+'-A',**{k:row[k] for k in keys[1:]},seed42=deltas[0],seed43=deltas[1],seed44=deltas[2],mean_delta_pp=statistics.mean(deltas),sample_std=statistics.stdev(deltas)))
    write_csv(out/'paired_differences.csv',paired)
    save(out/'verification.json',{'passed':True,'seeds':[42,43,44],'models':['A','C','D'],
         'seed42_preserved':True,'B_multiseed':False,'statistical_significance_claimed':False,
         'limitations':['Three seeds only. Historical seed42 training hardware differs from new runs.','No test-based seed or parameter selection.']})

def queue():
    check_freeze();require(read(ROOT/'pilot_report.json')['passed'],'Pilot missing')
    import xml.etree.ElementTree as ET
    suites=ET.parse(ROOT/'tests.xml').getroot()
    require(all(int(x.get('failures',0))==int(x.get('errors',0))==0 for x in suites.iter('testsuite')),'Tests failed')
    awake=ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed in [43,44]:
            for m in 'ACD':
                check_freeze();tag=f'{m}_{seed}';folder=ROOT/tag;cfg=CONFIG/f'{tag}.json';c=read(cfg)
                best,resume,history=trained(folder,c)
                if best is None:
                    dest=folder/f'train_{len(list(folder.glob("train_*"))):02d}'
                    cmd=[PY,'-X','utf8','-u','-B','-m','transparent_seg.train','--config',str(cfg),'--output',str(dest)]
                    if resume:cmd+=['--resume',str(resume)]
                    child(cmd,'train_'+tag)
                    best,_,history=trained(folder,c);require(best is not None,'Training incomplete')
                save(folder/'training_verified.json',{'passed':True,'best':str(best),'sha256':sha256_file(best),'epochs':30,'steps':18600})
                for name,manifest,conditions in [('test',TEST,'all')]+([('gsd',GSD,'clean')] if m in 'AD' else []):
                    output=folder/name
                    cmd=[PY,'-X','utf8','-u','-B','-m','transparent_seg.evaluate_resumable','--checkpoint',str(best),
                         '--manifest',str(manifest),'--output',str(output),'--device','cuda','--conditions',conditions,'--boundary-backend','opencv']
                    if (output/'identity.json').exists():cmd+=['--resume']
                    child(cmd,'evaluate_'+tag+'_'+name)
                    result=read(output/'result.json');require(result['complete'] and result['image_count']==(4428 if name=='test' else 813),'Incomplete evaluation')
        check_freeze();summarize();state('complete',summary=str(ROOT/'summary'))
    finally:
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','pilot','run']);args=p.parse_args()
    if args.action=='prepare':prepare()
    else:
        with exclusive_run(ROOT):
            try: pilot() if args.action=='pilot' else queue()
            except BaseException as exc:state('failed',error=str(exc));raise
