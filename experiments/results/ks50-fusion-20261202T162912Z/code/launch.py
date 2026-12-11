from pathlib import Path
import json,os,subprocess,sys,time,traceback
root=Path('/workspace/DASP');run=Path(sys.argv[1]);previous=Path(sys.argv[2])
def write(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
try:
 while True:
  states=[json.loads((previous/p).read_text()) for p in ['status.json','step-control/status.json']]
  if any(s['state']=='failed' for s in states):raise RuntimeError('Previous run failed')
  if all(s['state']=='complete' for s in states):break
  time.sleep(10)
 for label,script,args in [('smoke','experiments/smoke_ks50_directed_fusion.py',[str(run)]),('runner','experiments/run_ks50_directed_fusion.py',[str(run),str(previous)])]:
  write(run/'launch-status.json',{'state':'running','stage':label})
  with (run/(label+'.log')).open('w') as log:
   p=subprocess.run([sys.executable,'-u',script,*args],cwd=root,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
  if p.returncode:raise RuntimeError(label+' failed')
 write(run/'launch-status.json',{'state':'complete'})
except Exception:
 write(run/'launch-status.json',{'state':'failed','error':traceback.format_exc()})
 write(run/'status.json',{'state':'failed','error':traceback.format_exc()})
 raise
