import subprocess,sys,json,time
from pathlib import Path
run=Path(sys.argv[1])
status={'state':'running','jobs':[]}
def save(): (run/'probe-status.json').write_text(json.dumps(status,indent=2))
save()
for variant in ['baseline','plastic_linear384','plastic_relu384']:
 argv=[sys.executable,'-u','experiments/ks50_dynamics_probe.py','--variant',variant,'--run-dir',str(run),'--previous','/workspace/DASP/logs/ks50-adaptation-20261201T155139Z']
 job={'variant':variant,'argv':argv,'state':'running'};status['jobs'].append(job);save()
 t=time.perf_counter()
 with (run/('probe-'+variant+'.log')).open('w') as log:
  r=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT)
 job.update(exit_code=r.returncode,seconds=time.perf_counter()-t,state='complete' if not r.returncode else 'failed');save()
 if r.returncode: status['state']='failed';save();sys.exit(r.returncode)
status['state']='complete';save()
