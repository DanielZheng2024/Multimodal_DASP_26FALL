from pathlib import Path
import json,subprocess,sys
p=Path(sys.argv[1])
s={'state':'running','stages':[]}
for script in ['smoke_ks50_mechanisms.py','run_ks50_mechanisms.py']:
 s['active']=script;(p/'launch-status.json').write_text(json.dumps(s,indent=2))
 with (p/(script+'.log')).open('w') as log:
  r=subprocess.run([sys.executable,'-u','experiments/'+script,str(p)],stdout=log,stderr=subprocess.STDOUT)
 s['stages'].append({'script':script,'exit_code':r.returncode})
 if r.returncode:
  s['state']='failed';(p/'launch-status.json').write_text(json.dumps(s,indent=2));sys.exit(r.returncode)
s['state']='complete';(p/'launch-status.json').write_text(json.dumps(s,indent=2))
