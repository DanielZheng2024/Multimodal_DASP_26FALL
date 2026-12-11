import json,pathlib,time,subprocess,sys
r=pathlib.Path(sys.argv[1])
while True:
 s=json.loads((r/'status.json').read_text())
 if s['state']!='running':break
 time.sleep(10)
if s['state']!='complete':
 (r/'analysis-exit-code').write_text('main_failed\n');sys.exit(1)
p=subprocess.run([sys.executable,'experiments/summarize_ks50_tokens.py',str(r)])
(r/'analysis-exit-code').write_text(str(p.returncode)+'\n')
sys.exit(p.returncode)
