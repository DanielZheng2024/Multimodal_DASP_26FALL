from pathlib import Path
import csv,hashlib,json,os,subprocess,sys,time,traceback
root=Path(__file__).resolve().parents[2]
here=Path(__file__).resolve().parent
conditions=[{"video":"gaussian_noise"},{"audio":"gaussian_noise"},{"video":"glass_blur"},{"audio":"traffic"},{"video":"fog"},{"audio":"rain"}]
settings=["SETTING","reset_each_shift","TEST.BATCH_SIZE","64","TEST.NUM_WORKERS","4","CORRUPTION.NUM_EX","-1","RNG_SEED","1","PRINT_EVERY","25","SAVE_DIR",str(here/"details")]
python=str(root/".venv/bin/python")
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
paths=[".source-commit","conf.py","test_time.py","utils/eval_utils.py","methods/base.py","methods/source.py","methods/dasp.py","models/model.py","models/cav_mae.py","datasets/AudiosetDataset.py","datasets/corruption_datasets.py","datasets/data_loading.py","preprocess/make_corruptions_audio.py","prep/run_dual.py","cfgs/ks50_c/dasp.yaml","cfgs/vggsound_c/dasp.yaml","datasets/ks50_list/test_list.json","datasets/ks50_list/class_labels_indices.csv","datasets/vggsound_list/test_list.json","datasets/vggsound_list/class_labels_indices.csv"]
before={p:sha(root/p) for p in paths}
weights={p:sha(root/p) for p in ["ckpt/cav-mae-ft-ks50.pth","ckpt/cav-mae-ft-vgg.pth"]}
noise={str(p.relative_to(root)):sha(p) for p in (root/"preprocess/noisy_audios").glob("*.wav")}
metadata={"source_base":(root/".source-commit").read_text().strip(),"protocol":"clean and six prepared severity-5 single-modality corruptions; reset per corruption; seed 1; full test sets","conditions":conditions,"checkpoint_sha256":weights,"code_and_manifest_sha256":before,"noise_sha256":noise,"dasp_observer":"optional observer present in workspace, disabled for all baseline runs","vggsound_external_noise":"official overlay in memory via prep/run_dual.py","model_change":"none"}
(here/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
with (here/"environment.txt").open("w") as f:
    for command in [[python,"-VV"],[python,"-m","pip","list","--format=freeze","--disable-pip-version-check"],["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"]]:
        subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
jobs=[]
for dataset in ["ks50","vggsound"]:
    for method in ["source","dasp"]:
        for scope in ["clean","single5"]:
            name=dataset+"_"+method+"_"+scope
            command=[python,"-u",str(here/"record_run.py"),str(here/(name+".json")),"--cfg","cfgs/"+dataset+"_c/dasp.yaml","MODEL.ADAPTATION",method,"CORRUPTION.DOMAIN_SEQUENCE","[{}]" if scope=="clean" else repr(conditions),"CORRUPTION.SEVERITY","[0]" if scope=="clean" else "[5]",*settings]
            jobs.append({"name":name,"dataset":dataset,"method":method,"scope":scope,"argv":command})
(here/"commands.json").write_text(json.dumps(jobs,indent=2)+"\n")
def status(data):
    temp=here/"status.json.tmp";temp.write_text(json.dumps(data,indent=2)+"\n");temp.replace(here/"status.json")
def main():
    env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1")
    completed=[]
    for job in jobs:
        assert all(sha(root/p)==digest for p,digest in before.items()),"input code or manifests changed during run"
        start=time.perf_counter()
        status({"state":"running","current":job["name"],"completed":completed,"total_jobs":len(jobs)})
        print("START",job["name"],flush=True)
        with (here/(job["name"]+".log")).open("w") as out:
            p=subprocess.Popen(job["argv"],cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
            (here/"active.pid").write_text(str(p.pid)+"\n")
            rc=p.wait()
        elapsed=time.perf_counter()-start
        if rc: raise RuntimeError((job["name"],rc))
        text=(here/(job["name"]+".log")).read_text()
        assert "Error loading" not in text and "does not exist" not in text and "missing keys: []" in text,job["name"]
        rows=json.loads((here/(job["name"]+".json")).read_text())["rows"]
        assert len(rows)==(1 if job["scope"]=="clean" else 6),job["name"]
        completed.append({"name":job["name"],"wall_seconds":elapsed})
        print("DONE",job["name"],round(elapsed,2),flush=True)
    allrows=[]
    for job in jobs:
        data=json.loads((here/(job["name"]+".json")).read_text())
        for row in data["rows"]:
            allrows.append({"dataset":job["dataset"],"method":job["method"],"scope":job["scope"],**row})
    assert len(allrows)==28
    (here/"results.json").write_text(json.dumps(allrows,indent=2)+"\n")
    with (here/"results.csv").open("w",newline="") as f:
        fields=["dataset","method","scope","modality","corruption","severity","samples","correct","accuracy_percent","elapsed_seconds","peak_allocated_MiB"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in allrows:
            values=dict(row);condition=values.pop("corruption")
            values["modality"]=next(iter(condition),"clean")
            values["corruption"]=next(iter(condition.values()),"clean")
            writer.writerow(values)
    status({"state":"complete","completed":completed,"total_jobs":len(jobs),"results":len(allrows)})
try:main()
except BaseException:
    traceback.print_exc()
    state=json.loads((here/"status.json").read_text()) if (here/"status.json").is_file() else {}
    status({**state,"state":"failed"});(here/"exit-code").write_text("1\n");raise
(here/"exit-code").write_text("0\n")
print("BASELINE_COMPLETE",flush=True)
