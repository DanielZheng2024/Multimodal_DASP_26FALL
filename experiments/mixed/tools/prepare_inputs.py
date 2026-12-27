"""Verify benchmark archives, copy just the frozen evaluation and reference clips."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def clips(root):
    def rows(name):
        with (root/"datasets"/"splits"/(name+".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    lookup = {r["clip"]: r["split"] for r in rows("vggsound")}
    tests, refs = {}, {}
    for key in ("sparse","balanced"):
        tests[key] = {r["clip"] for r in rows(key)}
        refs[key] = {r[key] for r in rows("references")}
        assert len(refs[key]) == 1024
        assert all(lookup[x]=="pool" for x in tests[key])
        assert all(lookup[x]=="dev" for x in refs[key])
    assert len(tests["sparse"]) == 1024 and len(tests["balanced"]) == 1536
    assert not (tests["sparse"] & tests["balanced"])
    all_ids = set.union(*tests.values(),*refs.values())
    assert len(all_ids) == 3589
    return all_ids

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Repository root at f5a68dc")
    parser.add_argument("archives", type=Path, help="Folder with the two VGGSound archives")
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    ids=clips(args.root)
    args.output.mkdir(parents=True,exist_ok=True)
    targets = [
        ("image_mulframe_test", "image_mulframe_test/frame_5", ".jpg", "1-VrFTwoJ4BzSe-3bQZVk_P8b0fjZ0LLP"),
        ("audio_test", "audio_test", ".wav", "1g6anZGCHQbJzHZ4J_ad7tH8VOP99xZpb"),
    ]
    metadata={"folder":"https://drive.google.com/drive/folders/1Jrl9JqEiwZp-uciXO_jMrVMGY4zlBnNd", "ids":len(ids),"archives":{}}
    with (args.output/"inputs.tar").open("wb") as result,tarfile.open(fileobj=result,mode="w|") as out, (args.output/"media.sha256").open("w",encoding="utf8",newline="\n") as manifest:
        for family,folder,suffix,file_id in targets:
            p=args.archives/(family+".tar.gz")
            need={folder+"/"+key+suffix for key in ids}
            seen=set()
            with tarfile.open(p,mode="r:gz") as z:
                import io
                for m in z:
                    name=m.name.removeprefix("./")
                    if name not in need: continue
                    assert m.isfile() and name not in seen and m.size>0
                    body=z.extractfile(m).read()
                    assert len(body)==m.size
                    assert body[:2]==b"\xff\xd8" if suffix==".jpg" else body.startswith(b"RIFF")
                    item=tarfile.TarInfo(name)
                    item.size=len(body)
                    item.mode=0o600
                    out.addfile(item,io.BytesIO(body))
                    manifest.write(f"{hashlib.sha256(body).hexdigest()}  {name}\n")
                    seen.add(name)
            assert need==seen, (len(need-seen),sorted(need-seen)[:5])
            metadata["archives"][p.name]={"sha256":sha256(p), "file_id":file_id,"size":p.stat().st_size,"selected":len(seen)}
            print(p.name,metadata["archives"][p.name],flush=True)
    metadata["transfer_sha256"]=sha256(args.output/"inputs.tar")
    metadata["manifest_sha256"]=sha256(args.output/"media.sha256")
    (args.output/"input_sources.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf8")
    print("Done",metadata["transfer_sha256"])

if __name__=="__main__": main()
