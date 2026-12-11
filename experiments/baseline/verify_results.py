"""Verify retained baseline evidence and recompute reported accuracies (no GPU)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'experiments/results/baseline-B-20261201T142133Z'


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def source_hash_matches(path,expected):
    raw=path.read_bytes();lf=raw.replace(b'\r\n',b'\n')
    # Git normalizes text line endings; archived result bytes remain exact.
    return any(hashlib.sha256(blob).hexdigest()==expected for blob in [raw,lf,lf.replace(b'\n',b'\r\n')])


def verify(directory):
    run=Path(directory)
    read=lambda name:json.loads((run/name).read_text(encoding='utf-8'))
    hashes=read('artifacts.sha256.json')
    omitted={}
    retained=None
    verified=0
    archive_only=[]
    if run.resolve()==DEFAULT.resolve():
        publication=json.loads((ROOT/'docs/baseline-publication-omissions.json').read_text(encoding='utf-8'))
        assert digest(run/'artifacts.sha256.json')==publication['original_manifest_sha256']
        omitted=publication['omitted_files']
        assert set(omitted)=={'pid'}, 'Only the historical process handle is excluded'
        retained=json.loads((ROOT/'docs/repository-layout.json').read_text(encoding='utf-8'))['retained_artifacts']
    for name,expected in hashes.items():
        if name in omitted:
            assert omitted[name]['sha256']==expected
            if (run/name).exists():
                assert (run/name).stat().st_size==omitted[name]['bytes'] and digest(run/name)==expected
            continue
        if retained is not None and (run/name).relative_to(ROOT).as_posix() not in retained:
            archive_only.append(name)
            continue
        if digest(run/name)!=expected:raise ValueError(f'Archive hash mismatch: {name}')
        verified+=1
    rows=read('results.json');summary=read('summary.json');status=read('status.json')
    assert status['state']=='complete' and len(rows)==28 and len(status['completed'])==8
    expected_conditions={('video','gaussian_noise'),('video','glass_blur'),('video','fog'),
                         ('audio','gaussian_noise'),('audio','traffic'),('audio','rain')}
    csv_rows=list(csv.DictReader((run/'results.csv').open(encoding='utf-8-sig',newline='')))
    assert len(csv_rows)==len(rows)
    for row,c in zip(rows,csv_rows):
        assert row['samples']=={'ks50':2466,'vggsound':14046}[row['dataset']]
        assert 0<=row['correct']<=row['samples']
        assert abs(100*row['correct']/row['samples']-row['accuracy_percent'])<1e-10
        for key in ['dataset','method','scope']:assert row[key]==c[key]
        for key in ['samples','correct','severity']:assert row[key]==int(c[key])
        assert abs(row['accuracy_percent']-float(c['accuracy_percent']))<1e-10
    for dataset in ['ks50','vggsound']:
        means={}
        for method in ['source','dasp']:
            damaged=[r for r in rows if r['dataset']==dataset and r['method']==method and r['scope']=='single5']
            assert len(damaged)==6 and all(r['severity']==5 for r in damaged)
            assert {next(iter(r['corruption'].items())) for r in damaged}==expected_conditions
            means[method]=sum(r['accuracy_percent'] for r in damaged)/6
            assert abs(means[method]-summary['datasets'][dataset][method+'_corruption_mean'])<1e-10
            clean=[r for r in rows if r['dataset']==dataset and r['method']==method and r['scope']=='clean']
            assert len(clean)==1 and clean[0]['corruption']=={} and clean[0]['severity']==0
            assert abs(clean[0]['accuracy_percent']-summary['datasets'][dataset][method+'_clean'])<1e-10
        assert abs(means['dasp']-means['source']-summary['datasets'][dataset]['gain_percentage_points'])<1e-10
    provenance=read('provenance.json');source_matches=[]
    for name,expected in provenance['code_and_manifest_sha256'].items():
        if name=='prep/run_dual.py':continue
        assert source_hash_matches(ROOT/name,expected),name
        source_matches.append(name)
    for name,expected in provenance['noise_sha256'].items():assert digest(ROOT/name)==expected,name
    return {'archive_files_verified':verified,'publication_omissions':omitted,'historical_files_at_archive_commit':archive_only,'condition_rows_verified':len(rows),
            'historical_source_files_matched':len(source_matches),'noise_assets_matched':len(provenance['noise_sha256']),
            'historical_wrapper_not_in_publication':'prep/run_dual.py',
            'replacement':'experiments/baseline/audio_overlay.py; GPU replay of new runner not yet performed',
            'source_hash_policy':'Exact SHA or LF/CRLF normalization only; archived files require exact bytes',
            'datasets':summary['datasets'],'all_checks_passed':True}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=DEFAULT)
    args=parser.parse_args()
    print(json.dumps(verify(args.results),indent=2))
