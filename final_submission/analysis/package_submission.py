#!/usr/bin/env python3
"""Package the report sources and evidence; does not execute experiment code."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parent


def eligible(p):
    return p.is_file() and p.name!='.DS_Store' and '__pycache__' not in p.parts


def main():
    status=json.loads((ROOT/'analysis/submission_validation.json').read_text())
    if status['status']!='passed':
        raise ValueError('Run the static report validator before packaging')
    overleaf=ROOT/'overleaf_upload.zip'
    with zipfile.ZipFile(overleaf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted((ROOT/'overleaf').rglob('*')):
            if eligible(p):z.write(p,p.relative_to(ROOT/'overleaf').as_posix())
    with zipfile.ZipFile(overleaf) as z:
        assert z.testzip() is None
        assert 'main.tex' in z.namelist()
        assert all(name == 'main.tex' or (name.startswith('figures/') and Path(name).suffix in {'.pdf', '.png'}) for name in z.namelist())
        assert not any(name.startswith('/') or '..' in Path(name).parts for name in z.namelist())
        for name in z.namelist():
            assert z.read(name)==(ROOT/'overleaf'/name).read_bytes()
    manifest=ROOT/'SHA256SUMS.txt'
    records=[f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}'
             for p in sorted(ROOT.rglob('*')) if eligible(p) and p!=manifest]
    manifest.write_text('\n'.join(records)+'\n')
    archive=REPO/'deliverables/rlvr_final_submission_20261030.zip'
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(ROOT.rglob('*')):
            if eligible(p):z.write(p,Path(ROOT.name)/p.relative_to(ROOT))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        archived_manifest=z.read('final_submission/SHA256SUMS.txt').decode()
        for line in archived_manifest.splitlines():
            expected,rel=line.split('  ',1)
            assert hashlib.sha256(z.read('final_submission/'+rel)).hexdigest()==expected
    print(json.dumps({'overleaf_zip':str(overleaf),'overleaf_bytes':overleaf.stat().st_size,
                      'complete_zip':str(archive),'complete_bytes':archive.stat().st_size,
                      'checksummed_files':len(records),'zip_crc_and_manifest':'passed'},indent=2))


if __name__=='__main__':main()
