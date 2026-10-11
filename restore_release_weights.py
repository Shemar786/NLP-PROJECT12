"""Verify and restore raw or multipart GitHub weight release assets locally."""
import argparse,hashlib,json,shutil
from pathlib import Path

def copy_verified(inputs,target,expected_hash,expected_bytes):
    if target.exists():
        h=hashlib.sha256()
        with target.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        if h.hexdigest()==expected_hash and target.stat().st_size==expected_bytes:return
        raise ValueError('Existing destination differs from manifest: '+str(target))
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+'.partial');h=hashlib.sha256();total=0
    try:
        with temp.open('wb') as out:
            for source in inputs:
                with source.open('rb') as f:
                    for block in iter(lambda:f.read(8*1024*1024),b''):
                        h.update(block);total+=len(block);out.write(block)
        if total!=expected_bytes or h.hexdigest()!=expected_hash:raise ValueError('Weight checksum or byte count mismatch: '+str(target))
        temp.replace(target)
    except BaseException:
        if temp.exists():temp.unlink()
        raise

def main(args):
    source=Path(args.release_dir).expanduser().resolve();out=Path(args.output).expanduser().resolve()
    records=json.loads(Path(args.manifest).expanduser().read_text());records=records['files'] if isinstance(records,dict) else records
    revisions={}
    for r in records:
        repo=r['repo'];revision=r['revision'];folder=out/repo.replace('/','--')
        target=(folder/r['source_path']).resolve()
        if not target.is_relative_to(folder.resolve()):raise ValueError('Unsafe destination path')
        names=r.get('parts',[r['filename']])
        inputs=[(source/n).resolve() for n in names]
        if any(not p.is_relative_to(source) for p in inputs):raise ValueError('Unsafe input path')
        if repo in revisions and revisions[repo]!=revision:raise ValueError('Mixed revisions in one repository')
        revisions[repo]=revision
        copy_verified(inputs,target,r['sha256'],r['bytes'])
        print('Verified',target)
    for repo,revision in revisions.items():
        folder=out/repo.replace('/','--');folder.mkdir(parents=True,exist_ok=True)
        (folder/'download_manifest.json').write_text(json.dumps({'repo':repo,'revision':revision,'files':[r for r in records if r['repo']==repo]},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release-dir',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',default='weights');main(p.parse_args())
