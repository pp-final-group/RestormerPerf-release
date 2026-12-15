#!/usr/bin/env python3
"""One-time, idempotent GoPro test + official weights + immutable Eager outputs.

Run from project root via: bash scripts/initialize_reference.sh
No optimization code is imported. The archive is not redistributed in the handoff ZIP.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'baseline'))
from common import dump_json, sha256_file, subset_fingerprint, preprocess_manifest
from prepare_gopro import make_subset
from download_gopro_subset import download_subset

GOPRO_TEST_ID = '1k6DTSHu4saUgrGTYkkZXTptILyG9RRll'  # official Restormer download_data.py
WEIGHTS_URL = 'https://github.com/swz30/Restormer/releases/download/v1.0/motion_deblurring.pth'
SOURCE_URLS = {
    'gopro_dataset': 'https://drive.google.com/file/d/' + GOPRO_TEST_ID + '/view',
    'gopro_small_subset_source': 'https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip',
    'pretrained_weights': WEIGHTS_URL,
    'official_download_script': 'https://github.com/swz30/Restormer/blob/main/Motion_Deblurring/download_data.py',
}


def _empty_dir(dst: Path) -> bool:
    return not dst.exists() or (dst.is_dir() and not any(dst.iterdir()))


def _validated_file(dst: Path, min_bytes: int = 1024*1024) -> bool:
    if not dst.is_file():
        return False
    if dst.stat().st_size < min_bytes:
        raise ValueError(f'Existing file seems incomplete/incorrect: {dst} ({dst.stat().st_size} bytes)')
    return True


def _copy_once(src: Path, dst: Path):
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if sha256_file(src) != sha256_file(dst):
            raise FileExistsError(f'{dst} already exists with a different SHA256; will not replace it')
        print(f'[reuse] {dst}', flush=True)
        return
    tmp = dst.with_name(dst.name + '.partial')
    if tmp.exists():
        raise FileExistsError(f'Unexpected partial file {tmp}; inspect before resuming')
    shutil.copyfile(src, tmp)
    tmp.replace(dst)
    print(f'[copied] {src} => {dst}', flush=True)


def _download_gopro(dst: Path):
    if _validated_file(dst):
        if not zipfile.is_zipfile(dst):
            raise ValueError(f'Existing GoPro archive is not a ZIP: {dst}')
        print(f'[reuse] GoPro archive {dst}', flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError as exc:
        raise RuntimeError('GoPro download requires gdown. Install with: python -m pip install gdown') from exc
    tmp = dst.with_name(dst.name + '.partial')
    # File downloads from Google Drive can fail with quota / access restrictions.
    # Never treat an HTML error page as a valid archive.
    print('[download] Official Restormer GoPro test pairs (can be large)', flush=True)
    # gdown 6.x removed the legacy fuzzy= argument; id= is unambiguous.
    got = gdown.download(id=GOPRO_TEST_ID, output=str(tmp), quiet=False)
    if not got or not tmp.exists() or not zipfile.is_zipfile(tmp):
        raise RuntimeError('Google Drive download did not produce a ZIP. Download manually from '+SOURCE_URLS['gopro_dataset']+' and retry with --gopro-zip PATH')
    _validated_file(tmp)
    tmp.replace(dst)


def _download_weights(dst: Path):
    if _validated_file(dst):
        print(f'[reuse] pretrained checkpoint {dst}', flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.partial')
    if tmp.exists():
        raise FileExistsError(f'Incomplete download {tmp}; inspect or remove it before retrying')
    print('[download] Official Restormer motion_deblurring.pth', flush=True)
    try:
        req=urllib.request.Request(WEIGHTS_URL, headers={'User-Agent':'RestormerPerf-reference-bootstrap/1.0'})
        with urllib.request.urlopen(req,timeout=90) as response, tmp.open('wb') as output:
            shutil.copyfileobj(response,output,1024*1024)
        _validated_file(tmp)
        tmp.replace(dst)
    except Exception as exc:
        raise RuntimeError(f'Weight download failed ({exc}). Download from {WEIGHTS_URL} and rerun with --weights-file PATH') from exc


def _safe_extract(z: zipfile.ZipFile, destination: Path):
    base=destination.resolve()
    for member in z.infolist():
        member_path = Path(member.filename)
        if member_path.is_absolute() or '..' in member_path.parts or '\\' in member.filename:
            raise ValueError(f'Unsafe zip member: {member.filename}')
        if (member.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f'Symlink in ZIP is not allowed: {member.filename}')
        target=(destination/member_path).resolve()
        if target!=base and base not in target.parents:
            raise ValueError(f'Unsafe zip member: {member.filename}')
    z.extractall(destination)


def _find_pairs_folder(root: Path) -> Path:
    candidates = [p for p in root.rglob('input') if p.is_dir() and (p.parent/'target').is_dir()]
    scored = [p.parent for p in candidates if 'gopro' in str(p.parent).lower()]
    if len(scored)!=1:
        raise ValueError(f'Expected exactly one GoPro input/target tree in {root}, found {scored}. Inspect the extracted source archive.')
    return scored[0]


def _extract_once(zip_path: Path, source_dir: Path):
    if (source_dir/'input').is_dir() and (source_dir/'target').is_dir():
        print(f'[reuse] extracted GoPro test pairs at {source_dir}', flush=True)
        return
    if not _empty_dir(source_dir):
        raise FileExistsError(f'Partially extracted source dir exists: {source_dir}. Inspect rather than overwrite.')
    source_dir.parent.mkdir(parents=True, exist_ok=True)
    scratch=Path(tempfile.mkdtemp(prefix='.gopro_extract_', dir=source_dir.parent))
    try:
        with zipfile.ZipFile(zip_path) as z: _safe_extract(z,scratch)
        found=_find_pairs_folder(scratch)
        # Copy to a separate staging dir if the nested source needs to be moved.
        candidate=source_dir.with_name(source_dir.name+'.staging')
        if candidate.exists():
            raise FileExistsError(candidate)
        shutil.move(str(found),str(candidate))
        candidate.rename(source_dir)
    finally:
        shutil.rmtree(scratch,ignore_errors=True)
    print(f'[extracted] {source_dir}', flush=True)


def _verify_subset(folder: Path, expected_n: int, size: int):
    m=preprocess_manifest(folder)
    if m['num_pairs']!=expected_n or m['size']!=[size,size]:
        raise ValueError(f'Existing subset does not match request: {folder}')
    if len(m['pairs'])!=expected_n:
        raise ValueError(f'Incomplete subset: {folder}')
    for row in m['pairs']:
        for dir_key, hash_key in [('input','input_sha256'),('target','target_sha256')]:
            fp=folder/dir_key/row['id']
            if not fp.is_file() or sha256_file(fp)!=row[hash_key]:
                raise ValueError(f'Subset altered or incomplete: {fp}')
    return subset_fingerprint(m)


def _prepare_subsets(source: Path, parent: Path, number: int, seed: int, sizes: list[int]):
    if all((parent/f'gopro_{s}'/'manifest.json').is_file() for s in sizes):
        fps={}
        for s in sizes:
            fps[str(s)]=_verify_subset(parent/f'gopro_{s}',number,s)
        print('[reuse] deterministic paired image subsets',flush=True)
        return fps
    if not _empty_dir(parent):
        existing=[p.name for p in parent.iterdir()]
        # refuse changed selections if any generated subset exists
        if any(p.startswith('gopro_') for p in existing):
            raise FileExistsError(f'Incomplete/mixed subsets in {parent}; inspect {existing}, do not regenerate silently')
    make_subset(source,parent,number,sizes,seed,True)
    return {str(s):_verify_subset(parent/f'gopro_{s}',number,s) for s in sizes}


def _reference_run(arch: Path, weights: Path, ref_root: Path, pairs_root: Path, size: int, precision: str, fingerprint: str):
    folder=ref_root / f'gopro_{size}' / f'eager_{precision}'
    if (folder/'summary.json').is_file():
        current=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        if current['dataset_fingerprint']!=fingerprint or current['checkpoint_sha256']!=sha256_file(weights) or current['architecture_sha256']!=sha256_file(arch) or current['precision']!=precision or current['backend']!='eager':
            raise ValueError(f'Existing immutable Eager reference conflicts with current inputs: {folder}')
        expected={p['id'] for p in preprocess_manifest(pairs_root/f'gopro_{size}')['pairs']}
        for image_id in expected:
            if not (folder/'reference'/(image_id+'.npy')).is_file() or not (folder/'restored'/image_id).is_file():
                raise ValueError(f'Incomplete reference images in {folder}')
        print(f'[reuse] immutable Eager predictions {folder}',flush=True)
        return
    if not _empty_dir(folder):
        raise FileExistsError(f'Incomplete reference exists {folder}; inspect before retrying')
    folder.parent.mkdir(parents=True,exist_ok=True)
    temp=folder.parent/f'.{folder.name}.inprogress'
    if temp.exists():
        raise FileExistsError(f'Interrupted prior reference generation: {temp}; inspect before proceeding')
    command=[sys.executable,str(ROOT/'tools/baseline/evaluate.py'),
             '--arch',str(arch),'--weights',str(weights),
             '--pairs',str(pairs_root/f'gopro_{size}'), '--out',str(temp),
             '--precision',precision, '--backend','eager', '--save-reference','--save-images','--skip-timing']
    print('[reference]', ' '.join(command),flush=True)
    subprocess.run(command,cwd=ROOT,check=True)
    temp.rename(folder)
    print(f'[saved] {folder}',flush=True)


def run(a):
    root=(ROOT/a.reference_root).resolve()
    arch=(ROOT/a.arch).resolve()
    if not arch.is_file():
        raise FileNotFoundError(f'Official Restormer architecture missing: {arch}. Run from your clean RestormerPerf repo and pass --arch to the official restormer_arch.py')
    zip_path=root/'downloads'/'gopro_test.zip'
    weights=root/'checkpoints'/'motion_deblurring.pth'
    source=root/'source_data'/'GoPro_test'
    if a.gopro_zip:
        _copy_once(Path(a.gopro_zip).resolve(),zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f'Expected a valid GoPro ZIP: {zip_path}')
        _extract_once(zip_path,source)
    elif a.full_gopro:
        if a.no_download:
            _validated_file(zip_path)
        else:
            _download_gopro(zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f'Expected a valid GoPro ZIP: {zip_path}')
        _extract_once(zip_path,source)
    elif a.no_download:
        if not (source/'input').is_dir() or not (source/'target').is_dir():
            raise FileNotFoundError(f'No cached paired subset at {source}; rerun without --no-download')
    else:
        # DEFAULT: only N paired GoPro test images, not the multi-GB archive.
        download_subset(source, a.n, a.seed)
    if a.weights_file:
        _copy_once(Path(a.weights_file).resolve(),weights)
    elif a.no_download:
        _validated_file(weights)
    else:
        _download_weights(weights)
    data_parent=root/'datasets'
    fps=_prepare_subsets(source,data_parent,a.n,a.seed,a.sizes)
    index_path=root/'reference_index.json'
    index={'schema':'restormer-optimization-reference-v2',
           'official_sources':SOURCE_URLS,'subset_seed':a.seed,'num_pairs':a.n,
           'sizes':a.sizes,'resolution_policy':{'256':'native_center_crop','512':'native_center_crop','1024':'preserve_aspect_short_side_upscale_and_center_crop_stress_not_official'},
           'archive_sha256':sha256_file(zip_path) if zip_path.is_file() else None,
           'subset_source_manifest_sha256':sha256_file(source/'source_manifest.json') if (source/'source_manifest.json').is_file() else None,
           'checkpoint_sha256':sha256_file(weights),
           'architecture_sha256':sha256_file(arch),'dataset_fingerprints':fps,
           'reference_precision':a.precisions,
           'notes':'Eager predictions are saved once, not timed benchmark results. Full GoPro paper quality is NOT measured here.'}
    if index_path.exists():
        old=json.loads(index_path.read_text(encoding='utf-8'))
        # image hashes are appended after first successful reference generation.
        if {k:v for k,v in old.items() if k!='prediction_file_sha256'}!=index:
            raise ValueError(f'Existing reference_index.json conflicts with requested setup: {index_path}. Preserve old immutable reference; do not regenerate in place.')
    for size in a.sizes:
        for precision in a.precisions:
            _reference_run(arch,weights,root/'eager_outputs',data_parent,size,precision,fps[str(size)])
    predicted={}
    for size in a.sizes:
        for precision in a.precisions:
            runroot=root/'eager_outputs'/f'gopro_{size}'/f'eager_{precision}'
            for sub in ('reference','restored'):
                for fp in sorted((runroot/sub).glob('*')):
                    if fp.is_file():
                        predicted[fp.relative_to(root).as_posix()]=sha256_file(fp)
    index['prediction_file_sha256']=predicted
    if index_path.exists():
        old=json.loads(index_path.read_text(encoding='utf-8'))
        if old!=index:
            raise ValueError(f'Existing Eager outputs differ from the saved hashes in {index_path}. Do not overwrite.')
    else:
        dump_json(index_path,index)
    print('\n[SUCCESS] optimization_reference/ ready. All predictions are persistent and reused.')
    print('Next step: bash scripts/run_quick.sh')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch',default='basicsr/models/archs/restormer_arch.py',type=Path)
    p.add_argument('--reference-root',type=Path,default=Path('optimization_reference'))
    p.add_argument('--gopro-zip',type=Path,help='Existing local official test.zip (skip its download)')
    p.add_argument('--weights-file',type=Path,help='Existing local official motion_deblurring.pth')
    p.add_argument('--no-download',action='store_true',help='Use already-populated local archive and checkpoint')
    p.add_argument('--n',type=int,default=24,help='Default selective download: 24 GoPro test input/GT pairs')
    p.add_argument('--full-gopro',action='store_true',help='Download full official GoPro test ZIP (multi-GB, may hit Google Drive quota)')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--sizes',nargs='+',type=int,default=[256,512,1024])
    p.add_argument('--precisions',nargs='+',choices=['fp32','fp16'],default=['fp32','fp16'])
    a=p.parse_args()
    if a.full_gopro and a.gopro_zip:
        p.error('--full-gopro and --gopro-zip are mutually exclusive')
    if len(set(a.sizes))!=len(a.sizes) or len(set(a.precisions))!=len(a.precisions):
        p.error('Duplicate sizes/precisions are not supported')
    run(a)

if __name__=='__main__':
    main()
