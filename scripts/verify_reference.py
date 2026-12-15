#!/usr/bin/env python3
"""Verify persistent official checkpoint, paired samples and Eager predictions."""
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'/'baseline'))
sys.path.insert(0,str(ROOT/'tools'/'reference'))
from common import sha256_file, list_pairs
from bootstrap import _verify_subset


def verify_dataset_origin(root: Path, m: dict) -> str:
    """Verify either a full GoPro archive or the selective 24-pair source.

    The selective HTTP Range downloader intentionally never creates gopro_test.zip.
    Both provenance modes must have a SHA256 recorded in reference_index.json.
    """
    archive_hash = m.get('archive_sha256')
    subset_hash = m.get('subset_source_manifest_sha256')
    if not archive_hash and not subset_hash:
        raise ValueError('Reference index has neither archive nor subset-source SHA256')

    if archive_hash is not None:
        archive = root / 'downloads' / 'gopro_test.zip'
        if not archive.is_file() or sha256_file(archive) != archive_hash:
            raise ValueError(f'GoPro source archive missing/modified: {archive}')

    if subset_hash is not None:
        source = root / 'source_data' / 'GoPro_test'
        manifest_file = source / 'source_manifest.json'
        if not manifest_file.is_file() or sha256_file(manifest_file) != subset_hash:
            raise ValueError(f'GoPro selective source manifest missing/modified: {manifest_file}')
        manifest = json.loads(manifest_file.read_text(encoding='utf-8'))
        if manifest.get('split') != 'test' or manifest.get('n') != m['num_pairs']:
            raise ValueError('Selective source manifest has wrong split or pair count')
        if manifest.get('seed') != m['subset_seed']:
            raise ValueError('Selective source manifest seed mismatch')
        pairs = manifest.get('pairs')
        if not isinstance(pairs, list) or len(pairs) != m['num_pairs']:
            raise ValueError('Selective source manifest pair count mismatch')
        ids = set()
        for pair in pairs:
            name = pair.get('id')
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise ValueError(f'Unsafe or invalid GoPro source filename: {name!r}')
            if name in ids:
                raise ValueError(f'Duplicate GoPro source filename: {name}')
            ids.add(name)
            for role in ('input', 'target'):
                actual = source / role / name
                expected = pair.get(f'{role}_sha256')
                if not actual.is_file() or not expected or sha256_file(actual) != expected:
                    raise ValueError(f'GoPro source {role} PNG missing/modified: {actual}')
        source_ids = {name for name, _, _ in list_pairs(source)}
        if source_ids != ids:
            raise ValueError('GoPro source files do not match selective source manifest')
        return f'selective test source: {len(ids)} verified input/GT pairs'
    return 'full GoPro source ZIP SHA256 verified'


def verify(root:Path):
    index_path=root/'reference_index.json'
    if not index_path.is_file():
        raise FileNotFoundError('Reference index missing; run bash scripts/initialize_reference.sh')
    m=json.loads(index_path.read_text(encoding='utf-8'))
    ck=root/'checkpoints'/'motion_deblurring.pth'
    if sha256_file(ck)!=m['checkpoint_sha256']:
        raise ValueError('Checkpoint modified')
    provenance=verify_dataset_origin(root,m)
    arch=ROOT/'basicsr/models/archs/restormer_arch.py'
    if arch.is_file() and sha256_file(arch)!=m['architecture_sha256']:
        raise ValueError('Original architecture modified (baseline must stay unchanged)')
    for rel,expected in m.get('prediction_file_sha256',{}).items():
        fp=root/rel
        if not fp.is_file() or sha256_file(fp)!=expected:
            raise ValueError(f'Immutable saved prediction changed: {fp}')
    results=[]
    for size in m['sizes']:
        fp=_verify_subset(root/'datasets'/f'gopro_{size}',m['num_pairs'],size)
        if fp!=m['dataset_fingerprints'][str(size)]:
            raise ValueError(f'Dataset fingerprint mismatch for {size}')
        manifest=json.loads((root/'datasets'/f'gopro_{size}'/'manifest.json').read_text())
        for precision in m['reference_precision']:
            folder=root/'eager_outputs'/f'gopro_{size}'/f'eager_{precision}'
            summary=json.loads((folder/'summary.json').read_text())
            if summary['checkpoint_sha256']!=m['checkpoint_sha256'] or summary['dataset_fingerprint']!=fp:
                raise ValueError(f'Reference summary mismatch: {folder}')
            for row in manifest['pairs']:
                name=row['id']
                if not (folder/'restored'/name).is_file() or not (folder/'reference'/(name+'.npy')).is_file():
                    raise ValueError(f'Reference prediction missing: {folder}, {name}')
            results.append(f'{size} / {precision}: {len(manifest["pairs"])} pairs')
    print('Verified immutable reference:')
    print(provenance)
    print('\n'.join(results))
    return results

if __name__=='__main__':
    verify(ROOT/'optimization_reference')
