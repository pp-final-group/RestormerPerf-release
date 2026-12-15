#!/usr/bin/env python3
"""Download ONLY N GoPro test blur_gamma/sharp pairs using HTTP Range ZIP reads.

Official GoPro dataset creator's Hugging Face mirror contains a large ZIP. The
RemoteZip library reads the ZIP central directory and selected members through
HTTP byte ranges. It must not silently fall back to a full archive download.

This is a technical convenience sample; NOT a substitute for the official 1111
pair GoPro paper metric. Output is reusable by RestormerPerf bootstrap.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from PIL import Image

SOURCE = 'https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip'
SOURCE_PAGE = 'https://seungjunnah.github.io/Datasets/gopro.html'


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def categorize(names: list[str]) -> dict[str, dict[str, str]]:
    """Match raw archive entries by original GoPro test scene/frame identity."""
    groups: dict[str, dict[str, tuple[int, str]]] = {}
    for name in sorted(names):
        if not name.lower().endswith('.png'):
            continue
        parts = Path(name.replace('\\', '/')).parts
        lowered = [p.lower() for p in parts]
        if 'test' not in lowered:
            continue
        # Use gamma-corrected blurry frames, NOT blur (linear CRF) when possible.
        candidates = {'blur_gamma': ('input', 0), 'input': ('input', 1),
                      'blur': ('input', 2), 'sharp': ('target', 0),
                      'target': ('target', 1)}
        markers = [(i, candidates[p]) for i, p in enumerate(lowered) if p in candidates]
        if len(markers) != 1:
            continue
        index, (role, priority) = markers[0]
        test_index = lowered.index('test')
        if index <= test_index:
            continue
        # Normalize both layouts: test/SCENE/blur_gamma/FRAME.png and
        # test/blur_gamma/SCENE/FRAME.png. A flat test/input/NAME.png is valid.
        rel = parts[test_index + 1:index] + parts[index + 1:]
        if not rel:
            continue
        key = '/'.join(rel)
        current = groups.setdefault(key, {})
        if role not in current or priority < current[role][0]:
            current[role] = (priority, name)
    return {k: {role: val[1] for role, val in v.items()}
            for k, v in groups.items() if set(v) == {'input', 'target'}}


def verify_png(path: Path):
    if not path.is_file() or path.stat().st_size < 24:
        raise ValueError(f'Missing or too small PNG: {path}')
    with Image.open(path) as im:
        if im.format != 'PNG':
            raise ValueError(f'Not a PNG: {path}')
        im.verify()


def verify_existing(out: Path, manifest: dict, n: int, seed: int) -> bool:
    if manifest.get('n') != n or manifest.get('seed') != seed or manifest.get('source_url') != SOURCE:
        raise ValueError(f'Existing {out}/source_manifest.json is incompatible with requested --n/--seed/source')
    if len(manifest.get('pairs', [])) != n:
        raise ValueError(f'Existing manifest pair count mismatch: {out}')
    for item in manifest['pairs']:
        for role in ('input', 'target'):
            fp = out / role / item['id']
            verify_png(fp)
            if digest(fp) != item[f'{role}_sha256']:
                raise ValueError(f'Existing reference has changed; refusing to overwrite {fp}')
    return True


def download_subset(out: Path, n: int = 24, seed: int = 2026, url: str = SOURCE) -> dict:
    if n < 1 or n > 1111:
        raise ValueError('n must be between 1 and 1111 (GoPro test split)')
    if url != SOURCE:
        raise ValueError('Only the recorded official author mirror URL is supported')
    out = Path(out)
    manifest_path = out / 'source_manifest.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if verify_existing(out, manifest, n, seed):
            print(f'[reuse] {n} paired GoPro test images already saved at {out}', flush=True)
            return manifest
    # The selection manifest persists across partial network failures; recover
    # without randomizing the sample or deleting previously downloaded PNGs.
    selection_path = out / 'selection.json'
    selection = None
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding='utf-8'))
        if selection.get('n') != n or selection.get('seed') != seed or selection.get('source_url') != url:
            raise ValueError(f'Conflicting selection manifest: {selection_path}')

    try:
        from remotezip import RemoteZip
    except ImportError as e:
        raise RuntimeError('Install remotezip first: python -m pip install remotezip') from e

    print(f'[range-zip] Accessing central directory of {SOURCE} (no full ZIP download)', flush=True)
    try:
        with RemoteZip(url) as z:
            if selection is None:
                pairs = categorize(z.namelist())
                if len(pairs) < n:
                    raise RuntimeError(f'Found only {len(pairs)} test blur/sharp pairs, need {n}. '
                                       'Review ZIP naming before proceeding.')
                chosen = sorted(random.Random(seed).sample(sorted(pairs), n))
                selection = {'source_url': url, 'source_page': SOURCE_PAGE,
                             'seed': seed, 'n': n,
                             'selected': [dict(key=k, **pairs[k]) for k in chosen]}
                out.mkdir(parents=True, exist_ok=True)
                selection_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
            result = []
            for i, pair in enumerate(selection['selected']):
                # Unique stable filenames for both paired images.
                rel = Path(pair['key'])
                scene = '_'.join(rel.parts[:-1]) or 'scene'
                safe_scene = ''.join(c if c.isalnum() or c in '_-' else '_' for c in scene)
                filename = f'{i:03d}_{safe_scene}_{rel.name}'
                if len(filename) > 200:
                    raise ValueError(f'Overlong filename from ZIP: {pair["key"]}')
                rec = {'id': filename, 'original_key': pair['key'],
                       'input_member': pair['input'], 'target_member': pair['target']}
                for role in ('input','target'):
                    path = out / role / filename
                    if path.exists():
                        verify_png(path)
                        print(f'[reuse] {role}/{filename}', flush=True)
                    else:
                        path.parent.mkdir(parents=True,exist_ok=True)
                        tmp = path.with_name(path.name + '.partial')
                        if tmp.exists():
                            tmp.unlink()  # this is an interrupted download, never a validated PNG
                        print(f'[download] pair {i+1}/{n}: {role} (one PNG only)', flush=True)
                        try:
                            with z.open(pair[role]) as src, tmp.open('wb') as dst:
                                while True:
                                    chunk = src.read(1 << 20)
                                    if not chunk:
                                        break
                                    dst.write(chunk)
                            verify_png(tmp)
                            tmp.replace(path)
                        finally:
                            if tmp.exists():
                                tmp.unlink()
                    rec[f'{role}_sha256'] = digest(path)
                # Both same-shaped PNGs are required for a real paired sample.
                with Image.open(out / 'input' / filename) as a, Image.open(out / 'target' / filename) as b:
                    if a.size != b.size:
                        raise ValueError(f'Input/target have different dimensions: {filename}: {a.size} vs {b.size}')
                    rec['width'], rec['height'] = a.size
                result.append(rec)
    except Exception as exc:
        raise RuntimeError(
            f'Selective ZIP download failed: {exc}. The server must support HTTP Range. '
            f'Already completed PNGs are kept in {out}; retry the same command to resume. '
            'No full-dataset fallback is attempted.'
        ) from exc
    manifest = {'schema':'restormer-gopro-subset-range-v1',
                'dataset':'GOPRO_Large', 'split':'test', 'n':n, 'seed':seed,
                'source_url':url, 'source_page':SOURCE_PAGE, 'pairs':result}
    manifest_path.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'[saved] {n} paired GoPro test images => {out}', flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path, default=Path('optimization_reference/source_data/GoPro_test'))
    p.add_argument('--n',type=int,default=24,help='Number of paired test samples; 24 pairs = 48 raw PNG files')
    p.add_argument('--seed',type=int,default=2026)
    args = p.parse_args()
    download_subset(args.out, args.n, args.seed)

if __name__ == '__main__':
    main()
