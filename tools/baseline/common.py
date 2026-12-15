"""Shared helpers for reproducible paired-data Restormer inference benchmarks.

No model optimization is implemented here. Image decoding/transfer/metrics are
strictly outside timed model.forward() loops.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

import numpy as np
from PIL import Image

SUPPORTED = {'.png', '.jpg', '.jpeg', '.bmp'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fp:
        for buf in iter(lambda: fp.read(4 * 1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def list_pairs(root: Path):
    """Require exact same recursive relative file names, no silent truncation."""
    root = Path(root)
    sources = []
    for dirname in ('input', 'target'):
        folder = root / dirname
        if not folder.is_dir():
            raise FileNotFoundError(f'Expected paired dataset directory: {folder}')
        sources.append({p.relative_to(folder).as_posix(): p for p in folder.rglob('*')
                        if p.is_file() and p.suffix.lower() in SUPPORTED})
    a, b = sources
    if not a or set(a) != set(b):
        raise ValueError(f'Input/target mismatch: input={len(a)}, target={len(b)}, '
                         f'only_input={sorted(set(a)-set(b))[:5]}, '
                         f'only_target={sorted(set(b)-set(a))[:5]}')
    return [(key, a[key], b[key]) for key in sorted(a)]


def read_image_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert('RGB'), dtype=np.uint8, copy=True)


def preprocess_manifest(root: Path) -> dict:
    p = Path(root) / 'manifest.json'
    if not p.is_file():
        raise FileNotFoundError(f'Missing fixed subset manifest: {p}. Run prepare_gopro.py.')
    obj = json.loads(p.read_text(encoding='utf-8'))
    if obj.get('schema') != 'restormer-paired-subset-v1':
        raise ValueError(f'Unknown subset manifest schema: {obj.get("schema")}')
    return obj


def subset_fingerprint(manifest: dict) -> str:
    """Portable fingerprint, independent of absolute source-root paths and host."""
    pairs = sorted(manifest['pairs'], key=lambda r:r['id'])
    data = {'schema':manifest['schema'], 'dataset':manifest['dataset'],
            'split':manifest['split'], 'size':manifest['size'],
            'pairs':[{'id':r['id'],'input_sha256':r['input_sha256'],
                      'target_sha256':r['target_sha256'],
                      'transform':r['transform']} for r in pairs]}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def gt_metrics(pred_hwc_float: np.ndarray, gt_hwc_float: np.ndarray) -> dict:
    """Output quality, clamped, 8-bit rounded (similarly to official saved-image scoring).

    skimage SSIM is not guaranteed bit-identical to MATLAB's ssim().
    """
    p = np.clip(pred_hwc_float.astype(np.float64), 0., 1.)
    t = np.clip(gt_hwc_float.astype(np.float64), 0., 1.)
    if p.shape != t.shape or p.ndim != 3 or p.shape[2] != 3:
        raise ValueError(f'Incorrect RGB prediction/GT shapes: {p.shape}, {t.shape}')
    mse_float = float(np.mean((p - t) ** 2))
    psnr_float = math.inf if mse_float == 0 else -10.0 * math.log10(mse_float)
    p8 = np.rint(p * 255).astype(np.uint8)
    t8 = np.rint(t * 255).astype(np.uint8)
    mse_u8 = float(np.mean((p8.astype(np.float64)-t8.astype(np.float64))**2))
    psnr_u8 = math.inf if mse_u8 == 0 else 10.0 * math.log10(255.0**2/mse_u8)
    from skimage.metrics import structural_similarity as ssim
    ssim_u8 = float(ssim(p8, t8, channel_axis=2, data_range=255))
    return {'psnr_float_db': psnr_float, 'psnr_u8_db': psnr_u8, 'ssim_u8': ssim_u8}, p8


def diff_metrics(y: np.ndarray, ref: np.ndarray) -> dict:
    if y.shape != ref.shape:
        raise ValueError(f'Prediction/reference shape mismatch: {y.shape} vs {ref.shape}')
    err = y.astype(np.float64) - ref.astype(np.float64)
    return {'max_abs_error': float(np.max(np.abs(err))),
            'rmse': float(np.sqrt(np.mean(err**2)))}


def quantile(sorted_samples: list[float], q: float) -> float:
    if not sorted_samples:
        raise ValueError('No samples')
    pos = (len(sorted_samples)-1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return sorted_samples[lo] + (sorted_samples[hi] - sorted_samples[lo]) * (pos-lo)


def clean_json(obj):
    """Turn NaNs/Infinity into null to produce strict standard JSON."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: clean_json(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def dump_json(path: Path, payload: dict):
    Path(path).write_text(json.dumps(clean_json(payload), ensure_ascii=False, indent=2,
                                    sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def source_revision() -> dict:
    """Optional read-only version info; no git mutation or commits."""
    import subprocess
    out = {}
    for key, cmd in [('commit', ['git','rev-parse','HEAD']),
                     ('dirty', ['git','status','--porcelain'])]:
        try:
            val=subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=4).stdout.strip()
            out[key]=bool(val) if key=='dirty' else val
        except Exception:
            out[key]=None
    return out


def build_official_model(arch: Path, weights: Path, task: str):
    """Construct original official model from its unmodified Python source."""
    import runpy
    import torch
    cls = runpy.run_path(str(Path(arch).resolve()))['Restormer']
    model = cls(inp_channels=3, out_channels=3, dim=48,
                num_blocks=[4,6,6,8], num_refinement_blocks=4,
                heads=[1,2,4,8], ffn_expansion_factor=2.66,
                bias=False, LayerNorm_type=('WithBias' if task == 'motion_deblur' else 'BiasFree'),
                dual_pixel_task=False)
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or 'params' not in checkpoint:
        raise ValueError('Expected official Restormer checkpoint with params key; refusing silent fallback.')
    model.load_state_dict(checkpoint['params'], strict=True)
    return model.eval()


def paired_tensor(path_input: Path, path_target: Path, dtype, device):
    import torch
    import torch.nn.functional as F
    raw_x = read_image_rgb(path_input)
    raw_y = read_image_rgb(path_target)
    if raw_x.shape != raw_y.shape:
        raise ValueError(f'Input and GT shapes differ: {path_input} vs {path_target}')
    h, w = raw_x.shape[:2]
    x = torch.from_numpy(raw_x).permute(2,0,1).unsqueeze(0).to(device=device, dtype=dtype).div_(255.)
    y = raw_y.astype(np.float32) / 255.0
    # Official Restormer forward expects dims multiple of 8 after three downsample steps.
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        padding_mode = 'reflect' if ph < h and pw < w else 'replicate'
        x = F.pad(x, (0,pw,0,ph), mode=padding_mode)
    return x, y, (h,w)
