#!/usr/bin/env python3
"""Join historical timings with offline FP32 fidelity and paired GT metrics."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

import numpy as np
from skimage.metrics import structural_similarity

from common import dump_json, gt_metrics, read_image_rgb, sha256_file

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = (ROOT / 'optimization_reference').resolve()  # may be a symlink as well
RESULTS = (ROOT / 'optimization_results').resolve()  # resolve: optimization_results may be a symlink (e.g. to /tmp2)
GT_FIELDS = ('psnr_float_db', 'psnr_u8_db', 'ssim_u8')


def repo_rel(path):
    """Repo-relative label for a path, also when optimization_results/ or optimization_reference/
    is a symlink outside the repo (labels stay identical to the non-symlinked layout)."""
    path = Path(path)
    for base, label in ((RESULTS, 'optimization_results'), (REFERENCE, 'optimization_reference')):
        if path.is_relative_to(base):
            return (Path(label) / path.relative_to(base)).as_posix()
    return path.relative_to(ROOT).as_posix()
FIDELITY_FIELDS = ('psnr_vs_fp32_db', 'ssim_vs_fp32', 'max_abs_error_vs_fp32', 'rmse_vs_fp32')
PERFORMANCE_FIELDS = (
    'image_median_gpu_ms', 'image_median_wall_amortized_ms', 'gpu_throughput_images_per_s',
    'host_amortized_throughput_images_per_s', 'max_peak_allocated_mib',
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_prediction(path, size):
    x = np.load(path, allow_pickle=False)
    if x.shape != (1, 3, size, size) or not np.issubdtype(x.dtype, np.floating):
        raise ValueError(f'Expected floating NCHW RGB (1, 3, {size}, {size}): {path}')
    x = x[0].transpose(1, 2, 0).astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite prediction: {path}')
    return x


def fidelity(pred, ref):
    error = pred - ref
    mse = float(np.mean(np.square(error, dtype=np.float64)))
    return dict(zip(FIDELITY_FIELDS, (
        -10.0 * math.log10(mse) if mse else '+inf',
        float(structural_similarity(pred, ref, channel_axis=-1, data_range=1.0)) if mse else 1.0,
        float(np.max(np.abs(error))),
        math.sqrt(mse),
    )))


def load_run(folder, expected, ids):
    summary = read_json(folder / 'summary.json')
    for field, value in expected.items():
        if summary.get(field) != value:
            raise ValueError(f'{folder}: mismatch for {field}, expected {value!r}')
    with (folder / 'per_image.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row['image']: row for row in rows}
    if len(rows) != len(ids) or by_id.keys() != set(ids):
        raise ValueError(f'{folder}: per-image IDs do not match the manifest')
    timed = [row for row in rows if row['timed'] == 'True']
    if [row['image'] for row in timed] != summary['timed_image_ids']:
        raise ValueError(f'{folder}: timed IDs differ between per_image.csv and summary.json')
    if any(int(row['gpu_event_samples']) != summary['iters'] * summary['repeats'] for row in timed):
        raise ValueError(f'{folder}: inconsistent event sample count')
    return summary, by_id, timed


def prediction_source(folder, summary, rows, reference_folders):
    for subdirectory in ('predictions', 'reference'):
        if (folder / subdirectory).is_dir():
            return folder / subdirectory, 'exported NPY'
    same_precision = reference_folders.get(summary['precision'])
    if (summary['backend'] == 'eager' and same_precision and summary['reference_run']
            and Path(summary['reference_run']).resolve() == same_precision
            and all(row['max_abs_error'] and row['rmse']
                    and float(row['max_abs_error']) == float(row['rmse']) == 0.0
                    for row in rows.values())):
        return same_precision / 'reference', 'immutable NPY; recorded per-image MaxErr and RMSE both zero'
    return None, 'missing raw prediction NPYs; GT from historical CSV'


def summarize(rows, size, run, summary, timed, source):
    p95s = [float(row['gpu_p95_ms']) for row in timed]
    record = {
        'size': size, 'variant': run.name, 'run': repo_rel(run),
        'backend': summary['backend'], 'precision': summary['precision'],
        'compile_mode': summary['compile_mode'], 'prediction_source': source,
        'n_images': len(rows), 'n_timed_images': len(timed),
        **{key: summary.get(key) for key in PERFORMANCE_FIELDS},
        'median_image_gpu_p95_ms': statistics.median(p95s) if p95s else None,
        'first_forward_and_compile_s': summary['first_forward_and_compile_s_by_shape'][f'(1, 3, {size}, {size})'],
    }
    for key in (*FIDELITY_FIELDS, *GT_FIELDS, *(f'delta_{k}_vs_fp32' for k in GT_FIELDS)):
        finite = [r[key] for r in rows if isinstance(r[key], (int, float)) and math.isfinite(r[key])]
        record[f'mean_{key}'] = statistics.mean(finite) if finite else None
        if key == 'psnr_vs_fp32_db':
            record['n_finite_psnr_vs_fp32'] = len(finite)
            record['n_inf_psnr_vs_fp32'] = sum(r[key] == '+inf' for r in rows)
            record['min_finite_psnr_vs_fp32_db'] = min(finite, default=None)
        if key == 'ssim_vs_fp32':
            record['min_ssim_vs_fp32'] = min(finite, default=None)
        elif key == 'max_abs_error_vs_fp32':
            record[key] = max(finite, default=None)
        elif key == 'rmse_vs_fp32':
            record['worst_image_rmse_vs_fp32'] = max(finite, default=None)
    return record


def backfill(out, runs, sizes):
    index = read_json(REFERENCE / 'reference_index.json')
    sources = {}

    def hash_source(path):
        key = repo_rel(path)
        if key not in sources:
            sources[key] = sha256_file(path)
        return sources[key]

    for path in (Path(__file__), Path(__file__).with_name('common.py'),
                 ROOT / 'scripts/verify_reference.py', REFERENCE / 'reference_index.json',
                 REFERENCE / 'checkpoints/motion_deblurring.pth',
                 REFERENCE / 'source_data/GoPro_test/source_manifest.json'):
        hash_source(path.resolve())

    records = []
    configs = []
    for size in sizes:
        subset = f'gopro_{size}'
        dataset = REFERENCE / 'datasets' / subset
        manifest_path = dataset / 'manifest.json'
        manifest = read_json(manifest_path)
        ids = sorted(row['id'] for row in manifest['pairs'])
        expected = {
            'schema': 'restormer-perf-v1', 'task': 'motion_deblur',
            'checkpoint_sha256': index['checkpoint_sha256'],
            'architecture_sha256': index['architecture_sha256'],
            'dataset_manifest_sha256': hash_source(manifest_path),
            'dataset_fingerprint': index['dataset_fingerprints'][str(size)],
            'n_images': index['num_pairs'], 'image_shapes': [[size, size]],
            'resized_stress_test': manifest['resized_stress_test'],
        }
        reference_folders = {
            p: REFERENCE / 'eager_outputs' / subset / f'eager_{p}' for p in index['reference_precision']
        }
        inputs = {}
        for rel in ids:
            ref_path = reference_folders['fp32'] / 'reference' / (rel + '.npy')
            gt_path = dataset / 'target' / rel
            hash_source(ref_path)
            hash_source(gt_path)
            ref = load_prediction(ref_path, size)
            gt = read_image_rgb(gt_path).astype(np.float32) / 255.0
            quality, _ = gt_metrics(ref, gt)
            inputs[rel] = (quality, ref_path, gt_path)

        for run in runs:
            folder = run / subset
            if not (folder / 'summary.json').is_file():
                continue
            summary, original_rows, timed = load_run(folder, expected, ids)
            for name in ('summary.json', 'per_image.csv', 'run_config.json'):
                hash_source(folder / name)
            for path in (run / 'experiment_config.json', run / 'status.json',
                         run / 'reproducibility/environment.json', run / 'reproducibility/nvidia_smi.json'):
                if path.is_file():
                    hash_source(path)
            prediction_dir, source = prediction_source(folder, summary, original_rows, reference_folders)
            rows = []
            for rel in ids:
                base_quality, ref_path, gt_path = inputs[rel]
                if prediction_dir is None:
                    quality = {key: float(original_rows[rel][key]) for key in GT_FIELDS}
                    fidelity_scores = dict.fromkeys(FIDELITY_FIELDS)
                else:
                    prediction_path = prediction_dir / (rel + '.npy')
                    hash_source(prediction_path)
                    ref = load_prediction(ref_path, size)
                    pred = ref if prediction_path == ref_path else load_prediction(prediction_path, size)
                    gt = read_image_rgb(gt_path).astype(np.float32) / 255.0
                    quality = base_quality if pred is ref else gt_metrics(pred, gt)[0]
                    fidelity_scores = fidelity(pred, ref)
                delta = {
                    f'delta_{key}_vs_fp32': quality[key] - base_quality[key]
                    if math.isfinite(quality[key]) and math.isfinite(base_quality[key]) else None
                    for key in GT_FIELDS
                }
                rows.append({'image': rel, **fidelity_scores, **quality, **delta})
            write_csv(out / f'{run.name}_{subset}_per_image.csv', rows)
            records.append(summarize(rows, size, run, summary, timed, source))
            configs.append({'run': repo_rel(run), 'size': size,
                            'summary': summary, 'config': read_json(folder / 'run_config.json')})
    if not records:
        raise ValueError('No measured or quality-only summaries matched the requested runs and sizes')
    write_csv(out / 'summary.csv', records)
    dump_json(out / 'summary.json', {'schema': 'restormer-fp32-backfill-v1', 'runs': records, 'configs': configs})
    dump_json(out / 'source_sha256.json', sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True, help='New optimization_results/YYYYMMDD-HHMM/name directory')
    p.add_argument('--run', action='append', type=Path, help='Experiment root containing gopro_SIZE directories; repeatable')
    p.add_argument('--sizes', type=int, nargs='+', choices=(256, 512, 1024), default=(256, 512, 1024))
    args = p.parse_args()
    out = args.out.resolve()
    if out.parent.parent != RESULTS or not re.fullmatch(r'\d{8}-\d{4}', out.parent.name):
        p.error('--out must be under a timestamped group in optimization_results/')
    runs = [path.resolve() for path in (args.run or [
        RESULTS / 'baseline' / name for name in ('eager_fp32', 'eager_fp16', 'inductor_fp16')
    ])]
    if any(not path.is_relative_to(RESULTS) or not path.is_dir() for path in runs):
        p.error('--run must be an existing run directory in optimization_results/')
    if len({path.name for path in runs}) != len(runs):
        p.error('Run names must be unique within the report')
    out.mkdir(parents=True, exist_ok=False)
    for name in ('backfill_fp32.py', 'common.py'):
        shutil.copy2(Path(__file__).with_name(name), out / name)
    dump_json(out / 'protocol.json', {
        'command': [sys.executable, *sys.argv], 'cwd': str(Path.cwd()),
        'python': sys.version, 'numpy': np.__version__, 'scikit_image': version('scikit-image'),
        'pillow': version('Pillow'),
        'fidelity': ('Raw NCHW RGB (1,3,H,W) -> float32 HWC RGB; no clipping or quantization. '
                     'Float32 subtraction; float64 squared error and mean. '
                     'PSNR=-10*log10(MSE), RMSE=sqrt(MSE), MaxErr=max(abs(error)). '
                     'SSIM: skimage, data_range=1.0, channel_axis=-1, default 7x7 uniform window and sample covariance. '
                     'Identical arrays give +inf PSNR, SSIM 1 and errors 0. Finite PSNR mean excludes +inf.'),
        'gt': ('Reuse gt_metrics: clip to [0,1] for float PSNR, np.rint(255*x) for u8 PSNR/SSIM '
               '(skimage, data_range=255). GT RGB PNG converted to float32 / 255. '
               'Without raw NPY, use original GT columns. Delta is per-ID contender minus FP32 Eager.'),
        'timing': ('P95 column is the median of their per-image p95s. '
                   'The original runs did not save raw event samples, so a pooled p95 is unavailable.'),
    })
    for label, command in {
        'git_commit.txt': ['git', 'rev-parse', 'HEAD'],
        'git_status.txt': ['git', 'status', '--short', '--branch'],
        'git_diff.patch': ['git', 'diff', '--binary', 'HEAD'],
        'verify_reference.log': [sys.executable, str(ROOT / 'scripts/verify_reference.py')],
    }.items():
        with (out / label).open('x', encoding='utf-8') as stream:
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    backfill(out, runs, sorted(set(args.sizes)))
    print(out)


if __name__ == '__main__':
    main()
