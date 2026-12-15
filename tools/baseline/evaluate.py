#!/usr/bin/env python3
"""Pretrained Restormer: repeatable model-forward-only latency + image-quality benchmark.

USAGE: python tools/baseline/evaluate.py --arch ... --weights ... --pairs ... --out ...

All I/O, image decoding, H2D copies, padding, output unpadding, quality scoring and
reference-file operations are OUTSIDE model timing. The measured function is model(x)
where x is already CUDA-resident (and padded, if needed). Batch=1.
"""
from __future__ import annotations
import argparse
import csv
import json
import importlib.util
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import (build_official_model,clean_json,diff_metrics,dump_json,gt_metrics,
                    list_pairs,paired_tensor,preprocess_manifest,quantile,sha256_file,source_revision,subset_fingerprint)


def check_args(args):
    if not torch.cuda.is_available():
        raise RuntimeError('This benchmark requires a working NVIDIA CUDA device.')
    if args.warmup < 0 or args.iters < 1 or args.repeats < 1:
        raise ValueError('warmup must be >=0; iters and repeats must be >=1')
    if args.timing_images < 1:
        raise ValueError('--timing-images must be >= 1')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'Output directory must be empty: {args.out}. Never overwrite existing baseline data.')
    if args.backend == 'custom' and not args.adapter:
        raise ValueError('--backend custom requires --adapter path/to/module.py:function')
    if args.save_reference and args.backend != 'eager':
        raise ValueError('Only untouched Eager model may create reference output')
    if args.compare and not (args.compare/'summary.json').is_file():
        raise FileNotFoundError(f'--compare must be an existing baseline output: {args.compare}')


def precision_type(name):
    return {'fp32':torch.float32,'fp16':torch.float16,'bf16':torch.bfloat16}[name]


def configure_torch(seed:int,cudnn_benchmark:bool,tf32:bool):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark=cudnn_benchmark
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=tf32


def benchmark_forward(model,x,warmup,iters,repeats,nvtx=False,timing_details=None):
    """Time individual GPU forwards with CUDA events; wall measures queued inference throughput.

    End-to-end model forward includes every layer and GPU operation in model(x).
    Wall ms/iteration is amortized over a repeated stream of calls, not the CPU
    latency of each single request. Do not confuse wall with GPU event timings.
    """
    with torch.inference_mode():
        for _ in range(warmup): model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        all_ms=[]; batch_wall_ms=[]; unix_windows=[]
        for rep in range(repeats):
            begins=[torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            ends=[torch.cuda.Event(enable_timing=True) for _ in range(iters)]
            torch.cuda.synchronize()
            t0=time.perf_counter()
            if nvtx: torch.cuda.nvtx.range_push(f'restormer_forward_repeat_{rep}')
            try:
                for b,e in zip(begins,ends):
                    b.record()
                    model(x)
                    e.record()
            finally:
                if nvtx: torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            batch_wall_ms.append((time.perf_counter()-t0)*1000.0/iters)
            # additive provenance only: Unix time of this repeat (start back-computed from the
            # perf_counter interval) so GPU clock/power logs can be aligned to the timed window
            unix_windows.append([time.time()-(time.perf_counter()-t0), time.time()])
            all_ms.extend(float(b.elapsed_time(e)) for b,e in zip(begins,ends))
        peak_mib=torch.cuda.max_memory_allocated()/1048576.0
    if timing_details is not None:
        timing_details.update(
            gpu_event_ms=all_ms.copy(),
            wall_amortized_ms_by_repeat=batch_wall_ms,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576.0,
            timed_window_unix_by_repeat=unix_windows,
        )
    all_ms.sort()
    return {'gpu_median_ms':statistics.median(all_ms),
            'gpu_mean_ms':statistics.mean(all_ms),
            'gpu_p95_ms':quantile(all_ms,.95),
            'wall_amortized_median_ms':statistics.median(batch_wall_ms),
            'peak_allocated_mib':peak_mib,
            'gpu_event_samples':len(all_ms)}


def prepare_model(args):
    original=build_official_model(args.arch,args.weights,args.task)
    original=original.to(device='cuda', dtype=precision_type(args.precision)).eval()
    if args.backend=='inductor':
        # No model transformation other than explicitly requested torch.compile.
        return torch.compile(original,mode=args.compile_mode, dynamic=False, fullgraph=False)
    if args.backend=='custom':
        filepath,sep,fname=args.adapter.rpartition(':')
        if not sep or not filepath or not fname:
            raise ValueError('Adapter format: path/to/adapter.py:build_optimized')
        spec=importlib.util.spec_from_file_location('restormer_optimization_adapter',filepath)
        if spec is None or spec.loader is None:
            raise ImportError(f'Unable to load adapter file: {filepath}')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn=getattr(mod,fname)
        model=fn(original)
        if not isinstance(model,torch.nn.Module):
            raise TypeError('Optimization adapter must return an nn.Module')
        return model.eval()
    return original


def run(args):
    check_args(args)
    pairs=list_pairs(args.pairs)
    manifest=preprocess_manifest(args.pairs)
    listed={r['id'] for r in manifest['pairs']}
    found={k for k,_,_ in pairs}
    if listed!=found:
        raise ValueError(f'Manifest pairing mismatch: listed={len(listed)}, found={len(found)}')
    for r in manifest['pairs']:
        i=args.pairs/'input'/r['id']; t=args.pairs/'target'/r['id']
        if sha256_file(i)!=r['input_sha256'] or sha256_file(t)!=r['target_sha256']:
            raise ValueError(f'Image file changed after subset creation: {r["id"]}')
    subset_hash=sha256_file(args.pairs/'manifest.json')
    fingerprint=subset_fingerprint(manifest)
    chk_hash=sha256_file(args.weights)
    arch_hash=sha256_file(args.arch)
    reference_summary=None
    if args.compare:
        reference_summary=json.loads((args.compare/'summary.json').read_text(encoding='utf-8'))
        for field,value in [('checkpoint_sha256',chk_hash),('dataset_fingerprint',fingerprint),
                            ('task',args.task),('precision',args.precision)]:
            if reference_summary[field]!=value:
                raise ValueError(f'Reference mismatch on {field}: {reference_summary[field]} != {value}')
    configure_torch(args.seed,args.cudnn_benchmark,args.tf32)
    args.out.mkdir(parents=True,exist_ok=False) if not args.out.exists() else None
    if args.save_reference: (args.out/'reference').mkdir(exist_ok=True)
    if args.save_predictions: (args.out/'predictions').mkdir(exist_ok=True)
    if args.save_images: (args.out/'restored').mkdir(exist_ok=True)
    if args.timing_details:
        from torch._dynamo.utils import get_compilation_metrics
        setup_start = time.perf_counter()
    model=prepare_model(args)
    if args.timing_details:
        torch.cuda.synchronize()
        model_setup_s = time.perf_counter() - setup_start
    dynamo_first_forward_s = {}
    first_post_compile_s = {}
    env={'gpu_name':torch.cuda.get_device_name(),'compute_capability':torch.cuda.get_device_capability(),
         'pytorch':torch.__version__,'cuda_runtime':torch.version.cuda,
         'cudnn_version':None,
         'driver_reported':torch.cuda.get_device_properties(0).name,
         'python':platform.python_version(),'platform':platform.platform(),
         'git_readonly':source_revision()}
    rows=[]; first_run_s_by_shape={}; compiled_shapes=set(); timed_ids=[]
    timing_details_by_image = {}
    for idx,(rel,ip,gp) in enumerate(pairs):
        x,gt,(h,w)=paired_tensor(ip,gp,precision_type(args.precision),'cuda')
        with torch.inference_mode():
            shape=tuple(x.shape)
            first_shape = shape not in compiled_shapes
            if first_shape:
                if args.timing_details:
                    metrics_before = get_compilation_metrics()
                torch.cuda.synchronize(); t0=time.perf_counter(); _=model(x); torch.cuda.synchronize()
                first_run_s_by_shape[str(shape)]=time.perf_counter()-t0
                compiled_shapes.add(shape)
                if args.timing_details:
                    previous = {id(event) for event in metrics_before}
                    dynamo_first_forward_s[str(shape)] = sum(
                        event.entire_frame_compile_time_s or 0.0
                        for event in get_compilation_metrics() if id(event) not in previous
                    )
                    post_compile_start = time.perf_counter()
            y=model(x)[...,:h,:w]
            if args.timing_details and first_shape:
                torch.cuda.synchronize()
                first_post_compile_s[str(shape)] = time.perf_counter() - post_compile_start
            if not bool(torch.isfinite(y).all()):
                raise ValueError(f'Nonfinite output for {rel}')
            if tuple(y.shape) != (1,3,h,w):
                raise ValueError(f'Unexpected output for {rel}: {tuple(y.shape)}')
            pred=y.detach().float().cpu().numpy()
        out=pred[0].transpose(1,2,0)
        quality,png=gt_metrics(out,gt)
        if args.save_images:
            target_path=args.out/'restored'/rel
            target_path.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(png).save(target_path.with_suffix('.png'))
        if args.save_reference:
            target_path=args.out/'reference'/(rel+'.npy')
            target_path.parent.mkdir(parents=True,exist_ok=True)
            np.save(target_path,pred,allow_pickle=False)
        if args.save_predictions:
            target_path=args.out/'predictions'/(rel+'.npy')
            target_path.parent.mkdir(parents=True,exist_ok=True)
            np.save(target_path,pred,allow_pickle=False)
        err={'max_abs_error':None,'rmse':None}
        if args.compare:
            rp=args.compare/'reference'/(rel+'.npy')
            if not rp.is_file():
                raise FileNotFoundError(f'Missing immutable reference tensor: {rp}')
            ref=np.load(rp,allow_pickle=False)
            err=diff_metrics(pred,ref)
            if args.max_abs_error is not None and err['max_abs_error']>args.max_abs_error:
                raise AssertionError(f'Max abs error exceeded for {rel}: {err}')
            if args.max_rmse is not None and err['rmse']>args.max_rmse:
                raise AssertionError(f'RMSE exceeded for {rel}: {err}')
        # Quality and numerical equivalence are checked for EVERY image. Repeating
        # warmups/timing on every same-shape image is redundant and very expensive.
        do_timing=(not args.skip_timing and idx < args.timing_images)
        if do_timing:
            timed_ids.append(rel)
        timing_details = {} if do_timing and args.timing_details else None
        timing=(benchmark_forward(model,x,args.warmup,args.iters,args.repeats,nvtx=args.nvtx,
                                  timing_details=timing_details)
                if do_timing else
                {k:None for k in ['gpu_median_ms','gpu_mean_ms','gpu_p95_ms','wall_amortized_median_ms','peak_allocated_mib','gpu_event_samples']})
        if timing_details is not None:
            timing_details_by_image[rel] = timing_details
        row={'image':rel,'h':h,'w':w,'padded_h':x.shape[-2],'padded_w':x.shape[-1],
             'timed':do_timing,**quality,**err,**timing}
        rows.append(row)
        gpu_label=(f'{timing["gpu_median_ms"]:.3f}ms' if do_timing else 'quality-only')
        print(f'[{idx+1}/{len(pairs)}] {rel}  GPU={gpu_label} '
              f'PSNR={quality["psnr_u8_db"]:.3f}dB  MaxErr={err["max_abs_error"]}',flush=True)
        del x,y
    def av(field):
        vals=[r[field] for r in rows if r.get(field) is not None]
        return statistics.mean(vals) if vals else None
    def med(field):
        vals=[r[field] for r in rows if r.get(field) is not None]
        return statistics.median(vals) if vals else None
    summary={'schema':'restormer-perf-v1','task':args.task,'backend':args.backend,
             'precision':args.precision,'compile_mode':args.compile_mode if args.backend=='inductor' else None,
             'adapter':args.adapter,
             'checkpoint_sha256':chk_hash,'architecture_sha256':arch_hash,
             'checkpoint_file':str(args.weights.resolve()),'architecture_file':str(args.arch.resolve()),
             'dataset_manifest_sha256':subset_hash,'dataset_fingerprint':fingerprint,
             'dataset':manifest['dataset'],'split':manifest['split'],
             'resized_stress_test':manifest['resized_stress_test'],
             'n_images':len(rows),'image_shapes':sorted(set((r['h'],r['w']) for r in rows)),
             'mean_psnr_u8_db':av('psnr_u8_db'), 'mean_psnr_float_db':av('psnr_float_db'),
             'mean_ssim_u8':av('ssim_u8'), 'image_median_gpu_ms':med('gpu_median_ms'),
             'image_median_wall_amortized_ms':med('wall_amortized_median_ms'),
             'gpu_throughput_images_per_s':(1000.0/med('gpu_median_ms') if med('gpu_median_ms') else None),
             'host_amortized_throughput_images_per_s':(1000.0/med('wall_amortized_median_ms') if med('wall_amortized_median_ms') else None),
             'max_abs_error_vs_reference':max((r['max_abs_error'] for r in rows if r['max_abs_error'] is not None),default=None),
             'max_peak_allocated_mib':max((r['peak_allocated_mib'] for r in rows if r['peak_allocated_mib'] is not None), default=None),
             'warmup':args.warmup,'iters':args.iters,'repeats':args.repeats,'timing_images_requested':args.timing_images,
             'n_timed_images':len(timed_ids),'timed_image_ids':timed_ids,
             'timing_selection':'first N IDs sorted lexicographically; entire fixed subset evaluated for quality',
             'reference_only':args.skip_timing,
             'seed':args.seed,'cudnn_benchmark':args.cudnn_benchmark,'tf32':args.tf32,
             'first_forward_and_compile_s_by_shape':first_run_s_by_shape,
             'timing_scope':'model(x) CUDA events on resident/prepadded input; excludes H2D, decode, pad, output metrics, saving; GPU launch+compute are included',
             'quality_scope':'FP32 output clipped to [0,1], rounded uint8 RGB PSNR/SSIM (skimage implementation); subset is not paper full-test metric',
             'reference_run':str(args.compare.resolve()) if args.compare else None,
             'source_provenance':env}
    with (args.out/'per_image.csv').open('w',newline='',encoding='utf-8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0].keys()));writer.writeheader();writer.writerows(rows)
    if args.timing_details:
        summary['model_setup_s'] = model_setup_s
        summary['dynamo_compile_during_first_forward_s_by_shape'] = dynamo_first_forward_s
        summary['first_post_compile_forward_s_by_shape'] = first_post_compile_s
        summary['max_peak_reserved_mib'] = max(
            (row['peak_reserved_mib'] for row in timing_details_by_image.values()), default=None,
        )
        dump_json(args.out/'timing_samples.json', timing_details_by_image)
    dump_json(args.out/'summary.json',summary)
    dump_json(args.out/'run_config.json',vars(args))
    print(json.dumps(clean_json(summary),ensure_ascii=False,indent=2,default=str),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--task',choices=['motion_deblur'],default='motion_deblur')
    p.add_argument('--pairs',type=Path,required=True,help='Fixed dataset subset: input/, target/, manifest.json')
    p.add_argument('--out',type=Path,required=True,help='New, empty run folder; will never overwrite')
    p.add_argument('--backend',choices=['eager','inductor','custom'],default='eager')
    p.add_argument('--adapter',type=str,default=None,help='Custom backend: module_file.py:function(original_model)->optimized_model')
    p.add_argument('--compile-mode',choices=['default','reduce-overhead','max-autotune'],default='default')
    p.add_argument('--precision',choices=['fp32','fp16','bf16'],default='fp16')
    p.add_argument('--compare',type=Path,help='Output folder with reference/*.npy & summary.json')
    p.add_argument('--save-reference',action='store_true',help='Store raw float32 Eager outputs as immutable ref')
    p.add_argument('--save-predictions',action='store_true',help='Export this run\'s raw NCHW float32 outputs for offline fidelity')
    p.add_argument('--timing-details',action='store_true',help='Save raw CUDA event/host samples and peak reserved MiB')
    p.add_argument('--save-images',action='store_true')
    p.add_argument('--max-abs-error',type=float,default=None,help='Only check when explicitly supplied')
    p.add_argument('--max-rmse',type=float,default=None)
    p.add_argument('--skip-timing',action='store_true',help='Save Eager predictions/GT metrics only; no latency benchmark')
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--iters',type=int,default=50)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--timing-images',type=int,default=2,help='Benchmark first N fixed paired images; still evaluate quality/correctness on all images')
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--cudnn-benchmark',action='store_true',default=False)
    p.add_argument('--tf32',action='store_true',default=False)
    p.add_argument('--nvtx',action='store_true',help='Enable NVTX ranges; alters CPU dispatch overhead')
    a=p.parse_args()
    run(a)

if __name__=='__main__': main()
