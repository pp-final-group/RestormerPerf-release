#!/usr/bin/env python3
"""Profile an ORIGINAL Restormer model's CUDA kernels using torch.profiler.

Creates Chrome trace and aggregated operation breakdown. This is a diagnostic
run and MUST NOT be used as the latency benchmark (profiler changes timings).
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import paired_tensor,list_pairs,preprocess_manifest,build_official_model,dump_json,sha256_file
from evaluate import configure_torch,precision_type,prepare_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arch',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--task',choices=['motion_deblur'],default='motion_deblur')
    p.add_argument('--pairs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--precision',choices=['fp16','fp32'],default='fp16')
    p.add_argument('--backend',choices=['eager','inductor','custom'],default='eager')
    p.add_argument('--adapter',type=str,default=None)
    p.add_argument('--compile-mode',choices=['default','max-autotune','reduce-overhead'],default='default')
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--steps',type=int,default=10)
    a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('Requires a CUDA GPU')
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite {a.out}')
    ps=list_pairs(a.pairs)
    preprocess_manifest(a.pairs)
    configure_torch(2026,False,False)
    m=prepare_model(a)
    x,_,_=paired_tensor(ps[0][1],ps[0][2],precision_type(a.precision),'cuda')
    with torch.inference_mode():
        for _ in range(a.warmup):m(x)
        torch.cuda.synchronize()
    a.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                                    record_shapes=True, profile_memory=True, with_stack=False) as prof:
            for i in range(a.steps):
                torch.cuda.nvtx.range_push('RESTORMER_MODEL_FORWARD')
                try:m(x)
                finally:torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(a.out/'trace.json'))
    (a.out/'ops_by_cuda_time.txt').write_text(
        prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=100),encoding='utf-8')
    (a.out/'ops_by_cpu_time.txt').write_text(
        prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=100),encoding='utf-8')
    try:
        prof.export_memory_timeline(str(a.out/'memory.html'))
    except Exception as e:
        (a.out/'memory_timeline_not_available.txt').write_text(str(e),encoding='utf-8')
    dump_json(a.out/'profile_meta.json',{'backend':a.backend,'precision':a.precision,
        'shape':list(x.shape),'image':ps[0][0],'profiled_steps':a.steps,
        'checkpoint_sha256':sha256_file(a.weights),
        'warning':'torch.profiler perturbs timing. Use evaluate.py for latency results.'})
    print(f'Profile trace saved to {a.out}/trace.json')

if __name__=='__main__':main()
