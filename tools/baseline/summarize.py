#!/usr/bin/env python3
"""Compare benchmark summary.json files. Speedup reference chosen explicitly."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('runs',type=Path,nargs='+',help='Run directories with summary.json')
    p.add_argument('--ref',type=Path,required=True,help='FP16 Eager baseline run directory')
    a=p.parse_args()
    runs=[(x,json.loads((x/'summary.json').read_text())) for x in a.runs]
    ref=json.loads((a.ref/'summary.json').read_text())
    print('Run'.ljust(47),'GPU ms'.rjust(12),'Speedup'.rjust(11),'PSNR dB'.rjust(11),'SSIM'.rjust(10),'MaxErr'.rjust(12))
    for path,v in runs:
        for k in ('checkpoint_sha256','dataset_fingerprint','precision'):
            if v[k]!=ref[k]:
                print('SKIPPED (not comparable):',path, k)
                break
        else:
            t=v['image_median_gpu_ms'];r=ref['image_median_gpu_ms']
            print(str(path).ljust(47),f'{t:12.3f}',f'{r/t:11.3f}x',
                  f'{v["mean_psnr_u8_db"]:11.3f}',f'{v["mean_ssim_u8"]:10.5f}',
                  str(v['max_abs_error_vs_reference']).rjust(12))
if __name__=='__main__':main()
