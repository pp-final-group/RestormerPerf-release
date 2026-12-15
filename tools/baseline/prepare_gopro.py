#!/usr/bin/env python3
"""Create aligned and deterministic 256/512/1024-square subsets from GoPro test pairs.

256 & 512: native same-coordinate crops.
1024: explicitly RESAMPLED stress test; preserve aspect ratio when upscaling,
      then center crop, never claim official / native 1024px quality.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

from PIL import Image
from common import list_pairs, sha256_file, dump_json


def transform_pair(raw_in, raw_gt, size: int, allow_resize: bool):
    with Image.open(raw_in) as xi, Image.open(raw_gt) as yi:
        x = xi.convert('RGB'); y = yi.convert('RGB')
        if x.size != y.size:
            raise ValueError(f'Mismatch between {raw_in} and {raw_gt}: {x.size}, {y.size}')
        orig_w, orig_h = x.size
        resized = False
        if min(orig_w, orig_h) < size:
            if not allow_resize:
                raise ValueError(f'Cannot natively crop {size} from {orig_w}x{orig_h}: {raw_in}. '
                                 'Use --allow-upscale solely for a labeled synthetic stress set.')
            # Uniform scale, preserve aspect ratio, resize BOTH paired images identically.
            scale = size / min(orig_w, orig_h)
            nw, nh = max(size, round(orig_w*scale)), max(size, round(orig_h*scale))
            x = x.resize((nw,nh), Image.Resampling.BICUBIC)
            y = y.resize((nw,nh), Image.Resampling.BICUBIC)
            resized = True
        else:
            nw, nh = orig_w, orig_h
        left, top = (nw-size)//2, (nh-size)//2
        box = (left,top,left+size,top+size)
        x = x.crop(box); y = y.crop(box)
    return x,y,{'original_width':orig_w,'original_height':orig_h,
                'resized_width':nw,'resized_height':nh,'left':left,'top':top,
                'transformed':resized,
                'transform': 'bicubic_upscale_short_side_center_crop' if resized else 'native_center_crop'}


def make_subset(root: Path, out: Path, number: int, sizes: list[int], seed: int, allow_upscale: bool):
    if number < 1 or not sizes or any(k < 8 or k % 8 for k in sizes):
        raise ValueError('n>=1 and sizes positive multiples of 8 required')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite output: {out}')
    all_pairs = list_pairs(root)
    if len(all_pairs) < number:
        raise ValueError(f'Insufficient paired images: have {len(all_pairs)}, need {number}')
    selected = sorted(random.Random(seed).sample(all_pairs, number), key=lambda t:t[0])
    # Fixed source selection for all resolutions, share the same pair IDs.
    for size in sizes:
        dst = out / f'gopro_{size}'
        (dst/'input').mkdir(parents=True,exist_ok=True)
        (dst/'target').mkdir(parents=True,exist_ok=True)
        rows=[]
        for idx,(rel,ip,gp) in enumerate(selected):
            x,y,transform = transform_pair(ip,gp,size,allow_upscale)
            name=f'{idx:03d}_{Path(rel).stem}.png'
            x_path, y_path = dst/'input'/name, dst/'target'/name
            x.save(x_path, format='PNG'); y.save(y_path, format='PNG')
            rows.append({'id':name,'source_relative':rel,'source_input_sha256':sha256_file(ip),
                         'source_target_sha256':sha256_file(gp),
                         'input_sha256':sha256_file(x_path),'target_sha256':sha256_file(y_path),
                         **transform})
        manifest={'schema':'restormer-paired-subset-v1','dataset':'GoPro','split':'test',
                  'source_root':str(root.resolve()),'source_selection_seed':seed,
                  'num_pairs':number,'size':[size,size], 'resized_stress_test':any(r['transformed'] for r in rows),
                  'quality_is_official_benchmark':False,'pairs':rows,
                  'note':'Cropped/resized subset. Not equivalent to full-resolution GoPro paper PSNR.'}
        dump_json(dst/'manifest.json',manifest)
        with (dst/'manifest.csv').open('w',newline='',encoding='utf-8') as fp:
            writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        print(f'Prepared {dst}: {number} pairs, resized={manifest["resized_stress_test"]}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='e.g. Motion_Deblurring/Datasets/test/GoPro')
    p.add_argument('--out',type=Path,default=Path('data/benchmarks'))
    p.add_argument('--n',type=int,default=8)
    p.add_argument('--sizes',nargs='+',type=int,default=[256,512,1024])
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--allow-upscale',action='store_true',help='Allow resampled 1024 square stress set')
    args=p.parse_args()
    make_subset(args.source,args.out,args.n,args.sizes,args.seed,args.allow_upscale)

if __name__=='__main__':
    main()
