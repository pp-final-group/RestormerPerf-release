"""CPU tests: subset pairing/fingerprints/crop policy/metrics/strict checkpoint load.

No CUDA GPU is available in this artifact-building environment; GPU timing must
be run in the user's real GPU environment.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'/'baseline'))
from common import (clean_json,diff_metrics,gt_metrics,list_pairs,preprocess_manifest,
                    sha256_file,subset_fingerprint,build_official_model)
from prepare_gopro import make_subset


class DataAndMetricsTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        for d in ('input','target'):(self.root/'src'/d/'sub').mkdir(parents=True)
        for i in range(3):
            pixels=np.tile(np.arange(120,dtype=np.uint8).reshape(10,12),(6,5))
            rgb=np.stack([pixels,(pixels+3+i)%255,(pixels+6+i)%255],axis=-1)
            sharp=(rgb.astype(np.uint16)+12).clip(0,255).astype(np.uint8)
            Image.fromarray(rgb).save(self.root/'src'/'input'/'sub'/f'{i:03}.png')
            Image.fromarray(sharp).save(self.root/'src'/'target'/'sub'/f'{i:03}.png')

    def tearDown(self):self.tmp.cleanup()

    def test_pairing_manifest_fingerprint_and_resampled_size(self):
        dst=self.root/'out'
        make_subset(self.root/'src',dst,2,[16,32,64],2026,True)
        fps=[]
        for s in (16,32,64):
            root=dst/f'gopro_{s}'; pairs=list_pairs(root)
            self.assertEqual(len(pairs),2)
            manifest=preprocess_manifest(root)
            self.assertEqual({row['id'] for row in manifest['pairs']},{k for k,_,_ in pairs})
            self.assertEqual(manifest['resized_stress_test'],s==64)
            for _,ip,gp in pairs:
                with Image.open(ip) as image:
                    self.assertEqual(image.size,(s,s))
                with Image.open(gp) as image:
                    self.assertEqual(image.size,(s,s))
            fps.append(subset_fingerprint(manifest))
        self.assertEqual(len(set(fps)),3)
        with self.assertRaises(FileExistsError):
            make_subset(self.root/'src',dst,2,[16],2026,True)

    def test_subset_fingerprint_portable(self):
        dst=self.root/'out';make_subset(self.root/'src',dst,1,[16],2026,False)
        manifest=preprocess_manifest(dst/'gopro_16')
        before=subset_fingerprint(manifest)
        manifest['source_root']='/different/machine/folder'
        self.assertEqual(before,subset_fingerprint(manifest))

    def test_refuses_native_crop_larger_than_source(self):
        with self.assertRaises(ValueError):
            make_subset(self.root/'src',self.root/'out',1,[64],2026,False)

    def test_quality_and_error(self):
        x=np.ones((16,16,3),dtype=np.float32)*.5
        scores,_=gt_metrics(x,x)
        self.assertGreater(scores['ssim_u8'],.999)
        self.assertTrue(np.isinf(scores['psnr_u8_db']))
        self.assertIsNone(clean_json(scores)['psnr_u8_db'])
        e=diff_metrics(x,x+.125)
        self.assertAlmostEqual(e['max_abs_error'],.125)
        self.assertAlmostEqual(e['rmse'],.125)

    def test_pair_names_must_match(self):
        (self.root/'src'/'target'/'sub'/'002.png').unlink()
        with self.assertRaises(ValueError):list_pairs(self.root/'src')

    def test_checkpoint_strict_load(self):
        import torch
        arch=self.root/'fake_rest.py'
        arch.write_text('''import torch\nclass Restormer(torch.nn.Module):\n    def __init__(self, **kwargs):\n        super().__init__()\n        self.weight=torch.nn.Parameter(torch.tensor([1.0]))\n    def forward(self, x): return x*self.weight\n''')
        good=self.root/'good.pth'
        torch.save({'params':{'weight':torch.tensor([2.0])}},good)
        m=build_official_model(arch,good,'motion_deblur')
        self.assertEqual(float(m.weight.item()),2.0)
        bad=self.root/'bad.pth'
        torch.save({'params':{'unknown':torch.tensor([2.0])}},bad)
        with self.assertRaises(RuntimeError):build_official_model(arch,bad,'motion_deblur')

if __name__=='__main__':unittest.main()
