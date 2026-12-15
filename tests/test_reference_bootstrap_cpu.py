"""No network/GPU: download file extraction & reference integrity smoke tests."""
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
import json
from PIL import Image
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'/'reference'))
sys.path.insert(0,str(ROOT/'tools'/'baseline'))
from bootstrap import _extract_once,_prepare_subsets,_safe_extract,_verify_subset

class BootstrapTest(unittest.TestCase):
    def test_extract_and_reuse_subsets(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            src=root/'s'/'test'/'GoPro'
            (src/'input').mkdir(parents=True)
            (src/'target').mkdir()
            for i in range(3):
                arr=np.zeros((48,64,3),dtype=np.uint8)
                arr[:,:,0]=i*40
                Image.fromarray(arr).save(src/'input'/f'{i}.png')
                Image.fromarray(arr).save(src/'target'/f'{i}.png')
            arc=root/'data.zip'
            with zipfile.ZipFile(arc,'w') as z:
                for p in src.rglob('*.png'):z.write(p,arcname=p.relative_to(root/'s'))
            dst=root/'out'/'GoPro_test'
            _extract_once(arc,dst)
            self.assertEqual(len(list((dst/'input').glob('*.png'))),3)
            _extract_once(arc,dst)
            fp=_prepare_subsets(dst,root/'ref',2,2026,[16,32,64])
            self.assertEqual(fp,_prepare_subsets(dst,root/'ref',2,2026,[16,32,64]))
            self.assertNotEqual(fp['16'],fp['64'])
            with self.assertRaises(ValueError):_verify_subset(root/'ref'/'gopro_16',3,16)
    def test_reject_zip_path_traversal(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);arc=root/'evil.zip'
            with zipfile.ZipFile(arc,'w') as z:z.writestr('../escape','bad')
            with zipfile.ZipFile(arc) as z:
                with self.assertRaises(ValueError):_safe_extract(z,root/'dst')

if __name__=='__main__':unittest.main()
