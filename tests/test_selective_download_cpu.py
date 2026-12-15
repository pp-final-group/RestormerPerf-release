"""Offline tests of ZIP member matching, paired sampling, reuse, and tampering."""
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
import zipfile
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools' / 'reference'))
from download_gopro_subset import SOURCE, categorize, download_subset


def png_bytes(color):
    buf = io.BytesIO()
    Image.new('RGB',(64,48),color=color).save(buf,format='PNG')
    return buf.getvalue()


class LocalRemoteZip:
    local_zip = None
    opens = 0

    def __init__(self, url):
        assert url == SOURCE
        self.z = zipfile.ZipFile(self.local_zip, 'r')
        type(self).opens += 1

    def __enter__(self):
        return self.z

    def __exit__(self, *args):
        self.z.close()


class TestSelectiveDownload(unittest.TestCase):
    def test_matching_prefers_gamma_and_test_split(self):
        files = [
            'GOPRO_Large/test/GOPR_A/blur/000001.png',
            'GOPRO_Large/test/GOPR_A/blur_gamma/000001.png',
            'GOPRO_Large/test/GOPR_A/sharp/000001.png',
            'GOPRO_Large/train/GOPR_A/blur_gamma/000001.png',
            'GOPRO_Large/train/GOPR_A/sharp/000001.png',
            'GOPRO_Large/test/GOPR_A/blur_gamma/000002.png',
        ]
        pairs = categorize(files)
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs['GOPR_A/000001.png']['input'],files[1])
        self.assertEqual(pairs['GOPR_A/000001.png']['target'],files[2])

    def test_download_24_pairs_reuse_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            local_zip = root / 'test.zip'
            with zipfile.ZipFile(local_zip,'w',zipfile.ZIP_DEFLATED) as z:
                for i in range(40):
                    scene = f'GOPR_{i%5}'
                    filename = f'{i:06d}.png'
                    z.writestr(f'GOPRO_Large/test/{scene}/blur_gamma/{filename}', png_bytes((30,i*4%255,80)))
                    z.writestr(f'GOPRO_Large/test/{scene}/sharp/{filename}', png_bytes((35,i*4%255,80)))
            LocalRemoteZip.local_zip = local_zip
            LocalRemoteZip.opens = 0
            with patch.dict(sys.modules,{'remotezip':types.SimpleNamespace(RemoteZip=LocalRemoteZip)}):
                out = root / 'ref'
                manifest = download_subset(out,24,2026)
                self.assertEqual(len(manifest['pairs']),24)
                self.assertEqual(len(list((out/'input').glob('*.png'))),24)
                self.assertEqual(len(list((out/'target').glob('*.png'))),24)
                self.assertEqual(LocalRemoteZip.opens,1)
                self.assertTrue((out/'selection.json').exists())
                self.assertTrue((out/'source_manifest.json').exists())
                self.assertEqual(download_subset(out,24,2026), manifest)
                self.assertEqual(LocalRemoteZip.opens,1)  # no additional remote access
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    download_subset(out,20,2026)
                victim = next((out/'target').glob('*.png'))
                victim.write_bytes(b'wrong')
                with self.assertRaises(ValueError):
                    download_subset(out,24,2026)

    def test_variant_layout(self):
        result = categorize([
            'dataset/test/blur_gamma/GOPR_A/000001.png',
            'dataset/test/sharp/GOPR_A/000001.png',
        ])
        self.assertEqual(len(result),1)


if __name__ == '__main__':
    unittest.main()
