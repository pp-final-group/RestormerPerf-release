"""Offline regression test: selective GoPro references do not require a full ZIP."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

# Load patched verifier while using the existing handoff's shared utilities.
HANDOFF = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HANDOFF / 'tools' / 'baseline'))
sys.path.insert(0, str(HANDOFF / 'tools' / 'reference'))
SPEC = importlib.util.spec_from_file_location('patched_verify_reference', Path(__file__).parents[1] / 'scripts' / 'verify_reference.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
from common import sha256_file

class TestVerificationModes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def make_subset(self):
        source = self.root / 'source_data' / 'GoPro_test'
        for role in ('input', 'target'):
            (source / role).mkdir(parents=True)
            Image.new('RGB', (48, 32), (50, 60, 70)).save(source / role / 'frame.png')
        row = {'id': 'frame.png', 'input_sha256': sha256_file(source / 'input' / 'frame.png'),
               'target_sha256': sha256_file(source / 'target' / 'frame.png')}
        manifest = {'n': 1, 'seed': 2026, 'split': 'test', 'pairs': [row]}
        (source / 'source_manifest.json').write_text(json.dumps(manifest))
        index = {'archive_sha256': None,
                 'subset_source_manifest_sha256': sha256_file(source / 'source_manifest.json'),
                 'num_pairs': 1, 'subset_seed': 2026}
        return source, index

    def test_selective_source_without_zip(self):
        source, index = self.make_subset()
        self.assertFalse((self.root / 'downloads' / 'gopro_test.zip').exists())
        result = MODULE.verify_dataset_origin(self.root, index)
        self.assertIn('1 verified', result)

    def test_detect_changed_original_png(self):
        source, index = self.make_subset()
        Image.new('RGB', (48, 32), (1, 2, 3)).save(source / 'input' / 'frame.png')
        with self.assertRaisesRegex(ValueError, 'missing/modified'):
            MODULE.verify_dataset_origin(self.root, index)

    def test_detect_changed_manifest(self):
        source, index = self.make_subset()
        with (source / 'source_manifest.json').open('a') as fp:
            fp.write(' ')
        with self.assertRaisesRegex(ValueError, 'manifest missing/modified'):
            MODULE.verify_dataset_origin(self.root, index)

    def test_full_zip_mode(self):
        archive = self.root / 'downloads' / 'gopro_test.zip'
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b'test-zip-hash')
        index = {'archive_sha256': sha256_file(archive), 'subset_source_manifest_sha256': None}
        self.assertIn('ZIP', MODULE.verify_dataset_origin(self.root, index))
        archive.unlink()
        with self.assertRaisesRegex(ValueError, 'archive missing/modified'):
            MODULE.verify_dataset_origin(self.root, index)

    def test_reject_unknown_provenance(self):
        with self.assertRaisesRegex(ValueError, 'neither archive nor subset'):
            MODULE.verify_dataset_origin(self.root, {'archive_sha256': None, 'subset_source_manifest_sha256': None})

if __name__ == '__main__':
    unittest.main()
