import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import download_detector


class DownloadTests(TestCase):
    def test_checksum_and_existing_file(self):
        content = b'test model'
        expected = hashlib.sha256(content).hexdigest()
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [content]
        with TemporaryDirectory() as folder, patch.object(download_detector, 'MODEL_DIR', Path(folder)), patch.object(download_detector, 'FILES', {'model.onnx': expected}), patch.object(download_detector.requests, 'get', return_value=response) as get:
            download_detector.ensure_detector()
            self.assertEqual((Path(folder) / 'model.onnx').read_bytes(), content)
            download_detector.ensure_detector()
            get.assert_called_once()

    def test_corrupted_download_does_not_replace_existing_model(self):
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b'wrong bytes']
        with TemporaryDirectory() as folder, patch.object(download_detector, 'MODEL_DIR', Path(folder)), patch.object(download_detector, 'FILES', {'model.onnx': '0' * 64}), patch.object(download_detector.requests, 'get', return_value=response):
            target = Path(folder) / 'model.onnx'
            target.write_bytes(b'previous model')
            with self.assertRaises(ValueError):
                download_detector.ensure_detector()
            self.assertEqual(target.read_bytes(), b'previous model')
            self.assertFalse(target.with_suffix('.onnx.part').exists())
