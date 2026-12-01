import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import knowledge_vision as vision


class KnowledgeVisionTests(TestCase):
    def test_missing_retrieval_model_has_clear_error(self):
        with TemporaryDirectory() as folder, patch.object(vision, 'ASSETS', Path(folder)), patch.object(vision, '_sessions', {}):
            with self.assertRaisesRegex(FileNotFoundError, 'download_detector.py'):
                vision.vision_session(retrieval=True)

    def test_preprocessing_and_batched_normalized_features(self):
        images = [Image.new('RGB', size, 'white') for size in [(300, 100), (100, 300), (1, 1), (80, 81), (224, 224)]]
        session = Mock()
        session.run.side_effect = lambda names, inputs: [np.ones((len(inputs['pixel_values']), 512), np.float32)]
        with patch.object(vision, 'vision_session', return_value=session):
            features = vision.image_features(images)
        self.assertEqual(features.shape, (5, 512))
        np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, rtol=1e-6)
        self.assertEqual(session.run.call_count, 2)
        self.assertEqual(vision.prepare_image(images[0]).shape, (3, 224, 224))
        self.assertEqual(vision.image_features([]).shape, (0, 512))

    def test_content_margin_rejects_clear_negative_but_allows_small_ambiguity(self):
        text = np.eye(9, dtype=np.float32)
        features = np.zeros((3, 9), np.float32)
        features[:, 0] = [.3, .2, .25]
        features[:, 2] = [.2, .3, .26]
        with patch.object(vision.np, 'load', return_value=text):
            np.testing.assert_array_equal(vision.mushroom_like(features), [True, False, True])

    def test_reference_ranking_removes_duplicate_species(self):
        with TemporaryDirectory() as folder:
            assets = Path(folder)
            vectors = np.zeros((4, 384), np.float32)
            vectors[:, :2] = [[1, 0], [.99, .01], [.8, .2], [0, 1]]
            features = np.zeros((2, 384), np.float32)
            features[:, :2] = np.eye(2)
            np.savez_compressed(assets / 'references.npz', vectors=vectors, indices=[0, 0, 1, 2])
            (assets / 'references.json').write_text(json.dumps([{'latin_name': name} for name in ['A', 'B', 'C']]))
            (assets / 'reference_photos.json').write_text(json.dumps([{'image': f'photo-{i}', 'source': 'source'} for i in range(4)]))
            with patch.object(vision, 'ASSETS', assets), patch.object(vision, '_references', None), patch.object(vision, 'image_features', return_value=features):
                result = vision.similar_images([Image.new('RGB', (64, 64))] * 2)
        self.assertEqual([item['latin_name'] for item in result[0]], ['A', 'B', 'C'])
        self.assertEqual(result[1][0]['latin_name'], 'C')
        self.assertEqual(result[1][0]['image'], 'photo-3')
        self.assertEqual(result[0][0]['similarity'], 1)

    def test_retrieval_uses_dino_cls_token(self):
        session = Mock()
        values = np.zeros((1, 257, 384), np.float32)
        values[:, 0, 0] = 2
        values[:, 1:, 1] = 100
        session.run.return_value = [values]
        with patch.object(vision, 'vision_session', return_value=session):
            features = vision.image_features([Image.new('RGB', (200, 100), 'white')], retrieval=True)
        self.assertEqual(features.shape, (1, 384))
        self.assertEqual(features[0, 0], 1)
        self.assertEqual(features[0, 1], 0)
        self.assertEqual(session.run.call_args.args[0], ['last_hidden_state'])
