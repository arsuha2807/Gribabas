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
            np.savez_compressed(assets / 'references.npz', vectors=vectors, local_vectors=vectors, indices=[0, 0, 1, 2],
                                mask_valid=np.ones(4, bool), mask_version=vision.MASK_VERSION)
            (assets / 'references.json').write_text(json.dumps([{'latin_name': name} for name in ['A', 'B', 'C']]))
            (assets / 'reference_photos.json').write_text(json.dumps([{'image': f'photo-{i}', 'source': 'source'} for i in range(4)]))
            with patch.object(vision, 'ASSETS', assets), patch.object(vision, '_references', None), patch.object(vision, 'retrieval_descriptors', return_value=(features, features, np.ones(2, bool))):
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

    def test_mask_changes_local_features_without_changing_cls(self):
        session = Mock()
        tokens = np.zeros((1, 257, 384), np.float32)
        tokens[:, 0, 2] = 1
        tokens[:, 1:129, 0] = 1
        tokens[:, 129:, 1] = 1
        session.run.return_value = [tokens]
        top = np.zeros((224, 224), np.uint8)
        top[:112] = 255
        with patch.object(vision, 'vision_session', return_value=session):
            with patch.object(vision, 'edge_mask', return_value=top):
                cls_a, local_a, valid_a = vision.retrieval_descriptors([Image.new('RGB', (224, 224))])
            with patch.object(vision, 'edge_mask', return_value=255 - top):
                cls_b, local_b, valid_b = vision.retrieval_descriptors([Image.new('RGB', (224, 224))])
        np.testing.assert_array_equal(cls_a, cls_b)
        self.assertGreater(local_a[0, 0], local_a[0, 1])
        self.assertGreater(local_b[0, 1], local_b[0, 0])
        np.testing.assert_allclose(np.linalg.norm(local_a, axis=1), 1)
        self.assertTrue(valid_a[0] and valid_b[0])

    def test_edge_mask_has_safe_fallback_and_finds_closed_shape(self):
        from PIL import ImageDraw
        empty = Image.new('RGB', (224, 224), 'black')
        self.assertIsNone(vision.edge_mask(empty))
        ImageDraw.Draw(empty).ellipse((40, 40, 180, 180), fill='white')
        mask = vision.edge_mask(empty)
        self.assertIsNotNone(mask)
        self.assertEqual(mask[110, 110], 255)
        self.assertEqual(mask[0, 0], 0)

    def test_local_evidence_reranks_alternatives_and_preserves_primary(self):
        with TemporaryDirectory() as folder:
            assets = Path(folder)
            vectors = np.zeros((4, 384), np.float32)
            vectors[:, 0] = [1, .9, .89, .88]
            local = np.zeros_like(vectors)
            local[:, 0] = [0, 0, 0, 1]
            query = np.zeros((1, 384), np.float32)
            query[0, 0] = 1
            np.savez_compressed(assets / 'references.npz', vectors=vectors, local_vectors=local, indices=range(4),
                                mask_valid=np.ones(4, bool), mask_version=vision.MASK_VERSION)
            (assets / 'references.json').write_text(json.dumps([{'latin_name': name} for name in ['A', 'B', 'C', 'D']]))
            (assets / 'reference_photos.json').write_text(json.dumps([{'image': str(i), 'source': 'source'} for i in range(4)]))
            with patch.object(vision, 'ASSETS', assets), patch.object(vision, '_references', None), patch.object(vision, 'retrieval_descriptors') as descriptors:
                descriptors.return_value = (query, query, np.ones(1, bool))
                result = vision.similar_images([Image.new('RGB', (224, 224))])
                descriptors.return_value = (query, query * 100, np.zeros(1, bool))
                rejected = vision.similar_images([Image.new('RGB', (224, 224))])
                self.assertEqual([entry['latin_name'] for entry in rejected[0]], ['A', 'B', 'C'])
                np.testing.assert_allclose([entry['similarity'] for entry in rejected[0]], [1, .9, .89])
                vision._references[2][:] = False
                descriptors.return_value = (query, query * 100, np.ones(1, bool))
                rejected_references = vision.similar_images([Image.new('RGB', (224, 224))])
                self.assertEqual(rejected_references, rejected)
        self.assertEqual([entry['latin_name'] for entry in result[0]], ['A', 'D', 'B'])

    def test_failed_mask_produces_no_local_descriptor(self):
        session = Mock()
        session.run.return_value = [np.ones((1, 257, 384), np.float32)]
        with patch.object(vision, 'vision_session', return_value=session):
            _, local, valid = vision.retrieval_descriptors([Image.new('RGB', (224, 224))], masks=[None])
        self.assertFalse(valid[0])
        self.assertFalse(local.any())

    def test_thin_lines_are_not_accepted_as_object_mask(self):
        from PIL import ImageDraw
        image = Image.new('RGB', (224, 224), 'black')
        ImageDraw.Draw(image).rectangle((30, 30, 190, 190), fill='white')
        def line_only(rgb, labels, *args):
            labels[:] = vision.cv2.GC_BGD
            labels[110:113, 30:190] = vision.cv2.GC_FGD
        with patch.object(vision.cv2, 'grabCut', side_effect=line_only):
            self.assertIsNone(vision.edge_mask(image))

    def test_unstable_segmentation_is_rejected(self):
        from PIL import ImageDraw
        image = Image.new('RGB', (224, 224), 'black')
        ImageDraw.Draw(image).ellipse((30, 30, 190, 190), fill='white')
        calls = []
        def unstable(rgb, labels, *args):
            labels[:] = vision.cv2.GC_BGD
            if not calls:
                labels[30:130, 30:130] = vision.cv2.GC_FGD
            else:
                labels[90:190, 90:190] = vision.cv2.GC_FGD
            calls.append(True)
        with patch.object(vision.cv2, 'grabCut', side_effect=unstable):
            self.assertIsNone(vision.edge_mask(image))

    def test_full_white_segmentation_is_rejected(self):
        from PIL import ImageDraw
        image = Image.new('RGB', (224, 224), 'black')
        ImageDraw.Draw(image).ellipse((30, 30, 190, 190), fill='white')
        def all_foreground(rgb, labels, *args):
            labels[:] = vision.cv2.GC_FGD
        with patch.object(vision.cv2, 'grabCut', side_effect=all_foreground):
            self.assertIsNone(vision.edge_mask(image))

    def test_old_mask_index_is_rejected(self):
        with TemporaryDirectory() as folder:
            assets = Path(folder)
            vectors = np.zeros((1, 384), np.float32)
            np.savez_compressed(assets / 'references.npz', vectors=vectors, local_vectors=vectors, indices=[0],
                                mask_valid=np.ones(1, bool), mask_version=vision.MASK_VERSION - 1)
            with patch.object(vision, 'ASSETS', assets), patch.object(vision, '_references', None):
                with self.assertRaisesRegex(RuntimeError, 'устарел'):
                    vision.similar_images([Image.new('RGB', (224, 224))], masks=[None])
