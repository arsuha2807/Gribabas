import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

import image_analysis
from image_analysis import detection_boxes, find_objects


def scene(count=3):
    image = Image.new('RGB', (720, 480), (40, 90, 45))
    draw = ImageDraw.Draw(image)
    for index in range(count):
        x = 30 + index * 110
        draw.rectangle((x + 22, 170, x + 48, 310), fill=(225, 205, 160))
        draw.ellipse((x, 110, x + 75, 205), fill=(145, 80, 38))
    return image


def detections(count=3):
    logits = np.full((count, 256), -12., dtype=np.float32)
    if count:
        logits[:, 1] = 2
    boxes = np.array([[0.15 + i * 0.25, 0.5, 0.15, 0.5] for i in range(count)], dtype=np.float32).reshape(-1, 4)
    return logits, boxes


class DetectionTests(unittest.TestCase):
    def setUp(self):
        features = patch.object(image_analysis, 'image_features', side_effect=lambda images: np.ones((len(images), 512), np.float32))
        accepted = patch.object(image_analysis, 'mushroom_like', side_effect=lambda values: np.ones(len(values), bool))
        features.start()
        accepted.start()
        regions = patch.object(image_analysis, 'search_regions', return_value=[])
        regions.start()
        self.addCleanup(regions.stop)
        self.addCleanup(features.stop)
        self.addCleanup(accepted.stop)

    def test_boxes_are_scaled_clipped_sorted_and_deduplicated(self):
        logits, _ = detections(4)
        boxes = np.array([[.8, .5, .2, .4], [.2, .5, .2, .4], [.2, .5, .2, .4], [0, .5, .2, .4]])
        result, total = detection_boxes(logits, boxes, (1000, 500))
        self.assertEqual(total, 3)
        self.assertEqual(len(result), 3)
        self.assertEqual(result, sorted(result))
        self.assertEqual(result[-1], (700, 150, 200, 200))
        for x, y, w, h in result:
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 1000)
            self.assertLessEqual(y + h, 500)

    def test_low_confidence_and_invalid_boxes_are_rejected(self):
        logits, boxes = detections(4)
        logits[0, 1] = -10
        boxes[1] = [np.nan, 0, 1, 1]
        boxes[2] = [.5, .5, 0, 0]
        logits[3, 1] = np.nan
        self.assertEqual(detection_boxes(logits, boxes, (720, 480)), ([], 0))

    def test_prompt_token_does_not_require_global_argmax(self):
        logits, boxes = detections(1)
        logits[0, 2] = 3
        self.assertEqual(len(detection_boxes(logits, boxes, (720, 480))[0]), 1)

    def test_scene_limit_preserves_total_count_for_warning(self):
        logits, _ = detections(25)
        boxes = np.array([[.02 + i * .035, .5, .02, .3] for i in range(25)])
        found, total = detection_boxes(logits, boxes, (1200, 800))
        self.assertEqual(len(found), 20)
        self.assertEqual(total, 25)

    def test_detector_input_and_results_work_with_any_background(self):
        session = Mock()
        session.get_outputs.return_value = [SimpleNamespace(name='logits'), SimpleNamespace(name='pred_boxes')]
        logits, boxes = detections(3)
        session.run.return_value = [logits[None], boxes[None]]
        for color in ['green', 'brown', 'white']:
            with patch.object(image_analysis, 'detector_session', return_value=session):
                image, found, stages, warnings, features = find_objects(Image.new('RGB', (2000, 1000), color))
            self.assertEqual(image.size, (1200, 600))
            self.assertEqual(len(found), 3)
            self.assertEqual(set(stages), {'original', 'edges', 'annotated'})
            self.assertFalse(warnings)
            tensor = session.run.call_args.args[1]['pixel_values']
            self.assertEqual(tensor.shape, (1, 3, 800, 800))
            self.assertEqual(tensor.dtype, np.float32)
            pixel_mask = session.run.call_args.args[1]['pixel_mask']
            self.assertTrue((pixel_mask[:, :400] == 1).all())
            self.assertTrue((pixel_mask[:, 400:] == 0).all())
            self.assertGreaterEqual(float(tensor.min()), -2.2)
            self.assertLessEqual(float(tensor.max()), 2.7)
            np.testing.assert_array_equal(session.run.call_args.args[1]['input_ids'], [[101, 18565, 1012, 102]])
            self.assertEqual(features.shape, (3, 512))

    def test_empty_detections_and_tiny_photo(self):
        session = Mock()
        session.get_outputs.return_value = [SimpleNamespace(name='logits'), SimpleNamespace(name='pred_boxes')]
        logits, boxes = detections(0)
        session.run.return_value = [logits[None], boxes[None]]
        with patch.object(image_analysis, 'detector_session', return_value=session):
            _, found, _, warnings, _ = find_objects(scene(0))
        self.assertEqual(found, [])
        self.assertTrue(warnings)
        with self.assertRaises(ValueError):
            find_objects(Image.new('RGB', (10, 10), 'red'))

    def test_content_filter_keeps_features_aligned_with_boxes(self):
        session = Mock()
        session.get_outputs.return_value = [SimpleNamespace(name='logits'), SimpleNamespace(name='pred_boxes')]
        logits, boxes = detections(3)
        session.run.return_value = [logits[None], boxes[None]]
        with patch.object(image_analysis, 'detector_session', return_value=session), patch.object(image_analysis, 'mushroom_like', return_value=np.array([True, False, True])):
            _, found, _, warnings, features = find_objects(scene())
        self.assertEqual(len(found), 2)
        self.assertEqual(features.shape, (2, 512))
        self.assertFalse(warnings)

    def test_group_box_is_removed_but_single_large_mushroom_is_kept(self):
        large = (0, 0, 1000, 600)
        a, b = (20, 40, 350, 400), (550, 80, 350, 400)
        found, total = image_analysis.select_boxes([large, a, b], [.99, .9, .8])
        self.assertEqual(found, [a, b])
        self.assertEqual(total, 2)
        self.assertEqual(image_analysis.select_boxes([large, a], [.99, .9])[0], [large, a])

    def test_tile_coordinates_are_translated_and_cut_objects_rejected(self):
        original = (10, 10, 40, 80)
        tile_boxes = [(10, 20, 30, 60), (0, 10, 20, 40)]
        with patch.object(image_analysis, 'search_regions', return_value=[(100, 100, 500, 400)]), patch.object(
            image_analysis, 'detector_candidates', side_effect=[([original, (500, 30, 50, 90)], [.9, .8]), (tile_boxes, [.85, .95])]
        ):
            _, boxes, _, _, _ = find_objects(scene())
        self.assertIn((110, 120, 30, 60), boxes)
        self.assertNotIn((100, 110, 20, 40), boxes)
        self.assertIn(original, boxes)

    def test_scene_box_is_removed_even_when_individual_objects_cover_little_area(self):
        scene_box = (0, 0, 1000, 600)
        a, b = (20, 40, 220, 240), (650, 200, 220, 240)
        found, total = image_analysis.select_boxes([scene_box, a, b], [.99, .9, .8], (1000, 600))
        self.assertEqual(found, [a, b])
        self.assertEqual(total, 2)

    def test_group_rejection_uses_only_candidates_accepted_by_clip(self):
        boxes = [(0, 0, 720, 480), (20, 30, 250, 300), (400, 40, 250, 300)]
        with patch.object(image_analysis, 'detector_candidates', return_value=(boxes, [.99, .9, .8])), patch.object(
            image_analysis, 'mushroom_like', return_value=np.array([True, True, False])
        ):
            _, found, _, _, features = find_objects(scene())
        self.assertIn(boxes[0], found)
        self.assertEqual(len(found), 2)
        self.assertEqual(features.shape, (2, 512))

    def test_zoom_candidates_need_stronger_evidence(self):
        primary = [(10, 10, 40, 80), (500, 30, 50, 90)]
        with patch.object(image_analysis, 'search_regions', return_value=[(100, 100, 500, 400)]), patch.object(
            image_analysis, 'detector_candidates', side_effect=[(primary.copy(), [.9, .8]), ([(10, 20, 30, 60)], [.45])]
        ):
            _, boxes, _, _, _ = find_objects(scene())
        self.assertEqual(boxes, primary)

    def test_individual_prompt_uses_mushroom_token_and_original_coordinates(self):
        session = Mock()
        session.get_outputs.return_value = [SimpleNamespace(name='logits'), SimpleNamespace(name='pred_boxes')]
        logits = np.full((1, 256), -12., np.float32)
        logits[:, 3] = 2
        session.run.return_value = [logits[None], np.array([[[.5, .5, .2, .4]]], np.float32)]
        with patch.object(image_analysis, 'detector_session', return_value=session):
            boxes, _ = image_analysis.detector_candidates(Image.new('RGB', (1000, 500)), individual=True)
        x, y, width, height = boxes[0]
        self.assertLessEqual(abs(x - 400), 1)
        self.assertLessEqual(abs(y - 150), 1)
        self.assertLessEqual(abs(width - 200), 2)
        self.assertLessEqual(abs(height - 200), 2)
        np.testing.assert_array_equal(session.run.call_args.args[1]['input_ids'], [[101, 1037, 2309, 18565, 1012, 102]])

    def test_compressed_photo_weak_detection_is_kept_only_with_independent_support(self):
        weak = (110, 120, 30, 60)
        primary = (10, 10, 40, 80)
        with patch.object(image_analysis, 'search_regions', return_value=[(100, 100, 500, 400)]), patch.object(
            image_analysis, 'detector_candidates', side_effect=[([primary, weak], [.9, .38]), ([(10, 20, 30, 60)], [.46])]
        ):
            _, boxes, _, _, _ = find_objects(scene())
        self.assertIn(weak, boxes)
        boxes, _ = image_analysis.supported_candidates([primary, weak], [.9, .38], [0, 0])
        self.assertEqual(boxes, [primary])

    def test_duplicate_predictions_in_one_view_do_not_count_as_support(self):
        box = (100, 100, 50, 80)
        self.assertEqual(image_analysis.supported_candidates([box, box], [.38, .39], [0, 0]), ([], []))
        self.assertEqual(image_analysis.supported_candidates([box], [.55], [1]), ([], []))


if __name__ == '__main__':
    unittest.main()
