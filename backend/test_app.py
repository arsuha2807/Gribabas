import asyncio
import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image

import app
from test_image_analysis import scene


class ApiLogicTests(unittest.TestCase):
    def setUp(self):
        for name, effect in [
            ('image_features', lambda images: np.ones((len(images), 512), np.float32)),
            ('mushroom_like', lambda features: np.ones(len(features), bool)),
            ('similar_images', lambda features, **kwargs: [[] for _ in features]),
        ]:
            mock = patch.object(app, name, side_effect=effect)
            mock.start()
            self.addCleanup(mock.stop)
        mask = patch.object(app, 'edge_mask', return_value=None)
        mask.start()
        self.addCleanup(mask.stop)

    def test_batch_matches_objects_and_ids(self):
        model = Mock()
        model.predict.return_value = np.array([[0.8, 0.1, 0.1], [0.1, 0.2, 0.7], [0.1, 0.8, 0.1]])
        found = (scene(3), [(30, 110, 76, 201), (140, 110, 76, 201), (250, 110, 76, 201)], {"original": "photo"}, [], np.ones((3, 512)))
        with patch.object(app, "mobile_model", model), patch.object(app, "find_objects", return_value=found):
            data = app.analyze(scene(3), "mobilenet", "objects")
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["image_size"], [720, 480])
        self.assertEqual([o["id"] for o in data["objects"]], [1, 2, 3])
        self.assertEqual([o["result"] for o in data["objects"]], ["Съедобный", "Ядовитый", "Несъедобный"])
        self.assertIsNone(data["probabilities"])
        model.predict.assert_called_once()
        self.assertEqual(model.predict.call_args.args[0].shape, (3, 224, 224, 3))

    def test_empty_scene_does_not_call_classifier(self):
        model = Mock()
        with patch.object(app, "mobile_model", model), patch.object(app, "find_objects", return_value=(scene(0), [], {"original": "photo"}, [], np.empty((0, 512)))):
            data = app.analyze(scene(0), "mobilenet", "objects")
        self.assertEqual(data["count"], 0)
        self.assertEqual(data["objects"], [])
        model.predict.assert_not_called()

    def test_species_guess_is_first_visual_match_and_preserves_edibility(self):
        model = Mock()
        model.predict.return_value = np.array([[.1, .1, .8]])
        entry = {'latin_name': 'Amanita muscaria', 'russian_name': 'Мухомор красный'}
        with patch.object(app, 'mobile_model', model), patch.object(app, 'similar_images', return_value=[[entry]]):
            data = app.analyze(scene(), 'mobilenet', 'single')
        self.assertEqual(data['objects'][0]['species_guess'], entry)
        self.assertEqual(data['objects'][0]['result'], 'Ядовитый')
        self.assertIsNone(data['objects'][0]['comparison_mask'])
        self.assertFalse(data['objects'][0]['mask_applied'])

    def test_same_accepted_mask_is_used_for_comparison_and_display(self):
        model = Mock()
        model.predict.return_value = np.array([[.1, .1, .8]])
        mask = np.zeros((224, 224), np.uint8)
        mask[30:190, 40:180] = 255
        with patch.object(app, 'mobile_model', model), patch.object(app, 'edge_mask', return_value=mask) as segment, patch.object(
            app, 'similar_images', return_value=[[]]
        ) as compare:
            data = app.analyze(scene(), 'mobilenet', 'single')
        segment.assert_called_once()
        self.assertIs(compare.call_args.kwargs['masks'][0], mask)
        self.assertTrue(data['objects'][0]['mask_applied'])
        self.assertTrue(data['objects'][0]['comparison_mask'].startswith('data:image/png;base64,'))

    def test_single_mode_retains_original_prediction_fields(self):
        model = Mock()
        model.predict.return_value = np.array([[0.2, 0.3, 0.5]])
        with patch.object(app, "densenet_model", model):
            data = app.analyze(Image.new("RGB", (1600, 800), "red"), "densenet", "single")
        self.assertEqual(data["result"], "Ядовитый")
        self.assertEqual(data["probabilities"]["poisonous"], 50)
        self.assertEqual(float(model.predict.call_args.args[0].max()), 255)

    def test_preprocessing_ranges(self):
        image = Image.new("RGB", (300, 200), "white")
        self.assertEqual(float(app.preprocess_image(image).max()), 1)
        self.assertEqual(float(app.preprocess_image(image, True).max()), 255)

    def test_non_mushroom_single_photo_has_warning_and_no_species_suggestions(self):
        model = Mock()
        model.predict.return_value = np.array([[.8, .1, .1]])
        with patch.object(app, 'mobile_model', model), patch.object(app, 'mushroom_like', return_value=np.array([False])):
            result = app.analyze(scene(), 'mobilenet', 'single')
        self.assertTrue(result['warnings'])
        self.assertEqual(result['objects'][0]['similar'], [])
        self.assertIsNone(result['objects'][0]['species_guess'])

    def test_decode_respects_exif_and_pixel_limit(self):
        image = Image.new("RGB", (80, 40), "red")
        exif = image.getexif()
        exif[274] = 6
        output = io.BytesIO()
        image.save(output, format="JPEG", exif=exif)
        self.assertEqual(app.decode_image(output.getvalue()).size, (40, 80))
        with patch.object(app, "MAX_PIXELS", 10), self.assertRaises(HTTPException) as raised:
            app.decode_image(output.getvalue())
        self.assertEqual(raised.exception.status_code, 413)

    def test_upload_error_closes_file(self):
        for content, limit, status in [(b"not an image", 100, 422), (b"123456", 5, 413)]:
            upload = UploadFile(io.BytesIO(content), filename="bad.png")
            with patch.object(app, "MAX_UPLOAD", limit), self.assertRaises(HTTPException) as raised:
                asyncio.run(app.predict(upload, "mobilenet", "single"))
            self.assertEqual(raised.exception.status_code, status)
            self.assertTrue(upload.file.closed)

    def test_missing_model_and_invalid_detection_input(self):
        with patch.object(app, "mobile_model", None), self.assertRaises(HTTPException) as raised:
            app.analyze(scene(), "mobilenet", "objects")
        self.assertEqual(raised.exception.status_code, 503)
        with patch.object(app, "mobile_model", Mock()), self.assertRaises(HTTPException) as raised:
            app.analyze(Image.new("RGB", (10, 10), "white"), "mobilenet", "objects")
        self.assertEqual(raised.exception.status_code, 422)

    def test_missing_detector_returns_service_unavailable(self):
        with patch.object(app, 'mobile_model', Mock()), patch.object(app, 'find_objects', side_effect=FileNotFoundError), self.assertRaises(HTTPException) as raised:
            app.analyze(scene(), 'mobilenet', 'objects')
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
