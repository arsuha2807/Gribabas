"""Автоматический поиск грибов Grounding DINO, локальный ONNX."""

import base64
import io
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image
from knowledge_vision import image_features, mushroom_like

MODEL_DIR = Path(__file__).resolve().parent / 'Detector' / 'Grounding'
_session = None
_session_lock = Lock()
DETECTION_THRESHOLD = 0.40


def encode_image(image, max_size=1200, mask=False):
    image = image.copy()
    image.thumbnail((max_size, max_size))
    output = io.BytesIO()
    image.save(output, format='PNG' if mask else 'JPEG', **({} if mask else {'quality': 85}))
    mime = 'png' if mask else 'jpeg'
    return f'data:image/{mime};base64,' + base64.b64encode(output.getvalue()).decode('ascii')


def detector_session():
    global _session
    with _session_lock:
        if _session is None:
            import onnxruntime as ort
            if not (MODEL_DIR / 'model_quantized.onnx').is_file():
                raise RuntimeError('Модель поиска грибов отсутствует. Запустите backend/download_detector.py.')
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            _session = ort.InferenceSession(str(MODEL_DIR / 'model_quantized.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    return _session


def detection_boxes(logits, predicted_boxes, image_size, mushroom_id=1):
    """Нормализованные cx,cy,w,h → рамки фотографии; фильтрация класса и дублей."""
    width, height = image_size
    scores = 1 / (1 + np.exp(-np.clip(logits[:, mushroom_id], -80, 80)))
    candidates = []
    confidences = []
    # Оценка текстового токена mushroom, а не argmax по всем токенам запроса.
    for box, score in zip(predicted_boxes, scores):
        if not np.isfinite(score) or score < DETECTION_THRESHOLD or not np.isfinite(box).all():
            continue
        cx, cy, bw, bh = box
        left = int(np.floor(np.clip((cx - bw / 2) * width, 0, width)))
        top = int(np.floor(np.clip((cy - bh / 2) * height, 0, height)))
        right = int(np.ceil(np.clip((cx + bw / 2) * width, 0, width)))
        bottom = int(np.ceil(np.clip((cy + bh / 2) * height, 0, height)))
        if right - left < 2 or bottom - top < 2:
            continue
        candidates.append((left, top, right - left, bottom - top))
        confidences.append(float(score))
    if not candidates:
        return [], 0
    indices = np.asarray(cv2.dnn.NMSBoxes(candidates, confidences, DETECTION_THRESHOLD, 0.5)).reshape(-1)
    # Ограничиваем число кандидатов, чтобы не перегружать классификатор.
    boxes = [candidates[int(index)] for index in indices[:20]]
    return sorted(boxes, key=lambda box: (box[0], box[1])), len(indices)


def crop_object(image, box):
    x, y, width, height = box
    padding = max(4, round(max(width, height) * .04))
    return image.crop((max(0, x - padding), max(0, y - padding), min(image.width, x + width + padding), min(image.height, y + height + padding)))


def find_objects(image):
    image = image.copy()
    image.thumbnail((1200, 1200))
    if min(image.size) < 64:
        raise ValueError('Для поиска грибов нужно изображение не менее 64 × 64 пикселей.')
    tensor = np.asarray(image.resize((800, 800), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    tensor = (tensor - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
    # BERT tokenizer закреплённой модели: [CLS] mushroom . [SEP]. Только одна фраза.
    ids = np.array([[101, 18565, 1012, 102]], dtype=np.int64)
    inputs = {
        'pixel_values': tensor, 'input_ids': ids,
        'token_type_ids': np.zeros_like(ids), 'attention_mask': np.ones_like(ids),
        'pixel_mask': np.ones((1, 800, 800), dtype=np.int64),
    }
    session = detector_session()
    outputs = dict(zip([output.name for output in session.get_outputs()], session.run(None, inputs)))
    boxes, total = detection_boxes(outputs['logits'][0], outputs['pred_boxes'][0], image.size)
    features = image_features([crop_object(image, box) for box in boxes])
    keep = mushroom_like(features) if boxes else np.zeros(0, dtype=bool)
    boxes = [box for box, accepted in zip(boxes, keep) if accepted]
    features = features[keep]
    warnings = []
    if not boxes:
        warnings.append('Не удалось уверенно выделить грибы. Это не доказывает их отсутствие на фотографии; можно проверить снимок в режиме целого фото.')
    if total > 20:
        warnings.append(f'Найдено {total} кандидатов; проверены первые 20 по уверенности.')
    rgb = np.asarray(image)
    annotated = rgb.copy()
    for index, (x, y, width, height) in enumerate(boxes, 1):
        cv2.rectangle(annotated, (x, y), (x + width - 1, y + height - 1), (255, 215, 64), 3)
        cv2.rectangle(annotated, (x, y), (min(image.width - 1, x + 32), min(image.height - 1, y + 28)), (255, 215, 64), -1)
        cv2.putText(annotated, str(index), (x + 8, y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0), 70, 150)
    return image, boxes, {
        'original': encode_image(image),
        'edges': encode_image(Image.fromarray(edges), mask=True),
        'annotated': encode_image(Image.fromarray(annotated)),
    }, warnings, features
