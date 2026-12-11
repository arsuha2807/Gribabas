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
PROPOSAL_THRESHOLD = 0.35
TILE_DETECTION_THRESHOLD = 0.50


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
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
            _session = ort.InferenceSession(str(MODEL_DIR / 'model_quantized.onnx'), sess_options=options, providers=['CPUExecutionProvider'])
    return _session


def detection_candidates(logits, predicted_boxes, image_size, mushroom_id=1, threshold=DETECTION_THRESHOLD):
    """Нормализованные cx,cy,w,h → рамки фотографии; фильтрация оценок и координат."""
    width, height = image_size
    scores = 1 / (1 + np.exp(-np.clip(logits[:, mushroom_id], -80, 80)))
    candidates = []
    confidences = []
    # Оценка текстового токена mushroom, а не argmax по всем токенам запроса.
    for box, score in zip(predicted_boxes, scores):
        if not np.isfinite(score) or score < threshold or not np.isfinite(box).all():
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
    return candidates, confidences


def intersection(a, b):
    return max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))


def nms_boxes(candidates, confidences):
    if not candidates:
        return []
    indices = np.asarray(cv2.dnn.NMSBoxes(candidates, confidences, PROPOSAL_THRESHOLD, .5)).reshape(-1)
    return [candidates[int(index)] for index in indices]


def individual_boxes(boxes, image_size=None):
    selected = []
    for parent in boxes:
        area = parent[2] * parent[3]
        children = [box for box in boxes if box[2] * box[3] < .6 * area and intersection(parent, box) > .85 * box[2] * box[3]]
        coverage = .15 if image_size and area > .85 * image_size[0] * image_size[1] else .25
        group = False
        for i, a in enumerate(children):
            for b in children[i + 1:]:
                combined = a[2] * a[3] + b[2] * b[3]
                overlap = intersection(a, b)
                if overlap / (combined - overlap) < .15 and combined > coverage * area:
                    group = True
        if not group:
            selected.append(parent)
    return selected


def supported_candidates(boxes, scores, views):
    accepted = []
    for i, (box, score, view) in enumerate(zip(boxes, scores, views)):
        if (view == 0 and score >= DETECTION_THRESHOLD) or (view != 0 and score >= .6):
            accepted.append(i)
            continue
        if score < (PROPOSAL_THRESHOLD if view == 0 else TILE_DETECTION_THRESHOLD):
            continue
        for j, other in enumerate(boxes):
            if views[j] == view or scores[j] < DETECTION_THRESHOLD:
                continue
            overlap = intersection(box, other)
            union = box[2] * box[3] + other[2] * other[3] - overlap
            if overlap / union >= .5:
                accepted.append(i)
                break
    return [boxes[i] for i in accepted], [scores[i] for i in accepted]


def select_boxes(candidates, confidences, image_size=None):
    selected = individual_boxes(nms_boxes(candidates, confidences), image_size)
    return sorted(selected[:20], key=lambda box: (box[0], box[1])), len(selected)


def detection_boxes(logits, predicted_boxes, image_size, mushroom_id=1):
    return select_boxes(*detection_candidates(logits, predicted_boxes, image_size, mushroom_id), image_size=image_size)


def crop_object(image, box):
    x, y, width, height = box
    padding = max(4, round(max(width, height) * .04))
    return image.crop((max(0, x - padding), max(0, y - padding), min(image.width, x + width + padding), min(image.height, y + height + padding)))


def detector_candidates(image, individual=False):
    scale = 800 / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    tensor = np.zeros((800, 800, 3), np.float32)
    tensor[:height, :width] = np.asarray(image.resize((width, height), Image.Resampling.BILINEAR), np.float32) / 255
    tensor = (tensor - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    tensor = np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])
    pixel_mask = np.zeros((1, 800, 800), np.int64)
    pixel_mask[:, :height, :width] = 1
    # Закреплённый BERT: «mushroom.» или «a single mushroom.»; оцениваем токен mushroom.
    ids = np.array([[101, 1037, 2309, 18565, 1012, 102] if individual else [101, 18565, 1012, 102]], dtype=np.int64)
    inputs = {
        'pixel_values': tensor, 'input_ids': ids,
        'token_type_ids': np.zeros_like(ids), 'attention_mask': np.ones_like(ids),
        'pixel_mask': pixel_mask,
    }
    session = detector_session()
    outputs = dict(zip([output.name for output in session.get_outputs()], session.run(None, inputs)))
    # Экспорт учитывает pixel_mask: координаты нормированы к непустой области, не к полю 800×800.
    return detection_candidates(outputs['logits'][0], outputs['pred_boxes'][0], image.size,
                                3 if individual else 1, threshold=PROPOSAL_THRESHOLD)


def search_regions(image):
    width, height = image.size
    if min(image.size) < 256:
        return []
    tile_width, tile_height = round(width * .65), round(height * .65)
    return [(x, y, x + tile_width, y + tile_height) for y in (0, height - tile_height) for x in (0, width - tile_width)]


def find_objects(image):
    image = image.copy()
    image.thumbnail((1200, 1200))
    if min(image.size) < 64:
        raise ValueError('Для поиска грибов нужно изображение не менее 64 × 64 пикселей.')
    candidates, confidences = detector_candidates(image)
    views = [0] * len(candidates)
    initial, _ = select_boxes(candidates, confidences, image.size)
    if (len(initial) != 1 or max(confidences, default=0) < DETECTION_THRESHOLD
            or initial[0][2] * initial[0][3] > .75 * image.width * image.height):
        for view, (left, top, right, bottom) in enumerate(search_regions(image), 1):
            boxes, scores = detector_candidates(image.crop((left, top, right, bottom)), individual=True)
            for (x, y, width, height), score in zip(boxes, scores):
                # Отсечённый краем плитки гриб не добавляем как отдельный объект.
                if ((left > 0 and x < 4) or (top > 0 and y < 4)
                        or (right < image.width and x + width > right - left - 4)
                        or (bottom < image.height and y + height > bottom - top - 4)):
                    continue
                candidates.append((x + left, y + top, width, height))
                confidences.append(score)
                views.append(view)
    candidates, confidences = supported_candidates(candidates, confidences, views)
    boxes = nms_boxes(candidates, confidences)
    candidate_total = len(boxes)
    boxes = boxes[:40]
    features = image_features([crop_object(image, box) for box in boxes])
    keep = mushroom_like(features) if boxes else np.zeros(0, dtype=bool)
    boxes = [box for box, accepted in zip(boxes, keep) if accepted]
    features = features[keep]
    # Общую рамку удаляем только по объектам, которые тоже прошли CLIP.
    selected = set(individual_boxes(boxes, image.size))
    order = [i for i, box in enumerate(boxes) if box in selected]
    total = len(order)
    order = sorted(order[:20], key=lambda i: (boxes[i][0], boxes[i][1]))
    boxes = [boxes[i] for i in order]
    features = features[order]
    warnings = []
    if not boxes:
        warnings.append('Не удалось уверенно выделить грибы. Это не доказывает их отсутствие на фотографии; можно проверить снимок в режиме целого фото.')
    if candidate_total > 40:
        warnings.append(f'Найдено {candidate_total} кандидатов; проверены первые 40 по уверенности.')
    if total > 20:
        warnings.append(f'После проверки осталось {total} находок; показаны первые 20 по уверенности.')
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
