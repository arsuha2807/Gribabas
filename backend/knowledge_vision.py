"""CLIP проверяет содержимое, DINOv2 подбирает виды по эталонным фото."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent / 'KnowledgeVision'
_sessions = {}
_references = None
_lock = Lock()


def vision_session(retrieval=False):
    with _lock:
        if retrieval not in _sessions:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            filename = 'DINO/model_quantized.onnx' if retrieval else 'vision_model_quantized.onnx'
            if not (ASSETS / filename).is_file():
                raise FileNotFoundError(f'Отсутствует модель {filename}. Запустите backend/download_detector.py.')
            _sessions[retrieval] = ort.InferenceSession(str(ASSETS / filename), sess_options=options, providers=['CPUExecutionProvider'])
    return _sessions[retrieval]


def prepare_image(image, retrieval=False):
    image = image.convert('RGB')
    width, height = image.size
    size = 256 if retrieval else 224
    scale = size / min(width, height)
    image = image.resize((max(size, int(width * scale)), max(size, int(height * scale))), Image.Resampling.BICUBIC)
    left, top = (image.width - 224) // 2, (image.height - 224) // 2
    values = np.asarray(image.crop((left, top, left + 224, top + 224)), np.float32) / 255
    mean, std = ([.485, .456, .406], [.229, .224, .225]) if retrieval else ([.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711])
    values = (values - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(values.transpose(2, 0, 1))


def image_features(images, retrieval=False):
    if not images:
        return np.empty((0, 384 if retrieval else 512), np.float32)
    batches = []
    for start in range(0, len(images), 4):
        batch = np.stack([prepare_image(image, retrieval) for image in images[start:start + 4]])
        features = vision_session(retrieval).run(['last_hidden_state' if retrieval else 'image_embeds'], {'pixel_values': batch})[0]
        if retrieval:
            features = features[:, 0]
        if not np.isfinite(features).all():
            raise RuntimeError('Некорректные признаки изображения')
        batches.append(features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8))
    return np.concatenate(batches)


def mushroom_like(features):
    # Положительные шаблоны: mushroom/fungus; остальные — люди, животные, транспорт и природа.
    text = np.load(ASSETS / 'verification_text.npy', allow_pickle=False)
    scores = features @ text.T
    return scores[:, :2].max(axis=1) - scores[:, 2:].max(axis=1) >= -0.02


def similar_images(images):
    global _references
    if _references is None:
        with np.load(ASSETS / 'references.npz', allow_pickle=False) as data:
            vectors = data['vectors'].copy()
            indices = data['indices'].copy()
        entries = json.loads((ASSETS / 'references.json').read_text(encoding='utf-8'))
        photos = json.loads((ASSETS / 'reference_photos.json').read_text(encoding='utf-8'))
        if vectors.shape != (len(photos), 384) or len(indices) != len(photos):
            raise RuntimeError('Индекс похожих фотографий повреждён. Пересоберите эталоны.')
        _references = vectors, indices, entries, photos
    vectors, indices, entries, photos = _references
    features = image_features(images, retrieval=True)
    results = []
    for feature in features:
        scores = vectors @ feature
        selected = []
        seen = set()
        for index in np.argsort(scores)[::-1]:
            entry_id = int(indices[index])
            if entry_id not in seen:
                photo = photos[int(index)]
                selected.append({**entries[entry_id], 'image': photo['image'], 'source': photo['source'], 'attribution': photo.get('attribution', ''), 'similarity': round(float(scores[index]), 4)})
                seen.add(entry_id)
            if len(selected) == 3:
                break
        results.append(selected)
    return results
