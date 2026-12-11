"""CLIP проверяет содержимое, DINOv2 подбирает виды по эталонным фото."""

import json
from pathlib import Path
from threading import Lock

import numpy as np
import cv2
from PIL import Image

ASSETS = Path(__file__).resolve().parent / 'KnowledgeVision'
_sessions = {}
_references = None
_lock = Lock()
_mask_lock = Lock()
MASK_VERSION = 2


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


def prepare_crop(image, retrieval=False):
    image = image.convert('RGB')
    width, height = image.size
    size = 256 if retrieval else 224
    scale = size / min(width, height)
    image = image.resize((max(size, int(width * scale)), max(size, int(height * scale))), Image.Resampling.BICUBIC)
    left, top = (image.width - 224) // 2, (image.height - 224) // 2
    return image.crop((left, top, left + 224, top + 224))


def prepare_image(image, retrieval=False):
    values = np.asarray(prepare_crop(image, retrieval), np.float32) / 255
    mean, std = ([.485, .456, .406], [.229, .224, .225]) if retrieval else ([.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711])
    values = (values - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(values.transpose(2, 0, 1))


def edge_mask(image):
    """GrabCut на полном фрагменте; Кэнни проверяет границы. None означает отказ."""
    working = image.convert('RGB')
    working.thumbnail((320, 320))
    rgb = np.asarray(working)
    height, width = rgb.shape[:2]
    if min(width, height) < 16:
        return None
    blurred = cv2.GaussianBlur(rgb, (5, 5), 0)
    edges = cv2.Canny(cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY), 40, 100)
    if np.count_nonzero(edges) < .005 * width * height:
        return None
    border = max(2, round(min(width, height) * .025))
    masks = []
    # Неустойчивое к изменению начальной разметки выделение не используем.
    for seed_center in (False, True):
        labels = np.full((height, width), cv2.GC_PR_FGD, np.uint8)
        labels[:border] = labels[-border:] = cv2.GC_BGD
        labels[:, :border] = labels[:, -border:] = cv2.GC_BGD
        if seed_center:
            cv2.ellipse(labels, (width // 2, height // 2), (width // 10, height // 6), 0, 0, 360, cv2.GC_FGD, -1)
        try:
            with _mask_lock:
                cv2.setRNGSeed(0)
                cv2.grabCut(blurred, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        foreground = np.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        filled = np.zeros_like(foreground)
        cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, -1)
        if np.count_nonzero(filled) < .8 * np.count_nonzero(foreground):
            return None
        masks.append(filled)
    mask = masks[1]
    overlap = np.count_nonzero(masks[0] & mask) / max(1, np.count_nonzero(masks[0] | mask))
    core = np.count_nonzero(cv2.erode(mask, np.ones((9, 9), np.uint8))) / max(1, np.count_nonzero(mask))
    boundary = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    boundary[:border + 1] = boundary[-border - 1:] = 0
    boundary[:, :border + 1] = boundary[:, -border - 1:] = 0
    supported = cv2.dilate(edges, np.ones((7, 7), np.uint8)) > 0
    agreement = np.count_nonzero(supported & boundary.astype(bool)) / max(1, np.count_nonzero(boundary))
    central = mask[height // 3:2 * height // 3, width // 3:2 * width // 3].mean()
    if not (.08 < mask.mean() < .9 and overlap > .75 and core > .45 and agreement > .55 and central > .5):
        return None
    # Сегментация использует контекст до центральной обрезки; координаты совпадают с входом DINOv2.
    aligned = prepare_crop(Image.fromarray(mask * 255).resize(image.size, Image.Resampling.NEAREST), True)
    aligned = np.asarray(aligned)[:, :, 0] > 127
    if not .05 < aligned.mean() < .95:
        return None
    return aligned.astype(np.uint8) * 255


def retrieval_descriptors(images, masks=None):
    """CLS, признаки по принятой маске и явный признак её пригодности."""
    if not images:
        return np.empty((0, 384), np.float32), np.empty((0, 384), np.float32), np.empty(0, bool)
    if masks is None:
        masks = [edge_mask(image) for image in images]
    if len(masks) != len(images):
        raise ValueError('Число масок не совпадает с числом изображений')
    valid = np.array([mask is not None for mask in masks], dtype=bool)
    global_batches, local_batches = [], []
    for start in range(0, len(images), 4):
        group = images[start:start + 4]
        batch = np.stack([prepare_image(image, True) for image in group])
        tokens = vision_session(True).run(['last_hidden_state'], {'pixel_values': batch})[0]
        if tokens.shape != (len(group), 257, 384) or not np.isfinite(tokens).all():
            raise RuntimeError('Некорректные признаки DINOv2')
        weights = np.stack([
            cv2.resize(mask.astype(np.float32) / 255, (16, 16), interpolation=cv2.INTER_AREA).reshape(-1) + .1
            if mask is not None else np.zeros(256, np.float32)
            for mask in masks[start:start + 4]
        ])
        local = np.einsum('npd,np->nd', tokens[:, 1:], weights) / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
        valid[start:start + len(group)] &= np.linalg.norm(local, axis=1) > 1e-8
        for values, target in [(tokens[:, 0], global_batches), (local, local_batches)]:
            target.append(values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8))
    return np.concatenate(global_batches), np.concatenate(local_batches), valid


def image_features(images, retrieval=False):
    if retrieval:
        return retrieval_descriptors(images)[0]
    if not images:
        return np.empty((0, 512), np.float32)
    batches = []
    for start in range(0, len(images), 4):
        batch = np.stack([prepare_image(image) for image in images[start:start + 4]])
        features = vision_session().run(['image_embeds'], {'pixel_values': batch})[0]
        if not np.isfinite(features).all():
            raise RuntimeError('Некорректные признаки изображения')
        batches.append(features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8))
    return np.concatenate(batches)


def mushroom_like(features):
    # Положительные шаблоны: mushroom/fungus; остальные — люди, животные, транспорт и природа.
    text = np.load(ASSETS / 'verification_text.npy', allow_pickle=False)
    scores = features @ text.T
    return scores[:, :2].max(axis=1) - scores[:, 2:].max(axis=1) >= -0.02


def similar_images(images, masks=None):
    global _references
    if _references is None:
        with np.load(ASSETS / 'references.npz', allow_pickle=False) as data:
            vectors = data['vectors'].copy()
            indices = data['indices'].copy()
            if 'mask_valid' not in data or int(data.get('mask_version', -1)) != MASK_VERSION:
                raise RuntimeError('Индекс масок устарел. Пересоберите эталоны.')
            local_vectors = data['local_vectors'].copy()
            reference_valid = data['mask_valid'].copy()
        entries = json.loads((ASSETS / 'references.json').read_text(encoding='utf-8'))
        photos = json.loads((ASSETS / 'reference_photos.json').read_text(encoding='utf-8'))
        if (vectors.shape != (len(photos), 384) or local_vectors.shape != vectors.shape or len(indices) != len(photos)
                or reference_valid.shape != (len(photos),) or reference_valid.dtype != bool):
            raise RuntimeError('Индекс похожих фотографий повреждён. Пересоберите эталоны.')
        _references = vectors, local_vectors, reference_valid, indices, entries, photos
    vectors, local_vectors, reference_valid, indices, entries, photos = _references
    features, local_features, valid = retrieval_descriptors(images, masks)
    results = []
    for feature, local_feature, mask_valid in zip(features, local_features, valid):
        global_scores = vectors @ feature
        scores = global_scores.copy()
        if mask_valid:
            local_scores = local_vectors[reference_valid] @ local_feature
            scores[reference_valid] = .9 * global_scores[reference_valid] + .1 * local_scores
        selected = []
        seen = set()
        # CLS сохраняет основную гипотезу; контуры уточняют альтернативы без подмены вида фоном.
        primary = int(np.argmax(global_scores))
        for index in [primary, *np.argsort(scores)[::-1]]:
            entry_id = int(indices[index])
            if entry_id not in seen:
                photo = photos[int(index)]
                selected.append({**entries[entry_id], 'image': photo['image'], 'source': photo['source'], 'attribution': photo.get('attribution', ''), 'similarity': round(float(global_scores[index] if index == primary else scores[index]), 4)})
                seen.add(entry_id)
            if len(selected) == 3:
                break
        results.append(selected)
    return results
