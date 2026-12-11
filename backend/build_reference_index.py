"""Пересобрать эталоны: python backend/build_reference_index.py --cache <папка фото>."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import requests
from PIL import Image

from image_analysis import crop_object
from knowledge_vision import ASSETS, MASK_VERSION, retrieval_descriptors


def build_index(cache):
    photos = json.loads((ASSETS / 'reference_photos.json').read_text(encoding='utf-8'))
    entries = json.loads((ASSETS / 'references.json').read_text(encoding='utf-8'))
    images, global_batches, local_batches, valid_batches = [], [], [], []
    cache.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        filename = cache / photo['cache_file']
        if not filename.is_file():
            response = requests.get(photo['image'], timeout=(15, 60))
            response.raise_for_status()
            content = response.content
            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            filename.write_bytes(content)
        with Image.open(filename) as source:
            image = source.convert('RGB')
        if 'box' in photo:
            image = crop_object(image, photo['box'])
        images.append(image)
        if len(images) == 4:
            global_features, local_features, valid = retrieval_descriptors(images)
            global_batches.append(global_features)
            local_batches.append(local_features)
            valid_batches.append(valid)
            images.clear()
            if len(global_batches) % 16 == 0:
                print(f'Обработано {len(global_batches) * 4} из {len(photos)} эталонов', flush=True)
    if images:
        global_features, local_features, valid = retrieval_descriptors(images)
        global_batches.append(global_features)
        local_batches.append(local_features)
        valid_batches.append(valid)
    features, local_features = np.concatenate(global_batches), np.concatenate(local_batches)
    valid = np.concatenate(valid_batches)
    indices = np.array([photo['entry'] for photo in photos], np.int32)
    assert features.shape == (len(photos), 384) and np.isfinite(features).all()
    assert local_features.shape == features.shape and np.isfinite(local_features).all()
    assert set(indices) == set(range(len(entries))), 'В индексе отсутствуют виды справочника'
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1, rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(local_features[valid], axis=1), 1, rtol=1e-5)
    assert not local_features[~valid].any()
    temporary = ASSETS / 'references.part.npz'
    np.savez_compressed(temporary, vectors=features, local_vectors=local_features, indices=indices,
                        mask_valid=valid, mask_version=MASK_VERSION)
    temporary.replace(ASSETS / 'references.npz')
    print(f'Готово: {len(photos)} эталонов для {len(entries)} видов.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True, help='Папка для исходных фотографий; не нужна при запуске приложения')
    build_index(parser.parse_args().cache)
