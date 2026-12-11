import io
import logging
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from tensorflow import keras
from keras.applications.densenet import preprocess_input

from image_analysis import encode_image, find_objects, crop_object
from knowledge_vision import image_features, mushroom_like, similar_images, edge_mask

app = FastAPI()
logger = logging.getLogger('uvicorn.error')
MODEL_DIR = Path(__file__).resolve().parent
MAX_UPLOAD = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
labels = ['Съедобный', 'Несъедобный', 'Ядовитый']


class DenseNetPreprocess(keras.layers.Layer):
    def call(self, inputs):
        return preprocess_input(inputs)

    def get_config(self):
        return super().get_config()


def load_model(path, **kwargs):
    try:
        return keras.models.load_model(
            MODEL_DIR / path, compile=False, safe_mode=False, **kwargs
        )
    except Exception:
        logger.exception('Не удалось загрузить модель %s', path)
        return None


mobile_model = load_model('MobileNetV2/mushroom_classifier.keras')
densenet_model = load_model(
    'DenseNet121/mushroom_densenet_final.keras',
    custom_objects={'DenseNetPreprocess': DenseNetPreprocess},
)


def decode_image(file_bytes):
    try:
        with Image.open(io.BytesIO(file_bytes)) as image:
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, 'Изображение слишком большое: максимум 20 мегапикселей.')
            return ImageOps.exif_transpose(image).convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(422, 'Не удалось прочитать изображение. Выберите JPEG, PNG или WebP.') from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, 'Изображение слишком большое.') from exc


def preprocess_image(image, use_densenet=False):
    arr = np.asarray(image.resize((224, 224)), dtype=np.float32)
    # DenseNet содержит слой предобработки внутри сохранённой модели.
    if not use_densenet:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def analyze(image, model_name, mode):
    model = densenet_model if model_name == 'densenet' else mobile_model
    if model is None:
        raise HTTPException(503, 'Выбранная модель не загрузилась. Проверьте журнал сервера.')

    if mode == 'objects':
        try:
            image, boxes, stages, warnings, features = find_objects(image)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (RuntimeError, FileNotFoundError) as exc:
            logger.exception('Детектор недоступен')
            raise HTTPException(503, 'Модель поиска грибов недоступна. Запустите backend/download_detector.py и перезапустите приложение.') from exc
    else:
        boxes = [(0, 0, image.width, image.height)]
        stages = {'original': encode_image(image)}
        warnings = []

    crops = [crop_object(image, box) for box in boxes]
    try:
        masks = [edge_mask(crop) for crop in crops]
        if mode == 'single':
            features = image_features(crops)
        matches = similar_images(crops, masks=masks) if crops else []
        if mode == 'single' and not mushroom_like(features)[0]:
            matches = [[]]
            masks = [None]
            warnings.append('Проверка содержимого не подтвердила гриб. Классификатор целого фото всё равно выбирает одну из трёх категорий.')
    except (RuntimeError, FileNotFoundError) as exc:
        logger.exception('Модель сравнения изображений недоступна')
        raise HTTPException(503, 'Модель сравнения изображений недоступна. Проверьте модели и индекс эталонов, затем перезапустите приложение.') from exc

    objects = []
    if crops:
        batch = np.concatenate([
            preprocess_image(crop, use_densenet=model_name == 'densenet') for crop in crops
        ])
        predictions = np.asarray(model.predict(batch, verbose=0))
        if predictions.shape != (len(crops), 3) or not np.isfinite(predictions).all():
            raise RuntimeError('Модель вернула некорректный результат')
        for index, (crop, box, scores) in enumerate(zip(crops, boxes, predictions), 1):
            objects.append({
                'id': index,
                'bbox': list(box),
                'preview': encode_image(crop, max_size=320),
                'comparison_mask': encode_image(Image.fromarray(masks[index - 1]), mask=True) if masks[index - 1] is not None else None,
                'mask_applied': masks[index - 1] is not None,
                'result': labels[int(np.argmax(scores))],
                'species_guess': matches[index - 1][0] if matches[index - 1] else None,
                'similar': matches[index - 1],
                'probabilities': {
                    key: round(float(score) * 100, 2)
                    for key, score in zip(('edible', 'inedible', 'poisonous'), scores)
                },
            })

    return {
        'success': True,
        'mode': mode,
        'model': 'DenseNet121' if model_name == 'densenet' else 'MobileNetV2',
        'detector': 'Grounding DINO' if mode == 'objects' else None,
        'count': len(objects),
        'image_size': list(image.size),
        'result': objects[0]['result'] if len(objects) == 1 else f'Найдено объектов: {len(objects)}',
        'probabilities': objects[0]['probabilities'] if len(objects) == 1 else None,
        'preview': stages['original'],
        'objects': objects,
        'stages': stages,
        'warnings': warnings,
    }


@app.post('/predict')
async def predict(
    file: UploadFile = File(...),
    model_name: Literal['mobilenet', 'densenet'] = Form('mobilenet'),
    mode: Literal['single', 'objects'] = Form('single'),
):
    try:
        file_bytes = await file.read(MAX_UPLOAD + 1)
        if len(file_bytes) > MAX_UPLOAD:
            raise HTTPException(413, 'Файл слишком большой: максимум 10 МБ.')
        return await run_in_threadpool(lambda: analyze(decode_image(file_bytes), model_name, mode))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception('Ошибка анализа изображения')
        raise HTTPException(500, 'Не удалось выполнить анализ. Попробуйте другое фото.') from exc
    finally:
        await file.close()


@app.get('/health')
def health():
    return {
        'status': 'ok' if mobile_model is not None and densenet_model is not None else 'degraded',
        'mobilenet_loaded': mobile_model is not None,
        'densenet_loaded': densenet_model is not None,
    }


@app.get('/')
def root():
    return {'message': 'Gribabas API', 'docs': '/docs', 'health': '/health'}
