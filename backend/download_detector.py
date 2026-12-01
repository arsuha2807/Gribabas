"""Восстановление ONNX-моделей из закреплённых версий с проверкой SHA-256."""

import hashlib
from pathlib import Path

import requests

MODEL_DIR = Path(__file__).resolve().parent / 'Detector' / 'Grounding'
BASE_URL = 'https://huggingface.co/onnx-community/grounding-dino-tiny-ONNX/resolve/ff690b0a8050566c290287545bd059350f3e9096/'
FILES = {
    'config.json': 'f4b79138d4a83efb56ebad85c194a5a99a57102204c9829f76c0cd109acb0aeb',
    'preprocessor_config.json': 'ffc8a8a93bb1782cc6f84a37b83babb0660bb19146e52600c122335a798b503f',
    'tokenizer.json': 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66',
    'onnx/model_quantized.onnx': '70bf2d3310d1ae73769c96a71e00cbf2861eb33a1f4d97d84a108a7bf02c03c9',
}


def ensure_files(folder, base_url, files):
    folder.mkdir(parents=True, exist_ok=True)
    for remote, expected in files.items():
        destination = folder / Path(remote).name
        if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            continue
        partial = destination.with_suffix(destination.suffix + '.part')
        digest = hashlib.sha256()
        size = 0
        try:
            print(f'Downloading {folder.name}: {destination.name}', flush=True)
            with requests.get(base_url + remote, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with partial.open('wb') as output:
                    for chunk in response.iter_content(1024 * 1024):
                        size += len(chunk)
                        if size > 256 * 1024 * 1024:
                            raise ValueError('Detector file exceeds expected size')
                        digest.update(chunk)
                        output.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f'Checksum mismatch: {destination.name}')
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)


def ensure_detector():
    ensure_files(MODEL_DIR, BASE_URL, FILES)


def ensure_knowledge_vision():
    ensure_files(Path(__file__).resolve().parent / 'KnowledgeVision',
        'https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/', {
            'onnx/vision_model_quantized.onnx': '583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299',
            'preprocessor_config.json': '6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f',
        })
    ensure_files(Path(__file__).resolve().parent / 'KnowledgeVision' / 'DINO',
        'https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/08c606e3123472a388efa59181b677d428f69bbd/', {
            'onnx/model_quantized.onnx': '7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62',
        })


if __name__ == '__main__':
    ensure_detector()
    ensure_knowledge_vision()
    print('Vision models are ready.')
