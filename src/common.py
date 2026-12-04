"""Shared helpers: class names, image listing and the TFLite classifier used by the app."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# Order must match the folder names the model was trained on (Ultralytics sorts them).
DEFAULT_CLASSES = ["Background", "Blight", "Common_Rust", "Gray_Leaf_Spot", "Healthy"]

# The app treats these predictions as "not a maize leaf".
REJECT_CLASS = "Background"
DEFAULT_CONFIDENCE_THRESHOLD = 0.65


def list_images(folder: Path) -> list[Path]:
    """Image files directly inside `folder`, sorted so results are reproducible."""
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def class_names_from_tflite(model_path: Path) -> list[str]:
    """Ultralytics appends a metadata.json (zip) to exported .tflite files; read the labels from it."""
    try:
        with zipfile.ZipFile(model_path) as zf:
            meta = json.loads(zf.read("metadata.json"))
        names = meta["names"]
        return [names[str(i)] for i in range(len(names))]
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError):
        return DEFAULT_CLASSES


def softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - np.max(x))
    return z / z.sum()


class TFLiteClassifier:
    """Runs the exported model exactly the way the mobile app does:
    resize to 224x224 (no crop), RGB, scale to [0, 1], float32."""

    def __init__(self, model_path: str | Path):
        import tensorflow as tf  # imported lazily: only needed for .tflite inference

        self.model_path = Path(model_path)
        self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.height, self.width = int(self.input["shape"][1]), int(self.input["shape"][2])
        self.class_names = class_names_from_tflite(self.model_path)

    def _prepare(self, image: Image.Image) -> np.ndarray:
        x = np.asarray(image.convert("RGB").resize((self.width, self.height)), dtype=np.float32) / 255.0
        scale, zero = self.input["quantization"]
        if np.issubdtype(self.input["dtype"], np.integer):  # only for int8-quantised exports
            x = np.round(x / scale + zero)
        return np.expand_dims(x.astype(self.input["dtype"]), 0)

    def probabilities(self, image_path: str | Path) -> np.ndarray:
        with Image.open(image_path) as img:
            self.interpreter.set_tensor(self.input["index"], self._prepare(img))
        self.interpreter.invoke()
        y = self.interpreter.get_tensor(self.output["index"])[0].astype(np.float32)
        scale, zero = self.output["quantization"]
        if np.issubdtype(self.output["dtype"], np.integer) and scale:
            y = (y - zero) * scale
        # YOLOv8-cls exports already end in softmax; only normalise if they don't.
        return y if np.isclose(y.sum(), 1.0, atol=1e-3) and (y >= 0).all() else softmax(y)
