"""Fine-tune YOLOv8n-cls (ImageNet-pretrained) on the maize splits and optionally export to TFLite.

Defaults are the settings used for the published model (run `maize_yolov8_5class_final_v2`).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="Folder with train/ validation/ test/")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="maize_yolov8n_cls")
    ap.add_argument("--device", default=None, help="cpu, mps (Apple GPU) or 0 (CUDA). Default: auto")
    ap.add_argument("--export-tflite", action="store_true", help="Export best weights to --models-dir when done")
    ap.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    args = ap.parse_args()

    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=15,
        optimizer="AdamW",
        lr0=0.001,
        seed=0,
        deterministic=True,
        # Training-time augmentation. (Ultralytics' `augment=True` means test-time
        # augmentation, which classification models don't support, so it is left out.)
        degrees=20,
        translate=0.15,
        scale=0.25,
        shear=5,
        flipud=0.2,
        fliplr=0.5,
        name=args.name,
        device=args.device,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"Best weights: {best}")

    if args.export_tflite:
        exported = Path(YOLO(best).export(format="tflite", imgsz=args.imgsz))
        models_dir = args.models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, models_dir / "maize_disease_model.tflite")
        shutil.copy2(best, models_dir / "maize_yolov8n_cls.pt")
        print(f"Copied model files to {models_dir}")


if __name__ == "__main__":
    main()
