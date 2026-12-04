"""Score a trained model on the held-out test split.

    python src/evaluate.py --data path/to/splits --model models/maize_yolov8n_cls.pt
    python src/evaluate.py --data path/to/splits --model models/maize_disease_model.tflite

* .pt     -> Ultralytics inference (resize + centre-crop, as during training/validation)
* .tflite -> the mobile app's inference (plain resize to 224x224, no crop)

Writes to results/<model-stem>/: metrics.json, classification_report.txt,
confusion_matrix.png and misclassified.csv (every wrong prediction, for error analysis).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from common import DEFAULT_CONFIDENCE_THRESHOLD, REJECT_CLASS, TFLiteClassifier, list_images

ROOT = Path(__file__).resolve().parent.parent

# Chart tokens: single-hue blue sequential ramp on a white surface.
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def load_test_set(data: Path):
    test_dir = data / "test"
    classes = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    items = [(img, label) for label in classes for img in list_images(test_dir / label)]
    return items, classes


def predict_all(model_path: Path, items, classes):
    """Return an (N, C) probability matrix with columns in `classes` order."""
    if model_path.suffix == ".tflite":
        clf = TFLiteClassifier(model_path)
        model_classes = clf.class_names
        probs = np.stack([clf.probabilities(p) for p, _ in items])
    else:
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        model_classes = [model.names[i] for i in range(len(model.names))]
        probs = []
        paths = [str(p) for p, _ in items]
        for i in range(0, len(paths), 32):
            for r in model.predict(paths[i:i + 32], imgsz=224, verbose=False):
                probs.append(r.probs.data.cpu().numpy())
        probs = np.stack(probs)
    if model_classes != classes:
        raise SystemExit(f"Class order mismatch: model {model_classes} vs test folders {classes}")
    return probs


def plot_confusion(cm: np.ndarray, classes: list[str], title: str, out: Path):
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    labels = [c.replace("_", " ") for c in classes]
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(row_pct, cmap=SEQ, vmin=0, vmax=100)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, len(classes)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(classes)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] == 0:
                continue
            dark = row_pct[i, j] > 55
            ax.text(j, i - 0.1, f"{row_pct[i, j]:.0f}%" if row_pct[i, j] >= 1 else "<1%",
                    ha="center", va="center", fontsize=11, weight="bold", color=SURFACE if dark else INK)
            ax.text(j, i + 0.2, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                    color=SURFACE if dark else INK_2)
    ax.set_xticks(range(len(classes)), labels, rotation=30, ha="right", color=INK_2, fontsize=9)
    ax.set_yticks(range(len(classes)), labels, color=INK_2, fontsize=9)
    ax.set_xlabel("Predicted", color=INK_2, fontsize=9, labelpad=8)
    ax.set_ylabel("Actual", color=INK_2, fontsize=9, labelpad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=14)
    fig.text(0.02, 0.01, "Each row sums to 100%: share of that true class given each prediction. Small number = image count.",
             color=INK_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="Folder containing test/<class>/ images")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "maize_yolov8n_cls.pt")
    ap.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out = args.out or ROOT / "results" / args.model.stem
    out.mkdir(parents=True, exist_ok=True)

    items, classes = load_test_set(args.data)
    probs = predict_all(args.model, items, classes)
    y_true = np.array([classes.index(label) for _, label in items])
    y_pred = probs.argmax(1)
    conf = probs.max(1)

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    report_dict = classification_report(y_true, y_pred, target_names=classes, output_dict=True)

    # App behaviour: Background or low confidence -> "not a maize leaf".
    bg = classes.index(REJECT_CLASS)
    rejected = (y_pred == bg) | (conf < args.threshold)
    is_leaf = y_true != bg
    accepted_leaf = is_leaf & ~rejected
    app = {
        "threshold": args.threshold,
        "leaf_photos_wrongly_rejected": round(float(rejected[is_leaf].mean()), 4),
        "non_leaf_photos_correctly_rejected": round(float(rejected[~is_leaf].mean()), 4),
        "accuracy_on_accepted_leaf_photos": round(float((y_pred[accepted_leaf] == y_true[accepted_leaf]).mean()), 4),
    }

    metrics = {
        "model": args.model.name,
        "test_images": len(items),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {c: {k: round(v, 4) for k, v in report_dict[c].items()} for c in classes},
        "confusion_matrix": {"labels": classes, "rows_are_actual": cm.tolist()},
        "app_rules": app,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "classification_report.txt").write_text(report)

    with (out / "misclassified.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "actual", "predicted", "confidence"])
        for (path, label), p, c in zip(items, y_pred, conf):
            if classes[p] != label:
                w.writerow([f"{label}/{path.name}", label, classes[p], f"{c:.3f}"])

    kind = "TFLite, app preprocessing" if args.model.suffix == ".tflite" else "PyTorch"
    plot_confusion(cm, classes, f"Test set confusion matrix ({kind}, n={len(items)})", out / "confusion_matrix.png")

    print(report)
    print(f"Accuracy {metrics['accuracy']:.1%} | macro F1 {metrics['macro_f1']:.3f}")
    print(f"App rules @ {args.threshold}: {json.dumps(app)}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
