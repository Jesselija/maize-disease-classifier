"""Classify maize leaf photos with the exported TFLite model, using the app's rules.

    python src/predict.py path/to/leaf.jpg [more.jpg ...]

A photo is reported as "not a maize leaf" when the model predicts Background
or its top confidence is below the threshold (0.65 by default).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from common import DEFAULT_CONFIDENCE_THRESHOLD, REJECT_CLASS, TFLiteClassifier

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "maize_disease_model.tflite")
    ap.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    args = ap.parse_args()

    clf = TFLiteClassifier(args.model)
    for path in args.images:
        probs = clf.probabilities(path)
        order = np.argsort(probs)[::-1]
        label, conf = clf.class_names[order[0]], float(probs[order[0]])
        if label == REJECT_CLASS or conf < args.threshold:
            verdict = "not a maize leaf (or too unclear) - take a close-up photo of one leaf"
        else:
            verdict = f"{label.replace('_', ' ')} ({conf:.1%})"
        runner_up = ", ".join(f"{clf.class_names[i]} {probs[i]:.1%}" for i in order[1:3])
        print(f"{path.name}: {verdict}   [next: {runner_up}]")


if __name__ == "__main__":
    main()
