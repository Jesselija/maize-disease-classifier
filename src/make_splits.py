"""Build non-overlapping train / validation / test folders from one folder per class.

    source/                      out/
      Background/*.jpg             train/<class>/*.jpg
      Blight/*.jpg        --->     validation/<class>/*.jpg
      ...                          test/<class>/*.jpg

Two modes:
  * --manifest data/split_manifest.csv  rebuilds the exact split the published model used.
  * no manifest                         makes a fresh stratified 70/15/15 split (seeded) and writes
                                        a new manifest next to the output.

Exact duplicate images (same bytes) are kept once, and images that appear under two different
classes are dropped, so the same photo can never land in both train and test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from common import list_images

SPLITS = ("train", "validation", "test")


def file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def dedupe(source: Path) -> dict[str, list[Path]]:
    """Return {class: [images]} with exact duplicates and cross-class conflicts removed."""
    by_hash: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for class_dir in sorted(p for p in source.iterdir() if p.is_dir()):
        for img in list_images(class_dir):
            by_hash[file_hash(img)].append((class_dir.name, img))

    kept: dict[str, list[Path]] = defaultdict(list)
    dropped_dupes = dropped_conflicts = 0
    for copies in by_hash.values():
        labels = {label for label, _ in copies}
        if len(labels) > 1:
            dropped_conflicts += len(copies)
            continue
        label, img = copies[0]
        kept[label].append(img)
        dropped_dupes += len(copies) - 1
    print(f"Removed {dropped_dupes} duplicate copies and {dropped_conflicts} images with conflicting labels.")
    return kept


def random_split(images: dict[str, list[Path]], ratios: tuple[float, float, float], seed: int):
    rng = random.Random(seed)
    rows = []
    for label in sorted(images):
        files = sorted(images[label])
        rng.shuffle(files)
        n_train = int(len(files) * ratios[0])
        n_val = int(len(files) * ratios[1])
        parts = {
            "train": files[:n_train],
            "validation": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }
        rows += [(split, label, f) for split, fs in parts.items() for f in fs]
    return rows


def manifest_split(source: Path, manifest: Path):
    rows, missing = [], 0
    with manifest.open() as fh:
        for r in csv.DictReader(fh):
            path = source / r["label"] / r["filename"]
            if path.exists():
                rows.append((r["split"], r["label"], path))
            else:
                missing += 1
    if missing:
        print(f"Note: {missing} files listed in the manifest are not in {source} and were skipped.")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="Folder containing one sub-folder per class")
    ap.add_argument("--out", type=Path, required=True, help="Where to write train/validation/test")
    ap.add_argument("--manifest", type=Path, help="Reproduce the split listed in this CSV")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    args = ap.parse_args()

    if args.manifest:
        rows = manifest_split(args.source, args.manifest)
    else:
        assert abs(sum(args.ratios) - 1) < 1e-9, "ratios must sum to 1"
        rows = random_split(dedupe(args.source), tuple(args.ratios), args.seed)

    for split in SPLITS:
        shutil.rmtree(args.out / split, ignore_errors=True)
    for split, label, src in rows:
        dst = args.out / split / label
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / src.name)

    if not args.manifest:
        out_manifest = args.out / "split_manifest.csv"
        with out_manifest.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "label", "filename"])
            w.writerows(sorted((s, l, p.name) for s, l, p in rows))
        print(f"Wrote {out_manifest}")

    counts = Counter((s, l) for s, l, _ in rows)
    labels = sorted({l for _, l, _ in rows})
    print(f"\n{'class':<16}" + "".join(f"{s:>12}" for s in SPLITS))
    for label in labels:
        print(f"{label:<16}" + "".join(f"{counts[(s, label)]:>12}" for s in SPLITS))
    print(f"{'total':<16}" + "".join(f"{sum(counts[(s, l)] for l in labels):>12}" for s in SPLITS))


if __name__ == "__main__":
    main()
