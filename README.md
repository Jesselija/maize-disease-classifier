# Maize Leaf Disease Classifier

A phone camera model that tells a farmer whether a maize leaf is **healthy** or has **northern leaf blight**, **common rust** or **gray leaf spot**. It also says when the photo isn't a maize leaf at all. It powers **Maize Doctor**, a Flutter app that runs the model fully offline on the phone.

| | |
|---|---|
| **Model** | YOLOv8n-cls (1.4M parameters), fine-tuned from ImageNet weights |
| **Test accuracy** | **95.1%** (PyTorch) · **94.5%** (on-device TFLite) on 671 unseen images |
| **Macro F1** | 0.943 |
| **Size / speed** | 5.5 MB TFLite · ~9 ms per image on a laptop CPU |

## Why

Maize is the staple crop for millions of smallholder farmers in East Africa. Foliar diseases like gray leaf spot and northern leaf blight can cut yields sharply. Farmers usually only find out when an extension officer visits. A model that runs offline on a cheap Android phone gives a first opinion straight away, in the field, without a data connection.

## Results

Scored on a held-out **test set the model never saw during training or model selection** (`src/evaluate.py`):

![Test set confusion matrix](results/maize_yolov8n_cls/confusion_matrix.png)

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Background (not a maize leaf) | 1.000 | 0.921 | 0.959 | 38 |
| Blight | 0.884 | 0.954 | 0.918 | 175 |
| Common rust | 0.984 | 0.959 | 0.972 | 196 |
| Gray leaf spot | 0.901 | 0.839 | 0.869 | 87 |
| Healthy | 1.000 | 1.000 | 1.000 | 175 |
| **Overall accuracy** | | | **0.951** | 671 |

**How it behaves in the app.** The app rejects a photo when the model predicts Background or its confidence is below 65%. With the exported TFLite model and the app's own preprocessing:

- 94.7% of non-leaf photos are correctly turned away (36 of 38).
- 2.8% of real leaf photos are asked to be retaken.
- Accuracy on the leaf photos it does accept is **96.4%**.

### What the model gets wrong

19 of the 33 errors are **gray leaf spot ↔ blight**. That's expected: both diseases make long, grey-to-tan lesions, and they're hardest to tell apart early on. While cleaning the data I also found two images filed under *both* classes in the source dataset, so the labels for these two diseases are noisy too. Every wrong prediction is listed in [`results/maize_yolov8n_cls/misclassified.csv`](results/maize_yolov8n_cls/misclassified.csv) for inspection.

### A lesson in data leakage: 99.6% → 95.1%

The first version of this model reported **99.6% validation accuracy**. That was too good. A check showed the original `train/` and `validation/` folders shared 4,364 of about 4,365 images, so the model was being graded on photos it had already trained on.

I rebuilt the splits from one folder per class into non-overlapping 70/15/15 train/validation/test sets, seeded so they're reproducible. Then I retrained and kept the test set untouched until the final evaluation. A hash check confirms no image appears in more than one split. **95.1% is the honest number.** It's lower, but it's the one to expect on new photos.

## Data

- **Disease and healthy leaves:** the public [Corn or Maize Leaf Disease Dataset](https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset) on Kaggle (built from PlantVillage and PlantDoc). See the dataset page for its licence.
- **Background class:** about 250 photos gathered for this project, including test scans from the app (field scenes, other plants, objects), so the app can say "this isn't a maize leaf" instead of forcing a diagnosis.

| Split | Background | Blight | Common rust | Gray leaf spot | Healthy | Total |
|---|---|---|---|---|---|---|
| Train | 173 | 802 | 914 | 401 | 813 | 3,103 |
| Validation | 37 | 171 | 195 | 86 | 174 | 663 |
| Test | 38 | 175 | 196 | 87 | 175 | 671 |

The images aren't in this repo. [`data/split_manifest.csv`](data/split_manifest.csv) lists exactly which file went into which split, so the split can be rebuilt.

## Method

- **Model:** YOLOv8n-cls (Ultralytics) with ImageNet-pretrained weights. It was chosen because it's small enough for a low-end phone and fast on CPU.
- **Input:** 224×224 RGB.
- **Training:** 10 epochs, AdamW (lr 0.001), batch 16, early-stopping patience 15. The best epoch was picked by validation accuracy (96.2%).
- **Augmentation:** rotation ±20°, translate 15%, scale 25%, shear 5°, horizontal flip 0.5, vertical flip 0.2, RandAugment and random erasing.
- **Deployment:** exported to float32 TFLite and run with `tflite_flutter` in the app. The pipeline is: resize to 224×224 → scale to [0, 1] → softmax → Background/confidence rejection rule.

## Reproduce it

```bash
pip install -r requirements.txt

# 1. Put the raw class folders (Background/, Blight/, ...) in data/raw/, then rebuild the exact split
python src/make_splits.py --source data/raw --out data/splits --manifest data/split_manifest.csv

# 2. Train and export to TFLite (CPU works; add --device mps on Apple silicon)
python src/train.py --data data/splits --export-tflite

# 3. Score on the test set
python src/evaluate.py --data data/splits --model models/maize_yolov8n_cls.pt
python src/evaluate.py --data data/splits --model models/maize_disease_model.tflite

# 4. Try it on your own photo
python src/predict.py my_leaf.jpg
```

Leave out `--manifest` in step 1 to make a fresh seeded split. It removes exact duplicates and images with conflicting labels first.

## Project layout

```
src/
  make_splits.py   build or rebuild leak-free train/validation/test folders
  train.py         fine-tune YOLOv8n-cls and export to TFLite
  evaluate.py      test-set metrics, confusion matrix, list of mistakes
  predict.py       classify photos with the app's rules
  common.py        shared TFLite runner and helpers
models/            trained weights (.pt) and on-device model (.tflite)
results/           metrics, confusion matrices, training curves, misclassified images
notebooks/         the original training notebook
data/              split manifest (images not included)
```

## Limitations and next steps

- **Field photos.** Most training images are clean, close-up leaf shots. Real photos from a farm, with several leaves, harsh sun or blur, will be harder. The next step is a small test set of photos taken on local farms, to measure that gap honestly.
- **More Background photos.** About 250 non-leaf images is thin. A few of them were called "Blight", and only the confidence threshold caught them.
- **Gray leaf spot vs blight.** Options: more gray leaf spot examples (it's the smallest disease class), relabelling the noisy images, and a larger backbone such as YOLOv8s-cls or EfficientNet, compared under the same split.
- **Explainability.** Grad-CAM heatmaps would show whether the model looks at the lesions or at the background.

## Licence

This project builds on Ultralytics YOLOv8, which is licensed under [AGPL-3.0](https://ultralytics.com/license), so the trained model and this code are shared under AGPL-3.0 too.
