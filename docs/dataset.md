# Dataset Documentation — TrashNet

## 1. Source & License

- **Dataset Name:** TrashNet
- **Repository:** <https://github.com/garythung/trashnet>
- **Archive Used:** `data/dataset-resized.zip`
- **License:** MIT License (permissive open-source license allowing research, modification, and redistribution with copyright notice).
- **Target Categories (6):** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`

## 2. Raw Dataset Audit & Deduplication

Every image in the raw archive was verified with Pillow (`Image.verify()` + full RGB decode after EXIF orientation normalization):

- **Raw valid images:** 2,527
- **Corrupted or unreadable files removed:** 0
- **Image format / mode / resolution:** 100% JPEG, RGB, `512 × 384`
- **Exact SHA-256 duplicates removed:** 3
- **Near-duplicate perceptual dHash images removed (Hamming distance ≤ 2):** 29
- **Clean deduplicated total:** **2,495 images**

Deduplication was performed **before** train/validation/test splitting so identical or near-identical images cannot leak across evaluation splits.

## 3. Reproducible Stratified Splits

Splits were generated with `sklearn.model_selection.train_test_split` using `random_state=42` in a 70% / 15% / 15% ratio (`train=1746`, `val=374`, `test=375`), with zero filepath or SHA-256 overlap verified programmatically.

| Class | Label Index | Total (Clean) | Train (70%) | Validation (15%) | Test (15%) |
| --- | --- | --- | --- | --- | --- |
| `cardboard` | 0 | 400 | 280 | 60 | 60 |
| `glass` | 1 | 500 | 350 | 75 | 75 |
| `metal` | 2 | 407 | 285 | 61 | 61 |
| `paper` | 3 | 574 | 402 | 86 | 86 |
| `plastic` | 4 | 478 | 334 | 72 | 72 |
| `trash` | 5 | 136 | 95 | 20 | 21 |
| **Total** | — | **2,495** | **1,746** | **374** | **375** |

## 4. Observations & Class Imbalance

- `paper` is the largest class (574 clean images), while `trash` is the smallest (136 clean images).
- To mitigate class imbalance during training, inverse square-root class weights are passed to `CrossEntropyLoss` alongside spatial and color augmentations.
- Visualization: see `reports/dataset_class_distribution.png`.
