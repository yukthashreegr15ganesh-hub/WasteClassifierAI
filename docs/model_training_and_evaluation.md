# Model Training & Evaluation Report — WasteClassifierAI

## 1. Training Configuration

- **Framework:** PyTorch (`2.3.1+cpu`) & Torchvision
- **Hardware:** CPU (16-core host, `batch_size=32`, 8 PyTorch CPU threads)
- **Random Seed:** `42`
- **Loss Function:** `CrossEntropyLoss` with inverse square-root class weights (to address TrashNet class imbalance) and `label_smoothing=0.05`
- **Optimizer & Scheduler:** `AdamW` (`weight_decay=1e-4`) + `CosineAnnealingLR`
- **Preprocessing (`224 × 224` RGB):**
  - **Train:** `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(15°)`, `ColorJitter(0.15, 0.15, 0.15, 0.05)`, `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
  - **Validation / Test / Inference:** `Resize((224, 224))`, `ToTensor()`, `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

---

## 2. Model Comparison (Held-Out Test Set, n = 375)

| Metric | `baseline_cnn` (12 epochs, scratch) | `mobilenet_v3_large` (10 epochs, ImageNet) |
| --- | --- | --- |
| Total Parameters | 422,566 | 4,209,718 |
| Pretrained Weights | No | Yes (`MobileNet_V3_Large_Weights.DEFAULT`) |
| Best Validation Epoch | 11 / 12 | 10 / 10 |
| Best Validation Accuracy | 67.38% | **94.12%** |
| Held-Out Test Accuracy | 66.67% | **95.47%** |
| Macro Precision | 68.16% | **96.16%** |
| Macro Recall | 65.81% | **94.92%** |
| Macro F1-Score | 65.96% | **95.38%** |
| Training Time (CPU) | 876.28 s | 675.85 s |

**Selected Model:** `mobilenet_v3_large` (outperformed the scratch CNN baseline by +28.80 percentage points in test accuracy and +29.42 points in Macro F1).

---

## 3. Per-Class Test Performance (`mobilenet_v3_large`)

| Class | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| `cardboard` | 100.00% | 96.67% | 98.31% | 60 |
| `glass` | 95.71% | 89.33% | 92.41% | 75 |
| `metal` | 87.14% | 100.00% | 93.13% | 61 |
| `paper` | 95.56% | 100.00% | 97.73% | 86 |
| `plastic` | 98.53% | 93.06% | 95.71% | 72 |
| `trash` | 100.00% | 90.48% | 95.00% | 21 |
| **Macro Avg** | **96.16%** | **94.92%** | **95.38%** | **375** |

### Confusion Matrix (`mobilenet_v3_large`, rows = True, cols = Predicted)

Order: `[cardboard, glass, metal, paper, plastic, trash]`

```text
[[58,  0,  0,  2,  0,  0],
 [ 0, 67,  6,  1,  1,  0],
 [ 0,  0, 61,  0,  0,  0],
 [ 0,  0,  0, 86,  0,  0],
 [ 0,  3,  2,  0, 67,  0],
 [ 0,  0,  1,  1,  0, 19]]
```

---

## 4. Visual Explainability (Grad-CAM) & Reports

- Grad-CAM targets `model.features[-1]` on `mobilenet_v3_large` (with inplace activations disabled so gradient hooks compute cleanly).
- Verification on `ml/datasets/raw/glass/glass1.jpg` predicted `glass` (97.43% confidence) with a valid `[0.0, 1.0]` saliency heatmap saved to `reports/sample_gradcam.png`.
- Visual charts in `reports/`:
  - `reports/dataset_class_distribution.png`
  - `reports/baseline_cnn_training_curves.png`
  - `reports/baseline_cnn_confusion_matrix.png`
  - `reports/mobilenet_v3_large_training_curves.png`
  - `reports/mobilenet_v3_large_confusion_matrix.png`
  - `reports/model_comparison.png`
  - `reports/sample_gradcam.png`
