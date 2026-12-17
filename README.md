# WasteClassifierAI
### Classify Waste. Enable Smarter Recycling.

**Portfolio Project #35** — An end-to-end waste image classification and recycling guidance web application built with **PyTorch**, **Grad-CAM**, **FastAPI**, **SQLite**, and **React + TypeScript + Tailwind CSS**.

---

## Features

- **Real PyTorch Waste Image Classification** across 6 categories: `cardboard`, `glass`, `metal`, `paper`, `plastic`, and `trash`.
- **Model Comparison & Transfer Learning:** Benchmarks a custom 4-block `BaselineCNN` trained from scratch against transfer-learned `MobileNetV3-Large` (`95.47%` held-out test accuracy, `95.38%` Macro F1).
- **Grad-CAM Explainability:** Generates a spatial heatmap overlay showing which regions of the uploaded image influenced the model's prediction.
- **Leakage-Free Dataset Pipeline:** Downloads TrashNet (MIT license), verifies image integrity, removes exact (SHA-256) and perceptual (dHash) duplicates, and creates stratified 70/15/15 splits.
- **FastAPI REST API & SQLite Persistence:** Strict JPEG/PNG/WEBP validation, top-3 class probabilities, disposal guidance, and prediction history CRUD.
- **Light-Theme Environmental Web UI (7 Pages):** Home Dashboard, Image Classifier, Prediction Results, Waste Category Guide, Prediction History, About Project, and Contact / Information.

---

## Tech Stack

- **Machine Learning:** Python 3.10, PyTorch, Torchvision, OpenCV, Pillow, scikit-learn, Matplotlib, Seaborn
- **Backend & Database:** FastAPI, Uvicorn, Pydantic, SQLite
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, React Router, Lucide Icons
- **Testing:** `pytest` + `TestClient` (backend), `Vitest` + `@testing-library/react` (frontend)

---

## Folder Structure

```text
WasteClassifierAI/
├── backend/
│   ├── app/            # FastAPI entrypoint, config, Pydantic schemas
│   ├── database/       # SQLite persistence layer
│   ├── models/         # Exported final model weights, configs, metrics
│   ├── services/       # Inference service, Grad-CAM, waste guidance
│   ├── tests/          # Backend API & real inference tests
│   └── requirements.txt
├── frontend/
│   ├── public/         # Static assets (leaf icon)
│   ├── src/
│   │   ├── components/ # Navbar, Footer
│   │   ├── context/    # Latest prediction state
│   │   ├── pages/      # 7 application pages
│   │   ├── services/   # Typed API client
│   │   ├── types/      # TypeScript interfaces
│   │   └── utils/      # Styling & formatting helpers
│   ├── tests/          # Vitest + Testing Library suite
│   └── package.json
├── ml/
│   ├── datasets/       # TrashNet raw data, splits.csv, dataset_summary.json
│   ├── notebooks/      # Exploration & evaluation notebook
│   ├── outputs/        # Checkpoints & final exported model bundle
│   ├── src/            # Download, deduplication, models, Grad-CAM, training
│   └── requirements.txt
├── reports/            # Generated training curves, confusion matrices, Grad-CAM sample
├── docs/               # Dataset, training/evaluation, API, limitations docs
├── .gitignore
└── README.md
```

---

## Model Evaluation Summary (TrashNet Held-Out Test Set, n = 375)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| `baseline_cnn` (12 epochs, scratch) | 66.67% | 68.16% | 65.81% | 65.96% |
| `mobilenet_v3_large` (10 epochs, ImageNet) | **95.47%** | **96.16%** | **94.92%** | **95.38%** |

See [docs/model_training_and_evaluation.md](docs/model_training_and_evaluation.md) and [docs/dataset.md](docs/dataset.md) for full details.

---

## Installation & Local Setup (Windows PowerShell)

### 1. Backend & ML Dependencies

```powershell
cd WasteClassifierAI
pip install -r backend/requirements.txt
# Optional (only needed to re-download or retrain models):
pip install -r ml/requirements.txt
```

### 2. Frontend Dependencies

```powershell
cd WasteClassifierAI/frontend
npm install
```

---

## Running the Application Locally

### Start the FastAPI Backend (Port `8000`)

From the project root (`WasteClassifierAI`):

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

API docs available at `http://127.0.0.1:8000/docs`.

### Start the React Frontend (Port `5173`)

In a second terminal:

```powershell
cd WasteClassifierAI/frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser.

---

## Retraining the ML Pipeline (Optional)

Pre-trained and evaluated model artifacts are already exported in `backend/models/` and `ml/outputs/final_model/`. To reproduce dataset preparation and model training from scratch:

```powershell
cd WasteClassifierAI
python ml/src/download_dataset.py
python ml/src/prepare_dataset.py
python ml/src/train.py --baseline-epochs 12 --mobilenet-epochs 10 --batch-size 32
```

---

## Running Tests

### Backend Tests

```powershell
cd WasteClassifierAI
pytest backend/tests/test_api.py -v
```

### Frontend Tests & Production Build

```powershell
cd WasteClassifierAI/frontend
npm test
npm run build
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service, model, and SQLite health status |
| `GET` | `/api/v1/model-info` | Architecture, preprocessing, and test metrics |
| `GET` | `/api/v1/classes` | All 6 waste categories and recycling guidance |
| `POST` | `/api/v1/predict` | Classify uploaded JPEG/PNG/WEBP image + Grad-CAM |
| `GET` | `/api/v1/history` | Retrieve prediction history and summary stats |
| `DELETE` | `/api/v1/history/{id}` | Delete a prediction record by ID |

Full details: [docs/api.md](docs/api.md)

---

## Visual Reports & Application Views

Generated ML evaluation plots are saved in `reports/`:
- `reports/dataset_class_distribution.png`
- `reports/model_comparison.png`
- `reports/mobilenet_v3_large_training_curves.png`
- `reports/mobilenet_v3_large_confusion_matrix.png`
- `reports/sample_gradcam.png`

*(Add local UI screenshots here when capturing demos for your portfolio repository.)*
