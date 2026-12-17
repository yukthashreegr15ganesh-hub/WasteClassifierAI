# WasteClassifierAI REST API Documentation

Base URL (local development): `http://127.0.0.1:8000`

Interactive OpenAPI / Swagger docs: `http://127.0.0.1:8000/docs`

---

## 1. `GET /health`

Check whether the API, trained PyTorch model, and SQLite database are ready.

**Response (`200 OK`):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "database_ready": true,
  "selected_architecture": "mobilenet_v3_large",
  "device": "cpu"
}
```

---

## 2. `GET /api/v1/model-info`

Return model metadata, preprocessing configuration, and held-out test comparison metrics.

---

## 3. `GET /api/v1/classes`

Return the 6 waste categories along with structured general recycling guidance, preparation tips, and location-specific rule disclaimers.

---

## 4. `POST /api/v1/predict`

Classify a waste image (`multipart/form-data` field `file`).

- **Supported Formats:** JPEG (`.jpg`, `.jpeg`), PNG (`.png`), WEBP (`.webp`)
- **Maximum Size:** 10 MB (`413` returned if exceeded)
- **Validation Errors (`400 Bad Request`):** Empty file, unsupported MIME/extension, or corrupted image bytes.

**Response (`200 OK`):**
- `prediction_id`: SQLite record ID
- `predicted_category`: Top predicted class (`cardboard`, `glass`, `metal`, `paper`, `plastic`, or `trash`)
- `confidence`: Top confidence percentage (`0–100`)
- `top_three`: Top-3 classes with `category`, `confidence`, and `probability`
- `gradcam_available`: Boolean flag
- `gradcam_image`: Base64 PNG data URL (`data:image/png;base64,...`) showing the Grad-CAM overlay
- `disposal_guidance`: Bin suggestion, general recycling guidance, and local rules disclaimer
- `image_metadata`: Sanitized filename, format, dimensions, byte size, and SHA-256 digest
- `created_at`: UTC ISO-8601 timestamp

---

## 5. `GET /api/v1/history?limit=100`

Retrieve stored prediction records (`items`), count (`total`), and aggregate dashboard `summary` (`total_predictions`, `most_frequent_category`, `category_distribution`).

---

## 6. `DELETE /api/v1/history/{id}`

Delete a prediction record by ID from SQLite. Returns `200 OK` if deleted or `404 Not Found` if the ID does not exist.
