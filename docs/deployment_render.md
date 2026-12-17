# Backend Deployment Guide — Render Free

## Overview

The FastAPI backend (`waste-classifier-ai-api`) is configured via [`render.yaml`](../render.yaml) to deploy directly from GitHub (`main` branch) on Render's **Free** web service plan.

- **Service Name:** `waste-classifier-ai-api`
- **Expected URL:** `https://waste-classifier-ai-api.onrender.com`
- **Root Directory:** `.` (repository root, required so `backend.*` imports resolve cleanly)
- **Health Check:** `/health`

## Model & Build Optimization

- The trained model weights (`backend/models/waste_classifier.pt`, ~16.25 MB) and metadata JSON files are tracked directly in Git and fit comfortably within GitHub and Render Free limits.
- During build, `render.yaml` installs CPU-only PyTorch (`torch==2.3.1` + `torchvision==0.18.1` from `https://download.pytorch.org/whl/cpu`) before `backend/requirements.txt`, avoiding multi-gigabyte CUDA wheels that would exceed Render Free memory/disk budgets.
- Runtime runs with `--workers 1` and `WASTE_TORCH_THREADS=1` (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) to stay safely within Render Free's 512 MB RAM limit.

## Production Environment Variables

| Variable | Value in `render.yaml` | Purpose |
| --- | --- | --- |
| `PYTHON_VERSION` | `3.10.11` | Matches tested Python runtime and prebuilt CPU PyTorch wheels |
| `WASTE_DB_PATH` | `/tmp/waste_classifier.db` | Places SQLite database in writable `/tmp` on Render |
| `WASTE_TORCH_THREADS` | `1` | Caps PyTorch intra-op CPU threads to minimize RAM footprint |
| `WASTE_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allows local Vite frontend testing (can be narrowed later) |
| `WASTE_CORS_ORIGIN_REGEX` | `^https://([a-z0-9-]+\.)?(web\.app\|firebaseapp\.com)$` | Allows future Firebase Hosting frontend origins; tighten to your exact Firebase URL once deployed |

## Render Free Filesystem & Runtime Limitations

1. **Ephemeral Filesystem:** Render Free instances do not provide persistent disk storage across deploys or service restarts. SQLite prediction history stored at `/tmp/waste_classifier.db` resets whenever the container restarts or redeploys.
2. **In-Memory Image Handling:** Uploaded images are validated and processed in memory (`MAX_UPLOAD_SIZE_BYTES` default 10 MB) and are not stored on disk, avoiding disk exhaustion.
3. **Cold Starts:** Render Free web services spin down after 15 minutes of inactivity; the first request after idle takes ~30–60 seconds while the container boots and loads the PyTorch model.
4. **Memory Ceiling (512 MB RAM):** Keep `--workers 1` and CPU-only PyTorch wheels; adding multiple Uvicorn workers on Free tier risks out-of-memory kills.
