"""Live full-stack integration test: launches Uvicorn + Vite, probes via Vite proxy, and cleans up."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = ROOT_DIR / "frontend"


def main() -> int:
    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    frontend_proc = subprocess.Popen(
        [
            "node",
            str(FRONTEND_DIR / "node_modules" / "vite" / "bin" / "vite.js"),
            "--host",
            "127.0.0.1",
            "--port",
            "5173",
        ],
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    with httpx.Client(trust_env=False) as client:
        try:
            for _ in range(40):
                if backend_proc.poll() is not None:
                    out = backend_proc.stdout.read() if backend_proc.stdout else ""
                    raise RuntimeError(f"Backend exited early:\n{out}")
                if frontend_proc.poll() is not None:
                    out = frontend_proc.stdout.read() if frontend_proc.stdout else ""
                    raise RuntimeError(f"Frontend exited early:\n{out}")
                try:
                    r = client.get("http://127.0.0.1:5173/health", timeout=2.0)
                    if r.status_code == 200 and r.json().get("model_loaded"):
                        break
                except Exception as exc:
                    last_err = repr(exc)
                time.sleep(0.75)
            else:
                for name, p in (("backend", backend_proc), ("frontend", frontend_proc)):
                    try:
                        p.terminate()
                        out, _ = p.communicate(timeout=3)
                        print(f"--- {name} output ---\n{out}")
                    except Exception as exc:
                        print(f"--- {name} read error: {exc} ---")
                raise RuntimeError(f"Servers did not become healthy via Vite proxy within 30s (last_err={last_err})")

            health = client.get("http://127.0.0.1:5173/health", timeout=5.0).json()
            print("1. Proxy /health:", health)

            html = client.get("http://127.0.0.1:5173/", timeout=5.0)
            assert html.status_code == 200 and "WasteClassifierAI" in html.text
            print("2. Frontend HTML served via Vite: OK")

            info = client.get("http://127.0.0.1:5173/api/v1/model-info", timeout=5.0).json()
            print(
                "3. Model Info via proxy:",
                info["selected_architecture"],
                info["evaluation_summary"]["selected_model_test_metrics"]["test_accuracy"],
            )

            sample_img = ROOT_DIR / "ml" / "datasets" / "raw" / "cardboard" / "cardboard1.jpg"
            with open(sample_img, "rb") as f:
                pred = client.post(
                    "http://127.0.0.1:5173/api/v1/predict",
                    files={"file": ("cardboard1.jpg", f.read(), "image/jpeg")},
                    timeout=20.0,
                )
            assert pred.status_code == 200, pred.text
            pdata = pred.json()
            print(
                "4. Real Prediction:",
                pdata["predicted_category"],
                f"{pdata['confidence']}%",
                "Grad-CAM:",
                pdata["gradcam_available"],
                "Top3:",
                [(x["category"], x["confidence"]) for x in pdata["top_three"]],
            )
            assert pdata["gradcam_available"] is True
            assert pdata["gradcam_image"].startswith("data:image/png;base64,")

            hist = client.get("http://127.0.0.1:5173/api/v1/history", timeout=5.0).json()
            assert any(item["id"] == pdata["prediction_id"] for item in hist["items"])
            print("5. History verified, total records:", hist["summary"]["total_predictions"])

            dele = client.delete(
                f"http://127.0.0.1:5173/api/v1/history/{pdata['prediction_id']}", timeout=5.0
            )
            assert dele.status_code == 200 and dele.json()["deleted"] is True
            print("6. History delete verified:", dele.json())

            bad = client.post(
                "http://127.0.0.1:5173/api/v1/predict",
                files={"file": ("bad.txt", b"not-an-image", "text/plain")},
                timeout=5.0,
            )
            assert bad.status_code == 400
            print("7. Invalid file error handling verified (400):", bad.json()["detail"])
            return 0
        finally:
            for proc in (frontend_proc, backend_proc):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
