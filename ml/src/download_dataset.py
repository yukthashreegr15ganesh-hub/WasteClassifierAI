"""Download TrashNet dataset from official sources (GitHub / Hugging Face)."""

from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "ml" / "datasets"
RAW_DIR = DATASETS_DIR / "raw"

EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
GITHUB_ZIP_URL = (
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
)


def download_from_github(dest_zip: Path) -> bool:
    """Download dataset-resized.zip from garythung/trashnet GitHub repo."""
    print(f"Attempting download from GitHub: {GITHUB_ZIP_URL}")
    req = urllib.request.Request(
        GITHUB_ZIP_URL,
        headers={"User-Agent": "WasteClassifierAI/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_zip, "wb") as out:
        chunk_size = 1024 * 256
        total = 0
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    print(f"Downloaded {total / (1024 * 1024):.2f} MB to {dest_zip}")
    return dest_zip.exists() and dest_zip.stat().st_size > 1_000_000


def extract_github_zip(zip_path: Path) -> dict:
    """Extract dataset-resized.zip into ml/datasets/raw/<class>/."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    extracted_counts: dict[str, int] = {c: 0 for c in EXPECTED_CLASSES}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            # Skip macOS metadata files if any
            if "__MACOSX" in parts or Path(member.filename).name.startswith("._"):
                continue
            # Expected: dataset-resized/<class>/<filename>
            matched_class = None
            for cls in EXPECTED_CLASSES:
                if cls in parts:
                    matched_class = cls
                    break
            if matched_class is None:
                continue
            filename = Path(member.filename).name
            if not filename:
                continue
            target_dir = RAW_DIR / matched_class
            target_dir.mkdir(parents=True, exist_ok=True)
            target_file = target_dir / filename
            with zf.open(member) as src, open(target_file, "wb") as dst:
                dst.write(src.read())
            extracted_counts[matched_class] += 1

    return extracted_counts


def download_from_huggingface() -> dict:
    """Fallback: download garythung/trashnet via Hugging Face datasets library."""
    from datasets import load_dataset

    print("Attempting download from Hugging Face: garythung/trashnet")
    ds = load_dataset("garythung/trashnet")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    split_name = "train" if "train" in ds else list(ds.keys())[0]
    split = ds[split_name]
    label_feature = split.features["label"]
    names = label_feature.names if hasattr(label_feature, "names") else EXPECTED_CLASSES
    extracted_counts: dict[str, int] = {c: 0 for c in EXPECTED_CLASSES}

    for idx, row in enumerate(split):
        cls_name = names[row["label"]].lower()
        if cls_name not in extracted_counts:
            continue
        img = row["image"]
        target_dir = RAW_DIR / cls_name
        target_dir.mkdir(parents=True, exist_ok=True)
        extracted_counts[cls_name] += 1
        out_path = target_dir / f"{cls_name}_{idx:04d}.jpg"
        img.convert("RGB").save(out_path, format="JPEG", quality=95)

    return extracted_counts


def main() -> int:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATASETS_DIR / "dataset-resized.zip"

    # Check if already extracted
    if RAW_DIR.exists() and all((RAW_DIR / c).exists() and any((RAW_DIR / c).iterdir()) for c in EXPECTED_CLASSES):
        counts = {c: len(list((RAW_DIR / c).glob("*"))) for c in EXPECTED_CLASSES}
        print("Dataset already present in raw directory:", counts)
        return 0

    source_used = None
    counts: dict[str, int] = {}

    try:
        if not zip_path.exists():
            download_from_github(zip_path)
        counts = extract_github_zip(zip_path)
        source_used = "github:garythung/trashnet/data/dataset-resized.zip"
    except Exception as github_err:
        print(f"GitHub download failed: {github_err}", file=sys.stderr)
        try:
            counts = download_from_huggingface()
            source_used = "huggingface:garythung/trashnet"
        except Exception as hf_err:
            print(f"Hugging Face download failed: {hf_err}", file=sys.stderr)
            return 1

    total = sum(counts.values())
    if total == 0:
        print("No images were extracted!", file=sys.stderr)
        return 1

    meta = {
        "dataset_name": "TrashNet",
        "repository": "https://github.com/garythung/trashnet",
        "license": "MIT",
        "source_used": source_used,
        "raw_counts": counts,
        "raw_total": total,
    }
    with open(DATASETS_DIR / "download_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Successfully downloaded TrashNet:", json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
