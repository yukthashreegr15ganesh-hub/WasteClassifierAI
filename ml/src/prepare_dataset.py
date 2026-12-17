"""Audit, deduplicate, and split the TrashNet dataset with zero data leakage."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
DATASETS_DIR = ROOT_DIR / "ml" / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
REPORTS_DIR = ROOT_DIR / "reports"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
RANDOM_SEED = 42


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) of an RGB image."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(h1: int, h2: int) -> int:
    """Compute Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def audit_images() -> tuple[list[dict], list[dict]]:
    """Inspect all raw images, validate integrity, and compute hashes."""
    valid_records: list[dict] = []
    corrupted_records: list[dict] = []

    for cls in CLASSES:
        cls_dir = RAW_DIR / cls
        if not cls_dir.exists():
            continue
        for file_path in sorted(cls_dir.iterdir()):
            if not file_path.is_file():
                continue
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    img_oriented = ImageOps.exif_transpose(img)
                    fmt = img.format or file_path.suffix.lstrip(".").upper()
                    mode = img_oriented.mode
                    width, height = img_oriented.size
                    rgb = img_oriented.convert("RGB")
                    rgb.load()
                    dhash_val = compute_dhash(rgb)
                sha256_val = compute_sha256(file_path)
                rel_path = file_path.relative_to(ROOT_DIR).as_posix()
                valid_records.append(
                    {
                        "filepath": rel_path,
                        "filename": file_path.name,
                        "class_name": cls,
                        "label_idx": CLASS_TO_IDX[cls],
                        "format": fmt,
                        "mode": mode,
                        "width": width,
                        "height": height,
                        "file_size_bytes": file_path.stat().st_size,
                        "sha256": sha256_val,
                        "dhash": dhash_val,
                    }
                )
            except Exception as exc:
                corrupted_records.append(
                    {
                        "filepath": file_path.relative_to(ROOT_DIR).as_posix(),
                        "class_name": cls,
                        "error": str(exc),
                    }
                )
    return valid_records, corrupted_records


def deduplicate_records(
    records: list[dict], near_dup_threshold: int = 2
) -> tuple[list[dict], dict]:
    """Remove exact SHA-256 duplicates and near-duplicate dHash images."""
    seen_sha: set[str] = set()
    kept_after_exact: list[dict] = []
    exact_duplicates: list[dict] = []

    for rec in records:
        if rec["sha256"] in seen_sha:
            exact_duplicates.append(
                {"filepath": rec["filepath"], "class_name": rec["class_name"], "reason": "exact_sha256"}
            )
            continue
        seen_sha.add(rec["sha256"])
        kept_after_exact.append(rec)

    kept_final: list[dict] = []
    near_duplicates: list[dict] = []
    kept_hashes: list[int] = []

    for rec in kept_after_exact:
        dh = rec["dhash"]
        is_near_dup = False
        for existing_hash in kept_hashes:
            if hamming_distance(dh, existing_hash) <= near_dup_threshold:
                is_near_dup = True
                break
        if is_near_dup:
            near_duplicates.append(
                {
                    "filepath": rec["filepath"],
                    "class_name": rec["class_name"],
                    "reason": f"dhash_hamming_le_{near_dup_threshold}",
                }
            )
            continue
        kept_hashes.append(dh)
        kept_final.append(rec)

    dup_report = {
        "exact_duplicates_removed": len(exact_duplicates),
        "near_duplicates_removed": len(near_duplicates),
        "near_dup_hamming_threshold": near_dup_threshold,
        "exact_duplicate_examples": exact_duplicates[:20],
        "near_duplicate_examples": near_duplicates[:20],
    }
    return kept_final, dup_report


def create_splits(records: list[dict]) -> pd.DataFrame:
    """Create reproducible stratified 70% train / 15% val / 15% test splits."""
    df = pd.DataFrame(records)
    # Format dhash as hex string for clean CSV serialization
    df["dhash_hex"] = df["dhash"].apply(lambda x: f"{x:016x}")
    df = df.drop(columns=["dhash"])

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=df["label_idx"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_df["label_idx"],
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # Verify zero overlap across splits
    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])
    assert len(train_paths & val_paths) == 0
    assert len(train_paths & test_paths) == 0
    assert len(val_paths & test_paths) == 0

    train_shas = set(train_df["sha256"])
    val_shas = set(val_df["sha256"])
    test_shas = set(test_df["sha256"])
    assert len(train_shas & val_shas) == 0
    assert len(train_shas & test_shas) == 0
    assert len(val_shas & test_shas) == 0

    return full_df


def plot_distribution(df: pd.DataFrame, out_path: Path) -> None:
    """Plot stacked bar chart of class distribution across splits."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    counts = df.groupby(["class_name", "split"]).size().unstack(fill_value=0)
    counts = counts.reindex(CLASSES)
    for col in ["train", "val", "test"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[["train", "val", "test"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#16a34a", "#4ade80", "#86efac"]
    counts.plot(kind="bar", stacked=True, ax=ax, color=colors, edgecolor="#14532d", linewidth=0.5)
    ax.set_title("WasteClassifierAI Dataset Distribution (Train / Val / Test)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Waste Category", fontsize=11)
    ax.set_ylabel("Number of Images", fontsize=11)
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Split")

    for idx, cls in enumerate(CLASSES):
        total = int(counts.loc[cls].sum())
        ax.text(idx, total + 8, str(total), ha="center", va="bottom", fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {RAW_DIR}")

    download_meta_path = DATASETS_DIR / "download_metadata.json"
    download_meta = {}
    if download_meta_path.exists():
        with open(download_meta_path, "r", encoding="utf-8") as f:
            download_meta = json.load(f)

    valid_records, corrupted_records = audit_images()
    cleaned_records, dup_report = deduplicate_records(valid_records, near_dup_threshold=2)
    df = create_splits(cleaned_records)

    splits_csv = DATASETS_DIR / "splits.csv"
    df.to_csv(splits_csv, index=False)

    class_distribution = {}
    for cls in CLASSES:
        sub = df[df["class_name"] == cls]
        class_distribution[cls] = {
            "total": int(len(sub)),
            "train": int((sub["split"] == "train").sum()),
            "val": int((sub["split"] == "val").sum()),
            "test": int((sub["split"] == "test").sum()),
        }

    formats = dict(Counter(df["format"]))
    modes = dict(Counter(df["mode"]))
    resolutions = dict(Counter(zip(df["width"], df["height"])))
    top_resolutions = {f"{w}x{h}": c for (w, h), c in sorted(resolutions.items(), key=lambda x: -x[1])[:5]}

    summary = {
        "dataset_name": "TrashNet",
        "repository": "https://github.com/garythung/trashnet",
        "license": "MIT",
        "source_used": download_meta.get("source_used", "github:garythung/trashnet"),
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "random_seed": RANDOM_SEED,
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "raw_valid_images": len(valid_records),
        "corrupted_images_removed": len(corrupted_records),
        "corrupted_details": corrupted_records,
        "deduplication": dup_report,
        "clean_total_images": int(len(df)),
        "split_totals": {
            "train": int((df["split"] == "train").sum()),
            "val": int((df["split"] == "val").sum()),
            "test": int((df["split"] == "test").sum()),
        },
        "class_distribution": class_distribution,
        "image_formats": formats,
        "image_modes": modes,
        "top_resolutions": top_resolutions,
    }

    summary_path = DATASETS_DIR / "dataset_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_distribution(df, REPORTS_DIR / "dataset_class_distribution.png")
    print("Dataset preparation complete.")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("corrupted_details", "deduplication")}, indent=2))
    print("Deduplication summary:", json.dumps({k: v for k, v in dup_report.items() if "examples" not in k}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
