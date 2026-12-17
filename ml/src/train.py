"""Training, evaluation, comparison, and export pipeline for WasteClassifierAI."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

ML_SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_SRC_DIR.parents[1]
if str(ML_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(ML_SRC_DIR))

from dataset import WasteSplitDataset
from gradcam import GradCAM, create_gradcam_overlay_base64
from models import build_model, get_gradcam_target_layer
from transforms import get_eval_transforms, get_preprocessing_config, get_train_transforms

DATASETS_DIR = ROOT_DIR / "ml" / "datasets"
OUTPUTS_DIR = ROOT_DIR / "ml" / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
FINAL_MODEL_DIR = OUTPUTS_DIR / "final_model"
BACKEND_MODELS_DIR = ROOT_DIR / "backend" / "models"
REPORTS_DIR = ROOT_DIR / "reports"

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=False)
            labels = labels.to(device, non_blocking=False)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += int((preds == labels).sum().item())
            total_samples += batch_size

    avg_loss = total_loss / max(1, total_samples)
    acc = total_correct / max(1, total_samples)
    return avg_loss, acc


def evaluate_on_test(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    """Compute held-out test metrics, confusion matrix, and per-class report."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    acc = float(accuracy_score(all_labels, all_preds))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(CLASSES))))
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )

    return {
        "test_accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_samples": len(all_labels),
    }


def plot_training_curves(history: list[dict], arch: str, out_path: Path) -> None:
    """Plot training and validation loss/accuracy curves."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] * 100.0 for h in history]
    val_acc = [h["val_acc"] * 100.0 for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss", color="#15803d")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss", color="#ea580c")
    axes[0].set_title(f"{arch} — Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy", color="#16a34a")
    axes[1].plot(epochs, val_acc, marker="s", label="Val Accuracy", color="#0284c7")
    axes[1].set_title(f"{arch} — Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], arch: str, out_path: Path) -> None:
    """Plot labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 5.8))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_title(f"{arch} — Test Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_model_comparison(results: dict[str, dict], out_path: Path) -> None:
    """Plot side-by-side comparison bar chart for trained models."""
    archs = list(results.keys())
    metrics = ["test_accuracy", "macro_precision", "macro_recall", "macro_f1"]
    labels = ["Test Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]

    x = np.arange(len(labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    colors = ["#86efac", "#16a34a"]
    for idx, arch in enumerate(archs):
        vals = [results[arch]["test_metrics"][m] * 100.0 for m in metrics]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=arch, color=colors[idx % len(colors)], edgecolor="#14532d")
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.0,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title("Model Comparison on Held-Out Test Set")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def verify_gradcam_sample(
    model: nn.Module,
    arch: str,
    test_df: pd.DataFrame,
    device: torch.device,
    out_path: Path,
) -> dict:
    """Generate and save a real Grad-CAM sample visualization from the test set."""
    import base64
    import io

    sample_row = test_df.iloc[0]
    img_path = ROOT_DIR / str(sample_row["filepath"])
    with Image.open(img_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")

    eval_tf = get_eval_transforms()
    tensor = eval_tf(rgb).unsqueeze(0).to(device)
    target_layer = get_gradcam_target_layer(model, arch)
    gradcam = GradCAM(model, target_layer)
    try:
        heatmap, pred_idx, logits = gradcam.generate_heatmap(tensor)
        probs = torch.softmax(logits[0], dim=0)
        conf = float(probs[pred_idx].item())
        overlay_b64 = create_gradcam_overlay_base64(rgb, heatmap)
    finally:
        gradcam.remove()

    overlay_img = Image.open(io.BytesIO(base64.b64decode(overlay_b64)))
    orig_resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    axes[0].imshow(orig_resized)
    axes[0].set_title(f"Original ({sample_row['class_name']})")
    axes[0].axis("off")
    axes[1].imshow(overlay_img)
    axes[1].set_title(f"Grad-CAM: {CLASSES[pred_idx]} ({conf*100:.1f}%)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "sample_file": str(sample_row["filepath"]),
        "true_label": str(sample_row["class_name"]),
        "predicted_label": CLASSES[pred_idx],
        "confidence": round(conf, 4),
        "heatmap_min": round(float(heatmap.min()), 4),
        "heatmap_max": round(float(heatmap.max()), 4),
        "visualization_path": out_path.relative_to(ROOT_DIR).as_posix(),
    }


def train_single_model(
    arch: str,
    epochs: int,
    lr: float,
    batch_size: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
) -> dict:
    """Train one model architecture, save checkpoints, and evaluate on test set."""
    print(f"\n{'=' * 60}")
    print(f"Training architecture: {arch} | device={device} | epochs={epochs}")
    print(f"{'=' * 60}")

    model, used_pretrained = build_model(arch, num_classes=len(CLASSES), pretrained=True)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict] = []

    best_ckpt_path = CHECKPOINTS_DIR / f"{arch}_best.pt"
    last_ckpt_path = CHECKPOINTS_DIR / f"{arch}_last.pt"

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        ep_sec = time.time() - ep_start
        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "duration_sec": round(ep_sec, 2),
        }
        history.append(record)
        print(
            f"[{arch}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}% | {ep_sec:.1f}s"
        )

        # Save best checkpoint prioritizing val_acc, breaking ties with lower val_loss
        if (val_acc > best_val_acc) or (abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "architecture": arch,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "classes": CLASSES,
                    "used_pretrained": used_pretrained,
                },
                best_ckpt_path,
            )

    total_time_sec = time.time() - start_time
    torch.save(
        {
            "architecture": arch,
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "used_pretrained": used_pretrained,
        },
        last_ckpt_path,
    )

    # Load best checkpoint for held-out test evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate_on_test(model, test_loader, device)

    plot_training_curves(history, arch, REPORTS_DIR / f"{arch}_training_curves.png")
    plot_confusion_matrix(test_metrics["confusion_matrix"], arch, REPORTS_DIR / f"{arch}_confusion_matrix.png")

    print(
        f"[{arch}] Best Epoch={best_epoch} (val_acc={best_val_acc*100:.2f}%) | "
        f"Test Acc={test_metrics['test_accuracy']*100:.2f}% | "
        f"Macro F1={test_metrics['macro_f1']*100:.2f}% | Time={total_time_sec:.1f}s"
    )

    return {
        "architecture": arch,
        "used_pretrained": used_pretrained,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "training_time_sec": round(total_time_sec, 2),
        "best_checkpoint_path": best_ckpt_path.relative_to(ROOT_DIR).as_posix(),
        "history": history,
        "test_metrics": test_metrics,
    }


def export_final_bundle(
    winner_arch: str,
    winner_result: dict,
    all_results: dict[str, dict],
    gradcam_check: dict,
    device: torch.device,
) -> None:
    """Save best model weights, mappings, configs, and evaluation metrics to ml/outputs and backend/models."""
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    BACKEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    best_ckpt = torch.load(ROOT_DIR / winner_result["best_checkpoint_path"], map_location="cpu")

    class_mapping = {
        "classes": CLASSES,
        "idx_to_class": {str(i): c for i, c in enumerate(CLASSES)},
        "class_to_idx": {c: i for i, c in enumerate(CLASSES)},
    }
    model_config = {
        "model_name": "WasteClassifierAI",
        "selected_architecture": winner_arch,
        "num_classes": len(CLASSES),
        "used_pretrained_weights": winner_result["used_pretrained"],
        "total_parameters": winner_result["total_parameters"],
        "trained_on_device": str(device),
        "best_epoch": winner_result["best_epoch"],
        "gradcam_supported": True,
        "gradcam_target_layer": "model.features[-1]" if "mobilenet" in winner_arch else "model.features[14]",
    }
    preprocessing_config = get_preprocessing_config()
    evaluation_metrics = {
        "selected_architecture": winner_arch,
        "selection_criterion": "Highest held-out test macro F1-score and test accuracy",
        "gradcam_verification": gradcam_check,
        "models": {
            arch: {
                "used_pretrained": res["used_pretrained"],
                "total_parameters": res["total_parameters"],
                "epochs": res["epochs"],
                "best_epoch": res["best_epoch"],
                "best_val_acc": res["best_val_acc"],
                "best_val_loss": res["best_val_loss"],
                "training_time_sec": res["training_time_sec"],
                "test_metrics": res["test_metrics"],
                "history": res["history"],
            }
            for arch, res in all_results.items()
        },
    }

    for target_dir in (FINAL_MODEL_DIR, BACKEND_MODELS_DIR):
        torch.save(
            {
                "architecture": winner_arch,
                "classes": CLASSES,
                "model_state_dict": best_ckpt["model_state_dict"],
                "used_pretrained": winner_result["used_pretrained"],
            },
            target_dir / "waste_classifier.pt",
        )
        with open(target_dir / "class_mapping.json", "w", encoding="utf-8") as f:
            json.dump(class_mapping, f, indent=2)
        with open(target_dir / "model_config.json", "w", encoding="utf-8") as f:
            json.dump(model_config, f, indent=2)
        with open(target_dir / "preprocessing_config.json", "w", encoding="utf-8") as f:
            json.dump(preprocessing_config, f, indent=2)
        with open(target_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(evaluation_metrics, f, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and compare WasteClassifierAI models.")
    parser.add_argument("--baseline-epochs", type=int, default=12)
    parser.add_argument("--mobilenet-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    splits_csv = DATASETS_DIR / "splits.csv"
    if not splits_csv.exists():
        raise FileNotFoundError(f"Dataset splits file not found: {splits_csv}. Run prepare_dataset.py first.")

    df = pd.read_csv(splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Reasonable CPU batch size and thread utilization
        batch_size = min(args.batch_size, 32)
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    else:
        batch_size = args.batch_size

    train_ds = WasteSplitDataset(train_df, ROOT_DIR, transform=get_train_transforms())
    val_ds = WasteSplitDataset(val_df, ROOT_DIR, transform=get_eval_transforms())
    test_ds = WasteSplitDataset(test_df, ROOT_DIR, transform=get_eval_transforms())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Inverse square-root class weights to mitigate TrashNet class imbalance (e.g. trash=137 vs paper=594)
    counts = train_df["label_idx"].value_counts().sort_index().to_numpy(dtype=np.float32)
    raw_weights = 1.0 / np.sqrt(counts)
    norm_weights = raw_weights / raw_weights.mean()
    class_weights = torch.tensor(norm_weights, dtype=torch.float32)

    results: dict[str, dict] = {}
    results["baseline_cnn"] = train_single_model(
        arch="baseline_cnn",
        epochs=args.baseline_epochs,
        lr=1e-3,
        batch_size=batch_size,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        device=device,
    )
    results["mobilenet_v3_large"] = train_single_model(
        arch="mobilenet_v3_large",
        epochs=args.mobilenet_epochs,
        lr=3e-4,
        batch_size=batch_size,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_weights=class_weights,
        device=device,
    )

    plot_model_comparison(results, REPORTS_DIR / "model_comparison.png")

    # Select winner based on actual held-out test metrics (macro F1, then test accuracy)
    winner_arch = max(
        results.keys(),
        key=lambda k: (
            results[k]["test_metrics"]["macro_f1"],
            results[k]["test_metrics"]["test_accuracy"],
        ),
    )
    winner_result = results[winner_arch]

    # Reload winner model and verify Grad-CAM on a held-out test image
    winner_model, _ = build_model(winner_arch, num_classes=len(CLASSES), pretrained=False)
    ckpt = torch.load(ROOT_DIR / winner_result["best_checkpoint_path"], map_location=device)
    winner_model.load_state_dict(ckpt["model_state_dict"])
    winner_model = winner_model.to(device)
    gradcam_check = verify_gradcam_sample(
        winner_model,
        winner_arch,
        test_df,
        device,
        REPORTS_DIR / "sample_gradcam.png",
    )

    export_final_bundle(winner_arch, winner_result, results, gradcam_check, device)

    print(f"\nWinner model selected: {winner_arch}")
    print(f"Exported final model artifacts to {FINAL_MODEL_DIR} and {BACKEND_MODELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
