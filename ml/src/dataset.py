"""PyTorch Dataset for WasteClassifierAI splits."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
from PIL import Image, ImageOps
from torch.utils.data import Dataset


class WasteSplitDataset(Dataset):
    """Dataset reading image filepaths and integer labels from a split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        transform: Callable | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.root_dir = root_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.root_dir / str(row["filepath"])
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb)
        else:
            tensor = rgb
        label = int(row["label_idx"])
        return tensor, label
