from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.tabular import TabularPreprocessor, encode_targets

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_image_transforms(image_size: int = 224, is_train: bool = True) -> transforms.Compose:
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(20),
                transforms.RandomVerticalFlip(0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_image_index(root_dir: str | Path) -> dict[str, Path]:
    root = Path(root_dir)
    index: dict[str, Path] = {}
    for p in sorted(root.rglob("*.png")):
        if p.name in index:
            raise ValueError(f"duplicate image filename under {root}: {p.name}")
        index[p.name] = p
    return index


def apply_tabular_dropout(
    cat_features: torch.Tensor,
    num_features: torch.Tensor,
    feature_drop_prob: float = 0.0,
    full_drop_prob: float = 0.0,
    n_num_base: int = 3,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cat = cat_features.clone()
    num = num_features.clone()

    if full_drop_prob > 0.0:
        if cat.ndim == 1:
            drop_all = bool(torch.rand((), generator=generator).item() < full_drop_prob)
            if drop_all:
                cat.zero_()
                num[:n_num_base] = 0.0
                num[n_num_base:] = 1.0
                return cat, num
        else:
            drop_mask = torch.rand(cat.shape[0], generator=generator) < full_drop_prob
            if torch.any(drop_mask):
                cat[drop_mask] = 0
                num[drop_mask, :n_num_base] = 0.0
                num[drop_mask, n_num_base:] = 1.0

    if feature_drop_prob > 0.0:
        if feature_drop_prob >= 1.0:
            cat.zero_()
            num[..., :n_num_base] = 0.0
            num[..., n_num_base:] = 1.0
            return cat, num
        cat_mask = torch.rand(cat.shape, generator=generator) < feature_drop_prob
        cat = cat.masked_fill(cat_mask, 0)
        num_mask = torch.rand((*num.shape[:-1], n_num_base), generator=generator) < feature_drop_prob
        num[..., :n_num_base] = num[..., :n_num_base].masked_fill(num_mask, 0.0)
        num[..., n_num_base:] = torch.where(num_mask, torch.ones_like(num[..., n_num_base:]), num[..., n_num_base:])

    return cat, num


class MultimodalPADDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: str | Path,
        preprocessor: TabularPreprocessor,
        image_rel_paths: Mapping[str, str] | None = None,
        transform: transforms.Compose | None = None,
        image_size: int = 224,
        ack_as_positive: bool = False,
        is_train: bool = False,
        tab_feature_dropout: float = 0.0,
        tab_full_dropout: float = 0.0,
        eval_tab_dropout: float = 0.0,
        eval_dropout_seed: int = 42,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.img_ids = [str(x) for x in df["img_id"].tolist()]
        self.n_num_base = len(preprocessor.num_cols)
        self.is_train = bool(is_train)
        self.tab_feature_dropout = float(tab_feature_dropout)
        self.tab_full_dropout = float(tab_full_dropout)
        self.eval_tab_dropout = float(eval_tab_dropout)

        if image_rel_paths is not None:
            self.image_paths = [self.root_dir / image_rel_paths[iid] for iid in self.img_ids]
        else:
            index = build_image_index(self.root_dir)
            self.image_paths = []
            for iid in self.img_ids:
                if iid not in index:
                    raise FileNotFoundError(f"image not found under {self.root_dir}: {iid}")
                self.image_paths.append(index[iid])

        cat_arr, num_arr = preprocessor.transform(df)
        self.cat_features = torch.from_numpy(cat_arr).to(torch.int64)
        self.num_features = torch.from_numpy(num_arr).to(torch.float32)

        y_diag, y_mal = encode_targets(df["diagnostic"], ack_as_positive=ack_as_positive)
        self.y_diag = torch.from_numpy(y_diag).to(torch.int64)
        self.y_mal = torch.from_numpy(y_mal).to(torch.int64)

        self.transform = transform if transform is not None else build_image_transforms(image_size, is_train=is_train)

        # pre-apply deterministic dropout masks for eval robustness sweeps
        if not self.is_train and self.eval_tab_dropout > 0.0:
            gen = torch.Generator().manual_seed(eval_dropout_seed)
            self.cat_features, self.num_features = apply_tabular_dropout(
                self.cat_features,
                self.num_features,
                feature_drop_prob=self.eval_tab_dropout,
                full_drop_prob=0.0,
                n_num_base=self.n_num_base,
                generator=gen,
            )

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # convert to rgb to guard against rgba smartphone pngs
        with Image.open(self.image_paths[idx]) as img:
            image = self.transform(img.convert("RGB"))

        cat = self.cat_features[idx]
        num = self.num_features[idx]
        if self.is_train and (self.tab_feature_dropout > 0.0 or self.tab_full_dropout > 0.0):
            cat, num = apply_tabular_dropout(
                cat,
                num,
                feature_drop_prob=self.tab_feature_dropout,
                full_drop_prob=self.tab_full_dropout,
                n_num_base=self.n_num_base,
            )

        return {
            "image": image,
            "cat_features": cat,
            "num_features": num,
            "y_diag": self.y_diag[idx],
            "y_mal": self.y_mal[idx],
            "img_id": self.img_ids[idx],
        }


def get_class_counts(y_diag: np.ndarray | torch.Tensor, num_classes: int = 6) -> np.ndarray:
    arr = y_diag.numpy() if isinstance(y_diag, torch.Tensor) else np.asarray(y_diag)
    return np.bincount(arr.astype(np.int64), minlength=num_classes)[:num_classes]