from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import build_image_index
from src.data.tabular import (
    CLASS_NAMES,
    DEFAULT_EXCLUDE_COLS,
    TabularPreprocessor,
    encode_targets,
    validate_schema,
)
from src.utils import collect_env_info, save_json


def _verify_images(
    df: pd.DataFrame,
    root_dir: Path,
) -> tuple[dict[str, str], dict[str, int]]:
    index = build_image_index(root_dir)
    img_ids = [str(x) for x in df["img_id"].tolist()]
    missing = [iid for iid in img_ids if iid not in index]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} images referenced by metadata.csv; sample={missing[:5]}")

    rel_paths: dict[str, str] = {}
    mode_counts: Counter[str] = Counter()
    for iid in img_ids:
        path = index[iid]
        with Image.open(path) as img:
            mode_counts[img.mode] += 1
            rgb = img.convert("RGB")
            if rgb.size[0] <= 0 or rgb.size[1] <= 0:
                raise ValueError(f"invalid image dimensions for {iid}: {rgb.size}")
        rel_paths[iid] = path.relative_to(root_dir).as_posix()
    return rel_paths, dict(sorted(mode_counts.items()))


def _select_patient_disjoint_split(
    df: pd.DataFrame,
    seed: int = 42,
    n_folds: int = 20,
    n_val_folds: int = 3,
    n_test_folds: int = 3,
    min_mel: int = 7,
    n_trials: int = 6000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_diag, _ = encode_targets(df["diagnostic"], ack_as_positive=False)
    groups = df["patient_id"].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(df), -1, dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(df)), y_diag, groups)):
        fold_ids[val_idx] = fold_idx
    if np.any(fold_ids < 0):
        raise RuntimeError("failed to assign all rows to a fold")

    num_classes = len(CLASS_NAMES)
    mel_idx = CLASS_NAMES.index("MEL")
    fold_class_counts = np.zeros((n_folds, num_classes), dtype=np.int64)
    for f in range(n_folds):
        mask = fold_ids == f
        fold_class_counts[f] = np.bincount(y_diag[mask], minlength=num_classes)

    total_class_counts = fold_class_counts.sum(axis=0).astype(np.float64)
    total_n = float(len(df))
    target_val = n_val_folds / n_folds
    target_test = n_test_folds / n_folds
    target_train = 1.0 - target_val - target_test

    rng = np.random.default_rng(seed)
    best_score = float("inf")
    best_val_folds: np.ndarray | None = None
    best_test_folds: np.ndarray | None = None

    # search deterministic fold groupings for minimal class-proportion drift
    for _ in range(n_trials):
        perm = rng.permutation(n_folds)
        val_f = perm[:n_val_folds]
        test_f = perm[n_val_folds : n_val_folds + n_test_folds]
        val_counts = fold_class_counts[val_f].sum(axis=0)
        test_counts = fold_class_counts[test_f].sum(axis=0)
        if val_counts[mel_idx] < min_mel or test_counts[mel_idx] < min_mel:
            continue

        train_counts = total_class_counts - val_counts - test_counts
        drift = (
            np.abs(train_counts / total_class_counts - target_train).sum()
            + np.abs(val_counts / total_class_counts - target_val).sum()
            + np.abs(test_counts / total_class_counts - target_test).sum()
        )
        size_drift = (
            abs(train_counts.sum() / total_n - target_train)
            + abs(val_counts.sum() / total_n - target_val)
            + abs(test_counts.sum() / total_n - target_test)
        )
        score = float(drift + 0.5 * size_drift)
        if score < best_score:
            best_score = score
            best_val_folds = val_f.copy()
            best_test_folds = test_f.copy()

    if best_val_folds is None or best_test_folds is None:
        raise RuntimeError(f"no valid split found with MEL >= {min_mel} in both val and test")

    is_val = np.isin(fold_ids, best_val_folds)
    is_test = np.isin(fold_ids, best_test_folds)
    is_train = ~(is_val | is_test)
    return np.where(is_train)[0], np.where(is_val)[0], np.where(is_test)[0]


def _assert_disjoint(df: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray) -> None:
    splits = {"train": df.iloc[train_idx], "val": df.iloc[val_idx], "test": df.iloc[test_idx]}
    total_rows = sum(len(s) for s in splits.values())
    assert total_rows == len(df), f"row count mismatch: {total_rows} != {len(df)}"

    # lesion_id integers collide across unrelated patients in pad-ufes-20, so check composite key
    for col in ("patient_id", "img_id"):
        sets = {name: set(s[col].astype(str).tolist()) for name, s in splits.items()}
        assert sets["train"].isdisjoint(sets["val"]), f"{col} overlap between train and val"
        assert sets["train"].isdisjoint(sets["test"]), f"{col} overlap between train and test"
        assert sets["val"].isdisjoint(sets["test"]), f"{col} overlap between val and test"

    lesion_sets = {
        name: set(zip(s["patient_id"].astype(str).tolist(), s["lesion_id"].astype(str).tolist()))
        for name, s in splits.items()
    }
    assert lesion_sets["train"].isdisjoint(lesion_sets["val"]), "composite lesion overlap between train and val"
    assert lesion_sets["train"].isdisjoint(lesion_sets["test"]), "composite lesion overlap between train and test"
    assert lesion_sets["val"].isdisjoint(lesion_sets["test"]), "composite lesion overlap between val and test"


def _summarize_subset(df: pd.DataFrame) -> dict[str, Any]:
    y_diag, y_mal_native = encode_targets(df["diagnostic"], ack_as_positive=False)
    _, y_mal_ack_pos = encode_targets(df["diagnostic"], ack_as_positive=True)
    counts = np.bincount(y_diag, minlength=len(CLASS_NAMES))
    return {
        "n_images": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "n_lesions_raw_id": int(df["lesion_id"].nunique()),
        "n_lesions_composite": int(df.groupby(["patient_id", "lesion_id"]).ngroups),
        "class_counts": {name: int(counts[i]) for i, name in enumerate(CLASS_NAMES)},
        "binary_native": {
            "pos": int((y_mal_native == 1).sum()),
            "neg": int((y_mal_native == 0).sum()),
        },
        "binary_ack_positive": {
            "pos": int((y_mal_ack_pos == 1).sum()),
            "neg": int((y_mal_ack_pos == 0).sum()),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify PAD-UFES-20 and build patient-disjoint splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/pad_ufes_20"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-mel", type=int, default=7)
    parser.add_argument("--n-trials", type=int, default=6000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.data_dir / "metadata.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"metadata.csv not found at {csv_path}")

    df = pd.read_csv(csv_path)
    validate_schema(df)
    rel_paths, mode_counts = _verify_images(df, args.data_dir)

    train_idx, val_idx, test_idx = _select_patient_disjoint_split(
        df,
        seed=args.seed,
        min_mel=args.min_mel,
        n_trials=args.n_trials,
    )
    _assert_disjoint(df, train_idx, val_idx, test_idx)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # fit default and s2 diagnostic preprocessors strictly on train split
    prep_default = TabularPreprocessor(exclude_cols=DEFAULT_EXCLUDE_COLS).fit(train_df)
    prep_path = args.out_dir / "tab_preprocessor.json"
    prep_default.save_json(prep_path)

    prep_s2 = TabularPreprocessor(exclude_cols=("patient_id", "lesion_id", "img_id", "diagnostic")).fit(train_df)
    prep_s2_path = args.out_dir / "tab_preprocessor_s2_biopsed.json"
    prep_s2.save_json(prep_s2_path)

    shared_raw_lesions = int((df.groupby("lesion_id")["patient_id"].nunique() > 1).sum())
    split_manifest = {
        "dataset": "PAD-UFES-20",
        "seed": args.seed,
        "split_protocol": "StratifiedGroupKFold(n_splits=20) grouped by patient_id (14/3/3)",
        "class_names": list(CLASS_NAMES),
        "n_total": int(len(df)),
        "raw_lesion_ids_shared_across_patients": shared_raw_lesions,
        "image_mode_counts": mode_counts,
        "stats": {
            "train": _summarize_subset(train_df),
            "val": _summarize_subset(val_df),
            "test": _summarize_subset(test_df),
            "total": _summarize_subset(df),
        },
        "splits": {
            "train": [str(x) for x in train_df["img_id"].tolist()],
            "val": [str(x) for x in val_df["img_id"].tolist()],
            "test": [str(x) for x in test_df["img_id"].tolist()],
        },
        "image_rel_paths": rel_paths,
        "provenance": collect_env_info(device="cpu"),
    }
    split_path = args.out_dir / f"pad_split_seed{args.seed}.json"
    save_json(split_path, split_manifest)

    print(f"saved split manifest: {split_path}")
    print(f"saved default preprocessor: {prep_path} (n_cat={len(prep_default.cat_cols)})")
    print(f"saved s2 preprocessor: {prep_s2_path} (n_cat={len(prep_s2.cat_cols)})")
    print(f"image modes: {mode_counts}")
    print(f"raw lesion_ids shared across >1 patient: {shared_raw_lesions}")
    for split_name in ("train", "val", "test", "total"):
        st = split_manifest["stats"][split_name]
        print(
            f"{split_name:5s}: imgs={st['n_images']:4d} pts={st['n_patients']:4d} "
            f"lesions_composite={st['n_lesions_composite']:4d} raw={st['n_lesions_raw_id']:4d} "
            f"classes={st['class_counts']}"
        )


if __name__ == "__main__":
    main()