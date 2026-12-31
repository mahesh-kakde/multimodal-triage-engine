from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import collect_env_info, load_json, save_json

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _phash_bytes(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        ph = imagehash.phash(img.convert("RGB"), hash_size=8)
    bits = ph.hash.reshape(-1).astype(np.uint8)
    return np.packbits(bits)


def _hamming_matrix(a_bytes: np.ndarray, b_bytes: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(a_bytes[:, None, :], b_bytes[None, :, :])
    return _POPCOUNT_LUT[xor].sum(axis=-1)


def _audit_pair(
    name_a: str,
    ids_a: list[str],
    meta_a: dict[str, dict[str, str]],
    sha_a: list[str],
    ph_a: np.ndarray,
    name_b: str,
    ids_b: list[str],
    meta_b: dict[str, dict[str, str]],
    sha_b: list[str],
    ph_b: np.ndarray,
    thresholds: tuple[int, ...] = (0, 2, 4),
    max_samples: int = 25,
) -> dict[str, Any]:
    sha_to_b: dict[str, list[int]] = {}
    for j, digest in enumerate(sha_b):
        sha_to_b.setdefault(digest, []).append(j)

    exact_pairs: list[dict[str, Any]] = []
    exact_same_class = 0
    exact_cross_class = 0
    exact_imgs_a: set[str] = set()
    exact_imgs_b: set[str] = set()
    for i, digest in enumerate(sha_a):
        for j in sha_to_b.get(digest, ()):
            ia, ib = ids_a[i], ids_b[j]
            ma, mb = meta_a[ia], meta_b[ib]
            same_cls = ma["diagnostic"] == mb["diagnostic"]
            if same_cls:
                exact_same_class += 1
            else:
                exact_cross_class += 1
            exact_imgs_a.add(ia)
            exact_imgs_b.add(ib)
            if len(exact_pairs) < max_samples:
                exact_pairs.append(
                    {
                        f"{name_a}_img": ia,
                        f"{name_b}_img": ib,
                        f"{name_a}_patient": ma["patient_id"],
                        f"{name_b}_patient": mb["patient_id"],
                        f"{name_a}_class": ma["diagnostic"],
                        f"{name_b}_class": mb["diagnostic"],
                        "same_class": same_cls,
                        "sha256": digest,
                    }
                )

    dists = _hamming_matrix(ph_a, ph_b)
    phash_report: dict[str, Any] = {}
    for thr in thresholds:
        ii, jj = np.where(dists <= thr)
        same_cls_count = 0
        cross_cls_count = 0
        imgs_a: set[str] = set()
        imgs_b: set[str] = set()
        samples: list[dict[str, Any]] = []
        for idx_a, idx_b in zip(ii.tolist(), jj.tolist()):
            ia, ib = ids_a[idx_a], ids_b[idx_b]
            ma, mb = meta_a[ia], meta_b[ib]
            same_cls = ma["diagnostic"] == mb["diagnostic"]
            if same_cls:
                same_cls_count += 1
            else:
                cross_cls_count += 1
            imgs_a.add(ia)
            imgs_b.add(ib)
            if len(samples) < max_samples:
                samples.append(
                    {
                        f"{name_a}_img": ia,
                        f"{name_b}_img": ib,
                        f"{name_a}_patient": ma["patient_id"],
                        f"{name_b}_patient": mb["patient_id"],
                        f"{name_a}_class": ma["diagnostic"],
                        f"{name_b}_class": mb["diagnostic"],
                        "same_class": same_cls,
                        "hamming_distance": int(dists[idx_a, idx_b]),
                    }
                )
        phash_report[f"d_le_{thr}"] = {
            "n_pairs": int(len(ii)),
            "same_class_pairs": same_cls_count,
            "cross_class_pairs": cross_cls_count,
            f"unique_{name_a}_images": len(imgs_a),
            f"unique_{name_b}_images": len(imgs_b),
            "sample_pairs": samples,
        }

    return {
        "sha256_exact": {
            "n_pairs": exact_same_class + exact_cross_class,
            "same_class_pairs": exact_same_class,
            "cross_class_pairs": exact_cross_class,
            f"unique_{name_a}_images": len(exact_imgs_a),
            f"unique_{name_b}_images": len(exact_imgs_b),
            "sample_pairs": exact_pairs,
        },
        "phash_64bit": phash_report,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit cross-split SHA-256 and pHash duplicates.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/pad_ufes_20"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/pad_split_seed42.json"))
    parser.add_argument("--out", type=Path, default=Path("results/audit_log.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.split)
    df = pd.read_csv(args.data_dir / "metadata.csv")
    meta = {
        str(row["img_id"]): {
            "patient_id": str(row["patient_id"]),
            "lesion_id": str(row["lesion_id"]),
            "composite_lesion_id": f"{row['patient_id']}::{row['lesion_id']}",
            "diagnostic": str(row["diagnostic"]),
        }
        for _, row in df.iterrows()
    }

    rel_paths: dict[str, str] = manifest["image_rel_paths"]
    split_ids: dict[str, list[str]] = manifest["splits"]

    # verify patient and composite lesion disjointness directly against metadata
    # raw lesion_id is also logged because pad-ufes-20 reuses integer ids across patients
    disjointness: dict[str, dict[str, int]] = {}
    for col in ("patient_id", "composite_lesion_id", "lesion_id"):
        sets = {s: {meta[iid][col] for iid in ids} for s, ids in split_ids.items()}
        disjointness[col] = {
            "train_val_overlap": len(sets["train"] & sets["val"]),
            "train_test_overlap": len(sets["train"] & sets["test"]),
            "val_test_overlap": len(sets["val"] & sets["test"]),
        }

    sha_map: dict[str, list[str]] = {}
    ph_map: dict[str, np.ndarray] = {}
    for s_name, ids in split_ids.items():
        shas = []
        phs = []
        for iid in ids:
            p = args.data_dir / rel_paths[iid]
            shas.append(_sha256_file(p))
            phs.append(_phash_bytes(p))
        sha_map[s_name] = shas
        ph_map[s_name] = np.stack(phs, axis=0)

    cross_split: dict[str, Any] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        cross_split[f"{a}_{b}"] = _audit_pair(
            a,
            split_ids[a],
            meta,
            sha_map[a],
            ph_map[a],
            b,
            split_ids[b],
            meta,
            sha_map[b],
            ph_map[b],
        )

    report = {
        "split_file": args.split.as_posix(),
        "seed": manifest["seed"],
        "thresholds": [0, 2, 4],
        "disjointness_checks": disjointness,
        "cross_split_duplicates": cross_split,
        "provenance": collect_env_info(device="cpu"),
    }
    save_json(args.out, report)

    print(f"saved audit log: {args.out}")
    print(f"disjointness: {disjointness}")
    for pair_name, stats in cross_split.items():
        exact_n = stats["sha256_exact"]["n_pairs"]
        d0 = stats["phash_64bit"]["d_le_0"]["n_pairs"]
        d2 = stats["phash_64bit"]["d_le_2"]["n_pairs"]
        d4 = stats["phash_64bit"]["d_le_4"]["n_pairs"]
        print(f"{pair_name:10s}: sha256_exact={exact_n}, phash(d<=0)={d0}, phash(d<=2)={d2}, phash(d<=4)={d4}")


if __name__ == "__main__":
    main()