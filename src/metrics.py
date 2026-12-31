from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

DEFAULT_CLASS_NAMES = ("BCC", "ACK", "NEV", "SEK", "SCC", "MEL")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray, num_classes: int = 6) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    if len(y_true) == 0:
        return 0.0
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_sensitivity_at_specificity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    min_specificity: float = 0.95,
) -> float | None:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    max_fpr = 1.0 - min_specificity
    valid = fpr <= max_fpr + 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def compute_classification_metrics(
    diag_logits: np.ndarray,
    y_diag: np.ndarray,
    mal_logits: np.ndarray | None = None,
    y_mal: np.ndarray | None = None,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    mal_threshold: float = 0.5,
    n_ece_bins: int = 15,
) -> dict[str, Any]:
    diag_logits = np.asarray(diag_logits, dtype=np.float64)
    y_diag = np.asarray(y_diag, dtype=np.int64)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    probs = softmax_np(diag_logits)
    preds = probs.argmax(axis=1)

    per_class_f1_arr = f1_score(y_diag, preds, labels=labels, average=None, zero_division=0)
    per_class_rec_arr = recall_score(y_diag, preds, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_diag, preds, labels=labels)
    supports = cm.sum(axis=1)

    # require all classes present for standard macro ovr auroc
    present_classes = np.unique(y_diag)
    if len(present_classes) == num_classes:
        macro_auroc_ovr: float | None = float(
            roc_auc_score(y_diag, probs, multi_class="ovr", average="macro", labels=labels)
        )
    else:
        macro_auroc_ovr = None

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_diag)),
        "macro_f1": float(f1_score(y_diag, preds, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_diag, preds)),
        "accuracy": float(np.mean(preds == y_diag)) if len(y_diag) else 0.0,
        "macro_auroc_ovr": macro_auroc_ovr,
        "ece_15": compute_ece(probs, y_diag, n_bins=n_ece_bins),
        "brier_multiclass": compute_multiclass_brier(probs, y_diag, num_classes=num_classes),
        "per_class_f1": {name: float(per_class_f1_arr[i]) for i, name in enumerate(class_names)},
        "per_class_recall": {name: float(per_class_rec_arr[i]) for i, name in enumerate(class_names)},
        "per_class_support": {name: int(supports[i]) for i, name in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }

    if "MEL" in class_names:
        mel_idx = class_names.index("MEL")
        metrics["mel_recall"] = float(per_class_rec_arr[mel_idx])
        metrics["mel_tp"] = int(cm[mel_idx, mel_idx])
        metrics["mel_support"] = int(supports[mel_idx])
    if "SCC" in class_names:
        scc_idx = class_names.index("SCC")
        metrics["scc_recall"] = float(per_class_rec_arr[scc_idx])
        metrics["scc_tp"] = int(cm[scc_idx, scc_idx])
        metrics["scc_support"] = int(supports[scc_idx])

    if mal_logits is not None and y_mal is not None:
        y_mal_arr = np.asarray(y_mal, dtype=np.int64).reshape(-1)
        mal_probs = sigmoid_np(np.asarray(mal_logits, dtype=np.float64).reshape(-1))
        mal_preds = (mal_probs >= mal_threshold).astype(np.int64)
        if len(np.unique(y_mal_arr)) == 2:
            mal_auroc: float | None = float(roc_auc_score(y_mal_arr, mal_probs))
            mal_pr_auc: float | None = float(average_precision_score(y_mal_arr, mal_probs))
        else:
            mal_auroc = None
            mal_pr_auc = None

        metrics["binary_malignancy"] = {
            "threshold": float(mal_threshold),
            "auroc": mal_auroc,
            "pr_auc": mal_pr_auc,
            "f2": float(fbeta_score(y_mal_arr, mal_preds, beta=2.0, zero_division=0)),
            "sens_at_95_spec": compute_sensitivity_at_specificity(
                y_mal_arr, mal_probs, min_specificity=0.95
            ),
            "n_pos": int((y_mal_arr == 1).sum()),
            "n_neg": int((y_mal_arr == 0).sum()),
        }

    return metrics


def aggregate_seed_metrics(seed_results: Sequence[dict[str, Any]], ddof: int = 0) -> dict[str, Any]:
    if not seed_results:
        return {}

    summary: dict[str, Any] = {"n_seeds": len(seed_results), "std_ddof": ddof}
    keys = set().union(*(r.keys() for r in seed_results))
    for key in sorted(keys):
        vals = [r[key] for r in seed_results if key in r and r[key] is not None]
        if not vals:
            continue
        if isinstance(vals[0], (int, float)) and not isinstance(vals[0], bool):
            arr = np.asarray(vals, dtype=np.float64)
            summary[key] = {
                "mean": float(arr.mean()),
                "std": float(arr.std(ddof=ddof)),
                "values": [float(v) for v in arr],
            }
        elif isinstance(vals[0], dict):
            summary[key] = aggregate_seed_metrics(vals, ddof=ddof)
    return summary