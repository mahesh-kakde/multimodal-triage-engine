import numpy as np
import pytest

from src.metrics import (
    aggregate_seed_metrics,
    compute_classification_metrics,
    compute_ece,
    compute_multiclass_brier,
    compute_sensitivity_at_specificity,
)
from src.utils import count_parameters, load_config, set_seed


def test_metrics_perfect_predictions():
    y_diag = np.array([0, 1, 2, 3, 4, 5, 0, 5])
    diag_logits = np.full((len(y_diag), 6), -10.0)
    diag_logits[np.arange(len(y_diag)), y_diag] = 10.0

    y_mal = np.array([1, 0, 0, 0, 1, 1, 1, 1])
    mal_logits = np.where(y_mal == 1, 10.0, -10.0).reshape(-1, 1)

    res = compute_classification_metrics(diag_logits, y_diag, mal_logits, y_mal)
    assert pytest.approx(res["macro_f1"], abs=1e-6) == 1.0
    assert pytest.approx(res["balanced_accuracy"], abs=1e-6) == 1.0
    assert pytest.approx(res["macro_auroc_ovr"], abs=1e-6) == 1.0
    assert res["ece_15"] < 1e-6
    assert res["brier_multiclass"] < 1e-6
    assert res["mel_tp"] == 2
    assert res["mel_support"] == 2
    assert pytest.approx(res["binary_malignancy"]["auroc"], abs=1e-6) == 1.0
    assert pytest.approx(res["binary_malignancy"]["pr_auc"], abs=1e-6) == 1.0
    assert pytest.approx(res["binary_malignancy"]["f2"], abs=1e-6) == 1.0
    assert pytest.approx(res["binary_malignancy"]["sens_at_95_spec"], abs=1e-6) == 1.0


def test_ece_and_brier_known_values():
    probs = np.array([[0.8, 0.2], [0.8, 0.2]])
    y_true = np.array([0, 1])
    # bin accuracy is 0.5, mean confidence is 0.8 -> ece = 0.3
    assert pytest.approx(compute_ece(probs, y_true, n_bins=10), abs=1e-6) == 0.3
    # brier: ((0.2^2+0.2^2) + (0.8^2+0.8^2)) / 2 = (0.08 + 1.28) / 2 = 0.68
    assert pytest.approx(compute_multiclass_brier(probs, y_true, num_classes=2), abs=1e-6) == 0.68


def test_missing_class_returns_none_auroc():
    y_diag = np.array([0, 1, 0, 1])
    logits = np.zeros((4, 6))
    res = compute_classification_metrics(logits, y_diag)
    assert res["macro_auroc_ovr"] is None
    assert res["mel_support"] == 0


def test_sens_at_95_spec_separable():
    y_true = np.array([0] * 20 + [1] * 20)
    y_score = np.linspace(0.0, 1.0, 40)
    assert pytest.approx(compute_sensitivity_at_specificity(y_true, y_score, 0.95), abs=1e-6) == 1.0


def test_aggregate_seed_metrics_ddof_zero():
    runs = [{"macro_f1": 0.6, "per_class_f1": {"MEL": 0.4}}, {"macro_f1": 0.8, "per_class_f1": {"MEL": 0.6}}]
    agg = aggregate_seed_metrics(runs, ddof=0)
    assert pytest.approx(agg["macro_f1"]["mean"], abs=1e-6) == 0.7
    assert pytest.approx(agg["macro_f1"]["std"], abs=1e-6) == 0.1
    assert pytest.approx(agg["per_class_f1"]["MEL"]["mean"], abs=1e-6) == 0.5
    assert agg["std_ddof"] == 0


def test_load_config_deep_merge_ablations():
    cfg_a2 = load_config("configs/ablations/a2_tabular_only.yaml")
    assert cfg_a2["model"]["backbone"] == "none"
    assert cfg_a2["model"]["fusion_mode"] == "tabular_only"
    assert cfg_a2["loss"]["aux_weight"] == 0.0
    assert cfg_a2["train"]["batch_size"] == 32
    assert "base_config" not in cfg_a2

    cfg_s2 = load_config("configs/ablations/s2_diagnostic_biopsed.yaml")
    assert "biopsed" not in cfg_s2["data"]["exclude_cols"]
    assert cfg_s2["data"]["preprocessor_file"] == "data/splits/tab_preprocessor_s2_biopsed.json"
    assert cfg_s2["experiment"]["seeds"] == [42]


def test_seed_and_param_count():
    import torch

    set_seed(42)
    a = torch.randn(4)
    set_seed(42)
    b = torch.randn(4)
    assert torch.equal(a, b)
    layer = torch.nn.Linear(4, 2)
    counts = count_parameters(layer)
    assert counts == {"total": 10, "trainable": 10}