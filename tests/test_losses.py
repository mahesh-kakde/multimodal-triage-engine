import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.losses import FocalLoss, MultiTaskLoss, build_loss, compute_class_weights, compute_pos_weight


def test_focal_gamma_zero_matches_ce_unweighted():
    torch.manual_seed(0)
    logits = torch.randn(16, 6, requires_grad=True)
    targets = torch.randint(0, 6, (16,))

    for reduction in ("mean", "sum", "none"):
        focal = FocalLoss(gamma=0.0, alpha=None, reduction=reduction)
        got = focal(logits, targets)
        expected = F.cross_entropy(logits, targets, reduction=reduction)
        assert torch.allclose(got, expected, atol=1e-6)


def test_focal_gamma_zero_matches_weighted_ce_per_sample():
    torch.manual_seed(1)
    logits = torch.randn(12, 6)
    targets = torch.randint(0, 6, (12,))
    counts = [845, 730, 244, 235, 192, 52]
    weights = compute_class_weights(counts, mode="effective_num", beta=0.999)

    focal = FocalLoss(gamma=0.0, alpha=weights, reduction="none")
    got = focal(logits, targets)
    expected = F.cross_entropy(logits, targets, weight=weights, reduction="none")
    assert torch.allclose(got, expected, atol=1e-6)


def test_focal_label_smoothing_gamma_zero_matches_ce():
    torch.manual_seed(2)
    logits = torch.randn(10, 6)
    targets = torch.randint(0, 6, (10,))

    focal = FocalLoss(gamma=0.0, alpha=None, label_smoothing=0.1, reduction="mean")
    got = focal(logits, targets)
    expected = F.cross_entropy(logits, targets, label_smoothing=0.1, reduction="mean")
    assert torch.allclose(got, expected, atol=1e-6)


def test_focal_downweights_easy_samples():
    # sample 0 is confident & correct; sample 1 is confident & wrong
    logits = torch.tensor([[10.0, -5.0, -5.0], [-5.0, 10.0, -5.0]])
    targets = torch.tensor([0, 0])

    loss_ce = FocalLoss(gamma=0.0, reduction="none")(logits, targets)
    loss_f2 = FocalLoss(gamma=2.0, reduction="none")(logits, targets)
    probs = F.softmax(logits, dim=-1)
    pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    expected = ((1.0 - pt) ** 2.0) * loss_ce

    assert torch.allclose(loss_f2, expected, atol=1e-6)
    assert loss_f2[0] < loss_ce[0]
    assert torch.isclose(loss_f2[1], loss_ce[1], rtol=1e-4)


def test_focal_extreme_logits_numerical_stability():
    logits = torch.tensor([[50.0, -50.0, 0.0], [-50.0, 50.0, 0.0]], dtype=torch.float16, requires_grad=True)
    targets = torch.tensor([0, 0])

    loss = FocalLoss(gamma=2.0)(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_class_weights_normalization():
    counts = np.array([845, 730, 244, 235, 192, 52])
    for mode in ("effective_num", "inv_sqrt", "none"):
        w = compute_class_weights(counts, mode=mode, beta=0.999)
        assert w.shape == (6,)
        assert torch.isclose(w.sum(), torch.tensor(6.0), atol=1e-5)
    # rare melanoma class must receive higher weight than majority bcc
    w_eff = compute_class_weights(counts, mode="effective_num", beta=0.999)
    assert w_eff[5] > w_eff[0]


def test_pos_weight_pad_native_and_s1():
    y_native = np.array([1] * 1089 + [0] * 1209)
    assert pytest.approx(compute_pos_weight(y_native), rel=1e-3) == 1209 / 1089

    y_s1 = np.array([1] * (845 + 192 + 52 + 730) + [0] * (244 + 235))
    assert pytest.approx(compute_pos_weight(y_s1), rel=1e-3) == 479 / 1819


def test_multitask_loss_combination_and_single_head():
    torch.manual_seed(3)
    diag_logits = torch.randn(8, 6)
    y_diag = torch.randint(0, 6, (8,))
    mal_logit = torch.randn(8, 1)
    y_mal = torch.randint(0, 2, (8,))

    mt = build_loss(
        {"name": "focal", "gamma": 2.0, "alpha_mode": "effective_num", "effective_beta": 0.999, "aux_weight": 0.4},
        train_class_counts=[100, 90, 30, 30, 20, 10],
        train_y_mal=y_mal.numpy(),
        use_aux_head=True,
    )
    total, parts = mt(diag_logits, y_diag, mal_logit, y_mal)
    assert torch.allclose(total, parts["loss_diag"] + 0.4 * parts["loss_mal"], atol=1e-6)

    single = MultiTaskLoss(diag_loss_fn=FocalLoss(gamma=2.0), aux_weight=0.4, use_aux_head=False)
    total_s, parts_s = single(diag_logits, y_diag, mal_logit, y_mal)
    assert torch.allclose(total_s, parts_s["loss_diag"], atol=1e-6)
    assert parts_s["loss_mal"].item() == 0.0