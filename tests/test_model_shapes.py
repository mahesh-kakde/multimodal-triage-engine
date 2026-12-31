import pytest
import torch

from src.models.multimodal import MultimodalTriageNet
from src.utils import count_parameters

DEFAULT_CARDINALITIES = [3, 9, 10, 7, 15] + [3] * 13


def _dummy_inputs(batch_size: int, cardinalities: list[int] = DEFAULT_CARDINALITIES):
    image = torch.randn(batch_size, 3, 224, 224)
    cat = torch.stack([torch.randint(0, c, (batch_size,)) for c in cardinalities], dim=1).to(torch.int64)
    num = torch.randn(batch_size, 6, dtype=torch.float32)
    return image, cat, num


@pytest.mark.parametrize(
    ("backbone", "expected_tokens"),
    [
        ("convnext_tiny", 49),
        ("efficientnet_b0", 49),
        ("vit_b_16", 196),
    ],
)
def test_all_backbones_cross_attn_shapes(backbone, expected_tokens):
    model = MultimodalTriageNet(
        cat_cardinalities=DEFAULT_CARDINALITIES,
        backbone=backbone,
        fusion_mode="cross_attn",
        pretrained=False,
    ).eval()

    for batch_size in (1, 2):
        img, cat, num = _dummy_inputs(batch_size)
        with torch.no_grad():
            diag_logits, mal_logit, attn = model(img, cat, num, return_attn=True)
        assert diag_logits.shape == (batch_size, 6)
        assert mal_logit is not None and mal_logit.shape == (batch_size, 1)
        assert attn is not None and attn.shape == (batch_size, 8, 1, expected_tokens)
        assert torch.allclose(attn.sum(dim=-1), torch.ones(batch_size, 8, 1), atol=1e-5)


@pytest.mark.parametrize("fusion_mode", ["image_only", "tabular_only", "concat", "cross_attn"])
def test_all_fusion_modes_and_single_head(fusion_mode):
    backbone = "none" if fusion_mode == "tabular_only" else "efficientnet_b0"
    model = MultimodalTriageNet(
        cat_cardinalities=DEFAULT_CARDINALITIES,
        backbone=backbone,
        fusion_mode=fusion_mode,
        use_aux_head=False,
        pretrained=False,
    ).eval()

    img, cat, num = _dummy_inputs(2)
    with torch.no_grad():
        diag_logits, mal_logit = model(img, cat, num)
    assert diag_logits.shape == (2, 6)
    assert mal_logit is None
    if fusion_mode == "tabular_only":
        assert model.vision is None
    if fusion_mode == "image_only":
        assert model.tabular is None


def test_cross_attn_responds_to_tabular_conditioning():
    torch.manual_seed(0)
    model = MultimodalTriageNet(
        cat_cardinalities=DEFAULT_CARDINALITIES,
        backbone="efficientnet_b0",
        fusion_mode="cross_attn",
        pretrained=False,
    ).eval()

    img, cat, num = _dummy_inputs(1)
    cat2 = (cat + 1) % torch.tensor(DEFAULT_CARDINALITIES)
    num2 = -num

    with torch.no_grad():
        _, _, attn1 = model(img, cat, num, return_attn=True)
        _, _, attn2 = model(img, cat2, num2, return_attn=True)
        # verify non-degenerate attention directly on unit-variance tokens
        _, direct_attn = model.cross_attn(torch.randn(1, 256), torch.randn(1, 49, 256), return_attn=True)

    assert float(direct_attn.std()) > 1e-3
    assert float(attn1.std()) > 1e-5
    assert not torch.allclose(attn1, attn2)


def test_s2_19_cat_cardinality_and_param_groups():
    s2_cards = DEFAULT_CARDINALITIES + [3]
    model = MultimodalTriageNet(
        cat_cardinalities=s2_cards,
        backbone="convnext_tiny",
        fusion_mode="cross_attn",
        pretrained=False,
    )
    img, cat, num = _dummy_inputs(2, cardinalities=s2_cards)
    diag_logits, mal_logit = model(img, cat, num)
    assert diag_logits.shape == (2, 6)
    assert mal_logit.shape == (2, 1)

    groups = model.parameter_groups(lr_backbone=1e-4, lr_head=3e-4, weight_decay=0.01)
    assert len(groups) == 2
    grouped_total = sum(p.numel() for g in groups for p in g["params"])
    assert grouped_total == count_parameters(model)["trainable"]