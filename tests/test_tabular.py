import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.dataset import MultimodalPADDataset, apply_tabular_dropout
from src.data.tabular import (
    DEFAULT_EXCLUDE_COLS,
    EXPECTED_COLUMNS,
    TabularPreprocessor,
    encode_targets,
    normalize_bool_token,
    validate_schema,
)


def _make_sample_df() -> pd.DataFrame:
    rows = []
    bg_choices = ["POMERANIA"] * 6 + ["GERMANY"] * 5 + ["BRASIL"] * 2 + ["UNK", np.nan]
    for i in range(15):
        rows.append(
            {
                "patient_id": f"PAT_{i}",
                "lesion_id": i,
                "img_id": f"img_{i}.png",
                "diagnostic": ["BCC", "ACK", "NEV", "SEK", "SCC", "MEL"][i % 6],
                "biopsed": i % 2 == 0,
                "age": 40.0 + i * 2.0,
                "diameter_1": np.nan if i % 3 == 0 else float(5 + i),
                "diameter_2": np.nan if i % 5 == 0 else float(3 + i),
                "gender": np.nan if i % 4 == 0 else ("FEMALE" if i % 2 == 0 else "MALE"),
                "background_father": bg_choices[i],
                "background_mother": bg_choices[i],
                "fitspatrick": np.nan if i == 0 else float((i % 5) + 1),
                "region": "FACE" if i % 2 == 0 else "BACK",
                "smoke": np.nan if i == 1 else (i % 2 == 0),
                "drink": False,
                "pesticide": False,
                "skin_cancer_history": True,
                "cancer_history": False,
                "has_piped_water": True,
                "has_sewage_system": True,
                "itch": "UNK" if i == 2 else ("True" if i % 2 == 0 else "False"),
                "grew": "False",
                "hurt": "False",
                "changed": "False",
                "bleed": "True",
                "elevation": "False",
            }
        )
    return pd.DataFrame(rows)


def test_validate_schema_and_biopsed_excluded_by_default():
    df = _make_sample_df()
    assert set(EXPECTED_COLUMNS) == set(df.columns)
    validate_schema(df)

    prep = TabularPreprocessor(exclude_cols=DEFAULT_EXCLUDE_COLS)
    cat, num = prep.fit_transform(df)

    assert "biopsed" not in prep.cat_cols
    assert "biopsed" not in prep.num_cols
    assert "patient_id" not in prep.cat_cols
    assert cat.shape == (len(df), 18)
    assert num.shape == (len(df), 6)
    assert cat.dtype == np.int64
    assert num.dtype == np.float32

    with pytest.raises(ValueError):
        validate_schema(df.drop(columns=["biopsed"]))

    with pytest.raises(ValueError):
        TabularPreprocessor(exclude_cols=["biopsed"])


def test_s2_diagnostic_includes_biopsed_as_19th_cat():
    df = _make_sample_df()
    prep = TabularPreprocessor(exclude_cols=["patient_id", "lesion_id", "img_id", "diagnostic"])
    cat, num = prep.fit_transform(df)
    assert prep.cat_cols[-1] == "biopsed"
    assert cat.shape == (len(df), 19)
    assert num.shape == (len(df), 6)


def test_no_leakage_rare_collapse_unk_and_fitzpatrick():
    train_df = _make_sample_df()
    val_df = train_df.iloc[:3].copy()
    val_df.loc[val_df.index[0], "age"] = 9999.0
    val_df.loc[val_df.index[0], "region"] = "SCALP_UNSEEN"
    val_df.loc[val_df.index[0], "background_father"] = "ITALY_UNSEEN"
    val_df.loc[val_df.index[1], "fitspatrick"] = 6.0

    prep = TabularPreprocessor().fit(train_df)
    mean_before = dict(prep.scaler_mean)
    cat_val, _ = prep.transform(val_df)

    assert prep.scaler_mean == mean_before
    # rare brasil (<5) in train collapses to rare token, unseen val values map to unk (0)
    assert "<RARE>" in prep.cat_vocabs["background_father"]
    assert "BRASIL" not in prep.cat_vocabs["background_father"]
    region_idx = prep.cat_cols.index("region")
    bg_idx = prep.cat_cols.index("background_father")
    fitz_idx = prep.cat_cols.index("fitspatrick")
    assert cat_val[0, region_idx] == 0
    assert cat_val[0, bg_idx] == 0
    # fixed phototype vocab preserves type vi even absent from train
    assert cat_val[1, fitz_idx] == 6


def test_mixed_bool_normalization_and_missing_flags():
    assert normalize_bool_token(True) == "True"
    assert normalize_bool_token("True") == "True"
    assert normalize_bool_token("false") == "False"
    assert normalize_bool_token(False) == "False"
    assert normalize_bool_token("UNK") == "<UNK>"
    assert normalize_bool_token(np.nan) == "<UNK>"
    assert normalize_bool_token(None) == "<UNK>"

    df = _make_sample_df()
    prep = TabularPreprocessor().fit(df)
    _, num = prep.transform(df)
    # row 0 has missing diameter_1 and diameter_2, present age
    assert num[0, 3] == 0.0
    assert num[0, 4] == 1.0
    assert num[0, 5] == 1.0


def test_json_roundtrip_bit_identical(tmp_path):
    df = _make_sample_df()
    prep = TabularPreprocessor().fit(df)
    json_path = tmp_path / "tab_preprocessor.json"
    prep.save_json(json_path)

    loaded = TabularPreprocessor.load_json(json_path)
    cat1, num1 = prep.transform(df)
    cat2, num2 = loaded.transform(df)
    assert np.array_equal(cat1, cat2)
    assert np.array_equal(num1, num2)


def test_encode_targets_native_vs_ack_positive():
    labels = ["BCC", "ACK", "NEV", "SEK", "SCC", "MEL"]
    y_diag, y_mal_native = encode_targets(labels, ack_as_positive=False)
    _, y_mal_s1 = encode_targets(labels, ack_as_positive=True)
    assert y_diag.tolist() == [0, 1, 2, 3, 4, 5]
    assert y_mal_native.tolist() == [1, 0, 0, 0, 1, 1]
    assert y_mal_s1.tolist() == [1, 1, 0, 0, 1, 1]


def test_dataset_rgba_to_rgb_and_dropout(tmp_path):
    df = _make_sample_df().iloc[:4].copy()
    imgs_dir = tmp_path / "images" / "imgs_part_1"
    imgs_dir.mkdir(parents=True)
    for iid in df["img_id"]:
        # write rgba png to confirm convert to rgb prevents 4-channel tensor errors
        arr = np.full((64, 64, 4), 128, dtype=np.uint8)
        Image.fromarray(arr, mode="RGBA").save(imgs_dir / iid)

    prep = TabularPreprocessor().fit(df)
    ds_eval = MultimodalPADDataset(df, tmp_path, prep, image_size=224, is_train=False)
    sample = ds_eval[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["cat_features"].shape == (18,)
    assert sample["cat_features"].dtype == torch.int64
    assert sample["num_features"].shape == (6,)
    assert sample["num_features"].dtype == torch.float32

    ds_drop = MultimodalPADDataset(df, tmp_path, prep, image_size=224, is_train=False, eval_tab_dropout=1.0)
    dropped = ds_drop[0]
    assert torch.all(dropped["cat_features"] == 0)
    assert torch.all(dropped["num_features"][:3] == 0.0)
    assert torch.all(dropped["num_features"][3:] == 1.0)

    cat_full, num_full = apply_tabular_dropout(sample["cat_features"], sample["num_features"], 0.0, 1.0)
    assert torch.all(cat_full == 0)
    assert torch.all(num_full[:3] == 0.0)
    assert torch.all(num_full[3:] == 1.0)