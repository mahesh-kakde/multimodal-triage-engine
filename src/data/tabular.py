from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "lesion_id",
    "img_id",
    "diagnostic",
    "biopsed",
    "age",
    "diameter_1",
    "diameter_2",
    "gender",
    "background_father",
    "background_mother",
    "fitspatrick",
    "region",
    "smoke",
    "drink",
    "pesticide",
    "skin_cancer_history",
    "cancer_history",
    "has_piped_water",
    "has_sewage_system",
    "itch",
    "grew",
    "hurt",
    "changed",
    "bleed",
    "elevation",
)

FORBIDDEN_INPUT_COLS: frozenset[str] = frozenset({"patient_id", "lesion_id", "img_id", "diagnostic"})
DEFAULT_EXCLUDE_COLS: tuple[str, ...] = ("patient_id", "lesion_id", "img_id", "diagnostic", "biopsed")

CLASS_NAMES: tuple[str, ...] = ("BCC", "ACK", "NEV", "SEK", "SCC", "MEL")
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
POSITIVE_MAL_NATIVE: frozenset[str] = frozenset({"BCC", "SCC", "MEL"})
POSITIVE_MAL_ACK_POS: frozenset[str] = frozenset({"BCC", "SCC", "MEL", "ACK"})

NUM_COLS: tuple[str, ...] = ("age", "diameter_1", "diameter_2")
FREE_CAT_COLS: tuple[str, ...] = ("gender", "background_father", "background_mother", "fitspatrick", "region")
BOOL_CAT_COLS: tuple[str, ...] = (
    "smoke",
    "drink",
    "pesticide",
    "skin_cancer_history",
    "cancer_history",
    "has_piped_water",
    "has_sewage_system",
    "itch",
    "grew",
    "hurt",
    "changed",
    "bleed",
    "elevation",
)
RARE_COLLAPSE_COLS: frozenset[str] = frozenset({"background_father", "background_mother"})

UNK_TOKEN = "<UNK>"
RARE_TOKEN = "<RARE>"


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"metadata.csv missing expected columns: {missing}")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def normalize_bool_token(value: Any) -> str:
    if _is_missing(value):
        return UNK_TOKEN
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isnan(float(value)):
            return UNK_TOKEN
        if value == 1:
            return "True"
        if value == 0:
            return "False"
        return UNK_TOKEN
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return "True"
    if text in {"false", "0", "no"}:
        return "False"
    return UNK_TOKEN


def normalize_fitzpatrick_token(value: Any) -> str:
    if _is_missing(value):
        return UNK_TOKEN
    try:
        val = float(value)
    except (TypeError, ValueError):
        return UNK_TOKEN
    if math.isnan(val) or not val.is_integer():
        return UNK_TOKEN
    ival = int(val)
    if 1 <= ival <= 6:
        return str(ival)
    return UNK_TOKEN


def normalize_cat_token(value: Any) -> str:
    if _is_missing(value):
        return UNK_TOKEN
    text = str(value).strip().upper()
    if text in {"", "UNK", "UNKNOWN", "NAN", "NONE"}:
        return UNK_TOKEN
    return text


def encode_targets(
    diagnostics: Sequence[str] | pd.Series,
    ack_as_positive: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    pos_set = POSITIVE_MAL_ACK_POS if ack_as_positive else POSITIVE_MAL_NATIVE
    y_diag = np.empty(len(diagnostics), dtype=np.int64)
    y_mal = np.empty(len(diagnostics), dtype=np.int64)
    for i, raw in enumerate(diagnostics):
        code = str(raw).strip().upper()
        if code not in CLASS_TO_IDX:
            raise ValueError(f"unknown diagnostic label: {raw!r}")
        y_diag[i] = CLASS_TO_IDX[code]
        y_mal[i] = 1 if code in pos_set else 0
    return y_diag, y_mal


class TabularPreprocessor:
    def __init__(
        self,
        exclude_cols: Sequence[str] = DEFAULT_EXCLUDE_COLS,
        rare_min_count: int = 5,
    ) -> None:
        self.exclude_cols = list(exclude_cols)
        overlap = FORBIDDEN_INPUT_COLS.difference(self.exclude_cols)
        if overlap:
            raise ValueError(f"id/target columns must remain excluded: {sorted(overlap)}")

        self.rare_min_count = int(rare_min_count)
        self.num_cols: list[str] = list(NUM_COLS)
        self.missing_flag_cols: list[str] = [f"{c}_missing" for c in self.num_cols]
        self.cat_cols: list[str] = [c for c in FREE_CAT_COLS + BOOL_CAT_COLS if c not in self.exclude_cols]
        # include biopsed only when explicitly unexcluded for diagnostic ablation s2
        if "biopsed" not in self.exclude_cols:
            self.cat_cols.append("biopsed")

        self.bool_cols: set[str] = set(BOOL_CAT_COLS) | ({"biopsed"} if "biopsed" in self.cat_cols else set())
        self.cat_vocabs: dict[str, dict[str, int]] = {}
        self.cat_cardinalities: list[int] = []
        self.num_medians: dict[str, float] = {}
        self.scaler_mean: dict[str, float] = {}
        self.scaler_std: dict[str, float] = {}
        self.is_fitted = False

    def _normalize_col_values(self, col: str, series: pd.Series) -> list[str]:
        if col in self.bool_cols:
            return [normalize_bool_token(v) for v in series.tolist()]
        if col == "fitspatrick":
            return [normalize_fitzpatrick_token(v) for v in series.tolist()]
        return [normalize_cat_token(v) for v in series.tolist()]

    def fit(self, train_df: pd.DataFrame) -> TabularPreprocessor:
        for col in self.num_cols + self.cat_cols:
            if col not in train_df.columns:
                raise ValueError(f"missing column during fit: {col}")

        self.num_medians = {}
        self.scaler_mean = {}
        self.scaler_std = {}
        for col in self.num_cols:
            vals = pd.to_numeric(train_df[col], errors="coerce").to_numpy(dtype=np.float64)
            valid = vals[~np.isnan(vals)]
            median = float(np.median(valid)) if valid.size > 0 else 0.0
            filled = np.where(np.isnan(vals), median, vals)
            mean = float(np.mean(filled))
            std = float(np.std(filled, ddof=0))
            if std == 0.0 or not math.isfinite(std):
                std = 1.0
            self.num_medians[col] = median
            self.scaler_mean[col] = mean
            self.scaler_std[col] = std

        self.cat_vocabs = {}
        self.cat_cardinalities = []
        for col in self.cat_cols:
            if col in self.bool_cols:
                vocab = {UNK_TOKEN: 0, "False": 1, "True": 2}
            elif col == "fitspatrick":
                # fix all six phototypes so rare type vi in val/test never maps to unk
                vocab = {UNK_TOKEN: 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6}
            else:
                tokens = self._normalize_col_values(col, train_df[col])
                counts = pd.Series(tokens).value_counts()
                vocab = {UNK_TOKEN: 0}
                has_rare = False
                kept: list[str] = []
                for tok, cnt in sorted(counts.items()):
                    if tok == UNK_TOKEN:
                        continue
                    if col in RARE_COLLAPSE_COLS and cnt < self.rare_min_count:
                        has_rare = True
                    else:
                        kept.append(tok)
                if has_rare:
                    vocab[RARE_TOKEN] = len(vocab)
                for tok in kept:
                    vocab[tok] = len(vocab)
            self.cat_vocabs[col] = vocab
            self.cat_cardinalities.append(len(vocab))

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before transform")
        n = len(df)
        cat_out = np.zeros((n, len(self.cat_cols)), dtype=np.int64)
        num_out = np.zeros((n, len(self.num_cols) * 2), dtype=np.float32)

        for j, col in enumerate(self.cat_cols):
            vocab = self.cat_vocabs[col]
            tokens = self._normalize_col_values(col, df[col])
            cat_out[:, j] = [vocab.get(tok, 0) for tok in tokens]

        n_num = len(self.num_cols)
        for j, col in enumerate(self.num_cols):
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            is_nan = np.isnan(vals)
            filled = np.where(is_nan, self.num_medians[col], vals)
            scaled = (filled - self.scaler_mean[col]) / self.scaler_std[col]
            num_out[:, j] = scaled.astype(np.float32)
            num_out[:, n_num + j] = is_nan.astype(np.float32)

        return cat_out, num_out

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(train_df).transform(train_df)

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("cannot serialize unfitted TabularPreprocessor")
        return {
            "exclude_cols": list(self.exclude_cols),
            "rare_min_count": self.rare_min_count,
            "cat_cols": list(self.cat_cols),
            "num_cols": list(self.num_cols),
            "missing_flag_cols": list(self.missing_flag_cols),
            "cat_vocabs": self.cat_vocabs,
            "cat_cardinalities": list(self.cat_cardinalities),
            "num_medians": self.num_medians,
            "scaler_mean": self.scaler_mean,
            "scaler_std": self.scaler_std,
        }

    def metadata_for_checkpoint(self) -> dict[str, Any]:
        data = self.to_dict()
        return {
            "cat_cols": data["cat_cols"],
            "cat_vocabs": data["cat_vocabs"],
            "cat_cardinalities": data["cat_cardinalities"],
            "num_cols": data["num_cols"],
            "missing_flag_cols": data["missing_flag_cols"],
            "scaler_mean": data["scaler_mean"],
            "scaler_std": data["scaler_std"],
            "num_medians": data["num_medians"],
            "exclude_cols": data["exclude_cols"],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TabularPreprocessor:
        prep = cls(
            exclude_cols=payload["exclude_cols"],
            rare_min_count=int(payload.get("rare_min_count", 5)),
        )
        prep.cat_cols = list(payload["cat_cols"])
        prep.bool_cols = set(BOOL_CAT_COLS) | ({"biopsed"} if "biopsed" in prep.cat_cols else set())
        prep.num_cols = list(payload["num_cols"])
        prep.missing_flag_cols = list(payload["missing_flag_cols"])
        prep.cat_vocabs = {k: {tk: int(tv) for tk, tv in v.items()} for k, v in payload["cat_vocabs"].items()}
        prep.cat_cardinalities = [int(x) for x in payload["cat_cardinalities"]]
        prep.num_medians = {k: float(v) for k, v in payload["num_medians"].items()}
        prep.scaler_mean = {k: float(v) for k, v in payload["scaler_mean"].items()}
        prep.scaler_std = {k: float(v) for k, v in payload["scaler_std"].items()}
        prep.is_fitted = True
        return prep

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> TabularPreprocessor:
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))