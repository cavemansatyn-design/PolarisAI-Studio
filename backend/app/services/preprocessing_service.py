"""ML preprocessing pipeline builder."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.feature_selection import VarianceThreshold

from app.core.logging import get_logger
from app.services.profiling_service import infer_column_type

logger = get_logger(__name__)


class PreprocessingPipelineBuilder:
    """Builds sklearn preprocessing pipelines based on column types."""

    def detect_columns(self, df: pd.DataFrame, target: str) -> dict[str, list[str]]:
        """Detect column groups excluding target."""
        feature_df = df.drop(columns=[target], errors="ignore")
        groups: dict[str, list[str]] = {
            "continuous": [],
            "categorical": [],
            "text": [],
            "id": [],
            "datetime": [],
        }
        for col in feature_df.columns:
            col_type = infer_column_type(feature_df[col])
            groups[col_type].append(col)
        return groups

    def build(
        self,
        df: pd.DataFrame,
        target: str,
        scale: bool = True,
        variance_threshold: float = 0.0,
    ) -> tuple[ColumnTransformer, dict[str, Any]]:
        """Build a ColumnTransformer preprocessing pipeline."""
        groups = self.detect_columns(df, target)
        # Drop ID and datetime columns from features
        use_cols = groups["continuous"] + groups["categorical"] + groups["text"]
        transformers = []

        if groups["continuous"]:
            steps: list[tuple[str, Any]] = [
                ("imputer", SimpleImputer(strategy="median")),
            ]
            if scale:
                steps.append(("scaler", RobustScaler()))
            transformers.append(("num", Pipeline(steps), groups["continuous"]))

        cat_cols = groups["categorical"] + groups["text"]
        if cat_cols:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ]
                    ),
                    cat_cols,
                )
            )

        if not transformers:
            raise ValueError("No usable feature columns found")

        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

        metadata = {
            "column_groups": groups,
            "feature_columns": use_cols,
            "dropped_columns": groups["id"] + groups["datetime"],
            "variance_threshold": variance_threshold,
            "scaling": scale,
        }

        logger.info(
            "Built preprocessor: %d continuous, %d categorical",
            len(groups["continuous"]),
            len(cat_cols),
        )
        return preprocessor, metadata

    def prepare_xy(
        self, df: pd.DataFrame, target: str
    ) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
        """Split dataframe into X, y with preprocessing metadata."""
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not in dataset")

        y = df[target]
        X = df.drop(columns=[target])
        groups = self.detect_columns(df, target)

        # Remove ID columns
        drop_cols = groups["id"]
        if drop_cols:
            X = X.drop(columns=drop_cols, errors="ignore")

        metadata = {"column_groups": groups, "target": target}
        return X, y, metadata
