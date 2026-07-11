"""SHAP-based explainability service."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from app.core.logging import get_logger

logger = get_logger(__name__)


class ExplainabilityService:
    """Generates SHAP explanations and natural language summaries."""

    def explain(
        self,
        pipeline,
        X: pd.DataFrame,
        sample_index: int = 0,
        max_samples: int = 100,
    ) -> dict[str, Any]:
        """Compute global and local SHAP explanations."""
        preprocessor = pipeline.named_steps["preprocessor"]
        model = pipeline.named_steps["model"]

        X_sample = X.head(max_samples)
        X_transformed = preprocessor.transform(X_sample)

        try:
            explainer = shap.Explainer(model, X_transformed)
            shap_values = explainer(X_transformed)
        except Exception:
            explainer = shap.KernelExplainer(model.predict, shap.sample(X_transformed, min(50, len(X_transformed))))
            shap_values_raw = explainer.shap_values(X_transformed)
            shap_values = shap_values_raw

        # Global importance
        if hasattr(shap_values, "values"):
            mean_abs = np.abs(shap_values.values).mean(axis=0)
        else:
            mean_abs = np.abs(np.array(shap_values)).mean(axis=0)

        feature_names = self._get_feature_names(preprocessor, X_sample)
        global_importance = [
            {"feature": name, "importance": round(float(imp), 6)}
            for name, imp in zip(feature_names, mean_abs, strict=False)
        ]
        global_importance.sort(key=lambda x: x["importance"], reverse=True)

        # Local explanation for sample
        local_idx = min(sample_index, len(X_sample) - 1)
        if hasattr(shap_values, "values"):
            local_shap = shap_values.values[local_idx].tolist()
        else:
            local_shap = np.array(shap_values)[local_idx].tolist()

        local_features = [
            {"feature": name, "shap_value": round(float(v), 6)}
            for name, v in zip(feature_names, local_shap, strict=False)
        ]
        local_features.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        nl_explanation = self._natural_language(local_features[:5], pipeline, X_sample.iloc[local_idx])

        return {
            "global_importance": global_importance[:20],
            "local_explanation": {
                "sample_index": local_idx,
                "features": local_features[:20],
                "natural_language": nl_explanation,
            },
        }

    def _get_feature_names(self, preprocessor, X: pd.DataFrame) -> list[str]:
        try:
            return list(preprocessor.get_feature_names_out())
        except Exception:
            return [f"feature_{i}" for i in range(preprocessor.transform(X).shape[1])]

    def _natural_language(self, top_features: list[dict], pipeline, row: pd.Series) -> str:
        """Generate a plain-English explanation."""
        if not top_features:
            return "Unable to generate explanation for this prediction."

        positive = [f for f in top_features if f["shap_value"] > 0]
        negative = [f for f in top_features if f["shap_value"] < 0]

        parts = []
        if positive:
            drivers = ", ".join(f["feature"] for f in positive[:3])
            parts.append(f"primarily because {drivers} contributed positively")
        if negative:
            suppressors = ", ".join(f["feature"] for f in negative[:3])
            parts.append(f"while {suppressors} pushed against the prediction")

        try:
            pred = pipeline.predict(row.to_frame().T)[0]
            return f"The model predicts {pred} {' and '.join(parts)}."
        except Exception:
            return f"The prediction is driven by: {'; '.join(f['feature'] for f in top_features[:3])}."
