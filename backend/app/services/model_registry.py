"""Model registry — all supported ML algorithms."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.core.config import get_settings

settings = get_settings()
RS = settings.random_state


def _try_import_xgb():
    try:
        from xgboost import XGBClassifier, XGBRegressor
        return XGBClassifier, XGBRegressor
    except ImportError:
        return None, None


def _try_import_lgbm():
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
        return LGBMClassifier, LGBMRegressor
    except ImportError:
        return None, None


def _try_import_catboost():
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        return CatBoostClassifier, CatBoostRegressor
    except ImportError:
        return None, None


CLASSIFICATION_MODELS: dict[str, Any] = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=RS),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=RS),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=RS, n_jobs=-1),
    "extra_trees": lambda: ExtraTreesClassifier(n_estimators=100, random_state=RS, n_jobs=-1),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=RS),
    "svm": lambda: SVC(probability=True, random_state=RS),
    "knn": lambda: KNeighborsClassifier(n_jobs=-1),
    "naive_bayes": lambda: GaussianNB(),
    "mlp": lambda: MLPClassifier(max_iter=500, random_state=RS),
}

REGRESSION_MODELS: dict[str, Any] = {
    "linear_regression": lambda: LinearRegression(),
    "decision_tree": lambda: DecisionTreeRegressor(random_state=RS),
    "random_forest": lambda: RandomForestRegressor(n_estimators=100, random_state=RS, n_jobs=-1),
    "extra_trees": lambda: ExtraTreesRegressor(n_estimators=100, random_state=RS, n_jobs=-1),
    "gradient_boosting": lambda: GradientBoostingRegressor(random_state=RS),
    "svm": lambda: SVR(),
    "knn": lambda: KNeighborsRegressor(n_jobs=-1),
    "mlp": lambda: MLPRegressor(max_iter=500, random_state=RS),
}

# Register optional boosters
XGBC, XGBR = _try_import_xgb()
if XGBC:
    CLASSIFICATION_MODELS["xgboost"] = lambda: XGBC(random_state=RS, eval_metric="logloss", verbosity=0)
    REGRESSION_MODELS["xgboost"] = lambda: XGBR(random_state=RS, verbosity=0)

LGBMC, LGBMR = _try_import_lgbm()
if LGBMC:
    CLASSIFICATION_MODELS["lightgbm"] = lambda: LGBMC(random_state=RS, verbose=-1, n_jobs=-1)
    REGRESSION_MODELS["lightgbm"] = lambda: LGBMR(random_state=RS, verbose=-1, n_jobs=-1)

CBC, CBR = _try_import_catboost()
if CBC:
    CLASSIFICATION_MODELS["catboost"] = lambda: CBC(random_state=RS, verbose=0)
    REGRESSION_MODELS["catboost"] = lambda: CBR(random_state=RS, verbose=0)


def get_model_registry(task_type: str) -> dict[str, Any]:
    """Return model factory dict for the given task type."""
    if task_type == "regression":
        return REGRESSION_MODELS
    return CLASSIFICATION_MODELS


def list_available_models(task_type: str) -> list[str]:
    return list(get_model_registry(task_type).keys())
