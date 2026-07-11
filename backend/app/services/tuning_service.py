"""Optuna hyperparameter tuning service."""

from __future__ import annotations

from typing import Any

import optuna
from sklearn.model_selection import cross_val_score

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.model_registry import get_model_registry

logger = get_logger(__name__)
settings = get_settings()

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_params(trial: optuna.Trial, model_name: str, task_type: str) -> dict[str, Any]:
    """Suggest hyperparameters based on model type."""
    params: dict[str, Any] = {}

    if model_name == "random_forest":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 10)
    elif model_name == "gradient_boosting":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 200)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
    elif model_name == "xgboost":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 12)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
    elif model_name == "lightgbm":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 300)
        params["num_leaves"] = trial.suggest_int("num_leaves", 20, 100)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
    elif model_name == "mlp":
        params["hidden_layer_sizes"] = (trial.suggest_int("hidden_size", 32, 256),)
        params["alpha"] = trial.suggest_float("alpha", 1e-5, 1e-1, log=True)
    elif model_name == "svm":
        params["C"] = trial.suggest_float("C", 0.1, 10.0, log=True)
        params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
    elif model_name == "knn":
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 20)
    else:
        params["max_iter"] = trial.suggest_int("max_iter", 500, 2000) if model_name == "logistic_regression" else {}

    return params


class TuningService:
    """Optuna-based hyperparameter optimization."""

    def tune(
        self,
        model_name: str,
        task_type: str,
        X,
        y,
        n_trials: int | None = None,
        cv_folds: int = 5,
    ) -> dict[str, Any]:
        """Run Optuna study and return best hyperparameters."""
        n_trials = n_trials or settings.default_optuna_trials
        registry = get_model_registry(task_type)
        scoring = "f1_weighted" if "classification" in task_type else "r2"

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_params(trial, model_name, task_type)
            model = registry[model_name]()
            model.set_params(**params)
            scores = cross_val_score(model, X, y, cv=min(cv_folds, len(y)), scoring=scoring, n_jobs=-1)
            return float(scores.mean())

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        logger.info("Tuning %s: best=%.4f after %d trials", model_name, study.best_value, n_trials)
        return {
            "best_params": study.best_params,
            "best_value": study.best_value,
            "n_trials": n_trials,
        }
